#include "gemma4_unified_kernels.hpp"

#include <cmath>
#include <common/hpcc_bfloat16.h>
#include <hcblas/hcblas.h>
#include <hcr/hc_runtime.h>
#include <stdexcept>

namespace infinilm::models::gemma4_unified::kernels {
namespace {
using BF = __hpcc_bfloat16;
constexpr int threads = 256;

__device__ float rounded(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

__global__ void elementwise(Pointwise op, BF *x, const BF *other, const BF *scalar, int count, float arg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    float a = __bfloat162float(x[i]);
    switch (op) {
    case Pointwise::Scale:
        a *= rounded(arg);
        break;
    case Pointwise::Residual:
        a = rounded(a + __bfloat162float(other[i]));
        if (scalar) {
            a *= __bfloat162float(*scalar);
        }
        break;
    case Pointwise::Gate:
        a = rounded(0.5f * a * (1.f + tanhf(0.7978845608028654f * (a + 0.044715f * a * a * a))));
        a *= __bfloat162float(other[i]);
        break;
    case Pointwise::Softcap:
        a = rounded(tanhf(rounded(a / arg))) * arg;
        break;
    }
    x[i] = __float2bfloat16(a);
}

// Match FP32 square().mean(-1) on Mars. For contiguous rows each lane
// accumulates four adjacent values at a time. The final warp combines
// adjacent partials first, unlike the interleaved halves in block_sum.
__global__ void rms(const BF *input, const BF *weight, BF *output, int width, float epsilon) {
    __shared__ float partial[512];
    const int lane = threadIdx.x;
    const int start = blockIdx.x * width;
    float sum = 0;
    for (int i = lane * 4; i < width; i += blockDim.x * 4) {
        for (int j = i; j < i + 4 && j < width; ++j) {
            const float x = __bfloat162float(input[start + j]);
            sum += x * x;
        }
    }
    partial[lane] = sum;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset >= warpSize; offset /= 2) {
        if (lane < offset) {
            partial[lane] += partial[lane + offset];
        }
        __syncthreads();
    }
    for (int offset = 1; offset < warpSize && offset < blockDim.x; offset *= 2) {
        if (lane < warpSize && lane % (2 * offset) == 0) {
            partial[lane] += partial[lane + offset];
        }
        __syncthreads();
    }
    const float mean = __fmul_rn(partial[0], 1.f / width);
    const float inverse = rsqrtf(mean + epsilon);
    for (int i = lane; i < width; i += blockDim.x) {
        float x = __bfloat162float(input[start + i]) * inverse;
        output[start + i] = __float2bfloat16(weight ? x * __bfloat162float(weight[i]) : x);
    }
}

// Use FP32 Welford moments in the same reduction order as the Mars
// native_layer_norm BF16 kernel: groups of eight, then warp and block.
struct Moments {
    float mean, m2, count;
};

__device__ Moments combine(Moments lhs, Moments rhs) {
    const float n = lhs.count + rhs.count;
    if (n == 0) {
        return {};
    }
    const float inv = __builtin_htc_rcpf(n);
    const float delta = lhs.mean - rhs.mean;
    const float fraction = lhs.count * inv;
    return {(rhs.count * inv) * rhs.mean + fraction * lhs.mean,
            rhs.m2 + lhs.m2 + delta * delta * rhs.count * fraction, n};
}

constexpr int norm_threads = 512;
__global__ void affine_norm(const BF *input, const BF *weight, const BF *bias, BF *output, int width) {
    const int warp = warpSize;
    __shared__ Moments partial[norm_threads];
    const size_t start = size_t(blockIdx.x) * width;
    const int lane = threadIdx.x;
    Moments acc{};
    for (int base = lane * 8; base < width; base += norm_threads * 8) {
        for (int j = base; j < base + 8 && j < width; ++j) {
            const float x = __bfloat162float(input[start + j]);
            const float delta = x - acc.mean;
            acc.count += 1.f;
            acc.mean += delta * __builtin_htc_rcpf(acc.count);
            acc.m2 += delta * (x - acc.mean);
        }
    }
    partial[lane] = acc;
    __syncthreads();
    for (int step = warp / 2; step; step /= 2) {
        if (lane % warp < step) {
            partial[lane] = combine(partial[lane], partial[lane + step]);
        }
        __syncthreads();
    }
    for (int step = norm_threads / 2; step >= warp; step /= 2) {
        if (lane < step && lane % warp == 0) {
            partial[lane] = combine(partial[lane], partial[lane + step]);
        }
        __syncthreads();
    }
    const float inverse = rsqrtf(partial[0].m2 * __builtin_htc_rcpf(float(width)) + 1e-5f);
    for (int i = lane; i < width; i += norm_threads) {
        float x = (__bfloat162float(input[start + i]) - partial[0].mean) * inverse;
        output[start + i] = __float2bfloat16(__bfloat162float(weight[i]) * x + __bfloat162float(bias[i]));
    }
}

__global__ void broadcast_bias(const BF *bias, BF *output, int width) {
    for (int i = threadIdx.x; i < width; i += threads) {
        output[size_t(blockIdx.x) * width + i] = bias[i];
    }
}

__global__ void position_embedding(BF *patches, const int64_t *xy, const BF *table, int width, int table_size) {
    const int64_t x = xy[2 * blockIdx.x], y = xy[2 * blockIdx.x + 1];
    if (x < 0 || x >= table_size || y < 0 || y >= table_size) {
        __builtin_trap();
    }
    for (int i = threadIdx.x; i < width; i += threads) {
        const float offset = rounded(__bfloat162float(table[2 * x * width + i])
                                     + __bfloat162float(table[(2 * y + 1) * width + i]));
        auto &value = patches[size_t(blockIdx.x) * width + i];
        value = __float2bfloat16(__bfloat162float(value) + offset);
    }
}

__global__ void placeholders(int64_t *ids, int64_t pad, int begin, int end, int32_t *visual_end) {
    const int token = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (token < end) {
        ids[token] = pad;
        if (visual_end) {
            visual_end[token] = end;
        }
    }
}

// Proportional RoPE pads frequencies with zero before duplicating the half.
__device__ float rotate(const BF *x, int i, int width, int position, int rotary, const RotaryFrequencies &frequencies) {
    int half_width = width / 2;
    int pair = i % half_width;
    if (pair >= rotary / 2) {
        return __bfloat162float(x[i]);
    }
    float angle = position * frequencies.values[pair];
    float partner = i < half_width ? -__bfloat162float(x[i + half_width]) : __bfloat162float(x[pair]);
    return rounded(rounded(__bfloat162float(x[i]) * rounded(cosf(angle))) + rounded(partner * rounded(sinf(angle))));
}

__global__ void append(const BF *key, const BF *value, const int64_t *positions, BF *cache,
                       int kv_heads, int width, int capacity, int rotary, RotaryFrequencies frequencies) {
    int token = blockIdx.x / kv_heads;
    int head = blockIdx.x % kv_heads;
    int64_t pos = positions[token];
    if (pos < 0 || pos >= capacity) {
        __builtin_trap();
    }
    size_t offset = (head * capacity + pos) * width;
    for (int i = threadIdx.x; i < width; i += threads) {
        cache[offset + i] = __float2bfloat16(rotate(key + blockIdx.x * width, i, width, pos, rotary, frequencies));
        cache[offset + size_t(kv_heads) * capacity * width + i] = value[blockIdx.x * width + i];
    }
}

__global__ void prepare_heads(const BF *query, const int64_t *positions, BF *rotated, const BF *cache, AttentionWorkspace workspace, int kv_heads, int capacity,
                              int tokens, int heads, int width, int rotary, RotaryFrequencies frequencies) {
    const int token = blockIdx.x / heads, head = blockIdx.x % heads;
    for (int i = threadIdx.x; i < width; i += threads) {
        auto *expanded = static_cast<BF *>(workspace.kv);
        const int stored_heads = workspace.stored_heads;
        const int total = workspace.total, columns = workspace.columns;
        if (head < stored_heads) {
            const int dst = (head * columns + token) * width + i;
            const size_t src = (size_t(head / (heads / kv_heads)) * capacity + token) * width + i;
            expanded[dst] = token < total ? cache[src] : __float2bfloat16(0.f);
            expanded[dst + stored_heads * columns * width] = token < total ? cache[src + size_t(kv_heads) * capacity * width] : __float2bfloat16(0.f);
        }
        if (token < tokens) {
            rotated[(head * tokens + token) * width + i] = __float2bfloat16(rotate(query + blockIdx.x * width, i, width, positions[token], rotary, frequencies));
        }
    }
}

// Match eager softmax(dtype=float32) before rounding probabilities to
// BF16. Each warp processes one row, with aligned loads for float4 rows.
constexpr int softmax_lanes = 64;
__global__ void masked_probabilities(BF *scores, const int32_t *visual_end, int tokens, int window, int total, int columns) {
    const int token = blockIdx.x % tokens;
    const int end = window && visual_end && visual_end[token] ? visual_end[token] : total - tokens + token + 1;
    auto *row = scores + size_t(blockIdx.x) * columns;
    const int lane = threadIdx.x;
    __shared__ float partial[softmax_lanes];
    float largest = -INFINITY;
    for (int i = lane; i < end; i += softmax_lanes) {
        largest = fmaxf(largest, __bfloat162float(row[i]));
    }
    partial[lane] = largest;
    __syncthreads();
    for (int step = softmax_lanes / 2; step; step /= 2) {
        if (lane < step) {
            partial[lane] = fmaxf(partial[lane], partial[lane + step]);
        }
        __syncthreads();
    }
    largest = partial[0];
    __syncthreads();
    float sum = 0;
    const int vec = columns % 4 == 0 ? 4 : 1;
    for (int i = lane * vec; i < end; i += softmax_lanes * vec) {
        for (int j = i; j < i + vec && j < end; ++j) {
            sum += __expf(__bfloat162float(row[j]) - largest);
        }
    }
    partial[lane] = sum;
    __syncthreads();
    for (int step = softmax_lanes / 2; step; step /= 2) {
        if (lane < step) {
            partial[lane] += partial[lane + step];
        }
        __syncthreads();
    }
    const float inv = __builtin_htc_rcpf(partial[0]);
    for (int i = lane; i < columns; i += softmax_lanes) {
        row[i] = __float2bfloat16(i < end ? __expf(__bfloat162float(row[i]) - largest) * inv : 0.f);
    }
}

// One query head per block. Online softmax bounds scratch space even at long positions.
__global__ void attend(const BF *query, const BF *cache, const int64_t *positions, BF *output,
                       int heads, int kv_heads, int width, int capacity, int window, int rotary, RotaryFrequencies frequencies,
                       const int32_t *visual_end) {
    __shared__ float q[512], scores[threads], reduce[threads];
    const int lane = threadIdx.x;
    const int pos = positions[blockIdx.x / heads];
    const int kv_head = (blockIdx.x % heads) / (heads / kv_heads);
    const BF *keys = cache + size_t(kv_head) * capacity * width;
    const BF *values = keys + size_t(kv_heads) * capacity * width;
    const int base = blockIdx.x * width;
    for (int i = lane; i < width; i += threads) {
        q[i] = rotate(query + base, i, width, pos, rotary, frequencies);
    }
    __syncthreads();
    float acc[2] = {0, 0};
    float denominator = 0;
    float maximum = -INFINITY;
    int first = window && pos >= window ? pos - window + 1 : 0;
    // Only local queries inside a vision block see future tokens of that block.
    // append() has completed the whole prefill on this stream before this kernel.
    int last = pos;
    if (window && visual_end) {
        const int end = visual_end[blockIdx.x / heads];
        if (end) {
            last = positions[end - 1];
        }
    }
    for (int start = first; start <= last; start += threads) {
        int count = last - start + 1 < threads ? last - start + 1 : threads;
        float dot = 0;
        if (lane < count) {
            const BF *k = keys + size_t(start + lane) * width;
            for (int i = 0; i < width; ++i) {
                dot += q[i] * __bfloat162float(k[i]);
            }
        }
        scores[lane] = reduce[lane] = lane < count ? rounded(dot) : -INFINITY;
        __syncthreads();
        for (int step = threads / 2; step; step /= 2) {
            if (lane < step) {
                reduce[lane] = fmaxf(reduce[lane], reduce[lane + step]);
            }
            __syncthreads();
        }
        float next = fmaxf(maximum, reduce[0]);
        float rescale = expf(maximum - next);
        __syncthreads();
        scores[lane] = reduce[lane] = expf(scores[lane] - next);
        __syncthreads();
        for (int step = threads / 2; step; step /= 2) {
            if (lane < step) {
                reduce[lane] += reduce[lane + step];
            }
            __syncthreads();
        }
        denominator = denominator * rescale + reduce[0];
        maximum = next;
        __syncthreads();
    }
    // Eager Transformers rounds the normalized probabilities to BF16 before P @ V.
    // Recompute each tile to avoid storing a full attention matrix.
    for (int start = first; start <= last; start += threads) {
        int count = last - start + 1 < threads ? last - start + 1 : threads;
        if (lane < count) {
            const BF *k = keys + size_t(start + lane) * width;
            float dot = 0;
            for (int i = 0; i < width; ++i) {
                dot += q[i] * __bfloat162float(k[i]);
            }
            scores[lane] = rounded(expf(rounded(dot) - maximum) / denominator);
        }
        __syncthreads();
        for (int i = lane; i < width; i += threads) {
            float sum = acc[i / threads];
            for (int j = 0; j < count; ++j) {
                sum += scores[j] * __bfloat162float(values[size_t(start + j) * width + i]);
            }
            acc[i / threads] = sum;
        }
        __syncthreads();
    }
    for (int i = lane; i < width; i += threads) {
        output[base + i] = __float2bfloat16(acc[i / threads]);
    }
}

void check_launch() {
    const auto error = hcGetLastError();
    if (error != hcSuccess) {
        throw std::runtime_error(hcGetErrorString(error));
    }
}
} // namespace

void pointwise(void *stream, Pointwise op, void *x, const void *other, const void *scalar, int count, float arg) {
    elementwise<<<(count + threads - 1) / threads, threads, 0, static_cast<hcStream_t>(stream)>>>(
        op, static_cast<BF *>(x), static_cast<const BF *>(other), static_cast<const BF *>(scalar), count, arg);
    check_launch();
}

void normalize(void *stream, const void *input, const void *weight, void *output, int rows, int width, float epsilon) {
    int lanes = 1;
    const int min_lanes = width <= 256 ? 16 : 64;
    while (lanes * 8 <= width && (lanes < min_lanes || (lanes < 512 && lanes * rows < 512))) {
        lanes *= 2;
    }
    rms<<<rows, lanes, 0, static_cast<hcStream_t>(stream)>>>(
        static_cast<const BF *>(input), static_cast<const BF *>(weight), static_cast<BF *>(output), width, epsilon);
    check_launch();
}

void layer_norm(void *stream, const void *input, const void *weight, const void *bias, void *output, int rows, int width) {
    affine_norm<<<rows, norm_threads, 0, static_cast<hcStream_t>(stream)>>>(
        static_cast<const BF *>(input), static_cast<const BF *>(weight), static_cast<const BF *>(bias),
        static_cast<BF *>(output), width);
    check_launch();
}

// InfiniOps Gemm on Mars currently ignores beta and rejects C. Match HF
// patch_dense (addmm) by accumulating the bias before rounding to BF16.
void patch_dense(void *stream, const void *input, const void *weight, const void *bias, void *output,
                 int rows, int in_width, int out_width) {
    struct Handle {
        hcblasHandle_t value{};
        Handle() {
            if (hcblasCreate(&value) != HCBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("Gemma patch_dense: cannot create hcBLAS handle.");
            }
        }
        ~Handle() { hcblasDestroy(value); }
    };
    thread_local Handle handle;
    auto current = static_cast<hcStream_t>(stream);
    broadcast_bias<<<rows, threads, 0, current>>>(static_cast<const BF *>(bias), static_cast<BF *>(output), out_width);
    check_launch();
    const float one = 1.f;
    if (hcblasSetStream(handle.value, current) != HCBLAS_STATUS_SUCCESS
        || hcblasGemmEx(handle.value, HCBLAS_OP_T, HCBLAS_OP_N, out_width, rows, in_width,
                        &one, weight, HPCC_R_16BF, in_width, input, HPCC_R_16BF, in_width,
                        &one, output, HPCC_R_16BF, out_width, HCBLAS_COMPUTE_32F,
                        HCBLAS_GEMM_DEFAULT)
               != HCBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Gemma patch_dense: hcBLAS addmm failed.");
    }
}

void add_position(void *stream, void *patches, const int64_t *xy, const void *table,
                  int rows, int width, int table_size) {
    position_embedding<<<rows, threads, 0, static_cast<hcStream_t>(stream)>>>(
        static_cast<BF *>(patches), xy, static_cast<const BF *>(table), width, table_size);
    check_launch();
}

void mask_span(void *stream, int64_t *ids, int64_t pad, int begin, int end, int32_t *visual_end) {
    placeholders<<<(end - begin + threads - 1) / threads, threads, 0, static_cast<hcStream_t>(stream)>>>(
        ids, pad, begin, end, visual_end);
    check_launch();
}

void masked_softmax(void *stream, void *scores, const int32_t *visual_end, int tokens, int heads, int window, int total, int columns) {
    masked_probabilities<<<tokens * heads, softmax_lanes, 0, static_cast<hcStream_t>(stream)>>>(
        static_cast<BF *>(scores), visual_end, tokens, window, total, columns);
    check_launch();
}

void attention(void *stream, const void *query, const void *key, const void *value,
               const int64_t *positions, void *cache, void *output, int tokens, int heads,
               int kv_heads, int width, int capacity, int window, int rotary, const RotaryFrequencies &frequencies,
               const int32_t *visual_end, AttentionWorkspace workspace) {
    append<<<tokens * kv_heads, threads, 0, static_cast<hcStream_t>(stream)>>>(
        static_cast<const BF *>(key), static_cast<const BF *>(value), positions, static_cast<BF *>(cache),
        kv_heads, width, capacity, rotary, frequencies);
    check_launch();
    if (workspace.kv) {
        prepare_heads<<<workspace.columns * heads, threads, 0, static_cast<hcStream_t>(stream)>>>(
            static_cast<const BF *>(query), positions, static_cast<BF *>(output), static_cast<const BF *>(cache),
            workspace, kv_heads, capacity, tokens, heads, width, rotary, frequencies);
        check_launch();
        return;
    }
    attend<<<tokens * heads, threads, 0, static_cast<hcStream_t>(stream)>>>(
        static_cast<const BF *>(query), static_cast<const BF *>(cache), positions, static_cast<BF *>(output),
        heads, kv_heads, width, capacity, window, rotary, frequencies, visual_end);
    check_launch();
}
} // namespace infinilm::models::gemma4_unified::kernels
