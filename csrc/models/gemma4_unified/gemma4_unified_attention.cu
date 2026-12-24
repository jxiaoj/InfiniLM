#include "gemma4_unified_kernels.hpp"

#include <cmath>
#include <common/hpcc_bfloat16.h>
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

__global__ void rms(const BF *input, const BF *weight, BF *output, int width, float epsilon) {
    __shared__ float partial[threads];
    const int lane = threadIdx.x;
    const int start = blockIdx.x * width;
    float sum = 0;
    for (int i = lane; i < width; i += threads) {
        float x = __bfloat162float(input[start + i]);
        sum += x * x;
    }
    partial[lane] = sum;
    __syncthreads();
    for (int step = threads / 2; step; step /= 2) {
        if (lane < step) {
            partial[lane] += partial[lane + step];
        }
        __syncthreads();
    }
    const float inverse = powf(partial[0] / width + epsilon, -0.5f);
    for (int i = lane; i < width; i += threads) {
        float x = __bfloat162float(input[start + i]) * inverse;
        output[start + i] = __float2bfloat16(weight ? x * __bfloat162float(weight[i]) : x);
    }
}

// Proportional RoPE pads frequencies with zero before duplicating the half.
__device__ float rotate(const BF *x, int i, int width, int position, int rotary, float theta) {
    int half_width = width / 2;
    int pair = i % half_width;
    if (pair >= rotary / 2) {
        return __bfloat162float(x[i]);
    }
    float angle = position * (1.f / powf(theta, 2.f * pair / width));
    float partner = i < half_width ? -__bfloat162float(x[i + half_width]) : __bfloat162float(x[pair]);
    return rounded(rounded(__bfloat162float(x[i]) * rounded(cosf(angle))) + rounded(partner * rounded(sinf(angle))));
}

__global__ void append(const BF *key, const BF *value, const int64_t *positions, BF *cache,
                       int kv_heads, int width, int capacity, int rotary, float theta) {
    int token = blockIdx.x / kv_heads;
    int head = blockIdx.x % kv_heads;
    int64_t pos = positions[token];
    if (pos < 0 || pos >= capacity) {
        __builtin_trap();
    }
    size_t offset = (head * capacity + pos) * width;
    for (int i = threadIdx.x; i < width; i += threads) {
        cache[offset + i] = __float2bfloat16(rotate(key + blockIdx.x * width, i, width, pos, rotary, theta));
        cache[offset + size_t(kv_heads) * capacity * width + i] = value[blockIdx.x * width + i];
    }
}

// One query head per block. Online softmax bounds scratch space even at long positions.
__global__ void attend(const BF *query, const BF *cache, const int64_t *positions, BF *output,
                       int heads, int kv_heads, int width, int capacity, int window, int rotary, float theta) {
    __shared__ float q[512], scores[threads], reduce[threads];
    const int lane = threadIdx.x;
    const int pos = positions[blockIdx.x / heads];
    const int kv_head = (blockIdx.x % heads) / (heads / kv_heads);
    const BF *keys = cache + size_t(kv_head) * capacity * width;
    const BF *values = keys + size_t(kv_heads) * capacity * width;
    const int base = blockIdx.x * width;
    for (int i = lane; i < width; i += threads) {
        q[i] = rotate(query + base, i, width, pos, rotary, theta);
    }
    __syncthreads();
    float acc[2] = {0, 0};
    float denominator = 0;
    float maximum = -INFINITY;
    int first = window && pos >= window ? pos - window + 1 : 0;
    for (int start = first; start <= pos; start += threads) {
        int count = pos - start + 1 < threads ? pos - start + 1 : threads;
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
    for (int start = first; start <= pos; start += threads) {
        int count = pos - start + 1 < threads ? pos - start + 1 : threads;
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
    rms<<<rows, threads, 0, static_cast<hcStream_t>(stream)>>>(
        static_cast<const BF *>(input), static_cast<const BF *>(weight), static_cast<BF *>(output), width, epsilon);
    check_launch();
}

void attention(void *stream, const void *query, const void *key, const void *value,
               const int64_t *positions, void *cache, void *output, int tokens, int heads,
               int kv_heads, int width, int capacity, int window, int rotary, float theta) {
    append<<<tokens * kv_heads, threads, 0, static_cast<hcStream_t>(stream)>>>(
        static_cast<const BF *>(key), static_cast<const BF *>(value), positions, static_cast<BF *>(cache),
        kv_heads, width, capacity, rotary, theta);
    check_launch();
    attend<<<tokens * heads, threads, 0, static_cast<hcStream_t>(stream)>>>(
        static_cast<const BF *>(query), static_cast<const BF *>(cache), positions, static_cast<BF *>(output),
        heads, kv_heads, width, capacity, window, rotary, theta);
    check_launch();
}
} // namespace infinilm::models::gemma4_unified::kernels
