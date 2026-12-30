#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "base/embedding.h"
#include "base/fill.h"
#include "base/gemm.h"
#include "gemma4_unified_for_conditional_generation.hpp"
#include "gemma4_unified_kernels.hpp"
#include <climits>

namespace infinilm::models::gemma4_unified {
using runtime::Tensor;

#ifdef INFINILM_HPCC
namespace {
void require_device(const runtime::Device &device, const Tensor &tensor) {
    if (!tensor || tensor->device() != device || tensor->dtype() != runtime::DataType::kBFloat16
        || !tensor->is_contiguous()) {
        throw std::invalid_argument("Gemma 4 Unified expects contiguous BF16 tensors on the active Mars device.");
    }
}

void gemm(runtime::Runtime &runtime, const Tensor &x, const Tensor &weight, const Tensor &y, int transpose) {
    execution::submit<infini::ops::Gemm>(
        runtime, execution::RecordingPolicy::DeviceOnly,
        infini::ops::Gemm::DefaultConfig(runtime.device().type()), x, weight,
        std::optional<Tensor>{}, std::optional<float>{1.0f},
        std::optional<float>{0.0f}, std::optional<int>{0}, std::optional<int>{transpose}, y);
}

Tensor linear(runtime::Runtime &runtime, const Tensor &x, const Tensor &weight, Tensor y = {}) {
    require_device(runtime.device(), x);
    require_device(runtime.device(), weight);
    if (!y) {
        y = Tensor::empty(runtime, {x->size(0), weight->size(0)}, x->dtype());
    }
    gemm(runtime, x, weight, y, 1);
    return y;
}

// All ranges refer to the current, unpadded single-row prefill. Check both
// modalities before dispatching a kernel that can write into the token buffer.
void check_media(const InfinilmModel::Input &input, size_t tokens, size_t patch_width, size_t frame_width,
                 const runtime::Device &device) {
    std::vector<std::pair<size_t, size_t>> spans;
    const auto check = [&](const auto &values, const auto &ranges, size_t width) {
        if (!values && !ranges) {
            return;
        }
        if (!values || !ranges || values->empty() || values->size() * 2 != ranges->size()) {
            throw std::invalid_argument("Expected one token range per media tensor.");
        }
        for (size_t i = 0; i < values->size(); ++i) {
            const auto &x = values->at(i);
            require_device(device, x);
            const size_t begin = ranges->at(2 * i), end = ranges->at(2 * i + 1);
            if (begin >= end || end > tokens || x->ndim() != 2 || x->size(0) != end - begin || x->size(1) != width
                || (i && begin < ranges->at(2 * i - 1))) {
                throw std::invalid_argument("Invalid media shape or token range.");
            }
            spans.emplace_back(begin, end);
        }
    };
    check(input.pixel_values, input.visual_token_ranges, patch_width);
    check(input.input_features, input.audio_token_ranges, frame_width);
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1].second) {
            throw std::invalid_argument("Overlapping image and audio ranges.");
        }
    }
    const auto count = input.pixel_values ? input.pixel_values->size() : 0;
    if ((input.image_position_ids ? input.image_position_ids->size() : 0) != count
        || (input.image_req_ids && input.image_req_ids->size() != count)) {
        throw std::invalid_argument("Expected one set of patch coordinates per image.");
    }
    for (size_t i = 0; i < count; ++i) {
        const auto &xy = input.image_position_ids->at(i);
        if (!xy || xy->device() != device || xy->dtype() != runtime::DataType::kInt64 || !xy->is_contiguous()
            || xy->ndim() != 2 || xy->size(1) != 2 || xy->size(0) != input.pixel_values->at(i)->size(0)
            || (input.image_req_ids && input.image_req_ids->at(i) != 0)) {
            throw std::invalid_argument("Invalid Gemma 4 Unified image coordinates or request index.");
        }
    }
}
} // namespace

void Gemma4UnifiedForConditionalGeneration::merge_media(runtime::Runtime &runtime, const Input &input,
                                                        const Tensor &embeddings) const {
    auto stream = reinterpret_cast<void *>(runtime.stream());
    // The output of the last GEMM goes directly into the corresponding span.
    const auto project = [&](const Tensor &features, const Tensor &weight, double eps, size_t begin) {
        auto normalized = Tensor::empty(runtime, features->shape(), features->dtype());
        kernels::normalize(stream, features->data(), nullptr, normalized->data(), features->size(0), features->size(1), eps);
        linear(runtime, normalized, weight, embeddings->narrow({{0, begin, features->size(0)}}));
    };
    if (input.pixel_values) {
        const auto affine = [&](const Tensor &x, const LayerNorm &ln) {
            require_device(runtime.device(), ln.weight);
            require_device(runtime.device(), ln.bias);
            auto y = Tensor::empty(runtime, x->shape(), x->dtype());
            kernels::layer_norm(stream, x->data(), ln.weight->data(), ln.bias->data(), y->data(),
                                x->size(0), x->size(1));
            return y;
        };
        require_device(runtime.device(), vision_.position);
        require_device(runtime.device(), vision_.bias);
        require_device(runtime.device(), vision_.dense);
        for (size_t i = 0; i < input.pixel_values->size(); ++i) {
            auto patches = affine(input.pixel_values->at(i), vision_.patch_ln1);
            auto dense = Tensor::empty(runtime, {patches->size(0), vision_.dense->size(0)}, patches->dtype());
            kernels::patch_dense(stream, patches->data(), vision_.dense->data(), vision_.bias->data(),
                                 dense->data(), patches->size(0), patches->size(1), dense->size(1));
            auto x = affine(dense, vision_.patch_ln2);
            const auto &xy = input.image_position_ids->at(i);
            kernels::add_position(stream, x->data(), reinterpret_cast<const int64_t *>(xy->data()),
                                  vision_.position->data(), x->size(0), x->size(1), vision_.position->size(0));
            project(affine(x, vision_.pos_norm), vision_.projection, geometry_.vision_rms_eps,
                    input.visual_token_ranges->at(2 * i));
        }
    }
    if (input.input_features) {
        for (size_t i = 0; i < input.input_features->size(); ++i) {
            project(input.input_features->at(i), audio_projection_, geometry_.audio_rms_eps,
                    input.audio_token_ranges->at(2 * i));
        }
    }
}
#endif

InfinilmModel::Output Gemma4UnifiedForConditionalGeneration::forward(
    const Input &input, global_state::ForwardContext &context) const {
#ifndef INFINILM_HPCC
    throw std::runtime_error("Build InfiniLM with HPCC_PATH for Gemma 4 Unified.");
#else
    auto &runtime = context.require_runtime();
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording() || input.target_hidden_states || !input.input_ids || !input.position_ids) {
        throw std::invalid_argument("Expected eager input IDs and positions without speculative hidden states.");
    }
    if (context.kv_cache_vec.size() != layers_.size()) {
        throw std::invalid_argument("Expected " + std::to_string(layers_.size()) + " static KV caches, got "
                                    + std::to_string(context.kv_cache_vec.size()) + ".");
    }
    const auto &ids = *input.input_ids;
    const auto &positions = *input.position_ids;
    if (ids->device() != runtime.device() || positions->device() != runtime.device()
        || ids->dtype() != runtime::DataType::kInt64 || positions->dtype() != runtime::DataType::kInt64
        || ids->ndim() != 2 || ids->size(0) != 1 || ids->numel() != positions->numel()
        || !positions->is_contiguous() || !ids->is_contiguous()) {
        throw std::invalid_argument("Expected a contiguous device row of token and position IDs.");
    }
    const size_t tokens = ids->numel();
    const auto capacity = context.kv_cache_vec.front()->size(3);
    if (!tokens || tokens > capacity || tokens > INT_MAX / geometry_.intermediate_size
        || (input.sample_all_positions && tokens > INT_MAX / geometry_.vocab_size)) {
        throw std::invalid_argument("Invalid Gemma 4 Unified sequence length.");
    }
    auto stream = reinterpret_cast<void *>(runtime.stream());
    const auto norm = [&](const Tensor &x, const Tensor &weight, size_t width) {
        require_device(runtime.device(), x);
        if (weight) {
            require_device(runtime.device(), weight);
        }
        auto y = Tensor::empty(runtime, x->shape(), x->dtype());
        kernels::normalize(stream, x->data(), weight ? weight->data() : nullptr, y->data(),
                           x->numel() / width, width, geometry_.rms_norm_eps);
        return y;
    };
    require_device(runtime.device(), embedding_);
    const auto hidden = geometry_.hidden_size;
    auto lookup_ids = ids->view({tokens});
    Tensor visual_end;
    const bool media = input.pixel_values || input.input_features || input.image_position_ids
                    || input.visual_token_ranges || input.audio_token_ranges || input.image_req_ids;
    if (media) {
        check_media(input, tokens, vision_.dense->size(1), geometry_.audio_samples_per_token, runtime.device());
        lookup_ids = Tensor::empty(runtime, {tokens}, ids->dtype());
        lookup_ids->copy_from(runtime, ids->view({tokens}));
        if (geometry_.bidirectional_vision && input.pixel_values) {
            visual_end = Tensor::empty(runtime, {tokens}, runtime::DataType::kInt32);
            execution::submit<infini::ops::Fill>(runtime, execution::RecordingPolicy::DeviceOnly,
                                                 infini::ops::Fill::DefaultConfig(runtime.device().type()), visual_end, 0.0, visual_end);
        }
        const auto mask = [&](const auto &ranges, int32_t *ends) {
            if (ranges) {
                for (size_t i = 0; i < ranges->size(); i += 2) {
                    kernels::mask_span(stream, reinterpret_cast<int64_t *>(lookup_ids->data()), geometry_.pad_token_id,
                                       ranges->at(i), ranges->at(i + 1), ends);
                }
            }
        };
        mask(input.visual_token_ranges, visual_end ? reinterpret_cast<int32_t *>(visual_end->data()) : nullptr);
        mask(input.audio_token_ranges, nullptr);
    }
    auto x = Tensor::empty(runtime, {tokens, hidden}, embedding_->dtype());
    execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
        lookup_ids, embedding_, x);
    using kernels::Pointwise;
    kernels::pointwise(stream, Pointwise::Scale, x->data(), nullptr, nullptr, x->numel(), std::sqrt(hidden));
    if (media) {
        merge_media(runtime, input, x);
    }
    // Static attention already validates and snapshots these lengths before
    // uploading the request metadata. Bound the eager score matrix by one
    // local window. Longer sequences use the tiled implementation.
    const auto total = context.attn_metadata.first_total_sequence_length.value_or(0);
    // BF16 reductions can change with padded matrix shape. Match the static
    // request span, while masking and zeroing every unpopulated KV slot.
    const auto limit = input.static_attention_length ? input.static_attention_length : capacity;
    const auto columns = total <= limit && limit <= capacity && limit <= geometry_.layers.front().window ? limit : total;
    const bool dense = total >= tokens && total <= capacity && total <= geometry_.layers.front().window
                    && (!media || total == tokens);
    for (size_t index = 0; index < layers_.size(); ++index) {
        const auto &w = layers_[index];
        const auto &spec = geometry_.layers[index];
        auto &cache = context.kv_cache_vec[index];
        require_device(runtime.device(), cache);
        require_device(runtime.device(), w.scalar);
        auto normalized = norm(x, w.input_norm, hidden);
        auto q = norm(linear(runtime, normalized, w.q), w.q_norm, spec.head_dim);
        auto raw_k = linear(runtime, normalized, w.k);
        auto k = norm(raw_k, w.k_norm, spec.head_dim);
        auto v = norm(spec.reuse_key_projection ? raw_k : linear(runtime, normalized, w.v), {}, spec.head_dim);
        auto attended = Tensor::empty(runtime, q->shape(), q->dtype());
        const auto *ends = visual_end ? reinterpret_cast<const int32_t *>(visual_end->data()) : nullptr;
        const auto heads = spec.query_heads, width = spec.head_dim;
        // The one-row decode uses HF's shared KV view. For matrix
        // prefills pack all heads together, preserving the GEMM layout.
        const size_t stored_heads = tokens == 1 && spec.kv_heads == 1 ? 1 : heads;
        Tensor expanded;
        kernels::AttentionWorkspace workspace{};
        if (dense) {
            expanded = Tensor::empty(runtime, {2 * stored_heads, columns, width}, q->dtype());
            workspace = {expanded->data(), int(total), int(columns), int(stored_heads)};
        }
        kernels::attention(stream, q->data(), k->data(), v->data(),
                           reinterpret_cast<const int64_t *>(positions->data()), cache->data(), attended->data(),
                           tokens, spec.query_heads, spec.kv_heads, spec.head_dim, capacity,
                           spec.window, spec.rotary_dim, spec.frequencies, ends, workspace);
        if (dense) {
            auto queries = attended->view({heads, tokens, width});
            auto scores = Tensor::empty(runtime, {heads, tokens, columns}, q->dtype());
            // HF repeat_kv keeps a broadcast view for a single KV head. A
            // physical repeat selects a different BF16 reduction on Mars.
            const auto kv = [&](size_t offset) {
                auto x = expanded->narrow({{0, offset, stored_heads}});
                return stored_heads == 1
                         ? x->as_strided({heads, columns, width}, {0, x->stride(1), 1})
                         : x;
            };
            gemm(runtime, queries, kv(0), scores, 1);
            kernels::masked_softmax(stream, scores->data(), ends, tokens, heads, spec.window, total, columns);
            gemm(runtime, scores, kv(stored_heads), queries, 0);
            attended = queries->permute({1, 0, 2})->contiguous(runtime)->view(q->shape());
        }
        auto projected = norm(linear(runtime, attended, w.o), w.post_attention_norm, hidden);
        kernels::pointwise(stream, Pointwise::Residual, x->data(), projected->data(), nullptr, x->numel(), 0);
        normalized = norm(x, w.pre_ffn_norm, hidden);
        auto gate = linear(runtime, normalized, w.gate);
        auto up = linear(runtime, normalized, w.up);
        kernels::pointwise(stream, Pointwise::Gate, gate->data(), up->data(), nullptr, gate->numel(), 0);
        auto down = norm(linear(runtime, gate, w.down), w.post_ffn_norm, hidden);
        kernels::pointwise(stream, Pointwise::Residual, x->data(), down->data(), w.scalar->data(), x->numel(), 0);
    }
    auto selected = input.sample_all_positions ? x : x->narrow({{0, tokens - 1, 1}});
    auto logits = linear(runtime, norm(selected, final_norm_, hidden), embedding_);
    kernels::pointwise(stream, Pointwise::Softcap, logits->data(), nullptr, nullptr, logits->numel(), geometry_.logit_cap);
    require_device(runtime.device(), logits);
    return {logits->view({1, logits->size(0), geometry_.vocab_size})};
#endif
}
} // namespace infinilm::models::gemma4_unified
