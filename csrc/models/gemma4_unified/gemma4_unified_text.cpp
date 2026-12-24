#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "base/embedding.h"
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

Tensor linear(runtime::Runtime &runtime, const Tensor &x, const Tensor &weight) {
    require_device(runtime.device(), x);
    require_device(runtime.device(), weight);
    auto y = Tensor::empty(runtime, {x->size(0), weight->size(0)}, x->dtype());
    execution::submit<infini::ops::Gemm>(
        runtime, execution::RecordingPolicy::DeviceOnly,
        infini::ops::Gemm::DefaultConfig(runtime.device().type()), x, weight,
        std::optional<Tensor>{}, std::optional<float>{1.0f},
        std::optional<float>{0.0f}, std::optional<int>{0}, std::optional<int>{1}, y);
    return y;
}
} // namespace
#endif

InfinilmModel::Output Gemma4UnifiedForConditionalGeneration::forward(
    const Input &input, global_state::ForwardContext &context) const {
#ifndef INFINILM_HPCC
    throw std::runtime_error("Build InfiniLM with HPCC_PATH for Gemma 4 Unified.");
#else
    auto &runtime = context.require_runtime();
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording() || input.pixel_values || input.target_hidden_states
        || !input.input_ids || !input.position_ids || context.kv_cache_vec.size() != layers_.size()) {
        throw std::invalid_argument("Expected eager text inputs and initialized static cache.");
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
    auto x = Tensor::empty(runtime, {tokens, hidden}, embedding_->dtype());
    execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
        ids->view({tokens}), embedding_, x);
    using kernels::Pointwise;
    kernels::pointwise(stream, Pointwise::Scale, x->data(), nullptr, nullptr, x->numel(), std::sqrt(hidden));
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
        kernels::attention(stream, q->data(), k->data(), v->data(),
                           reinterpret_cast<const int64_t *>(positions->data()), cache->data(), attended->data(),
                           tokens, spec.query_heads, spec.kv_heads, spec.head_dim, capacity,
                           spec.window, spec.rotary_dim, spec.theta);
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
