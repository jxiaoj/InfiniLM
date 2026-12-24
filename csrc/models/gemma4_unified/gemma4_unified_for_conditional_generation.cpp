#include "gemma4_unified_for_conditional_generation.hpp"
#include "../../cache/kv_cache.hpp"
#include "../../global_state/forward_context.hpp"

namespace infinilm::models::gemma4_unified {
using Model = Gemma4UnifiedForConditionalGeneration;

std::shared_ptr<config::ModelConfig> create_config(std::shared_ptr<config::ModelConfig> config) {
    if (!config) {
        throw std::invalid_argument("Gemma 4 Unified requires a configuration.");
    }
    auto &root = config->get_config_json();
    const UnifiedConfig checked(root);
    const auto &text = root.at("text_config");
    for (const auto *key : {"hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads",
                            "num_key_value_heads", "max_position_embeddings", "head_dim", "intermediate_size"}) {
        root[key] = text.at(key);
    }
    return config;
}

Model::Gemma4UnifiedForConditionalGeneration(runtime::Runtime &runtime,
                                             std::shared_ptr<config::ModelConfig> config, const engine::distributed::RankInfo &rank,
                                             backends::AttentionBackend backend, const layers::moe::EPConfig &)
    : geometry_(create_config(config)->get_config_json()) {
    validate_runtime_construction(config, runtime, rank);
    if (rank.world_size != 1 || backend != backends::AttentionBackend::STATIC_ATTN
        || config->get_dtype() != runtime::DataType::kBFloat16
        || config->get_kv_cache_dtype() != runtime::DataType::kBFloat16) {
        throw std::invalid_argument("Gemma 4 Unified requires one device, static attention and BF16 weights and cache.");
    }
    if (runtime.device().type() != runtime::Device::Type::kMars) {
        throw std::invalid_argument("Gemma 4 Unified requires the Mars device provider.");
    }
    model_config_ = std::move(config);
    bind_checkpoint(runtime);
}

void Model::reset_cache(const cache::CacheConfig *config, global_state::ForwardContext &context,
                        backends::AttentionBackend backend, const engine::distributed::RankInfo &rank) {
    if (!config) {
        InfinilmModel::reset_cache(nullptr, context, backend, rank);
        return;
    }
    const auto *layout = dynamic_cast<const cache::StaticKVCacheConfig *>(config);
    if (!layout || layout->max_batch_size() != 1 || backend != backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument("Gemma 4 Unified requires a single-row static cache.");
    }
    auto &runtime = context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    auto capacity = layout->max_cache_len();
    if (capacity == 0 || capacity == std::numeric_limits<size_t>::max()) {
        capacity = geometry_.max_positions;
    }
    if (capacity > geometry_.max_positions) {
        throw std::invalid_argument("Cache length exceeds maximum positions.");
    }
    std::vector<runtime::Tensor> next;
    for (const auto &layer : geometry_.layers) {
        next.push_back(runtime::Tensor::empty(runtime, {2, 1, layer.kv_heads, capacity, layer.head_dim},
                                              model_config_->get_kv_cache_dtype()));
    }
    cache_config_ = config->unique_copy();
    context.kv_cache_vec = std::move(next);
}
} // namespace infinilm::models::gemma4_unified

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4_unified, infinilm::models::gemma4_unified::Gemma4UnifiedForConditionalGeneration,
    infinilm::models::gemma4_unified::create_config);
}
