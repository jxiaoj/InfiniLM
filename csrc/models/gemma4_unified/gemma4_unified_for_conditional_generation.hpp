#pragma once
#include "../infinilm_model.hpp"
#include "../models_registry.hpp"
#include "gemma4_unified_config.hpp"

namespace infinilm::models::gemma4_unified {

struct DecoderWeights {
    runtime::Tensor input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm;
    runtime::Tensor q, k, v, o, q_norm, k_norm;
    runtime::Tensor gate, up, down, scalar;
};

class Gemma4UnifiedForConditionalGeneration final : public InfinilmModel {
public:
    Gemma4UnifiedForConditionalGeneration(runtime::Runtime &runtime,
                                          std::shared_ptr<config::ModelConfig> config, const engine::distributed::RankInfo &rank,
                                          backends::AttentionBackend backend, const layers::moe::EPConfig &ep);
    Output forward(const Input &input, global_state::ForwardContext &context) const override;
    void reset_cache(const cache::CacheConfig *cache, global_state::ForwardContext &context,
                     backends::AttentionBackend backend, const engine::distributed::RankInfo &rank) override;

private:
    struct LayerNorm {
        runtime::Tensor weight, bias;
    };
    struct {
        LayerNorm patch_ln1, patch_ln2, pos_norm;
        runtime::Tensor dense, bias, position, projection;
    } vision_;
    runtime::Tensor audio_projection_;
    UnifiedConfig geometry_;
    runtime::Tensor embedding_, final_norm_;
    std::vector<DecoderWeights> layers_;
    void bind_checkpoint(runtime::Runtime &runtime);
    void merge_media(runtime::Runtime &runtime, const Input &input, const runtime::Tensor &embeddings) const;
};
} // namespace infinilm::models::gemma4_unified
