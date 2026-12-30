#pragma once

#include "gemma4_unified_kernels.hpp"
#include <cstddef>
#include <nlohmann/json.hpp>
#include <vector>

namespace infinilm::models::gemma4_unified {

struct AttentionConfig {
    size_t query_heads;
    size_t kv_heads;
    size_t head_dim;
    size_t window;
    bool reuse_key_projection;
    double theta;
    size_t rotary_dim;
    kernels::RotaryFrequencies frequencies;
};

struct UnifiedConfig {
    size_t hidden_size;
    size_t intermediate_size;
    size_t vocab_size;
    size_t max_positions;
    double rms_norm_eps;
    double logit_cap;
    size_t image_patch_size;
    size_t audio_samples_per_token;
    double vision_rms_eps, audio_rms_eps;
    int64_t pad_token_id;
    bool bidirectional_vision;
    std::vector<AttentionConfig> layers;

    explicit UnifiedConfig(const nlohmann::json &root);
};

} // namespace infinilm::models::gemma4_unified
