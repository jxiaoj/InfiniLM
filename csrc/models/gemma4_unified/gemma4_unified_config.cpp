#include "gemma4_unified_config.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4_unified {
namespace {
using Json = nlohmann::json;

size_t dimension(const Json &config, const char *name) {
    const auto &value = config.at(name);
    if (!value.is_number_integer() || value.get<int64_t>() <= 0) {
        throw std::invalid_argument(std::string("Expected a positive integer for `") + name + "`.");
    }
    return value.get<size_t>();
}

double positive(const Json &config, const char *name) {
    const auto value = config.at(name).get<double>();
    if (!std::isfinite(value) || value <= 0) {
        throw std::invalid_argument(std::string("Invalid value for `") + name + "`.");
    }
    return value;
}

AttentionConfig attention_config(const Json &text, bool full) {
    const auto &rope = text.at("rope_parameters").at(full ? "full_attention" : "sliding_attention");
    if (rope.at("rope_type") != (full ? "proportional" : "default")) {
        throw std::invalid_argument("Unsupported Gemma 4 Unified rotary embedding type.");
    }
    const auto q = dimension(text, "num_attention_heads");
    const auto kv = dimension(text, full ? "num_global_key_value_heads" : "num_key_value_heads");
    const auto dim = dimension(text, full ? "global_head_dim" : "head_dim");
    const double factor = full ? positive(rope, "partial_rotary_factor") : 1.0;
    const double rotary = dim * factor;
    if (q % kv || dim > 512 || dim % 2 || factor > 1 || rotary < 2 || std::fmod(rotary, 2.0) != 0) {
        throw std::invalid_argument("Invalid Gemma 4 Unified attention or rotary dimensions.");
    }
    AttentionConfig spec{q, kv, dim, full ? 0 : dimension(text, "sliding_window"), full && text.at("attention_k_eq_v").get<bool>(), positive(rope, "rope_theta"), static_cast<size_t>(rotary), {}};
    const auto count = spec.rotary_dim / 2;
    if (rope.contains("inv_freq")) {
        const auto &values = rope.at("inv_freq");
        if (!values.is_array() || values.size() != count) {
            throw std::invalid_argument("Unexpected number of RoPE frequencies.");
        }
        for (size_t i = 0; i < count; ++i) {
            const float value = values.at(i).get<float>();
            if (!std::isfinite(value) || value <= 0) {
                throw std::invalid_argument("Invalid RoPE inverse frequency.");
            }
            spec.frequencies.values[i] = value;
        }
    } else {
        for (size_t i = 0; i < count; ++i) {
            spec.frequencies.values[i] = 1.f / std::pow(static_cast<float>(spec.theta), 2.f * i / dim);
        }
    }
    return spec;
}
} // namespace

UnifiedConfig::UnifiedConfig(const nlohmann::json &root) {
    if (root.at("model_type") != "gemma4_unified") {
        throw std::invalid_argument("Expected `gemma4_unified`.");
    }
    const auto &text = root.at("text_config");
    const auto &vision = root.at("vision_config");
    const auto &audio = root.at("audio_config");
    if (text.at("model_type") != "gemma4_unified_text" || vision.at("model_type") != "gemma4_unified_vision"
        || audio.at("model_type") != "gemma4_unified_audio") {
        throw std::invalid_argument("Invalid Gemma 4 Unified submodel type.");
    }
    if (text.at("enable_moe_block") != false || text.at("hidden_size_per_layer_input") != 0
        || text.at("num_kv_shared_layers") != 0 || text.at("hidden_activation") != "gelu_pytorch_tanh"
        || text.at("tie_word_embeddings") != true || root.at("tie_word_embeddings") != true) {
        throw std::invalid_argument("Unsupported Gemma 4 Unified decoder configuration.");
    }
    hidden_size = dimension(text, "hidden_size");
    intermediate_size = dimension(text, "intermediate_size");
    vocab_size = dimension(text, "vocab_size");
    max_positions = dimension(text, "max_position_embeddings");
    rms_norm_eps = positive(text, "rms_norm_eps");
    logit_cap = positive(text, "final_logit_softcapping");
    image_patch_size = dimension(vision, "model_patch_size");
    audio_samples_per_token = dimension(audio, "audio_samples_per_token");
    vision_rms_eps = positive(vision, "rms_norm_eps");
    audio_rms_eps = positive(audio, "rms_norm_eps");
    pad_token_id = text.at("pad_token_id").get<int64_t>();
    if (pad_token_id < 0 || static_cast<size_t>(pad_token_id) >= vocab_size
        || dimension(audio, "audio_embed_dim") != audio_samples_per_token
        || dimension(audio, "output_proj_dims") != audio_samples_per_token
        || dimension(vision, "output_proj_dims") != dimension(vision, "mm_embed_dim")) {
        throw std::invalid_argument("Invalid Gemma 4 Unified media dimensions or padding ID.");
    }
    const auto &mode = text.at("use_bidirectional_attention");
    if (!mode.is_null() && mode != "vision") {
        throw std::invalid_argument("Unsupported bidirectional attention mode.");
    }
    bidirectional_vision = mode == "vision";
    const auto &types = text.at("layer_types");
    if (!types.is_array() || types.size() != dimension(text, "num_hidden_layers")) {
        throw std::invalid_argument("Invalid Gemma 4 Unified layer count.");
    }
    const auto sliding = attention_config(text, false);
    const auto full = attention_config(text, true);
    layers.reserve(types.size());
    for (const auto &type : types) {
        if (type != "sliding_attention" && type != "full_attention") {
            throw std::invalid_argument("Unknown Gemma 4 Unified attention layer type.");
        }
        layers.push_back(type == "full_attention" ? full : sliding);
    }
}
} // namespace infinilm::models::gemma4_unified
