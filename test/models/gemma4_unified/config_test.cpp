#include "gemma4_unified_config.hpp"

#include <fstream>
#include <stdexcept>

using infinilm::models::gemma4_unified::UnifiedConfig;

int main(int argc, char **argv) {
    if (argc != 2) {
        return 2;
    }
    const auto root = nlohmann::json::parse(std::ifstream(argv[1]));
    const UnifiedConfig config(root);
    if (config.layers.size() != 48 || config.hidden_size != 3840 || config.max_positions != 262144
        || !config.bidirectional_vision || config.image_patch_size != 48 || config.audio_samples_per_token != 640) {
        throw std::runtime_error("Unexpected Unified 12B dimensions.");
    }
    for (size_t i = 0; i < config.layers.size(); ++i) {
        const auto &layer = config.layers[i];
        const bool full = i % 6 == 5;
        if (layer.query_heads != 16 || layer.kv_heads != (full ? 1u : 8u)
            || layer.head_dim != (full ? 512u : 256u) || layer.rotary_dim != (full ? 128u : 256u)
            || layer.window != (full ? 0u : 1024u) || layer.theta != (full ? 1000000 : 10000)
            || layer.reuse_key_projection != full) {
            throw std::runtime_error("Unexpected Unified 12B attention parameters.");
        }
    }
    auto swapped = root;
    auto &types = swapped["text_config"]["layer_types"];
    types[0].swap(types[5]);
    if (UnifiedConfig(swapped).layers.front().window != 0) {
        throw std::runtime_error("Ignored explicit layer order.");
    }
    const auto reject = [&](const char *path, const nlohmann::json &value) {
        auto invalid = root;
        invalid.at(nlohmann::json::json_pointer(path)) = value;
        try {
            const UnifiedConfig parsed(invalid);
        } catch (const std::invalid_argument &) {
            return;
        }
        throw std::runtime_error(std::string("Invalid configuration accepted at ") + path);
    };
    reject("/model_type", "gemma4");
    reject("/text_config/num_hidden_layers", 47);
    reject("/text_config/layer_types/2", "other");
    reject("/text_config/num_key_value_heads", 3);
    reject("/text_config/num_global_key_value_heads", 0);
    reject("/text_config/rope_parameters/full_attention/partial_rotary_factor", 1.5);
    reject("/text_config/enable_moe_block", true);
    reject("/text_config/hidden_size_per_layer_input", 64);
}
