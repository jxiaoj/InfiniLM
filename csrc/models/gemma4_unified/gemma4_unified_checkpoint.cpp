#include "gemma4_unified_for_conditional_generation.hpp"

namespace infinilm::models::gemma4_unified {

void Gemma4UnifiedForConditionalGeneration::bind_checkpoint(runtime::Runtime &runtime) {
    const auto bind = [&](const std::string &name, const runtime::Shape &shape) {
        return bind_weight(name, weights::Weight(runtime, shape, model_config_->get_dtype()));
    };
    const auto hidden = geometry_.hidden_size;
    const auto intermediate = geometry_.intermediate_size;
    const std::string prefix = "model.language_model.";
    // The checkpoint ties the output projection to this same physical tensor.
    embedding_ = bind(prefix + "embed_tokens.weight", {geometry_.vocab_size, hidden});
    final_norm_ = bind(prefix + "norm.weight", {hidden});
    layers_.resize(geometry_.layers.size());
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto &spec = geometry_.layers[i];
        auto &w = layers_[i];
        const auto layer = prefix + "layers." + std::to_string(i) + ".";
        const auto attention = layer + "self_attn.";
        const auto q_width = spec.head_dim * spec.query_heads;
        const auto kv_width = spec.head_dim * spec.kv_heads;
        w.input_norm = bind(layer + "input_layernorm.weight", {hidden});
        w.post_attention_norm = bind(layer + "post_attention_layernorm.weight", {hidden});
        w.pre_ffn_norm = bind(layer + "pre_feedforward_layernorm.weight", {hidden});
        w.post_ffn_norm = bind(layer + "post_feedforward_layernorm.weight", {hidden});
        w.q = bind(attention + "q_proj.weight", {q_width, hidden});
        w.k = bind(attention + "k_proj.weight", {kv_width, hidden});
        if (!spec.reuse_key_projection) {
            w.v = bind(attention + "v_proj.weight", {kv_width, hidden});
        }
        w.o = bind(attention + "o_proj.weight", {hidden, q_width});
        w.q_norm = bind(attention + "q_norm.weight", {spec.head_dim});
        w.k_norm = bind(attention + "k_norm.weight", {spec.head_dim});
        w.gate = bind(layer + "mlp.gate_proj.weight", {intermediate, hidden});
        w.up = bind(layer + "mlp.up_proj.weight", {intermediate, hidden});
        w.down = bind(layer + "mlp.down_proj.weight", {hidden, intermediate});
        w.scalar = bind(layer + "layer_scalar", {1});
    }
    // The checkpoint uses the original vision_embedder and embed_vision prefixes.
    const auto &root = model_config_->get_config_json();
    const auto &vision = root.at("vision_config");
    const size_t dim = vision.at("mm_embed_dim").get<size_t>();
    const size_t patch = 3 * geometry_.image_patch_size * geometry_.image_patch_size;
    audio_projection_ = bind("model.embed_audio.embedding_projection.weight", {hidden, geometry_.audio_samples_per_token});
    vision_.projection = bind("model.embed_vision.embedding_projection.weight", {hidden, dim});
    const std::string image = "model.vision_embedder.";
    vision_.dense = bind(image + "patch_dense.weight", {dim, patch});
    vision_.bias = bind(image + "patch_dense.bias", {dim});
    vision_.position = bind(image + "pos_embedding", {vision.at("mm_posemb_size").get<size_t>(), 2, dim});
    const auto layer_norm = [&](const std::string &name, size_t width) {
        return LayerNorm{bind(image + name + ".weight", {width}), bind(image + name + ".bias", {width})};
    };
    vision_.patch_ln1 = layer_norm("patch_ln1", patch);
    vision_.patch_ln2 = layer_norm("patch_ln2", dim);
    vision_.pos_norm = layer_norm("pos_norm", dim);
}
} // namespace infinilm::models::gemma4_unified
