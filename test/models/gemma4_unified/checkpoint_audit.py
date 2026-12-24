"""Check the Unified BF16 checkpoint header without allocating model weights."""

import argparse
import json
from pathlib import Path


def expected_shapes(config):
    if config["model_type"] != "gemma4_unified":
        raise ValueError("Expected a Gemma 4 Unified configuration.")
    t = config["text_config"]
    h = t["hidden_size"]
    m = t["intermediate_size"]
    if len(t["layer_types"]) != t["num_hidden_layers"]:
        raise ValueError("Invalid layer count.")
    if not t["tie_word_embeddings"] or t["num_kv_shared_layers"]:
        raise ValueError("Unsupported embedding or cross-layer sharing mode.")
    prefix = "model.language_model."
    shapes = {
        prefix + "embed_tokens.weight": [t["vocab_size"], h],
        prefix + "norm.weight": [h],
    }
    for index, kind in enumerate(t["layer_types"]):
        if kind not in ("sliding_attention", "full_attention"):
            raise ValueError(f"Unknown layer type: {kind}")
        full = kind == "full_attention"
        d = t["global_head_dim" if full else "head_dim"]
        kv = t["num_global_key_value_heads" if full else "num_key_value_heads"]
        q = t["num_attention_heads"]
        if min(d, kv, q) <= 0 or q % kv:
            raise ValueError("Invalid attention geometry.")
        layer = f"{prefix}layers.{index}."
        for name in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            shapes[layer + name + "_layernorm.weight"] = [h]
        shapes[layer + "layer_scalar"] = [1]
        for name in ("gate", "up"):
            shapes[layer + f"mlp.{name}_proj.weight"] = [m, h]
        shapes[layer + "mlp.down_proj.weight"] = [h, m]
        attn = layer + "self_attn."
        shapes[attn + "q_norm.weight"] = [d]
        shapes[attn + "k_norm.weight"] = [d]
        shapes[attn + "q_proj.weight"] = [q * d, h]
        shapes[attn + "o_proj.weight"] = [h, q * d]
        shapes[attn + "k_proj.weight"] = [kv * d, h]
        if not (full and t["attention_k_eq_v"]):
            shapes[attn + "v_proj.weight"] = [kv * d, h]
    v = config["vision_config"]
    patch = 3 * v["model_patch_size"] ** 2
    dim = v["mm_embed_dim"]
    shapes["model.embed_audio.embedding_projection.weight"] = [
        h,
        config["audio_config"]["audio_embed_dim"],
    ]
    shapes["model.embed_vision.embedding_projection.weight"] = [h, dim]
    base = "model.vision_embedder."
    shapes[base + "patch_dense.weight"] = [dim, patch]
    shapes[base + "patch_dense.bias"] = [dim]
    shapes[base + "pos_embedding"] = [v["mm_posemb_size"], 2, dim]
    for name, width in (("patch_ln1", patch), ("patch_ln2", dim), ("pos_norm", dim)):
        for param in ("weight", "bias"):
            shapes[base + name + "." + param] = [width]
    return shapes


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value
    return result


def audit(config, header):
    expected = expected_shapes(config)
    actual = set(header) - {"__metadata__"}
    missing = sorted(expected.keys() - actual)
    extra = sorted(actual - expected.keys())
    invalid = sorted(
        k
        for k in actual & expected.keys()
        if header[k]["shape"] != expected[k] or header[k]["dtype"] != "BF16"
    )
    if missing or extra or invalid:
        raise ValueError(f"{missing=}, {extra=}, {invalid=}")
    return {
        "text": sorted(k for k in actual if k.startswith("model.language_model.")),
        "media": sorted(k for k in actual if not k.startswith("model.language_model.")),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_bytes())
    with (args.model / "model.safetensors").open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length <= 100_000_000:
            raise ValueError("Invalid safetensors header size.")
        header = json.loads(f.read(length), object_pairs_hook=unique_keys)
    print(json.dumps(audit(config, header), indent=2))
