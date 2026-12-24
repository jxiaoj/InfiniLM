"""Standalone diagnostics. Only the trace build writes intermediate tensors."""

import json
import os
import sys
from pathlib import Path

import numpy as np
from test_cache import cases, forward

run = Path(os.environ["RUN"])
directory = os.environ["MODEL_DIR"]
prefix, forced = cases(json.loads((run / "inputs.json").read_bytes()))


def capture():
    from infinilm import _core as core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    engine = InferEngine(
        directory,
        device=core.device("mars", 0),
        cache_config=StaticKVCacheConfig(1, 4096),
    )
    load_model_state_dict_by_file(engine, directory, engine.dtype)
    for name, ids, past in (
        ("prefill", prefix, 0),
        ("decode", forced[:1], len(prefix)),
        ("recompute", prefix + forced[:1], 0),
    ):
        path = run / name
        path.mkdir(exist_ok=True)
        os.environ["GEMMA_TRACE"] = str(path)
        logits = forward(engine, ids, past)
        np.save(path / "logits.npy", logits)
        assert (path / "47-output").is_file()
        print(name, logits.argmax(), flush=True)


def read(path):
    return (np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def metric(x, y):
    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    return dict(
        count=x.size,
        different=int((x != y).sum()),
        max_abs=float(np.abs(x - y).max()),
        relative_l2=float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-12)),
    )


def compare():
    import torch
    from transformers import Gemma4UnifiedForConditionalGeneration

    results = {}
    for path in sorted((run / "decode").glob("*-*")):
        x = read(path)
        results["incremental/" + path.name] = metric(
            x, read(run / "recompute" / path.name)[-x.size :]
        )
    print(json.dumps(results), flush=True)
    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        directory,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    text = model.model.language_model
    ids = torch.tensor([prefix], device="cuda")
    pos = torch.arange(len(prefix), device="cuda")[None]
    path = run / "prefill"
    with torch.inference_mode():
        hooks = []
        for i in (0, 5, 47):
            layer = text.layers[i]

            def save(module, args, out, i=i):
                for key, tensor in (("input", args[0]), ("output", out)):
                    values = tensor.float().cpu().numpy().flatten()
                    np.save(path / f"hf-{i}-{key}.npy", values)
                    results[f"chain/{i}-{key}"] = metric(
                        read(path / f"{i}-{key}"), values
                    )

            hooks.append(layer.register_forward_hook(save))
        hf = (
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
            .logits[0, -1]
            .float()
            .cpu()
            .numpy()
        )
        for hook in hooks:
            hook.remove()
        logits = np.load(path / "logits.npy")
        results["logits"] = metric(logits, hf)
        for name, scores in (("hf", hf), ("native", logits)):
            top = scores.argsort()[-5:][::-1]
            results[name] = dict(
                top=top.tolist(),
                values=scores[top].tolist(),
                margin=float(scores[top[0]] - scores[top[1]]),
            )
        assert logits.argmax() == hf.argmax()
        for i in (0, 5, 47):
            layer = text.layers[i]
            x = (
                torch.from_numpy(read(path / f"{i}-input"))
                .reshape(1, len(prefix), -1)
                .to("cuda", torch.bfloat16)
            )
            rope = text.rotary_emb(x, pos, text.config.layer_types[i])
            mask = torch.zeros(
                len(prefix), len(prefix), device="cuda", dtype=x.dtype
            ).masked_fill(pos[:, :, None] < pos[:, None, :], float("-inf"))[:, None]
            trace = {}

            def record(key):
                def save(module, args, out):
                    trace[key] = out

                return save

            att = layer.self_attn
            hooks = [
                m.register_forward_hook(record(key))
                for key, m in (
                    ("norm", layer.input_layernorm),
                    ("q", att.q_norm),
                    ("k", att.k_norm),
                    ("v", att.v_norm),
                    ("ffn", layer.post_feedforward_layernorm),
                )
            ]

            def before(module, args):
                trace["attention"] = args[0]

            hooks.append(att.o_proj.register_forward_pre_hook(before))
            trace["output"] = layer(
                x,
                shared_kv_states={},
                position_embeddings=rope,
                attention_mask=mask,
                position_ids=pos,
            )
            for hook in hooks:
                hook.remove()
            for key, out in trace.items():
                results[f"replay/{i}-{key}"] = metric(
                    read(path / f"{i}-{key}"), out.float().cpu().numpy().flatten()
                )
    (run / "layers.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    {"capture": capture, "compare": compare}[sys.argv[1]]()
