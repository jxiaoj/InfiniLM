"""Inspect completed logits only. No inspected tensor feeds a model operation."""

import ctypes
import json
import os
from pathlib import Path

import numpy as np


def inspect_logits(logits):
    from infinilm import _core as core

    assert logits.device.type == "mars" and logits.dtype == core.bfloat16
    assert logits.is_contiguous()
    host = logits.to("cpu")
    bits = np.frombuffer(
        ctypes.string_at(host.data_ptr(), host.numel() * 2), dtype=np.uint16
    )
    return (bits.astype(np.uint32) << 16).view(np.float32)


def forward(model, ids, past, **media):
    from infinilm import _core as core

    def i32(values):
        return core.from_list(values, dtype=core.int32)

    end = past + len(ids)
    result = model.forward_raw(
        core.from_list([ids], dtype=core.int64),
        position_ids=core.from_list([list(range(past, end))], dtype=core.int64),
        past_kv_lengths=i32([past]),
        total_kv_lengths=i32([end]),
        input_offsets=i32([0, len(ids)]),
        cu_seqlens=i32([0, end]),
        sample_all_positions=False,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        **media,
    )
    logits = inspect_logits(result["logits"])
    assert np.isfinite(logits).all()
    assert int(result["output_ids"].to_numpy()[0]) == int(logits.argmax())
    return logits


def cases(inputs):
    first = inputs[0]["input_ids"]
    forced = [token for item in inputs[1:] for token in item["input_ids"]][:32]
    assert len(forced) == 32
    return first, forced


def reference(model_dir, run):
    import torch
    from transformers import Gemma4UnifiedForConditionalGeneration

    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    inputs = json.loads((run / "inputs.json").read_bytes())
    prefix, forced = cases(inputs)
    rows = []
    with torch.inference_mode():
        for step in range(33):
            ids = torch.tensor([prefix + forced[:step]], device="cuda")
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
            rows.append(logits[0, -1].float().cpu().numpy())
    np.save(run / "hf-prefix.npy", np.stack(rows))


def test_cache():
    from infinilm import _core as core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    run = Path(os.environ["RUN"])
    directory = os.environ["MODEL_DIR"]
    inputs = json.loads((run / "inputs.json").read_bytes())
    prefix, forced = cases(inputs)
    oracle = np.load(run / "hf-prefix.npy")
    engine = InferEngine(
        directory,
        device=core.device("mars", 0),
        cache_config=StaticKVCacheConfig(1, 4096),
    )
    load_model_state_dict_by_file(engine, directory, engine.dtype)
    cached = [forward(engine, prefix, 0)]
    for index, token in enumerate(forced):
        cached.append(forward(engine, [token], len(prefix) + index))
    recomputed = []
    for step in range(33):
        engine.reset_cache(StaticKVCacheConfig(1, 4096))
        recomputed.append(forward(engine, prefix + forced[:step], 0))
    actual = np.stack(cached)
    full = np.stack(recomputed)
    assert actual.shape == full.shape == oracle.shape == (33, 262144)
    summary = {}
    for name, target in (("hf", oracle), ("full", full)):
        difference = actual - target
        rel = np.linalg.norm(difference, axis=1) / np.maximum(
            np.linalg.norm(target, axis=1), 1e-12
        )
        summary[name] = dict(
            relative_l2=rel.tolist(),
            max_abs=np.abs(difference).max(axis=1).tolist(),
            disagreements=np.flatnonzero(actual.argmax(1) != target.argmax(1)).tolist(),
            top5=np.argsort(target[0])[-5:][::-1].tolist(),
        )
    (run / "cache.json").write_text(json.dumps(summary, indent=2))
    forward(engine, inputs[1]["input_ids"], 0)
    np.testing.assert_array_equal(forward(engine, prefix, 0), cached[0])
    for name, metrics in summary.items():
        assert not metrics["disagreements"], (name, metrics["disagreements"])


if __name__ == "__main__":
    reference(os.environ["MODEL_DIR"], Path(os.environ["RUN"]))


def test_window_decode():
    """Compare incremental and full-prefix predictions across the local boundary."""
    from infinilm import _core as core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    run = Path(os.environ["RUN"])
    directory = os.environ["MODEL_DIR"]
    inputs = json.loads((run / "inputs.json").read_bytes())
    ids = [token for item in inputs for token in item["input_ids"]]
    ids = (ids * (2052 // len(ids) + 1))[:2052]
    engine = InferEngine(
        directory,
        device=core.device("mars", 0),
        cache_config=StaticKVCacheConfig(1, 4096),
    )
    load_model_state_dict_by_file(engine, directory, engine.dtype)
    results = []
    full = {}
    for start in (1023, 1024, 1025, 2048):
        for end in range(start + 1, start + 5):
            if end not in full:
                engine.reset_cache(StaticKVCacheConfig(1, 4096))
                full[end] = forward(engine, ids[:end], 0)
        engine.reset_cache(StaticKVCacheConfig(1, 4096))
        forward(engine, ids[:start], 0)
        for end in range(start + 1, start + 5):
            actual = forward(engine, ids[end - 1 : end], end - 1)
            expected = full[end]
            results.append(
                dict(
                    start=start,
                    end=end,
                    cached=int(actual.argmax()),
                    full=int(expected.argmax()),
                    relative_l2=float(
                        np.linalg.norm(actual - expected) / np.linalg.norm(expected)
                    ),
                )
            )
            (run / "windows.json").write_text(json.dumps(results, indent=2))
    assert all(row["cached"] == row["full"] for row in results), results
