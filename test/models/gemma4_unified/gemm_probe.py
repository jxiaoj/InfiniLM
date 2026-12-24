"""Isolate row-count effects on Mars BF16 GEMM using identical last-row data."""

import json
import os
from pathlib import Path

import infini.ops
import numpy as np
import torch
from safetensors import safe_open

run = Path(os.environ["RUN"])
model = Path(os.environ["MODEL_DIR"])
results = {}
with safe_open(model / "model.safetensors", framework="pt", device="cuda:0") as weights:
    for name, source in (
        ("self_attn.k_proj", "norm"),
        ("self_attn.q_proj", "norm"),
        ("self_attn.o_proj", "attention"),
    ):
        w = weights.get_tensor("model.language_model.layers.0." + name + ".weight")
        x = (
            torch.from_numpy(
                np.fromfile(run / "recompute" / f"0-{source}", dtype=np.uint16)
            )
            .view(torch.bfloat16)
            .reshape(-1, w.size(1))
            .cuda()
        )

        def project(n):
            a = x[-n:]
            y = torch.empty(n, w.size(0), device=w.device, dtype=w.dtype)
            infini.ops.gemm(
                a,
                w,
                None,
                1.0,
                0.0,
                0,
                1,
                y,
                stream=torch.cuda.current_stream().cuda_stream,
                implementation_index=0,
            )
            return y[-1].float()

        full = project(len(x))
        results[name] = {}
        for n in sorted({1, 2, 4, 8, 16, len(x)}):
            if n > len(x):
                continue
            y = project(n)
            results[name][n] = dict(
                different=int((y != full).sum()),
                max_abs=float((y - full).abs().max()),
                relative_l2=float((y - full).norm() / full.norm()),
            )
print(json.dumps(results))
(run / "gemm.json").write_text(json.dumps(results, indent=2))
