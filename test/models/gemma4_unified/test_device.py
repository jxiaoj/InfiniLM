"""Inspect the installed Mars provider using the contest build profile."""

import pytest


def test_mars_provider():
    import infini.ops as ops
    import torch

    for op in (ops.Embedding, ops.Gemm, ops.Argmax):
        active = op.active_implementation_indices("mars")
        print(op.__name__, active)
        assert 0 in active
    assert not ops.Cast.active_implementation_indices("mars")
    source = torch.ones(4, device="cuda", dtype=torch.float32)
    out = torch.empty_like(source, dtype=torch.bfloat16)
    with pytest.raises(
        (ValueError, RuntimeError), match="implementation|support|available"
    ):
        ops.cast(source, out, stream=torch.cuda.current_stream().cuda_stream)
