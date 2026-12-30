"""Compare HPCC static-cache attention against the HF rotary and eager path."""

import json
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    "kv_heads,width,window,rotary,theta",
    [(8, 256, 1024, 256, 10000.0), (1, 512, 0, 128, 1000000.0)],
)
def test_attention(kv_heads, width, window, rotary, theta):
    import _gemma4_probe
    import torch
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    torch.manual_seed(20261224)
    length = 2052
    options = dict(device="cuda:0", dtype=torch.bfloat16)
    pos = torch.arange(length, device="cuda:0")
    freq = torch.zeros(width // 2, device=pos.device)
    freq[: rotary // 2] = 1.0 / (
        theta ** (torch.arange(0, rotary, 2, device=pos.device).float() / width)
    )
    angle = torch.outer(pos.float(), freq).repeat(1, 2)[None]
    cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
    q = torch.randn(length, 16, width, **options) * 0.25
    k = torch.randn(length, kv_heads, width, **options) * 0.25
    v = torch.randn_like(k)
    keys = apply_rotary_pos_emb(k[None], cos, sin, unsqueeze_dim=2).transpose(1, 2)
    queries = apply_rotary_pos_emb(q[None], cos, sin, unsqueeze_dim=2).transpose(1, 2)
    cache = torch.empty(2, kv_heads, length, width, **options)
    output = torch.empty_like(q)
    module = SimpleNamespace(num_key_value_groups=16 // kv_heads, training=False)
    start = 0
    for end in [1023, 1024, 1025, 1026, 1027, 1028, 1029, 2048, 2049, 2050, 2051, 2052]:
        _gemma4_probe.attention(
            torch.cuda.current_stream().cuda_stream,
            q[start:].data_ptr(),
            k[start:].data_ptr(),
            v[start:].data_ptr(),
            pos[start:].data_ptr(),
            cache.data_ptr(),
            output[start:].data_ptr(),
            end - start,
            16,
            kv_heads,
            width,
            length,
            window,
            rotary,
            theta,
        )
        delta = pos[start:end, None] - pos[None, :end]
        visible = (delta >= 0) & ((delta < window) if window else True)
        mask = torch.zeros_like(delta, dtype=q.dtype).masked_fill_(
            ~visible, float("-inf")
        )
        expected, _ = eager_attention_forward(
            module,
            queries[:, :, start:end],
            keys[:, :, :end],
            v[:end].transpose(0, 1)[None],
            mask[None, None],
            scaling=1.0,
        )
        actual = output[start:end]
        error = (actual.float() - expected[0].float()).norm() / expected.float().norm()
        print(
            json.dumps(
                dict(width=width, start=start, end=end, relative_l2=error.item())
            )
        )
        assert error.item() < 0.01
        torch.testing.assert_close(
            cache[1, :, start:end], v[start:end].transpose(0, 1), rtol=0, atol=0
        )
        start = end


@pytest.mark.parametrize(
    "width,window,rotary,theta", [(256, 1024, 256, 10000.0), (512, 0, 128, 1000000.0)]
)
def test_visibility(width, window, rotary, theta):
    import _gemma4_probe
    import torch

    # Equal scores. At position 1024 the local window starts at position 1.
    options = dict(device="cuda:0", dtype=torch.bfloat16)
    q = torch.zeros(1, 16, width, **options)
    k = torch.zeros(1, 1, width, **options)
    v = torch.zeros_like(k)
    cache = torch.zeros(2, 1, 1025, width, **options)
    cache[1, 0, 0, 0] = 1024
    cache[1, 0, 1, 1] = 1024
    pos = torch.tensor([1024], device="cuda:0")
    output = torch.empty_like(q)
    _gemma4_probe.attention(
        torch.cuda.current_stream().cuda_stream,
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        pos.data_ptr(),
        cache.data_ptr(),
        output.data_ptr(),
        1,
        16,
        1,
        width,
        1025,
        window,
        rotary,
        theta,
    )
    expected = torch.zeros_like(q)
    expected[:, :, 0] = 0 if window else 1
    expected[:, :, 1] = 1
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("spans", [[(1, 4)], [(1, 4), (5, 10)]])
def test_visual_visibility(spans):
    """Compare every query/key pair with the HF masks, including audio and text."""
    import _gemma4_probe
    import torch
    from transformers.models.gemma4_unified.configuration_gemma4_unified import (
        Gemma4UnifiedTextConfig,
    )
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        create_masks_for_vision_model,
        get_block_sequence_ids_for_mask,
    )

    # A short window tests both boundaries even inside the second image.
    config = Gemma4UnifiedTextConfig(sliding_window=4)
    config._attn_implementation = "eager"
    device = "cuda:0"
    length = spans[-1][1] + 4
    types = torch.zeros(1, length, dtype=torch.long, device=device)
    types[0, -3:-1] = 3
    visual_end = torch.zeros(length, dtype=torch.int32, device=device)
    for start, end in spans:
        types[0, start:end] = 1
        visual_end[start:end] = end

    pos = torch.arange(length, device=device)
    masks = create_masks_for_vision_model(
        config,
        torch.zeros(1, length, 1, device=device, dtype=torch.bfloat16),
        torch.ones_like(types),
        None,
        pos[None],
        get_block_sequence_ids_for_mask(types, device),
    )
    for name, width, window, rotary, theta in [
        ("sliding_attention", 256, config.sliding_window, 256, 10000.0),
        ("full_attention", 512, 0, 128, 1000000.0),
    ]:
        # Equal scores and one-hot values expose the complete attention matrix.
        qk = torch.zeros(length, 1, width, device=device, dtype=torch.bfloat16)
        v = torch.eye(length, width, dtype=qk.dtype).to(device)
        cache = torch.empty(2, 1, length, width, device=device, dtype=qk.dtype)
        output = torch.empty_like(qk)
        _gemma4_probe.attention(
            torch.cuda.current_stream().cuda_stream,
            qk.data_ptr(),
            qk.data_ptr(),
            v.data_ptr(),
            pos.data_ptr(),
            cache.data_ptr(),
            output.data_ptr(),
            length,
            1,
            1,
            width,
            length,
            window,
            rotary,
            theta,
            visual_end=visual_end.data_ptr(),
        )
        mask = masks[name][0, 0]
        visible = mask if mask.dtype == torch.bool else mask == 0
        expected = visible.float() / visible.sum(-1, keepdim=True)
        torch.testing.assert_close(
            output[:, 0, :length], expected.bfloat16(), atol=0, rtol=0
        )


@pytest.mark.parametrize(
    "width,rotary,theta", [(256, 256, 10000.0), (512, 128, 1000000.0)]
)
def test_last_rotary_position(width, rotary, theta):
    import _gemma4_probe
    import torch

    options = dict(device="cuda:0", dtype=torch.bfloat16)
    pos = torch.tensor([262143], device="cuda:0")
    q = torch.zeros(1, 1, width, **options)
    k = torch.ones_like(q)
    k[..., width // 2 :] = 0
    out = torch.empty_like(q)
    cache = torch.empty(2, 1, 262144, width, **options)
    # Restrict visibility to the written slot to isolate rotary coordinates.
    _gemma4_probe.attention(
        torch.cuda.current_stream().cuda_stream,
        q.data_ptr(),
        k.data_ptr(),
        k.data_ptr(),
        pos.data_ptr(),
        cache.data_ptr(),
        out.data_ptr(),
        1,
        1,
        1,
        width,
        262144,
        1,
        rotary,
        theta,
    )
    angle = torch.zeros(width // 2, device=pos.device)
    angle[: rotary // 2] = pos.float() * (
        1.0 / (theta ** (torch.arange(0, rotary, 2, device=pos.device).float() / width))
    )
    expected = torch.cat([angle.cos(), angle.sin()]).bfloat16()
    torch.testing.assert_close(cache[0, 0, -1], expected, atol=0.02, rtol=0)
    torch.testing.assert_close(out, k, atol=0, rtol=0)


@pytest.mark.parametrize(
    "layer,width,rotary,theta", [(0, 256, 256, 10000.0), (5, 512, 128, 1000000.0)]
)
def test_rotated_projections(layer, width, rotary, theta):
    """Probe the shared rotate function through the key cache on captured Q and K."""
    import os
    from pathlib import Path

    import _gemma4_probe
    import numpy as np
    import torch
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        apply_rotary_pos_emb,
    )

    path = Path(os.environ.get("TRACE_DIR", os.environ["RUN"])) / "prefill"
    for key, heads in (("q", 16), ("k", 8 if layer == 0 else 1)):
        raw = np.fromfile(path / f"{layer}-{key}", dtype=np.uint16)
        x = torch.from_numpy(raw).view(torch.bfloat16).reshape(-1, heads, width).cuda()
        length = x.size(0)
        pos = torch.arange(length, device=x.device)
        inv = torch.zeros(width // 2, device=x.device)
        inv[: rotary // 2] = 1.0 / (
            theta ** (torch.arange(0, rotary, 2, device=x.device).float() / width)
        )
        angles = torch.outer(pos.float(), inv).repeat(1, 2)[None]
        expected = apply_rotary_pos_emb(
            x[None], angles.cos().bfloat16(), angles.sin().bfloat16(), unsqueeze_dim=2
        )[0]
        cache = torch.empty(2, heads, length, width, dtype=x.dtype, device=x.device)
        out = torch.empty_like(x)
        _gemma4_probe.attention(
            torch.cuda.current_stream().cuda_stream,
            x.data_ptr(),
            x.data_ptr(),
            x.data_ptr(),
            pos.data_ptr(),
            cache.data_ptr(),
            out.data_ptr(),
            length,
            heads,
            heads,
            width,
            length,
            1,
            rotary,
            theta,
        )
        actual = cache[0].transpose(0, 1)
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        print(layer, key, error.item())
        assert error.item() < 0.01
