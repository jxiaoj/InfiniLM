"""Probe eager BF16 attention geometry on the accelerator before native integration."""

import json

import torch
import torch.nn.functional as F


def probe(kv_heads, dim, window):
    length = 1025
    options = {"device": "cuda:0", "dtype": torch.bfloat16}
    x = torch.randn((1, length + 1, 3840), **options)
    weights = torch.randn((kv_heads * dim, 3840), **options) / 64
    raw = F.linear(x, weights).view(1, length + 1, kv_heads, dim).transpose(1, 2)
    q = torch.randn((1, 16, length + 1, dim), **options)
    k = F.rms_norm(raw.float(), (dim,), eps=1e-6).to(raw.dtype)
    v = F.rms_norm(
        (raw if not window else torch.randn_like(raw)).float(), (dim,), eps=1e-6
    ).to(raw.dtype)
    cache = torch.empty((2, 1, kv_heads, length + 1, dim), **options)
    cache[0, :, :, :length].copy_(k[:, :, :length])
    cache[1, :, :, :length].copy_(v[:, :, :length])

    def attend(query, state, start):
        keys, values = state.unbind()
        pos = torch.arange(keys.size(2), device=query.device)
        delta = pos[start:, None] - pos[None, :]
        mask = delta >= 0
        if window:
            mask &= delta < window
        scores = query @ keys.repeat_interleave(16 // kv_heads, dim=1).transpose(2, 3)
        scores.masked_fill_(~mask, float("-inf"))
        probs = scores.softmax(-1, dtype=torch.float32).to(query.dtype)
        return probs @ values.repeat_interleave(16 // kv_heads, dim=1)

    prefill = attend(q[:, :, :length], cache[:, :, :, :length], 0)
    cache[0, :, :, length:].copy_(k[:, :, length:])
    cache[1, :, :, length:].copy_(v[:, :, length:])
    decode = attend(q[:, :, length:], cache, length)
    reference = attend(q, torch.stack([k, v]), 0)
    for tensor in (raw, q, k, v, cache, prefill, decode, reference):
        assert tensor.device == x.device and tensor.dtype == torch.bfloat16
    error = (
        (torch.cat([prefill, decode], dim=2).float() - reference.float()).abs().max()
    )
    torch.cuda.synchronize()
    print(
        json.dumps(
            dict(
                device=torch.cuda.get_device_name(),
                kv_heads=kv_heads,
                head_dim=dim,
                window=window,
                cache=list(cache.shape),
                max_abs=error.item(),
            )
        ),
        flush=True,
    )
    torch.testing.assert_close(torch.cat([prefill, decode], dim=2), reference)


if __name__ == "__main__":
    torch.manual_seed(20261224)
    with torch.inference_mode():
        probe(8, 256, 1024)
        probe(1, 512, 0)
