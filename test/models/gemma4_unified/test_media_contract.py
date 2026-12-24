"""Record processor contracts only. No multimodal generation is exercised."""

import json
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("kind", ["image", "audio"])
def test_processor_contract(kind):
    import torch
    from PIL import Image
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from transformers import AutoConfig, AutoProcessor
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        create_masks_for_vision_model,
        get_block_sequence_ids_for_mask,
    )

    assets = Path(os.environ.get("ASSETS", "gemma4_eval_package/assets"))
    model = os.environ["MODEL_DIR"]
    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    config = AutoConfig.from_pretrained(model, local_files_only=True)
    config.text_config._attn_implementation = "eager"
    if kind == "image":
        kwargs = {"images": [Image.open(assets / "images/highway.png").convert("RGB")]}
        marker = processor.image_token
        token = config.image_token_id
    else:
        rate, samples = wavfile.read(assets / "audio/bajie.wav")
        assert samples.ndim == 1 and samples.dtype == np.int16
        audio = resample_poly(samples.astype(np.float32) / 32768, 16000, rate)
        kwargs = {"audio": [audio]}
        marker = processor.audio_token
        token = config.audio_token_id
    batch = processor(
        text=[f"Describe {marker} please."], return_tensors="pt", **kwargs
    )
    ids = batch.input_ids[0]
    places = (ids == token).nonzero().flatten()
    assert len(places) > 1 and places.diff().eq(1).all()
    if kind == "audio":
        assert batch.input_features.shape[-1] == 640
        assert batch.input_features_mask.sum() == len(places)
    else:
        assert batch.pixel_values.shape[-1] == 3 * 48 * 48
        assert (batch.image_position_ids[..., 0] >= 0).sum() == len(places)

    device = "cuda"
    types = batch.mm_token_type_ids.to(device)
    blocks = get_block_sequence_ids_for_mask(types, device)
    valid = batch.attention_mask.to(device)
    n = len(ids)
    # Append padding and exercise the actual HF composition on the device.
    masks = create_masks_for_vision_model(
        config.text_config,
        torch.zeros(1, n + 1, 1, device=device, dtype=torch.bfloat16),
        torch.nn.functional.pad(valid, (0, 1)),
        None,
        torch.arange(n + 1, device=device)[None],
        torch.nn.functional.pad(blocks, (0, 1), value=-1),
    )
    p = int(places[0])
    checks = {}
    for name, mask in masks.items():
        visible = mask[0, 0] if mask.dtype == torch.bool else mask[0, 0] == 0
        checks[name] = [
            bool(visible[a, b])
            for a, b in [(p, p + 1), (p, p - 1), (p, int(places[-1]) + 1), (n, n)]
        ]
        assert checks[name] == [
            kind == "image" and name == "sliding_attention",
            True,
            False,
            False,
        ]
    hidden = torch.zeros(
        n, config.text_config.hidden_size, dtype=torch.bfloat16, device=device
    )
    features = torch.ones(
        len(places), hidden.size(-1), device=device, dtype=hidden.dtype
    )
    hidden.index_copy_(0, places.to(device), features)
    assert torch.equal(hidden[:, 0], (ids == token).to(device, hidden.dtype))
    summary = dict(
        fields={k: [list(v.shape), str(v.dtype)] for k, v in batch.items()},
        count=len(places),
        start=p,
        end=int(places[-1]) + 1,
        next_position=n,
        valid=int(valid.sum()),
        type_id=int(types[0, p]),
        visibility=checks,
    )
    (Path(os.environ["RUN"]) / f"{kind}-contract.json").write_text(
        json.dumps(summary, indent=2)
    )
