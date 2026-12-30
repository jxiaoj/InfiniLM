"""Check image coordinates and generated IDs for the official image set."""

import os

import numpy as np
import pytest
from test_media_contract import compare_media


@pytest.mark.parametrize("case", ["image-001", "image-002", "image-003"])
def test_image_infer(case):
    compare_media(case)


def test_patch_embedding():
    """Isolate pre-projection rounding with the actual image weights and inputs."""
    from pathlib import Path

    import _gemma4_probe
    import torch
    from hf_reference import encode_media, media_cases
    from safetensors import safe_open
    from transformers import AutoConfig, AutoProcessor

    directory = Path(os.environ["MODEL_DIR"])
    processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
    eps = AutoConfig.from_pretrained(
        directory, local_files_only=True
    ).vision_config.rms_norm_eps
    stream = torch.cuda.current_stream().cuda_stream
    with safe_open(directory / "model.safetensors", framework="pt", device=0) as f:

        def weight(key):
            return f.get_tensor("model.vision_embedder." + key)

        def check(x, name):
            w, b = weight(name + ".weight"), weight(name + ".bias")
            out = x.new_empty((len(x), len(b)))
            args = (
                stream,
                x.data_ptr(),
                w.data_ptr(),
                b.data_ptr(),
                out.data_ptr(),
                len(x),
                x.shape[-1],
            )
            if name == "patch_dense":
                expected = torch.nn.functional.linear(x, w, b)
                _gemma4_probe.patch_dense(*args, len(b))
            else:
                expected = torch.nn.functional.layer_norm(x, (len(b),), w, b)
                _gemma4_probe.layer_norm(*args)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            return out

        for kind, item, path in media_cases(
            Path(os.environ["ASSETS"]) / "media_manifest.json"
        ):
            if kind != "image":
                continue
            batch = encode_media(processor, kind, item["prompt"], path)
            coords = batch.image_position_ids.cuda()
            valid = (coords >= 0).all(-1)
            patches = batch.pixel_values.cuda().bfloat16()[valid]
            x = check(patches, "patch_ln1")
            x = check(check(x, "patch_dense"), "patch_ln2")
            positions = weight("pos_embedding")[
                coords[valid].long(), torch.arange(2, device="cuda")
            ]
            x = check(x + positions.sum(-2), "pos_norm")
            out = torch.empty_like(x)
            _gemma4_probe.normalize(
                stream, x.data_ptr(), 0, out.data_ptr(), len(x), x.size(-1), eps
            )
            expected = x.float() * (x.float().square().mean(-1, True) + eps).pow(-0.5)
            torch.testing.assert_close(out, expected.bfloat16(), rtol=0, atol=0)


def test_image_layout():
    from infinilm.processors import AutoInfinilmProcessor
    from PIL import Image

    processor = AutoInfinilmProcessor.from_pretrained(os.environ["MODEL_DIR"])
    marker = processor.processor.image_token
    for shape in ((480, 480), (720, 480), (480, 720)):
        batch = processor(marker, images=[Image.new("RGB", shape)], return_tensors="pt")
        coords = batch["image_position_ids"][0]
        valid = (coords >= 0).all(dim=-1)
        expected = coords[valid].numpy()
        media = processor.media_inputs(batch)
        start, end = media["visual_token_ranges"]
        assert end - start == len(expected) > 0
        assert tuple(media["pixel_values"][0].shape) == (len(expected), 6912)
        packed = media["image_position_ids"][0].to_numpy()
        np.testing.assert_array_equal(packed, expected)
        if shape[0] != shape[1]:
            assert not np.array_equal(packed, expected[:, ::-1])

    coords[0, 0] = processor.position_count
    with pytest.raises(ValueError, match="coordinates"):
        processor.media_inputs(batch)
    coords[0, 0] = -1
    with pytest.raises(ValueError):
        processor.media_inputs(batch)
    coords[0, 1] = -1
    with pytest.raises(ValueError):
        processor.media_inputs(batch)
