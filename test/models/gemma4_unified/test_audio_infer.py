"""Check valid waveform frames and generated IDs for both official audio clips."""

import os

import numpy as np
import pytest
from test_media_contract import compare_media


@pytest.mark.parametrize("case", ["audio-001", "audio-002"])
def test_audio_infer(case):
    compare_media(case)


def test_audio_frame_boundaries():
    import torch
    from infinilm.processors import AutoInfinilmProcessor

    processor = AutoInfinilmProcessor.from_pretrained(os.environ["MODEL_DIR"])
    marker = processor.processor.audio_token
    for size in (1, 639, 640, 641):
        samples = np.ones(size, dtype=np.float32)
        batch = processor(marker, audios=[samples], return_tensors="pt")
        count = (size + 639) // 640
        frames = batch["input_features"][0]
        assert tuple(frames.shape) == (count, 640)
        np.testing.assert_array_equal(frames.flatten()[:size].numpy(), samples)
        assert not frames.flatten()[size:].any()
        media = processor.media_inputs(batch)
        start, end = media["audio_token_ranges"]
        assert end - start == count
        assert tuple(media["input_features"][0].shape) == (count, 640)
    # Batch padding is an entire masked frame, unlike the valid partial tail.
    batch["input_features"] = torch.nn.functional.pad(
        batch["input_features"], (0, 0, 0, 1)
    )
    mask = torch.nn.functional.pad(batch["input_features_mask"], (0, 1), value=False)
    batch["input_features_mask"] = mask
    assert tuple(processor.media_inputs(batch)["input_features"][0].shape) == (2, 640)
    mask[0, -1] = True
    with pytest.raises(ValueError):
        processor.media_inputs(batch)
