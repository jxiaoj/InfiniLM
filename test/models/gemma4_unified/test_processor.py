"""Check both server-style messages and the structured chat API against HF."""

import json
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def processor():
    from infinilm.processors import AutoInfinilmProcessor

    instance = AutoInfinilmProcessor.from_pretrained(os.environ["MODEL_DIR"])
    assert type(instance).__name__ == "Gemma4UnifiedProcessor"
    return instance


def test_fixed_chat_inputs(processor):
    prompts = (
        Path(
            os.environ.get(
                "ASSETS",
                Path(__file__).resolve().parents[3] / "gemma4_eval_package/assets",
            )
        )
        / "text_prompts.json"
    )
    items = json.loads(prompts.read_bytes())["prompts"]
    records = json.loads((Path(os.environ["RUN"]) / "inputs.json").read_bytes())
    expected = {row["id"]: row for row in records}
    assert len(expected) == len(records) == len(items) == 20
    assert set(expected) == {item["id"] for item in items}
    for item in items:
        text = item["prompt"]
        ref = expected[item["id"]]
        for content in (text, [{"type": "text", "text": text}]):
            messages = [{"role": "user", "content": content}]
            encoded = processor.encode_chat_inputs(
                messages, add_generation_prompt=True, return_tensors="pt"
            )
            for key in ("input_ids", "attention_mask"):
                assert encoded[key].tolist() == [ref[key]], item["id"]
            rendered = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
            assert processor(rendered)["input_ids"] == ref["input_ids"]
            assert messages[0]["content"] == content


@pytest.mark.parametrize("kind", ["image", "audio", "video"])
def test_no_silent_media_drop(processor, kind):
    messages = [{"role": "user", "content": [{"type": kind + "_url"}]}]
    with pytest.raises(ValueError, match="Missing|Unsupported"):
        processor.apply_chat_template(messages)
    with pytest.raises(ValueError, match="placeholder|unsupported"):
        processor("test", **{kind + "s": ["media"]})


def test_bad_audio_file(processor, tmp_path):
    path = tmp_path / "invalid.wav"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="decode"):
        processor.load_audio(str(path))
    with pytest.raises(ValueError, match="local"):
        processor.load_audio("https://example.org/remote.mp3")


def test_mixed_media_prefill_and_decode(processor, tmp_path):
    import numpy as np
    import soundfile as sf
    from infinilm.llm.request import InferenceRequest
    from infinilm.llm.static_scheduler import StaticSchedulerOutput
    from infinilm.multimodal.multimodal import resolve_multimodal_inputs
    from PIL import Image

    audio = str(tmp_path / "clip.wav")
    image = str(tmp_path / "test.png")
    sf.write(audio, np.zeros((961, 2)), 24000)
    Image.new("RGB", (96, 48)).save(image)
    content = [
        {"type": "text", "text": "Describe both."},
        {"type": "audio_url", "audio_url": {"url": audio}},
        {"type": "image_url", "image_url": {"url": image}},
    ]
    messages = [{"role": "user", "content": content}]
    with pytest.raises(NotImplementedError):
        resolve_multimodal_inputs(messages)
    direct = processor.encode_chat_inputs(
        messages, add_generation_prompt=True, return_tensors="pt"
    )
    prompt = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    media = resolve_multimodal_inputs(messages, audio_loader=processor.load_audio)
    encoded = processor(
        prompt, images=media["images"], audios=media["audios"], return_tensors="pt"
    )
    assert direct.keys() == encoded.keys()
    for name in encoded:
        assert direct[name].equal(encoded[name])

    ids = encoded["input_ids"][0].tolist()
    mappings = processor.get_mm_token_index_list(
        ids, image_ids=media["image_urls"], audio_ids=media["audio_urls"]
    )
    assert [item["identifier"] for item in mappings] == [audio, image]
    request = InferenceRequest(
        "mixed",
        prompt_token_ids=ids,
        processed_inputs=encoded,
        mm_token_index_mappings=mappings,
    )
    prefill = StaticSchedulerOutput([request], 4096, is_prefill=True)
    inputs = processor.build_model_inputs(prefill)
    start, end = inputs["audio_token_ranges"]
    assert start == mappings[0]["start_index"]
    assert end - start == inputs["input_features"][0].shape[0] == 2
    start, end = inputs["visual_token_ranges"]
    assert start == mappings[1]["start_index"]
    assert end - start == inputs["pixel_values"][0].shape[0]
    assert list(inputs["image_position_ids"][0].shape) == [end - start, 2]
    assert "image_url" in content[2] and "audio_url" in content[1]

    with pytest.raises(ValueError, match="complete"):
        processor.build_model_inputs(
            StaticSchedulerOutput([request], 4096, is_prefill=True, prefix_hit_len=1)
        )
    decoded = processor.build_model_inputs(StaticSchedulerOutput([request], 4096))
    assert "pixel_values" not in decoded and "input_features" not in decoded
    assert (
        inputs["static_attention_length"]
        == len(ids) + request.sampling_params.max_tokens
    )
    assert decoded["static_attention_length"] == inputs["static_attention_length"]
