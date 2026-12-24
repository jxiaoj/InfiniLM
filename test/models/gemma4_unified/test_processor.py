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
        Path(__file__).resolve().parents[3]
        / "gemma4_eval_package/assets/text_prompts.json"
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
    with pytest.raises(ValueError, match="text messages only"):
        processor.apply_chat_template(messages)
    with pytest.raises(ValueError, match="media projections"):
        processor("test", **{kind + "s": ["media"]})
