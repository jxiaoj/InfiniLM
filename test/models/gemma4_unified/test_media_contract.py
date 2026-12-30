"""Check the HF media contract and exercise the native engine on fixed assets."""

import argparse
import hashlib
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


def encode_request(processor, kind, item, path):
    field = f"{kind}_url"
    content = [
        {"type": "text", "text": item["prompt"]},
        {"type": field, field: {"url": str(path)}},
    ]
    return processor.encode_chat_inputs(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        return_tensors="pt",
    )


def load_engine(model_dir):
    from infinilm import _core as core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file
    from infinilm.processors import AutoInfinilmProcessor

    model = InferEngine(
        str(model_dir),
        device=core.device("mars", 0),
        cache_config=StaticKVCacheConfig(1, 4096),
    )
    load_model_state_dict_by_file(model, str(model_dir), model.dtype)
    return model, AutoInfinilmProcessor.from_pretrained(str(model_dir))


def generate(model_dir, manifest, run):
    from hf_reference import media_cases, media_record
    from infinilm import _core as core
    from infinilm.infer_engine import GenerationConfig

    engine, processor = load_engine(model_dir)
    config = GenerationConfig(max_new_tokens=128, temperature=0.0, top_k=1, top_p=1.0)
    run.mkdir(parents=True, exist_ok=True)
    with (run / "native_media.jsonl").open("x") as out:
        for kind, item, path in media_cases(manifest):
            batch = encode_request(processor, kind, item, path)
            media = processor.media_inputs(batch)
            generated = engine.generate(
                core.from_list(batch["input_ids"].tolist(), dtype=core.int64),
                config,
                **media,
            )
            tokens = [int(token.to_numpy()[0]) for token in generated]
            record = media_record(
                item, batch, tokens, engine.eos_token_id, processor.get_tokenizer()
            )
            print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
            print(item["id"], len(tokens), repr(record["text"][:90]), flush=True)


def check_reference(row):
    """Reject stale references and runs using a different cache or mask."""
    import torch
    import transformers

    assert row.get("reference") == "generate_static_vision_mask", (
        "Regenerate the reference with hf_reference.py --media --vision-mask"
    )
    assert row["transformers"] == transformers.__version__
    assert row["torch"] == torch.__version__
    assert row["dtype"] == "torch.bfloat16" and row["attn_implementation"] == "eager"
    settings = row["generation"]
    assert settings["use_cache"] is True and settings["do_sample"] is False
    assert settings["num_beams"] == 1 and settings["max_new_tokens"] == 128
    # The reference passes a fresh StaticCache, never generate's automatic cache.
    assert settings["cache_implementation"] is None and settings["disable_compile"]
    model = Path(os.environ["MODEL_DIR"])
    hf = Path(transformers.__file__).parent
    unified = hf / "models/gemma4_unified"
    paths = (
        Path(__file__).with_name("hf_reference.py"),
        model / "config.json",
        Path(os.environ["ASSETS"]) / "media_manifest.json",
        unified / "modeling_gemma4_unified.py",
        unified / "processing_gemma4_unified.py",
        hf / "generation/utils.py",
        hf / "masking_utils.py",
    )
    # hf_reference.py keys hashes by basename, including generation/utils.py.
    assert len({path.name for path in paths}) == len(paths)
    for path in paths:
        assert (
            row["source_sha256"][path.name]
            == hashlib.sha256(path.read_bytes()).hexdigest()
        ), path

    config = transformers.AutoConfig.from_pretrained(model, local_files_only=True)
    image = row["id"].startswith("image-")
    token = config.image_token_id if image else config.audio_token_id
    ids = row["input_ids"]
    masks = row["prefill_mask"]
    start, end = masks["start"], masks["end"]
    assert 0 < start and start + 1 < end < len(ids)
    assert [i for i, t in enumerate(ids) if t == token] == list(range(start, end))
    capacity = len(ids) + settings["max_new_tokens"]
    assert masks["cache_length"] == capacity
    window = config.get_text_config().sliding_window
    sliding = max(len(ids), min(capacity, window))
    for layer, length in (("sliding_attention", sliding), ("full_attention", capacity)):
        mask = masks[layer]
        assert mask["key_length"] == length
        assert mask["previous"] and mask["self"] and not mask["after_media"]
        assert mask["same_media_next"] == (image and layer == "sliding_attention")


def test_reject_mixed_reference():
    path = Path(os.environ["RUN"]) / "hf_media.jsonl"
    with path.open() as source:
        row = json.loads(next(source))
    check_reference(row)
    masks = row["prefill_mask"]
    for field, key in (
        (masks, "cache_length"),
        (masks["sliding_attention"], "key_length"),
        (masks["full_attention"], "same_media_next"),
    ):
        original = field[key]
        field[key] = not original if key == "same_media_next" else original + 1
        with pytest.raises(AssertionError):
            check_reference(row)
        field[key] = original


def compare_media(case):
    run = Path(os.environ["RUN"])

    def read(source):
        path = run / f"{source}_media.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        indexed = {row["id"]: row for row in rows}
        assert len(indexed) == len(rows) == 5, f"Incomplete results in {path}"
        return indexed[case]

    expected, actual = read("hf"), read("native")
    check_reference(expected)
    assert expected["media_sha256"]
    assert 0 < len(expected["generated_ids"]) <= 128
    for field in (
        "input_ids",
        "attention_mask",
        "media_sha256",
        "generated_ids",
        "finish_reason",
        "text",
    ):
        a, b = expected[field], actual[field]
        if isinstance(a, list) and a != b:
            pos = next(
                (i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)),
            )
            pytest.fail(
                f"{case} {field}[{pos}] HF {a[pos : pos + 4]}, native {b[pos : pos + 4]}"
            )
        assert a == b, (case, field)


def test_media_sensitivity():
    """Inspect final logits separately from the D2H trace of normal generation."""
    from hf_reference import media_cases
    from test_cache import forward

    assets = Path(os.environ.get("ASSETS", "gemma4_eval_package/assets"))
    engine, processor = load_engine(os.environ["MODEL_DIR"])

    def logits(batch):
        return forward(
            engine, batch["input_ids"][0].tolist(), 0, **processor.media_inputs(batch)
        )

    def check(batch, fields):
        first = logits(batch)
        for field in fields:
            blank = dict(batch)
            blank[field] = batch[field].clone().zero_()
            assert not np.array_equal(first, logits(blank)), f"Ignored {field}"
        np.testing.assert_array_equal(first, logits(batch))

    content = [{"type": "text", "text": "Describe the image and the audio."}]
    for kind, item, path in media_cases(assets / "media_manifest.json"):
        if not item["id"].endswith("-001"):
            continue
        batch = encode_request(processor, kind, item, path)
        field = "pixel_values" if kind == "image" else "input_features"
        check(batch, [field])
        key = f"{kind}_url"
        content.append({"type": key, key: {"url": str(path)}})
    mixed = processor.encode_chat_inputs(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        return_tensors="pt",
    )
    check(mixed, ["pixel_values", "input_features"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.model, args.manifest, args.output)
