"""Record Gemma 4 Unified inputs, HF greedy continuations and prefill mask probes."""

import argparse
import hashlib
import inspect
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from transformers import (
    AutoProcessor,
    Gemma4UnifiedForConditionalGeneration,
    masking_utils,
)


def load_model(path):
    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError("Unexpected parameter placement.")
    config = model.generation_config
    config.do_sample = False
    return model


def media_cases(manifest):
    data = json.loads(manifest.read_bytes())
    for kind, count in (("image", 3), ("audio", 2)):
        items = data[kind + "s"]
        expected = {f"{kind}-{i:03d}" for i in range(1, count + 1)}
        if len(items) != count or {item["id"] for item in items} != expected:
            raise ValueError(f"Invalid {kind} set in {manifest}.")
        for item in items:
            path = (manifest.parent.parent / item["path"]).resolve()
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Checksum mismatch for {path}.")
            yield kind, item, path


def encode_media(processor, kind, prompt, path):
    # Match the evaluation client's content order and let HF expand each marker.
    content = [{"type": "text", "text": prompt}, {"type": kind}]
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if kind == "image":
        from PIL import Image

        with Image.open(path) as image:
            media = {"images": [image.convert("RGB")]}
    else:
        import soundfile as sf
        from scipy.signal import resample_poly

        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        waveform = resample_poly(samples.mean(axis=1), 16000, rate)
        media = {"audio": [waveform]}
    return processor(
        text=[text], add_special_tokens=False, return_tensors="pt", **media
    )


def media_record(item, batch, tokens, stop, tokenizer):
    # Hash processor tensors on the host, before device upload.
    fields = (
        "pixel_values",
        "image_position_ids",
        "input_features",
        "input_features_mask",
    )
    return dict(
        id=item["id"],
        input_ids=batch["input_ids"][0].tolist(),
        attention_mask=batch["attention_mask"][0].tolist(),
        media_sha256={
            name: hashlib.sha256(batch[name].numpy().tobytes()).hexdigest()
            for name in fields
            if name in batch
        },
        generated_ids=tokens,
        finish_reason="stop" if tokens[-1] in stop else "length",
        text=tokenizer.decode(tokens, skip_special_tokens=True),
    )


def generate_and_probe(model, batch, kind, vision_mask, cache_length=None):
    """Observe the first decoder layer of each type during real HF generation."""
    places = batch["mm_token_type_ids"][0].nonzero().flatten().tolist()
    if len(places) < 2 or places != list(range(places[0], places[-1] + 1)):
        raise ValueError("Expected one contiguous media span for this evaluation.")
    start, end = places[0], places[-1] + 1
    inputs = {k: v.to(model.device) for k, v in batch.items()}
    probe = {"start": start, "end": end}

    def observe(name, layer, args, kwargs):
        if name in probe:
            return
        row = kwargs["attention_mask"][0, 0, start]
        visible = (row if row.dtype == torch.bool else row == 0).tolist()
        probe[name] = dict(
            key_length=len(visible),
            previous=visible[start - 1],
            self=visible[start],
            same_media_next=visible[start + 1],
            after_media=visible[end],
        )
        if not all(visible[start - 1 : start + 1]) or visible[end]:
            raise RuntimeError(f"Invalid prefill boundaries: {probe}")
        if kind == "audio" or vision_mask:
            if visible[start + 1] != (kind == "image" and name == "sliding_attention"):
                raise RuntimeError(f"Unexpected media visibility: {probe}")

    decoder = model.model.language_model
    names = ("sliding_attention", "full_attention")
    with ExitStack() as stack:
        for name in names:
            layer = decoder.layers[decoder.config.layer_types.index(name)]
            stack.enter_context(
                layer.register_forward_pre_hook(
                    partial(observe, name), with_kwargs=True
                )
            )
        if vision_mask:
            # Reproduce the per-request P3 capacity. In 5.20.2 automatic
            # allocation subtracts one and may reuse an earlier, longer shape.
            capacity = cache_length or (
                inputs["input_ids"].size(1) + model.generation_config.max_new_tokens
            )
            inputs["past_key_values"] = transformers.StaticCache(
                config=model.config, max_cache_len=capacity
            )
            probe["cache_length"] = capacity
            # In 5.20.2 the static cache builds masks before forwarding the
            # multimodal token types. Supply only that argument during prefill.
            create = model.create_masks_for_generate

            def with_types(**kwargs):
                if kwargs["is_first_iteration"]:
                    probe["types_already_supplied"] = (
                        kwargs.get("mm_token_type_ids") is not None
                    )
                    kwargs["mm_token_type_ids"] = inputs["mm_token_type_ids"]
                return create(**kwargs)

            stack.enter_context(
                patch.object(model, "create_masks_for_generate", with_types)
            )
        result = model.generate(**inputs)
    if not all(name in probe for name in names) or (
        vision_mask and "types_already_supplied" not in probe
    ):
        raise RuntimeError(f"Missing prefill observations: {probe}")
    return result[0, batch["input_ids"].size(1) :].tolist(), probe


@torch.inference_mode()
def generate_media(args):
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = load_model(args.model)
    config = model.generation_config
    config.num_beams = 1
    config.max_new_tokens = 128
    config.use_cache = not args.no_cache
    if config.use_cache:
        # Avoid empty-tensor concatenation on Mars. Keep eager execution for
        # reproducible intermediate comparisons across varying prompt lengths.
        config.cache_implementation = None if args.vision_mask else "static"
        config.disable_compile = True
    stop = config.eos_token_id
    stop = [stop] if isinstance(stop, int) else stop
    sources = [
        Path(inspect.getfile(inspect.unwrap(obj)))
        for obj in (type(model), model.generate, masking_utils, type(processor))
    ]
    metadata = dict(
        reference="generate_static_vision_mask"
        if args.vision_mask
        else "generate_no_cache"
        if args.no_cache
        else "generate_static",
        transformers=transformers.__version__,
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        dtype=str(model.dtype),
        attn_implementation=model.config.get_text_config()._attn_implementation,
        generation=config.to_dict(),
        source_sha256={
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                *sources,
                Path(__file__),
                args.prompts,
                args.model / "config.json",
            ]
        },
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "hf_media.jsonl").open("x") as out:
        for kind, item, path in media_cases(args.prompts):
            batch = encode_media(processor, kind, item["prompt"], path)
            tokens, probe = generate_and_probe(
                model, batch, kind, args.vision_mask, args.cache_length
            )
            record = media_record(item, batch, tokens, stop, processor.tokenizer)
            record.update(metadata, prefill_mask=probe)
            print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
            print(item["id"], len(tokens), repr(record["text"][:90]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs-only", action="store_true")
    parser.add_argument(
        "--media",
        action="store_true",
        help="Use media_manifest.json instead of text prompts.",
    )
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument(
        "--no-cache", action="store_true", help="Use full-prefix media generation."
    )
    cache.add_argument(
        "--vision-mask",
        action="store_true",
        help="Explicitly pass mm_token_type_ids to HF create_masks_for_generate for prefill.",
    )
    parser.add_argument(
        "--cache-length",
        type=int,
        help="Diagnostic capacity override for --vision-mask (default: prompt length + 128).",
    )
    args = parser.parse_args()
    if args.cache_length is not None and (
        not args.vision_mask or args.cache_length <= 0
    ):
        parser.error("--cache-length requires --vision-mask and a positive capacity")
    if args.media:
        return generate_media(args)
    prompts = json.loads(args.prompts.read_bytes())["prompts"]
    if len(prompts) != 20 or len({p["id"] for p in prompts}) != 20:
        raise ValueError("Expected 20 distinct prompt IDs.")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    inputs = []
    for item in prompts:
        encoded = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": item["prompt"]}]}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs.append(
            {
                "id": item["id"],
                "input_ids": encoded.input_ids[0].tolist(),
                "attention_mask": encoded.attention_mask[0].tolist(),
            }
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "inputs.json").write_text(json.dumps(inputs))
    if args.inputs_only:
        return

    model = load_model(args.model)
    config = model.generation_config
    config.max_new_tokens = 256
    # Full-prefix evaluation avoids the Mars empty-cache concatenation issue.
    config.use_cache = False
    metadata = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "generation": config.to_dict(),
        "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
    }
    (args.output / "reference.json").write_text(json.dumps(metadata, indent=2))
    stop = config.eos_token_id
    stop = [stop] if isinstance(stop, int) else stop
    with torch.inference_mode():
        for run in ("hf", "repeat"):
            with (args.output / f"{run}.jsonl").open("x") as output:
                for item in inputs:
                    ids = torch.tensor([item["input_ids"]], device="cuda")
                    mask = torch.tensor([item["attention_mask"]], device="cuda")
                    result = model.generate(input_ids=ids, attention_mask=mask)
                    tokens = result[0, ids.size(1) :].tolist()
                    record = dict(
                        item,
                        generated_ids=tokens,
                        finish_reason="stop" if tokens[-1] in stop else "length",
                        text=processor.tokenizer.decode(
                            tokens, skip_special_tokens=True
                        ),
                    )
                    print(
                        json.dumps(record, ensure_ascii=False), file=output, flush=True
                    )
    if (args.output / "hf.jsonl").read_bytes() != (
        args.output / "repeat.jsonl"
    ).read_bytes():
        raise RuntimeError("HF greedy outputs diverged between runs.")


if __name__ == "__main__":
    main()
