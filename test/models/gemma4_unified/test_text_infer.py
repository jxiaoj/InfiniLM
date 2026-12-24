"""Generate from the native engine and compare unmodified token sequences with HF."""

import argparse
import json
import os
from pathlib import Path


def read_records(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    indexed = {record["id"]: record for record in records}
    if len(indexed) != 20 or len(records) != 20:
        raise ValueError(f"Expected 20 unique results in {path}.")
    return indexed


def compare(run):
    reference = read_records(run / "hf.jsonl")
    repeated = read_records(run / "repeat.jsonl")
    candidate = read_records(run / "native.jsonl")
    if reference != repeated or reference.keys() != candidate.keys():
        raise ValueError("Reference is unstable or the prompt IDs differ.")
    failures = {}
    for key, expected in reference.items():
        actual = candidate[key]
        for field in ("input_ids", "attention_mask", "generated_ids", "finish_reason"):
            if expected[field] != actual[field]:
                failures[key] = {"field": field}
                if isinstance(expected[field], list):
                    a, b = expected[field], actual[field]
                    first = next(
                        (i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                        min(len(a), len(b)),
                    )
                    failures[key].update(
                        index=first,
                        expected=a[first : first + 4],
                        actual=b[first : first + 4],
                    )
                break
    summary = {"total": 20, "passed": 20 - len(failures), "failures": failures}
    (run / "comparison.json").write_text(json.dumps(summary, indent=2))
    return summary


def generate(model_dir, prompts, run):
    from infinilm import _core as core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import GenerationConfig, InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file
    from infinilm.processors import AutoInfinilmProcessor

    items = json.loads(prompts.read_bytes())["prompts"]
    if len(items) != 20 or len({item["id"] for item in items}) != 20:
        raise ValueError("Expected 20 distinct inputs.")
    run.mkdir(parents=True, exist_ok=True)
    processor = AutoInfinilmProcessor.from_pretrained(str(model_dir))
    model = InferEngine(
        str(model_dir),
        device=core.device("mars", 0),
        cache_config=StaticKVCacheConfig(1, 4096),
    )
    assert model.model_type == "gemma4_unified"
    keys = model.state_dict_keyname()
    assert len(keys) == len(set(keys)) == 677
    load_model_state_dict_by_file(model, str(model_dir), model.dtype)
    cache = model.get_kv_cache()[0]
    assert len(cache) == 48
    for layer, tensor in enumerate(cache):
        full = model.hf_config["text_config"]["layer_types"][layer] == "full_attention"
        assert list(tensor.shape) == [
            2,
            1,
            1 if full else 8,
            4096,
            512 if full else 256,
        ]
        assert tensor.device.type == "mars" and tensor.dtype == core.bfloat16
    print(
        "Loaded",
        len(keys),
        "keys and checked",
        len(cache),
        "cache tensors on",
        cache[0].device,
        flush=True,
    )
    config = GenerationConfig(max_new_tokens=256, temperature=0.0, top_k=1, top_p=1.0)
    with (run / "native.jsonl").open("x") as output:
        for item in items:
            encoded = processor.encode_chat_inputs(
                [{"role": "user", "content": item["prompt"]}],
                add_generation_prompt=True,
                return_tensors="pt",
            )
            ids = encoded["input_ids"][0].tolist()
            generated = model.generate(core.from_list([ids], dtype=core.int64), config)
            tokens = [int(token.to_numpy()[0]) for token in generated]
            record = dict(
                id=item["id"],
                input_ids=ids,
                attention_mask=encoded["attention_mask"][0].tolist(),
                generated_ids=tokens,
                finish_reason="stop" if tokens[-1] in model.eos_token_id else "length",
                text=processor.get_tokenizer().decode(tokens, skip_special_tokens=True),
            )
            print(json.dumps(record, ensure_ascii=False), file=output, flush=True)
            print(item["id"], len(tokens), repr(record["text"][:90]), flush=True)


def test_fixed_greedy():
    summary = compare(Path(os.environ["RUN"]))
    assert summary["passed"] == 20, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    generate(args.model, args.prompts, args.run)
