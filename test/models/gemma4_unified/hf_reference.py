"""Record deterministic Gemma 4 Unified text inputs and greedy continuations."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoProcessor, Gemma4UnifiedForConditionalGeneration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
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

    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError("Unexpected parameter placement.")
    config = model.generation_config
    config.do_sample = False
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
