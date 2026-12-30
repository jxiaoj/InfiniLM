"""Build the same configuration parser that the native registry uses."""

import os
import subprocess
from pathlib import Path


def test_native_config(tmp_path):
    here = Path(__file__).resolve().parent
    src = here.parents[2] / "csrc/models/gemma4_unified"
    binary = tmp_path / "config_test"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            f"-I{src}",
            str(src / "gemma4_unified_config.cpp"),
            str(here / "config_test.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run(
        [str(binary), str(Path(os.environ["MODEL_DIR"]) / "config.json")], check=True
    )


def test_rope_frequencies():
    """Use HF's initialized buffers, including host FP32 power rounding."""
    import torch
    from infinilm.infer_engine import read_hf_config
    from transformers import AutoConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        Gemma4UnifiedTextRotaryEmbedding,
    )

    model = os.environ["MODEL_DIR"]
    text = AutoConfig.from_pretrained(model, local_files_only=True).text_config
    rope = Gemma4UnifiedTextRotaryEmbedding(text)
    actual = read_hf_config(model)["text_config"]["rope_parameters"]
    for name in ("sliding_attention", "full_attention"):
        expected = getattr(rope, name + "_inv_freq")
        values = torch.tensor(actual[name]["inv_freq"])
        assert torch.equal(values, expected[: len(values)])
        assert not expected[len(values) :].count_nonzero()
