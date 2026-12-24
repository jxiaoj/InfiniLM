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
