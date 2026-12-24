"""Check the actual 12B single-file checkpoint, including negative cases."""

import json
import os
from pathlib import Path

import pytest
from checkpoint_audit import audit, unique_keys


@pytest.fixture
def checkpoint():
    model = Path(os.environ["MODEL_DIR"])
    config = json.loads((model / "config.json").read_bytes())
    path = model / "model.safetensors"
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        assert 0 < size <= 100_000_000
        header = json.loads(stream.read(size), object_pairs_hook=unique_keys)
    metadata = header.pop("__metadata__", None)
    assert metadata is None or isinstance(metadata, dict)
    offset = 0
    for info in sorted(header.values(), key=lambda t: t["data_offsets"][0]):
        start, end = info["data_offsets"]
        assert start == offset and end > start
        offset = end
    assert path.stat().st_size == 8 + size + offset
    return config, header


def test_inventory(checkpoint):
    groups = audit(*checkpoint)
    assert len(groups["text"]) == 666 and len(groups["media"]) == 11


@pytest.mark.parametrize(
    "mutation", ["missing", "extra", "shape", "dtype", "wrong_layer"]
)
def test_reject_corrupt_inventory(checkpoint, mutation):
    config, header = checkpoint
    key = "model.language_model.layers.0.self_attn.v_proj.weight"
    if mutation == "missing":
        del header[key]
    elif mutation == "extra":
        header["unknown.weight"] = header[key]
    elif mutation == "wrong_layer":
        header[key.replace("layers.0", "layers.5")] = header.pop(key)
    else:
        header[key][mutation] = [1] if mutation == "shape" else "F16"
    with pytest.raises(ValueError):
        audit(config, header)


def test_reject_duplicate():
    with pytest.raises(ValueError, match="Duplicate"):
        json.loads('{"weight":1,"weight":2}', object_pairs_hook=unique_keys)


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "wrong_shard",
        "missing",
        "extra",
        "shape",
        "dtype",
        "duplicate",
        "index_only",
    ],
)
def test_strict_shards(tmp_path, case):
    from infinilm.modeling_utils import _validate_bf16_identity

    paths = [str(tmp_path / f"{i}.safetensors") for i in range(2)]
    shapes = {"a": (1,), "b": (1,)}
    weight_map = dict(zip(shapes, paths))
    for i, name in enumerate(shapes):
        key = "a" if i and case == "duplicate" else name
        header = json.dumps(
            {
                key: {
                    "dtype": "F16" if case == "dtype" else "BF16",
                    "shape": [1],
                    "data_offsets": [0, 2],
                }
            }
        ).encode()
        Path(paths[i]).write_bytes(len(header).to_bytes(8, "little") + header + b"\0\0")
    if case == "valid":
        _validate_bf16_identity(paths, weight_map, shapes)
        return
    if case == "wrong_shard":
        weight_map["b"] = paths[0]
    elif case == "missing":
        paths.pop()
    elif case == "extra":
        del shapes["b"]
    elif case == "shape":
        shapes["b"] = (2,)
    elif case == "index_only":
        weight_map["c"] = paths[1]
    with pytest.raises(ValueError):
        _validate_bf16_identity(paths, weight_map, shapes)
