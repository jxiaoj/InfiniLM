"""Check the actual 12B single-file checkpoint, including negative cases."""

import ctypes
import json
import multiprocessing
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


def _reject_incomplete_load():
    from infinilm import _core as core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import InferEngine
    from test_cache import forward

    engine = InferEngine(
        os.environ["MODEL_DIR"],
        device=core.device("mars", 0),
        cache_config=StaticKVCacheConfig(1, 4096),
    )
    with pytest.raises(RuntimeError, match="Missing key"):
        engine.process_weights_after_loading()
    with pytest.raises(RuntimeError, match="incomplete or failed weight load"):
        forward(engine, [1], 0)


def test_native_checkpoint(checkpoint):
    from infinilm import _core as core
    from test_media_contract import load_engine

    # Isolate the failed engine and release its device storage before recovery.
    child = multiprocessing.get_context("spawn").Process(target=_reject_incomplete_load)
    child.start()
    child.join()
    assert child.exitcode == 0

    config, header = checkpoint
    audit(config, header)
    model = Path(os.environ["MODEL_DIR"])
    engine, _ = load_engine(model)
    (state,) = engine.state_dict()
    assert state.keys() == header.keys()
    # Read only a small BF16 slice per tensor, including the tied embedding/head.
    # These diagnostic reads never feed a forward pass.
    # State entries belong to the rank worker. Do not run Tensor.to on another
    # thread's runtime. The synchronous load has completed before this read.
    copy = ctypes.CDLL("libhcruntime.so").hcMemcpy
    copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    copy.restype = ctypes.c_int
    device_to_host = 2
    with (model / "model.safetensors").open("rb") as stream:
        base = 8 + int.from_bytes(stream.read(8), "little")
        for name, info in header.items():
            weight = core.Tensor(state[name])
            assert weight.device.type == "mars" and weight.dtype == core.bfloat16, name
            assert list(weight.shape) == info["shape"] and weight.is_contiguous(), name
            size = weight.numel()
            count = min(size, 32)
            start = (size - count) // 2
            host = ctypes.create_string_buffer(2 * count)
            status = copy(
                host, weight.data_ptr() + 2 * start, 2 * count, device_to_host
            )
            assert status == 0, (name, status)
            stream.seek(base + info["data_offsets"][0] + 2 * start)
            assert host.raw == stream.read(2 * count), name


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
