import numpy as np
import pytest

from tests.test_export import _obs, _tiny_act
from viewshift.bench import bench
from viewshift.export_onnx import export
from viewshift.onnx_io import numpy_pre
from viewshift.quantize import QUANT_OPS, chunks, knee, node_groups, quantize


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    import json

    ckpt = _tiny_act(tmp_path_factory.mktemp("ckpt"), chunk=8, n_action_steps=8)
    out = tmp_path_factory.mktemp("onnx")
    export(ckpt, out)
    norm = json.loads((out / "norm.json").read_text())
    rng = np.random.default_rng(0)
    feeds = [numpy_pre(_obs(rng), norm) for _ in range(8)]
    return out / "policy.onnx", feeds


def test_groups_cover_all_quantizable_nodes(tiny):
    import onnx

    model, _ = tiny
    groups = node_groups(model)
    names = [n.name for n in onnx.load(str(model)).graph.node if n.op_type in QUANT_OPS]
    flat = [n for v in groups.values() for n in v]
    assert sorted(flat) == sorted(names) and len(set(flat)) == len(flat)
    assert {"stem", "layer1", "layer4", "enc0", "dec0", "head", "proj"} <= set(groups)


def test_all_fp32_equals_original(tiny, tmp_path):
    model, feeds = tiny
    quantize(model, tmp_path / "q.onnx", set(node_groups(model)), feeds)
    np.testing.assert_allclose(chunks(tmp_path / "q.onnx", feeds), chunks(model, feeds), atol=1e-6)


def test_full_int8_has_qdq_and_stays_close(tiny, tmp_path):
    import onnx

    model, feeds = tiny
    quantize(model, tmp_path / "q.onnx", set(), feeds, cache=tmp_path / "ranges.json")
    ops = {n.op_type for n in onnx.load(str(tmp_path / "q.onnx")).graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= ops
    ref = chunks(model, feeds)
    err = np.mean((chunks(tmp_path / "q.onnx", feeds) - ref) ** 2)
    assert err < np.mean(ref ** 2)  # quantised, not broken
    quantize(model, tmp_path / "q2.onnx", {"head"}, feeds, cache=tmp_path / "ranges.json")
    assert (tmp_path / "ranges.json").exists()


def test_bench_returns_ordered(tiny):
    model, _ = tiny
    r = bench(model, threads=1, warmup=2, runs=20)
    assert 0 < r["p50_ms"] <= r["p99_ms"]


def test_knee_picks_balanced_point():
    assert knee([(0.0, 10.0), (1.0, 1.0), (10.0, 0.0)]) == 1
    assert knee([(5.0, 5.0)]) == 0


def test_search_smoke(tiny, tmp_path):
    from viewshift.quantize import search

    model, _ = tiny
    rng = np.random.default_rng(0)
    z = {}
    for part, n in (("calib", 6), ("held", 4)):
        z[f"{part}_front"] = rng.integers(0, 256, (n, 128, 128, 3), dtype=np.uint8)
        z[f"{part}_wrist"] = rng.integers(0, 256, (n, 128, 128, 3), dtype=np.uint8)
        z[f"{part}_state"] = rng.normal(size=(n, 8)).astype(np.float32)
        z[f"{part}_task_id"] = rng.integers(0, 10, n)
    np.savez(tmp_path / "frames.npz", **z)
    r = search(model.parent, tmp_path / "frames.npz", tmp_path / "out", trials=3, bench_runs=3)
    assert [t["trial"] for t in r["trials"]] == [0, 1, 2] and r["trials"][0]["fp32_groups"] == []
    assert r["knee"] in r["pareto"]
    for name in ("int8_full", "int8_knee"):
        assert (tmp_path / "out" / name / "policy.onnx").exists()
        assert (tmp_path / "out" / name / "norm.json").exists()


def test_search_with_cache_from_calibrate(tiny, tmp_path):
    from viewshift.quantize import calibrate, search

    model, _ = tiny
    rng = np.random.default_rng(1)
    z = {}
    for part, n in (("calib", 6), ("held", 4)):
        z[f"{part}_front"] = rng.integers(0, 256, (n, 128, 128, 3), dtype=np.uint8)
        z[f"{part}_wrist"] = rng.integers(0, 256, (n, 128, 128, 3), dtype=np.uint8)
        z[f"{part}_state"] = rng.normal(size=(n, 8)).astype(np.float32)
        z[f"{part}_task_id"] = rng.integers(0, 10, n)
    np.savez(tmp_path / "frames.npz", **z)
    calibrate(model.parent, tmp_path / "frames.npz", tmp_path / "ranges.json")
    a = search(model.parent, tmp_path / "frames.npz", tmp_path / "a", trials=2, bench_runs=3)
    b = search(model.parent, tmp_path / "frames.npz", tmp_path / "b", trials=2, bench_runs=3,
               cache=tmp_path / "ranges.json")
    assert b["calibration"] == "cache ranges.json"
    assert [t["mse"] for t in a["trials"]] == [t["mse"] for t in b["trials"]]


def test_build_from_cache_matches_quantize(tiny, tmp_path):
    """build() from saved ranges gives the model quantize() makes from the same frames."""
    import shutil

    from viewshift.quantize import build

    model, feeds = tiny
    quantize(model, tmp_path / "ref.onnx", {"stem"}, feeds, tmp_path / "ranges.json")
    ranges = (tmp_path / "ranges.json").read_bytes()
    build(model.parent, {"stem"}, tmp_path / "built", tmp_path / "ranges.json")
    assert (tmp_path / "ranges.json").read_bytes() == ranges
    assert (tmp_path / "built" / "norm.json").exists()
    np.testing.assert_array_equal(chunks(tmp_path / "built" / "policy.onnx", feeds),
                                  chunks(tmp_path / "ref.onnx", feeds))
    shutil.rmtree(tmp_path / "built")
