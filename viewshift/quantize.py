"""INT8 (QDQ, static, per-channel) versions of an exported ACT, and a search over which parts stay FP32.

  python -m viewshift.quantize --onnx <fp32 dir> --frames frames.npz --trials 60 --out results/edge/

Genes: one per group of Conv/MatMul/Gemm nodes (ResNet stem and stages, input projections,
transformer blocks, action head); a gene set to FP32 keeps that group out of quantisation.
Objectives (both minimised): mean squared error of the normalised action chunk against FP32 on
the held-out frames, and p50 latency at 1 thread on this machine. Writes pareto.json and the two
models the closed loop uses: int8_full/ (everything quantised) and int8_knee/ (the Pareto point
closest to the utopia point after scaling both objectives to [0, 1]).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from viewshift.bench import bench, machine
from viewshift.onnx_io import numpy_pre

QUANT_OPS = ("Conv", "MatMul", "Gemm")
_RULES = [
    (r"^/model/backbone/conv1", "stem"),
    (r"^/model/backbone/(layer[1-4])/", None),
    (r"^/model/encoder/layers\.(\d+)/", "enc"),
    (r"^/model/decoder/layers\.(\d+)/", "dec"),
    (r"^/model/action_head/", "head"),
    (r"^/model/encoder_\w+_input_proj", "proj"),
]


def _group(name: str) -> str:
    for pattern, label in _RULES:
        m = re.match(pattern, name)
        if m:
            if label is None:
                return m.group(1)
            return label + m.group(1) if label in ("enc", "dec") else label
    raise ValueError(f"node {name} is in no group")


def node_groups(model_path: Path) -> dict[str, list[str]]:
    import onnx

    m = onnx.load(str(model_path), load_external_data=False)
    groups: dict[str, list[str]] = {}
    for n in m.graph.node:
        if n.op_type in QUANT_OPS:
            groups.setdefault(_group(n.name), []).append(n.name)
    return groups


class _Reader:
    def __init__(self, feeds: list[dict[str, np.ndarray]]):
        self.it = iter(feeds)

    def get_next(self):
        return next(self.it, None)

    def rewind(self):
        pass


def quantize(model_path: Path, out_path: Path, fp32_groups: set[str],
             calib: list[dict[str, np.ndarray]], cache: Path | None = None) -> None:
    """calib: model input feeds (already normalised). cache: reuse calibration ranges."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    groups = node_groups(model_path)
    unknown = set(fp32_groups) - set(groups)
    if unknown:
        raise ValueError(f"unknown groups {sorted(unknown)}")
    exclude = [n for g in fp32_groups for n in groups[g]]
    quantize_static(str(model_path), str(out_path), _Reader(calib), quant_format=QuantFormat.QDQ,
                    op_types_to_quantize=list(QUANT_OPS), per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=exclude, calibrate_method=CalibrationMethod.MinMax,
                    # All frames at once: CalibMaxIntermediateOutputs in onnxruntime 1.32 drops
                    # each full batch without using it (docs/problems.md 19). This needs several
                    # GB for A4, so calibration runs on Kaggle, not the Pi.
                    calibration_cache_path=str(cache) if cache else None)


def chunks(model_path: Path, feeds: list[dict], threads: int | None = None) -> np.ndarray:
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
    return np.stack([sess.run(["actions"], f)[0][0] for f in feeds])


def knee(points: list[tuple[float, float]]) -> int:
    """Index of the point closest to (min, min) after scaling each objective to [0, 1]."""
    p = np.asarray(points, dtype=float)
    span = np.where(np.ptp(p, axis=0) > 0, np.ptp(p, axis=0), 1.0)
    return int(np.argmin(np.linalg.norm((p - p.min(axis=0)) / span, axis=1)))


def _export_dir(src_dir: Path, model: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(model, dst / "policy.onnx")
    shutil.copy(src_dir / "norm.json", dst / "norm.json")


def calibrate(fp32_dir: Path, frames: Path, cache: Path) -> None:
    """Calibration ranges for every quantisable tensor, saved for search(cache=...)."""
    from viewshift.edge_frames import load

    fp32_dir = Path(fp32_dir)
    norm = json.loads((fp32_dir / "norm.json").read_text())
    calib = [numpy_pre(o, norm) for o in load(frames, "calib")]
    with tempfile.TemporaryDirectory() as d:
        quantize(fp32_dir / "policy.onnx", Path(d) / "q.onnx", set(), calib, cache)


def build(fp32_dir: Path, fp32_groups: set[str], dst: Path, cache: Path) -> None:
    """One model from saved calibration ranges: dst/policy.onnx and dst/norm.json."""
    fp32_dir, dst = Path(fp32_dir), Path(dst)
    with tempfile.TemporaryDirectory() as d:
        work = Path(d) / "calib_ranges.json"
        shutil.copy(cache, work)  # quantize_static may rewrite the cache file
        quantize(fp32_dir / "policy.onnx", Path(d) / "q.onnx", set(fp32_groups), [], work)
        _export_dir(fp32_dir, Path(d) / "q.onnx", dst)


def search(fp32_dir: Path, frames: Path, out: Path, trials: int = 60, bench_runs: int = 100,
           seed: int = 0, cache: Path | None = None, threads: int | None = 2) -> dict:
    """cache: ranges from calibrate(), made elsewhere (calibrating on the Pi stalled it,
    docs/problems.md 19); without it they are computed here from the frames' calib set."""
    import optuna

    from viewshift.edge_frames import load

    fp32_dir, out = Path(fp32_dir), Path(out)
    model = fp32_dir / "policy.onnx"
    norm = json.loads((fp32_dir / "norm.json").read_text())
    calib = [] if cache else [numpy_pre(o, norm) for o in load(frames, "calib")]
    held = [numpy_pre(o, norm) for o in load(frames, "held")]
    ref = chunks(model, held, threads)
    names = sorted(node_groups(model))
    work = Path(tempfile.mkdtemp(prefix="vs-quant-", dir=out.parent if out.parent.exists() else None))
    given = cache
    cache = work / "calib_ranges.json"
    if given:
        shutil.copy(given, cache)
    records = []

    def evaluate(fp32: set[str], path: Path) -> tuple[float, float]:
        quantize(model, path, fp32, calib, cache)
        mse = float(np.mean((chunks(path, held, threads) - ref) ** 2))
        return mse, bench(path, threads=1, warmup=10, runs=bench_runs)["p50_ms"]

    def objective(trial):
        fp32 = {g for g in names if trial.suggest_categorical(f"fp32_{g}", [False, True])}
        path = work / f"trial_{trial.number}.onnx"
        mse, p50 = evaluate(fp32, path)
        records.append({"trial": trial.number, "fp32_groups": sorted(fp32), "mse": mse,
                        "p50_ms_1t": p50, "bytes": path.stat().st_size})
        path.unlink()  # 60 models do not fit the Pi's disk; the kept ones are rebuilt below
        print(json.dumps(records[-1]), flush=True)
        return mse, p50

    study = optuna.create_study(directions=["minimize", "minimize"],
                                sampler=optuna.samplers.NSGAIIISampler(seed=seed))
    study.enqueue_trial({f"fp32_{g}": False for g in names})  # full INT8 is always trial 0
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=trials)
    front = sorted({t.number for t in study.best_trials})
    pts = [(records[i]["mse"], records[i]["p50_ms_1t"]) for i in front]
    k = front[knee(pts)]
    out.mkdir(parents=True, exist_ok=True)
    for name, i in (("int8_full", 0), ("int8_knee", k)):
        path = work / f"{name}.onnx"
        quantize(model, path, set(records[i]["fp32_groups"]), calib, cache)
        if path.stat().st_size != records[i]["bytes"]:
            raise RuntimeError(f"{name}: rebuilt model differs from trial {i}")
        _export_dir(fp32_dir, path, out / name)
        path.unlink()
    result = {"groups": {g: len(v) for g, v in node_groups(model).items()}, "trials": records,
              "pareto": front, "knee": k, "full_int8": 0, "fp32_p50_ms_1t":
              bench(model, threads=1, warmup=10, runs=bench_runs)["p50_ms"],
              "calibration": f"cache {Path(given).name}" if given else f"{len(calib)} frames",
              "n_held": len(held), "sampler": f"NSGAIIISampler(seed={seed})",
              "bench_runs": bench_runs, "search_machine": machine(), "eval_threads": threads}
    shutil.rmtree(work)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True, help="FP32 export dir")
    ap.add_argument("--frames", type=Path, help="frames.npz (search and --calibrate-only)")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--out", type=Path, help="where int8_full/ and int8_knee/ go")
    ap.add_argument("--json", type=Path, help="pareto.json path")
    ap.add_argument("--cache", type=Path, help="calibration ranges from --calibrate-only")
    ap.add_argument("--threads", type=int, default=2, help="threads for the error frames")
    ap.add_argument("--build", action="append", metavar="NAME=GROUP,GROUP",
                    help="build OUT/NAME with these groups in FP32 (needs --cache); repeatable")
    ap.add_argument("--calibrate-only", type=Path, metavar="CACHE",
                    help="only compute calibration ranges into CACHE")
    a = ap.parse_args()
    if not a.build and not a.frames:
        ap.error("--frames is needed for the search and --calibrate-only")
    if a.calibrate_only:
        calibrate(a.onnx, a.frames, a.calibrate_only)
        return
    if a.build:
        if not (a.cache and a.out):
            ap.error("--build needs --cache and --out")
        for spec in a.build:
            name, _, groups = spec.partition("=")
            build(a.onnx, {g for g in groups.split(",") if g}, a.out / name, a.cache)
            print(name, sorted(g for g in groups.split(",") if g), flush=True)
        return
    if not (a.out and a.json):
        ap.error("--out and --json are needed for the search")
    r = search(a.onnx, a.frames, a.out, a.trials, cache=a.cache, threads=a.threads)
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
