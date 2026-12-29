"""ONNX Runtime latency of one policy call (one action chunk) on this machine's CPU.

  python -m viewshift.bench --onnx <dir with policy.onnx> --out results/edge/bench_<name>.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np


def _feed(sess, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {i.name: rng.normal(size=i.shape).astype(np.float32) for i in sess.get_inputs()}


def bench(model_path: Path, threads: int, warmup: int = 50, runs: int = 500) -> dict:
    """Wall time of sess.run on fixed random inputs; percentiles in milliseconds."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
    feed = _feed(sess)
    for _ in range(warmup):
        sess.run(None, feed)
    t = np.empty(runs)
    for k in range(runs):
        t0 = time.perf_counter()
        sess.run(None, feed)
        t[k] = time.perf_counter() - t0
    ms = 1000 * t
    return {"threads": threads, "warmup": warmup, "runs": runs,
            "p50_ms": float(np.percentile(ms, 50)), "p99_ms": float(np.percentile(ms, 99)),
            "mean_ms": float(ms.mean())}


def machine() -> dict:
    load = os.getloadavg()
    return {"platform": platform.platform(), "machine": platform.machine(),
            "cpus": os.cpu_count(), "load_1min_before": load[0]}


def main() -> None:
    import onnxruntime

    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--max-load", type=float, default=1.5)
    a = ap.parse_args()
    info = machine()
    if info["load_1min_before"] >= a.max_load:
        raise SystemExit(f"load {info['load_1min_before']:.2f} >= {a.max_load}: wait for a quiet machine")
    model = a.onnx / "policy.onnx"
    out = {"model": str(a.onnx.name), "bytes": model.stat().st_size,
           "onnxruntime": onnxruntime.__version__, **info,
           "results": [bench(model, int(n), runs=a.runs) for n in a.threads.split(",")]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
