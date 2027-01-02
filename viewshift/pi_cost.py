"""Pi latency for every search trial, from one probe model per group.

The search (quantize.py) ran on a Kaggle Xeon, where INT8 QDQ is slower than FP32; on the Pi
it is about three times faster (docs/problems.md 20). Its MSE objective holds on any machine,
its latency objective does not. This fits an additive cost model on the Pi:

    t(S) = t(full INT8) + sum over g in S of c_g,   c_g = t(probe_g) - t(full INT8)

where S is the set of groups kept in FP32 and probe_g is full INT8 with only group g in FP32.
It predicts every trial's Pi latency and picks the Pareto front and knee again.

  python -m viewshift.pi_cost --pareto pareto.json --bench-dir results/edge/probes \\
      --out results/edge/pi_pareto.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viewshift.quantize import knee


def costs(t_int8: float, probes: dict[str, float]) -> dict[str, float]:
    return {g: t - t_int8 for g, t in probes.items()}


def predict(t_int8: float, c: dict[str, float], fp32_groups: list[str]) -> float:
    return t_int8 + sum(c[g] for g in fp32_groups)


def front(points: list[tuple[float, float]]) -> list[int]:
    """Indices of the non-dominated points (both objectives minimised)."""
    return [i for i, p in enumerate(points)
            if not any(q[0] <= p[0] and q[1] <= p[1] and q != p for q in points)]


def repick(search: dict, t_int8: float, probes: dict[str, float]) -> dict:
    c = costs(t_int8, probes)
    trials = [dict(t, p50_ms_pi_pred=predict(t_int8, c, t["fp32_groups"]))
              for t in search["trials"]]
    pts = [(t["mse"], t["p50_ms_pi_pred"]) for t in trials]
    f = front(pts)
    k = f[knee([pts[i] for i in f])]
    return {"t_int8_ms": t_int8, "costs_ms": c, "trials": trials, "pareto": f, "knee": k,
            "knee_fp32_groups": trials[k]["fp32_groups"]}


def _p50(path: Path) -> float:
    r = json.loads(path.read_text())["results"]
    return next(x["p50_ms"] for x in r if x["threads"] == 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pareto", type=Path, required=True, help="pareto.json of the search")
    ap.add_argument("--bench-dir", type=Path, required=True,
                    help="bench_int8_full.json and bench_probe_<group>.json (viewshift.bench)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    search = json.loads(a.pareto.read_text())
    t_int8 = _p50(a.bench_dir / "bench_int8_full.json")
    probes = {g: _p50(a.bench_dir / f"bench_probe_{g}.json") for g in search["groups"]}
    r = repick(search, t_int8, probes)
    a.out.write_text(json.dumps(r, indent=1) + "\n")
    print("costs ms", {g: round(v, 1) for g, v in r["costs_ms"].items()})
    for i in r["pareto"]:
        t = r["trials"][i]
        print(i, round(t["mse"], 6), round(t["p50_ms_pi_pred"], 1), t["fp32_groups"],
              "knee" if i == r["knee"] else "")


if __name__ == "__main__":
    main()
