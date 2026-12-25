"""Success-rate statistics: Wilson intervals, pooling, paired bootstrap between arms."""

from __future__ import annotations

import math

import numpy as np


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("no episodes")
    p, z2 = successes / n, z * z
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    # The bounds are exactly 0 and 1 at the extremes; avoid returning 1e-17 there.
    lo = 0.0 if successes == 0 else max(0.0, mid - half)
    hi = 1.0 if successes == n else min(1.0, mid + half)
    return lo, hi


def pooled(episodes: list[dict], views: set[str]) -> tuple[float, float, float]:
    """(rate, lo, hi) over all episodes of the named views."""
    s = [bool(e["success"]) for e in episodes if e["view"] in views]
    lo, hi = wilson(sum(s), len(s))
    return sum(s) / len(s), lo, hi


def paired_bootstrap_diff(a: list[dict], b: list[dict], n_boot: int = 10_000,
                          seed: int = 0) -> tuple[float, float, float]:
    """Mean success difference a - b with a 95% interval, paired by (view, task, init)."""
    def table(eps: list[dict]) -> dict:
        return {(e["view"], e["task_id"], e["init_id"]): float(e["success"]) for e in eps}

    ta, tb = table(a), table(b)
    if ta.keys() != tb.keys() or not ta:
        raise ValueError("the two arms do not cover the same episodes")
    d = np.array([ta[k] - tb[k] for k in sorted(ta)])
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)
