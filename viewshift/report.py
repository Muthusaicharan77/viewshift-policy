"""Tables and figure from results/30_eval_<arm>/episodes.jsonl, and a check of the README tables.

  python -m viewshift.report --results results/ --out docs/figures/
  python -m viewshift.report --results results/ --check README.md   # exit 1 if a cell differs

README tables sit between `<!-- table:main_table -->` and `<!-- /table -->`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from viewshift.arms import ARMS
from viewshift.camera import HELDOUT_CLEAR, OCCLUDED, TEST12, VIEW_SETS, V
from viewshift.evaluate import load_episodes
from viewshift.stats import paired_bootstrap_diff, pooled

GROUPS: dict[str, set[str]] = {
    "Base view": {V(0, 0).name},
    "Held-out, clear": {v.name for v in HELDOUT_CLEAR},  # headline
    "Interpolation": {V(a, 0).name for a in (-30, -10, 10, 30)},
    "Far": {V(a, 0).name for a in (50, 60)},
    "Elevation": {V(a, 15).name for a in (-30, 0, 30)},
    "Occluded": {v.name for v in OCCLUDED},
}
EDGE_VIEWS = {V(a, 0).name for a in (0, -30, 30, -50, 50)}
HEADERS = {
    "Base view": "Base view", "Held-out, clear": "Held-out, 9 clear views",
    "Interpolation": "Azimuth ±10, ±30", "Far": "Azimuth +50, +60",
    "Elevation": "Elevation +15 (3 views)", "Occluded": "Azimuth −50, −60 (occluded)",
}
COLUMNS = ["Arm", "Policy", "Train views", "Encoder init", *HEADERS.values(),
           "Difference to A1, 9 clear views"]


def arm_of(path: Path) -> str:
    return path.parent.name.removeprefix("30_eval_")


def load_arms(results: Path) -> dict[str, list[dict]]:
    """Episodes per arm, only for arms with all 1,200 planned episodes (each exactly once)."""
    want = {(v.name, t, i) for v in TEST12 for t in range(10) for i in range(10)}
    out = {}
    for arm in ARMS:
        path = Path(results) / f"30_eval_{arm}" / "episodes.jsonl"
        eps = load_episodes(path)
        if not eps:
            continue
        keys = [(e["view"], e["task_id"], e["init_id"]) for e in eps]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{arm}: duplicate episodes in {path}")
        if set(keys) != want:
            print(f"{arm}: left out, {len(keys)} of {len(want)} episodes", file=sys.stderr)
            continue
        out[arm] = eps
    return out


def cell(episodes: list[dict], group: str) -> str:
    views = EDGE_VIEWS if group == "Edge" else GROUPS[group]
    if not any(e["view"] in views for e in episodes):
        return "n/a"
    rate, lo, hi = (100 * x for x in pooled(episodes, views))
    return f"{rate:.1f} ({lo:.1f}–{hi:.1f})"


def diff_to_a1(arms: dict, arm: str) -> tuple[float, float, float] | None:
    if arm == "A1" or "A1" not in arms:
        return None
    keep = GROUPS["Held-out, clear"]
    return paired_bootstrap_diff([e for e in arms[arm] if e["view"] in keep],
                                 [e for e in arms["A1"] if e["view"] in keep])


def arm_info(arm: str) -> list[str]:
    a = ARMS[arm]
    policy = {"act": "ACT", "diffusion": "Diffusion Policy"}[a.policy]
    notes = ["augmented"] * a.augment + ["no wrist camera"] * (a.cameras == ("front",))
    views = ", ".join([a.dataset.removeprefix("TRAIN"), *notes])
    return [arm, policy, views, "cross-view" if a.pretrained_encoder else "ImageNet"]


def main_table(arms: dict[str, list[dict]]) -> str:
    """Success in percent with Wilson 95% intervals."""
    rows = [COLUMNS, ["---"] * len(COLUMNS)]
    for arm, eps in arms.items():
        d = diff_to_a1(arms, arm)
        diff = "–" if d is None else "{:+.1f} ({:+.1f} to {:+.1f})".format(*(100 * x for x in d))
        rows.append([*arm_info(arm), *(cell(eps, g) for g in GROUPS), diff])
    return "".join("| " + " | ".join(r) + " |\n" for r in rows)


def summary(arms: dict) -> dict:
    out = {}
    for arm, eps in arms.items():
        out[arm] = {g: dict(zip(("rate", "lo", "hi"), pooled(eps, v), strict=True))
                    for g, v in GROUPS.items()}
        out[arm]["views"] = {v.name: pooled(eps, {v.name})[0] for v in TEST12}
        d = diff_to_a1(arms, arm)
        out[arm]["diff_to_a1"] = d and dict(zip(("mean", "lo", "hi"), d, strict=True))
    return out


def shift_plot(arms: dict, out_png: Path) -> None:
    """One panel per arm: success over camera azimuth, with A1 in grey as the reference."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, blue, ref = "#191919", "#666666", "#e6e6e6", "#257de0", "#a3a3a3"
    level = sorted((v for v in TEST12 if v.d_elevation_deg == 0), key=lambda v: v.d_azimuth_deg)
    raised = sorted((v for v in TEST12 if v.d_elevation_deg != 0), key=lambda v: v.d_azimuth_deg)

    def draw(ax, eps, color, views, z, **kw):
        x = [v.d_azimuth_deg for v in views]
        r = [[100 * p for p in pooled(eps, {v.name})] for v in views]
        ax.errorbar(x, [p[0] for p in r], yerr=[[p[0] - p[1] for p in r], [p[2] - p[0] for p in r]],
                    color=color, elinewidth=1, capsize=0, markeredgecolor="white",
                    markeredgewidth=1, zorder=z, **kw)

    cols = min(4, len(arms))
    rows = -(-len(arms) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols + 0.6, 3.0 * rows + 0.9), sharex=True,
                             sharey=True, squeeze=False)
    for ax in axes.flat[len(arms):]:
        ax.set_visible(False)
    for ax, (arm, eps) in zip(axes.flat, arms.items(), strict=False):
        ax.axvspan(-65, -45, color="#f3f3f3", zorder=0, lw=0)
        ax.text(-55, 103, "occluded", ha="center", va="bottom", fontsize=7, color=muted)
        if arm != "A1" and "A1" in arms:
            draw(ax, arms["A1"], ref, level, 2, lw=1.5, marker="o", ms=5)
        draw(ax, eps, blue, level, 3, lw=2, marker="o", ms=7, label="same height")
        draw(ax, eps, blue, raised, 4, lw=0, marker="^", ms=8, label="raised 15°")
        trained = [v.d_azimuth_deg for v in VIEW_SETS[ARMS[arm].dataset]]
        ax.plot(trained, [1.5] * len(trained), ls="none", marker="|", ms=12, mew=2, color=ink,
                zorder=5, clip_on=False, label="training view")
        _, policy, views, init = arm_info(arm)
        ax.set_title(f"{arm}  {policy}", loc="left", fontsize=10, color=ink, pad=26,
                     fontweight="bold")
        ax.text(0, 1.10, f"train views: {views}; {init} encoder", transform=ax.transAxes,
                fontsize=7.5, color=muted)
        ax.set(ylim=(0, 102), xlim=(-65, 65), xticks=[-60, -30, 0, 30, 60],
               yticks=[0, 25, 50, 75, 100])
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, labelsize=8, length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(grid)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if "A1" in arms and len(arms) > 1:
        handles.append(plt.Line2D([], [], color=ref, lw=1.5, marker="o", ms=5))
        labels.append("A1, same height")
    fig.supxlabel("Camera azimuth from the base view (degrees)", fontsize=9, color=muted)
    fig.supylabel("Success (%), 95% interval", fontsize=9, color=muted)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles, labels, loc="upper right", ncols=4, fontsize=8, frameon=False,
               labelcolor=muted)
    fig.savefig(out_png, dpi=160, facecolor="white")
    plt.close(fig)


EDGE_MODELS = {"fp32": ("A4, ONNX", "FP32"), "int8_full": ("A4, ONNX", "INT8, all layers"),
               "int8_knee": ("A4, ONNX", "INT8, knee of the search")}
EDGE_COLUMNS = ["Model", "Precision", "Size (MB)", "Pi p50 / p99 ms, 1 thread", "4 threads",
                "Max replanning rate (1000 / p99, Hz)", "Success on 5 views (%, 95% CI)"]


def edge_table(edge: Path) -> str | None:
    """From results/edge/bench_<name>.json and eval_<name>/episodes.jsonl; None if no bench."""
    rows = [EDGE_COLUMNS, ["---"] * len(EDGE_COLUMNS)]
    for name, (model, precision) in EDGE_MODELS.items():
        path = Path(edge) / f"bench_{name}.json"
        if not path.exists():
            continue
        b = json.loads(path.read_text())
        by = {r["threads"]: r for r in b["results"]}
        eps = load_episodes(Path(edge) / f"eval_{name}" / "episodes.jsonl")
        views = {e["view"] for e in eps}
        ok = eps and len(eps) == 100 * len(views) == 500
        rows.append([model, precision, f"{b['bytes'] / 1e6:.1f}", *(f"{by[n]['p50_ms']:.0f} / {by[n]['p99_ms']:.0f}" for n in (1, 4)),
                     f"{1000 / by[1]['p99_ms']:.1f}",
                     cell(eps, "Edge") if ok else "n/a"])
    return None if len(rows) == 2 else "".join("| " + " | ".join(r) + " |\n" for r in rows)


def _cells(table: str) -> list[list[str]]:
    return [[c.strip() for c in line.strip().strip("|").split("|")]
            for line in table.strip().splitlines()]


def check_readme(readme: Path, tables: dict[str, str]) -> list[str]:
    """Differences between the README's tables and the recomputed ones."""
    text, problems = Path(readme).read_text(), []
    for name, table in tables.items():
        m = re.search(rf"<!-- table:{name} -->\n(.*?)<!-- /table -->", text, re.DOTALL)
        if not m:
            problems.append(f"{name}: not in {readme}")
            continue
        have, want = _cells(m.group(1)), _cells(table)
        if len(have) != len(want):
            problems.append(f"{name}: {len(have)} rows, expected {len(want)}")
        for h, w in zip(have, want, strict=False):
            if h != w:
                problems.append(f"{name}, row {w[0]}: {h} should be {w}")
    return problems


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    ap.add_argument("--check", type=Path, metavar="README")
    a = ap.parse_args(argv)
    arms = load_arms(a.results)
    if not arms:
        sys.exit(f"no complete evaluation in {a.results}")
    table = main_table(arms)
    tables = {"main_table": table}
    edge = edge_table(a.results / "edge")
    if edge:
        tables["edge_table"] = edge
    if a.check:
        problems = check_readme(a.check, tables)
        print("\n".join(problems) or "README tables match the results")
        if problems:
            sys.exit(1)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "main_table.md").write_text(table)
    (a.out / "summary.json").write_text(json.dumps(summary(arms), indent=2) + "\n")
    shift_plot(arms, a.out / "shift_plot.png")
    if edge:
        (a.out / "edge_table.md").write_text(edge)
    print(table + (edge or ""))


if __name__ == "__main__":
    main()
