import json
from pathlib import Path

import pytest

from viewshift.camera import HELDOUT_CLEAR, OCCLUDED, TEST12
from viewshift.report import GROUPS, cell, check_readme, load_arms, main, main_table

FIXTURE = Path(__file__).parent / "fixtures" / "episodes_small.jsonl"


def _results(root, arms=("A1", "A4"), views=TEST12, inits=10):
    """Complete synthetic results: A1 only works on the base view, A4 on every view."""
    for arm in arms:
        d = root / f"30_eval_{arm}"
        d.mkdir(parents=True)
        with open(d / "episodes.jsonl", "w") as f:
            for v in views:
                for t in range(10):
                    for i in range(inits):
                        ok = arm != "A1" or v.name == "az+0_el+0"
                        f.write(json.dumps({"arm": arm, "view": v.name, "task_id": t, "init_id": i,
                                            "seed": 0, "success": ok, "steps": 1}) + "\n")
    return root


def test_groups_partition_heldout():
    heldout = {v.name for v in TEST12} - GROUPS["Base view"]
    parts = [GROUPS[g] for g in ("Interpolation", "Far", "Elevation", "Occluded")]
    assert set().union(*parts) == heldout and sum(map(len, parts)) == len(heldout) == 11
    assert GROUPS["Held-out, clear"] == {v.name for v in HELDOUT_CLEAR}
    assert GROUPS["Occluded"] == {v.name for v in OCCLUDED}


def test_cell_from_fixture():
    eps = [json.loads(line) for line in FIXTURE.read_text().splitlines()]
    assert cell(eps, "Base view") == "75.0 (30.1–95.4)"
    assert cell(eps, "Occluded") == "0.0 (0.0–79.3)"
    assert cell(eps, "Elevation") == "n/a"


def test_table_and_difference_to_a1(tmp_path):
    table = main_table(load_arms(_results(tmp_path)))
    a1, a4 = table.splitlines()[2:4]
    assert a1.startswith("| A1 | ACT | 1 | ImageNet | 100.0 (96.3–100.0) | 0.0 (")
    assert a1.endswith("| – |")
    assert a4.endswith("| +100.0 (+100.0 to +100.0) |")


def test_incomplete_arm_is_left_out(tmp_path):
    _results(tmp_path, arms=("A1",))
    _results(tmp_path, arms=("A2",), inits=3)
    assert set(load_arms(tmp_path)) == {"A1"}


def test_duplicate_episode_raises(tmp_path):
    p = _results(tmp_path, arms=("A1",)) / "30_eval_A1" / "episodes.jsonl"
    lines = p.read_text().splitlines()
    p.write_text("\n".join([*lines[:-1], lines[0]]) + "\n")
    with pytest.raises(ValueError, match="A1"):
        load_arms(tmp_path)


def test_check_detects_edit(tmp_path):
    res, out, readme = _results(tmp_path / "r"), tmp_path / "f", tmp_path / "README.md"
    main(["--results", str(res), "--out", str(out)])
    assert (out / "shift_plot.png").stat().st_size > 10_000
    assert json.loads((out / "summary.json").read_text())["A4"]["Held-out, clear"]["rate"] == 1.0
    table = (out / "main_table.md").read_text()
    good = f"# T\n<!-- table:main_table -->\n{table}<!-- /table -->\n"
    readme.write_text(good)
    main(["--results", str(res), "--check", str(readme)])
    readme.write_text(good.replace("96.3", "97.3", 1))
    assert check_readme(readme, {"main_table": table}) != []
    with pytest.raises(SystemExit) as e:
        main(["--results", str(res), "--check", str(readme)])
    assert e.value.code == 1


def test_check_without_a_table_fails(tmp_path):
    (tmp_path / "README.md").write_text("no table")
    assert check_readme(tmp_path / "README.md", {"main_table": "| a |\n"}) != []


def _edge(root):
    from viewshift.report import EDGE_VIEWS

    edge = root / "edge"
    for name, p50 in (("fp32", 150.0), ("int8_knee", 60.0)):
        (edge / f"eval_{name}").mkdir(parents=True)
        (edge / f"bench_{name}.json").write_text(json.dumps(
            {"bytes": 137_000_000 if name == "fp32" else 40_000_000,
             "results": [{"threads": 1, "p50_ms": p50, "p99_ms": 200.0},
                         {"threads": 4, "p50_ms": p50 / 2, "p99_ms": 100.0}]}))
        with open(edge / f"eval_{name}" / "episodes.jsonl", "w") as f:
            for v in sorted(EDGE_VIEWS):
                for t in range(10):
                    f.writelines(json.dumps({"view": v, "task_id": t, "init_id": i,
                                            "success": i < 9}) + "\n" for i in range(10))
    return edge


def test_edge_table_from_fixture(tmp_path):
    from viewshift.report import edge_table

    rows = edge_table(_edge(tmp_path)).splitlines()
    assert len(rows) == 4  # header, rule, fp32, knee (no full-INT8 bench in the fixture)
    assert rows[2] == ("| A4, ONNX | FP32 | 137.0 | 150 / 200 | 75 / 100 | 5.0 | "
                       "90.0 (87.1–92.3) |")
    assert rows[3].startswith("| A4, ONNX | INT8, knee of the search | 40.0 | 60 / 200 |")


def test_edge_table_absent_without_bench(tmp_path):
    from viewshift.report import edge_table

    assert edge_table(tmp_path / "edge") is None


def test_check_covers_edge_table(tmp_path):
    from viewshift.report import edge_table

    res = _results(tmp_path / "results")
    _edge(res)
    out = tmp_path / "fig"
    main(["--results", str(res), "--out", str(out)])
    readme = tmp_path / "README.md"
    readme.write_text("<!-- table:main_table -->\n" + (out / "main_table.md").read_text()
                      + "<!-- /table -->\n")
    with pytest.raises(SystemExit):  # edge table missing from the README
        main(["--results", str(res), "--check", str(readme)])
    readme.write_text(readme.read_text() + "<!-- table:edge_table -->\n"
                      + edge_table(res / "edge") + "<!-- /table -->\n")
    main(["--results", str(res), "--check", str(readme)])
