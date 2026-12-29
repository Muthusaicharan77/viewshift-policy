from viewshift.edge_frames import HELD_DEMOS, split_frames


def _rows():
    rows, ep = [], 0
    for demo in range(50):
        for view in ("az+0_el+0", "az+20_el+0"):
            rows.append({"episode": ep, "demo": demo, "task_id": demo % 10, "view": view,
                         "length": 5 + demo % 3})
            ep += 1
    return rows


def test_split_keeps_demos_apart_and_indexes_match():
    rows = _rows()
    s = split_frames(rows, 40, 20)
    assert len(s["calib"]) == 40 and len(s["held"]) == 20
    demo_of = {r["episode"]: r["demo"] for r in rows}
    assert all(demo_of[ep] not in HELD_DEMOS for _, ep, _ in s["calib"])
    assert all(demo_of[ep] in HELD_DEMOS for _, ep, _ in s["held"])
    starts, g = {}, 0
    for r in rows:
        starts[r["episode"]] = g
        g += r["length"]
    for part in s.values():
        assert len(set(part)) == len(part)
        assert all(g == starts[ep] + t for g, ep, t in part)


def test_split_is_seeded():
    assert split_frames(_rows(), 10, 10, seed=3) == split_frames(_rows(), 10, 10, seed=3)
    assert split_frames(_rows(), 10, 10, seed=3) != split_frames(_rows(), 10, 10, seed=4)
