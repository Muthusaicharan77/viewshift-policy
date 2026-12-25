import json

import numpy as np
import pytest

from viewshift.task_input import N_TASKS, STATE_DIM, add_task_input, one_hot


def test_one_hot():
    v = one_hot(7)
    assert v.dtype == np.float32 and v.shape == (N_TASKS,) and v[7] == 1 and v.sum() == 1
    with pytest.raises(ValueError):
        one_hot(10)


@pytest.fixture
def dataset(tmp_path):
    """Two tasks whose LeRobot task_index (0, 1) differs from their LIBERO task id (9, 7)."""
    pytest.importorskip("datasets")
    from viewshift.build_dataset import create_dataset, write_episodes
    from viewshift.camera import TRAIN1

    rng, n, root = np.random.default_rng(0), 15, tmp_path / "libero_spatial_TRAIN1"
    ds, states = create_dataset(root, "local/libero_spatial_TRAIN1", 20), []
    for task in ("cabinet bowl", "stove bowl"):
        ep = {k: rng.integers(0, 255, (n, 128, 128, 3), dtype=np.uint8)
              for k in ("front:az+0_el+0", "wrist")}
        ep.update(state=rng.standard_normal((n, 8)).astype(np.float32),
                  action=rng.standard_normal((n, 7)).astype(np.float32))
        write_episodes(ds, ep, TRAIN1, task)
        states.append(ep["state"])
    ds.finalize()
    (root / "episode_index.csv").write_text(
        "episode_index,demo_key,task_id,view_name,length\n"
        f"0,demo_0,9,az+0_el+0,{n}\n1,demo_0,7,az+0_el+0,{n}\n")
    return root, np.concatenate(states)


def test_added_to_a_dataset(dataset):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root, states = dataset
    add_task_input(root)
    add_task_input(root)  # a second call changes nothing
    ds = LeRobotDataset(repo_id="local/libero_spatial_TRAIN1", root=root)
    assert ds.meta.features["observation.state"]["shape"] == (STATE_DIM,)
    for i, task_id in ((0, 9), (14, 9), (15, 7), (29, 7)):
        s = ds[i]["observation.state"].numpy()
        np.testing.assert_array_equal(s, np.concatenate([states[i], one_hot(task_id)]))
    want = np.concatenate([states, np.repeat([one_hot(9), one_hot(7)], 15, axis=0)], axis=1)
    st = ds.meta.stats["observation.state"]
    np.testing.assert_allclose(st["mean"], want.mean(0), atol=1e-5)
    np.testing.assert_allclose(st["std"][8:], want.std(0)[8:], atol=1e-5)
    np.testing.assert_array_equal(st["max"][8:], want.max(0)[8:])
    assert {len(v) for k, v in st.items() if k != "count"} == {STATE_DIM}


def test_training_refuses_a_dataset_without_it(dataset, monkeypatch):
    from viewshift import train

    root, _ = dataset
    ran = []
    monkeypatch.setattr(train.subprocess, "run", lambda *a, **k: ran.append(a))
    argv = ["--arm", "A1", "--data", str(root.parent), "--out", str(root.parent / "o")]
    with pytest.raises(SystemExit):
        train.main(argv)
    assert not ran
    add_task_input(root)
    train.main(argv)
    assert len(ran) == 1
    assert json.loads((root / "meta" / "info.json").read_text())["total_frames"] == 30
