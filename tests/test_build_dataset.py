import pytest

from viewshift.build_dataset import FEATURES, check_chunk_fits, demo_lengths, plan_episodes
from viewshift.camera import TRAIN3


def test_one_episode_per_view():
    rows = plan_episodes([("demo_0", 0, 15), ("demo_1", 0, 30)], TRAIN3)
    assert [r.length for r in rows] == [15, 15, 15, 30, 30, 30]
    assert [r.view_name for r in rows[:3]] == [v.name for v in TRAIN3]
    assert [r.demo_key for r in rows] == ["demo_0"] * 3 + ["demo_1"] * 3


def test_chunk_guard():
    with pytest.raises(ValueError):
        check_chunk_fits(min_len=15, chunk_size=20)
    check_chunk_fits(min_len=75, chunk_size=50)


def test_features_schema():
    assert set(FEATURES) == {
        "observation.images.front", "observation.images.wrist", "observation.state", "action"
    }
    assert FEATURES["observation.images.front"]["shape"] == (128, 128, 3)
    assert FEATURES["observation.images.front"]["dtype"] == "video"
    assert FEATURES["observation.images.wrist"]["shape"] == (128, 128, 3)
    assert FEATURES["observation.state"] == {"dtype": "float32", "shape": (8,), "names": None}
    assert FEATURES["action"]["shape"] == (7,) and FEATURES["action"]["dtype"] == "float32"


def test_demo_lengths_from_fake_h5(tmp_path):
    pytest.importorskip("h5py")
    from tests.fixtures.make_fake_h5 import make_fake_h5

    f = make_fake_h5(tmp_path / "t_demo.hdf5")
    assert demo_lengths(f) == [("demo_0", 15), ("demo_1", 30)]


def test_write_episodes_roundtrip(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("datasets")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from viewshift.build_dataset import write_episodes

    rng = np.random.default_rng(0)
    n = 15
    ep = {f"front:{v.name}": rng.integers(0, 255, (n, 128, 128, 3), dtype=np.uint8) for v in TRAIN3}
    ep.update(wrist=rng.integers(0, 255, (n, 128, 128, 3), dtype=np.uint8),
              state=rng.standard_normal((n, 8)).astype(np.float32),
              action=rng.standard_normal((n, 7)).astype(np.float32))
    root = tmp_path / "ds"
    from viewshift.build_dataset import create_dataset

    ds = create_dataset(root, "local/test", 20)
    write_episodes(ds, ep, TRAIN3, "pick up the bowl")
    ds.finalize()

    back = LeRobotDataset(repo_id="local/test", root=root)
    assert back.meta.total_episodes == 3 and back.meta.total_frames == 3 * n
    item = back[n]  # first frame of the second view's episode
    assert tuple(item["observation.images.front"].shape) == (3, 128, 128)
    assert tuple(item["observation.state"].shape) == (8,)
    np.testing.assert_allclose(item["action"].numpy(), ep["action"][0], atol=1e-6)
    assert item["task"] == "pick up the bowl"
    front = item["observation.images.front"].permute(1, 2, 0).numpy() * 255
    assert np.abs(front - ep["front:az-40_el+0"][0]).mean() < 25  # noise frames: codec worst case


def test_union_views_dedup():
    from viewshift.build_dataset import union_views

    names = [v.name for v in union_views(["TRAIN1", "TRAIN3", "TRAIN5"])]
    assert len(names) == 5 and names[0] == "az+0_el+0" and len(set(names)) == 5
