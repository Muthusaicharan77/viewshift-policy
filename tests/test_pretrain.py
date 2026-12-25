import csv
import json

import numpy as np
import pytest
import torch

from viewshift.build_dataset import create_dataset, write_episodes
from viewshift.camera import TRAIN3
from viewshift.pretrain import frame_table, info_nce, pair_sampler, retrieval_top1, train_xview

LENGTHS = {("demo_0", 0): 12, ("demo_1", 0): 9, ("demo_0", 1): 11}


@pytest.fixture
def index_csv(tmp_path):
    p = tmp_path / "episode_index.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode_index", "demo_key", "task_id", "view_name", "length"])
        i = 0
        for (demo, task), n in LENGTHS.items():
            for v in TRAIN3:
                w.writerow([i, demo, task, v.name, n])
                i += 1
    return p


def test_info_nce_perfect_pairs_low():
    z = torch.randn(32, 16, generator=torch.Generator().manual_seed(0))
    assert info_nce(z, z) < 0.2 < info_nce(z, z.roll(1, 0))


def test_info_nce_symmetric():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(8, 4, generator=g), torch.randn(8, 4, generator=g)
    assert torch.isclose(info_nce(a, b), info_nce(b, a))


def test_pairs_same_moment_different_view(index_csv):
    table = frame_table(index_csv)
    assert len(table) == 3 * sum(LENGTHS.values())
    pairs = pair_sampler(index_csv, stride=5)
    assert len(pairs) == 3 + 2 + 3  # frames 0,5,10 / 0,5 / 0,5,10
    for a, b in pairs:
        (da, ta, fa, va), (db, tb, fb, vb) = table[a], table[b]
        assert (da, ta, fa) == (db, tb, fb) and va != vb and fa % 5 == 0


def test_pairs_change_with_seed_and_split_by_demo(index_csv):
    assert pair_sampler(index_csv, seed=0) == pair_sampler(index_csv, seed=0)
    assert any(pair_sampler(index_csv, seed=0) != pair_sampler(index_csv, seed=s)
               for s in range(1, 5))
    table = frame_table(index_csv)
    held = pair_sampler(index_csv, demos={"demo_1"})
    assert {table[a][0] for a, _ in held} == {"demo_1"}


def test_retrieval_top1():
    z = torch.eye(10)
    assert retrieval_top1(z, z) == 1.0
    assert retrieval_top1(z, z.roll(1, 0)) == 0.0


def test_train_xview_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    data = tmp_path / "d"
    ds = create_dataset(data, "local/d", 20)
    rows = []
    for demo in ("demo_0", "demo_1"):
        img = lambda: rng.integers(0, 255, (10, 128, 128, 3), np.uint8)
        ep = {f"front:{v.name}": img() for v in TRAIN3}
        ep |= {"wrist": img(), "state": np.zeros((10, 8), np.float32),
               "action": np.zeros((10, 7), np.float32)}
        write_episodes(ds, ep, TRAIN3, "t")
        rows += [[len(rows) + j, demo, 0, v.name, 10] for j, v in enumerate(TRAIN3)]
    ds.finalize()
    with open(data / "episode_index.csv", "w", newline="") as f:
        csv.writer(f).writerows([["episode_index", "demo_key", "task_id", "view_name", "length"],
                                 *rows])
    out = tmp_path / "o"
    train_xview(data, out, epochs=2, batch=2, heldout={"demo_1"}, imagenet=False, workers=0,
                device="cpu")
    log = json.loads((out / "pretrain_log.json").read_text())
    assert len(log["loss_per_epoch"]) == 2
    assert 0 <= log["retrieval_top1_init"] <= 1 and 0 <= log["retrieval_top1_final"] <= 1
    sd = torch.load(out / "encoder_resnet18.pt")
    assert "layer4.1.conv2.weight" in sd and not any(k.startswith(("fc", "head")) for k in sd)
