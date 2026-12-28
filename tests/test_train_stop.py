import sys
import time

import pytest

from viewshift.train import run_until_checkpoint

# A stand-in for lerobot-train: writes checkpoints/000010, points `last` at it, then keeps running.
FAKE = """
import os, sys, time
ck = os.path.join(sys.argv[1], "checkpoints")
os.makedirs(os.path.join(ck, "000010"), exist_ok=True)
time.sleep(0.3)
os.symlink("000010", os.path.join(ck, "last"))
time.sleep(600)
"""


def test_stops_once_last_points_at_step(tmp_path):
    t0 = time.perf_counter()
    run_until_checkpoint([sys.executable, "-c", FAKE, str(tmp_path)], tmp_path, 10, poll=0.1)
    assert time.perf_counter() - t0 < 30
    assert (tmp_path / "checkpoints" / "last").resolve().name == "000010"


def test_raises_if_training_dies_first(tmp_path):
    with pytest.raises(RuntimeError, match="exited with code 3"):
        run_until_checkpoint([sys.executable, "-c", "raise SystemExit(3)"], tmp_path, 10, poll=0.1)


def test_raises_if_training_ends_without_that_checkpoint(tmp_path):
    with pytest.raises(RuntimeError, match="without checkpoint 000010"):
        run_until_checkpoint([sys.executable, "-c", "pass"], tmp_path, 10, poll=0.1)
