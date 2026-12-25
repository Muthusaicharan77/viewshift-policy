"""The task number as a policy input: 10 values (one 1, nine 0) appended to the 8-dim robot state.

LIBERO-Spatial tasks 7 and 9 start from the same scene and differ only in which bowl is meant, and
neither ACT nor Diffusion Policy in LeRobot reads the instruction. Every arm gets this input.

  python -m viewshift.task_input <dir>/libero_spatial_TRAIN1   # rewrites that dataset in place
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

KEY = "observation.state"
ROBOT_DIM, N_TASKS = 8, 10
STATE_DIM = ROBOT_DIM + N_TASKS


def one_hot(task_id: int) -> np.ndarray:
    if not 0 <= task_id < N_TASKS:
        raise ValueError(f"task id {task_id} is not in 0..{N_TASKS - 1}")
    v = np.zeros(N_TASKS, np.float32)
    v[task_id] = 1
    return v


def state_dim(root: Path) -> int:
    info = json.loads((Path(root) / "meta" / "info.json").read_text())
    return info["features"][KEY]["shape"][0]


def add_task_input(root: Path) -> None:
    """Append the task number to every state of a LeRobot v3 dataset, and to its statistics.

    The task id comes from episode_index.csv (LeRobot's own task_index is only first-seen order).
    info.json is written last, so a dataset that was cut off half-way is never taken as done; the
    per-episode statistics in meta/episodes keep 8 values (training reads only stats.json)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    if state_dim(root) == STATE_DIM:
        return
    with open(root / "episode_index.csv", newline="") as f:
        task_of = {int(r["episode_index"]): int(r["task_id"]) for r in csv.DictReader(f)}
    onehots = []
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        robot = np.array(table[KEY].to_pylist(), np.float32)
        if robot.shape[1] != ROBOT_DIM:
            raise ValueError(f"{path} has {robot.shape[1]} state values; start from a fresh copy")
        task = np.stack([one_hot(task_of[e]) for e in table["episode_index"].to_pylist()])
        onehots.append(task)
        full = np.concatenate([robot, task], axis=1)
        column = pa.FixedSizeListArray.from_arrays(pa.array(full.ravel()), STATE_DIM)
        table = table.set_column(table.column_names.index(KEY), KEY, column)
        # The schema metadata still describes 8 values; LeRobot takes the shape from info.json.
        pq.write_table(table.replace_schema_metadata(None), path)

    x = np.concatenate(onehots).astype(np.float64)
    extra = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0)}
    path = root / "meta" / "stats.json"
    stats = json.loads(path.read_text())
    for name, values in stats[KEY].items():
        if name.startswith("q") and name[1:].isdigit():
            values += np.quantile(x, int(name[1:]) / 100, axis=0).tolist()
        elif name != "count":
            values += extra[name].tolist()
    path.write_text(json.dumps(stats, indent=4))

    path = root / "meta" / "info.json"
    info = json.loads(path.read_text())
    info["features"][KEY]["shape"] = [STATE_DIM]
    path.write_text(json.dumps(info, indent=4))


if __name__ == "__main__":
    for d in sys.argv[1:]:
        add_task_input(Path(d))
        print(d, "state values:", state_dim(Path(d)))
