"""Write a pinned Kaggle notebook and start it as a saved run (kaggle CLI).

  KAGGLE_USER=<user> python scripts/kaggle_run.py --slug viewshift-policy-20-smoke \
      --cmd run.sh --input viewshift-policy-10-render [--no-gpu] [--dry-run]

The notebook clones this repo at HEAD (which must be pushed), installs it and runs the bash file.
It is kept as notebooks/<slug>.ipynb. The CLI reads its own token; this script never touches it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
URL = "https://github.com/Muthusaicharan77/viewshift-policy.git"
SETUP = """%%bash
set -eo pipefail
nvidia-smi --query-gpu=name --format=csv,noheader || echo "no GPU"
nproc; free -g | head -2
git clone -q {url} /tmp/viewshift-policy && cd /tmp/viewshift-policy && git checkout -q {commit}
git log --oneline -1
pip install -q -e '.[kaggle]' 2>&1 | tail -3
"""


def notebook(commit: str, body: str) -> dict:
    cells = [SETUP.format(url=URL, commit=commit),
             "%%bash\nset -eo pipefail\ncd /tmp/viewshift-policy\n" + body]
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                    "language": "python"}},
        "cells": [{"cell_type": "code", "id": f"c{i}", "metadata": {}, "outputs": [],
                   "execution_count": None, "source": c.splitlines(keepends=True)}
                  for i, c in enumerate(cells)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--cmd", type=Path, required=True, help="bash file to run after setup")
    ap.add_argument("--input", action="append", default=[], help="notebook whose output to mount")
    ap.add_argument("--dataset", action="append", default=[], help="own private dataset to mount")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    user, gpu = os.environ["KAGGLE_USER"], not a.no_gpu

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True,
                              text=True).stdout.strip()

    commit = git("rev-parse", "HEAD")
    if not git("branch", "-r", "--contains", commit):
        raise SystemExit(f"{commit[:7]} is not pushed; Kaggle could not check it out")
    text = json.dumps(notebook(commit, a.cmd.read_text()), indent=1)
    (REPO / "notebooks" / f"{a.slug}.ipynb").write_text(text + "\n")
    meta = {
        "id": f"{user}/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": "true",
        "enable_gpu": str(gpu).lower(), "enable_internet": "true",
        "kernel_sources": [f"{user}/{s}" for s in a.input],
        "dataset_sources": [f"{user}/{s}" for s in a.dataset], "competition_sources": [], "model_sources": [],
    }
    if a.dry_run:
        print(json.dumps(meta, indent=2))
        return
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / f"{a.slug}.ipynb").write_text(text)
        (Path(d) / "kernel-metadata.json").write_text(json.dumps(meta))
        cmd = [os.environ.get("KAGGLE", "kaggle"), "kernels", "push", "-p", d]
        subprocess.run(cmd + (["--accelerator", "NvidiaTeslaT4"] if gpu else []), check=True)


if __name__ == "__main__":
    main()
