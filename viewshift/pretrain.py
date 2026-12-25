"""Cross-view contrastive pre-training of a resnet18: the same moment seen by two cameras is a
positive pair, every other pair in the batch a negative.

  python -m viewshift.pretrain --data <dir>/libero_spatial_TRAIN5 --out <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import Tensor, nn
from torchvision.ops.misc import FrozenBatchNorm2d

HELDOUT = {f"demo_{i}" for i in range(45, 50)}  # 5 of 50 demos per task, for the retrieval check


def _episodes(index_csv: Path) -> list[dict]:
    """Rows of episode_index.csv plus `start`, the episode's first global frame index."""
    with open(index_csv, newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["episode_index"]))
    start = 0
    for r in rows:
        r["length"], r["start"] = int(r["length"]), start
        start += r["length"]
    return rows


def frame_table(index_csv: Path) -> list[tuple[str, int, int, str]]:
    """(demo_key, task_id, frame, view_name) of every global frame index."""
    return [(r["demo_key"], int(r["task_id"]), t, r["view_name"])
            for r in _episodes(index_csv) for t in range(r["length"])]


def pair_sampler(index_csv: Path, stride: int = 5, seed: int = 0,
                 demos: set[str] | None = None) -> list[tuple[int, int]]:
    """For every stride-th moment of each demo, its frame indices in two random different views."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for r in _episodes(index_csv):
        if demos is None or r["demo_key"] in demos:
            groups[r["task_id"], r["demo_key"]].append(r)
    pairs = []
    for eps in groups.values():
        for t in range(0, eps[0]["length"], stride):
            a, b = rng.choice(len(eps), 2, replace=False)
            pairs.append((eps[a]["start"] + t, eps[b]["start"] + t))
    return pairs


def info_nce(z1: Tensor, z2: Tensor, temperature: float = 0.1) -> Tensor:
    logits = F.normalize(z1, dim=1) @ F.normalize(z2, dim=1).T / temperature
    target = torch.arange(len(z1), device=z1.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def retrieval_top1(z1: Tensor, z2: Tensor) -> float:
    """How often the nearest z2 (cosine) of a z1 is its own partner."""
    sim = F.normalize(z1, dim=1) @ F.normalize(z2, dim=1).T
    return (sim.argmax(1) == torch.arange(len(z1), device=z1.device)).float().mean().item()


class CrossViewEncoder(nn.Module):
    """resnet18 + projection head. Batch norm is frozen as in ACT: the encoder behaves the same
    after transfer, and batch statistics can't give away which images belong together."""

    def __init__(self, imagenet: bool = True):
        super().__init__()
        self.net = torchvision.models.resnet18(weights="IMAGENET1K_V1" if imagenet else None,
                                               norm_layer=FrozenBatchNorm2d)
        self.net.fc = nn.Identity()
        self.head = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))

    def features(self, img: Tensor) -> Tensor:
        return self.net((img - self.mean) / self.std)

    def forward(self, img: Tensor) -> Tensor:
        return self.head(self.features(img))


def load_fronts(data: Path, indices: list[int], workers: int) -> Tensor:
    """Front-camera frames at these global indices, uint8 (N, 3, 128, 128)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id=f"local/{data.name}", root=data)
    out = torch.empty(len(indices), 3, 128, 128, dtype=torch.uint8)
    n = 0
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, indices), batch_size=64,
                                         num_workers=workers)
    for b in loader:
        x = b["observation.images.front"]
        out[n : n + len(x)] = (x * 255).round().to(torch.uint8)
        n += len(x)
    return out


def _color_jitter():
    from lerobot.transforms import (
        BatchedImageTransforms,
        ImageTransformConfig,
        ImageTransformsConfig,
    )

    from viewshift.train import AUGMENT_TFS

    names = ("brightness", "contrast", "saturation", "hue")
    return BatchedImageTransforms(ImageTransformsConfig(
        enable=True, max_num_transforms=len(names),
        tfs={n: ImageTransformConfig(**AUGMENT_TFS[n]) for n in names}))


def train_xview(data: Path, out: Path, epochs: int = 30, max_hours: float = 3.0, batch: int = 256,
                lr: float = 3e-4, wd: float = 1e-4, stride: int = 5,
                heldout: set[str] = HELDOUT, imagenet: bool = True, workers: int = 4,
                device: str = "cuda", seed: int = 0) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    index = data / "episode_index.csv"
    train_demos = {r["demo_key"] for r in _episodes(index)} - set(heldout)
    # Only strided frames are ever used: decode them once and keep them on the GPU.
    table = frame_table(index)
    used = [i for i, (_, _, t, _) in enumerate(table) if t % stride == 0]
    frames = load_fronts(data, used, workers).to(device)
    where = {g: i for i, g in enumerate(used)}
    print(f"{len(used)} frames loaded, {time.perf_counter() - t0:.0f} s", flush=True)

    def get(ids) -> Tensor:
        return frames[[where[i] for i in ids]].float() / 255

    test = pair_sampler(index, stride, seed, demos=set(heldout))
    if len(test) > 1000:
        keep = np.random.default_rng(seed).choice(len(test), 1000, replace=False)
        test = [test[i] for i in keep]
    model = CrossViewEncoder(imagenet).to(device)

    @torch.no_grad()
    def retrieval() -> float:
        z = [torch.cat([model.features(get(ids[i : i + 256])) for i in range(0, len(ids), 256)])
             for ids in zip(*test, strict=True)]
        return retrieval_top1(*z)

    log = {"heldout_pairs": len(test), "retrieval_top1_init": retrieval(), "loss_per_epoch": [],
           "retrieval_top1_per_epoch": []}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    jitter = _color_jitter()
    for epoch in range(epochs):
        pairs = pair_sampler(index, stride, seed + 1 + epoch, demos=train_demos)
        order = torch.randperm(len(pairs)).tolist()
        losses = []
        for i in range(0, len(order) - batch + 1, batch):
            a, b = zip(*(pairs[j] for j in order[i : i + batch]), strict=True)
            loss = info_nce(model(jitter(get(a))), model(jitter(get(b))))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        log["loss_per_epoch"].append(float(np.mean(losses)))
        log["retrieval_top1_per_epoch"].append(retrieval())
        print(f"epoch {epoch + 1}: loss {log['loss_per_epoch'][-1]:.3f}, retrieval top-1 "
              f"{log['retrieval_top1_per_epoch'][-1]:.3f}", flush=True)
        if time.perf_counter() - t0 > max_hours * 3600:
            break
    log["retrieval_top1_final"] = log["retrieval_top1_per_epoch"][-1]
    log["wall_s"] = time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.net.state_dict().items()}, out / "encoder_resnet18.pt")
    (out / "pretrain_log.json").write_text(json.dumps(log, indent=2))
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    a = ap.parse_args()
    log = train_xview(a.data, a.out, a.epochs, a.max_hours, a.batch, a.lr, a.wd)
    print(f"retrieval top-1: {log['retrieval_top1_init']:.3f} -> {log['retrieval_top1_final']:.3f}")


if __name__ == "__main__":
    main()
