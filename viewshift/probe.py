"""Problem 18: does a backbone still see where things are from new camera angles?

Renders held-out demos (45-49, never used by the cross-view pre-training) and probe-training demos
(40-44) from the TRAIN5 and TEST12 views, takes the layer4 feature map that ACT reads from each
backbone, fits a ridge probe on the TRAIN5 views that predicts hand, bowl and plate positions, and
reports the probe's error per test view. Also: cross-view retrieval from the base view and how far
each policy's backbone moved from its starting weights.

  python -m viewshift.probe --demos /tmp/libero --out <dir> \
      --encoder xview=<encoder_resnet18.pt> --ckpt A1=<pretrained_model> ...
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import Tensor, nn
from torchvision.ops.misc import FrozenBatchNorm2d

LABELS = ("hand", "bowl_1", "bowl_2", "plate")
_OBS = {"hand": "robot0_eef_pos", "bowl_1": "akita_black_bowl_1_pos",
        "bowl_2": "akita_black_bowl_2_pos", "plate": "plate_1_pos"}
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
PROBE_DEMOS, TEST_DEMOS = range(40, 45), range(45, 50)
ALPHAS = (1e1, 1e2, 1e3, 1e4, 1e5)


# ---------- backbones: resnet18 up to layer4, as ACT uses it ----------

class Layer4(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
        self.body = nn.Sequential(*list(r.children())[:-2])
        self.names = ["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"]

    def load(self, sd: dict[str, Tensor]) -> Layer4:
        mapped = {}
        for k, v in sd.items():
            head, rest = k.split(".", 1)
            if head in self.names:
                mapped[f"body.{self.names.index(head)}.{rest}"] = v
        r = self.load_state_dict(mapped, strict=False)
        missing = [k for k in r.missing_keys if not k.endswith("num_batches_tracked")]
        if missing or r.unexpected_keys:
            raise ValueError(f"backbone mismatch: missing {missing}, unexpected {r.unexpected_keys}")
        return self

    def forward(self, x: Tensor) -> Tensor:
        return self.body(x)


def backbone_state(ckpt: Path) -> dict[str, Tensor]:
    """resnet keys (conv1.weight, layer1.0..., no prefix) of an ACT checkpoint's backbone."""
    from safetensors.torch import load_file

    sd = load_file(str(Path(ckpt) / "model.safetensors"))
    pre = "model.backbone."
    out = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    if not out:
        raise ValueError(f"no {pre}* tensors in {ckpt}")
    return out


def act_backbone(ckpt: Path) -> Layer4:
    return Layer4().load(backbone_state(ckpt)).eval()


def imagenet_state() -> dict[str, Tensor]:
    r = torchvision.models.resnet18(weights="IMAGENET1K_V1", norm_layer=FrozenBatchNorm2d)
    return {k: v for k, v in r.state_dict().items() if not k.startswith("fc.")}


def resnet_from_encoder(path: Path) -> Layer4:
    return Layer4().load(torch.load(path, map_location="cpu", weights_only=True)).eval()


def drift(trained: dict[str, Tensor], start: dict[str, Tensor]) -> float:
    """||trained - start|| / ||start|| over learned weights (batch-norm running stats excluded)."""
    keys = [k for k in start if "running_" not in k and "num_batches" not in k]
    num = sum(float(((trained[k].double() - start[k].double()) ** 2).sum()) for k in keys)
    den = sum(float((start[k].double() ** 2).sum()) for k in keys)
    return (num / den) ** 0.5


@torch.no_grad()
def layer4_features(net: nn.Module, imgs: np.ndarray, device: str = "cuda",
                    batch: int = 256) -> Tensor:
    """uint8 (N, H, W, 3) -> flattened layer4 maps (N, C*h*w), float32 on CPU."""
    net = net.to(device)
    out = []
    for i in range(0, len(imgs), batch):
        x = torch.from_numpy(imgs[i : i + batch]).to(device).permute(0, 3, 1, 2).float() / 255
        x = (x - _MEAN.to(device)) / _STD.to(device)
        out.append(net(x).flatten(1).float().cpu())
    return torch.cat(out)


# ---------- probe and metrics ----------

def ridge_fit(x: Tensor, y: Tensor, alpha: float) -> dict:
    """Ridge regression on standardised features, solved in float64 (dual form when N < D)."""
    x, y = x.double(), y.double()
    mu, sd = x.mean(0), x.std(0) + 1e-6
    ym = y.mean(0)
    z = (x - mu) / sd
    n, d = z.shape
    if n < d:
        k = z @ z.T
        a = torch.linalg.solve(k + alpha * torch.eye(n, dtype=k.dtype, device=k.device), y - ym)
        w = z.T @ a
    else:
        g = z.T @ z
        w = torch.linalg.solve(g + alpha * torch.eye(d, dtype=g.dtype, device=g.device),
                               z.T @ (y - ym))
    return {"mu": mu, "sd": sd, "ym": ym, "w": w}


def ridge_predict(fit: dict, x: Tensor) -> Tensor:
    return ((x.double().to(fit["w"].device) - fit["mu"]) / fit["sd"]) @ fit["w"] + fit["ym"]


def position_errors(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Mean Euclidean error in cm per object (labels are 4 x xyz in metres) and their mean."""
    e = np.linalg.norm((np.asarray(pred) - np.asarray(true)).reshape(len(true), -1, 3), axis=2)
    out = {n: float(e[:, i].mean() * 100) for i, n in enumerate(LABELS)}
    out["mean"] = float(np.mean(list(out.values())))
    return out


def retrieval_by_view(base: Tensor, others: dict[str, Tensor]) -> dict[str, float]:
    """Per view: how often the nearest base-view frame (cosine) of a frame is the same moment."""
    from viewshift.pretrain import retrieval_top1

    return {v: retrieval_top1(f, base) for v, f in others.items()}


# ---------- rendering (Kaggle) ----------

def collect(suite: str, demos_root: Path, tasks: list[int], demo_ids: list[int], views: list,
            stride: int) -> dict:
    """Every stride-th frame of the chosen demos: front images per view (V, N, H, W, 3) uint8,
    labels (N, 12) world positions in metres, and the demo index and task of each frame."""
    import h5py

    from viewshift.camera import ViewSpec
    from viewshift.images import to_policy_image
    from viewshift.libero_io import demo_files, make_env
    from viewshift.render import (
        FRONT_KEY,
        _robosuite_env,
        apply_view,
        base_camera,
        load_demo_model,
        observe,
    )

    files = demo_files(suite, demos_root)
    imgs = {v.name: [] for v in views}
    labels, demo, task = [], [], []
    for task_id in tasks:
        env = make_env(suite, task_id)
        env.reset()
        with h5py.File(files[task_id], "r") as h:
            for d in demo_ids:
                grp = h["data"][f"demo_{d}"]
                load_demo_model(env, grp.attrs["model_file"])
                base = base_camera(env)
                rs = _robosuite_env(env)
                states = grp["states"][()]
                for s in states[::stride]:
                    rs.sim.set_state_from_flattened(s)
                    rs.sim.forward()
                    apply_view(env, ViewSpec("base", 0.0, 0.0), base)
                    o = observe(env)
                    labels.append(np.concatenate([np.asarray(o[_OBS[n]]) for n in LABELS]))
                    demo.append(d)
                    task.append(task_id)
                    for v in views:
                        apply_view(env, v, base)
                        imgs[v.name].append(to_policy_image(observe(env)[FRONT_KEY]))
        env.close()
        print(f"task {task_id}: {len(labels)} frames", flush=True)
    return {"views": [v.name for v in views],
            "images": np.stack([np.stack(imgs[v.name]) for v in views]),
            "labels": np.asarray(labels, dtype=np.float64), "demo": np.asarray(demo),
            "task": np.asarray(task)}


def probe_one(net: nn.Module, data: dict, train_views: list[str], test_views: list[str],
              device: str) -> dict:
    """Fit on train_views x PROBE_DEMOS (alpha chosen on demo 44), report on TEST_DEMOS."""
    names = data["views"]
    is_probe = np.isin(data["demo"], list(PROBE_DEMOS))
    is_test = np.isin(data["demo"], list(TEST_DEMOS))
    feats = {v: layer4_features(net, data["images"][names.index(v)], device) for v in names}
    y = torch.from_numpy(data["labels"])

    def stack(views, mask):
        return (torch.cat([feats[v][mask] for v in views]),
                torch.cat([y[mask] for _ in views]))

    fit_mask = is_probe & (data["demo"] != PROBE_DEMOS[-1])
    sel_mask = data["demo"] == PROBE_DEMOS[-1]
    xf, yf = stack(train_views, fit_mask)
    xs, ys = stack(train_views, sel_mask)
    xf, yf = xf.to(device), yf.to(device)
    scores = {}
    for a in ALPHAS:
        p = ridge_predict(ridge_fit(xf, yf, a), xs).cpu().numpy()
        scores[a] = position_errors(p, ys.numpy())["mean"]
    alpha = min(scores, key=scores.get)
    x, yy = stack(train_views, is_probe)
    fit = ridge_fit(x.to(device), yy.to(device), alpha)
    errors = {v: position_errors(ridge_predict(fit, feats[v][is_test]).cpu().numpy(),
                                 data["labels"][is_test]) for v in test_views}
    pooled = {v: f[is_test].view(int(is_test.sum()), 512, -1).mean(2) for v, f in feats.items()}
    retr = retrieval_by_view(pooled["az+0_el+0"], {v: pooled[v] for v in test_views})
    return {"alpha": alpha, "alpha_scores": scores, "errors": errors, "retrieval": retr}


def main() -> None:
    from viewshift.camera import TEST12, TRAIN5
    from viewshift.gl import setup_gpu_egl

    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--encoder", action="append", default=[], help="name=encoder_resnet18.pt")
    ap.add_argument("--ckpt", action="append", default=[], help="arm=pretrained_model dir")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--tasks", default="0-9")
    a = ap.parse_args()
    setup_gpu_egl()
    from viewshift.build_dataset import _parse_tasks

    a.out.mkdir(parents=True, exist_ok=True)
    views = list({v.name: v for v in [*TRAIN5, *TEST12]}.values())
    t0 = time.perf_counter()
    cache = a.out / "frames.npz"
    if cache.exists():
        data = dict(np.load(cache, allow_pickle=False))
        data["views"] = list(data["views"])
    else:
        data = collect("libero_spatial", a.demos, _parse_tasks(a.tasks),
                       [*PROBE_DEMOS, *TEST_DEMOS], views, a.stride)
        np.savez(cache, **{k: np.asarray(v) for k, v in data.items()})
    print(f"{data['images'].shape} frames x views, {time.perf_counter() - t0:.0f} s", flush=True)

    start = {"imagenet": imagenet_state()}
    for spec in a.encoder:
        name, path = spec.split("=", 1)
        start[name] = torch.load(path, map_location="cpu", weights_only=True)
    nets = {n: Layer4().load(sd).eval() for n, sd in start.items()}
    result = {"views_train": [v.name for v in TRAIN5], "views_test": [v.name for v in TEST12],
              "frames": len(data["labels"]), "drift": {}, "probe": {}}
    for spec in a.ckpt:
        arm, path = spec.split("=", 1)
        sd = backbone_state(Path(path))
        nets[arm] = Layer4().load(sd).eval()
        init = "xview" if arm == "A5" else "imagenet"
        result["drift"][arm] = {"from": init, "relative_l2": drift(sd, start[init])}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, net in nets.items():
        result["probe"][name] = probe_one(net, data, result["views_train"], result["views_test"],
                                          device)
        e = result["probe"][name]["errors"]
        print(name, "alpha", result["probe"][name]["alpha"],
              " ".join(f"{v}:{e[v]['mean']:.1f}" for v in result["views_test"]), flush=True)
    (a.out / "probe.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps(result["drift"], indent=1))


if __name__ == "__main__":
    main()
