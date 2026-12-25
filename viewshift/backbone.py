"""Load a pre-trained resnet18 encoder (viewshift.pretrain) into a LeRobot policy."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.nn import ModuleList

# DiffusionRgbEncoder keeps the resnet as Sequential(children[:-2]): conv1, bn1, relu, maxpool, ...
_SEQUENTIAL = {"conv1": "0", "bn1": "1", "layer1": "4", "layer2": "5", "layer3": "6", "layer4": "7"}


def _copy(backbone: torch.nn.Module, sd: dict) -> int:
    """Strict load, except BatchNorm's step counter, which a frozen-norm encoder doesn't have."""
    r = backbone.load_state_dict(sd, strict=False)
    missing = [k for k in r.missing_keys if not k.endswith("num_batches_tracked")]
    if missing or r.unexpected_keys:
        raise ValueError(f"encoder mismatch: missing {missing}, unexpected {r.unexpected_keys}")
    return len(sd)


def load_encoder_into_act(policy, path: Path) -> int:
    return _copy(policy.model.backbone, torch.load(path, map_location="cpu", weights_only=True))


def load_encoder_into_diffusion(policy, path: Path) -> int:
    """Into every camera's encoder (LeRobot 0.7.1 keeps one per camera by default; ACT shares one
    backbone between its cameras, so both policies start all cameras from the same weights)."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    mapped = {}
    for k, v in sd.items():
        head, rest = k.split(".", 1)
        mapped[f"{_SEQUENTIAL[head]}.{rest}"] = v
    enc = policy.diffusion.rgb_encoder
    for e in enc if isinstance(enc, ModuleList) else [enc]:
        _copy(e.backbone, mapped)
    return len(sd)


def load_encoder(policy, path: Path) -> int:
    """Returns the number of tensors loaded; raises if any backbone tensor is left out."""
    fn = {"act": load_encoder_into_act, "diffusion": load_encoder_into_diffusion}
    return fn[policy.config.type](policy, path)
