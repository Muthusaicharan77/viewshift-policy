"""The study's training arms. configs/arms.yaml mirrors this table (checked by a test)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Arm:
    name: str
    policy: str  # "act" | "diffusion"
    dataset: str  # "TRAIN1" | "TRAIN3" | "TRAIN5"
    cameras: tuple[str, ...] = ("front", "wrist")
    augment: bool = False
    pretrained_encoder: str | None = None
    overrides: dict = field(default_factory=dict)  # --policy.<key>=<value>


# Every arm runs 10 of its predicted moves, then looks again and replans (docs/decisions.md,
# 2026-12-26): A1 went from 73 to 87/100 against running all 50.
_ACT = {"chunk_size": 50, "n_action_steps": 10}
_DP = {"noise_scheduler_type": "DDIM", "num_inference_steps": 10, "n_action_steps": 10}

ARMS: dict[str, Arm] = {a.name: a for a in [
    Arm("A1", "act", "TRAIN1", overrides=_ACT),
    Arm("A2", "act", "TRAIN1", augment=True, overrides=_ACT),
    Arm("A3", "act", "TRAIN3", overrides=_ACT),
    Arm("A4", "act", "TRAIN5", overrides=_ACT),
    Arm("A5", "act", "TRAIN5", pretrained_encoder="xview", overrides=_ACT),
    # A6 is the better of A4/A5 without the wrist camera: A4 (2026-12-26, docs/problems.md 18).
    Arm("A6", "act", "TRAIN5", cameras=("front",), overrides=_ACT),
    Arm("D1", "diffusion", "TRAIN1", overrides=_DP),
    # D2 would get the xview encoder only if A5 beat A4; it did not.
    Arm("D2", "diffusion", "TRAIN5", overrides=_DP),
]}
