"""ONNX export of ACT: graph interface, parity with PyTorch, numpy pre/post-processing."""

import json

import numpy as np
import pytest

from viewshift.evaluate import onnx_policy_fn, torch_policy_fn
from viewshift.export_onnx import export, numpy_post, numpy_pre, parity


def _tiny_act(path, cameras=("front", "wrist"), chunk=50, n_action_steps=50):
    """Small random ACT at 128x128 with non-trivial normalisation stats, saved like a checkpoint."""
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    torch.manual_seed(0)
    img = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128))
    inputs = {f"observation.images.{c}": img for c in cameras}
    inputs["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(18,))
    cfg = ACTConfig(
        input_features=inputs,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        chunk_size=chunk, n_action_steps=n_action_steps, dim_model=32, n_heads=2,
        dim_feedforward=32, n_encoder_layers=1, n_vae_encoder_layers=1, latent_dim=4,
        pretrained_backbone_weights=None, device="cpu", push_to_hub=False)
    g = torch.Generator().manual_seed(1)
    stats = {k: {"mean": torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1),
                 "std": torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)}
             for k in inputs if "images" in k}
    stats["observation.state"] = {"mean": torch.randn(18, generator=g),
                                  "std": torch.rand(18, generator=g) + 0.1}
    stats["action"] = {"mean": torch.randn(7, generator=g), "std": torch.rand(7, generator=g) + 0.1}
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    ACTPolicy(cfg).save_pretrained(path)
    pre.save_pretrained(path)
    post.save_pretrained(path)
    return path


def _obs(rng, task_id=3):
    return {"front": rng.integers(0, 256, (128, 128, 3), dtype=np.uint8),
            "wrist": rng.integers(0, 256, (128, 128, 3), dtype=np.uint8),
            "state": rng.normal(size=8).astype(np.float32), "task": "t", "task_id": task_id}


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    ckpt = _tiny_act(tmp_path_factory.mktemp("ckpt"))
    out = tmp_path_factory.mktemp("onnx")
    export(ckpt, out)
    return ckpt, out


def test_onnx_input_names(exported):
    import onnx

    _, out = exported
    m = onnx.load(out / "policy.onnx")
    assert [i.name for i in m.graph.input] == ["front", "wrist", "state"]
    assert [o.name for o in m.graph.output] == ["actions"]
    dims = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
    assert dims == [1, 50, 7]


def test_parity_random_act(exported):
    ckpt, out = exported
    assert parity(ckpt, out) < 1e-4


def test_norm_roundtrip(exported):
    _, out = exported
    norm = json.loads((out / "norm.json").read_text())
    a = np.random.default_rng(0).normal(size=(50, 7)).astype(np.float32)
    s = norm["action"]
    normed = (a - np.asarray(s["mean"])) / (np.asarray(s["std"]) + norm["eps"])
    np.testing.assert_allclose(numpy_post(normed.astype(np.float32), norm), a, atol=1e-6)


def test_numpy_pre_matches_lerobot_preprocessor(exported):
    import torch

    ckpt, out = exported
    norm = json.loads((out / "norm.json").read_text())
    fn = torch_policy_fn(ckpt, device="cpu")
    obs = _obs(np.random.default_rng(1))
    batch = {f"observation.images.{c}": torch.from_numpy(obs[c]).permute(2, 0, 1)[None].float() / 255
             for c in ("front", "wrist")}
    from viewshift.task_input import one_hot
    batch["observation.state"] = torch.from_numpy(np.concatenate([obs["state"], one_hot(3)]))[None]
    batch["task"] = ["t"]
    want = fn.pre(batch)
    got = numpy_pre(obs, norm)
    for name, key in (("front", "observation.images.front"), ("wrist", "observation.images.wrist"),
                      ("state", "observation.state")):
        np.testing.assert_allclose(got[name], want[key].numpy(), atol=1e-6)
        assert got[name].dtype == np.float32


@pytest.mark.parametrize("n_action_steps", [None, 10])
def test_onnx_policy_fn_matches_torch_policy_fn(exported, n_action_steps):
    ckpt, out = exported
    t = torch_policy_fn(ckpt, device="cpu", n_action_steps=n_action_steps)
    o = onnx_policy_fn(out, n_action_steps=n_action_steps)
    assert o.n_action_steps == t.n_action_steps
    rng = np.random.default_rng(2)
    t.reset(0)
    o.reset(0)
    for _ in range(2 * t.n_action_steps + 1):  # crosses two replanning points
        obs = _obs(rng)
        np.testing.assert_allclose(o(obs), t(obs), atol=1e-4)


def test_single_camera_export(tmp_path):
    ckpt = _tiny_act(tmp_path / "ckpt", cameras=("front",), chunk=8, n_action_steps=8)
    export(ckpt, tmp_path / "onnx")
    norm = json.loads((tmp_path / "onnx" / "norm.json").read_text())
    assert norm["cameras"] == ["front"]
    assert parity(ckpt, tmp_path / "onnx", n=4) < 1e-4
