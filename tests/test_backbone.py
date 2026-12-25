import pytest
import torch
import torchvision
from lerobot.configs.types import FeatureType, PolicyFeature
from torchvision.ops.misc import FrozenBatchNorm2d

from viewshift.backbone import load_encoder, load_encoder_into_act, load_encoder_into_diffusion

FEATS = {
    "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128)),
    "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128)),
    "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
}
ACTION = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}


@pytest.fixture
def encoder(tmp_path):
    torch.manual_seed(1)
    sd = torchvision.models.resnet18(weights=None, norm_layer=FrozenBatchNorm2d).state_dict()
    sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    torch.save(sd, tmp_path / "e.pt")
    return tmp_path / "e.pt", sd


def act():
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    return ACTPolicy(ACTConfig(
        input_features=FEATS, output_features=ACTION, chunk_size=4, n_action_steps=4, dim_model=32,
        n_heads=2, dim_feedforward=32, n_encoder_layers=1, n_vae_encoder_layers=1,
        pretrained_backbone_weights=None, device="cpu"))


def diffusion(separate=True):
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    return DiffusionPolicy(DiffusionConfig(
        input_features=FEATS, output_features=ACTION, down_dims=(16, 32, 64),
        use_separate_rgb_encoder_per_camera=separate, pretrained_backbone_weights=None,
        device="cpu"))


def test_load_act_all_keys(encoder):
    path, sd = encoder
    p = act()
    assert load_encoder_into_act(p, path) == len(sd) == len(p.model.backbone.state_dict())
    for k, v in p.model.backbone.state_dict().items():
        assert torch.equal(v, sd[k]), k


@pytest.mark.parametrize("separate", [True, False])
def test_load_diffusion_all_keys(encoder, separate):
    path, sd = encoder
    p = diffusion(separate)
    assert load_encoder_into_diffusion(p, path) == len(sd)
    encoders = list(p.diffusion.rgb_encoder) if separate else [p.diffusion.rgb_encoder]
    assert len(encoders) == (2 if separate else 1)
    for bb in (e.backbone for e in encoders):
        assert torch.equal(bb[0].weight, sd["conv1.weight"])
        assert torch.equal(bb[1].running_mean, sd["bn1.running_mean"])
        assert torch.equal(bb[7][1].conv2.weight, sd["layer4.1.conv2.weight"])


def test_same_features_in_encoder_and_act(encoder):
    path, sd = encoder
    p = act()
    load_encoder(p, path)
    net = torchvision.models.resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
    net.load_state_dict(sd, strict=False)
    body = torch.nn.Sequential(*list(net.children())[:-2]).eval()
    x = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        assert torch.equal(p.model.backbone(x)["feature_map"], body(x))


@pytest.mark.parametrize("make", [act, diffusion])
def test_unmatched_key_raises(encoder, make):
    path, sd = encoder
    torch.save({k: v for k, v in sd.items() if k != "layer3.0.conv1.weight"}, path)
    with pytest.raises(ValueError, match="layer3|6.0.conv1"):
        load_encoder(make(), path)
