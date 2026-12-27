import numpy as np
import pytest
import torch

from viewshift.probe import (
    LABELS,
    act_backbone,
    drift,
    layer4_features,
    position_errors,
    resnet_from_encoder,
    retrieval_by_view,
    ridge_fit,
    ridge_predict,
)


def test_ridge_recovers_linear_map():
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.normal(size=(400, 30)))
    w = torch.tensor(rng.normal(size=(30, 4)))
    y = x @ w + 3.0
    fit = ridge_fit(x, y, alpha=1e-6)
    assert torch.allclose(ridge_predict(fit, x), y, atol=1e-4)


def test_ridge_alpha_shrinks():
    x = torch.randn(50, 10, dtype=torch.float64)
    y = x[:, :1] * 5
    small, big = ridge_fit(x, y, 1e-3), ridge_fit(x, y, 1e6)
    assert big["w"].abs().sum() < small["w"].abs().sum()


def test_position_errors_in_cm_per_object():
    y = np.zeros((2, len(LABELS) * 3))
    p = y.copy()
    p[:, 0] = 0.03  # hand x off by 3 cm
    p[:, 4] = 0.04  # bowl_1 y off by 4 cm
    e = position_errors(p, y)
    assert e == pytest.approx({"hand": 3.0, "bowl_1": 4.0, "bowl_2": 0.0, "plate": 0.0, "mean": 1.75})


def act_policy():
    from tests.test_backbone import act

    torch.manual_seed(3)
    return act()


def test_act_backbone_round_trip(tmp_path):
    p = act_policy()
    p.save_pretrained(tmp_path)
    bb = act_backbone(tmp_path)
    img = torch.rand(2, 3, 128, 128)
    want = p.model.backbone(img)["feature_map"]
    got = bb(img)
    assert got.shape == (2, 512, 4, 4)
    assert torch.allclose(got, want, atol=1e-5)


def test_encoder_file_gives_same_net(tmp_path):
    from viewshift.pretrain import CrossViewEncoder

    enc = CrossViewEncoder(imagenet=False)
    torch.save(enc.net.state_dict(), tmp_path / "e.pt")
    bb = resnet_from_encoder(tmp_path / "e.pt")
    img = torch.rand(2, 3, 128, 128)
    pooled = bb(img).mean((2, 3))
    assert torch.allclose(pooled, enc.net(img), atol=1e-5)


def test_layer4_features_normalise_and_flatten():
    calls = []

    class Net(torch.nn.Module):
        def forward(self, x):
            calls.append(x)
            return x[:, :, :2, :2]

    imgs = np.full((3, 128, 128, 3), 255, dtype=np.uint8)
    f = layer4_features(Net(), imgs, device="cpu", batch=2)
    assert f.shape == (3, 12)
    # ImageNet normalisation of a white image, red channel: (1 - 0.485) / 0.229
    assert calls[0][0, 0, 0, 0].item() == pytest.approx((1 - 0.485) / 0.229, rel=1e-5)


def test_drift_zero_for_same_and_positive_otherwise():
    a = {"w": torch.ones(4), "bn.running_mean": torch.zeros(2)}
    b = {"w": torch.ones(4) * 2, "bn.running_mean": torch.ones(2)}
    assert drift(a, a) == 0.0
    assert drift(b, a) == pytest.approx(1.0)  # running stats are not weights


def test_retrieval_by_view():
    base = torch.eye(4)
    same = {"v": base.clone(), "w": base[[1, 0, 2, 3]]}
    r = retrieval_by_view(base, same)
    assert r == {"v": 1.0, "w": 0.5}
