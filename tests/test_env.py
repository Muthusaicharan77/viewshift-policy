from importlib.metadata import version


def test_imports():
    import onnxruntime  # noqa: F401
    import optuna  # noqa: F401
    import torch  # noqa: F401
    from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: F401

    assert version("lerobot") == "0.7.1"
    import viewshift

    assert viewshift.__version__ == "0.1.0"
