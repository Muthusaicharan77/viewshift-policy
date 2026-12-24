import numpy as np
import pytest

from viewshift.images import to_policy_image


def test_to_policy_image_flip():
    raw = np.zeros((2, 2, 3), dtype=np.uint8)
    raw[0, 0] = [1, 0, 0]  # top-left
    raw[1, 1] = [0, 0, 9]  # bottom-right
    out = to_policy_image(raw)
    assert out.shape == (2, 2, 3) and out.dtype == np.uint8
    # robosuite offscreen frames are upside down; the policy convention rotates them 180 degrees
    assert out[1, 1].tolist() == [1, 0, 0]
    assert out[0, 0].tolist() == [0, 0, 9]


def test_to_policy_image_contiguous():
    out = to_policy_image(np.zeros((128, 128, 3), dtype=np.uint8))
    assert out.flags["C_CONTIGUOUS"]


def test_to_policy_image_rejects_float():
    with pytest.raises(TypeError):
        to_policy_image(np.zeros((4, 4, 3), dtype=np.float32))


def test_remap_asset_paths(tmp_path):
    from viewshift.render import remap_asset_paths

    (tmp_path / "stable_scanned_objects" / "bowl").mkdir(parents=True)
    (tmp_path / "stable_scanned_objects" / "bowl" / "v.msh").write_bytes(b"")
    xml = (
        '<mujoco><asset>'
        '<mesh file="/Users/x/libero-dev/chiliocosm/assets/stable_scanned_objects/bowl/v.msh"/>'
        '<texture file="/keep/me.png"/><mesh name="no_file"/>'
        '</asset></mujoco>'
    )
    out = remap_asset_paths(xml, tmp_path)
    assert f'file="{tmp_path}/stable_scanned_objects/bowl/v.msh"' in out
    assert 'file="/keep/me.png"' in out  # no "assets" segment: untouched


def test_remap_asset_paths_missing_target_raises(tmp_path):
    import pytest as _pytest

    from viewshift.render import remap_asset_paths

    xml = '<mujoco><asset><mesh file="/a/assets/nope/x.msh"/></asset></mujoco>'
    with _pytest.raises(FileNotFoundError):
        remap_asset_paths(xml, tmp_path)


def test_parse_views():
    from viewshift.render import parse_views

    assert [v.name for v in parse_views("-45,0;30,15")] == ["az-45_el+0", "az+30_el+15"]
