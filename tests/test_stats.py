import pytest

from viewshift.stats import paired_bootstrap_diff, pooled, wilson


def _eps(successes, view="v"):
    return [{"view": view, "task_id": t, "init_id": 0, "success": bool(s)}
            for t, s in enumerate(successes)]


def test_wilson_9_of_10():
    lo, hi = wilson(9, 10)
    assert abs(lo - 0.596) < 0.005 and abs(hi - 0.982) < 0.005


def test_wilson_bounds():
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0


def test_pooled_uses_only_named_views():
    rate, lo, hi = pooled(_eps([1, 1, 0, 0], "a") + _eps([1, 1, 1, 1], "b"), {"a"})
    assert rate == 0.5 and (lo, hi) == wilson(2, 4)


def test_pooled_without_episodes_raises():
    with pytest.raises(ValueError):
        pooled(_eps([1]), {"other"})


def test_bootstrap_identical_zero():
    eps = _eps([t % 2 == 0 for t in range(10)])
    m, lo, hi = paired_bootstrap_diff(eps, eps)
    assert m == 0 and lo <= 0 <= hi


def test_bootstrap_sign_and_order_independent():
    a, b = _eps([1] * 9 + [0]), _eps([0] * 9 + [1])
    m, lo, hi = paired_bootstrap_diff(a, b[::-1])
    assert m == pytest.approx(0.8) and 0 < lo <= m <= hi


def test_bootstrap_unpaired_raises():
    with pytest.raises(ValueError):
        paired_bootstrap_diff(_eps([1, 0]), _eps([1, 0, 1]))
