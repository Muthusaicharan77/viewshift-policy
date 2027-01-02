from viewshift.pi_cost import front, predict, repick


def test_predict_is_additive():
    c = {"a": 10.0, "b": 5.0}
    assert predict(40.0, c, []) == 40.0
    assert predict(40.0, c, ["a", "b"]) == 55.0


def test_front_drops_dominated_points():
    assert front([(1, 5), (2, 2), (3, 3), (5, 1), (1, 5)]) == [0, 1, 3, 4]


def test_repick_uses_pi_latency():
    # On the search machine trial 1 looked slow; on the Pi its FP32 group costs little.
    search = {"trials": [{"trial": 0, "fp32_groups": [], "mse": 0.1},
                         {"trial": 1, "fp32_groups": ["stem"], "mse": 0.001},
                         {"trial": 2, "fp32_groups": ["stem", "layer1"], "mse": 0.0009}]}
    r = repick(search, 40.0, {"stem": 42.0, "layer1": 120.0})
    assert [round(t["p50_ms_pi_pred"], 1) for t in r["trials"]] == [40.0, 42.0, 122.0]
    assert r["pareto"] == [0, 1, 2] and r["knee"] == 1 and r["knee_fp32_groups"] == ["stem"]

