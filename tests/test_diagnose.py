import numpy as np

from viewshift.diagnose import Watch


def test_watch_tells_the_two_bowls_apart(monkeypatch):
    from viewshift import render

    def scene(z2, hand):
        return {"akita_black_bowl_1_pos": np.array([0, 0, 1.0]),
                "akita_black_bowl_2_pos": np.array([0.3, 0.4, z2]),
                "robot0_eef_pos": np.array(hand), "plate_1_pos": np.array([0, 0, 0.9])}

    scenes = iter([scene(1.0, [0, 0, 1.5]), scene(1.2, [0.3, 0.4, 1.2])])
    monkeypatch.setattr(render, "observe", lambda env: next(scenes))

    class Policy:
        def reset(self, seed):
            pass

        def __call__(self, obs):
            return "action"

    w = Watch(Policy(), None)
    w.reset(0)
    assert w({}) == "action"
    assert w.result() == {"target_rise": 0.0, "target_near": 0.5, "target_to_plate": 0.0,
                          "other_rise": 0.2, "other_near": 0.0, "other_to_plate": 0.5}
