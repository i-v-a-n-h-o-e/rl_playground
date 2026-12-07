"""Unknown outcomes on the current boundaries, independent of archived weights."""

from math import hypot

import numpy as np
import pytest

from chauffeur_evader.chauffeur_benchmarks import _save_figure
from chauffeur_evader.chauffeur_evaluation import _ppo_rollouts, heuristic_pursuer
from chauffeur_evader.chauffeur_ppo import ChauffeurPPOEnv
from chauffeur_evader.chauffeur_theory import geometry
from chauffeur_evader.episode import rollout_classical
from chauffeur_evader.policy import Feedback
from chauffeur_evader.protocol import MAIN


def test_former_gray_start_with_protection():
    start = (-2.3, -0.2)
    classical = rollout_classical(start)
    heuristic = rollout_classical(start, pursuer=heuristic_pursuer)
    assert classical.outcome == "capture"
    assert classical.trajectory[-1].time == pytest.approx(14.139591993, abs=1e-6)
    assert heuristic.outcome == "time_limit"
    assert heuristic.trajectory[-1].time == MAIN.game.horizon


def test_missing_course_after_se_preserves_last_arrival(tmp_path, monkeypatch):
    start = (0.19358403378625447, 0.3219735390860646)
    turn = 0.036021292209625244
    actions = []
    original = Feedback.response

    def predict(state, config, observation):
        actions.append(state)
        return turn

    def fail_after_arrival(self, phi):
        return original(self, phi) if len(actions) == 1 else None

    monkeypatch.setattr(Feedback, "response", fail_after_arrival)
    (run,) = _ppo_rollouts(predict, [start], MAIN.game)
    assert run.outcome == "unsupported"
    initial, last = run.trajectory
    assert actions == [initial.state, last.state]
    assert last.event == "SE" and 0 < last.time < MAIN.game.dt
    assert hypot(*last.state) > MAIN.game.beta
    figure = tmp_path / "gray-cell.png"
    _save_figure(figure, "PPO unsupported", start, {"ppo": run}, MAIN.game)
    assert figure.stat().st_size > 0


@pytest.mark.parametrize("side", [-1, 1])
def test_missing_course_just_outside_true_tangency(side):
    x, y = geometry().b(1e-7)
    start = (side * x, y)
    assert hypot(*start) > MAIN.game.beta
    with ChauffeurPPOEnv() as env:
        before, _ = env.reset(options={"state": start})
        obs, reward, end, trunc, info = env.step(-side)
        np.testing.assert_array_equal(obs, before)
        np.testing.assert_array_equal(info["state"], start)
        assert end and not trunc and info["termination_reason"] == "unsupported"
        assert info["psi"] is None and info["base_reward"] == 0
        assert info["dt"] == info["elapsed_time"] == info["step_count"] == 0
        assert reward == -0.1 / (1 + (hypot(*start) - 0.3) / 4)
