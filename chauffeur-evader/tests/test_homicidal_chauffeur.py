"""Reset, motion and first-contact invariants of the event-driven game."""

from math import hypot, pi
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest

from chauffeur_evader.chauffeur_ppo import ChauffeurPPOEnv
from chauffeur_evader.chauffeur_theory import arc
from chauffeur_evader.dynamics import _path
from chauffeur_evader.episode import FeedbackEpisode, rollout_classical
from chauffeur_evader.events import _circle_hit
from chauffeur_evader.homicidal_chauffeur import GameConfig
from chauffeur_evader.policy import Feedback


def test_fixed_start_and_seed_replay():
    config = GameConfig(horizon=1)
    first = rollout_classical((1, 2.5), config)
    assert first == rollout_classical((1, 2.5), config)
    assert first.outcome == "time_limit"
    env = ChauffeurPPOEnv()

    def replay():
        observations = [env.reset(seed=2026)[0]]
        for phi in (0.7, -0.9, 0):
            observations.append(env.step(phi)[0])
        return observations

    np.testing.assert_array_equal(replay(), replay())
    env.reset(seed=7)
    sequence = [env.reset()[1]["state"] for _ in range(10)]
    env.reset(seed=7)
    np.testing.assert_array_equal(sequence, [env.reset()[1]["state"] for _ in range(10)])
    assert all(np.linalg.norm(z) > env.config.beta and max(abs(z)) <= 4 for z in sequence)
    assert not np.array_equal(env.reset(seed=1)[0], env.reset(seed=2)[0])


def test_reset_and_state_copies_outside_initial_square():
    env = ChauffeurPPOEnv()
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)
    start = np.array([6.0, 8.0])
    obs, info = env.reset(options={"state": start})
    assert env.observation_space.contains(obs)
    np.testing.assert_allclose(obs[3:], [0.6, 0.8, 1])
    start[:] = info["state"][:] = obs[:] = 0
    env.state[:] = 0
    np.testing.assert_array_equal(env.state, [6, 8])
    env.step(0)
    assert env.state[0] > 4


def test_invalid_configuration_and_starts():
    for kwargs in (
        {"gamma": 0},
        {"gamma": 1},
        {"beta": 0},
        {"dt": -1},
        {"horizon": 0},
        {"dt": np.nan},
        {"initial_low": 4},
        {"beta": 10},
    ):
        with pytest.raises(ValueError):
            GameConfig(**kwargs)
    env = ChauffeurPPOEnv()
    for state in ((np.inf, 1), (1,), ((1, 2),)):
        with pytest.raises(ValueError):
            env.reset(options={"state": state})
    for state in ((0, 0), (0.1, -0.1), (0, 0.3)):
        with pytest.raises(ValueError, match="outside the capture circle"):
            env.reset(options={"state": state, "allow_contact": True})
        run = rollout_classical(state)
        assert run.outcome == "capture" and len(run.trajectory) == 1


def test_controls_clip_and_invalid_controls_do_not_advance():
    env = ChauffeurPPOEnv()
    env.reset(options={"state": (1, 2)})
    with patch.object(Feedback, "response", return_value=-99):
        *_, info = env.step(99)
    assert (info["phi"], info["psi"]) == (1, -pi)
    before = env.state
    for phi, psi in ((np.nan, 0), (0, np.inf), ([1, 2], 0), (0, [[1]])):
        with patch.object(Feedback, "response", return_value=psi), pytest.raises(ValueError):
            env.step(phi)
        np.testing.assert_array_equal(env.state, before)
        assert (env.elapsed_time, env.step_count) == (info["elapsed_time"], 1)


@pytest.mark.parametrize("side", [-1, 1])
def test_clockwise_heading_and_turn_on_free_arc(side):
    np.testing.assert_allclose(
        _path((0, -1), 0, side * pi / 2)(0.5), (side * 0.25, -1.5), rtol=0, atol=1e-14
    )
    # Recover the same endpoint and inertial course with either decision interval.
    target = (side * 0.5, 1)
    start = arc(target, -0.4, 0.05, side)
    psi = -0.4 + side * 0.05
    midpoint = _path(start, side, psi)(0.025)
    for end in (_path(start, side, psi)(0.05), _path(midpoint, side, psi - side * 0.025)(0.025)):
        np.testing.assert_allclose(end, target, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    ("start", "phi", "psi", "duration", "time", "kind"),
    [
        ((0, 0.4), 0, pi, 0.5, 0.1 / 1.5, "entry"),
        (arc((0.3, 0), -0.1, 0.1, -1), -1, -0.2, 0.5, 0.1, "entry"),
        ((0.3, 0.01), 0, 0, 0.05, 0.02, "tangent"),
    ],
)
def test_first_contact_between_outside_endpoints(start, phi, psi, duration, time, kind):
    path = _path(start, phi, psi)
    assert min(hypot(*path(t)) for t in (0, duration)) > 0.3
    hit, event = _circle_hit(path, phi, psi, duration, 0.3)
    assert event == kind
    assert hit == pytest.approx(time, abs=1e-12)
    assert hypot(*path(hit)) == pytest.approx(0.3, abs=1e-14)


@pytest.mark.parametrize("delay", [0, 2e-12, 0.01])
def test_capture_priority_only_through_deadline(delay):
    config = GameConfig(horizon=0.05)
    episode = FeedbackEpisode((0, config.beta + 0.5 * (config.horizon + delay)), config)
    while episode.termination_reason is None:
        last = episode.step(0)
    assert episode.elapsed_time == config.horizon
    assert (last.terminated, last.truncated) == (delay == 0, delay > 0)
    assert last.termination_reason == ("time_limit" if delay else "capture")
    assert (hypot(*episode.state) > config.beta) == (delay > 0)


@pytest.mark.parametrize(("horizon", "count"), [(0.12, 3), (20, 400)])
def test_shortened_last_step_and_reset(horizon, count):
    env = ChauffeurPPOEnv(GameConfig(horizon=horizon))
    env.reset(options={"state": (0, 20)})
    for _ in range(count):
        _, _, done, truncated, info = env.step(0)
    assert done and not truncated and info["termination_reason"] == "time_limit"
    assert info["step_count"] == count and info["elapsed_time"] == horizon
    assert info["dt"] == pytest.approx(horizon - (count - 1) * 0.05, abs=1e-12)
    np.testing.assert_allclose(env.state, [0, 20 - 0.5 * horizon], rtol=0, atol=1e-12)
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)
    env.reset(options={"state": (1, 2)})
    assert env.termination_reason is None and env.elapsed_time == env.step_count == 0


def test_axis_before_horizon_allows_another_decision():
    episode = FeedbackEpisode((0.01, 2.3), GameConfig(horizon=0.05))
    with patch.object(Feedback, "response", return_value=-pi / 2):
        hit = episode.step(0)
    assert hit.point.axis_crossing and hit.point.state[0] == 0
    assert hit.dt == pytest.approx(0.02, abs=1e-14)
    assert not hit.terminated and not hit.truncated
    end = episode.step(0)
    assert end.truncated and not end.terminated and not end.point.axis_crossing
    assert end.point.time == episode.config.horizon


def test_axis_at_step_endpoint():
    for offset, expected in ((0, True), (4e-17, True), (1e-10, False)):
        episode = FeedbackEpisode((0.025 + offset, 2.3))
        with patch.object(Feedback, "response", return_value=-pi / 2):
            step = episode.step(0)
        assert not step.terminated and not step.truncated
        assert step.dt == pytest.approx(0.05, abs=1e-14)
        assert step.point.axis_crossing == expected
        assert (step.point.state[0] == 0) == expected


def test_axis_near_interior_stationary_point():
    # Back up from zero lateral velocity on the axis along the exact free arc.
    x, y = arc((0, 0.5), pi / 2, 0.002, 1)
    for offset, time in ((0, 0.002), (2e-14, 0.002), (-1e-13, 0.001999552786), (1e-13, None)):
        with patch.object(Feedback, "response", return_value=pi / 2 + 0.002):
            step = FeedbackEpisode((x + offset, y)).step(1)
        assert not step.terminated and not step.truncated
        assert step.point.axis_crossing == (time is not None)
        if time is None:
            assert step.dt == 0.05
        else:
            assert step.dt == pytest.approx(time, abs=1e-9)
            assert step.point.state[0] == 0
            expected_y = _path((x + offset, y), 1, pi / 2 + 0.002)(time)[1]
            assert step.point.state[1] == pytest.approx(expected_y, abs=1e-9)
