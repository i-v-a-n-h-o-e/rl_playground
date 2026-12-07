"""Replay fixed decisions through the evaluation and PPO, checking both reward components."""

import csv
import json
from math import hypot

import numpy as np
import pytest
from reference import fixture, manifest, ordered_hash

from chauffeur_evader import policy
from chauffeur_evader.chauffeur_benchmarks import BENCHMARKS
from chauffeur_evader.chauffeur_evaluation import (
    EpisodeResult,
    _ppo_rollouts,
    evaluate_ppo,
    evaluate_pursuer,
    heuristic_pursuer,
)
from chauffeur_evader.chauffeur_ppo import ChauffeurPPOEnv, ppo_observation
from chauffeur_evader.episode import FeedbackEpisode, rollout_classical
from chauffeur_evader.homicidal_chauffeur import GameConfig
from chauffeur_evader.protocol import MAIN
from chauffeur_evader.training import train_main


def test_frozen_transitions():
    cases = json.loads(fixture("short.json").read_text())
    spec = manifest()
    starts = [(name, case["start"], case["time"]) for name, case in cases.items()]
    assert ordered_hash(starts) == spec["short_starts_sha256"]
    assert {k: tuple(cases[k]["start"]) for k in BENCHMARKS} == BENCHMARKS
    tol = spec["absolute_tolerance"]

    # Reuse the training adapter across resets and compare with independent episodes.
    env = ChauffeurPPOEnv()
    assert MAIN.clearance == 0.001 and MAIN.game.beta + MAIN.clearance == 0.301
    for name, case in cases.items():
        episode = FeedbackEpisode(tuple(case["start"]), MAIN.game)
        assert env.action_space.shape == (1,) and env.action_space.dtype == np.float32
        assert env.observation_space.shape == (6,)
        obs, info = env.reset(options={"state": case["start"]})
        assert env.episode.virtual_radius is None
        assert (info["elapsed_time"], info["step_count"], info["termination_reason"]) == (
            0,
            0,
            None,
        )
        np.testing.assert_array_equal(info["state"], case["start"])
        assert env.observation_space.contains(obs) and obs.dtype == np.float32
        np.testing.assert_allclose(obs, case["reset_obs"], atol=tol["observation"], rtol=0)
        # Place the deadline probes near T=20 without changing reward scaling.
        env.episode.elapsed_time = case["time"]
        episode.elapsed_time = case["time"]

        for index, expected in enumerate(case["steps"], 1):
            where = (name, index)
            action = [expected["action"]]
            step = episode.step(action)
            point = step.point
            assert step.reward == 0 and step.termination_reason != "unsupported", where
            deadline = expected["termination_reason"] == "time_limit"
            assert (step.terminated, step.truncated) == (
                expected["terminated"] and not deadline,
                deadline,
            ), where
            assert step.termination_reason == episode.termination_reason, where
            assert step.termination_reason == expected["termination_reason"], where
            assert episode.step_count == expected["step_count"], where
            assert episode.virtual_radius == pytest.approx(expected["radius"], abs=tol["step"]), (
                where
            )
            assert (point.event, point.axis_crossing) == (
                expected["event"],
                expected["axis_crossing"],
            )
            assert (point.time, point.state) == (episode.elapsed_time, episode.state)
            expected_obs = ppo_observation(episode.state, MAIN.game, episode.elapsed_time)
            np.testing.assert_allclose(
                expected_obs, expected["obs"], atol=tol["observation"], rtol=0, err_msg=str(where)
            )
            obs, reward, end, trunc, info = env.step(action)
            assert (end, trunc) == (expected["terminated"], expected["truncated"]), where
            assert info["base_reward"] == pytest.approx(expected["base"], abs=tol["step"]), where
            assert reward == pytest.approx(expected["shaped"], abs=tol["step"]), where
            assert env.episode.virtual_radius == episode.virtual_radius
            assert info["termination_reason"] == step.termination_reason
            assert info["step_count"] == episode.step_count
            assert (info["event"], info["axis_crossing"]) == (point.event, point.axis_crossing)
            assert (info["dt"], info["phi"], info["psi"]) == (step.dt, point.phi, point.psi)
            assert info["elapsed_time"] == point.time
            assert info["state"].dtype == np.float64
            np.testing.assert_array_equal(info["state"], point.state)
            assert obs.dtype == np.float32 and env.observation_space.contains(obs)
            np.testing.assert_array_equal(obs, expected_obs)
            for key in ("state", "distance", "elapsed_time", "dt", "phi", "psi"):
                assert info[key] == pytest.approx(expected[key], abs=tol["step"]), (where, key)


def test_arrival_survives_capture_and_reset():
    start = (0.0, 0.31)
    episode = FeedbackEpisode(start, MAIN.game)
    entry = episode.step(0)
    capture = episode.step(0)
    assert capture.termination_reason == "capture"
    assert entry.termination_reason is None and entry.point.event == "virtual_entry"
    assert entry.point.time == entry.dt < capture.point.time
    with pytest.raises(RuntimeError, match="finished"):
        episode.step(0)

    with ChauffeurPPOEnv() as env:
        env.reset(options={"state": start})
        _, _, _, _, info = env.step(0)
        env.step(0)
        env.reset(options={"state": (1, 2)})
        np.testing.assert_array_equal(info["state"], entry.point.state)
        assert info["elapsed_time"] == entry.point.time
        assert info["termination_reason"] is None and info["step_count"] == 1
        assert env.episode.virtual_radius is None and env.step_count == 0
        assert env.elapsed_time == 0 and env.termination_reason is None


@pytest.mark.parametrize(
    ("name", "case"),
    [
        (name, case)
        for name, case in json.loads(fixture("short.json").read_text()).items()
        if not case["time"]
    ],  # The rollout loop always starts at t=0.
)
def test_evaluation_replays_decisions(name, case):
    """Check the actual rollout loop, including observations delivered to the driver."""
    tol = manifest()["absolute_tolerance"]
    steps = case["steps"]
    seen = []

    def driver(state, config, obs):
        i = len(seen)
        seen.append(obs)
        return steps[i]["action"] if i < len(steps) else heuristic_pursuer(state, config)

    (run,) = _ppo_rollouts(
        driver, [tuple(case["start"])], MAIN.game
    )
    assert run.outcome in ("capture", "time_limit"), name
    assert len(seen) >= len(steps)
    for i, row in enumerate(steps):
        before = steps[i - 1]["obs"] if i else case["reset_obs"]
        np.testing.assert_allclose(seen[i], before, atol=tol["observation"], rtol=0)
        point = run.trajectory[i + 1]
        assert point.event == row["event"], (name, i)
        assert (*point.state, point.time, point.phi, point.psi) == pytest.approx(
            (*row["state"], row["elapsed_time"], row["phi"], row["psi"]), abs=tol["step"]
        ), (name, i)
        if row["terminated"]:
            assert (run.outcome, len(seen)) == (row["termination_reason"], i + 1)


def test_benchmark_rollouts_resolve():
    starts = list(BENCHMARKS.values())
    for driver in (policy.classical_pursuer, heuristic_pursuer):
        results = evaluate_pursuer(driver, starts)
        assert [r.start for r in results] == starts
        assert all(r.outcome in ("capture", "time_limit") for r in results)


def test_unavailable_course_is_unknown(monkeypatch):
    monkeypatch.setattr(policy.Feedback, "response", lambda self, phi: None)
    start = (0.45, 1.0)
    unknown = [EpisodeResult(start, "unsupported", None)]
    assert evaluate_pursuer(heuristic_pursuer, [start]) == unknown
    assert evaluate_ppo(lambda *_: 1, [start]) == unknown
    with ChauffeurPPOEnv() as env:
        before, _ = env.reset(options={"state": start})
        obs, reward, end, trunc, info = env.step([1])
        np.testing.assert_array_equal(obs, before)
        np.testing.assert_array_equal(info["state"], start)
        assert (end, trunc, info["termination_reason"]) == (True, False, "unsupported")
        assert info["base_reward"] == 0
        assert reward == -0.1 / (1 + (hypot(*start) - 0.3) / 4)
        assert (info["dt"], info["elapsed_time"], info["step_count"], info["psi"]) == (
            0,
            0,
            0,
            None,
        )


def test_main_training_records_unsupported_before_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(policy.Feedback, "response", lambda self, phi: None)
    output = tmp_path / "unsupported"
    with pytest.raises(RuntimeError, match=r"decision 1: unsupported.*training\.json"):
        train_main(output, 43, (MAIN.ppo.n_steps, 2 * MAIN.ppo.n_steps))

    report = json.loads((output / "training.json").read_text())
    assert report["unsupported"] == 1
    assert report["finished_episodes"] == {"unsupported": 1}
    assert report["short_steps"] == report["simulated_time"] == 0
    failure = report["first_unsupported"]
    assert (failure["decision"], failure["actual_dt"], failure["elapsed_time"]) == (1, 0, 0)
    assert (failure["step_count"], failure["psi"], failure["event"]) == (0, None, None)

    with ChauffeurPPOEnv() as env:
        env.reset(seed=43)
        np.testing.assert_array_equal(failure["state"], env.state)
        _, reward, terminated, truncated, _ = env.step([failure["phi"]])
        assert (terminated, truncated) == (True, False)
        assert reward == -0.1 / (1 + (hypot(*failure["state"]) - 0.3) / 4)
    with (output / "training.monitor.csv").open() as file:
        next(file)  # Monitor metadata
        (episode,) = csv.DictReader(file)
        assert (int(episode["l"]), float(episode["r"])) == (1, round(reward, 6))
    assert not list(output.glob("*.zip"))
    assert not (output / "manifest.json").exists()


@pytest.mark.parametrize(("start", "outcome"), [((0, 0.34), "capture"), ((2, -2), "time_limit")])
def test_discounted_bonus_telescopes(start, outcome):
    with ChauffeurPPOEnv(GameConfig(horizon=0.12)) as env:
        env.reset(options={"state": start})
        discounted_bonus = 0.0
        for step in range(3):
            before = 0.1 / (1 + (hypot(*env.state) - 0.3) / 4)
            _, reward, end, trunc, info = env.step([0])
            assert not trunc
            after = 0 if end else 0.1 / (1 + (info["distance"] - 0.3) / 4)
            base = float(end and outcome == "capture") - info["dt"] / env.config.horizon
            assert info["base_reward"] == base
            assert reward - base == pytest.approx(0.99 * after - before, abs=1e-14)
            discounted_bonus += 0.99**step * (reward - base)
            if end:
                break
        assert end and info["termination_reason"] == outcome
        assert discounted_bonus == pytest.approx(-0.1 / (1 + (hypot(*start) - 0.3) / 4), abs=1e-14)


def test_only_main_protocol_is_exposed(tmp_path):
    start = (0.45, 1.0)
    with pytest.raises(TypeError, match="clearance"):
        ChauffeurPPOEnv(clearance=0)
    with pytest.raises(TypeError, match="clearance"):
        evaluate_pursuer(heuristic_pursuer, [start], clearance=0)
    with pytest.raises(TypeError, match="virtual_radius"):
        rollout_classical(start, virtual_radius=None)
    for key, value in (("mode", "merz"), ("slide_el", True), ("follow_se", True)):
        with pytest.raises(TypeError, match=key):
            policy.classical_feedback(start, **{key: value})
        with pytest.raises(TypeError, match=key):
            FeedbackEpisode(start).step(1, **{key: value})
    for key in ("reward", "architecture"):
        with pytest.raises(TypeError, match=key):
            train_main(tmp_path / key, 43, (1024,), **{key: "baseline"})
