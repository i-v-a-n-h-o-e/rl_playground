from __future__ import annotations

import unittest
from itertools import pairwise
from math import ceil, cos, sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env as check_gym_env
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env as check_sb3_env
from stable_baselines3.common.vec_env import DummyVecEnv

from chauffeur_evader.chauffeur_evaluation import _ppo_rollouts, evaluate_ppo
from chauffeur_evader.chauffeur_ppo import ChauffeurPPOEnv
from chauffeur_evader.chauffeur_theory import USABLE_PART_ANGLE, barrier_coordinates, geometry
from chauffeur_evader.episode import rollout_classical
from chauffeur_evader.homicidal_chauffeur import GameConfig
from chauffeur_evader.policy import classical_evader


class ChauffeurPPOTests(unittest.TestCase):
    def assert_protected_replay(self, env, start, steering):
        decisions = []

        def record(state, config, observation):
            action = steering(observation, len(decisions))
            decisions.append((observation, action))
            return action

        (run,) = _ppo_rollouts(record, [start], env.config)
        obs, reset = env.reset(options={"state": start})
        self.assertEqual((reset["elapsed_time"], reset["step_count"]), (0.0, 0))
        for (before, after), (expected_obs, action) in zip(
            pairwise(run.trajectory), decisions, strict=True
        ):
            np.testing.assert_array_equal(obs, expected_obs)
            obs, reward, terminated, truncated, info = env.step(action)
            np.testing.assert_array_equal(info["state"], after.state)
            self.assertEqual((info["phi"], info["psi"]), (after.phi, after.psi))
            self.assertEqual(info["event"], after.event)
            self.assertAlmostEqual(info["dt"], after.time - before.time, places=13)
            self.assertEqual(info["elapsed_time"], after.time)
            last = after.time == run.trajectory[-1].time
            reason = run.outcome if last else None
            self.assertEqual(
                (terminated, truncated, info["termination_reason"]), (last, False, reason)
            )
            expected_reward = float(reason == "capture") - info["dt"] / env.config.horizon
            self.assertAlmostEqual(info["base_reward"], expected_reward)
            initial = 0.1 / (1 + (np.hypot(*before.state) - 0.3) / 4)
            final = 0 if last else 0.1 / (1 + (info["distance"] - 0.3) / 4)
            self.assertAlmostEqual(reward, expected_reward + (0.99 * final - initial))
        return run

    def test_protected_steps_and_reset_across_barrier_and_capture(self) -> None:
        # Reuse one training env. Each evaluation rollout starts fresh.
        env = ChauffeurPPOEnv()
        x, y = geometry().b(1)
        p = USABLE_PART_ANGLE + 1
        near = x + 0.0005 * sin(p), y + 0.0005 * cos(p)
        narrow = self.assert_protected_replay(env, near, lambda *_: 1)
        hit = narrow.trajectory[1]
        self.assertEqual(hit.event, "barrier")
        self.assertAlmostEqual(barrier_coordinates(hit.state)[1], 0.30025, places=13)

        full = self.assert_protected_replay(env, (0.45, 1), lambda *_: 1)
        hit = next(pt for pt in full.trajectory if pt.event == "barrier")
        self.assertAlmostEqual(hit.time, 0.116569934, places=8)
        self.assertAlmostEqual(barrier_coordinates(hit.state)[1], 0.301, places=13)
        self.assertEqual((full.outcome, full.trajectory[-1].time), ("time_limit", 20.0))

        off_line = self.assert_protected_replay(env, (x, y), lambda *_: -2)
        self.assertEqual(off_line.trajectory[1].phi, -1)
        self.assertAlmostEqual(off_line.trajectory[1].psi, -1.41466618, places=8)
        tangent = self.assert_protected_replay(env, geometry().b(0.025), lambda *_: 2)
        self.assertEqual((tangent.outcome, tangent.trajectory[1].event), ("capture", "contact"))
        self.assertAlmostEqual(tangent.trajectory[1].time, 0.025)

        crossing = self.assert_protected_replay(env, (0, 0.31), lambda *_: 0)
        self.assertEqual(crossing.outcome, "capture")
        self.assertEqual(
            [pt.event for pt in crossing.trajectory], [None, "virtual_entry", "contact"]
        )
        np.testing.assert_allclose([pt.time for pt in crossing.trajectory], [0, 0.018, 0.020])

    def test_protected_p4_off_nominal_interval(self) -> None:
        # Applied turns through virtual entry from the saved P4 report trajectory.
        # Continue at full right lock after the entry, without loading any weights.
        turns = (
            -1.0, -0.9777361154556274, -0.896038830280304,
            -0.8113781213760376, -0.7238255143165588, -0.633515477180481,
            -0.540658712387085, -0.4455406665802002, -0.3484981954097748,
            -0.24987362325191498, -0.1499442458152771, -0.04883942753076553,
            0.05354200303554535, 0.15760451555252075, 0.2641132175922394,
            0.3643479645252228, 0.4629124104976654, 0.5635710954666138,
            0.6692401170730591, 0.782336950302124, 0.9054176807403564,
        )
        run = self.assert_protected_replay(
            ChauffeurPPOEnv(), (0.45, 1), lambda obs, step: turns[step] if step < len(turns) else 1
        )
        self.assertEqual((run.outcome, run.trajectory[-1].time), ("time_limit", 20.0))
        before, entry, following = run.trajectory[20:23]
        self.assertAlmostEqual(before.time, 1.0, places=12)
        np.testing.assert_allclose(
            before.state, (0.27991134764129716, 0.12293859570612813), rtol=0, atol=1e-13
        )
        self.assertAlmostEqual(entry.phi, 0.905418, places=5)
        self.assertEqual(entry.event, "virtual_entry")
        self.assertAlmostEqual(entry.time - before.time, 0.036148675, places=9)
        self.assertAlmostEqual(np.hypot(*entry.state), 0.301, places=13)
        self.assertAlmostEqual(following.psi, 0.469786958, places=8)

    def test_scaled_observations_and_fixed_evader(self) -> None:
        env = ChauffeurPPOEnv()
        for start in ((1.105240, 2.278470), (6, -8)):
            with self.subTest(start=start):
                observation, _ = env.reset(options={"state": start})
                x, y = start
                r = np.hypot(x, y)
                scaled = (2 / np.pi) * np.arctan(np.array([x, y, r]) / 4)
                np.testing.assert_allclose(observation, [*scaled, x / r, y / r, 1])
                psi = classical_evader(start)
                self.assertIsNotNone(psi)
                if start != (6, -8):
                    self.assertAlmostEqual(psi, 0.5, places=6)
                observation, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
                baseline = rollout_classical(start, pursuer=lambda state, config: 1.0)
                np.testing.assert_array_equal(info["state"], baseline.trajectory[1].state)
                self.assertEqual((info["phi"], info["psi"]), (1.0, psi))
                self.assertTrue(env.observation_space.contains(observation))
                self.assertAlmostEqual(observation[-1], 1 - info["dt"] / env.config.horizon)

    def test_positive_axis_crossing_returns_a_new_decision_to_ppo(self) -> None:
        env = ChauffeurPPOEnv()
        # turn_to_UL with a=0.025, y1=2.3 crosses the axis before dt=0.05.
        env.reset(options={"state": (0.057494026879201826, 2.311782589395382)})
        _, _, terminated, truncated, info = env.step(np.array([1.0], dtype=np.float32))
        self.assertAlmostEqual(info["psi"], 0.025)
        self.assertEqual(info["state"][0], 0.0)
        self.assertTrue(info["axis_crossing"])
        self.assertEqual((terminated, truncated), (False, False))
        self.assertAlmostEqual(info["dt"], 0.025)
        self.assertAlmostEqual(info["base_reward"], -0.025 / env.config.horizon)
        _, _, _, _, next_info = env.step(np.array([0.0], dtype=np.float32))
        self.assertEqual((next_info["phi"], next_info["psi"], next_info["state"][0]), (0, 0, 0))
        # The event also applies when the chauffeur deviates from the reference.
        env.reset(options={"state": (0.057494026879201826, 2.311782589395382)})
        _, _, _, _, other = env.step(np.array([0.75], dtype=np.float32))
        self.assertTrue(other["axis_crossing"])
        self.assertLess(0.025, other["dt"])
        self.assertLess(other["dt"], env.config.dt)

    def test_axis_pdl_pedestrian_sees_clipped_actual_steering(self) -> None:
        env = ChauffeurPPOEnv()
        for action, phi, psi in (
            (8, 1, -2.498091545),
            (-8, -1, 2.498091545),
            (0, 0, -2.498091545),
        ):
            env.reset(options={"state": (0, -3)})
            _, _, _, _, info = env.step(np.array([action], dtype=np.float32))
            self.assertEqual(info["phi"], phi)
            self.assertAlmostEqual(info["psi"], psi)

    def test_barrier_crossing_does_not_repeat_after_snapping_to_the_curve(self) -> None:
        env = ChauffeurPPOEnv()
        for side in (-1, 1):
            with self.subTest(side=side):
                # Approach the protective barrier, then depart from the snapped point.
                env.reset(options={"state": (side * 0.9377220624501995, 1.5130425617408336)})
                _, _, terminated, truncated, hit = env.step(-side * 0.22327621281147003)
                self.assertFalse(terminated or truncated)
                self.assertEqual(hit["event"], "barrier")
                self.assertAlmostEqual(hit["dt"], 0.005968697457461758, places=8)

                _, _, terminated, truncated, after = env.step(-side * 0.222512885928154)
                self.assertFalse(terminated or truncated)
                self.assertIsNone(after["event"])
                self.assertEqual(after["dt"], env.config.dt)

    def test_unavailable_evader_is_a_separate_outcome_without_capture_bonus(
        self,
    ) -> None:
        env = ChauffeurPPOEnv()
        env.reset(options={"state": (0, -3)})
        with patch("chauffeur_evader.policy._feedback", return_value=None):
            _, reward, terminated, truncated, info = env.step(np.zeros(1, dtype=np.float32))
        self.assertEqual((info["base_reward"], terminated, truncated), (0.0, True, False))
        self.assertEqual(reward, -0.1 / (1 + (3 - 0.3) / 4))
        self.assertEqual(info["termination_reason"], "unsupported")
        self.assertEqual(info["elapsed_time"], 0.0)

    def test_sb3_does_not_bootstrap_at_the_finite_horizon(self) -> None:
        env = DummyVecEnv([lambda: ChauffeurPPOEnv(GameConfig(horizon=0.04))])
        env.set_options({"state": (2, -2)})
        env.reset()
        _, rewards, dones, infos = env.step(np.zeros((1, 1), dtype=np.float32))
        self.assertTrue(dones[0])
        self.assertFalse(infos[0]["TimeLimit.truncated"])
        self.assertEqual(infos[0]["termination_reason"], "time_limit")
        self.assertEqual(infos[0]["base_reward"], -1.0)
        self.assertEqual(rewards[0], np.float32(-1 - 0.1 / (1 + (np.hypot(2, -2) - 0.3) / 4)))
        self.assertEqual(infos[0]["terminal_observation"][-1], 0.0)
        env.close()

    def test_representable_large_distance_is_finite(self) -> None:
        env = ChauffeurPPOEnv()
        start = (1e155, 1e155)
        observation, info = env.reset(options={"state": start})
        self.assertTrue(env.observation_space.contains(observation))
        self.assertTrue(np.isfinite(info["distance"]))
        np.testing.assert_allclose(info["distance"], np.sqrt(2) * 1e155)

    def test_reward_and_episode_endings(self) -> None:
        env = ChauffeurPPOEnv(GameConfig(dt=0.05, horizon=0.12))
        action = np.array([0.0], dtype=np.float32)
        for start, expected_time, expected_flags, reason, expected_return in (
            ((0, 0.34), 0.08, (True, False), "capture", 1 - 0.08 / 0.12),
            ((0, 0.36), 0.12, (True, False), "capture", 0.0),
            ((2, -2), 0.12, (True, False), "time_limit", -1.0),
        ):
            with self.subTest(start=start):
                env.reset(options={"state": start})
                episode_return = 0.0
                for index in range(4):
                    observation, _, terminated, truncated, info = env.step(action)
                    episode_return += info["base_reward"]
                    if terminated or truncated:
                        break
                    self.assertIsNone(info["termination_reason"])
                    self.assertAlmostEqual(info["base_reward"], -info["dt"] / env.config.horizon)
                self.assertEqual(index + 1, 4 if start == (0, 0.36) else 3)
                self.assertEqual((terminated, truncated), expected_flags)
                self.assertEqual(info["termination_reason"], reason)
                self.assertAlmostEqual(info["elapsed_time"], expected_time)
                self.assertAlmostEqual(observation[-1], 1 - expected_time / env.config.horizon)
                self.assertAlmostEqual(episode_return, expected_return)
                with self.assertRaises(gym.error.ResetNeeded):
                    env.step(action)

    def test_capture_at_horizon_after_many_steps(self) -> None:
        env = ChauffeurPPOEnv(GameConfig(dt=0.02, horizon=4.0))
        action = np.array([0.0], dtype=np.float32)
        for start_y, expected_flags, reason, expected_return in (
            (2.3, (True, False), "capture", 0.0),
            (2.3 + 1e-12, (True, False), "time_limit", -1.0),
        ):
            with self.subTest(start_y=start_y):
                env.reset(options={"state": (0, start_y)})
                episode_return = 0.0
                for _ in range(201):
                    _, _, terminated, truncated, info = env.step(action)
                    episode_return += info["base_reward"]
                    if terminated:
                        break
                self.assertEqual(info["step_count"], 201)
                self.assertEqual((terminated, truncated), expected_flags)
                self.assertEqual(info["termination_reason"], reason)
                self.assertEqual(info["elapsed_time"], env.config.horizon)
                self.assertAlmostEqual(episode_return, expected_return)

    def test_gymnasium_and_sb3_contracts(self) -> None:
        check_gym_env(ChauffeurPPOEnv(), skip_render_check=True)
        check_sb3_env(ChauffeurPPOEnv())

    def test_random_rollouts_have_finite_transitions(self) -> None:
        env = ChauffeurPPOEnv()
        step_limit = 2 * ceil(env.config.horizon / env.config.dt)
        env.action_space.seed(42)
        for seed in range(42, 58):
            observation, _ = env.reset(seed=seed)
            self.assertTrue(env.observation_space.contains(observation))
            for _ in range(step_limit):
                action = env.action_space.sample()
                observation, reward, terminated, truncated, info = env.step(action)
                self.assertTrue(env.observation_space.contains(observation))
                self.assertTrue(np.isfinite([reward, info["distance"], info["elapsed_time"]]).all())
                self.assertTrue(np.isfinite(info["state"]).all())
                self.assertFalse(terminated and truncated)
                if terminated or truncated:
                    self.assertIn(info["termination_reason"], ("capture", "time_limit"))
                    break
                self.assertIsNone(info["termination_reason"])
            else:
                self.fail("Episode exceeded the horizon")

    def test_ppo_accepts_environment(self) -> None:
        env = ChauffeurPPOEnv()
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=64,
            batch_size=32,
            n_epochs=1,
            seed=42,
            device="cpu",
        )
        model.learn(total_timesteps=128)
        self.assertEqual(model.num_timesteps, 128)
        self.assertTrue(np.isfinite(model.rollout_buffer.rewards).all())
        observation, _ = env.reset(seed=42)
        action, _ = model.predict(observation, deterministic=True)
        self.assertTrue(env.action_space.contains(action))
        with TemporaryDirectory() as directory:
            target = Path(directory) / "ppo.zip"
            model.save(target)
            reloaded = PPO.load(target, device="cpu")

            def policy(_state, _config, obs):
                action, _ = reloaded.predict(obs, deterministic=True)
                return float(action.item())

            result = evaluate_ppo(policy, [(0, -3), (0, 2.3)], GameConfig(horizon=0.12))
        self.assertEqual([r.outcome for r in result], ["time_limit", "time_limit"])


if __name__ == "__main__":
    unittest.main()
