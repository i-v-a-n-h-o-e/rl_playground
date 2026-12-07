"""Gymnasium adapter for the same feedback episode used in evaluation."""

from __future__ import annotations

from math import hypot
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from chauffeur_evader.episode import FeedbackEpisode, Outcome
from chauffeur_evader.homicidal_chauffeur import GameConfig, Observation, Transition, initial_state
from chauffeur_evader.policy import State, check_parameters
from chauffeur_evader.protocol import MAIN
from chauffeur_evader.rewards import potential


def ppo_observation(state: State, config: GameConfig, elapsed_time: float) -> Observation:
    x, y = state
    r = np.hypot(x, y)
    scale = MAIN.observation.distance_scale
    x_scaled, y_scaled, r_scaled = (2 / np.pi) * np.arctan2((x, y, r), scale)
    time_left = max(0.0, config.horizon - elapsed_time) / config.horizon
    return np.array([x_scaled, y_scaled, r_scaled, x / r, y / r, time_left], dtype=np.float32)


class ChauffeurPPOEnv(gym.Env[Observation, NDArray[np.float32]]):
    """Control phi against the same classical pedestrian used in evaluation."""

    def __init__(self, config: GameConfig = MAIN.game) -> None:
        super().__init__()
        check_parameters(config)
        self.config = config
        self._episode: FeedbackEpisode | None = None
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([-1, -1, 0, -1, -1, 0], dtype=np.float32),
            high=np.ones(6, dtype=np.float32),
            dtype=np.float32,
        )

    @property
    def episode(self) -> FeedbackEpisode:
        if self._episode is None:
            raise gym.error.ResetNeeded("Call reset() before accessing state or stepping")
        return self._episode

    @property
    def state(self) -> NDArray[np.float64]:
        return np.array(self.episode.state, dtype=np.float64)

    @property
    def elapsed_time(self) -> float:
        return self.episode.elapsed_time

    @property
    def step_count(self) -> int:
        return self.episode.step_count

    @property
    def termination_reason(self) -> Outcome | None:
        return self.episode.termination_reason

    def _snapshot(self) -> tuple[Observation, dict[str, Any]]:
        observation = ppo_observation(self.episode.state, self.config, self.elapsed_time)
        state = self.state
        return observation, {
            "state": state,
            "distance": float(np.hypot(*state)),
            "elapsed_time": self.elapsed_time,
            "step_count": self.step_count,
            "termination_reason": self.termination_reason,
        }

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)
        state = initial_state(self.config, self.np_random, options)
        self._episode = FeedbackEpisode(state, self.config)
        return self._snapshot()

    def step(self, action: Observation) -> Transition:
        """Both capture and the finite-horizon deadline are terminal for PPO."""
        if self.termination_reason is not None:
            raise gym.error.ResetNeeded("Call reset() before starting a new episode")
        before = potential(hypot(*self.episode.state))
        step = self.episode.step(action)
        observation, info = self._snapshot()
        point = step.point
        info.update(
            phi=point.phi,
            psi=point.psi,
            dt=step.dt,
            event=point.event,
            axis_crossing=point.axis_crossing,
        )
        terminal = step.terminated or step.truncated
        base = float(step.termination_reason == "capture") - step.dt / self.config.horizon
        info["base_reward"] = base
        after = MAIN.reward.terminal_potential if terminal else potential(info["distance"])
        reward = base + (MAIN.ppo.gamma * after - before)
        return observation, reward, terminal, False, info
