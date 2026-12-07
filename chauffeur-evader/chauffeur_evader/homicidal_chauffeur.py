"""Game configuration, start validation and shared numerical conventions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

Observation = NDArray[np.float32]
Transition = tuple[Observation, float, bool, bool, dict[str, Any]]


@dataclass(frozen=True)
class GameConfig:
    gamma: float = 0.5
    beta: float = 0.3
    dt: float = 0.05
    horizon: float = 20.0
    initial_low: float = -4.0
    initial_high: float = 4.0

    def __post_init__(self) -> None:
        values = (self.gamma, self.beta, self.dt, self.horizon, self.initial_low, self.initial_high)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("Configuration values must be finite")
        if not 0 < self.gamma < 1:
            raise ValueError("gamma must be in (0, 1)")
        if min(self.beta, self.dt, self.horizon) <= 0:
            raise ValueError("beta, dt and horizon must be positive")
        if self.initial_low >= self.initial_high:
            raise ValueError("initial_low must be less than initial_high")
        if np.sqrt(2) * max(abs(self.initial_low), abs(self.initial_high)) <= self.beta:
            raise ValueError("Initial square must contain states outside the capture circle")


def is_captured(state: ArrayLike, beta: float) -> bool:
    """Compare the float64 distance with the closed capture radius."""
    return bool(np.linalg.norm(np.asarray(state, dtype=np.float64)) <= beta)


def initial_state(
    config: GameConfig, rng: np.random.Generator, options: dict[str, Any] | None
) -> NDArray[np.float64]:
    if options is not None and "state" in options:
        return validate_start(options["state"], config.beta)
    while True:
        state = rng.uniform(config.initial_low, config.initial_high, size=2)
        if not is_captured(state, config.beta):
            return state


def validate_start(state: ArrayLike, beta: float) -> NDArray[np.float64]:
    point = np.array(state, dtype=np.float64, copy=True)
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError("Initial state must be a finite vector of shape (2,)")
    if is_captured(point, beta):
        raise ValueError("Initial state must be outside the capture circle")
    return point


def clip_control(value: ArrayLike, bound: float, name: str) -> float:
    control = np.asarray(value, dtype=np.float64)
    if control.shape not in ((), (1,)) or not np.all(np.isfinite(control)):
        raise ValueError(f"{name} must be a finite scalar or a vector of shape (1,)")
    return float(np.clip(control.item(), -bound, bound))


def capture_state(endpoint: ArrayLike, beta: float) -> NDArray[np.float64]:
    """Remove root-solver roundoff at the capture boundary."""
    state = np.asarray(endpoint, dtype=np.float64)
    return state * (np.nextafter(beta, 0.0) / np.linalg.norm(state))
