"""One event-driven episode shared by evaluation and the PPO adapter."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Literal

from numpy.typing import ArrayLike

from chauffeur_evader.events import first_event
from chauffeur_evader.homicidal_chauffeur import (
    GameConfig,
    capture_state,
    is_captured,
    validate_start,
)
from chauffeur_evader.policy import (
    DEFAULT_CONFIG,
    Policy,
    State,
    _controls,
    check_parameters,
    classical_pursuer,
    pdl_difference,
    select_radius,
)

Outcome = Literal["capture", "time_limit", "unsupported"]


@dataclass(frozen=True)
class TrajectoryPoint:
    time: float
    state: State
    # Controls on arrival at this point, absent at reset.
    phi: float | None = None
    psi: float | None = None
    axis_crossing: bool = False
    event: str | None = None


@dataclass(frozen=True)
class Rollout:
    outcome: Outcome
    trajectory: tuple[TrajectoryPoint, ...]


@dataclass(frozen=True)
class EpisodeStep:
    """Arrival and actual duration. The raw game assigns no training reward."""

    point: TrajectoryPoint
    dt: float
    termination_reason: Outcome | None
    reward: ClassVar[float] = 0.0

    @property
    def terminated(self) -> bool:
        return self.termination_reason in ("capture", "unsupported")

    @property
    def truncated(self) -> bool:
        return self.termination_reason == "time_limit"


class FeedbackEpisode:
    """Own the position, clock, effective radius, outcome and completed move count.

    Each reset supplies a validated start to a fresh episode. Missing controls
    end the episode without advancing the clock or incrementing step_count.
    """

    def __init__(self, start: ArrayLike, config: GameConfig = DEFAULT_CONFIG) -> None:
        check_parameters(config)
        self.config = config
        self.virtual_radius: float | None = None
        x, y = map(float, start)
        self.state: State = x, y
        self.elapsed_time = 0.0
        self.step_count = 0
        self.termination_reason: Outcome | None = None

    def step(self, action: ArrayLike | None) -> EpisodeStep:
        if self.termination_reason is not None:
            raise RuntimeError("Episode already finished")
        true_barrier = None
        if self.virtual_radius is None:
            self.virtual_radius, true_barrier = select_radius(self.state)
        feedback, phi, psi = _controls(
            self.state, action, virtual_radius=self.virtual_radius, true_barrier=true_barrier
        )
        if feedback is None or phi is None or psi is None:
            self.termination_reason = (
                "capture"
                if feedback is not None and feedback.branch == "capture"
                else "unsupported"
            )
            point = TrajectoryPoint(self.elapsed_time, self.state, phi)
            return EpisodeStep(point, 0.0, self.termination_reason)

        remaining = self.config.horizon - self.elapsed_time
        nominal = phi == feedback.phi and psi == feedback.psi
        endpoint, dt, captured, event = first_event(
            self.state,
            phi,
            psi,
            self.config.dt,
            remaining,
            nominal_branch=feedback.branch if nominal else None,
            junction=feedback.junction if nominal else None,
            on_circle=feedback.branch == "safe_contact",
            guard=feedback.guard,
            virtual_radius=self.virtual_radius,
            pdl_difference=pdl_difference,
        )
        self.elapsed_time = (
            self.config.horizon if remaining - dt <= 1e-12 else self.elapsed_time + dt
        )
        self.step_count += 1
        if captured:
            endpoint = capture_state(endpoint, self.config.beta)
            self.termination_reason = "capture"
        elif self.elapsed_time >= self.config.horizon:
            self.termination_reason = "time_limit"
        self.state = float(endpoint[0]), float(endpoint[1])
        point = TrajectoryPoint(self.elapsed_time, self.state, phi, psi, event == "axis", event)
        return EpisodeStep(point, dt, self.termination_reason)


def rollout_feedback(
    start: State,
    config: GameConfig,
    *,
    pursuer: Callable[[State, GameConfig, float], float | None],
) -> Rollout:
    """Give the driver the current state, configuration and decision time."""
    check_parameters(config)
    if is_captured(start, config.beta):
        return Rollout("capture", (TrajectoryPoint(0.0, start),))
    episode = FeedbackEpisode(validate_start(start, config.beta), config)
    trajectory = [TrajectoryPoint(0.0, episode.state)]
    while episode.termination_reason is None:
        step = episode.step(pursuer(episode.state, config, episode.elapsed_time))
        if step.dt > 0:
            trajectory.append(step.point)
    return Rollout(episode.termination_reason, tuple(trajectory))


def rollout_classical(
    start: State,
    config: GameConfig = DEFAULT_CONFIG,
    *,
    pursuer: Policy = classical_pursuer,
) -> Rollout:
    """Use the same true-target driver as grid evaluation unless another driver is supplied."""
    return rollout_feedback(start, config, pursuer=lambda state, cfg, _: pursuer(state, cfg))
