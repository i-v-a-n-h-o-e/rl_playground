"""One event-driven episode shared by evaluation and the PPO adapter."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import hypot, isfinite
from typing import ClassVar, Literal

from numpy.typing import ArrayLike

from chauffeur_evader.chauffeur_theory import BETA, TOL
from chauffeur_evader.events import Mode, first_event
from chauffeur_evader.homicidal_chauffeur import (
    GameConfig,
    capture_state,
    is_captured,
    validate_start,
)
from chauffeur_evader.policy import (
    DEFAULT_CONFIG,
    Evader,
    Policy,
    State,
    check_parameters,
    controls,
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


def requested_radius(config: GameConfig, clearance: float) -> float | None:
    if not isfinite(clearance) or clearance < 0:
        raise ValueError("Clearance must be finite and nonnegative")
    return config.beta + clearance if clearance else None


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

    def __init__(
        self, start: ArrayLike, config: GameConfig, requested_radius: float | None
    ) -> None:
        check_parameters(config)
        if requested_radius is not None and (
            not isfinite(requested_radius) or requested_radius <= BETA
        ):
            raise ValueError("The virtual radius must exceed beta")
        self.config = config
        self.requested_radius = requested_radius
        self.virtual_radius: float | None = None
        x, y = map(float, start)
        self.state: State = x, y
        self.elapsed_time = 0.0
        self.step_count = 0
        self.termination_reason: Outcome | None = None

    def step(
        self,
        action: ArrayLike | None,
        *,
        use_reference: bool = False,
        evader: Evader | None = None,
        mode: Mode = "first_contact",
        slide_el: bool = False,
        follow_se: bool = False,
    ) -> EpisodeStep:
        if self.termination_reason is not None:
            raise RuntimeError("Episode already finished")
        true_barrier = None
        if self.requested_radius is not None and self.virtual_radius is None:
            self.virtual_radius, true_barrier = select_radius(self.state, self.requested_radius)
        feedback, phi, psi = controls(
            self.state,
            self.config,
            action,
            virtual_radius=self.virtual_radius,
            true_barrier=true_barrier,
            use_reference=use_reference,
            evader=evader,
            mode=mode,
            slide_el=slide_el,
            follow_se=follow_se,
        )
        if phi is None or psi is None:
            self.termination_reason = (
                "capture"
                if feedback is not None and feedback.branch == "capture"
                else "unsupported"
            )
            point = TrajectoryPoint(self.elapsed_time, self.state, phi)
            return EpisodeStep(point, 0.0, self.termination_reason)

        remaining = self.config.horizon - self.elapsed_time
        nominal = feedback is not None and phi == feedback.phi and psi == feedback.psi
        endpoint, dt, captured, event = first_event(
            self.state,
            phi,
            psi,
            self.config.dt,
            remaining,
            nominal_branch=feedback.branch if nominal else None,
            junction=feedback.junction if nominal else None,
            on_circle=feedback is not None and feedback.branch == "safe_contact" and evader is None,
            guard=feedback.guard if feedback is not None and evader is None else None,
            mode=mode,
            slide_el=slide_el,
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
    pursuer: Callable[[State, GameConfig, float], float | None] | None = None,
    evader: Evader | None = None,
    mode: Mode = "first_contact",
    slide_el: bool = False,
    follow_se: bool = False,
    virtual_radius: float | None = None,
) -> Rollout:
    """Give the driver the current state, configuration and decision time."""
    check_parameters(config)
    if (mode == "first_contact" and is_captured(start, config.beta)) or hypot(*start) < BETA - TOL:
        return Rollout("capture", (TrajectoryPoint(0.0, start),))
    state = validate_start(start, config.beta, allow_contact=mode == "merz")
    episode = FeedbackEpisode(state, config, virtual_radius)
    trajectory = [TrajectoryPoint(0.0, episode.state)]
    while episode.termination_reason is None:
        action = None if pursuer is None else pursuer(episode.state, config, episode.elapsed_time)
        step = episode.step(
            action,
            use_reference=pursuer is None,
            evader=evader,
            mode=mode,
            slide_el=slide_el,
            follow_se=follow_se,
        )
        if step.dt > 0:
            trajectory.append(step.point)
    return Rollout(episode.termination_reason, tuple(trajectory))


def rollout_classical(
    start: State,
    config: GameConfig = DEFAULT_CONFIG,
    *,
    pursuer: Policy | None = None,
    evader: Evader | None = None,
    mode: Mode = "first_contact",
    slide_el: bool = False,
    follow_se: bool = False,
    virtual_radius: float | None = None,
) -> Rollout:
    policy = None if pursuer is None else lambda state, config, _: pursuer(state, config)
    return rollout_feedback(
        start,
        config,
        pursuer=policy,
        evader=evader,
        mode=mode,
        slide_el=slide_el,
        follow_se=follow_se,
        virtual_radius=virtual_radius,
    )
