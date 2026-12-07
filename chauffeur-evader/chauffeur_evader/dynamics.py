"""Free motion with constant steering and inertial pedestrian heading."""

from collections.abc import Callable
from math import cos, sin

from chauffeur_evader.chauffeur_theory import GAMMA, Point, rotate

Path = Callable[[float], Point]


def _path(state: Point, phi: float, psi: float) -> Path:
    """Exact sampled move: constant steering and constant inertial heading."""
    dx, dy = GAMMA * sin(psi), GAMMA * cos(psi)
    x, y = state
    if phi == 0:
        return lambda t: (x + t * dx, y + t * (dy - 1))
    return lambda t: rotate(
        x + t * dx - 2 * sin(phi * t / 2) ** 2 / phi,
        y + t * dy - sin(phi * t) / phi,
        -phi * t,
    )


def barrier_normal(p: float, phi: float, psi: float) -> float:
    """Velocity toward the slow side, in right-half-plane coordinates."""
    return (1 - phi) * (GAMMA - cos(p)) - 2 * GAMMA * sin((psi - p) / 2) ** 2
