"""Classical Region II feedback for Merz and the closed capture disk in the project."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import acos, atan2, cos, hypot, isfinite, pi, sin

from numpy.typing import ArrayLike

from chauffeur_evader.chauffeur_theory import (
    A_TIME,
    BARRIER_END_TIME,
    BETA,
    GAMMA,
    TOL,
    USABLE_PART_ANGLE,
    Geometry,
    Point,
    arc,
    axis_arc,
    barrier_coordinates,
    bisect,
    el_controls,
    geometry,
    radial_roots,
    upper_value,
    wrap,
)
from chauffeur_evader.dynamics import barrier_normal
from chauffeur_evader.events import (
    AXIS_TOLERANCE,
    CONTACT_EPS,
    PDL_MESH_TOL,
    PDL_VALUE_TOL,
    Mode,
    barrier_parameter,
)
from chauffeur_evader.homicidal_chauffeur import GameConfig, clip_control, is_captured

DEFAULT_CONFIG = GameConfig(gamma=GAMMA, beta=BETA)
State = Point
Policy = Callable[[State, GameConfig], float | None]
Evader = Callable[[State, GameConfig, float], float | None]


@dataclass(frozen=True)
class Feedback:
    branch: str
    phi: float | None
    psi: float | None
    time_to_capture: float
    # Next junction along the characteristic (time from this state, endpoint).
    junction: tuple[float, State] | None = None
    # At a dispersal line the other steering direction has its own course.
    alternate_psi: float | None = None
    # Reflection and parameter on the protective (positive-clearance) barrier.
    guard: tuple[int, float] | None = None

    def response(self, phi: float) -> float | None:
        psi = self.psi
        if self.alternate_psi is not None and (phi < 0) != (self.phi < 0):
            psi = self.alternate_psi
        if self.guard is not None:
            side, s = self.guard
            p = USABLE_PART_ANGLE + s
            if barrier_normal(p, side * phi, side * psi) <= 0:
                return wrap(side * p)
        return psi


def check_parameters(config: GameConfig) -> None:
    if (config.gamma, config.beta) != (GAMMA, BETA):
        raise ValueError(f"Classical feedback requires gamma={GAMMA} and beta={BETA}")


def _upper(z: State, g: Geometry, branch: str = "turn_to_UL") -> Feedback | None:
    root = axis_arc(z, 1)
    if root is not None:
        a, y = root
        if y >= g.radius - TOL:
            return Feedback(branch, 1, wrap(a), a + (y - g.radius) / (1 - GAMMA), (a, (0.0, y)))
    return None


def _primary(z: State, r: float) -> Feedback | None:
    x, y = z
    # All primary characteristics lie in this box, and F is convex here.
    cutoff = r / GAMMA
    if x > max(r * sin(USABLE_PART_ANGLE), 1 - cos(cutoff)) + TOL or not 0 < y <= sin(cutoff) + r:
        return None

    def residual(a: float) -> float:
        return (x - 1 + cos(a)) ** 2 + (y - sin(a)) ** 2 - (r - GAMMA * a) ** 2

    def slope(a: float) -> float:
        return (1 - x) * sin(a) - y * cos(a) + GAMMA * (r - GAMMA * a)

    if slope(0) >= 0:
        return None
    hi = bisect(slope, 0, cutoff) if slope(cutoff) > 0 else cutoff
    if residual(hi) > 1e-14:
        return None
    a = bisect(residual, 0, hi) if residual(hi) < 0 else hi
    theta = atan2(x - 1 + cos(a), y - sin(a)) - a
    if theta < -TOL or theta > USABLE_PART_ANGLE + TOL:
        return None
    q = r * sin(theta), r * cos(theta)
    return Feedback("primary", 1, wrap(theta + a), a, (a, q))


def _contact(z: State, g: Geometry) -> Feedback | None:
    choices = []
    for alpha, a, p in g.to_contact(z):
        q, _ = g.contact(alpha)
        # S/|P| along a left turn: -r*sin(alpha) + cos(p-a) - cos(p).
        # Check its maximum on the full interval, including a course of zero.
        most = 1.0 if p - a < 0 < p else max(cos(p), cos(p - a))
        if most - cos(p) > g.radius * sin(alpha) + TOL:
            continue
        choices.append(
            Feedback(
                "turn_to_contact",
                -1,
                wrap(p - a),
                a + g.value_at_contact(alpha),
                (a, q),
            )
        )
    return min(choices, key=lambda f: f.time_to_capture, default=None)


def _away(z: State, g: Geometry) -> Feedback | None:
    root = axis_arc(z, -1)
    if root is not None:
        a, y = root
        if g.y_l - TOL <= y <= g.y_m + TOL:
            if abs(y - g.y_m) <= 1e-10 and a > g.a_m:
                q = arc((0.0, g.y_m), 0, g.a_m, -1)
                return Feedback(
                    "turn_to_contact",
                    -1,
                    -a,
                    a + (g.y_m - g.y_l) / (1 - GAMMA) + upper_value((0, g.y_l), g.radius),
                    (a - g.a_m, q),
                )
            return Feedback(
                "turn_to_lower_UL",
                -1,
                -a,
                a + (y - g.y_l) / (1 - GAMMA) + upper_value((0, g.y_l), g.radius),
                (a, (0.0, y)),
            )
    if root is not None and root[1] < g.y_l:

        def endpoint(t: float) -> tuple[State, float]:
            q = g.el.at(t)
            return q, el_controls(q)[1]

        for t, a, p in radial_roots(z, -1, endpoint, [(0, g.el.times[-1])]):
            q = g.el.at(t)
            return Feedback("turn_to_EL", -1, wrap(p - a), a + upper_value(q, g.radius), (a, q))
    contact = _contact(z, g)
    if contact is not None:
        return contact
    # After passing the tangent point, this part of the arc reaches the axis
    # without another contact, even when its continuation backwards would hit.
    if root is not None:
        a, y = root
        if g.y_l - TOL <= y < -g.radius:
            return Feedback(
                "turn_to_lower_UL",
                -1,
                -a,
                a + (y - g.y_l) / (1 - GAMMA) + upper_value((0, g.y_l), g.radius),
                (a, (0.0, y)),
            )
    return None


def _se_throw(z: State, g: Geometry) -> Feedback | None:
    candidates = []
    for t, a, p in radial_roots(z, 1, g.se_endpoint, [(0.0, g.se.times[-1])], splits=8):
        if a <= TOL or a > g.s_h - g.s_g + TOL:
            continue
        q = g.se.at(t)
        end = _contact(q, g)
        if end is not None:
            candidates.append(
                Feedback("throw_to_SE", 1, wrap(p + a), a + end.time_to_capture, (a, q))
            )
    return min(candidates, key=lambda f: f.time_to_capture, default=None)


def pdl_difference(z: State, g: Geometry) -> float | None:
    away, throw = _away(z, g), _se_throw(z, g)
    if away is not None and throw is not None:
        return throw.time_to_capture - away.time_to_capture
    return None


def _throw(z: State, g: Geometry, away: Feedback) -> Feedback:
    # The envelope and the curved dispersal line bound a small wedge.
    if not 0.16 < z[0] < 0.20 or not 0.31 < z[1] < 0.57:
        return away
    se = g.se.near(z, 2e-7)
    if se is not None:
        return replace(away, branch="D" if se == g.se.times[-1] else "SE")
    if (
        g.pdl.near(z, PDL_MESH_TOL) is None
        and (g.wedge_barrier.ray_hits(*z) + g.se.ray_hits(*z) + g.pdl.ray_hits(*z)) % 2 == 0
    ):
        return away
    # Extending a throw past the PDL does not give an admissible positive turn.
    throw = _se_throw(z, g)
    if throw is None:
        return away
    if abs(throw.time_to_capture - away.time_to_capture) <= PDL_VALUE_TOL:
        return replace(throw, branch="curved_PDL", alternate_psi=away.psi)
    return throw if throw.time_to_capture < away.time_to_capture else away


def classical_feedback(
    state: State,
    config: GameConfig = DEFAULT_CONFIG,
    *,
    mode: Mode = "first_contact",
    slide_el: bool = False,
    follow_se: bool = False,
    virtual_radius: float | None = None,
) -> Feedback | None:
    """Return branch, actions and continuous characteristic time; None if unresolved.

    For a nominal safe contact, the value includes Merz's continuation even
    when the simulator ends at first contact. An optional virtual radius keeps
    the evader at a positive distance from the true capture disk.
    """
    check_parameters(config)
    x, y = map(float, state)
    if not (isfinite(x) and isfinite(y)):
        raise ValueError("Classical feedback requires finite coordinates")
    if mode == "first_contact" and is_captured((x, y), config.beta):
        return Feedback("capture", None, None, 0.0)

    radius = BETA if virtual_radius is None else virtual_radius
    if hypot(x, y) < radius - CONTACT_EPS and virtual_radius is not None:
        radius = BETA  # Finish a transverse entry against the true target.
    g = geometry(radius)
    side = -1 if x < 0 else 1
    z = abs(x), y
    s = barrier_parameter(z, g, CONTACT_EPS if radius > BETA else 2e-8)
    rear_circle = False
    if mode == "merz" or radius > BETA:
        distance = hypot(*z)
        if distance < radius - TOL:
            return Feedback("capture", None, None, 0.0)
        if abs(distance - radius) <= CONTACT_EPS:
            theta = atan2(*z)
            if theta < USABLE_PART_ANGLE - CONTACT_EPS:
                if radius == BETA:
                    return Feedback("capture", None, None, 0.0)
                if s is None:
                    return classical_feedback(state, config)
                # Just before Q, r-rho is quadratic and can round to zero.
            elif theta <= g.alpha_m - g.a_m + CONTACT_EPS:
                alpha = acos(max(-1.0, min(1.0, cos(theta) / GAMMA)))
                if abs(alpha - g.alpha_m) <= 1e-12:
                    q = (0.0, g.y_m)
                    return Feedback(
                        "M",
                        -side,
                        -side * g.a_m,
                        g.value_at_contact(g.alpha_m),
                        (g.a_m, q),
                    )
                _, p = g.contact(alpha)
                return Feedback("safe_contact", -side, wrap(side * p), g.value_at_contact(alpha))
            else:
                rear_circle = True  # Continue on the outgoing side of the critical arc.

    if z[0] <= AXIS_TOLERANCE:
        if y > radius:
            return Feedback("UL", 0, 0, (y - radius) / (1 - GAMMA))
        if g.y_l + TOL < y and (y < -radius or rear_circle):
            a = (y - g.y_l) / (1 - GAMMA)
            return Feedback(
                "lower_UL", 0, 0, a + upper_value((0, g.y_l), radius), (a, (0.0, g.y_l))
            )
        if y <= g.y_l + TOL:
            f = _upper((0.0, y), g, "L" if abs(y - g.y_l) <= TOL else "axis_PDL")
            if f is not None:
                if slide_el and f.branch == "L":
                    return replace(f, phi=0.5, psi=0.0)
                return replace(f, alternate_psi=wrap(-f.psi))
        return None

    f = None
    if s is not None:
        label = next(
            (
                name
                for value, name in (
                    (g.s_g, "G"),
                    (g.s_h, "H"),
                    (radius / GAMMA, "A"),
                    (BARRIER_END_TIME, "B"),
                )
                if abs(s - value) <= 1e-6
            ),
            "barrier",
        )
        if mode == "first_contact" and radius == BETA:
            if s <= A_TIME + 1e-8:
                f = Feedback(label, 1, wrap(USABLE_PART_ANGLE + s), s, (s, g.b(0)))
            else:
                f = _upper(z, g, label)
        elif label == "B":
            f = Feedback("B", -1, wrap(USABLE_PART_ANGLE + s), upper_value(z, radius))
        elif g.s_g + 1e-8 < s <= g.s_h + 1e-6:
            a = s - g.s_g
            other = _away(z, g)
            f = Feedback(
                label,
                1,
                wrap(USABLE_PART_ANGLE + s),
                a + _away(g.b(g.s_g), g).time_to_capture,
                (a, g.b(g.s_g)),
                other.psi if label == "H" and other else None,
            )
        else:
            other = _away(z, g)
            if other is not None:
                f = replace(other, branch=label)
    elif g.el.near(z) is not None:
        f = _upper(z, g, "EL")
        if slide_el and f is not None:
            f = replace(f, phi=el_controls(z)[0], psi=el_controls(z)[1], junction=None)
    elif rear_circle or g.slow_side(z):
        f = _away(z, g)
        if f is not None:
            f = _throw(z, g, f)
            if follow_se and f.branch in ("SE", "D"):
                t = g.se.near(z, 2e-7)
                _, p = g.se_endpoint(t)
                f = replace(f, branch="SE_follow", phi=1, psi=p, junction=None)
    else:
        f = _primary(z, radius) or _upper(z, g)

    if f is not None and side == -1:
        p = wrap(-f.psi)
        alt = None if f.alternate_psi is None else wrap(-f.alternate_psi)
        junction = f.junction
        if junction is not None:
            a, (qx, qy) = junction
            junction = a, (-qx, qy)
        f = replace(f, phi=-f.phi, psi=p, alternate_psi=alt, junction=junction)
    if f is not None and s is not None and radius > BETA and s < BARRIER_END_TIME:
        f = replace(f, guard=(side, s))
    return f


def classical_pursuer(state: State, config: GameConfig = DEFAULT_CONFIG) -> float | None:
    f = classical_feedback(state, config)
    return f.phi if f is not None else None


def classical_evader(
    state: State, config: GameConfig = DEFAULT_CONFIG, phi: float | None = None
) -> float | None:
    f = classical_feedback(state, config)
    return (
        f.response(f.phi if phi is None else phi) if f is not None and f.phi is not None else None
    )


def select_radius(state: State, requested: float) -> tuple[float | None, tuple[int, float] | None]:
    """Defer the radius on the true barrier and return its guard for this decision."""
    coords = barrier_coordinates((abs(state[0]), state[1]))
    room = hypot(*state) - BETA
    guard = None
    if coords is not None and -CONTACT_EPS <= coords[0] <= BARRIER_END_TIME + CONTACT_EPS:
        gap = coords[1] - BETA
        if abs(gap) <= CONTACT_EPS:
            side = -1 if state[0] < 0 else 1
            guard = side, min(BARRIER_END_TIME, max(0.0, coords[0]))
            room = 0.0
        elif gap > 0:
            room = min(room, gap)
    if requested - BETA <= room + CONTACT_EPS:
        return requested, guard
    if room > 2 * CONTACT_EPS:
        return BETA + room / 2, guard
    return None, guard


def controls(
    state: State,
    config: GameConfig,
    action: ArrayLike | None,
    *,
    virtual_radius: float | None,
    true_barrier: tuple[int, float] | None,
    use_reference: bool,
    evader: Evader | None,
    mode: Mode,
    slide_el: bool,
    follow_se: bool,
) -> tuple[Feedback | None, float | None, float | None]:
    """Choose the pedestrian's branch and course for the applied steering."""
    feedback = classical_feedback(
        state,
        config,
        mode=mode,
        slide_el=slide_el,
        follow_se=follow_se,
        virtual_radius=virtual_radius,
    )
    if use_reference:
        action = feedback.phi if feedback else None
    if action is None:
        return feedback, None, None
    phi = clip_control(action, 1.0, "phi")
    if (
        true_barrier is not None
        and 0 < true_barrier[1] < BARRIER_END_TIME
        and true_barrier[0] * phi < 1
        and mode == "first_contact"
        and evader is None
    ):
        slow = classical_feedback(state, config, mode="merz")
        if slow is not None:
            feedback = replace(slow, guard=true_barrier)
    if evader is not None:
        psi = evader(state, config, phi)
    else:
        psi = feedback.response(phi) if feedback is not None else None
    return feedback, phi, clip_control(psi, pi, "psi") if psi is not None else None
