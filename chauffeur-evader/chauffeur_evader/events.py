"""Localize the first event along a feedback move."""

from __future__ import annotations

from collections.abc import Callable
from math import acos, atan2, ceil, cos, hypot, pi, sin
from typing import Literal

import numpy as np

from chauffeur_evader.chauffeur_theory import (
    BARRIER_END_TIME,
    BETA,
    GAMMA,
    TOL,
    USABLE_PART_ANGLE,
    Geometry,
    Point,
    barrier_coordinates,
    bisect,
    circle_segment,
    flow,
    geometry,
)
from chauffeur_evader.dynamics import Path, _path, barrier_normal

AXIS_TOLERANCE = 1e-9
CONTACT_EPS = 5e-14
PDL_MESH_TOL = 2e-6
PDL_VALUE_TOL = 2e-7

Mode = Literal["first_contact", "merz"]
PDLDifference = Callable[[Point, Geometry], float | None]


def barrier_parameter(z: Point, g: Geometry, tol: float = 2e-8) -> float | None:
    coords = barrier_coordinates(z)
    if coords is None:
        return None
    s, radius = coords
    if -tol <= s <= BARRIER_END_TIME + tol and abs(radius - g.radius) <= tol:
        return min(BARRIER_END_TIME, max(0.0, s))
    return None


def _circle_hit(
    path: Path, phi: float, psi: float, length: float, radius: float
) -> tuple[float, str] | None:
    """First positive-time circle event on the applied inertial course."""
    if abs(hypot(*path(0)) - radius) > (1 + GAMMA) * length + CONTACT_EPS:
        return None

    def clearance(t: float) -> float:
        return hypot(*path(t)) - radius

    def radial(t: float) -> float:
        x, y = path(t)
        p = psi - phi * t
        return GAMMA * (x * sin(p) + y * cos(p)) - y

    def cuts(lo: float, hi: float):
        # D = (r²/2)'. A grazing turn can have two minima and a maximum
        # inside one decision, even with equal endpoint clearances.
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        x, y = path(mid)
        p = psi - phi * mid
        slope = 1 + GAMMA**2 - 2 * GAMMA * cos(p) - phi * x
        curvature = phi**2 * y - 3 * GAMMA * phi * sin(p)
        max_r = hypot(x, y) + (1 + GAMMA) * half
        third = phi**2 * (abs(phi) * max_r + 1 + 4 * GAMMA)
        variation = half * (abs(curvature) + half * third / 2)
        if abs(slope) > variation:
            if radial(lo) * radial(hi) < 0:
                yield bisect(radial, lo, hi)
        elif abs(radial(mid)) <= half * (abs(slope) + variation):
            if half**2 * (abs(slope) + variation) <= CONTACT_EPS * radius / 4:
                yield mid
            else:
                yield from cuts(lo, mid)
                yield from cuts(mid, hi)
                return
        yield hi

    slices = max(1, ceil(length / (0.05 + 1e-12)))
    for i in range(slices):
        lo, hi = i * length / slices, (i + 1) * length / slices
        for end in cuts(lo, hi):
            before, after = clearance(lo), clearance(end)
            departing = abs(before) <= CONTACT_EPS and not (radius == BETA and before > 0)
            if not departing and before * after < 0 and abs(after) > CONTACT_EPS:
                return bisect(clearance, lo, end), "entry" if before > 0 else "exit"
            if abs(before) > CONTACT_EPS and abs(after) <= CONTACT_EPS:
                speed = radial(end)
                kind = "tangent" if abs(speed) < 1e-12 else ("entry" if speed < 0 else "exit")
                return end, kind
            lo = end
    return None


def _guard_crossing(
    path: Path, dt: float, g: Geometry, side: int, phi: float, psi: float
) -> tuple[float, str, Point] | None:
    """First intersection with the smooth parallel barrier in a <= 0.05 slice."""
    turn = side * phi
    x, y = path(dt / 2)
    d = hypot(1 - side * x, y)
    # The distance to the turn center changes at speed at most 1-turn+gamma.
    reach = (1 - turn + GAMMA) * dt / 2
    h0 = sin(USABLE_PART_ANGLE) - g.radius
    if d + reach < hypot(h0, GAMMA) or d - reach > hypot(h0 + GAMMA * BARRIER_END_TIME, GAMMA):
        return None

    def coordinates(t: float) -> Point:
        x, y = path(t)
        return barrier_coordinates((side * x, y))

    def gap(t: float) -> float:
        return coordinates(t)[1] - g.radius

    # The normal chart's angle wraps outside the physical barrier segment.
    start, end = coordinates(0), coordinates(dt)
    if abs(start[0] - end[0]) > pi:
        return None

    # In normal coordinates h²=d²-gamma². For u=1-turn and a=psi-p,
    # N' = -turn*u*sin(p) - (u*sin(p)+gamma*sin(a))²/h.
    h_min = ((d - reach) ** 2 - GAMMA**2) ** 0.5

    def first(lo: float, hi: float):
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        p = USABLE_PART_ANGLE + coordinates(mid)[0]
        course = side * (psi - phi * mid)
        speed = barrier_normal(p, turn, course)
        sin_bound = min(1, abs(sin(course - p)) + half * (1 - turn + GAMMA) / h_min)
        slope_bound = abs(turn) * (1 - turn) + (1 - turn + GAMMA * sin_bound) ** 2 / h_min
        spread = half * (abs(speed) + half * slope_bound / 2)
        if abs(gap(mid)) > spread + CONTACT_EPS:
            return None
        if turn != 1 and abs(speed) <= half * slope_bound and spread > CONTACT_EPS:
            return first(lo, mid) or first(mid, hi)
        left, right = gap(lo), gap(hi)
        if abs(left) > CONTACT_EPS and (left * right < 0 or abs(right) <= CONTACT_EPS):
            t = hi if abs(right) <= CONTACT_EPS else bisect(gap, lo, hi)
            s = coordinates(t)[0]
            if 0 <= s <= BARRIER_END_TIME:
                x, y = g.b(s)
                return t, "barrier", (side * x, y)
        return None

    return first(0, dt)


def _line_event(
    path: Path,
    dt: float,
    g: Geometry,
    phi: float,
    psi: float,
    *,
    guard_only: bool,
    pdl_difference: PDLDifference,
) -> tuple[float, str, Point] | None:
    slices = max(1, ceil(dt / (0.05 + 1e-12)))
    for i in range(slices):
        left = i * dt / slices
        segment = path if i == 0 else lambda t, left=left: path(left + t)
        length, course = dt / slices, psi - phi * left
        events = []
        if not guard_only:
            events.append(_line_event_slice(segment, length, g, phi, course, pdl_difference))
        if g.radius > BETA:
            for side in (1, -1):
                events.append(_guard_crossing(segment, length, g, side, phi, course))
        event = min((e for e in events if e is not None), key=lambda e: e[0], default=None)
        if event is not None:
            t, label, point = event
            return left + t, label, point
    return None


def _pdl_event_time(
    path: Path, dt: float, t: float, g: Geometry, side: int, pdl_difference: PDLDifference
) -> float | None:
    """Refine a nearby mesh crossing to equality of the two characteristic values."""

    def difference(t: float) -> float | None:
        x, y = path(t)
        return pdl_difference((side * x, y), g)

    # The mesh supplies one initial secant point. Probe toward the interior
    # of the step for the other, so crossings at a slice boundary work too.
    previous = min(dt, t + 1e-6) if t <= dt / 2 else max(0.0, t - 1e-6)
    prior = difference(previous)
    for _ in range(8):
        value = difference(t)
        if value is None:
            return None
        if abs(value) <= PDL_VALUE_TOL / 10:
            x, y = path(t)
            return t if g.se.near((side * x, y), 2e-7) is None else None
        if prior is None or value == prior:
            return None
        next_t = min(dt, max(0.0, t - value * (t - previous) / (value - prior)))
        if next_t == t:
            return None
        previous, prior, t = t, value, next_t
    return None


def _line_event_slice(
    path: Path,
    dt: float,
    g: Geometry,
    phi: float,
    psi: float,
    pdl_difference: PDLDifference,
) -> tuple[float, str, Point] | None:
    """Localize the first axis or exceptional-line crossing by y slices."""
    start, end = path(0), path(dt)
    events = []
    if abs(start[0]) > AXIS_TOLERANCE:

        def lateral(t: float) -> float:
            return flow(path(t), phi, psi - phi * t)[0]

        cut = dt
        if start[0] * end[0] > 0 and start[0] * lateral(0) < 0 < start[0] * lateral(dt):
            cut = bisect(lateral, 0, dt)
        x = path(cut)[0]
        if start[0] * x <= 0 or abs(x) <= 5e-14:
            t = cut if abs(x) <= 5e-14 else bisect(lambda t: path(t)[0], 0, cut)
            y = path(t)[1]
            if abs(y) > BETA:
                events.append((t, "axis", (0.0, y)))
    curves = (("barrier", g.barrier), ("EL", g.el), ("SE", g.se), ("curved_PDL", g.pdl))
    for label, curve in curves:
        if label == "barrier" and g.radius > BETA:
            continue  # The protective barrier is intersected analytically.
        for side in (1, -1):
            xlo, xhi = sorted((side * start[0], side * end[0]))
            ylo, yhi = sorted((start[1], end[1]))
            xmin, xmax, ymin, ymax = curve.bounds
            if xhi < xmin - 1e-5 or xlo > xmax + 1e-5 or yhi < ymin or ylo > ymax:
                continue
            for section in curve.sections:
                if max(start[1], end[1]) < section[0, 1] or min(start[1], end[1]) > section[-1, 1]:
                    continue

                def gap(t: float, side=side, section=section) -> float:
                    x, y = path(t)
                    return side * x - float(np.interp(y, section[:, 1], section[:, 0]))

                before, after = gap(0), gap(dt)
                if label == "curved_PDL":
                    if before * after <= 0:
                        estimate = bisect(gap, 0, dt)
                    elif min(abs(before), abs(after)) <= PDL_MESH_TOL:
                        estimate = 0.0 if abs(before) < abs(after) else dt
                    else:
                        continue
                    t = _pdl_event_time(path, dt, estimate, g, side, pdl_difference)
                    if t is not None and t > 1e-9 and abs(gap(t)) <= PDL_MESH_TOL:
                        x, y = path(t)
                        if section[0, 1] <= y <= section[-1, 1]:
                            events.append((t, label, (x, y)))
                    continue
                if abs(before) <= 2e-7:
                    continue
                cut = dt
                if before * after > 0:
                    # Near SE a tangency can occur with the same sign at both ends.
                    if label != "SE" or min(abs(before), abs(after)) > 0.001:
                        continue
                    lo, hi = 0.0, dt
                    for _ in range(32):
                        a, b = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
                        if before * gap(a) < before * gap(b):
                            hi = b
                        else:
                            lo = a
                    cut = (lo + hi) / 2
                    after = gap(cut)
                    if before * after > 0 and abs(after) > 5e-10:
                        continue
                if label == "barrier" and section[0, 1] <= start[1] <= section[-1, 1]:
                    # A snapped start is on the exact barrier, not necessarily on
                    # its polyline. Match the local section by normal distance:
                    # a steep segment in x(y) magnifies its mesh error in gap().
                    i = max(1, int(section[:, 1].searchsorted(start[1])))
                    dx, dy = section[i] - section[i - 1]
                    if (
                        abs(before) * dy <= 2e-7 * hypot(dx, dy)
                        and barrier_parameter((side * start[0], start[1]), g) is not None
                    ):
                        continue
                t = cut if abs(after) <= 5e-10 else bisect(gap, 0, cut)
                x, y = path(t)
                if section[0, 1] <= y <= section[-1, 1] and t > 1e-9:
                    if (
                        label == "barrier"
                        and (s := barrier_parameter((side * x, y), g, 2e-7)) is not None
                    ):
                        x, y = g.b(s)
                        x *= side
                    events.append((t, label, (x, y)))
    return min(events, key=lambda event: event[0], default=None)


def first_event(
    state: Point,
    phi: float,
    psi: float,
    step_size: float,
    remaining: float,
    *,
    nominal_branch: str | None,
    junction: tuple[float, Point] | None,
    on_circle: bool,
    guard: tuple[int, float] | None,
    mode: Mode,
    slide_el: bool,
    virtual_radius: float | None,
    pdl_difference: PDLDifference,
) -> tuple[Point, float, bool, str | None]:
    """Return endpoint, elapsed duration, capture flag and event for the applied controls.

    Only nominal controls supply a branch and junction. Circle and guard constraints
    can still apply when the driver chooses a different steering angle.
    """
    dt = min(step_size, remaining)
    if remaining <= step_size + 1e-12:
        dt = remaining

    rho = (
        virtual_radius
        if virtual_radius is not None and hypot(*state) >= virtual_radius - CONTACT_EPS
        else BETA
    )
    g = geometry(rho)
    path = _path(state, phi, psi)
    event = None
    endpoint = None
    contact_mode = mode == "first_contact" or virtual_radius is not None

    side = -1 if state[0] < 0 else 1
    on_guard = guard is not None and side * phi == 1
    slide = nominal_branch == "SE_follow" or (slide_el and nominal_branch in ("EL", "L"))
    if on_circle:
        theta = atan2(abs(state[0]), state[1])
        alpha = acos(max(-1.0, min(1.0, cos(theta) / GAMMA)))

        def travel(end: float) -> float:
            if side * phi == -1:
                return g.circle_duration(alpha) - g.circle_duration(end)
            # Simpson quadrature in alpha is regular even at Q.
            n = max(1, ceil((end - alpha) / 0.02))
            h = (end - alpha) / n
            return sum(
                circle_segment(alpha + i * h, alpha + (i + 1) * h, rho, side * phi)
                for i in range(n)
            )

        duration = travel(g.alpha_m)
        if duration <= dt:
            dt, event, end_alpha = duration, "M", g.alpha_m
        else:
            end_alpha = bisect(lambda a: travel(a) - dt, alpha, g.alpha_m)
        x, y = g.contact(end_alpha)[0]
        endpoint = side * x, y
    elif on_guard:
        # The only viable course for this steering is p_b. Its inertial heading
        # is constant and its exact forward characteristic is b(s-t).
        _, s = guard
        for target, label in sorted(
            ((g.s_h, "H"), (rho / GAMMA, "A"), (g.s_g, "G"), (0, "contact")), reverse=True
        ):
            if (target == 0 or s - target > 1e-12) and 0 < s - target <= dt:
                dt, event = s - target, label
                break
        x, y = g.b(max(0.0, s - dt))
        endpoint = side * x, y
    elif nominal_branch == "SE_follow":
        _, t = g.se.project((abs(state[0]), state[1]))
        if t <= dt:
            dt, event = t, "G"
        endpoint = g.se.at(max(0.0, t - dt))
        if state[0] < 0:
            endpoint = -endpoint[0], endpoint[1]
    elif slide_el and nominal_branch in ("EL", "L"):
        _, t = g.el.project((abs(state[0]), state[1]))
        if t <= dt:
            dt, event = t, "B"
        endpoint = g.el.at(max(0.0, t - dt))
        if state[0] < 0:
            endpoint = -endpoint[0], endpoint[1]
    elif mode == "merz" and nominal_branch == "B":
        # Merz's short turn away from B before taking the outgoing arc.
        dt = min(dt, step_size / 20)
        endpoint = path(dt)
    elif junction is not None and 0 < junction[0] <= dt + 1e-10:
        dt = min(dt, junction[0])
        endpoint = junction[1]
        event = (
            "axis"
            if endpoint[0] == 0
            else {
                "turn_to_EL": "EL",
                "throw_to_SE": "SE",
                "curved_PDL": "SE",
            }.get(
                nominal_branch,
                "contact" if hypot(*endpoint) <= rho + TOL else "barrier",
            )
        )
    # Nominal inversions supply their own junction. Check the protective
    # barrier on every free move, including a nominal fast-side course.
    known_junction = junction is not None or nominal_branch == "UL"
    search_lines = endpoint is None and not known_junction
    if search_lines or (rho > BETA and not (on_circle or on_guard or slide)):
        crossing = _line_event(
            path, dt, g, phi, psi, guard_only=not search_lines, pdl_difference=pdl_difference
        )
        if crossing is not None:
            dt, event, endpoint = crossing
    if endpoint is None:
        endpoint = path(dt)

    terminal = False
    if not on_circle and not slide:
        if virtual_radius is not None and not on_guard:
            hit = _circle_hit(path, phi, psi, dt, virtual_radius)
            if hit is not None:
                dt, kind = hit
                endpoint = path(dt)
                event = {
                    "entry": "virtual_entry",
                    "exit": "virtual_exit",
                    "tangent": "safe_contact",
                }[kind]
        if contact_mode:
            terminal = event == "contact" and rho == BETA
            if not terminal:
                hit = _circle_hit(path, phi, psi, dt, BETA)
                if hit is not None:
                    dt = hit[0]
                    endpoint, terminal, event = path(dt), True, "contact"
        elif (event != "contact" and hypot(*endpoint) < BETA - TOL) or (
            hypot(*endpoint) <= BETA + CONTACT_EPS
            and atan2(abs(endpoint[0]), endpoint[1]) < USABLE_PART_ANGLE - TOL
        ):
            hit = _circle_hit(path, phi, psi, dt, BETA)
            dt = dt if hit is None else hit[0]
            endpoint, terminal, event = path(dt), True, "contact"
    if event == "contact" and not terminal:
        event = "safe_contact"
    return endpoint, dt, terminal, event
