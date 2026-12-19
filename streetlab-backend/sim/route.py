"""Arc-length parameterised polyline routes.

Both the ego planner and the traffic agents need the same three operations:
"where am I along this path", "where will I be in N metres", and "how far off the
centreline am I". Expressing all of them against a cumulative-length table keeps
the planner free of geometry and makes lane offsets a single `offset()` call.

This is the seam Cycle 3's Frenet planner will build on: `project` and
`lateral_offset` are exactly the (s, d) pair it needs.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from schema import Road

Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class ControlPoint:
    """A place on a route where the car may have to give way.

    Lives here rather than in `map/` because it is exactly an arc-length
    annotation on a `Route` -- the same (s) coordinate `project` returns -- and
    both the map builders and the planner already import this module, so it
    adds no dependency edge in either direction.

    `s` is the STOP LINE, not the prop: a signal head or a stop sign sits at or
    beyond the junction it governs, and the car has to halt clear of the
    crossing carriageway. `map.lanes.project_control_points` applies the
    setback.
    """

    id: str
    #: "signal", "stop_sign", "yield", or "arrival". "yield" (OSM give_way,
    #: ambient lanes only) never stops a car by itself -- it only makes the
    #: approach give way to through traffic. A signal resolves its phase
    #: through `PlanContext.signals[id]`; a stop sign always requires a stop;
    #: "arrival" (`map.lanes.arrival_control_point`) marks an OPEN route's own
    #: end and always requires a stop that never releases.
    kind: str
    s: float
    position: Point
    #: "crosswalk" only: the crossing's (heading, half-length, half-width), so
    #: the planner can tell who is on it. `s` is 1 m short of its near edge.
    extent: tuple[float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class Junction:
    """Where roads cross or meet: traffic takes turns inside `radius_m` of
    `centre` (`map.clearance.junctions`)."""

    centre: Point
    radius_m: float
    #: Bearings (radians, either way along them) of the legs that have
    #: priority here: the higher road class, or a T's through street. Empty
    #: when no road outranks another, which leaves first-come/on-the-right.
    major_headings: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class AmbientLane:
    """One lane of one street, one way, end to end: what ambient traffic
    drives. Open, and carrying its own stop lines (each street crosses
    junctions the ego's route never visits)."""

    route: "Route"
    control_points: list[ControlPoint]
    # How wide the lane is: what may be driven in it (`IdmTraffic._fits`).
    lane_width_m: float = 3.6
    # Whether it ends in its street's kerb lane, so may turn right there;
    # None works it out from the lanes beside it (`sim.agents._street_exits`).
    kerb_at_end: bool | None = None


@dataclass(slots=True)
class Route:
    """A polyline with cumulative arc length. Closed routes wrap; open ones clamp."""

    points: list[Point]
    closed: bool = True
    #: Posted limit governing each segment of `_ring`, in m/s, or None when the
    #: scene has nothing better to say than its single scene-wide figure.
    #: Deliberately NOT carried through `offset`/`fillet`/`resample`: those
    #: rebuild the geometry, and a limit list silently kept alongside points it
    #: no longer indexes is worse than not having one. Limits are attached to
    #: the FINAL geometry, after every such transform (see `map/lanes.py`'s
    #: `speed_limits_along`).
    segment_limits: list[float] | None = None
    _cum: list[float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.points) < 2:
            raise ValueError("a route needs at least two points")
        self.points = [(float(x), float(y)) for x, y in self.points]
        self._cum = [0.0]
        for a, b in zip(self._ring, self._ring[1:]):
            self._cum.append(self._cum[-1] + math.dist(a, b))
        if self.length_m <= 0:
            raise ValueError("a route needs non-zero length")
        if self.segment_limits is not None:
            expected = len(self._ring) - 1
            if len(self.segment_limits) != expected:
                raise ValueError(
                    f"segment_limits has {len(self.segment_limits)} entries for "
                    f"{expected} segments"
                )
            self.segment_limits = [float(v) for v in self.segment_limits]

    @property
    def _ring(self) -> list[Point]:
        """Vertices in traversal order, repeating the first for a closed route."""
        return self.points + [self.points[0]] if self.closed else self.points

    @property
    def length_m(self) -> float:
        return self._cum[-1]

    def normalise(self, s: float) -> float:
        if self.closed:
            return s % self.length_m
        return min(max(s, 0.0), self.length_m)

    def limit_at(self, s: float) -> float | None:
        """Posted limit governing arc length `s`, or None if unknown.

        Returns None rather than a default so callers keep control of the
        fallback: the scene-wide figure they already hold is a better guess
        than anything this class could invent.
        """
        if not self.segment_limits:
            return None
        s = self.normalise(s)
        # `_cum` is sorted, so the segment containing `s` is the last boundary
        # at or below it. bisect keeps this O(log n) on a route the sim asks
        # about every tick.
        i = bisect_right(self._cum, s) - 1
        i = min(max(i, 0), len(self.segment_limits) - 1)
        return self.segment_limits[i]

    def travel_time_s(
        self, s_from: float, distance_m: float, speed_for: Callable[[float | None], float]
    ) -> float:
        """Seconds to drive `distance_m` forward from `s_from`, segment by segment.

        `speed_for` maps a segment's posted limit (None when the route carries
        none) to the speed driven there, so the caller decides the fallback
        and any cap. A closed route wraps through its start; an open one stops
        at its end. Distance rather than an end point, because on a closed
        route "to the end of the lap" and "nowhere" are the same arc length.
        """
        s = self.normalise(s_from)
        remaining = max(0.0, distance_m)
        if not self.closed:
            remaining = min(remaining, self.length_m - s)
        last = len(self._cum) - 2
        total = 0.0
        while remaining > 1e-9:
            if s >= self.length_m:
                s = 0.0  # only reachable on a closed route
            i = min(max(bisect_right(self._cum, s) - 1, 0), last)
            step = min(self._cum[i + 1] - s, remaining)
            limit = self.segment_limits[i] if self.segment_limits else None
            total += step / speed_for(limit)
            remaining -= step
            s += step
        return total

    def limit_ahead(self, s: float, look_m: float, decel_mps2: float) -> float | None:
        """The fastest the car may be doing at `s` and still meet every posted
        limit within `look_m` ahead braking at `decel_mps2`: the minimum over
        those segments of sqrt(limit^2 + 2 * decel * distance-to-segment).
        None when the route carries no limits."""
        if not self.segment_limits:
            return None
        s = self.normalise(s)
        last = len(self._cum) - 2
        i = min(max(bisect_right(self._cum, s) - 1, 0), last)
        best = self.segment_limits[i]
        dist = self._cum[i + 1] - s
        while dist < look_m:
            i += 1
            if i > last:
                if not self.closed:
                    break
                i = 0
            best = min(best, math.sqrt(self.segment_limits[i] ** 2 + 2 * decel_mps2 * dist))
            dist += self._cum[i + 1] - self._cum[i]
        return best

    def _locate(self, s: float) -> tuple[int, float]:
        """Return the leg index and the fraction along it for arc length `s`."""
        s = self.normalise(s)
        lo, hi = 0, len(self._cum) - 1
        while lo < hi - 1:
            mid = (lo + hi) // 2
            if self._cum[mid] <= s:
                lo = mid
            else:
                hi = mid
        leg = self._cum[lo + 1] - self._cum[lo]
        return lo, 0.0 if leg == 0 else (s - self._cum[lo]) / leg

    def point_at(self, s: float) -> Point:
        i, f = self._locate(s)
        ring = self._ring
        ax, ay = ring[i]
        bx, by = ring[i + 1]
        return (ax + (bx - ax) * f, ay + (by - ay) * f)

    def heading_at(self, s: float) -> float:
        i, _ = self._locate(s)
        ring = self._ring
        ax, ay = ring[i]
        bx, by = ring[i + 1]
        return math.atan2(by - ay, bx - ax)

    def project(self, p: Point) -> float:
        """Arc length of the closest point on the route to `p`."""
        best_s, best_d2 = 0.0, math.inf
        ring = self._ring
        for i in range(len(ring) - 1):
            ax, ay = ring[i]
            bx, by = ring[i + 1]
            dx, dy = bx - ax, by - ay
            leg2 = dx * dx + dy * dy
            if leg2 == 0:
                continue
            t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / leg2
            t = min(max(t, 0.0), 1.0)
            cx, cy = ax + dx * t, ay + dy * t
            d2 = (p[0] - cx) ** 2 + (p[1] - cy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_s = self._cum[i] + math.sqrt(leg2) * t
        return best_s

    def first_crossing(
        self, p: Point, q: Point, from_s: float, within_m: float
    ) -> tuple[float, float] | None:
        """Where the segment `p -> q` first crosses this route ahead of `from_s`.

        Returns `(s, u)`: the route's arc length at the crossing and the
        fraction of the way along `p -> q`, or `None` if it does not cross within
        `within_m` of arc length (a few metres behind `from_s` are allowed, for
        a body that straddles its own station). Exact geometry over the route's
        legs, so a path that crosses a junction's curve is found where it
        actually crosses -- `project` answers only "what is nearest to `p`
        now", which for something about to cross a turn is a point on the leg
        it will run PARALLEL to, never the one it will cut.
        """
        ring = self._ring
        cum = self._cum
        legs = len(ring) - 1
        back = 5.0
        start = self.normalise(from_s - back) if self.closed else max(from_s - back, 0.0)
        i = min(max(bisect_right(cum, start) - 1, 0), legs - 1)
        rx, ry = q[0] - p[0], q[1] - p[1]
        travelled = cum[i] + 0.0 - start  # <= 0: part of leg i is behind `start`
        for k in range(legs):
            ax, ay = ring[i]
            bx, by = ring[i + 1]
            dx, dy = bx - ax, by - ay
            denom = rx * dy - ry * dx
            if abs(denom) > 1e-12:
                ex, ey = ax - p[0], ay - p[1]
                u = (ex * dy - ey * dx) / denom
                w = (ex * ry - ey * rx) / denom
                if 0.0 <= u <= 1.0 and 0.0 <= w <= 1.0:
                    s = cum[i] + w * math.hypot(dx, dy)
                    ahead = (s - start) % cum[-1] if self.closed else s - start
                    if (k > 0 or s >= start) and ahead <= within_m + back:
                        return s, u
            travelled += cum[i + 1] - cum[i]
            if travelled > within_m + back:
                return None
            i += 1
            if i >= legs:
                if not self.closed:
                    return None
                i = 0
        return None

    def lateral_offset(self, p: Point, s: float | None = None) -> float:
        """Signed distance from the centreline, positive to the left of travel."""
        if s is None:
            s = self.project(p)
        cx, cy = self.point_at(s)
        h = self.heading_at(s)
        # Rotate the centreline-to-point vector into the route frame; its y
        # component is the left-positive offset.
        return -(p[0] - cx) * math.sin(h) + (p[1] - cy) * math.cos(h)

    def polyline_ahead(self, s: float, *, length_m: float, step_m: float) -> list[Point]:
        """Sample the route forward from `s`, for the plan ribbon."""
        n = max(1, int(length_m / step_m))
        return [self.point_at(s + i * step_m) for i in range(n + 1)]

    def resample(self, step_m: float) -> list[Point]:
        """The whole route as an evenly spaced, drawable polyline.

        `points` is this route's INTERNAL vertex list and is not fit to draw.
        Offsetting, filleting and self-intersection splicing leave it dense and
        uneven: measured on the Nob Hill loop, 224 of its 339 legs are under a
        centimetre long and one 1.5 cm stub doubles back on itself at 175
        degrees. Arc-length parameterisation steps straight past all of that, so
        the simulator never notices -- but a renderer taking a perpendicular at
        each vertex sees the normal flip on that stub and tears the band it is
        laying down.

        Sampling by arc length instead gives uniform spacing, no stubs and no
        reversals. A closed route's last sample is snapped onto its first so the
        ring closes exactly -- `n * length / n` is not bit-identical to `length`
        in binary floating point, and the 1.5e-14 m of dust that leaves is
        enough to fail an equality check a caller would reasonably write. Either
        way the result draws as a plain open polyline.
        """
        n = max(2, math.ceil(self.length_m / step_m))
        points = [self.point_at(i * self.length_m / n) for i in range(n + 1)]
        if self.closed:
            points[-1] = points[0]
        return points

    def offset(self, distance_m: float) -> Route:
        """A parallel route `distance_m` to the left (negative for the right).

        Vertices are shifted along the bisector of their adjoining legs, which
        keeps corners closed for the shallow turns a street grid produces.
        """
        pts = self.points
        n = len(pts)
        moved: list[Point] = []
        for i, cur in enumerate(pts):
            # `self.points` never repeats the closing vertex, so pts[i - 1] is
            # the true predecessor on a closed route rather than a duplicate of
            # pts[0]. Open routes reuse the single adjoining leg at each end.
            prev_pt = pts[i - 1] if self.closed or i > 0 else None
            next_pt = pts[(i + 1) % n] if self.closed or i + 1 < n else None

            if prev_pt is None:
                prev_h = next_h = _heading(cur, next_pt)
            elif next_pt is None:
                prev_h = next_h = _heading(prev_pt, cur)
            else:
                prev_h = _heading(prev_pt, cur)
                next_h = _heading(cur, next_pt)

            half = _wrap(next_h - prev_h) / 2
            bisector = prev_h + half
            # A mitre longer than this means a near-reversal; clamping keeps the
            # offset finite rather than shooting the vertex to infinity.
            scale = min(1.0 / max(math.cos(half), 0.2), 5.0)
            d = distance_m * scale
            moved.append(
                (
                    cur[0] - math.sin(bisector) * d,
                    cur[1] + math.cos(bisector) * d,
                )
            )
        return Route(moved, closed=self.closed)


    def offset_by_leg(self, distances: Sequence[float], *, taper_m: float = 8.0) -> Route:
        """`offset`, with one distance per LEG rather than one for the route.

        Each leg stays parallel to itself at its own distance; the vertex
        between two legs is where their offset lines cross. Where that
        crossing is not a corner -- two legs nearly in line, with different
        distances -- there is no crossing to speak of, so the vertex becomes
        a short taper: the first leg ends at its distance `taper_m` short
        of the vertex and the next begins at its own `taper_m` past it.

        With every distance equal this is `offset` exactly. It exists for a
        lane whose inset from the centreline changes street by street: the
        carriageway centre on a one-lane oneway, half a lane right of the
        divider on a two-way street.
        """
        pts = self.points
        n = len(pts)
        legs = n if self.closed else n - 1
        if len(distances) != legs:
            raise ValueError(f"{len(distances)} distances for {legs} legs")
        if all(d == distances[0] for d in distances):
            return self.offset(distances[0])

        def leg(k: int) -> tuple[float, float, float]:
            a, b = pts[k % n], pts[(k + 1) % n]
            length = math.dist(a, b)
            return ((b[0] - a[0]) / length, (b[1] - a[1]) / length, length)

        moved: list[Point] = []
        for i, cur in enumerate(pts):
            has_prev = self.closed or i > 0
            has_next = self.closed or i + 1 < n
            if not has_prev or not has_next:
                ux, uy, _ = leg(0 if not has_prev else legs - 1)
                d = distances[0 if not has_prev else -1]
                moved.append((cur[0] - uy * d, cur[1] + ux * d))
                continue
            k_in, k_out = (i - 1) % legs, i % legs
            a, b = distances[k_in], distances[k_out]
            u1x, u1y, len_in = leg(k_in)
            u2x, u2y, len_out = leg(k_out)
            cross = u1x * u2y - u1y * u2x
            if a == b or abs(cross) >= _TAPER_SIN:
                if a == b:
                    # The bisector mitre `offset` uses, so a route offset
                    # uniformly through here is bit-identical to `offset`.
                    h_in, h_out = math.atan2(u1y, u1x), math.atan2(u2y, u2x)
                    half = _wrap(h_out - h_in) / 2
                    bis = h_in + half
                    d = a * min(1.0 / max(math.cos(half), 0.2), 5.0)
                    moved.append((cur[0] - math.sin(bis) * d, cur[1] + math.cos(bis) * d))
                    continue
                # Crossing of the two offset lines: P = cur + n1*a + u1*t lies
                # on line 2 when (n1*a - n2*b + u1*t) x u2 = 0.
                wx = -u1y * a + u2y * b
                wy = u1x * a - u2x * b
                t = -(wx * u2y - wy * u2x) / cross
                moved.append((cur[0] - u1y * a + u1x * t, cur[1] + u1x * a + u1y * t))
                continue
            taper = min(taper_m, len_in / 2, len_out / 2)
            moved.append((cur[0] - u1x * taper - u1y * a, cur[1] - u1y * taper + u1x * a))
            moved.append((cur[0] + u2x * taper - u2y * b, cur[1] + u2y * taper + u2x * b))
        return Route(moved, closed=self.closed)

    def signed_gap(self, from_s: float, to_s: float) -> float:
        """Along-route distance from one arc length to another, taking the short way.

        On a closed circuit the raw difference is ambiguous: a car ten metres
        behind and one almost a full lap ahead have the same modular position.
        Folding into (-L/2, L/2] resolves it the way a driver would.
        """
        if not self.closed:
            return to_s - from_s
        loop = self.length_m
        gap = (to_s - from_s) % loop
        return gap - loop if gap > loop / 2 else gap

    def peak_curvature(
        self,
        s: float,
        *,
        distance_m: float,
        window_m: float = 4.0,
        step_m: float = 1.0,
    ) -> float:
        """Sharpest curvature (1/m) over the next `distance_m` of route.

        Peak rather than local, and forward-looking, because both the planner and
        the traffic agents use it to decide how fast they may go: braking has to
        begin before the corner, not in it.

        Curvature comes from the circle through three sampled points rather than
        from a heading difference. Heading on a polyline is piecewise constant,
        so any windowed heading difference quantises to a whole number of vertex
        jumps and reads high by up to one jump — which would make the car crawl
        through bends that are actually gentle. Sampled positions lie on the
        polyline itself, so the circle through them recovers the intended radius
        regardless of how the arc was tessellated.
        """
        half = window_m / 2
        n = max(1, int(distance_m / step_m))
        worst = 0.0
        for i in range(n + 1):
            at = s + i * step_m
            worst = max(
                worst,
                _menger_curvature(
                    self.point_at(at - half), self.point_at(at), self.point_at(at + half)
                ),
            )
        return worst

    def curve_speed_ahead(
        self,
        s: float,
        *,
        look_m: float,
        lateral_mps2: float,
        decel_mps2: float,
        lead_m: float = 0.0,
        window_m: float = 4.0,
        step_m: float = 1.0,
    ) -> float:
        """The fastest the car may be doing at `s` and still take every bend
        within `look_m` at `lateral_mps2`, braking at `decel_mps2`: the minimum
        of sqrt(lateral / k + 2 * decel * d) over the samples ahead, curvature
        measured as in `peak_curvature`. inf when nothing ahead bends.

        `lead_m` takes that much off every braking distance, for a controller
        that reaches a falling target only after a lag."""
        half = window_m / 2
        best = math.inf
        for i in range(int(look_m / step_m) + 1):
            d = i * step_m
            at = s + d
            k = _menger_curvature(
                self.point_at(at - half), self.point_at(at), self.point_at(at + half)
            )
            if k > 1e-6:
                best = min(best, math.sqrt(lateral_mps2 / k + 2 * decel_mps2 * max(0.0, d - lead_m)))
        return best

    def fillet(self, radius_m: float, *, segments: int = 8) -> Route:
        """Round every corner with a circular arc of at most `radius_m`.

        A polyline turned straight through a right angle is untrackable: no
        steering law can follow an instantaneous heading change, and a vehicle
        asked to try will overshoot by metres. Rounding the corners bounds the
        curvature, which bounds both the cornering speed and the tracking error.

        The arc is trimmed back to half the shorter adjoining leg so that
        neighbouring fillets on a short block cannot overlap.
        """
        pts = self.points
        n = len(pts)
        if n < 3:
            return Route(list(pts), closed=self.closed)

        out: list[Point] = []
        for i, cur in enumerate(pts):
            prev_pt = pts[i - 1] if self.closed or i > 0 else None
            next_pt = pts[(i + 1) % n] if self.closed or i + 1 < n else None
            if prev_pt is None or next_pt is None:
                out.append(cur)
                continue

            h_in = _heading(prev_pt, cur)
            h_out = _heading(cur, next_pt)
            turn = _wrap(h_out - h_in)
            if abs(turn) < 1e-6:
                out.append(cur)
                continue

            # Tangent length for the requested radius, capped by the legs.
            trim = radius_m * abs(math.tan(turn / 2))
            trim = min(trim, math.dist(prev_pt, cur) / 2, math.dist(cur, next_pt) / 2)
            if trim < 1e-9:
                out.append(cur)
                continue
            radius = trim / abs(math.tan(turn / 2))

            start = (cur[0] - math.cos(h_in) * trim, cur[1] - math.sin(h_in) * trim)
            # The centre sits perpendicular to the incoming leg, on the inside of
            # the turn: left of travel for a left turn, right for a right turn.
            side = 1.0 if turn > 0 else -1.0
            cx = start[0] - math.sin(h_in) * radius * side
            cy = start[1] + math.cos(h_in) * radius * side
            begin = math.atan2(start[1] - cy, start[0] - cx)
            for k in range(segments + 1):
                a = begin + turn * (k / segments)
                out.append((cx + math.cos(a) * radius, cy + math.sin(a) * radius))

        return Route(out, closed=self.closed)


#: How long a lap really takes, as a model fitted to measured laps: free-flow
#: time at the posted limits times `ETA_FREE_FLOW_FACTOR` (cornering and
#: pulling away), plus a fixed cost per signal and per stop sign ahead.
#: Least-squares fit on one seed-1 lap of every grid scenario and Nob Hill,
#: 2026-10-11; residuals in `tests/test_trip.py`. Traffic is NOT in the model
#: and is the error left: grid-loop and grid-merge are the same block with
#: the same stops, 56 s and 83 s, because one has 3 cars and the other 6.
#: Correcting live from the pace driven so far was measured too and did no
#: better (it reads the pull-away from standstill as the trip's pace).
ETA_FREE_FLOW_FACTOR = 1.16
ETA_SIGNAL_S = 7.8
ETA_STOP_SIGN_S = 12.2


def estimate_travel_s(
    route: "Route",
    s_from: float,
    distance_m: float,
    fallback_mps: float,
    cap_mps: float = math.inf,
    control_points: Sequence["ControlPoint"] = (),
    margin_mps: float = 0.0,
) -> float:
    """Expected seconds to drive `distance_m` from `s_from`.

    Free-flow at each segment's limit (the scene-wide `fallback_mps` where
    unknown) plus `margin_mps`, capped, scaled by `ETA_FREE_FLOW_FACTOR`, plus the measured
    cost of each signal and stop sign in the span. The one estimate the HUD's
    ETA and the catalog's durations both use.
    """
    speed = lambda limit: max(min((limit or fallback_mps) + margin_mps, cap_mps), 0.1)  # noqa: E731
    total = route.travel_time_s(s_from, distance_m, speed) * ETA_FREE_FLOW_FACTOR
    length = route.length_m
    for cp in control_points:
        ahead = (cp.s - s_from) % length if route.closed else cp.s - s_from
        if 0.0 <= ahead < distance_m:
            total += ETA_SIGNAL_S if cp.kind == "signal" else ETA_STOP_SIGN_S if cp.kind == "stop_sign" else 0.0
    return total


#: Below this |sin(turn)| two legs are "in line" for `Route.offset_by_leg`:
#: their offset lines barely cross, so a change of distance is tapered
#: instead of mitred. sin(20 deg).
_TAPER_SIN = math.sin(math.radians(20.0))

#: The id of the ego's own lane in every `LaneSet` this codebase builds. The
#: set is anchored on it -- neighbours are named by which side of it they are
#: on, not by a position in the carriageway, because the ego has no honest
#: position in the carriageway to count from (see `Lane.offset_m`).
EGO_LANE_ID = "lane_ego"


@dataclass(frozen=True, slots=True)
class Lane:
    """One lane of travel, as a `Route` the tracker can follow directly."""

    id: str
    #: This lane's signed lateral offset from the EGO's route, positive to the
    #: left of travel. Replaces an `index_from_right` that claimed lane 0 was
    #: the kerbside lane: measured false on both shipped scenes, where the ego
    #: sits in the leftmost forward lane wherever two run its way. A true index
    #: is not recoverable either -- `EGO_LANE_INSET` is a fixed half-lane inset
    #: from a centreline that means the divider on a two-way road and the
    #: carriageway centre on a oneway, so it does not land on a lane centre at
    #: all there (measured: off by up to 2.15 m on 40/339 Nob Hill segments).
    offset_m: float
    route: Route
    left_id: str | None
    right_id: str | None


@dataclass(frozen=True, slots=True)
class LaneSet:
    """The ego's lane and its neighbours, plus where a change to each is legal.

    `lanes` is what was geometrically constructed; a neighbour exists in it
    whether or not the car may ever enter it. Four per-segment tables, all
    indexed the same way `Route.segment_limits` is, answer the questions that
    were previously conflated into one lane count:

    `count_along` -- how many lanes run the ego's way -- is what the wire
    reports, and nothing else. `legal_along` -- which directions a change is
    legal in -- is the only one the planner may act on. A count of 2 says
    another lane exists somewhere on the carriageway; it does not say the ego
    is not already in it, and on both shipped scenes it is
    (`docs/superpowers/plans/2026-08-16-cycle3-phase2-revision.md`). Reading the
    count as permission is what built lane 1 across a double yellow line.

    `road_along` and `ego_offset_along` carry the two inputs the carriageway
    model is built from, so a caller that has to place the ego WITHIN the
    carriageway -- the wire's `lane_index` and its markings -- reads the same
    numbers `legal_along` was decided from instead of a second, disagreeing
    derivation of them. They are kept rather than recomputed because there is
    no way to recover them from a finished `LaneSet`: `derive_lanes` matches
    each segment to its nearest centreline once, and repeating that search is
    both the expensive half of a scene build and a chance to match a different
    road.
    """

    lanes: tuple[Lane, ...]
    count_along: tuple[int, ...]
    #: Which directions (+1 left, -1 right) a change is legal in, per segment.
    #: Defaults to empty -- refuse everything -- so a `LaneSet` assembled
    #: without one cannot silently authorise a manoeuvre.
    legal_along: tuple[tuple[int, ...], ...] = ()
    #: The `Road` governing each segment: the same nearest-centreline match
    #: `count_along` is read off, kept whole so a caller can ask for
    #: `lanes_backward` or `center_marking` without a parallel copy of either.
    road_along: tuple[Road, ...] = ()
    #: The EGO ROUTE's own signed offset from that road's centreline, positive
    #: to the LEFT of travel. Not the car's offset from the route -- that is
    #: `Route.lateral_offset`, measured per frame, and the two add.
    ego_offset_along: tuple[float, ...] = ()

    @property
    def ego(self) -> Lane:
        """The ego's own lane. Every `LaneSet` has one; `derive_lanes` builds it.

        Raises rather than falling back to `lanes[0]`, on the same
        refuse-by-default principle `legal_along`'s empty default follows.
        `lanes[0]` is `lane_right` in `derive_lanes` order -- a route one lane
        width off the one the car is actually tracking -- and every per-station
        answer here (`_segment_at`, and therefore `count_at`, `legal_at`,
        `road_at`, `ego_offset_at`) plus `neighbour` keys off this, so a
        silent fallback keys all of them to the wrong lane. No live path
        reaches it; that is the point of failing loudly if one ever does.
        """
        ego = self.by_id(EGO_LANE_ID)
        if ego is None:
            raise ValueError(f"LaneSet has no ego lane ({EGO_LANE_ID!r})")
        return ego

    def by_id(self, lane_id: str) -> Lane | None:
        return next((l for l in self.lanes if l.id == lane_id), None)

    def neighbour(self, direction: int) -> Lane | None:
        """The lane one step `direction` (+1 left, -1 right) of the ego's."""
        ego = self.ego
        return self.by_id((ego.left_id if direction > 0 else ego.right_id) or "")

    def _segment_at(self, s: float) -> int:
        route = self.ego.route
        return bisect_right(route._cum, route.normalise(s)) - 1

    def count_at(self, s: float) -> int:
        if not self.count_along:
            return 1
        i = self._segment_at(s)
        return self.count_along[min(max(i, 0), len(self.count_along) - 1)]

    def legal_at(self, s: float) -> tuple[int, ...]:
        if not self.legal_along:
            return ()
        i = self._segment_at(s)
        return self.legal_along[min(max(i, 0), len(self.legal_along) - 1)]

    def road_at(self, s: float) -> Road | None:
        """The road governing arc length `s`.

        `None` only when NOTHING on the route matched a road, which is what
        leaves `road_along` empty. A single unmatched segment does not reach
        here: `_governing_roads_from` fills those forward from their
        predecessor (leading ones from the first real match), so an unmatched
        stretch silently reports a neighbour's road rather than nothing at all.
        Neither shipped scene has one -- every segment of both matches.
        """
        if not self.road_along:
            return None
        i = self._segment_at(s)
        return self.road_along[min(max(i, 0), len(self.road_along) - 1)]

    def ego_offset_at(self, s: float) -> float:
        """The ego route's own offset from that road's centreline, + = LEFT.

        Zero only when NOTHING matched, which reads as "on the centreline" --
        the same answer a caller would have to invent, and the one that leaves
        a single-lane carriageway reporting its only lane. Per-segment gaps are
        filled forward instead (`_fill_forward`), and a LEADING gap is filled
        BACKWARD from the first real offset, so an unmatched stretch inherits a
        neighbouring segment's offset rather than zero. Neither shipped scene
        has one.
        """
        if not self.ego_offset_along:
            return 0.0
        i = self._segment_at(s)
        return self.ego_offset_along[min(max(i, 0), len(self.ego_offset_along) - 1)]

    def may_change_at(self, s: float, direction: int) -> bool:
        return direction in self.legal_at(s)

    def legal_for(self, s: float, direction: int, horizon_m: float) -> float:
        """How far past `s` the lane one step `direction` over keeps existing.

        0 when it does not exist at `s` at all, and `horizon_m` when it runs at
        least that far. What a car IN that lane needs in order to stop before
        the kerb rather than discover the lane has ended by standing on the
        pavement: `may_change_at` answers "here", never "for how much longer".
        """
        if not self.may_change_at(s, direction):
            return 0.0
        route = self.ego.route
        cum = route._cum
        segments = len(cum) - 1
        start = route.normalise(s)
        k = min(max(bisect_right(cum, start) - 1, 0), segments - 1)
        dist = cum[k + 1] - start
        while dist < horizon_m:
            k += 1
            if k >= segments:
                if not route.closed:
                    return horizon_m
                k = 0
            if direction not in self.legal_along[min(k, len(self.legal_along) - 1)]:
                return dist
            dist += cum[k + 1] - cum[k]
        return horizon_m


def _menger_curvature(a: Point, b: Point, c: Point) -> float:
    """Reciprocal radius of the circle through three points; 0 if collinear."""
    ab = math.dist(a, b)
    bc = math.dist(b, c)
    ca = math.dist(c, a)
    if ab == 0 or bc == 0 or ca == 0:
        return 0.0
    # Twice the signed triangle area, via the cross product.
    twice_area = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return 2 * twice_area / (ab * bc * ca)


def _heading(a: Point, b: Point) -> float:
    return math.atan2(b[1] - a[1], b[0] - a[0])


def _wrap(a: float) -> float:
    return math.remainder(a, math.tau)


#: Queued behind on the same approach: within this heading cosine (about 26
#: degrees, a queue on a bend) and this far off the front car's centreline
#: (half a 4 m lane less a car's half-width of slack). Shared by traffic
#: (`sim/agents.py`) and the ego planner (`plan/behavior.py`), so the two never
#: disagree on who can go. World-side, so the world does not import the planner.
QUEUE_COS = 0.9
QUEUE_LATERAL_M = 2.0
#: Room a car needs past a junction box beyond its own length: a 2 m stopping
#: margin to whatever it ends up behind.
EXIT_MARGIN_M = 2.0
#: Queue depth and at-rest speed: the same values as the planner's `WAIT_MAX_M`
#: and `MOVING_MPS`.
QUEUE_MAX_M = 22.0
REST_MPS = 0.5


def queued_behind(ref: tuple[float, float, float], other: tuple[float, float, float]) -> bool:
    """Whether `other` (x, y, heading) is queued behind `ref` on `ref`'s own
    approach: behind it, within `QUEUE_MAX_M`, facing the same way, in its lane.
    Such a vehicle cannot go first at a junction, so it is nobody's rival."""
    x, y, h = ref
    dx, dy = other[0] - x, other[1] - y
    back = -(dx * math.cos(h) + dy * math.sin(h))
    cross = -dx * math.sin(h) + dy * math.cos(h)
    return (
        0.0 < back <= QUEUE_MAX_M
        and math.cos(other[2] - h) > QUEUE_COS
        and abs(cross) < QUEUE_LATERAL_M
    )


def exit_blocked(
    route: Route, s_from: float, s_to: float, others: Iterable[tuple[float, float, float]]
) -> bool:
    """Whether anything (x, y, speed) at rest -- slower than `REST_MPS` --
    sits on `route` between `s_from` and `s_to`, within `QUEUE_LATERAL_M` of
    it. Measured forward from `s_from`, so a closed route's seam is no edge."""
    span = s_to - s_from
    ox, oy = route.point_at(s_from)
    for x, y, speed in others:
        if speed >= REST_MPS or math.hypot(x - ox, y - oy) > span + 10.0:
            continue
        s = route.project((x, y))
        if 0.0 <= route.signed_gap(s_from, s) <= span and abs(route.lateral_offset((x, y), s)) < QUEUE_LATERAL_M:
            return True
    return False
