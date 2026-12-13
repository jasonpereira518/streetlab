"""Threat assessment: when the ego must react to something other than a lead.

`CenterlineFollower` reacts longitudinally to the nearest in-lane lead and to
nothing else: a pedestrian a metre off its flank reads `lane_offset = +/-1` and
is ignored, as is a car about to cut in. This module is the missing trigger.

The contract that keeps it safe: a `Reaction` can only LOWER the speed ceiling.
It never raises a target, never touches the lead-following law, and never
overrides the junction FSM -- `control.py` folds `reaction.speed_ceiling_mps`
into `min(...)` beside the FSM's own ceiling. A phantom reaction costs speed;
it can never cause a collision the planner would not have had.

Everything here is geometry over detections. `strip_window` and
`conflict_time` are pure functions with no state, testable without a
simulation; the stateful rules (`aeb`, `yield_to_entry`) are built on them.

All gaps are BUMPER TO BUMPER. `sim/events.py`'s cut-in docstring computes its
3.0 s TTC centre to centre; the same cut-in reads ~2.2 s here at 11.18 m/s.
Both are right in their own convention -- do not mix them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence

from perception.service import MAX_RANGE_M
from plan.behavior import COMFORT_DECEL_MPS2, MOVING_MPS, stop_ceiling
from plan.ttc import HAZARD_TTC_S
from schema import Detection, Maneuver
from sim.route import Route
from sim.vehicle import BicycleModel, VehicleState

_EGO = BicycleModel()
EGO_LENGTH_M = _EGO.length_m
EGO_WIDTH_M = _EGO.width_m

#: Extra clearance either side of the ego's swept path, by class. Vulnerable
#: road users get a metre; everything else only has to not touch.
VULNERABLE_BUFFER_M = 1.0
DEFAULT_BUFFER_M = 0.3
_VULNERABLE = frozenset({"pedestrian", "cyclist"})

#: The tracker's speed law, restated here rather than imported:
#: `plan/control.py` imports this module, so importing its constants back would
#: be a cycle. `tests/test_hazard.py` fails if either copy drifts from
#: `control._SPEED_GAIN` / `control._MAX_DECEL_MPS2`, which is the only thing
#: that keeps `stopping_distance` honest.
SPEED_GAIN = 0.9
MAX_DECEL_MPS2 = 4.5
#: The speed below which the tracker is no longer saturated at the decel cap.
SATURATION_MPS = MAX_DECEL_MPS2 / SPEED_GAIN
#: Speed at which `CenterlineFollower`'s stop counts as stopped.
STOPPED_MPS = 0.3

_EPS = 1e-6


def stopping_distance(speed_mps: float) -> float:
    """Distance `CenterlineFollower` needs to stop from `speed_mps` at ceiling 0.

    NOT `v^2 / (2a)`. The tracker chases its ceiling with
    `accel = SPEED_GAIN * (target - speed)` clamped to `-MAX_DECEL_MPS2`, so it
    brakes at the cap only above `SATURATION_MPS` (5.0 m/s) and then tapers
    exponentially. Measured (`docs/measurements/2026-10-03-cycle6-stopping-table.md`):
    1.59x the textbook figure at 6 m/s, 16.2 m rather than 13.9 m from the Nob
    Hill limit. This closed form is within +1.4 % of every measured row and
    never under it.
    """
    v = max(speed_mps, 0.0)
    if v <= SATURATION_MPS:
        return max(v - STOPPED_MPS, 0.0) / SPEED_GAIN
    return (v * v - SATURATION_MPS**2) / (2.0 * MAX_DECEL_MPS2) + (
        SATURATION_MPS - STOPPED_MPS
    ) / SPEED_GAIN


def _braking(v0: float, v1: float) -> tuple[float, float]:
    """(distance, time) for the tracker to brake from `v0` down to `v1` at ceiling 0.

    The same two regimes as `stopping_distance`: the decel cap above
    `SATURATION_MPS`, then `v(t) = v_s * exp(-SPEED_GAIN * t)`. `v1` is floored
    at `STOPPED_MPS` -- the decay never reaches zero, and the tracker counts a
    stop at 0.3 m/s.
    """
    v1 = max(v1, STOPPED_MPS)
    if v0 <= v1:
        return 0.0, 0.0
    dist = time = 0.0
    v = v0
    if v > SATURATION_MPS:
        v_a = max(v1, SATURATION_MPS)
        time += (v - v_a) / MAX_DECEL_MPS2
        dist += (v * v - v_a * v_a) / (2.0 * MAX_DECEL_MPS2)
        v = v_a
    if v > v1:
        time += math.log(v / v1) / SPEED_GAIN
        dist += (v - v1) / SPEED_GAIN
    return dist, time


def approach_distance(ego_speed_mps: float, object_speed_mps: float) -> float:
    """Gap the ego closes while braking at ceiling 0 until it matches the object.

    `object_speed_mps` is the object's signed speed along the route and is
    taken as constant: stationary is 0, a car ahead is positive, an oncoming
    one negative. It is `stopping_distance` for a stationary object. The
    difference matters: a car cutting in at half the ego's speed keeps moving,
    so the ego only has to shed the speed difference, not stop -- treating it
    as stationary calls an avoidable cut-in unavoidable.
    """
    dist, time = _braking(ego_speed_mps, object_speed_mps)
    return max(dist - object_speed_mps * time, 0.0)


def strip_buffer_m(cls: str) -> float:
    return VULNERABLE_BUFFER_M if cls in _VULNERABLE else DEFAULT_BUFFER_M


@dataclass(frozen=True, slots=True)
class StripWindow:
    """When one detection occupies the ego's swept path, and when the ego passes it.

    All times are seconds from now. `t_in <= 0` means it is already inside the
    strip. `t_arrive` is when the ego's front reaches the detection's rear
    edge; `t_clear` is when the ego's rear has passed its front edge. Both are
    `inf` when the ego is not closing on it.
    """

    detection_id: str
    cls: str
    t_in: float
    t_out: float
    t_arrive: float
    t_clear: float
    #: Ego front to the detection's near edge, along the route. Negative when
    #: they already overlap longitudinally.
    bumper_gap_m: float
    #: Route arc length of the detection's near edge now.
    near_edge_s: float
    #: Signed speed along / across the route at the detection's arc length.
    #: + along = same direction as the ego; + lateral = to the ego's left.
    along_speed_mps: float
    lateral_speed_mps: float
    #: Signed offset of its centre from the route, + = left, and the half-width
    #: of the strip it has to enter (ego half-width + buffer + its own extent).
    offset_m: float
    strip_half_m: float


#: A mover is judged where its path CROSSES the route, not where it is nearest
#: to it, once it is moving at least this fast (traffic, not a queue creeping
#: toward the same corner: at 1 m/s the ego braked from 10 m/s for slow cars
#: 29-37 m away in two hazard-free replays) and meets the route at least this
#: squarely (sine of the angle). Something travelling along the route --
#: a lead, an oncoming car -- is untouched: its nearest point is its station.
_CROSSING_MIN_MPS = 4.0
_CROSSING_MIN_SIN = 0.34
_CROSSING_MAX_ALIGN = 0.5
#: ...and only if it crosses within the conflict horizon: a slow car that will
#: meet the route round the next corner in 7 s is not something to yield to now
#: (measured: the ego braked from 10 m/s for one 36 m away in a hazard-free
#: `grid-merge` replay).
_CROSSING_HORIZON_S = HAZARD_TTC_S


def _crossing_station(
    det: Detection, route: Route, ego_s: float, ego_heading: float
) -> tuple[float, float] | None:
    """`(station, along)` of where `det`'s straight-line path crosses `route`.

    `station` is the route arc length at the crossing; `along` is how far the
    detection is now from that station, along the route's tangent there. `None`
    when it is slow, travelling along the route, or never crosses it in
    `_CROSSING_HORIZON_S` -- the caller then uses the nearest point.

    Why: the nearest point of a route that TURNS is on the leg the mover will
    run parallel to. A red-light runner crossing a junction the ego turns through
    was seen at a constant 3.8 m off a leg it never entered, `t_in` 108 s, while
    the ego drove into it; judged at the station where their paths really meet
    it is a 2 s conflict.
    """
    vx, vy = det.velocity
    speed = math.hypot(vx, vy)
    if speed < _CROSSING_MIN_MPS:
        return None
    # Cross traffic only: not travelling the way the ego is facing. A car going
    # round the same corner extrapolates in a straight line across the curve and
    # "crosses" the route it is following (measured: 27 aeb activations in one
    # hazard-free `grid-merge` replay).
    if abs(math.cos(math.atan2(vy, vx) - ego_heading)) > _CROSSING_MAX_ALIGN:
        return None
    px, py = det.pose.x, det.pose.y
    reach = _CROSSING_HORIZON_S
    hit = route.first_crossing(
        (px, py), (px + vx * reach, py + vy * reach), ego_s, MAX_RANGE_M + EGO_LENGTH_M
    )
    if hit is None:
        return None
    s_c, _u = hit
    h = route.heading_at(s_c)
    if abs(-vx * math.sin(h) + vy * math.cos(h)) / speed < _CROSSING_MIN_SIN:
        return None
    cx, cy = route.point_at(s_c)
    return s_c, (px - cx) * math.cos(h) + (py - cy) * math.sin(h)


#: Opposing: more than 120 degrees off the ego's heading.
_OPPOSING_COS = -0.5
_APPROACH_STEP_S = 0.25


def _closest_approach_station(
    det: Detection, route: Route, ego_heading: float, centre_m: float = 0.0
) -> tuple[float, float] | None:
    """For a mover coming the other way, `(s, offset)`: the route arc length
    where its straight-line path over `_CROSSING_HORIZON_S` comes closest to
    the strip's centre line, and how far off it is there; None for anything
    else.

    Why: projected to its NEAREST route point, a car driving straight past on
    the far side of a right turn lands on the curve, where the route's tangent
    is turned toward it; in that frame it seemed to move sideways into the
    strip and AEB fired with nothing in the path. Where its path runs closest
    to the route, the tangent is the one it actually passes along. And a path
    whose closest point stays outside the strip never enters it, whatever a
    turned tangent makes of its velocity (dense grid-loop, 2026-12-09).
    """
    # ponytail: straight-line extrapolation; a mover turning across the path is
    # the crossing-station path's job (`_crossing_station`).
    vx, vy = det.velocity
    speed = math.hypot(vx, vy)
    if speed < MOVING_MPS or math.cos(math.atan2(vy, vx) - ego_heading) > _OPPOSING_COS:
        return None
    best_s, best_off = None, math.inf
    for i in range(int(_CROSSING_HORIZON_S / _APPROACH_STEP_S) + 1):
        t = i * _APPROACH_STEP_S
        p = (det.pose.x + vx * t, det.pose.y + vy * t)
        s = route.project(p)
        off = abs(route.lateral_offset(p, s) - centre_m)
        if off < best_off:
            best_s, best_off = s, off
    return best_s, best_off


def strip_window(
    det: Detection,
    ego: VehicleState,
    route: Route,
    ego_s: float,
    centre_m: float = 0.0,
    braking_mps2: float = 0.0,
) -> StripWindow | None:
    """The detection's window in the ego's path, or None if it never matters.

    None for anything not ahead of the ego, beyond sensor range, or whose path
    never enters the strip (or already left it). A detection ahead that is
    simply not closing still gets a window -- `conflict_time` decides whether
    the two windows meet.

    Offset and sideways speed are taken at the detection's OWN arc length:
    that is where it will cross, and on a bend the ego's tangent is the wrong
    axis. A detection on a different route is projected onto this one.

    `centre_m` is the signed offset from `route` of the line the strip is
    centred on: where the ego actually is or is heading, not where its route
    is. It is 0 for a car holding the route, but a car changing lanes is
    steering away from what is in its old lane, and a strip left on the old
    lane would brake for the very thing the manoeuvre is avoiding.
    `offset_m` on the result is relative to this centre.

    `braking_mps2` is how hard the detection is slowing (`ThreatAssessor`
    estimates it): one braking and still outside the strip, that ordinary
    braking (`BRAKING_STOP_MPS2`) stops short of it, has no window.
    """
    ds = route.project((det.pose.x, det.pose.y))
    along_off = 0.0
    crossing = _crossing_station(det, route, ego_s, ego.heading)
    closest = None
    if crossing is not None:
        ds, along_off = crossing
    else:
        closest = _closest_approach_station(det, route, ego.heading, centre_m)
        if closest is not None:
            ds = closest[0]
    centre_gap = route.signed_gap(ego_s, ds) + along_off
    if centre_gap <= 0.0:
        return None
    if math.hypot(det.pose.x - ego.x, det.pose.y - ego.y) > MAX_RANGE_M:
        return None

    h = route.heading_at(ds)
    tx, ty = math.cos(h), math.sin(h)
    nx, ny = -ty, tx  # left normal
    along_speed = det.velocity[0] * tx + det.velocity[1] * ty
    lateral_speed = det.velocity[0] * nx + det.velocity[1] * ny
    offset = route.lateral_offset((det.pose.x, det.pose.y), ds) - centre_m

    # Its extent in the route's frame: the footprint of a rotated rectangle.
    rel = det.pose.heading - h
    c, s_ = abs(math.cos(rel)), abs(math.sin(rel))
    half_along = c * det.size.length / 2 + s_ * det.size.width / 2
    half_lat = s_ * det.size.length / 2 + c * det.size.width / 2

    strip_half = EGO_WIDTH_M / 2 + strip_buffer_m(det.cls) + half_lat
    if closest is not None and closest[1] >= strip_half:
        return None  # oncoming, and its path never comes within the strip
    t_in, t_out = _interval_inside(offset, lateral_speed, strip_half)
    if t_out < 0.0:
        return None  # already crossed, or never crosses
    if (
        t_in > 0.0
        and det.cls in BRAKING_CLASSES
        and braking_mps2 >= BRAKING_MIN_MPS2
        and det.speed_mps**2 / (2.0 * BRAKING_STOP_MPS2) + BRAKING_SLACK_M < det.speed_mps * t_in
    ):
        # Braking to stop short of the path: a car slowing for its red while
        # the ego turns across its street on the green (dense grid loop).
        return None

    bumper_gap = centre_gap - half_along - EGO_LENGTH_M / 2
    closing = ego.speed_mps - along_speed
    if closing > _EPS:
        t_arrive = max(bumper_gap, 0.0) / closing
        t_clear = (bumper_gap + 2.0 * half_along + EGO_LENGTH_M) / closing
    else:
        t_arrive = t_clear = math.inf

    return StripWindow(
        detection_id=det.id,
        cls=det.cls,
        t_in=t_in,
        t_out=t_out,
        t_arrive=t_arrive,
        t_clear=max(t_clear, 0.0) if math.isfinite(t_clear) else t_clear,
        bumper_gap_m=bumper_gap,
        near_edge_s=ds + along_off - half_along,
        along_speed_mps=along_speed,
        lateral_speed_mps=lateral_speed,
        offset_m=offset,
        strip_half_m=strip_half,
    )


#: Braking-aware windows (`strip_window`): slowing at least this hard counts
#: as braking, smoothed over this long, and a stop at this rate must fall this
#: far short of the strip. Judged at ordinary braking, not the rate it shows:
#: IDM eases off near its line (0.6 m/s^2 for a tick), and judged on that a
#: truck stopping for its red flickered back into the path and AEB fired
#: twelve times (dense boulevard, seed 7).
BRAKING_MIN_MPS2 = 0.5
BRAKING_TAU_S = 1.0
BRAKING_STOP_MPS2 = 2.0
BRAKING_SLACK_M = 1.0
#: Vehicles only: the case is a car stopping at its line (final review,
#: 2026-12-12). Judging the stop at the rate shown instead brought back a
#: truck AEB on dense boulevard seed 7 when the truck eased off near its line.
BRAKING_CLASSES = frozenset({"car", "truck", "bus", "motorcycle"})


def _interval_inside(offset: float, speed: float, half: float) -> tuple[float, float]:
    """Times `[t_in, t_out]` during which `|offset + speed*t| < half`.

    `t_in` may be negative (already inside). `t_out < 0` means the interval is
    entirely in the past, or empty: the caller treats both as "no window".
    """
    if abs(speed) < _EPS:
        return (-math.inf, math.inf) if abs(offset) < half else (math.inf, -math.inf)
    t1 = (-half - offset) / speed
    t2 = (half - offset) / speed
    return (min(t1, t2), max(t1, t2))


def conflict_time(w: StripWindow, horizon_s: float = HAZARD_TTC_S) -> float | None:
    """When the detection and the ego first share the path, if within `horizon_s`.

    A conflict is the detection's strip interval overlapping the interval the
    ego spends passing it, with the overlap starting inside the horizon. A
    pedestrian standing still at the kerb has no sideways speed, never enters
    the strip, and never conflicts -- deliberate; slowing for people who might
    step out is speculative yielding, a different behaviour.
    """
    start = max(w.t_in, w.t_arrive, 0.0)
    end = min(w.t_out, w.t_clear)
    if start < end and start <= horizon_s:
        return start
    return None


def windows(
    detections: Sequence[Detection],
    ego: VehicleState,
    route: Route,
    ego_s: float,
    centre_m: float = 0.0,
    braking: Mapping[str, float] | None = None,
) -> list[StripWindow]:
    """Strip windows for every detection that has one, computed once per tick."""
    out = []
    for d in detections:
        w = strip_window(d, ego, route, ego_s, centre_m, (braking or {}).get(d.id, 0.0))
        if w is not None:
            out.append(w)
    return out


# --------------------------------------------------------------------------- #
# Reactions                                                                    #
# --------------------------------------------------------------------------- #

#: `aeb` fires when stopping needs at least this much deceleration, and stays
#: on until the demand has been under `AEB_RELEASE_MPS2` for `AEB_RELEASE_S`.
#: The gap between the two is the hysteresis that stops it flickering.
AEB_TRIGGER_MPS2 = 3.0
AEB_RELEASE_MPS2 = 1.0
AEB_RELEASE_S = 0.5
#: Clearance `aeb` tries to keep when it stops, bumper to bumper.
AEB_MARGIN_M = 2.0

#: `yield_to_entry` stays on this long after the conflict has gone, so one
#: noisy tick at the edge of the window cannot release and re-fire it.
YIELD_RELEASE_S = 0.3
#: Clearance `yield_to_entry` keeps short of where the detection will be, as
#: `AEB_MARGIN_M` does. With none the ego stopped with its nose on a red-light
#: runner's path, and the runner crawled into it (grid at 0.45x, -0.54 m).
YIELD_MARGIN_M = 2.0

#: Speed ceiling meaning "no reaction".
_NO_CEILING = math.inf


@dataclass(frozen=True, slots=True)
class Reaction:
    """What the threat layer asks of the tracker this tick.

    Named `Reaction` because `perception/service.py` already defines `Threat`.
    `kind` is "none" until a rule fires; Phases 3 and 4 add `pull_over`,
    `give_space`, `oncoming_nudge` and `blockage`.
    """

    kind: str = "none"
    speed_ceiling_mps: float = _NO_CEILING
    source_id: str | None = None
    maneuver: Maneuver | None = None
    #: The strip window the reaction is to; `loop._trajectory` draws it.
    source_window: StripWindow | None = None


NO_REACTION = Reaction()


@dataclass(frozen=True, slots=True)
class RuleInput:
    """Everything a rule sees on one tick. Strip windows are computed once."""

    windows: Sequence[StripWindow]
    ego: VehicleState
    route: Route
    ego_s: float
    dt: float
    #: Every detection, for rules that look beyond the strip (behind, say).
    detections: Sequence[Detection] = ()


class Rule(Protocol):
    """One reaction. May keep state (thresholds, dwell timers); `reset` clears it."""

    def step(self, inp: RuleInput) -> Reaction | None: ...

    def reset(self) -> None: ...


def required_decel(window: StripWindow, ego_speed_mps: float) -> float:
    """Deceleration needed to stop short of the window's detection, m/s^2.

    `closing^2 / (2 * room)` with `room` the bumper-to-bumper gap less
    `AEB_MARGIN_M`. Infinite when there is no room, and also when the tracker
    could not stop in the room even at its cap: its stopping distance is longer
    than `v^2/2a` (see `stopping_distance`), so a gap that looks adequate on the
    textbook figure is not, and below ~8 m/s that is what decides.
    """
    closing = max(ego_speed_mps - window.along_speed_mps, 0.0)
    if closing <= _EPS:
        return 0.0
    room = window.bumper_gap_m - AEB_MARGIN_M
    if room <= 0.0 or approach_distance(ego_speed_mps, window.along_speed_mps) > room:
        return math.inf
    return closing * closing / (2.0 * room)


@dataclass(slots=True)
class AebRule:
    """Emergency braking: brake at the cap for anything the ego cannot stop for gently.

    Covers a detection in the strip now, or predicted to be in it when the ego
    arrives. Fires at `AEB_TRIGGER_MPS2`; once on, follows the same detection
    until the demand has stayed under `AEB_RELEASE_MPS2` for `AEB_RELEASE_S`, or
    until it leaves the strip (no window, or no conflict).
    """

    active_id: str | None = None
    quiet_s: float = 0.0

    def reset(self) -> None:
        self.active_id = None
        self.quiet_s = 0.0

    def step(self, inp: RuleInput) -> Reaction | None:
        demands = {}
        for w in inp.windows:
            if conflict_time(w) is not None:
                demands[w.detection_id] = (required_decel(w, inp.ego.speed_mps), w)

        if self.active_id is not None:
            held = demands.get(self.active_id)
            if held is None:
                self.reset()  # left the strip
            elif held[0] < AEB_RELEASE_MPS2:
                self.quiet_s += inp.dt
                if self.quiet_s >= AEB_RELEASE_S:
                    self.reset()
            else:
                self.quiet_s = 0.0

        worst_id, worst = None, None
        for det_id, (a_req, w) in demands.items():
            if a_req >= AEB_TRIGGER_MPS2 and (worst is None or a_req > worst[0]):
                worst_id, worst = det_id, (a_req, w)
        if worst is not None and (self.active_id is None or worst[0] > demands[self.active_id][0]):
            self.active_id, self.quiet_s = worst_id, 0.0

        if self.active_id is None:
            return None
        w = demands[self.active_id][1]
        return Reaction(
            kind="aeb",
            speed_ceiling_mps=0.0,
            source_id=self.active_id,
            maneuver="emergency_brake",
            source_window=w,
        )


@dataclass(slots=True)
class YieldToEntryRule:
    """Yield to something about to enter the ego's path.

    The predicted conflict point is a virtual stop line: the junction FSM's own
    ceiling (`stop_ceiling`, lag-aware) is applied toward it, with `maneuver="yield"`.
    Only detections currently OUTSIDE the strip qualify (`t_in > 0`): one
    already inside is a lead, and `_closest_lead`'s following law owns it --
    yielding to a slower car in the lane would stop the ego behind traffic it
    ought simply to follow. Releases once the conflict has gone.
    """

    active_id: str | None = None
    quiet_s: float = 0.0

    def reset(self) -> None:
        self.active_id = None
        self.quiet_s = 0.0

    def step(self, inp: RuleInput) -> Reaction | None:
        best: tuple[float, StripWindow] | None = None
        for w in inp.windows:
            t_c = conflict_time(w)
            if t_c is None and w.detection_id == self.active_id and 0.0 < w.t_in <= HAZARD_TTC_S:
                # Held while what it yields to is still coming: slowing for it
                # is what makes the ego stop "closing", which otherwise read as
                # the conflict gone, released the yield, and rolled the ego
                # into the path as it arrived.
                t_c = w.t_in
            if t_c is None or w.t_in <= 0.0:
                continue
            if best is None or t_c < best[0]:
                best = (t_c, w)

        if best is None:
            if self.active_id is None:
                return None
            self.quiet_s += inp.dt
            if self.quiet_s >= YIELD_RELEASE_S:
                self.reset()
                return None
            return None  # nothing to draw while it winds down

        t_c, w = best
        self.active_id, self.quiet_s = w.detection_id, 0.0
        # Where the detection's near edge will be when the ego arrives, less the
        # ego's own front: how far the ego may still travel.
        line_s = w.near_edge_s + w.along_speed_mps * t_c
        distance = line_s - inp.ego_s - EGO_LENGTH_M / 2 - YIELD_MARGIN_M
        return Reaction(
            kind="yield_to_entry",
            speed_ceiling_mps=stop_ceiling(max(distance, 0.0), inp.ego.speed_mps),
            source_id=w.detection_id,
            maneuver="yield",
            source_window=w,
        )


#: `pull_over` fires for an emergency vehicle this far behind, or nearer.
PULL_OVER_BEHIND_M = 45.0
#: Its lights must be in the ego's lane or the next one to count.
PULL_OVER_LATERAL_M = 5.4
#: Released once the vehicle is this far ahead (it has passed), once it has
#: gone unseen this long, or after this long held (it queued behind and is
#: not coming past: drive on rather than block it for ever).
PULL_OVER_PASSED_M = 30.0
PULL_OVER_LOST_S = 3.0
PULL_OVER_MAX_S = 60.0


@dataclass(slots=True)
class PullOverRule:
    """Slow to a stop for an emergency vehicle coming up behind.

    Tesla's FSD (Supervised) pulls over or yields for police, fire and
    ambulance. This stops in lane at comfort decel (`COMFORT_DECEL_MPS2`), the
    hazards come on at rest (the client's lamp latch), and it drives on once
    the vehicle has passed, been lost, or held it for `PULL_OVER_MAX_S`.
    `ponytail:` no move to the kerb (needs the cycle-6 edge-room geometry), so
    on a single-lane street the vehicle queues behind until the cap releases.
    Not "closing": through car-following an emergency vehicle settles at an
    ordinary gap and stops closing, and it still wants past. Only ground-truth
    perception marks `emergency`, so noisy-truth and ML runs never fire it.
    """

    active_id: str | None = None
    lost_s: float = 0.0
    held_s: float = 0.0

    def reset(self) -> None:
        self.active_id = None
        self.lost_s = 0.0
        self.held_s = 0.0

    def step(self, inp: RuleInput) -> Reaction | None:
        route, ego = inp.route, inp.ego
        ego_lat = route.lateral_offset((ego.x, ego.y), inp.ego_s)
        seen: dict[str, float] = {}
        for d in inp.detections:
            if not d.emergency:
                continue
            d_s = route.project((d.pose.x, d.pose.y))
            if math.cos(d.pose.heading - route.heading_at(d_s)) <= 0.0:
                continue  # coming the other way
            if abs(route.lateral_offset((d.pose.x, d.pose.y), d_s) - ego_lat) > PULL_OVER_LATERAL_M:
                continue
            seen[d.id] = route.signed_gap(inp.ego_s, d_s)

        if self.active_id is not None:
            gap = seen.get(self.active_id)
            self.held_s += inp.dt
            self.lost_s = 0.0 if gap is not None else self.lost_s + inp.dt
            if (gap is not None and gap >= PULL_OVER_PASSED_M) or self.lost_s >= PULL_OVER_LOST_S:
                self.reset()
                return None
            if self.held_s >= PULL_OVER_MAX_S:
                # Gave way long enough. Stay latched, so this vehicle cannot
                # stop the ego again, until it passes or is lost.
                return None
        else:
            behind = {k: g for k, g in seen.items() if -PULL_OVER_BEHIND_M <= g < 0.0}
            if not behind:
                return None
            self.active_id = max(behind, key=behind.get)  # the nearest
            self.lost_s = self.held_s = 0.0

        # A ceiling one comfort-decel step under the current speed, every tick:
        # the tracker's `SPEED_GAIN * (ceiling - v)` then brakes at
        # `COMFORT_DECEL_MPS2`, where a ceiling of 0 would saturate at 4.5.
        ceiling = max(0.0, ego.speed_mps - COMFORT_DECEL_MPS2 / SPEED_GAIN)
        return Reaction(
            kind="pull_over",
            speed_ceiling_mps=ceiling,
            source_id=self.active_id,
            maneuver="pull_over",
        )


#: Highest priority first. Combining takes the minimum ceiling regardless, but
#: the label, source and window come from the first rule that fired.
_DEFAULT_PRIORITY = ("aeb", "yield_to_entry", "pull_over")


@dataclass(slots=True)
class ThreatAssessor:
    """Runs every rule every tick and folds the answers into one `Reaction`.

    Owned by `CenterlineFollower` and reset with its `BehaviorFSM`. Can only
    lower the ceiling: the combined ceiling is the minimum over the rules that
    fired, and `inf` when none did.
    """

    rules: list[Rule] = field(
        default_factory=lambda: [AebRule(), YieldToEntryRule(), PullOverRule()]
    )
    #: Braking-aware windows need exact detection speeds (ground truth). A
    #: tracked speed over noisy positions reads braking that is not there:
    #: under noisy-truth a red-light runner lost its window to it and came
    #: 0.6-2.8 m closer on 4 of 8 seeds, and narrowing the estimate (vehicles
    #: only, mature tracks, a plausibility cap) did not fix it (final review,
    #: 2026-12-12). Off, the planner judges every mover at constant speed, as
    #: before the rule. ponytail: a proper tracker with an acceleration state
    #: would let noisy and ML perception use it too.
    trust_speed: bool = True
    #: Last speed, smoothed braking rate and samples seen per detection id.
    _speeds: dict[str, float] = field(default_factory=dict)
    _braking: dict[str, float] = field(default_factory=dict)
    _samples: dict[str, int] = field(default_factory=dict)

    def reset(self) -> None:
        for r in self.rules:
            r.reset()
        self._speeds.clear()
        self._braking.clear()
        self._samples.clear()

    def _track_braking(self, detections: Sequence[Detection], dt: float) -> None:
        """How hard each detection is slowing, from its speed tick to tick,
        smoothed over `BRAKING_TAU_S` -- a plain mean while the track is
        younger than that, so a car first seen already braking reads as
        braking at once (it came into range 0.6 s before AEB fired for it,
        dense grid loop, seed 1). ponytail: a first-order filter on
        reported speed; a noisy source reads a little braking that is not
        there, which only drops a window while the stop it implies is still
        short of the strip -- add a proper tracker if that ever bites."""
        speeds, braking, samples = {}, {}, {}
        for d in detections:
            prev = self._speeds.get(d.id)
            b = self._braking.get(d.id, 0.0)
            n = self._samples.get(d.id, 0)
            if prev is not None and dt > 0.0:
                n += 1
                b += ((prev - d.speed_mps) / dt - b) * max(dt / BRAKING_TAU_S, 1.0 / n)
            speeds[d.id], braking[d.id], samples[d.id] = d.speed_mps, b, n
        self._speeds, self._braking, self._samples = speeds, braking, samples

    def assess(
        self,
        detections: Sequence[Detection],
        ego: VehicleState,
        route: Route,
        ego_s: float,
        dt: float,
        centre_m: float = 0.0,
    ) -> Reaction:
        self._track_braking(detections, dt)
        inp = RuleInput(
            windows(detections, ego, route, ego_s, centre_m, self._braking if self.trust_speed else None), ego, route, ego_s, dt, detections
        )
        # Every rule steps every tick, fired or not: a rule's dwell timers and
        # latches must keep running while another rule is the one reported.
        fired = [r for r in (rule.step(inp) for rule in self.rules) if r is not None]
        if not fired:
            return NO_REACTION
        lead = min(fired, key=lambda r: _priority(r.kind))
        return Reaction(
            kind=lead.kind,
            speed_ceiling_mps=min(r.speed_ceiling_mps for r in fired),
            source_id=lead.source_id,
            maneuver=lead.maneuver,
            source_window=lead.source_window,
        )


def _priority(kind: str) -> int:
    try:
        return _DEFAULT_PRIORITY.index(kind)
    except ValueError:
        return len(_DEFAULT_PRIORITY)
