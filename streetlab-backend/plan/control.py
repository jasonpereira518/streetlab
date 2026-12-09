"""The Cycle-1 planner: hold the centreline, hold the limit, keep a gap.

This is pure-pursuit steering plus a proportional speed law, and nothing else —
no behaviour FSM, no Frenet candidate sampling, no PID. Cycle 3 replaces this
class behind the `Planner` protocol with `behavior_fsm` + `frenet` +
Stanley/pure-pursuit control; the `PlanResult` it returns stays the same shape.

One piece of apparent sophistication is load-bearing rather than premature: the
target speed is capped by path curvature. A car cannot hold 25 mph through an
urban corner, and without the cap "follow the centreline" is unachievable rather
than merely imperfect.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence, runtime_checkable

from plan.behavior import COMFORT_DECEL_MPS2, SPEED_GAIN, TRACKER_LAG_S, BehaviorFSM, BehaviorState
from plan.hazard import NO_REACTION, Reaction, ThreatAssessor
from schema import Detection, Plan, SignalState, TurnSignal
from sim.route import ControlPoint, Lane, LaneSet, Route
from sim.vehicle import VehicleState

# Pure-pursuit lookahead: a floor for low speed, growing with velocity.
#
# The floor is 4.5 m, and it was 3.5 m on the reasoning that steady-state
# cross-track error on a constant-radius curve grows with the square of the
# lookahead, so shorter must track tighter. Measured against the real Nob Hill
# route, that reasoning inverts: sweeping the floor from 2.0 m to 5.5 m,
# SHORTER was strictly worse (peak offset 3.02 m at a 2.0 m floor, 1.85 m at
# 3.5 m, 1.32 m at 4.5 m) and it weaved slightly more, not less.
#
# The formula assumes a curve of one radius held for a while. A real route is
# not that: `select_ego_route` fillets corners at TURN_RADIUS_M = 6 m, so a
# bend is a short high-curvature transition between straights, and the
# curvature speed cap has already slowed the car to ~3.5 m/s by the time it
# arrives. A lookahead that reaches past the fillet averages over it; one that
# sits inside it chases geometry the car cannot follow. Past 4.5 m the trade
# reverses again as the aim point starts cutting corners -- a 5.5 m floor
# tracks the real route marginally better still (1.22 m) but costs half again
# as much error on the synthetic grid (0.53 m vs 0.38 m) and a worse p95.
_LOOKAHEAD_BASE_M = 2.5
_LOOKAHEAD_PER_MPS = 0.5
_LOOKAHEAD_MIN_M = 4.5
_LOOKAHEAD_MAX_M = 10.0

# Comfortable lateral acceleration through a bend, in m/s^2.
_MAX_LATERAL_MPS2 = 2.0
# The shortest look-ahead for bends, added to the comfort braking distance.
_CURVATURE_PREVIEW_M = 22.0

_MAX_ACCEL_MPS2 = 2.2
_MAX_DECEL_MPS2 = 4.5
_SPEED_GAIN = SPEED_GAIN

# Car-following spacing. `desired = standstill + follow_distance_s * speed`;
# beyond `_IGNORE_LEAD_FACTOR` times that, the lead is too far to matter.
_STANDSTILL_GAP_M = 5.0
_GAP_GAIN = 0.7
_IGNORE_LEAD_FACTOR = 3.0

# The plan ribbon the frontend draws.
#: A car this far from its home lane's line, and not mid-overtake, is on its way back to it.
#: Cars in the home lane then count as leads: the ego's lead search is otherwise relative to
#: the lane it is in, so it converges on an occupied home lane unseen (five clearance runs, the
#: ego 1.3-2.7 m off `lane_ego` and closing on a car in it).
_OFF_LANE_M = 0.8
#: Half a lane: inside it a detection is in the home lane.
_HOME_LANE_HALF_M = 1.8

_PLAN_LENGTH_M = 45.0
_PLAN_STEP_M = 3.0

# Heading change across the preview beyond which the manoeuvre is a turn.
_TURN_THRESHOLD_RAD = 0.45

#: How far ahead the indicator looks for a turn: about 4 s out, as a driver
#: signals, and never under 30 m, so a slow car still signals before the
#: junction rather than in it. Sampled every `_SIGNAL_STEP_M`, which divides
#: `_CURVATURE_PREVIEW_M` exactly so the nearest window IS `_maneuver`'s.
_SIGNAL_LOOKAHEAD_S = 4.0
_SIGNAL_LOOKAHEAD_MIN_M = 30.0
_SIGNAL_STEP_M = 2.0

#: Bound on how fast the commanded steering angle may move. `BicycleModel`
#: applies steer instantaneously (`sim/vehicle.py:63`), so without this a lane
#: change reads as a snap of the wheel. Set above the peak the unmodified
#: tracker already uses on a real lap: measured 0.728 rad/s peak |dsteer/dt|
#: over a full Nob Hill lap (junction stops, creeps and re-accelerations
#: included -- `tests/test_junctions.py`'s `_osm_sim`, 6000 ticks at 60 Hz).
#: 1.2 rad/s clears that by ~65 %, comfortably above without re-tuning lane
#: holding -- this bounds a manoeuvre transient, it does not re-tune it.
MAX_STEER_RATE_RAD_S = 1.2


@dataclass(frozen=True, slots=True)
class PlanLimits:
    """The knobs `set_param` exposes, resolved to SI units."""

    speed_limit_mps: float
    speed_cap_mps: float
    follow_distance_s: float = 1.5
    #: How far over the limit the car may go (the user's "Speed margin").
    speed_margin_mps: float = 0.0

    @property
    def target_limit_mps(self) -> float:
        """The fastest the planner will aim for: the limit plus the margin,
        never past the Max speed cap. The one place this formula lives."""
        return min(self.speed_limit_mps + self.speed_margin_mps, self.speed_cap_mps)


@dataclass(frozen=True, slots=True)
class PlanContext:
    """Per-tick world state the tracker does not need but behaviour does.

    Separate from `PlanLimits` deliberately: that type means "the four knobs
    `set_param` exposes", and widening it to carry a signal map would destroy
    the one thing it says. It also could not carry per-tick data at all --
    `_limits()` is rebuilt from `world.params` every frame and has no `t`.

    `signals` is keyed by `TrafficLight.id`, matching `ControlPoint.id` for
    `kind == "signal"`. These are the phases the *ego has observed* (see
    `perception/road_rules.py`), not the sim clock. A control point whose id
    is absent has no resolved phase — `BehaviorFSM` treats that as unknown and
    stops, rather than as green.
    """

    t: float
    dt: float
    signals: Mapping[str, SignalState] = field(default_factory=dict)
    control_points: Sequence[ControlPoint] = ()
    lanes: LaneSet | None = None


@dataclass(frozen=True, slots=True)
class PlanResult:
    """What the planner asks the vehicle to do, plus the wire-facing plan."""

    plan: Plan
    steer_rad: float
    accel_mps2: float
    #: The threat layer's answer this tick. Not on the wire -- `Plan` carries
    #: only its source id -- but `sim/loop.py` draws the trajectory graph's
    #: `threat` series from it.
    reaction: Reaction = NO_REACTION
    turn_signal: TurnSignal = "off"


@runtime_checkable
class Planner(Protocol):
    def plan(
        self,
        ego: VehicleState,
        route: Route,
        detections: Sequence[Detection],
        limits: PlanLimits,
        context: PlanContext,
    ) -> PlanResult:
        ...

    def reset(self) -> None:
        """Forget any per-scene state. Called when a scene is adopted or reset.

        `runtime_checkable` only checks method presence, so `isinstance`
        cannot enforce this -- `Simulation` calls it defensively through
        `getattr` for exactly that reason.
        """
        ...


#: Pull-away ramp, about 0.5 s from rest to the creep accel; for at most
#: `PULLAWAY_S`. Under `BUDGET.ego_jerk_p99` (5.0) on purpose: a ramp holds its
#: rate for many ticks, so at `MAX_JERK_MPS3` (6.0, the hand-over ramp) the
#: rate itself became Nob Hill's p99 (measured 6.0, 2026-12-09).
PULLAWAY_JERK_MPS3 = 4.5
PULLAWAY_S = 1.0
_PULLAWAY_EDGES = {
    (BehaviorState.STOP, BehaviorState.CREEP),
    (BehaviorState.CREEP, BehaviorState.CRUISE),
}


@dataclass(slots=True)
class CenterlineFollower:
    wheelbase_m: float = 2.9
    fsm: BehaviorFSM = field(default_factory=BehaviorFSM)
    assessor: ThreatAssessor = field(default_factory=ThreatAssessor)
    last_steer: float = 0.0
    #: The FSM state last tick, and what is left of a pull-away ramp.
    _prev_state: BehaviorState = BehaviorState.CRUISE
    _pullaway_left_s: float = 0.0

    def reset(self) -> None:
        self.fsm.reset()
        self.assessor.reset()
        self.last_steer = 0.0
        self._prev_state = BehaviorState.CRUISE
        self._pullaway_left_s = 0.0

    def _pull_away(self, accel: float, ego: VehicleState, reaction: Reaction, dt: float) -> float:
        """Ramp the rise in accel at `stop -> creep` and `creep -> cruise` only.

        The speed law has no slew, so at those two moments the accel stepped
        from about -0.1 to +2.1 m/s^2 in one tick (2026-10-19 measurement).
        A general slew broke the hazard model three times in October, which is
        built on the unsmoothed law: so only the rise is capped, only here,
        never under a reaction, and the ramp ends as soon as the law asks for
        no more than it allows.
        """
        state = self.fsm.state
        if (self._prev_state, state) in _PULLAWAY_EDGES:
            self._pullaway_left_s = PULLAWAY_S
        self._prev_state = state
        if self._pullaway_left_s <= 0.0:
            return accel
        # `plan.manual.jerk_limit`'s upper bound; importing it here is a cycle.
        capped = ego.accel_mps2 + PULLAWAY_JERK_MPS3 * dt
        if reaction.kind != "none" or accel <= capped:
            self._pullaway_left_s = 0.0
            return accel
        self._pullaway_left_s -= dt
        return capped

    def _away_lane(self, context: PlanContext) -> Lane | None:
        """The lane the aim point is blending toward, while a lane change is active."""
        lc = self.fsm.lane_change
        if lc is None or context.lanes is None:
            return None
        return context.lanes.by_id(lc.away_lane_id)

    def plan(
        self,
        ego: VehicleState,
        route: Route,
        detections: Sequence[Detection],
        limits: PlanLimits,
        context: PlanContext,
    ) -> PlanResult:
        s = route.project((ego.x, ego.y))
        lookahead = _clamp(
            _LOOKAHEAD_BASE_M + _LOOKAHEAD_PER_MPS * ego.speed_mps,
            _LOOKAHEAD_MIN_M,
            _LOOKAHEAD_MAX_M,
        )

        decision = self.fsm.step(
            ego, route, s, context.control_points, context.signals, context.dt,
            lanes=context.lanes,
            detections=detections,
            limit_mps=limits.target_limit_mps,
        )

        # The blend is the FSM's, not derived here: going out and coming back it
        # runs between the HOME lane (`route`) and the other lane of the manoeuvre.
        away = self._away_lane(context)
        aim_route = route if away is None else away.route
        blend = 0.0 if away is None else self.fsm.lane_change.blend

        # Going out, the strip is drawn toward the new lane gradually (the car
        # is leaving what is in the old one). Coming back, it is committed to
        # the destination lane from the first tick: whatever is ahead in that
        # lane is a threat now, not once the aim point has finished moving.
        returning = self.fsm.lane_change is not None and self.fsm.lane_change.returning
        reaction = self.assessor.assess(
            detections, ego, route, s, context.dt,
            centre_m=_strip_centre(ego, route, s, aim_route, 1.0 if returning else blend),
        )

        steer = self._pure_pursuit_blended(ego, route, aim_route, s, lookahead, blend)
        steer = _clamp(
            steer,
            self.last_steer - MAX_STEER_RATE_RAD_S * context.dt,
            self.last_steer + MAX_STEER_RATE_RAD_S * context.dt,
        )
        self.last_steer = steer
        # Bends are looked for over the whole comfort braking distance, not a
        # fixed window: at 35+5 mph a 6 m corner needs ~77 m, and a 22 m preview
        # met the Nob Hill corners at 5.2 m/s (4.2 m/s^2 lateral, measured).
        # The speed loop is first order (time constant tau = 1 / _SPEED_GAIN), so it
        # trails a falling target: aimed at the corner itself it arrived ~2 m/s fast
        # (4.7 m/s^2 on the grid, measured), and aimed one tau ahead it still met the
        # knee where the ramp flattens decel * tau / e = 0.8 m/s fast. Two tau leaves
        # decel * tau / e^2 = 0.3 m/s.
        look = ego.speed_mps**2 / (2 * COMFORT_DECEL_MPS2) + _CURVATURE_PREVIEW_M
        lag_m = 2 * ego.speed_mps / _SPEED_GAIN
        curve_speed = route.curve_speed_ahead(
            s,
            look_m=look + lag_m,
            lateral_mps2=_MAX_LATERAL_MPS2,
            decel_mps2=COMFORT_DECEL_MPS2,
            lead_m=lag_m,
        )
        if away is not None:
            # The lane being held can be the INSIDE of a corner. A 6 m fillet leaves
            # ~2.4 m there, below the car's 4.1 m minimum turning radius, and speed
            # planned from the ego lane alone drives the car at full steering lock
            # (7.9 m/s^2 at 5.7 m/s, measured) while it drifts off the lane.
            curve_speed = min(
                curve_speed,
                away.route.curve_speed_ahead(
                    away.route.project((ego.x, ego.y)),
                    look_m=look + lag_m,
                    lateral_mps2=_MAX_LATERAL_MPS2,
                    decel_mps2=COMFORT_DECEL_MPS2,
                    lead_m=lag_m,
                ),
            )
        lc = self.fsm.lane_change
        returning_home = (lc is None or lc.returning) and (
            abs(route.lateral_offset((ego.x, ego.y))) > _OFF_LANE_M
        )
        target = self._target_speed(
            limits, curve_speed, detections, ego, route, s, home_lane=returning_home
        )
        # The route's curvature AHEAD says "straight" the moment the look-ahead window clears a
        # corner, while the car is still yawing out of it: it then accelerates at full authority
        # through the exit (2.3 m/s^2 lateral at 3.1 m/s on grid, 6.9 on Nob Hill with traffic).
        # What the car is being asked to do RIGHT NOW is the steering command, so cap speed from
        # that: v <= sqrt(a_lat / kappa_cmd).
        kappa_cmd = abs(math.tan(steer)) / self.wheelbase_m
        if kappa_cmd > 1e-3:
            target = min(target, math.sqrt(_MAX_LATERAL_MPS2 / kappa_cmd))
        # The behaviour ceiling folds in exactly like the curvature and
        # lead-vehicle caps: another upper bound, not a separate control path.
        # So does the threat layer's: it can only lower the target.
        target = min(target, decision.speed_ceiling_mps, reaction.speed_ceiling_mps)
        accel = _clamp(
            _SPEED_GAIN * (target - ego.speed_mps), -_MAX_DECEL_MPS2, _MAX_ACCEL_MPS2
        )
        accel = self._pull_away(accel, ego, reaction, context.dt)

        lead, _gap = _closest_lead(detections, route, s)
        source_id = None
        if decision.target is not None:
            source_id = decision.target.id
        elif self.fsm.lane_change is not None and self.fsm.lane_change.lead_id:
            source_id = self.fsm.lane_change.lead_id
        elif decision.maneuver in ("stop", "yield", "arrived", "emergency_brake"):
            # Only attribute a reaction source when the manoeuvre is a rules
            # response — ordinary car-following should not fill the chip.
            if lead is not None:
                source_id = lead.id

        return PlanResult(
            plan=Plan(
                polyline=route.polyline_ahead(
                    s, length_m=_PLAN_LENGTH_M, step_m=_PLAN_STEP_M
                ),
                target_speed_mps=max(0.0, target),
                maneuver=_label(decision.maneuver, reaction, route, s),
                confidence=1.0,
                reaction_source_id=reaction.source_id or source_id,
            ),
            steer_rad=steer,
            accel_mps2=accel,
            reaction=reaction,
            turn_signal=_turn_signal(decision.maneuver, route, s, ego.speed_mps),
        )

    def _pure_pursuit_blended(
        self,
        ego: VehicleState,
        route: Route,
        target_route: Route,
        s: float,
        lookahead: float,
        blend: float,
    ) -> float:
        """Aim at a point interpolated between two lanes.

        Interpolating the AIM POINT rather than switching routes is what keeps
        this a tracker: there is no second control law for lane changes, and
        the manoeuvre inherits the lookahead and curvature behaviour that was
        tuned for the real Nob Hill route.
        """
        ax, ay = route.point_at(s + lookahead)
        if blend > 0.0:
            ts = target_route.project((ax, ay))
            bx, by = target_route.point_at(ts)
            ax, ay = ax + (bx - ax) * blend, ay + (by - ay) * blend
        alpha = math.remainder(math.atan2(ay - ego.y, ax - ego.x) - ego.heading, math.tau)
        return math.atan2(2.0 * self.wheelbase_m * math.sin(alpha), lookahead)

    def _target_speed(
        self,
        limits: PlanLimits,
        curve_speed: float,
        detections: Sequence[Detection],
        ego: VehicleState,
        route: Route,
        s: float,
        *,
        home_lane: bool = False,
    ) -> float:
        target = min(limits.target_limit_mps, curve_speed)

        lead, gap = _closest_lead(detections, route, s, home_lane=home_lane)
        if lead is not None:
            target = min(target, _following_speed(lead, gap, ego, limits))
        return target


_LANE_CHANGE_LABELS = ("lane_change_left", "lane_change_right")


def _label(
    decision_maneuver: str | None, reaction: Reaction, route: Route, s: float
) -> str:
    """The wire manoeuvre: a lane change in progress keeps its label.

    Everywhere else a firing reaction names the manoeuvre. But a car mid-change
    is off its lane by definition, and the wire says so with `lane_change_*`;
    relabelling those frames `emergency_brake` would put a car 2 m off its lane
    under a label that does not say why (the suite asserts the two never come
    apart). The braking is still reported -- the target speed, the plan's
    `reaction_source_id` and the trajectory graph all carry it.
    """
    if decision_maneuver in _LANE_CHANGE_LABELS:
        return decision_maneuver
    return reaction.maneuver or decision_maneuver or _maneuver(route, s)


def _strip_centre(
    ego: VehicleState, route: Route, s: float, aim_route: Route, blend: float
) -> float:
    """Offset from `route` of the line the ego is actually steering along.

    Where the ego is now, drawn toward the lane it is changing into by the same
    `blend` that interpolates the pure-pursuit aim point. The threat layer's
    strip is centred here, so a stopped car in the lane being left is not
    "in the path" of a car that is already on its way round it.
    """
    here = route.lateral_offset((ego.x, ego.y), s)
    if blend <= 0.0:
        return here
    ts = aim_route.project((ego.x, ego.y))
    tx, ty = aim_route.point_at(ts)
    return here + (route.lateral_offset((tx, ty), s) - here) * blend


def _closest_lead(
    detections: Sequence[Detection], route: Route, ego_s: float, *, home_lane: bool = False
) -> tuple[Detection | None, float]:
    """Nearest in-lane vehicle ahead, by along-route distance.

    Distance rather than time-to-collision: TTC is undefined at zero closing
    speed, so a TTC-ranked lead vanishes the moment ego matches a stopped car's
    speed — and the car then accelerates into it.
    """
    best, best_gap = None, math.inf
    for d in detections:
        if d.lane_offset != 0 and not (
            home_lane and abs(route.lateral_offset((d.pose.x, d.pose.y))) <= _HOME_LANE_HALF_M
        ):
            continue
        gap = route.signed_gap(ego_s, route.project((d.pose.x, d.pose.y)))
        if 0 < gap < best_gap:
            best, best_gap = d, gap
    return best, best_gap


def _following_speed(
    lead: Detection, gap: float, ego: VehicleState, limits: PlanLimits
) -> float:
    """A linear spacing law: hold `desired_gap`, then match the lead's speed,
    under a kinematic ceiling.

    The linear law makes `follow_distance_s` mean something but has no idea
    how fast the car can stop: far behind a slow lead it asks for speed that
    then takes more than comfort braking to shed (2.56 m/s^2 on grid_slow,
    accelerating from 4.7 to 9.6 m/s toward a 3 m/s lead 43 m off). The
    ceiling is the speed from which braking at `COMFORT_DECEL_MPS2` meets the
    lead's own comfort stop `_STANDSTILL_GAP_M` behind it, led by the tracker's
    lag like `stop_ceiling` -- on the CLOSING speed, so with a stopped lead it
    is exactly that profile, and in steady following it never binds.

    Capping the approach alone left 2.37 m/s^2: closing on the slow lead, the
    linear law's own target falls faster than comfort. So the spacing law may
    brake no harder than `COMFORT_DECEL_MPS2` on its own; harder braking comes
    only from the ceiling, when stopping behind the lead really needs it, or
    from the law itself once the car is already inside the standstill gap.
    Emergency braking is the FSM's ceiling, folded in after this.
    """
    desired = _STANDSTILL_GAP_M + max(limits.follow_distance_s, 0.6) * ego.speed_mps
    if gap > desired * _IGNORE_LEAD_FACTOR:
        return math.inf
    # Bumper-to-bumper distance, so a long lead vehicle is accounted for.
    clear = gap - lead.size.length / 2
    linear = lead.speed_mps + _GAP_GAIN * (clear - desired)
    closing = max(ego.speed_mps - lead.speed_mps, 0.0)
    room = clear - _STANDSTILL_GAP_M - TRACKER_LAG_S * closing
    ceiling = math.sqrt(lead.speed_mps**2 + 2 * COMFORT_DECEL_MPS2 * max(room, 0.0))
    if room <= 0.0:
        # Inside the standstill gap (a cut-in 0.6 m off the nose, in the contract
        # fixture) the clipped ceiling says nothing; the law keeps full authority.
        return max(0.0, min(linear, ceiling))
    comfort_floor = ego.speed_mps - COMFORT_DECEL_MPS2 / _SPEED_GAIN
    return max(0.0, min(ceiling, max(linear, comfort_floor)))


def _turn_signal(
    decision_maneuver: str | None, route: Route, s: float, speed_mps: float
) -> TurnSignal:
    """The indicator: a lane change in progress, else the next turn ahead.

    A turn is exactly what `_maneuver` calls one -- more than
    `_TURN_THRESHOLD_RAD` of heading change within `_CURVATURE_PREVIEW_M` --
    looked for in every such window starting up to the lookahead ahead. So the
    signal comes on that far before the wire label flips to `turn_*`, and goes
    off the moment it flips back, as a stalk self-cancels when the wheel
    straightens. A long, gentle curve never qualifies, so it never blinks.
    """
    if decision_maneuver == "lane_change_left":
        return "left"
    if decision_maneuver == "lane_change_right":
        return "right"
    reach = max(_SIGNAL_LOOKAHEAD_MIN_M, _SIGNAL_LOOKAHEAD_S * speed_mps)
    span = round(_CURVATURE_PREVIEW_M / _SIGNAL_STEP_M)
    starts = int(reach // _SIGNAL_STEP_M) + 1
    headings = [route.heading_at(s + i * _SIGNAL_STEP_M) for i in range(starts + span)]
    for i in range(starts):
        turn = math.remainder(headings[i + span] - headings[i], math.tau)
        if turn > _TURN_THRESHOLD_RAD:
            return "left"
        if turn < -_TURN_THRESHOLD_RAD:
            return "right"
    return "off"


def _maneuver(route: Route, s: float) -> str:
    turn = math.remainder(
        route.heading_at(s + _CURVATURE_PREVIEW_M) - route.heading_at(s), math.tau
    )
    if turn > _TURN_THRESHOLD_RAD:
        return "turn_left"
    if turn < -_TURN_THRESHOLD_RAD:
        return "turn_right"
    return "keep_lane"


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v
