"""The behaviour layer: what to do, as opposed to how to do it.

`plan/control.py` is a tracker -- it holds a centreline and a speed. This
module decides what speed that should be when a junction is involved, and what
the manoeuvre is called. The split is what `plan/control.py:1-6` promised:
`CenterlineFollower` keeps tracking, and gains a ceiling to obey.

The machine is deliberately explicit rather than a set of interacting rules.
Four states, one active control point at a time:

    CRUISE   nothing to obey
    APPROACH a line ahead requires a stop; decelerate on a comfort profile
    STOP     at rest at the line
    CREEP    released, edging across the junction

The `honoured` set is the commitment latch. Without it a car that is too close
to stop comfortably -- and therefore correctly drives on -- re-evaluates the
same line on the next tick, sees red, and commands a stop from inside the
junction. Entries expire once the car has travelled far enough since the
moment it committed, so a genuine second lap must stop again.
"""

from __future__ import annotations

import math
from dataclasses import replace, dataclass, field
from enum import Enum
from typing import Iterable, Mapping, Sequence

from schema import Detection, SignalState
from sim.route import ControlPoint, LaneSet, Route
from sim.vehicle import VehicleState

#: How far ahead a control point starts to matter at low speed. Comfortably
#: more than the 30.6 m a car at the 11.18 m/s Nob Hill scene limit needs to
#: stop at COMFORT_DECEL_MPS2; faster cars get `approach_m`.
APPROACH_M = 45.0

#: The deceleration a yellow interval is designed around: the ITE formula
#: sizes the yellow so a driver who sees it can either stop at about this
#: rate or clear the line before red. Firmer than comfort, well inside the
#: tracker's 4.5 m/s2 authority.
YELLOW_STOP_DECEL_MPS2 = 3.0

#: Deceleration for a planned stop. Well inside the tracker's 4.5 m/s^2
#: braking authority, so the ceiling is a request the speed law can meet
#: rather than a demand it saturates against.
COMFORT_DECEL_MPS2 = 2.0

#: The tracker's speed law, `accel = SPEED_GAIN * (target - speed)`
#: (`plan/control.py` imports it from here). A first-order loop: it trails a
#: falling target by its time constant, `TRACKER_LAG_S`.
SPEED_GAIN = 0.9
TRACKER_LAG_S = 1 / SPEED_GAIN

#: Where the car's centre comes to rest, short of the line. With the stop
#: profile led by `TRACKER_LAG_S` (see `stop_ceiling`) the car rests where the
#: ceiling reaches zero, measured to within 0.02 m on every stop of the grid,
#: grid-overtake and Nob Hill runs: the nose then sits this less 2.02 m short,
#: ~1 m, inside the 0.5-2.0 m budget.
#:
#: It was 6.5 m when the profile was NOT led: the tracker overshot its zero
#: point by 3.7-4.7 m, a margin was the stand-in, and the overshoot shrank as
#: approach speed rose. At 35+5 mph it went past the line, braking on the
#: 4.5 m/s^2 clamp. Re-measure this if `SPEED_GAIN`, `COMFORT_DECEL_MPS2` or
#: `_MAX_DECEL_MPS2` (`plan/control.py`) change; `test_control.py`'s
#: `test_the_ego_rests_before_the_line_across_approach_speeds` is the first test
#: to re-run.
STOP_MARGIN_M = 3.0


def stop_ceiling(
    distance_m: float, speed_mps: float, decel_mps2: float = COMFORT_DECEL_MPS2
) -> float:
    """The speed ceiling for a stop `distance_m` ahead: braking at `decel_mps2`
    to rest `STOP_MARGIN_M` short of the line, aimed `TRACKER_LAG_S` ahead so
    the lagging tracker brakes at that rate instead of catching up with the
    ceiling on its clamp. 2.0 m/s^2 peak, measured, against 3.8-4.5."""
    room = distance_m - STOP_MARGIN_M - TRACKER_LAG_S * speed_mps
    return math.sqrt(2 * decel_mps2 * max(room, 0.0))


#: A stop whose comfort profile is already this far under the car's speed
#: (a light that turned yellow, or was read late) is braked for on the firm
#: `YELLOW_STOP_DECEL_MPS2` profile instead: measured, the comfort one put a
#: yellow-onset stop on the 4.5 m/s^2 clamp.
FIRM_STOP_SLACK_MPS = 1.0


def approach_m(speed_mps: float) -> float:
    """How far ahead a control point starts to matter: where `stop_ceiling`
    first reaches the car's own speed, so the profile is never entered below
    it. A fixed 45 m met it 5.5 m/s low at 35+5 mph (17.9 m/s, ~103 m now)."""
    return max(
        APPROACH_M,
        speed_mps**2 / (2 * COMFORT_DECEL_MPS2) + STOP_MARGIN_M + TRACKER_LAG_S * speed_mps,
    )

#: Close enough to the line, and slow enough, to count as stopped.
#:
#: Widened from the pre-Task-7 3.0 m alongside `STOP_MARGIN_M`: with the
#: margin in place the car settles short of the line (see `STOP_MARGIN_M`),
#: and that rest position must fall inside this zone or the FSM never sees
#: `distance <= STOP_ZONE_M`, never enters STOP, and never releases on green
#: -- the car sits at the margin point forever, which is worse than the
#: overshoot this was meant to fix. On `grid-loop`'s straights the rest gap
#: measured up to 3.9 m short (approaching from far away, at speed); on the
#: real, curved, filleted Nob Hill route (`tests/fixtures/overpass_nob_hill.json`,
#: two close-set stop signs at s=79.99 and s=88.40) it measured 4.69 m short.
#:
#: MUST be `>= STOP_MARGIN_M` -- checked below, not just documented here.
#: The ceiling is zero across the *entire* interval `distance <= STOP_MARGIN_M`
#: (see that constant), not only at its far edge, so a car can legitimately
#: come to rest ANYWHERE in `[0, STOP_MARGIN_M]` -- not only near the worst
#: case measured at speed. A slow, already-crawling approach (e.g. released
#: from a closely-spaced preceding control point, or slowed by a curvature or
#: lead-vehicle cap as a new target enters `APPROACH_M`) travels only
#: `~v / SPEED_GAIN` while stopping and can settle just past `STOP_MARGIN_M`'s
#: far edge without ever getting as far as the high-speed worst case. A
#: `STOP_ZONE_M` narrower than `STOP_MARGIN_M` leaves a band between them
#: where the car is stopped but the FSM does not recognise it as stopped:
#: `_must_stop` returns `True` unconditionally for red, so it parks in
#: APPROACH forever and never releases to CREEP, even on green. This was
#: caught by review, not by the property test below, which only exercises
#: >= 4 m/s approaches -- see `test_a_slow_approach_still_reaches_stop_and_releases`
#: in `tests/test_control.py` for the low-speed case that found it.
STOP_ZONE_M = 7.0
STOPPED_MPS = 0.3

assert STOP_ZONE_M >= STOP_MARGIN_M, (
    "STOP_ZONE_M must cover the whole interval the ceiling is zero across "
    "(see STOP_MARGIN_M's docstring) -- otherwise a car can come to rest "
    "just past STOP_MARGIN_M's edge without STOP_ZONE_M reaching it, the "
    "FSM never sees itself as stopped, and it stalls in APPROACH forever, "
    "even on green."
)

#: How long a stop sign is honoured at rest.
STOP_DWELL_S = 1.0

#: Radius around a stop line inside which other road users count as still
#: occupying the junction. Tuned to cover a typical urban crossing without
#: waiting for cars a block away.
JUNCTION_CLEAR_M = 14.0

#: All-way stops, shared with traffic (`sim/agents.py`): a vehicle at rest
#: this far from a junction's centre, facing it, is waiting at a line; arrivals
#: this close count as together; a box this long empty breaks a tie all round.
#: `WAIT_MAX_M` must reach `STOP_ZONE_M` past the furthest line (12.0 m out,
#: on a turning route): at 18 the ego stood in STOP 6.9 m short of one for
#: 44.7 s, waiting to itself and to nobody else.
WAIT_MIN_M = 6.0
#: 22 m, not 18: a route turning at the junction puts its line further out,
#: and a car resting at it sat 18.9 m from the centre (measured, grid-arterial).
WAIT_MAX_M = 22.0
STOP_TIE_S = 0.5
BOX_TIMEOUT_S = 3.0

#: Heading difference (radians) above which another vehicle is treated as
#: crossing or opposing rather than same-direction traffic ahead of us.
CROSS_TRAFFIC_HEADING_RAD = 0.7

#: Speed above which a near vehicle is still "moving through" the junction.
MOVING_MPS = 0.5

#: Unprotected left on a green: how far out oncoming traffic is looked for,
#: the gap in it a left needs (`sim/agents.py` `_LEFT_GAP_S`), and the heading
#: change past the stop line that makes the route a left turn there
#: (`plan/control.py` `_TURN_THRESHOLD_RAD`, over a junction's width).
LEFT_LOOK_M = 60.0
LEFT_GAP_S = 5.0
LEFT_TURN_RAD = 0.45
LEFT_TURN_SPAN_M = 25.0

#: Speed while edging across a junction.
#:
#: WARNING for whoever next retunes this, `CLEARED_M` below,
#: `CONTROL_POINT_MERGE_M` (`map/lanes.py`) or `_SPEED_GAIN`
#: (`plan/control.py`): an unwritten invariant across all four holds the
#: stop at a following control point B safe when the FSM releases A and
#: switches target to B. `_next_point` only releases A once `gap < -CLEARED_M`,
#: so the minimum distance available to stop for B, entered at up to
#: `CREEP_MPS`, is `CONTROL_POINT_MERGE_M - CLEARED_M`. The tracker's
#: proportional law (`accel = _SPEED_GAIN * (target - speed)`) needs
#: `CREEP_MPS / _SPEED_GAIN` of room to bring that entry speed back down.
#: The invariant is:
#:
#:     CONTROL_POINT_MERGE_M - CLEARED_M > CREEP_MPS / _SPEED_GAIN
#:
#: At the current values (6.0 - 2.0 = 4.0 m available vs. 2.5 / 0.9 = 2.78 m
#: needed) the measured headroom is 1.22 m. Both extremes were observed
#: actually occurring on the shipped Nob Hill lap: a target switch at a gap
#: of exactly 4.00 m (`osm_ss_10961952605`), and separately at 2.42 m/s
#: (`osm_ss_10961937477`). Raising `CREEP_MPS` to 3.6, lowering `_SPEED_GAIN`
#: to 0.6, or raising `CLEARED_M` to 3.3 makes the ego roll a stop sign --
#: with no test failure until someone happens to drive a lap that exercises a
#: closely-spaced pair of control points (see
#: `test_creep_headroom_covers_the_tracker_at_full_creep_speed` in
#: `tests/test_control.py`, which pins the relationship, not these values).
CREEP_MPS = 2.5

#: Queued behind on the same approach: within this heading cosine (about 26
#: degrees, a queue on a bend) and this far off the front car's centreline
#: (half a 4 m lane less a car's half-width of slack). Shared with traffic
#: (`sim/agents.py`), so the ego and traffic never disagree on who can go.
QUEUE_COS = 0.9
QUEUE_LATERAL_M = 2.0
#: Room a car needs past a junction box beyond its own length: a 2 m stopping
#: margin to whatever it ends up behind.
EXIT_MARGIN_M = 2.0


def queued_behind(ref: tuple[float, float, float], other: tuple[float, float, float]) -> bool:
    """Whether `other` (x, y, heading) is queued behind `ref` on `ref`'s own
    approach: behind it, within `WAIT_MAX_M`, facing the same way, in its lane.
    Such a vehicle cannot go first at a junction, so it is nobody's rival."""
    x, y, h = ref
    dx, dy = other[0] - x, other[1] - y
    back = -(dx * math.cos(h) + dy * math.sin(h))
    cross = -dx * math.sin(h) + dy * math.cos(h)
    return (
        0.0 < back <= WAIT_MAX_M
        and math.cos(other[2] - h) > QUEUE_COS
        and abs(cross) < QUEUE_LATERAL_M
    )


def exit_blocked(
    route: Route, s_from: float, s_to: float, others: Iterable[tuple[float, float, float]]
) -> bool:
    """Whether anything (x, y, speed) at rest -- slower than `MOVING_MPS` --
    sits on `route` between `s_from` and `s_to`, within `QUEUE_LATERAL_M` of
    it. Measured forward from `s_from`, so a closed route's seam is no edge."""
    span = s_to - s_from
    ox, oy = route.point_at(s_from)
    for x, y, speed in others:
        if speed >= MOVING_MPS or math.hypot(x - ox, y - oy) > span + 10.0:
            continue
        s = route.project((x, y))
        if 0.0 <= route.signed_gap(s_from, s) <= span and abs(route.lateral_offset((x, y), s)) < QUEUE_LATERAL_M:
            return True
    return False
#: A give-way line (`ControlPoint(kind="yield")`: a yield sign, or a junction
#: nothing governs entered off its priority road). The ego slows to this by
#: the line, from which a firm stop takes ~4 m, so traffic that turns up late
#: is still given way to; crossing traffic due within `YIELD_GAP_S` (traffic's
#: own `_ROW_GAP_S`) is waited for; it is looked for this far out.
YIELD_APPROACH_MPS = 5.0
YIELD_GAP_S = 4.0
YIELD_LOOK_M = 45.0
#: Crossings: how far ahead one matters, how far past its stop point it no
#: longer holds the car (it is on the crossing), and how far either side of
#: its painted band a walker still counts as on it.
CROSSING_LOOK_M = 40.0
CROSSING_PAST_M = 0.5
CROSSING_SIDE_M = 0.5

#: Once the line is this far behind, it is done with.
CLEARED_M = 2.0

#: How long a commitment is remembered, measured as distance TRAVELLED since
#: the moment of latching (see `_expire`) -- not as a position relative to the
#: line. Must satisfy COMMITMENT_MEMORY_M < L - APPROACH_M for the shortest
#: loop the sim drives, so the latch has cleared before the car comes back
#: around and is within `_next_point`'s approach window of the same line
#: again. SyntheticGrid's grid-loop is 295.2 m, giving a bound of 250.2 m;
#: 100 m clears it with room to spare.
COMMITMENT_MEMORY_M = 100.0

#: A lead is worth overtaking only when it costs real time. Below this fraction
#: of the governing limit, the car is being held up rather than merely followed.
SLOW_LEAD_FRACTION = 0.7

#: How far ahead a lead has to be to be worth planning around rather than
#: simply following.
LANE_CHANGE_LOOKAHEAD_M = 45.0

#: Gaps required in the target lane, measured bumper to bumper along the route.
MIN_FRONT_GAP_M = 18.0
MIN_REAR_GAP_M = 14.0
#: A car whose centreline is within this of the target lane's is in it for the purposes of the
#: gap check: half the two widths plus a margin, as `plan/control.py::_PATH_HALF_WIDTH_M`.
_TARGET_CORRIDOR_M = 2.4

#: How long the aim point takes to cross one lane, in seconds: the time base of
#: the explicit blend (`LaneChange.blend`) that `plan/control.py` steers by. It
#: sets how fast the aim point crosses, never when a phase ends.
#:
#: Chosen from a sweep of 3.0-4.5 s on both shipped scenes, with the backstops
#: below scaled to each value (a sweep that left them alone measured the old
#: 4.5 s outbound limit, not the ramp). Peak lateral acceleration falls as the
#: ramp lengthens: 4.0 s leaves a 2.14 m/s^2 peak on grid-loop and 4.5 s leaves
#: 1.93, which clears the 2.0 budget (`BUDGET.lane_change_lateral_accel_max`);
#: the 1.5 first proposed is not reachable this way. A longer ramp also fails
#: less: the old 2.6 s traverse declined half of grid-loop's attempts.
#:
#: This replaces `LANE_CHANGE_COMMIT_S` (3.5 s, times a 0.75 traverse fraction in
#: `control.py`), which used to be the outbound phase's exit condition: a change
#: ran for it and then turned round, whatever had or had not happened. Measured,
#: it was calibrated for a speed the manoeuvre itself removes. `_closest_lead`
#: (`plan/control.py`) follows anything at `lane_offset == 0`, and
#: `perception/service.py` computes `lane_offset` EGO-RELATIVE, so until the car
#: is half a lane clear it is still braking for the very vehicle it is passing
#: -- 13.4 m/s down to 3.5 m/s before the lateral move gets going, on the Nob
#: Hill replay. The traverse then took ~3.5 s, and the timer expired on the tick
#: the car arrived: it turned round at the exact moment it got there, 0 of 14
#: episodes across both scenes ever gaining on the lead. The phase ends on
#: ARRIVAL now, with `LANE_CHANGE_OUTBOUND_MAX_S` behind it.
LANE_CHANGE_RAMP_S = 4.5
#: Braking assumed during a return forced by a lane's end (`_return_runout_m`):
#: comfortable, well under the planner's own `_MAX_DECEL_MPS2`.
LANE_END_DECEL_MPS2 = 1.5
#: How much faster than the lead a pass is driven, capped at the limit. A pass
#: that cannot gain at least `MIN_PASS_GAIN_MPS` on the lead is not begun:
#: passing must never require speeding.
PASS_DELTA_MPS = 3.0
MIN_PASS_GAIN_MPS = 1.0

#: The shortest span a return's blend is ramped over, however little of the lane
#: the car had crossed. Without a floor, a return begun a few centimetres across
#: would be snapped home in a few ticks, which is the step input again.
LANE_CHANGE_RETURN_MIN_S = 1.0

#: How close to a lane's centreline counts as being IN that lane.
#:
#: One predicate, used at both ends of the manoeuvre (`_settled_in`): the
#: outbound phase is over when the car has ARRIVED in the target lane, and the
#: return phase when it is back in its own. Tight enough that the car is
#: unambiguously tracking a lane, not merely inside the 2.0 m
#: peak-lateral-offset guard other code checks. Measured on the real Nob Hill
#: replay (`tests/test_lane_changes.py`, seed=1, traffic_speed_scale=0.4):
#: once the return phase is not itself interrupted by a fresh outbound
#: decision (see `_lane_change_step`'s ordering below), offset decays roughly
#: monotonically from a ~3.6 m outbound peak.
LANE_CHANGE_SETTLE_M = 0.3

#: Hard backstop on the OUTBOUND traverse, for when arrival never happens.
#:
#: Arrival lags the aim point. Measured outbound phases last 4.4-7.5 s against a
#: 4.5 s ramp (`LANE_CHANGE_RAMP_S`); the long ones are the failed traverses this
#: limit exists to end, on a car that is curvature-capped, braking, or crossing
#: at 2 m/s. The pre-fix behaviour of turning it round at a fixed 3.5 s
#: regardless is what left it stranded between lanes: measured peak offsets of
#: 1.16 m, 2.21 m and 2.35 m against a 3.6 m lane, on episodes that never
#: reached the lane they aimed at. Ramp + 3.0 s is the figure the sweep scaled
#: to. Hitting it is a FAILED traverse -- the car goes home and `_decline` puts
#: that lead on cooldown -- not a completed one.
LANE_CHANGE_OUTBOUND_MAX_S = LANE_CHANGE_RAMP_S + 3.0

#: Hard backstop on the passing phase: how long the car may sit in the target
#: lane working on getting past the lead before it gives up and comes home.
#:
#: Measured, a released ego closes on its lead at 4.9-7.5 m/s (Nob Hill
#: t=373.4 s: gap 20.6 m to 13.1 m in one second once `lane_offset` released
#: the lead from car-following), so a pass that is going to happen happens in
#: 2-6 s. It is the ones that are NOT going to happen that this bounds --
#: grid-loop at t=288 s accelerates out of a stop at 1.06 m/s behind a
#: 4.43 m/s lead and can never gain. 8.0 s clears the measured 6 s worst by
#: a third and keeps the whole manoeuvre bounded (see `MAX_LABELLED_RUN_S` in
#: `tests/test_lane_changes.py`, which pins the total).
LANE_CHANGE_PASS_MAX_S = 6.0

#: Daylight required BEYOND bumper-to-bumper before the lead counts as passed.
#:
#: `_passed` measures centre-to-centre along the route, so it subtracts half
#: of each vehicle's length first; this is what is left over. Declaring a pass
#: at a gap of 0 would end the manoeuvre with the two cars exactly alongside
#: and steer the ego back into the space the lead occupies. 3.0 m is most of a
#: car length of clear air -- the shortest modelled vehicle is the 2.1 m
#: motorcycle in `sim/agents.py::_PROFILES` -- and against the longest pair
#: (11.5 m bus, 4.7 m ego) it puts the pass at 11.1 m of centre separation.
LANE_CHANGE_PASS_BUFFER_M = 3.0

#: The ego's own length, from the `VehicleStatus.size` the wire reports
#: (`sim/loop.py`). Duplicated rather than imported because `plan` must not
#: depend on `sim.loop` -- `sim.loop` imports the planner. `schema.py` types
#: the field but does not carry a value for it.
EGO_LENGTH_M = 4.7

#: Hard backstop on the return phase's own duration. A manoeuvre that can
#: only end on a geometric condition (settling within
#: `LANE_CHANGE_SETTLE_M`) can hang the FSM forever if that condition
#: is never met -- a stalled tracker, a route with no stable centreline to
#: converge to, or simply a slower vehicle than assumed. This bounds the
#: total time the car can spend labelled mid-return regardless.
#:
#: Measured with the explicit-blend return (a ramp of up to
#: `LANE_CHANGE_RAMP_S`, shorter when begun part-way across): return phases last
#: 2.7-7.2 s on the two grid scenes over 400 s and up to 4.5 s on Nob Hill. Ramp
#: + 3.5 s clears the longest by 0.8 s -- headroom over the measured figure, in
#: the same spirit as `MAX_STEER_RATE_RAD_S` in `plan/control.py`, not tuned to
#: trip near it. (The step-input return it replaces settled in 1.9-2.6 s, which
#: is why this was 6.0 s.)
LANE_CHANGE_RETURN_MAX_S = LANE_CHANGE_RAMP_S + 3.5
#: The return's backstop, as distance: what `LANE_CHANGE_RETURN_MAX_S` is at
#: 5 m/s. Both must be spent -- see `LaneChange.returned_m` for why the
#: clock alone is not enough, and a car at speed still gets its full ramp.
LANE_CHANGE_RETURN_MAX_M = LANE_CHANGE_RETURN_MAX_S * 5.0

#: How long a lead is left alone after an attempt on it achieved nothing.
#:
#: Without this, (a) and (b) together do not stop the symptom that opened C2.
#: An attempt that ends on `LANE_CHANGE_PASS_MAX_S` leaves the car back home
#: behind the same slow lead with the same reason to overtake, so
#: `_lead_holding_us_up` returns it again the tick the return settles --
#: measured pre-fix as 5 attempts on one vehicle in 28 s on grid-loop and 4 in
#: 17 s on Nob Hill, none of which gained. 20 s is long enough that the road,
#: the traffic and the
#: curvature cap have all moved on before the car tries again, and short
#: enough that a genuinely passable lead is not written off for a whole lap
#: (the shorter grid-loop lap is 295.2 m, ~65 s at these speeds).
#:
#: Only a FAILED attempt sets it. A pass that succeeds needs no cooldown --
#: the lead is behind -- and a manoeuvre ended by the lead speeding up or
#: leaving has nothing to be discouraged from.
LANE_CHANGE_RETRY_COOLDOWN_S = 20.0

#: The three phases of one manoeuvre, in order. Strings rather than an Enum to
#: match `BehaviorState`'s `str` mixin and keep `LaneChange` cheap to inspect
#: in a debugger.
#: Beyond the trip-home runout (which alone guarantees the car is back before
#: the lane ends), how much lane a driver-requested change must have ahead: a
#: little hold, not a cross-and-straight-back. Measured on grid-loop with
#: traffic over 120 s of probes every 0.5 s: 30 m let 8 requests through
#: (the grid's 80 m blocks rarely have it), 15 m 16, 5 m 43.
LANE_CHANGE_REQUEST_ROOM_M = 10.0

OUTBOUND = "outbound"
PASSING = "passing"
RETURNING = "returning"


@dataclass(slots=True)
class LaneChange:
    from_lane_id: str
    to_lane_id: str
    direction: int  # +1 left, -1 right
    #: Seconds since the CURRENT phase began -- except across the
    #: OUTBOUND -> PASSING transition, where it deliberately keeps running.
    #: `plan/control.py` builds the aim-point blend from this field, so
    #: resetting it on arrival would drop the blend back to zero and snap the
    #: aim point off the lane the car has just arrived in, undoing the traverse
    #: at the moment it succeeds. `pass_s` is the passing phase's own clock for
    #: exactly that reason.
    elapsed_s: float = 0.0
    #: Which third of the manoeuvre is under way: OUTBOUND, PASSING or
    #: RETURNING. Once RETURNING, `from_lane_id`/`to_lane_id` and `direction`
    #: have been swapped/flipped by `_begin_return`, so `to_lane_id` always
    #: names where this phase is currently headed and `direction` always
    #: matches the label `_changing()` emits.
    phase: str = OUTBOUND
    #: Seconds spent in the PASSING phase. See `elapsed_s`.
    pass_s: float = 0.0
    #: The detection id of the vehicle this change was decided against.
    #: Recorded at the decision so the passing phase can ask about THAT
    #: vehicle rather than about whatever is nearest now -- once the car is in
    #: the other lane, "the nearest lead" is a different question with a
    #: different answer, and the manoeuvre is over when the car it set out to
    #: pass is behind it.
    lead_id: str | None = None
    #: How far the aim point has moved from the HOME lane toward the other lane of
    #: the manoeuvre: 0.0 on the home lane, 1.0 on the other. Owned here, not
    #: derived from `elapsed_s` in `plan/control.py`, because a return has to start
    #: from wherever the car is and only the FSM knows that. See `_tick_blend`.
    blend: float = 0.0
    #: Metres driven since the return began. The return ends on settling or
    #: on `LANE_CHANGE_RETURN_MAX_M`, never on a clock: a car that has
    #: stopped (queued behind the lead it gave up passing, held at a red)
    #: cannot converge while it stands, and dropping the label there left it
    #: 3.5 m off its lane with nothing on the wire saying so (measured on
    #: grid-loop, traffic at 0.45x).
    returned_m: float = 0.0
    #: `blend` at the moment the return began, which the return ramps down from.
    #: Less than 1.0 when a junction (or a failed traverse) turned the car round
    #: part-way across.
    blend_at_return: float = 0.0
    #: The driver asked for this change (turn signal under Assist/FSD), rather
    #: than the FSM deciding to overtake. There is no lead to pass, so the
    #: passing phase HOLDS the new lane until the driver signals back -- or a
    #: lane end or junction sends it home, exactly as for an overtake.
    requested: bool = False

    @property
    def holding(self) -> bool:
        """Settled in a lane the driver asked for: not changing, just keeping it."""
        return self.requested and self.phase == PASSING

    @property
    def returning(self) -> bool:
        """Is the car on its way home?

        A read-only view of `phase` rather than a second field, so the two
        cannot disagree. Kept under this name because three call sites and
        four tests ask exactly this question and nothing narrower.
        """
        return self.phase == RETURNING

    @property
    def away_lane_id(self) -> str:
        """The lane the aim point blends toward: the other lane of the manoeuvre.

        `_begin_return` swaps `from_lane_id` and `to_lane_id`, so `to_lane_id` is
        always where the car is headed. The blend, though, is measured from the
        HOME lane: `from_lane_id` going out, `to_lane_id` coming back.
        """
        return self.from_lane_id if self.phase == RETURNING else self.to_lane_id


class BehaviorState(str, Enum):
    CRUISE = "cruise"
    APPROACH = "approach"
    STOP = "stop"
    CREEP = "creep"


@dataclass(frozen=True, slots=True)
class BehaviorDecision:
    """What the behaviour layer asks of the tracker this tick."""

    state: BehaviorState
    #: An upper bound on target speed. `math.inf` when unconstrained, so the
    #: caller can fold it in with a plain `min()`.
    speed_ceiling_mps: float
    #: A wire manoeuvre label that overrides the tracker's geometric one, or
    #: None to leave that alone.
    maneuver: str | None
    target: ControlPoint | None
    #: The lane a lane-change decision wants to end up in, or None when no
    #: change is under way. Defaulted so `_CRUISE` and every existing
    #: `BehaviorDecision(...)` construction from Phase 1 stays valid.
    target_lane_id: str | None = None


_CRUISE = BehaviorDecision(BehaviorState.CRUISE, math.inf, None, None)


def _minimum_jerk(t: float) -> float:
    """A 0-to-1 ramp with zero velocity AND zero acceleration at both ends.

    The smoothstep it replaces is flat only in velocity, so the lateral
    acceleration it commands starts and stops with a step; this one does not.
    `t` is clamped to [0, 1].
    """
    t = min(max(t, 0.0), 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


@dataclass(slots=True)
class BehaviorFSM:
    state: BehaviorState = BehaviorState.CRUISE
    target_id: str | None = None
    dwell_s: float = 0.0
    #: Control point id -> the ego's arc length AT THE MOMENT OF COMMITMENT
    #: (not the line's arc length -- see `_expire`).
    honoured: dict[str, float] = field(default_factory=dict)
    #: The lane change under way, if any. Set only once a change has been
    #: decided and committed to. Normally cleared only by `_advance_return`,
    #: once the car is back in its lane or the return phase's backstop
    #: expires: every other way a phase can end -- an outbound traverse that
    #: never arrives, a pass that never gains, a junction constraint arriving
    #: (see `_junction_abort`) -- routes THROUGH that return rather than
    #: clearing this directly, because a manoeuvre under way has to be undone,
    #: not merely stopped being described. The one exception is a
    #: caller that supplies no `lanes` at all, which leaves nothing to steer
    #: home to.
    lane_change: LaneChange | None = None
    #: Detection id -> seconds left before that vehicle may be attempted
    #: again. Written only by `_decline`, i.e. only after an attempt that
    #: achieved nothing; see `LANE_CHANGE_RETRY_COOLDOWN_S`.
    cooldown: dict[str, float] = field(default_factory=dict)
    #: (control point, braking rate) of the stop under way, chosen once when
    #: the stop is first required.
    stop_profile: tuple[str, float] | None = None
    #: All-way stops: the FSM's own clock, when the ego came to rest at the
    #: line, when each other vehicle seen waiting at the junction did, and
    #: since when the box has stood empty.
    clock_s: float = 0.0
    stopped_at_s: float | None = None
    waiters: dict[str, float] = field(default_factory=dict)
    box_clear_since_s: float | None = None

    def reset(self) -> None:
        self.state = BehaviorState.CRUISE
        self.target_id = None
        self.stop_profile = None
        self.stopped_at_s = None
        self.waiters.clear()
        self.box_clear_since_s = None
        self.dwell_s = 0.0
        self.honoured.clear()
        self.lane_change = None
        self.cooldown.clear()

    def step(
        self,
        ego: VehicleState,
        route: Route,
        ego_s: float,
        control_points: Sequence[ControlPoint],
        signals: Mapping[str, SignalState],
        dt: float,
        *,
        lanes: "LaneSet | None" = None,
        detections: Sequence[Detection] = (),
        limit_mps: float = math.inf,
    ) -> BehaviorDecision:
        # Ticked here rather than inside `_lane_change_step`, which a junction
        # constraint returns before reaching: a lead declined at a red light
        # would otherwise stay declined for as long as the light held.
        self._tick_cooldown(dt)
        self.clock_s += dt
        crossings = [cp for cp in control_points if cp.kind == "crosswalk"]
        control_points = [cp for cp in control_points if cp.kind != "crosswalk"]

        # Junction constraints outrank everything: a car about to stop at a
        # red has no business changing lane, and the two ceilings would
        # fight.
        junction = self._junction_step(
            ego, route, ego_s, control_points, signals, dt, detections=detections
        )
        if junction.state is not BehaviorState.CRUISE:
            decision = self._junction_abort(junction, ego, lanes, dt)
        else:
            change = self._lane_change_step(
                ego, route, ego_s, lanes, detections, limit_mps, dt, control_points, signals
            )
            decision = _CRUISE if change is None else change
        self._tick_blend()
        # Anyone on a crossing ahead: stop short of it, whatever else is going on.
        ceiling = self._crossing_ceiling(ego, route, ego_s, crossings, detections)
        if ceiling < decision.speed_ceiling_mps:
            decision = replace(decision, speed_ceiling_mps=ceiling, maneuver="yield")
        return decision

    @staticmethod
    def _crossing_ceiling(
        ego: VehicleState,
        route: Route,
        ego_s: float,
        crossings: Sequence[ControlPoint],
        detections: Sequence[Detection],
    ) -> float:
        """A stop 1 m short of the nearest crossing ahead that anyone is on --
        the far side included -- or `math.inf`. The threat layer stops only for
        someone in the car's path; a driver waits for the crossing to clear."""
        walkers = [d for d in detections if d.cls == "pedestrian"]
        if not walkers:
            return math.inf
        best = math.inf
        for cp in crossings:
            gap = route.signed_gap(ego_s, cp.s)
            if not -CROSSING_PAST_M < gap < CROSSING_LOOK_M or cp.extent is None:
                continue
            h, hl, hw = cp.extent
            c, s_ = math.cos(h), math.sin(h)
            cx, cy = cp.position
            for d in walkers:
                dx, dy = d.pose.x - cx, d.pose.y - cy
                if abs(dx * c + dy * s_) <= hl and abs(-dx * s_ + dy * c) <= hw + CROSSING_SIDE_M:
                    best = min(best, stop_ceiling(max(gap, 0.0), ego.speed_mps))
                    break
        return best

    def _junction_step(
        self,
        ego: VehicleState,
        route: Route,
        ego_s: float,
        control_points: Sequence[ControlPoint],
        signals: Mapping[str, SignalState],
        dt: float,
        *,
        detections: Sequence[Detection] = (),
    ) -> BehaviorDecision:
        self._expire(route, ego_s)
        target = self._next_point(route, ego_s, control_points, approach_m(ego.speed_mps))
        if target is None:
            return self._cruise()

        if target.id != self.target_id:
            self.target_id = target.id
            self.stop_profile = None
            self.stopped_at_s = None
            self.waiters.clear()
            self.box_clear_since_s = None
            self.dwell_s = 0.0
            self.state = BehaviorState.APPROACH

        distance = route.signed_gap(ego_s, target.s)
        # An unprotected left gives way to oncoming traffic, green or not; at
        # a give-way line, crossing traffic too.
        turning_left = _turns_left(route, target.s)
        yield_left = (
            target.kind in ("signal", "yield")
            and turning_left
            and self._oncoming(ego, target, detections)
        ) or (target.kind == "yield" and self._crossing_due(ego, target, detections))
        if target.kind == "stop_sign":
            self._track_waiters(ego, target, detections)
            self._note_own_wait(ego, target)

        # Already committed and moving through: re-check clearance so a late
        # crosser can put us back to a hold, the way a human driver would.
        if self.state is BehaviorState.CREEP:
            if yield_left or not self._intersection_clear(ego, target, detections):
                self.state = BehaviorState.STOP
                # Do not zero dwell: we already fulfilled the stop obligation
                # for this line. Recovery is clearance-only — requiring a
                # fresh observed green after abort traps the car mid-box when
                # the lamp has left the windscreen FOV behind.
                maneuver = "arrived" if target.kind == "arrival" else "stop"
                return BehaviorDecision(BehaviorState.STOP, 0.0, maneuver, target)
            return BehaviorDecision(BehaviorState.CREEP, CREEP_MPS, "yield", target)

        if distance <= STOP_ZONE_M and ego.speed_mps <= STOPPED_MPS:
            self.state = BehaviorState.STOP
            self.dwell_s += dt
            # `_may_proceed` first, so its clocks run and the ego keeps its
            # turn while it waits for room past the box.
            if (
                not yield_left
                and self._may_proceed(target, signals, ego, detections, distance=distance)
                and self._exit_has_room(ego, route, target, detections)
            ):
                self.state = BehaviorState.CREEP
                return BehaviorDecision(BehaviorState.CREEP, CREEP_MPS, "yield", target)
            maneuver = "arrived" if target.kind == "arrival" else "stop"
            return BehaviorDecision(BehaviorState.STOP, 0.0, maneuver, target)

        if target.kind == "yield" and not yield_left:
            # Nothing to give way to: through at walking-plus pace, latched
            # once over the line.
            if distance <= 0.0:
                self.honoured[target.id] = ego_s
                return self._cruise()
            self.state = BehaviorState.APPROACH
            ceiling = math.hypot(YIELD_APPROACH_MPS, stop_ceiling(distance, ego.speed_mps))
            return BehaviorDecision(BehaviorState.APPROACH, ceiling, "yield", target)

        if (
            target.kind == "signal"
            and 0.0 < distance <= STOP_ZONE_M
            and ego.speed_mps < CREEP_MPS
            and not self._exit_has_room(ego, route, target, detections)
        ):
            # Crawling up to a green behind a slow lead, into an exit that is
            # full: stop at the line rather than in the box. A car rolling
            # through at speed keeps the latching below (Jason's scope,
            # 2026-12-04): stopping a moving car short of a green is its own risk.
            self.state = BehaviorState.APPROACH
            return BehaviorDecision(
                BehaviorState.APPROACH, self._stop_ceiling(target, distance, ego.speed_mps), "stop", target
            )

        if not yield_left and not self._must_stop(target, signals, distance, ego):
            # Rolling through. Latched only once the car is past the point of
            # stopping comfortably -- otherwise a light that goes red at 40 m
            # would be waved through on the strength of having been green.
            if self._committed(distance, ego):
                self.honoured[target.id] = ego_s
            self.state = BehaviorState.CRUISE
            self.target_id = None
            return _CRUISE

        self.state = BehaviorState.APPROACH
        return BehaviorDecision(
            BehaviorState.APPROACH,
            self._stop_ceiling(target, distance, ego.speed_mps),
            "arrived" if target.kind == "arrival" else "stop",
            target,
        )

    # -- helpers ------------------------------------------------------------ #

    def _stop_ceiling(self, target: ControlPoint, distance: float, speed: float) -> float:
        """Comfort braking if it fits when the stop is first required; if not
        (a yellow, a late read), the firm profile for the rest of this stop.
        Judged once: judged every tick, the ordinary lag mid-approach tripped
        it at every Nob Hill stop (2.9 m/s^2 instead of 2.0, measured)."""
        if self.stop_profile is None or self.stop_profile[0] != target.id:
            late = stop_ceiling(distance, speed) < speed - FIRM_STOP_SLACK_MPS
            decel = YELLOW_STOP_DECEL_MPS2 if late else COMFORT_DECEL_MPS2
            self.stop_profile = (target.id, decel)
        return stop_ceiling(distance, speed, self.stop_profile[1])

    def _track_waiters(
        self, ego: VehicleState, target: ControlPoint, detections: Sequence[Detection]
    ) -> None:
        """Note when each vehicle came to rest at another line of this
        all-way stop: at rest, facing the junction, `WAIT_MIN_M`-`WAIT_MAX_M`
        from its centre. One that leaves the zone is forgotten. A pedestrian
        on the corner is no driver, and a vehicle queued behind the ego cannot
        go first -- traffic keeps the same rule for the ego (`sim/agents.py`)."""
        cx, cy = target.position
        here = set()
        me = (ego.x, ego.y, ego.heading)
        for d in detections:
            if d.cls == "pedestrian" or queued_behind(me, (d.pose.x, d.pose.y, d.pose.heading)):
                continue
            dist = math.hypot(d.pose.x - cx, d.pose.y - cy)
            toward = math.cos(math.atan2(cy - d.pose.y, cx - d.pose.x) - d.pose.heading)
            if dist > WAIT_MAX_M or toward <= 0.7:
                continue
            # Kept while it edges up the queue; first noted when at rest.
            if d.id in self.waiters:
                here.add(d.id)
            elif d.speed_mps < MOVING_MPS and dist >= WAIT_MIN_M:
                here.add(d.id)
                self.waiters[d.id] = self.clock_s
        for gone in set(self.waiters) - here:
            del self.waiters[gone]

    @staticmethod
    def _exit_has_room(
        ego: VehicleState, route: Route, target: ControlPoint, detections: Sequence[Detection]
    ) -> bool:
        """Room on the ego's route past the box at a stop sign or a signal for
        the whole car plus `EXIT_MARGIN_M`: no vehicle at rest there.
        Pedestrians are the crossing's and the threat layer's, not this; so
        is a staged hazard car, which would otherwise hold the ego at its
        line for as long as it stands (a stalled car: up to 45 s)."""
        if target.kind not in ("stop_sign", "signal"):
            return True
        s_c = route.project(target.position)
        reach = JUNCTION_CLEAR_M * 0.45 + EGO_LENGTH_M + EXIT_MARGIN_M
        others = [(d.pose.x, d.pose.y, d.speed_mps) for d in detections if d.cls != "pedestrian" and not d.hazard]
        return not exit_blocked(route, s_c, s_c + reach, others)

    def _note_own_wait(self, ego: VehicleState, target: ControlPoint) -> None:
        """When the ego came to rest at this all-way stop, by the same rule as
        everyone else -- and the rule traffic keeps for it."""
        if self.stopped_at_s is not None:
            return
        cx, cy = target.position
        dist = math.hypot(ego.x - cx, ego.y - cy)
        toward = math.cos(math.atan2(cy - ego.y, cx - ego.x) - ego.heading)
        if ego.speed_mps < MOVING_MPS and WAIT_MIN_M <= dist <= WAIT_MAX_M and toward > 0.7:
            self.stopped_at_s = self.clock_s

    def _my_turn(self, ego: VehicleState, detections: Sequence[Detection]) -> bool:
        """First to stop goes first. A vehicle that came to rest more than
        `STOP_TIE_S` before the ego goes before it; one within that goes first
        if it is on the ego's right, until the box has stood empty
        `BOX_TIMEOUT_S` (a tie all round, each with a car on its right).
        Traffic keeps the same clock for the ego (`sim/agents.py`)."""
        mine = self.stopped_at_s if self.stopped_at_s is not None else self.clock_s
        free_for = self.clock_s - (self.box_clear_since_s or self.clock_s)
        where = {d.id: d for d in detections}
        for det_id, since in self.waiters.items():
            if since < mine - STOP_TIE_S:
                return False
            if since <= mine + STOP_TIE_S and free_for < BOX_TIMEOUT_S:
                d = where.get(det_id)
                if d is None:
                    continue
                dx, dy = d.pose.x - ego.x, d.pose.y - ego.y
                if math.cos(ego.heading) * dy - math.sin(ego.heading) * dx < 0:
                    return False
        return True

    def _cruise(self) -> BehaviorDecision:
        self.state = BehaviorState.CRUISE
        self.target_id = None
        self.stop_profile = None
        self.stopped_at_s = None
        self.waiters.clear()
        self.box_clear_since_s = None
        self.dwell_s = 0.0
        return _CRUISE

    def _next_point(
        self,
        route: Route,
        ego_s: float,
        control_points: Sequence[ControlPoint],
        window_m: float = APPROACH_M,
    ) -> ControlPoint | None:
        """The nearest un-honoured line from just behind out to `window_m`.

        Just behind, rather than strictly ahead, so a car that is mid-CREEP
        keeps the same target as it crosses the line instead of losing it and
        snapping back to CRUISE a metre early.
        """
        best, best_gap = None, math.inf
        for cp in control_points:
            if cp.id in self.honoured:
                continue
            gap = route.signed_gap(ego_s, cp.s)
            if -CLEARED_M <= gap < min(best_gap, window_m):
                best, best_gap = cp, gap
        return best

    def _expire(self, route: Route, ego_s: float) -> None:
        """Drop honoured lines once the car has travelled far enough since committing.

        `honoured` stores the ego's OWN arc length at the moment of latching,
        not the line's -- and this method measures distance travelled since
        that moment, `(ego_s - latched_s) % loop`. Two more obvious
        formulations were tried and both are wrong:

        1. `route.signed_gap(ego_s, s)`, comparing current position against
           the line: this is the SHORTEST-path signed distance, which folds
           at half a loop. A car that ticks forward continuously never
           notices -- the gap counts down past -COMMITMENT_MEMORY_M long
           before it would reach the fold. But a caller that jumps ego_s by
           most of a lap in one call (a dropped frame, or a test that samples
           coarsely) lands past the fold in a single step, where signed_gap
           reports the honoured line as freshly AHEAD again rather than far
           behind, and the entry would stay latched forever.

        2. `(ego_s - line_s) % loop`, i.e. storing the LINE's arc length and
           measuring the car's position relative to it: commitment only ever
           happens with the car just short of the line (that is what
           `_committed` means), so at the instant of latching this already
           evaluates to close to a full loop length -- not to zero. On the
           very next tick it is already past COMMITMENT_MEMORY_M and the
           entry is discarded immediately, defeating the latch on every
           commitment, on every lap. (`test_a_light_committed_to_is_not_...`
           didn't catch this because it runs on an open route, where the
           modulo degenerates to a plain subtraction and the bug can't occur;
           `test_a_commitment_survives_red_on_a_closed_loop` below exercises
           the closed-route case where it does.)

        Measuring travel since the moment of commitment instead is 0 exactly
        at latch time, grows monotonically as the car moves on, and has no
        fold: it only needs to clear COMMITMENT_MEMORY_M once, well before a
        genuine second lap brings the same line back into approach range.

        A `travelled <= loop / 2` upper bound was considered here (guard
        against an epsilon-backwards step wrapping to a value near a full
        loop, which would misread as "travelled nearly the whole loop" and
        expire the entry immediately after commit) and deliberately NOT
        added: it is not actually free. A genuine second-lap return to this
        same line -- exactly what `test_a_second_lap_stops_at_the_same_line_
        again` in `tests/test_behavior.py` exercises, jumping `ego_s` most of
        a lap forward in one call the way a dropped frame or a coarse-
        sampling caller would -- ALSO computes `travelled` close to the full
        loop length, for the same reason: both are "close to `loop`" under
        this one scalar, with nothing else here to tell them apart. Capping
        at `loop / 2` silently breaks that legitimate case (confirmed: it
        turns the pinned `BehaviorState.APPROACH` result into `CRUISE`,
        because the entry never expires and `_next_point` keeps skipping the
        line it should be re-approaching) while only guarding against a
        hazard that has never been observed (`self._expire`'s own docstring
        already flags this: measured minimum per-tick `ego_s` delta on the
        real Nob Hill lap is exactly 0.0 and never negative). Distinguishing
        the two would need extra state (e.g. the previous `ego_s`, to detect
        a genuine reversal directly) -- out of scope for a guard sold as
        free.
        """
        loop = route.length_m if route.closed else None
        stale = []
        for cp_id, latched_s in self.honoured.items():
            travelled = (ego_s - latched_s) % loop if loop else ego_s - latched_s
            if travelled > COMMITMENT_MEMORY_M:
                stale.append(cp_id)
        for cp_id in stale:
            del self.honoured[cp_id]

    def _phase(
        self, target: ControlPoint, signals: Mapping[str, SignalState]
    ) -> str | None:
        state = signals.get(target.id)
        return state.phase if state is not None else None

    def _must_stop(
        self,
        target: ControlPoint,
        signals: Mapping[str, SignalState],
        distance: float,
        ego: VehicleState,
    ) -> bool:
        if target.kind in ("stop_sign", "arrival"):
            return True
        if target.kind == "yield":
            return False  # only for traffic, which `_junction_step` decides
        phase = self._phase(target, signals)
        if phase is None:
            # No observed phase: the ego has not resolved this light by sight.
            # Unknown defaults to stop — the unsafe direction is proceeding on
            # an unverified green. (PlanContext used to treat missing as "off"
            # so a map bug could not park the car forever; perception absence
            # is a different claim and must not inherit that leniency.)
            return True
        if phase == "red":
            return True
        if phase == "yellow":
            # The dilemma zone: proceed only once stopping under comfort
            # deceleration is no longer possible AND enough of the yellow
            # remains to actually reach the line before it changes.
            #
            # Checking stopping distance alone (the pre-Task-8 rule) can
            # "commit" a car that is nowhere near clearing the junction: on
            # the real Nob Hill route the ego enters APPROACH_M already deep
            # into a 3 s yellow (its ~13 m/s approach eats nearly all of
            # APPROACH_M's margin, tuned against a slower 11.18 m/s
            # reference), becomes stopping-distance-committed with ~0.1 s of
            # yellow left, and is waved through a light it needs ~3 s to
            # reach -- crossing ~2.7 s into red. See
            # `test_a_yellow_that_cannot_be_cleared_in_time_must_stop_even_though_committed`
            # in `tests/test_behavior.py`, which reproduces this with the
            # measured numbers.
            if not self._committed_at_yellow(distance, ego):
                return True
            return not self._can_clear(target, signals, distance, ego)
        # green, flashing_yellow, or off.
        return False

    def _can_clear(
        self,
        target: ControlPoint,
        signals: Mapping[str, SignalState],
        distance: float,
        ego: VehicleState,
    ) -> bool:
        """True if the car can reach the line before the signal's phase changes.

        Only meaningful once `_committed` has already ruled out stopping
        comfortably -- this is the second half of the dilemma-zone question,
        "can I clear", not a replacement for the first.

        `time_to_change_s` is `None` only when the caller supplies no timing
        information at all -- the schema allows it, though `SignalController`
        (the only producer in this codebase) always fills it in. Treated as
        "cannot clear": a car already too close to stop comfortably, facing a
        signal whose remaining time is unknown, should not additionally be
        assumed to have enough of it -- the unsafe direction here is
        assuming clearance that is not confirmed, so unknown defaults to
        requiring a stop rather than to proceeding.
        """
        state = signals.get(target.id)
        left = state.time_to_change_s if state is not None else None
        if left is None or ego.speed_mps <= 0.0:
            return False
        return distance / ego.speed_mps <= left

    def _may_proceed(
        self,
        target: ControlPoint,
        signals: Mapping[str, SignalState],
        ego: VehicleState,
        detections: Sequence[Detection],
        *,
        distance: float = 0.0,
    ) -> bool:
        if target.kind == "arrival":
            return False  # the trip's own end: holds forever, by design
        if target.kind == "yield":
            return self._intersection_clear(ego, target, detections)
        if target.kind == "stop_sign":
            if not self._intersection_clear(ego, target, detections):
                self.box_clear_since_s = None
                return False
            if self.box_clear_since_s is None:
                self.box_clear_since_s = self.clock_s
            if self.stopped_at_s is None:
                # At its own line is waiting, wherever that line is: a route
                # turning at the junction puts it further out than the zone.
                self.stopped_at_s = self.clock_s
            if self.dwell_s < STOP_DWELL_S:
                return False
            return self._my_turn(ego, detections)
        phase = self._phase(target, signals)
        # Past the stop line: we already released into the box once. An
        # unresolved phase (lamp behind us) must not re-trap the car —
        # clearance alone decides recovery.
        if distance < 0.0:
            return self._intersection_clear(ego, target, detections)
        if phase in (None, "red", "yellow"):
            return False
        # Green (or flashing / off): still yield to anyone already in the box.
        return self._intersection_clear(ego, target, detections)

    @staticmethod
    def _oncoming(ego: VehicleState, target: ControlPoint, detections: Sequence[Detection]) -> bool:
        """Anyone coming the other way, toward this junction, inside the gap a
        left turn across them needs -- or already in it and moving."""
        tx, ty = target.position
        for d in detections:
            dist = math.hypot(d.pose.x - tx, d.pose.y - ty)
            if dist > LEFT_LOOK_M or d.speed_mps < MOVING_MPS:
                continue
            if abs(math.remainder(d.pose.heading - ego.heading, math.tau)) < math.pi - CROSS_TRAFFIC_HEADING_RAD:
                continue  # not the other way: cross traffic is the light's business
            toward = math.cos(math.atan2(ty - d.pose.y, tx - d.pose.x) - d.pose.heading)
            # Facing the junction, or inside it and not yet past its centre.
            if toward <= 0.5 and dist > JUNCTION_CLEAR_M * 0.45:
                continue
            if dist / d.speed_mps < LEFT_GAP_S or dist < JUNCTION_CLEAR_M * 0.45:
                return True
        return False

    @staticmethod
    def _crossing_due(ego: VehicleState, target: ControlPoint, detections: Sequence[Detection]) -> bool:
        """Crossing traffic -- not going the ego's way or the opposite one --
        moving toward this junction and due at it within `YIELD_GAP_S`, or
        already in it."""
        tx, ty = target.position
        for d in detections:
            if d.cls == "pedestrian":
                continue
            dist = math.hypot(d.pose.x - tx, d.pose.y - ty)
            if dist > YIELD_LOOK_M:
                continue
            diff = abs(math.remainder(d.pose.heading - ego.heading, math.tau))
            if diff < CROSS_TRAFFIC_HEADING_RAD or diff > math.pi - CROSS_TRAFFIC_HEADING_RAD:
                continue
            if dist < JUNCTION_CLEAR_M * 0.45:
                return True  # in the box
            toward = math.cos(math.atan2(ty - d.pose.y, tx - d.pose.x) - d.pose.heading)
            if d.speed_mps >= MOVING_MPS and toward > 0.5 and dist / d.speed_mps < YIELD_GAP_S:
                return True
        return False

    def _intersection_clear(
        self,
        ego: VehicleState,
        target: ControlPoint,
        detections: Sequence[Detection],
    ) -> bool:
        """True when no observed cross/opposing traffic occupies the junction.

        Same-direction leads are handled by the tracker's car-following, not
        here — this is the all-way-stop / unprotected-green question: is anyone
        already moving through the crossing we are about to enter?
        """
        tx, ty = target.position
        for d in detections:
            if d.cls == "pedestrian":
                continue  # someone crossing in front is the crossing's and the threat layer's
            dist = math.hypot(d.pose.x - tx, d.pose.y - ty)
            if dist > JUNCTION_CLEAR_M:
                continue
            heading_diff = abs(math.remainder(d.pose.heading - ego.heading, math.tau))
            if heading_diff < CROSS_TRAFFIC_HEADING_RAD:
                continue  # co-directional: not cross traffic
            if d.speed_mps >= MOVING_MPS or dist < JUNCTION_CLEAR_M * 0.45:
                return False
        return True

    @staticmethod
    def _committed(distance: float, ego: VehicleState) -> bool:
        """True once the car can no longer stop at the line with the firm
        braking a yellow is designed around (`YELLOW_STOP_DECEL_MPS2`).

        Comfort braking was the old bar, and it is too gentle for a light:
        measured on the 2.7 km Nob Hill loop, at 13.4 m/s the car latched
        itself committed 43 m out on green, the light went yellow at 39.5 m,
        and a 3 s yellow covers only 40 m -- it crossed 0.1 s into red twice
        a lap, though a firm stop fitted when the yellow came on.
        """
        return distance <= ego.speed_mps**2 / (2 * YELLOW_STOP_DECEL_MPS2)

    @staticmethod
    def _committed_at_yellow(distance: float, ego: VehicleState) -> bool:
        """`_committed`, as the car actually brakes: the tracker reaches the
        firm profile only after `TRACKER_LAG_S`, travelling that much further.
        Measured on grid_slow: yellow 4.7 m out at 4.4 m/s fitted 3.2 m on
        paper, and the car stopped 2.2 m over the line. Not used for the green
        latch, which would then latch at 45 m and run reds (see `_committed`).
        """
        v = ego.speed_mps
        return distance <= v * v / (2 * YELLOW_STOP_DECEL_MPS2) + TRACKER_LAG_S * v

    # -- lane change ---------------------------------------------------------- #

    def _lane_change_step(
        self, ego, route, ego_s, lanes, detections, limit_mps, dt, control_points=(), signals=None
    ) -> BehaviorDecision | None:
        if lanes is None:
            return None

        if self.lane_change is not None:
            self.lane_change.elapsed_s += dt
            if self.lane_change.returning:
                self.lane_change.returned_m += ego.speed_mps * dt
                # Checked here, ahead of a fresh outbound decision below,
                # deliberately: while `self.lane_change` is set the whole
                # method returns before ever reaching the "not held up ->
                # trigger a new change" logic, so a still-slow lead cannot
                # re-trigger outbound while the car is mid-return. Measured
                # without this ordering (i.e. clearing `lane_change` outright
                # on timer expiry, the pre-fix behaviour): the same held-up
                # lead re-triggered a fresh outbound change ~1 s into the
                # unlabelled coast back, before the car had settled, three
                # times in one 600 s Nob Hill run.
                return self._advance_return(ego, lanes)
            if self._lane_ends_within(
                lanes, ego_s, self.lane_change.direction, self._return_runout_m(ego)
            ) and not self._alongside(route, ego_s, detections):
                # The lane the car is in (or crossing into) stops ahead --
                # a kerbside lane at a corner where the cross street is
                # narrower. Turn round now, with room to be home before it
                # ends; measured before this the car carried a pass round
                # the corner and drove 2.9 m up the pavement of the side
                # street.
                self._begin_return()
                return self._advance_return(ego, lanes)
            if self.lane_change.phase == PASSING:
                return self._advance_pass(route, ego_s, detections, limit_mps, dt)
            return self._advance_outbound(ego, lanes)

        lead = self._lead_holding_us_up(route, ego_s, detections, limit_mps)
        if lead is None:
            return None

        # R1's minimum adaptation to the carriageway model. The lane count is
        # not permission -- `LaneSet.may_change_at` is -- and the direction is
        # no longer always left: on both shipped scenes the ego already drives
        # the leftmost forward lane, so the only legal change is right. Left is
        # still tried first, since overtaking on the left is what a driver does
        # wherever the road allows it.
        current = lanes.ego
        direction = next((d for d in (+1, -1) if lanes.may_change_at(ego_s, d)), None)
        if direction is None:
            return None
        target = lanes.neighbour(direction)
        if target is None:
            return None
        gap = route.signed_gap(ego_s, route.project((lead.pose.x, lead.pose.y)))
        room = self._pass_room_m(
            ego,
            lead_speed_mps=lead.speed_mps,
            lead_length_m=lead.size.length,
            gap_m=gap,
            limit_mps=limit_mps,
        )
        if room > self._next_stop_line_m(route, ego_s, control_points, signals) or self._lane_ends_within(
            lanes, ego_s, direction, room
        ):
            # The whole pass -- out, past, and home -- must fit before the
            # lane ends and before the next stop line, or it is not begun.
            return None
        if not self._gap_is_acceptable(
            route, ego_s, detections, direction, ego.speed_mps, target.offset_m
        ):
            return None

        self.lane_change = LaneChange(current.id, target.id, direction, lead_id=lead.id)
        return self._changing()

    # -- the three phases of one manoeuvre ------------------------------------ #

    def _advance_outbound(self, ego, lanes: "LaneSet") -> BehaviorDecision:
        """Cross into the target lane; stop crossing when the car is IN it.

        The outbound phase used to end on a fixed clock, and that clock was
        calibrated for a speed the manoeuvre removes -- see `LANE_CHANGE_RAMP_S`.
        It ends on arrival now, which is the same shape
        `_advance_return` has always had at the other end: a geometric
        condition (`_settled_in`) with a time backstop behind it
        (`LANE_CHANGE_OUTBOUND_MAX_S`).

        The two exits are NOT interchangeable and the difference is the whole
        point of the phase. Arriving hands over to `PASSING`, where the car
        holds the lane it has reached and works on getting past the lead.
        Running out of time means the traverse failed -- the car is somewhere
        between two lanes and no longer converging -- so it goes straight home
        and `_decline` stops it immediately trying the same thing again.
        """
        lc = self.lane_change
        assert lc is not None
        target = lanes.by_id(lc.to_lane_id)
        if self._settled_in(target, ego):
            lc.phase = PASSING
        elif target is None or lc.elapsed_s >= LANE_CHANGE_OUTBOUND_MAX_S:
            self._decline(lc.lead_id)
            self._begin_return()
        return self._changing()

    def _advance_pass(self, route, ego_s, detections, limit_mps, dt) -> BehaviorDecision:
        """Hold the target lane until the lead is behind -- or until it is
        clear that it will not be.

        This is the half of the manoeuvre that was missing. Without it the car
        arrived in the target lane and turned round on the same tick, so it
        made a lateral excursion, came back, and did it again: 0 of 14
        episodes across both scenes ever got past the vehicle they were
        triggered by (`tests/test_lane_changes.py`).

        Four ways out, three of them clean:

        * the lead is behind, with clearance (`_passed`) -- the manoeuvre
          worked;
        * the lead is gone from `detections` -- there is nothing left to pass;
        * the lead is ahead but no longer holding the car up, by the same
          `_holds_us_up` test that started this: it has got going again, or it
          has simply driven away beyond `LANE_CHANGE_LOOKAHEAD_M`. Measured on
          Nob Hill at t=388.5 s, where the lead accelerated from 1.70 to
          3.91 m/s and pulled from 15 m to 33 m while the ego was crawling
          round a fillet at 1.6 m/s. Asked only while the lead is still AHEAD:
          between "alongside" and "clear" the gap is small and negative, which
          is not a reason to abandon a pass half made;
        * `LANE_CHANGE_PASS_MAX_S` elapsed -- the car is not gaining and is
          not going to, so it goes home and `_decline` keeps it from trying
          this lead again immediately.

        Only the last sets a cooldown. The first three are not failures.

        The car keeps the `lane_change_*` label through this phase, which is
        the one uncomfortable thing here: it is holding a lane, not changing
        one. It gets the label because `target_lane_id` and the label travel
        together on `BehaviorDecision`, and dropping the label while keeping
        the target lane would put the car a full lane width off `ego_route`
        on frames the phase's lane-holding guard measures -- ruling Q14's
        "motion with no label" again. The wire has no `overtake` maneuver to
        say the true thing (`schema.Maneuver`), and adding one is a contract
        change. `MAX_LABELLED_RUN_S` in `tests/test_lane_changes.py` is what
        keeps this from becoming a way of labelling anything away.
        """
        lc = self.lane_change
        assert lc is not None
        lc.pass_s += dt
        if lc.requested:
            # Nothing to pass and no clock: the driver chose this lane.
            return self._changing()
        lead = next((d for d in detections if d.id == lc.lead_id), None)
        gap = (
            None
            if lead is None
            else route.signed_gap(ego_s, route.project((lead.pose.x, lead.pose.y)))
        )
        if (
            lead is None
            or self._passed(gap, lead)
            or (gap > 0 and not self._holds_us_up(gap, lead, limit_mps))
        ):
            self._begin_return()
        elif lc.pass_s >= LANE_CHANGE_PASS_MAX_S:
            self._decline(lc.lead_id)
            self._begin_return()
        return self._changing()

    def request_lane_change(
        self,
        direction: int,
        ego: VehicleState,
        route: Route,
        ego_s: float,
        lanes: "LaneSet | None",
        detections: Sequence[Detection],
        control_points: Sequence[ControlPoint] = (),
        signals: Mapping[str, SignalState] | None = None,
    ) -> tuple[bool, str]:
        """The driver signalled `direction` (+1 left, -1 right) under Assist or
        FSD. Start a lane change that way if it is legal and safe now -- by the
        very checks an overtake must pass -- or say plainly why not. Signalling
        back toward home while in (or heading for) a requested lane goes home."""
        side = "left" if direction > 0 else "right"
        lc = self.lane_change
        if lc is not None:
            if lc.requested and not lc.returning and direction == -lc.direction:
                self._begin_return()
                return True, "returning to your lane"
            return False, "already changing lanes"
        if lanes is None:
            return False, "no lane markings here"
        if self.state is not BehaviorState.CRUISE:
            return False, "stopping ahead"
        target = lanes.neighbour(direction)
        if target is None or not lanes.may_change_at(ego_s, direction):
            return False, f"no lane to the {side}"
        runout = self._return_runout_m(ego) + LANE_CHANGE_REQUEST_ROOM_M
        if self._lane_ends_within(lanes, ego_s, direction, runout):
            return False, f"the {side} lane ends ahead"
        if self._next_stop_line_m(route, ego_s, control_points, signals) < runout:
            return False, "too close to the junction"
        if not self._gap_is_acceptable(
            route, ego_s, detections, direction, ego.speed_mps, target.offset_m
        ):
            return False, f"traffic in the {side} lane"
        self.lane_change = LaneChange(lanes.ego.id, target.id, direction, requested=True)
        return True, f"changing lane {side}"

    def _junction_abort(
        self,
        junction: BehaviorDecision,
        ego: VehicleState,
        lanes: "LaneSet | None",
        dt: float,
    ) -> BehaviorDecision:
        """Give a lane change interrupted by a junction a way to end honestly.

        A junction constraint outranking a lane change is right, and this
        keeps it: `state`, `speed_ceiling_mps` and `target` are the junction's
        untouched, so the car brakes for the line exactly as it did before and
        `_junction_step` -- Phase 1's body, heavily tested -- needs no change.

        What this adds is the abort. Simply discarding `self.lane_change`
        (the pre-R4 behaviour) does not undo the manoeuvre; it only stops
        describing it. The aim-point blend in `plan/control.py` snaps back to
        0 the same tick, and the car coasts home under ordinary pure pursuit
        while up to a lane width off its route, with `stop` on the wire and
        nothing anywhere saying it is between lanes. That is ruling Q14's
        "motion with no label" on the path the return phase did not cover; it
        put the peak lateral offset outside a labelled change at 3.50 m on
        grid-loop and 2.32 m on Nob Hill, against a 2.0 m guard.

        So an interrupted change is turned round rather than dropped:
        `_begin_return` flips an outbound commitment into the mirror-labelled
        trip home (a change already returning just keeps going), and the
        lane-change label and target lane ride out alongside the junction's
        ceiling until `_advance_return` ends it -- on settling, or on
        `LANE_CHANGE_RETURN_MAX_M` of driving. A car held at a red keeps
        the label for the whole light: it IS still between lanes, and the
        return resumes the moment it rolls (`LaneChange.returned_m`).
        The wire says `lane_change_*` rather than `stop` for those few tenths
        of a second, deliberately: the label describes the LATERAL manoeuvre,
        which is the one still happening and the one nothing else reports,
        while the stop it is braking for is already on the wire as a speed
        and a control point.

        Refusing to START a change on a junction approach was the other
        candidate, and measurement rejected it as the primary fix: of the
        five interrupts recorded across both scenes, four begin with no
        control point inside `APPROACH_M` at all -- including both 3.5 m
        breaches on grid-loop -- so declining to start would have prevented
        one of five and neither of the worst two. A change already under way
        when a light turns needs this path regardless.
        """
        if self.lane_change is None or lanes is None:
            # No manoeuvre to abort -- or no lane geometry to abort toward,
            # in which case there is nothing to steer home to and holding a
            # label over it would be the same lie in the other direction.
            self.lane_change = None
            return junction
        if self.lane_change.returning:
            self.lane_change.elapsed_s += dt
            self.lane_change.returned_m += ego.speed_mps * dt
        else:
            self._begin_return()
        back = self._advance_return(ego, lanes)
        if back is None:
            return junction
        return BehaviorDecision(
            state=junction.state,
            speed_ceiling_mps=junction.speed_ceiling_mps,
            maneuver=back.maneuver,
            target=junction.target,
            target_lane_id=back.target_lane_id,
        )

    @staticmethod
    def _lane_ends_within(lanes: "LaneSet", ego_s: float, direction: int, distance_m: float) -> bool:
        """Does the lane one step `direction` over stop within `distance_m`?"""
        return lanes.legal_for(ego_s, direction, distance_m) < distance_m

    @staticmethod
    def _return_runout_m(ego: VehicleState) -> float:
        """Forward distance a trip home needs, plus the car's own length so
        its tail is in too.

        One return ramp at the current speed -- or, when that is further, the
        distance to a standstill braking at `LANE_END_DECEL_MPS2`. A lane
        ends at a corner, and a car returning for a corner is braking for it;
        held at the straight-road figure, a 100 m Nob Hill block allowed no
        completed overtake at all (0 of 3, measured).
        """
        v = ego.speed_mps
        return min(v * LANE_CHANGE_RAMP_S, v * v / (2 * LANE_END_DECEL_MPS2)) + EGO_LENGTH_M

    @classmethod
    def _pass_room_m(
        cls,
        ego: VehicleState,
        *,
        lead_speed_mps: float,
        lead_length_m: float,
        gap_m: float,
        limit_mps: float,
    ) -> float:
        """Lane needed ahead to pass the lead and be home again, or inf when
        no legal pass gains on it.

        Priced at the speed the pass will be driven -- `PASS_DELTA_MPS` over
        the lead, capped at the limit -- not the speed the car is doing when
        it decides. Measured with the old decision-speed figure: a car at
        4 m/s behind a 4.2 m/s lead, 60 m before a stop sign, judged 40 m of
        room enough, pulled out and stopped at the line still in the kerb
        lane. Three parts: the outbound ramp, the overtake (closing `gap`
        plus both half-lengths plus the pass buffer at the speed advantage),
        and the trip home -- all at the pass speed. The out ramp and the
        overtake overlap (closing continues while moving across), so they
        cost whichever is longer, not their sum.
        """
        closing = max(0.0, gap_m) + (EGO_LENGTH_M + lead_length_m) / 2.0 + LANE_CHANGE_PASS_BUFFER_M
        best = math.inf
        # The driver picks the pass speed: whichever of a modest advantage
        # over the lead or the limit itself needs the least lane.
        for v_pass in {min(limit_mps, lead_speed_mps + PASS_DELTA_MPS), limit_mps}:
            gain = v_pass - lead_speed_mps
            if gain < MIN_PASS_GAIN_MPS:
                continue
            # The car closes on the lead while it moves across, so getting
            # out and getting past overlap: whichever takes longer.
            out_and_past = max(v_pass * LANE_CHANGE_RAMP_S, v_pass * closing / gain)
            at_pass_speed = VehicleState(x=ego.x, y=ego.y, heading=ego.heading, speed_mps=v_pass)
            best = min(best, out_and_past + cls._return_runout_m(at_pass_speed))
        return best

    @staticmethod
    def _next_stop_line_m(route, ego_s: float, control_points, signals=None) -> float:
        """Distance to the next line ahead the car will have to stop at, or
        inf. Such a line ends any pass: the car must be back in its lane to
        stop there. A signal showing green is not one -- passing through a
        junction on green is legal, and counting every signal cut 74 m grid
        blocks below the ~115 m a pass needs, leaving no lane change in any
        replay on either scene (measured)."""
        signals = signals or {}
        ahead = []
        for cp in control_points:
            if cp.kind == "signal":
                state = signals.get(cp.id)
                if state is not None and state.phase == "green":
                    continue
            d = route.signed_gap(ego_s, cp.s)
            if d > 0.0:
                ahead.append(d)
        return min(ahead, default=math.inf)

    def _alongside(self, route, ego_s: float, detections) -> bool:
        """Is the lead of the current change beside the car -- too close
        ahead or behind to turn into its lane?"""
        lc = self.lane_change
        lead = next((d for d in detections if d.id == lc.lead_id), None) if lc else None
        if lead is None:
            return False
        gap = route.signed_gap(ego_s, route.project((lead.pose.x, lead.pose.y)))
        clearance = (EGO_LENGTH_M + lead.size.length) / 2.0 + LANE_CHANGE_PASS_BUFFER_M
        return -clearance < gap < clearance

    def _begin_return(self) -> None:
        """Flip an outbound commitment into a labelled trip back.

        Swapping the ids and negating `direction` is enough to make
        `_changing()` emit the mirror-image decision (`lane_change_right`
        after an outbound `lane_change_left`, `target_lane_id` now the
        original home lane) with no other code path needing to know a
        return is under way -- `_changing()` itself stays unchanged.
        """
        lc = self.lane_change
        assert lc is not None
        lc.blend_at_return = lc.blend
        lc.from_lane_id, lc.to_lane_id = lc.to_lane_id, lc.from_lane_id
        lc.direction = -lc.direction
        lc.elapsed_s = 0.0
        lc.returned_m = 0.0
        lc.phase = RETURNING

    def _tick_blend(self) -> None:
        """Move `LaneChange.blend` to where the manoeuvre says the aim point is now.

        Going out and while passing, the blend ramps 0 -> 1 on the minimum-jerk
        curve over `LANE_CHANGE_RAMP_S` (`elapsed_s` keeps running across the
        outbound -> passing hand-over, so the blend does not restart). Coming back
        it ramps `blend_at_return` -> 0, over a span scaled by how far across the
        car was: a return begun mid-traverse, by a junction, starts from where the
        car is and does not jump to the far lane's centreline first.

        This is what the step-input return lacked. `_begin_return` swaps the lane
        ids, so the old controller's aim route during a return WAS the home lane,
        and there was nothing left to blend toward: the aim snapped to a lane up to
        3.6 m away on the first tick (8.6 m/s^2 at 9.5 m/s, measured).
        """
        lc = self.lane_change
        if lc is None:
            return
        if lc.phase == RETURNING:
            span = max(LANE_CHANGE_RAMP_S * lc.blend_at_return, LANE_CHANGE_RETURN_MIN_S)
            lc.blend = lc.blend_at_return * (1.0 - _minimum_jerk(lc.elapsed_s / span))
        else:
            lc.blend = _minimum_jerk(lc.elapsed_s / LANE_CHANGE_RAMP_S)

    def _advance_return(self, ego, lanes: "LaneSet") -> BehaviorDecision | None:
        """Continue (or end) the labelled trip back to the home lane.

        Ends on whichever comes first: settling within `LANE_CHANGE_SETTLE_M`
        of the home lane's centreline (the real condition -- the manoeuvre is
        over when the car is in a lane), or `LANE_CHANGE_RETURN_MAX_M` of
        driving (the backstop for whatever prevents that, so this cannot hang
        the FSM indefinitely -- while a car that is not moving is not given
        up on, see `LaneChange.returned_m`).
        """
        lc = self.lane_change
        assert lc is not None
        home = lanes.by_id(lc.to_lane_id)
        if self._settled_in(home, ego) or (
            lc.returned_m >= LANE_CHANGE_RETURN_MAX_M and lc.elapsed_s >= LANE_CHANGE_RETURN_MAX_S
        ):
            self.lane_change = None
            return None
        return self._changing()

    @staticmethod
    def _settled_in(lane, ego) -> bool:
        """Is the car IN `lane`, as opposed to on its way to or from it?

        One predicate for both ends of the manoeuvre. `lane is None` is False
        rather than True: a lane that is not in the set is not a lane the car
        can be said to have reached, and the callers treat that as a failed
        phase rather than a completed one.
        """
        return (
            lane is not None
            and abs(lane.route.lateral_offset((ego.x, ego.y))) < LANE_CHANGE_SETTLE_M
        )

    @staticmethod
    def _passed(gap: float, lead: Detection) -> bool:
        """Is `lead` behind the ego, with real clearance?

        `gap` is centre to centre along the route, so two vehicles are still
        overlapping until it reaches half of each of their lengths -- which
        for the 11.5 m bus in `sim/agents.py::_PROFILES` is 8.1 m, not the 0 m
        a naive "gap < 0" test would accept. Declaring a pass while the cars
        are alongside would steer the ego back into the space the lead is
        occupying, so the lead's OWN length is read from the detection and
        `LANE_CHANGE_PASS_BUFFER_M` is added on top.
        """
        clearance = (EGO_LENGTH_M + lead.size.length) / 2.0 + LANE_CHANGE_PASS_BUFFER_M
        return gap < -clearance

    def _decline(self, lead_id: str | None) -> None:
        """Leave this vehicle alone for a while: the last attempt gained
        nothing. See `LANE_CHANGE_RETRY_COOLDOWN_S`.
        """
        if lead_id is not None:
            self.cooldown[lead_id] = LANE_CHANGE_RETRY_COOLDOWN_S

    def _tick_cooldown(self, dt: float) -> None:
        for lead_id in [k for k, left in self.cooldown.items() if left <= dt]:
            del self.cooldown[lead_id]
        for lead_id in self.cooldown:
            self.cooldown[lead_id] -= dt

    def _changing(self) -> BehaviorDecision:
        assert self.lane_change is not None
        label = (
            "lane_change_left" if self.lane_change.direction > 0 else "lane_change_right"
        )
        if self.lane_change.holding:
            # In the lane the driver asked for and staying there: that is
            # keeping a lane, and the indicator (derived from this label in
            # `plan/control.py`) cancels, as a stalk does once you are across.
            label = "keep_lane"
        return BehaviorDecision(
            state=BehaviorState.CRUISE,
            speed_ceiling_mps=math.inf,
            maneuver=label,
            target=None,
            target_lane_id=self.lane_change.to_lane_id,
        )

    @staticmethod
    def _holds_us_up(gap: float, lead: Detection, limit_mps: float) -> bool:
        """Is this lead, at this gap, close enough and slow enough to be
        costing real time?

        One predicate, asked at both ends: it is what starts a manoeuvre
        (`_lead_holding_us_up`) and, asked again every tick of the passing
        phase, what ends one that no longer has a reason. A lead that gets
        going again, or that simply drives away, stops holding the car up and
        there is nothing left to pass.
        """
        return gap < LANE_CHANGE_LOOKAHEAD_M and lead.speed_mps < limit_mps * SLOW_LEAD_FRACTION

    def _lead_holding_us_up(self, route, ego_s, detections, limit_mps) -> Detection | None:
        """The nearest lead close enough and slow enough to be costing real time.

        Returns the detection rather than a bool, so the manoeuvre can record
        WHICH vehicle it is for (`LaneChange.lead_id`) and the passing phase
        can ask about that one specifically.

        Nearest rather than first: `detections` is in agent order, and with
        two slow cars ahead the manoeuvre is about the one the car is actually
        stuck behind.

        Vehicles on `cooldown` are skipped -- an attempt on them just failed,
        and trying again immediately is the cycling this fixes. They are
        skipped rather than merely deprioritised: were a declined lead allowed
        to trigger a change whenever no other candidate existed, the cooldown
        would do nothing at all on either shipped scene, where measured every
        one of the 14 attempts was against the same vehicle.
        """
        best, best_gap = None, math.inf
        for d in detections:
            if d.lane_offset != 0 or d.id in self.cooldown:
                continue
            gap = route.signed_gap(ego_s, route.project((d.pose.x, d.pose.y)))
            if 0 < gap < best_gap and self._holds_us_up(gap, d, limit_mps):
                best, best_gap = d, gap
        return best

    @staticmethod
    def _gap_is_acceptable(
        route,
        ego_s,
        detections,
        direction: int,
        ego_speed_mps: float | None = None,
        target_offset_m: float | None = None,
    ) -> bool:
        """Room in the target lane, now and for as long as the change takes.

        The flat gaps alone approve a car 14 m behind doing 7 m/s against an ego doing 2.2: it
        closes at 4.8 m/s and arrives inside the 4.5 s ramp (grid-merge seed 11, -2.0 m). With
        `ego_speed_mps` the required gap also grows by the distance the pair closes over the
        ramp, behind (a faster car) and ahead (a slower one) alike.
        """
        for d in detections:
            if target_offset_m is None:
                if d.lane_offset != direction:
                    continue
            elif abs(route.lateral_offset((d.pose.x, d.pose.y)) - target_offset_m) > _TARGET_CORRIDOR_M:
                # Where the car IS, not which lane it rounds to: one sliding into the target lane
                # rounds to the ego's own lane and was invisible to this check (grid-merge seed 11:
                # veh_03, 24 m back at 6.8 m/s and mid-slide, cut off by an outbound ego).
                continue
            gap = route.signed_gap(ego_s, route.project((d.pose.x, d.pose.y)))
            rear, front = MIN_REAR_GAP_M, MIN_FRONT_GAP_M
            if ego_speed_mps is not None:
                rear += max(0.0, d.speed_mps - ego_speed_mps) * LANE_CHANGE_RAMP_S
                front += max(0.0, ego_speed_mps - d.speed_mps) * LANE_CHANGE_RAMP_S
            if -rear < gap < front:
                return False
        return True


def _turns_left(route: Route, s: float) -> bool:
    """Whether `route` turns left within `LEFT_TURN_SPAN_M` past `s`."""
    turn = math.remainder(route.heading_at(route.normalise(s + LEFT_TURN_SPAN_M)) - route.heading_at(route.normalise(s)), math.tau)
    return turn > LEFT_TURN_RAD
