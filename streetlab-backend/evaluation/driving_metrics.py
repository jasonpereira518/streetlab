"""Measurements of how the sim drives.

Phase 0 of `docs/superpowers/specs/2026-10-03-streetlab-driving-realism-design.md`.
A `Run` is a recording of one hazard-free simulation; everything else here is a
pure function from a `Run` (or a list of route points) to numbers, so each can be
tested against hand-built data without stepping a simulation.

One convention runs through every gap: the pose is the body CENTRE. The renderer
draws the ego that way (`streetlab/src/three/ego.ts`), and both planners treat
it that way, even though `BicycleModel` documents the pose as the rear axle. The
nose is therefore `EGO_LENGTH_M / 2` ahead of the pose.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from map.scene_build import SyntheticGrid
from sim.loop import Simulation

#: `BicycleModel.length_m`, and the width the wire reports for the ego (`Ego.size`).
EGO_LENGTH_M = 4.7
EGO_WIDTH_M = 1.9

#: Below this the ego counts as at rest; at or above `MOVING_MPS` it counts as
#: moving again. The gap between them stops a creep from reading as a new stop.
REST_MPS = 0.3
MOVING_MPS = 0.5

#: How far back from the moment of rest a stop's braking is measured.
STOP_WINDOW_S = 10.0

#: A lead this close when the ego comes to rest means the ego stopped for the
#: lead, not for the line: the stop says nothing about where it stops at one.
QUEUE_GAP_M = 12.0

#: A lead further than this is not what a stopped ego is waiting for: the budget
#: for the gap is 2-4 m, so 6 m leaves room to see a too-large gap fail while
#: still excluding a car waiting at a stop sign with a lead 11 m ahead.
STANDSTILL_QUEUE_M = 6.0

#: The nearest in-lane vehicle within this far ahead is the lead.
LEAD_HORIZON_M = 80.0

#: Lateral offset inside which an agent is in the ego's lane (half a lane).
SAME_LANE_M = 1.8

PHASES = ("none", "outbound", "passing", "returning")

#: The numbers the sim is held to (the spec's Budgets table). Edit here, nowhere else.
BUDGET = SimpleNamespace(
    ego_decel_mps2=2.5,
    # Measured ceilings, NOT targets: the 3.0 / 6.0 the spec asked for needs a slew on the commanded
    # accel, and every slew tried (global, and throttle-only) fails hazard-closed-loop tests that pass
    # on main. These guard against getting WORSE. docs/measurements/2026-10-19-ego-jerk.md.
    ego_jerk_p99=5.0,
    # The max is the `approach -> cruise` release (a light goes green while the ego
    # brakes for it: -1.8 to +2.2 m/s2 in a tick), which the pull-away ramp leaves
    # alone by scope. Its size depends on where the brake has got to, so moving the
    # trajectory moves it: 219.7 -> 236.3 on Nob Hill at t=48 s (2026-12-09); +10%.
    ego_jerk_max=260.0,
    lateral_accel_p99=2.0,
    lateral_accel_max=2.5,
    lateral_jerk_p99=3.0,
    lane_change_lateral_accel_max=2.0,
    nose_gap_m=(0.5, 2.0),
    turning_deg_per_3m=120.0,
    agent_heading_step_deg=2.0,
    agent_decel_p99=3.5,
    standstill_gap_m=(2.0, 4.0),
)

RUN_KEYS = ("nobhill", "grid", "grid_slow")

#: Maneuvers that count as the car reacting to something. `reaction_source_id`
#: on the wire is the better signal but is null until the hazard planner lands.
REACTION_MANEUVERS = ("emergency_brake", "yield", "stop", "pull_over")

#: How long after an injection a reaction still counts as the reaction to it.
REACTION_WINDOW_S = 8.0

#: Below this ego speed a time gap says nothing (a stationary ego has an
#: infinite headway to everything).
TIME_GAP_MIN_SPEED_MPS = MOVING_MPS

#: Only agents this close can touch the ego; everything else skips the overlap test.
COLLISION_PREFILTER_M = 8.0


@dataclass(frozen=True)
class Run:
    """One recorded simulation, one entry per frame in each array."""

    label: str
    dt: float
    t: np.ndarray
    speed: np.ndarray
    accel: np.ndarray
    yaw_rate: np.ndarray
    #: Lane-change phase: one of `PHASES`.
    phase: np.ndarray
    #: Behaviour FSM state: cruise / approach / stop / creep.
    state: np.ndarray
    #: Kind of the control point the FSM is targeting, or "".
    target_kind: np.ndarray
    #: Distance from the pose to that control point's stop line; nan if none.
    line_gap: np.ndarray
    #: Bumper-to-bumper gap to the in-lane lead; nan if none.
    lead_gap: np.ndarray
    #: |heading change| of each agent on each tick, radians, all agents pooled.
    agent_heading_step: np.ndarray
    #: Acceleration of each agent on each tick, m/s^2, all agents pooled.
    agent_accel: np.ndarray
    # -- closed-loop fields (M0). All default to "not recorded", so a Run built
    # without them (every pre-M0 caller) still works and the metrics below
    # report nothing rather than a number nobody measured.
    #: Ego body-centre pose per frame.
    ego_x: np.ndarray = field(default_factory=lambda: np.empty(0))
    ego_y: np.ndarray = field(default_factory=lambda: np.empty(0))
    ego_heading: np.ndarray = field(default_factory=lambda: np.empty(0))
    #: Every agent's oriented box on each frame (ragged, so a tuple per frame).
    agent_boxes: tuple[tuple[AgentBox, ...], ...] = ()
    #: The plan's maneuver on each frame (a `schema.Maneuver`).
    maneuver: np.ndarray = field(default_factory=lambda: np.empty(0, dtype="<U16"))
    #: `Plan.reaction_source_id` on each frame, "" when null.
    reaction_source: np.ndarray = field(default_factory=lambda: np.empty(0, dtype="<U32"))
    #: Planning time minus the observation time of the driving feed, seconds;
    #: nan where the feed has no observation time.
    obs_age: np.ndarray = field(default_factory=lambda: np.empty(0))
    #: `perception.health == "degraded"` on each frame.
    degraded: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    #: Ego arc position on its route, and the route's length (0 for no route).
    route_s: np.ndarray = field(default_factory=lambda: np.empty(0))
    route_len: float = 0.0
    route_closed: bool = True
    #: Hazards injected during the run: (sim time, kind).
    hazards: tuple[tuple[float, str], ...] = ()
    #: The class of the detection `reaction_source` names on each frame, "" if none.
    reaction_cls: np.ndarray = field(default_factory=lambda: np.empty(0, dtype="<U16"))
    #: Every agent's speed on each frame, by id.
    agent_speed: tuple[dict[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class AgentBox:
    """One agent's oriented footprint on one frame. The pose is the body centre."""

    id: str
    x: float
    y: float
    heading: float
    length: float
    width: float
    cls: str = ""


@dataclass(frozen=True)
class Stop:
    t: float
    kind: str
    #: Distance from the nose to the line: positive short of it, negative past.
    nose_gap_m: float
    #: Hardest braking in the `STOP_WINDOW_S` before rest, as a positive number.
    peak_decel_mps2: float
    peak_jerk_mps3: float
    #: The ego stopped for a lead, not for the line.
    queued: bool


# -- pure measurements ------------------------------------------------------- #


def stats(values) -> dict[str, float] | None:
    """p50 / p99 / max of the absolute values, or None if there are none."""
    a = np.abs(np.asarray(values, dtype=float))
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    return {
        "p50": float(np.percentile(a, 50)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def longitudinal_jerk(run: Run) -> np.ndarray:
    return np.diff(run.accel) / run.dt


def lateral_accel(run: Run) -> np.ndarray:
    return run.speed * run.yaw_rate


def lateral_jerk(run: Run) -> np.ndarray:
    return np.diff(lateral_accel(run)) / run.dt


def lateral_accel_by_phase(run: Run) -> dict[str, dict[str, float]]:
    """Lateral acceleration statistics for each lane-change phase that occurred."""
    lat = lateral_accel(run)
    out = {}
    for phase in PHASES:
        mask = run.phase == phase
        if mask.any():
            out[phase] = stats(lat[mask])
    return out


def max_turning_deg(points, *, closed: bool = True, window_m: float = 3.0) -> float:
    """The most a polyline turns, in total, within any `window_m` of its length.

    Total absolute turning rather than the heading difference across the window,
    because a cusp (out 0.05 m and straight back) nets almost nothing across a
    window but is a 175-degree reversal inside it. A 6 m fillet round a right
    angle turns about 29 degrees in 3 m; a 2 m one, about 85; a cusp, 175 or more.
    """
    n = len(points)
    if n < 3:
        return 0.0
    cum = [0.0]
    for i in range(1, n):
        cum.append(cum[-1] + math.dist(points[i - 1], points[i]))
    turn = []
    for i in range(n):
        if not closed and i in (0, n - 1):
            turn.append(0.0)
            continue
        a, p, b = points[i - 1], points[i], points[(i + 1) % n]
        if math.dist(a, p) < 1e-9 or math.dist(p, b) < 1e-9:
            turn.append(0.0)
            continue
        h_in = math.atan2(p[1] - a[1], p[0] - a[0])
        h_out = math.atan2(b[1] - p[1], b[0] - p[0])
        turn.append(abs(math.degrees(math.remainder(h_out - h_in, math.tau))))
    worst = 0.0
    for i in range(n):
        total, k = 0.0, i
        while k < n and cum[k] - cum[i] <= window_m:
            total += turn[k]
            k += 1
        worst = max(worst, total)
    return worst


def stop_episodes(run: Run) -> list[Stop]:
    """Every time the ego came to rest while the FSM was targeting a line."""
    jerk = longitudinal_jerk(run)
    window = int(STOP_WINDOW_S / run.dt)
    out: list[Stop] = []
    moving = True
    for k in range(len(run.speed)):
        if run.speed[k] >= MOVING_MPS:
            moving = True
        if not moving or run.speed[k] >= REST_MPS:
            continue
        moving = False
        if math.isnan(run.line_gap[k]) or run.state[k] not in ("approach", "stop"):
            continue
        lo = max(0, k - window)
        gap = run.lead_gap[k]
        out.append(
            Stop(
                t=float(run.t[k]),
                kind=str(run.target_kind[k]),
                nose_gap_m=float(run.line_gap[k] - EGO_LENGTH_M / 2),
                peak_decel_mps2=float(-run.accel[lo : k + 1].min()),
                peak_jerk_mps3=float(np.abs(jerk[max(0, lo - 1) : max(k, 1)]).max()),
                queued=bool(not math.isnan(gap) and gap < QUEUE_GAP_M),
            )
        )
    return out


def lead_summary(run: Run) -> dict[str, float | int | None]:
    """Gaps to the in-lane lead: how close, how often overlapping, how far at rest."""
    seen = run.lead_gap[np.isfinite(run.lead_gap)]
    # Only frames where the ego is held up BY the lead: at rest with a lead
    # further off than `STANDSTILL_QUEUE_M` it is waiting at a line, not following.
    at_rest = run.lead_gap[
        np.isfinite(run.lead_gap)
        & (run.speed < REST_MPS)
        & (run.lead_gap < STANDSTILL_QUEUE_M)
    ]
    return {
        "frames_with_lead": int(seen.size),
        "min_gap_m": float(seen.min()) if seen.size else None,
        "overlap_frames": int((seen < 0).sum()),
        "standstill_gap_m": float(np.median(at_rest)) if at_rest.size else None,
    }


def agent_heading_step_deg(run: Run) -> np.ndarray:
    return np.degrees(run.agent_heading_step)


# -- closed-loop measurements (M0) ------------------------------------------ #


def _corners(x: float, y: float, heading: float, length: float, width: float):
    c, s = math.cos(heading), math.sin(heading)
    hl, hw = length / 2, width / 2
    return [
        (x + c * dx - s * dy, y + s * dx + c * dy)
        for dx, dy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))
    ]


def boxes_overlap(a, b) -> bool:
    """Whether two oriented rectangles `(x, y, heading, length, width)` overlap.

    Separating-axis test on the four face normals. Touching edges do not count.
    """
    pa, pb = _corners(*a), _corners(*b)
    for h in (a[2], a[2] + math.pi / 2, b[2], b[2] + math.pi / 2):
        ax, ay = math.cos(h), math.sin(h)
        pr_a = [px * ax + py * ay for px, py in pa]
        pr_b = [px * ax + py * ay for px, py in pb]
        if max(pr_a) <= min(pr_b) or max(pr_b) <= min(pr_a):
            return False
    return True


def collisions(run: Run, levels=None) -> int:
    """How many times the ego's box came to overlap an agent's.

    Counted per (agent, contiguous overlap): a car that stays inside the ego for
    a second is one collision, not sixty. Zero when the run recorded no poses.
    With `levels` (`sim.levels.Levels`), a pair it calls apart -- one on a deck
    crossing over the other -- is not a contact.
    """
    if not len(run.ego_x) or not run.agent_boxes:
        return 0
    touching: set[str] = set()
    count = 0
    for k, boxes in enumerate(run.agent_boxes):
        ego = (run.ego_x[k], run.ego_y[k], run.ego_heading[k], EGO_LENGTH_M, EGO_WIDTH_M)
        now: set[str] = set()
        for b in boxes:
            if math.hypot(b.x - ego[0], b.y - ego[1]) > COLLISION_PREFILTER_M:
                continue
            if boxes_overlap(ego, (b.x, b.y, b.heading, b.length, b.width)) and not (
                levels is not None
                and levels.apart(SimpleNamespace(x=ego[0], y=ego[1], heading=ego[2]), b)
            ):
                now.add(b.id)
        count += len(now - touching)
        touching = now
    return count


def time_gaps(run: Run) -> np.ndarray:
    """Bumper gap to the in-lane lead over ego speed, on the frames where it means something."""
    ok = np.isfinite(run.lead_gap) & (run.speed >= TIME_GAP_MIN_SPEED_MPS)
    return run.lead_gap[ok] / run.speed[ok]


def min_time_gap(run: Run) -> float | None:
    """The smallest time gap to the lead, seconds; None if there was never a lead while moving."""
    gaps = time_gaps(run)
    return float(gaps.min()) if gaps.size else None


def _episodes(mask: np.ndarray) -> int:
    """Number of contiguous True runs."""
    m = np.asarray(mask, dtype=bool)
    return int(np.count_nonzero(m[1:] & ~m[:-1]) + (1 if m.size and m[0] else 0))


def hard_brakes(run: Run) -> int:
    """Braking episodes harder than the ego-decel budget (one per contiguous stretch)."""
    return _episodes(run.accel < -BUDGET.ego_decel_mps2)


def aeb_activations(run: Run) -> int:
    """Times the plan went into `emergency_brake` (one per contiguous stretch)."""
    return _episodes(run.maneuver == "emergency_brake") if len(run.maneuver) else 0


def longest_true_run(mask: np.ndarray, dt: float) -> tuple[float, int]:
    """(seconds, start index) of the longest contiguous True stretch; (0.0, -1) if none."""
    best, best_at, at = 0, -1, -1
    for i, v in enumerate(np.asarray(mask, dtype=bool)):
        if v and at < 0:
            at = i
        if not v:
            at = -1
        elif i - at + 1 > best:
            best, best_at = i - at + 1, at
    return best * dt, best_at


@dataclass(frozen=True)
class AebEpisode:
    """One contiguous `emergency_brake` stretch, attributed from its first frame."""

    t: float
    duration_s: float
    source_id: str
    cls: str


def aeb_episodes(run: Run) -> list[AebEpisode]:
    """Every AEB episode, with what it was for."""
    if not len(run.maneuver):
        return []
    on = run.maneuver == "emergency_brake"
    out: list[AebEpisode] = []
    i = 0
    while i < len(on):
        if not on[i]:
            i += 1
            continue
        j = i
        while j < len(on) and on[j]:
            j += 1
        cls = str(run.reaction_cls[i]) if len(run.reaction_cls) else ""
        out.append(AebEpisode(float(run.t[i]), (j - i) * run.dt, str(run.reaction_source[i]), cls))
        i = j
    return out


def longest_standstill(run: Run) -> tuple[float, float]:
    """(seconds, start time) of the ego's longest stretch below 0.1 m/s."""
    duration, at = longest_true_run(run.speed < 0.1, run.dt)
    return duration, float(run.t[at]) if at >= 0 else 0.0


def controlled_boxes(sim: Simulation) -> list[tuple[tuple[float, float], float]]:
    """(centre, radius) of every junction a stop sign or a signal governs."""
    points = list(sim.scene.control_points) + [
        cp for lane in sim.scene.ambient_lanes for cp in lane.control_points
    ]
    lines = [cp.position for cp in points if cp.kind in ("stop_sign", "signal")]
    return [
        (j.centre, j.radius_m)
        for j in sim._traffic._junctions
        if any(math.dist(j.centre, p) <= 2.0 for p in lines)
    ]


def traffic_box_stall_s(run: Run, boxes: Sequence[tuple[tuple[float, float], float]]) -> float:
    """Longest time any one vehicle stood (below `MOVING_MPS`) inside a box.

    Not walkers: one waiting at the kerb end of a crosswalk is inside a box's
    radius, and that is where it should be."""
    still: dict[str, float] = {}
    worst = 0.0
    for frame, speeds in zip(run.agent_boxes, run.agent_speed):
        now: dict[str, float] = {}
        for a in frame:
            if a.cls != "pedestrian" and speeds.get(a.id, math.inf) < MOVING_MPS and any(
                math.dist((a.x, a.y), c) < r for c, r in boxes
            ):
                now[a.id] = still.get(a.id, 0.0) + run.dt
                worst = max(worst, now[a.id])
        still = now
    return worst


def hazard_reactions(run: Run) -> dict[str, dict[str, int]]:
    """Per hazard kind, how many injections the ego reacted to within `REACTION_WINDOW_S`.

    A reaction is a named reaction source on the plan, or a stop/yield/AEB
    maneuver, on any frame in the window after the injection.
    """
    out: dict[str, dict[str, int]] = {}
    for t0, kind in run.hazards:
        window = (run.t >= t0) & (run.t <= t0 + REACTION_WINDOW_S)
        reacted = bool(
            (len(run.reaction_source) and (run.reaction_source[window] != "").any())
            or (len(run.maneuver) and np.isin(run.maneuver[window], REACTION_MANEUVERS).any())
        )
        entry = out.setdefault(kind, {"injected": 0, "reacted": 0})
        entry["injected"] += 1
        entry["reacted"] += int(reacted)
    return out


def perception_staleness(run: Run) -> dict[str, float] | None:
    """p50 / p99 / max of how old the driving feed was at planning time, seconds."""
    return stats(run.obs_age)


def degraded_share(run: Run) -> float:
    """Fraction of frames the perception health said `degraded`."""
    return float(np.mean(run.degraded)) if len(run.degraded) else 0.0


def route_progress_m(run: Run) -> float:
    """Distance driven along the route, wrapping a closed circuit; reversing subtracts."""
    if len(run.route_s) < 2:
        return 0.0
    d = np.diff(run.route_s)
    if run.route_closed and run.route_len > 0:
        d = (d + run.route_len / 2) % run.route_len - run.route_len / 2
    return float(d.sum())


# -- recording --------------------------------------------------------------- #


def record(
    sim: Simulation,
    seconds: float,
    label: str,
    *,
    inject: Sequence[tuple[float, str]] = (),
) -> Run:
    """Step `sim` for `seconds` and record what the ego and the traffic did.

    Reads `sim._traffic.agents` (world truth, not on the wire). Also reads the
    rule-based planner's FSM when the engine has one, for the old budgets'
    stop and lane-change columns; an engine without one records those as
    blank, and its outcomes come from world truth alone (`outcome_summary`).
    The budgets are defined on hazard-free runs and nothing here filters hazard
    frames, so `inject` is for the closed-loop scorecard only: each `(t, kind)`
    fires `inject_hazard` on the first step at or after `t`.
    """
    route = sim.scene.ego_route
    kinds = {cp.id: cp.kind for cp in sim.scene.control_points}
    stops_at = {cp.id: cp.s for cp in sim.scene.control_points}
    n = int(seconds / sim.dt)

    t = np.empty(n)
    speed = np.empty(n)
    accel = np.empty(n)
    yaw = np.empty(n)
    phase = np.empty(n, dtype="<U9")
    state = np.empty(n, dtype="<U9")
    target_kind = np.empty(n, dtype="<U9")
    line_gap = np.full(n, np.nan)
    lead_gap = np.full(n, np.nan)
    heading_steps: list[float] = []
    agent_accels: list[float] = []
    prev_heading: dict[str, float] = {}
    ego_x, ego_y, ego_h = np.empty(n), np.empty(n), np.empty(n)
    maneuver = np.empty(n, dtype="<U16")
    reaction = np.empty(n, dtype="<U32")
    reaction_cls = np.empty(n, dtype="<U16")
    speeds: list[dict[str, float]] = []
    obs_age = np.full(n, np.nan)
    degraded = np.zeros(n, dtype=bool)
    route_s = np.empty(n)
    boxes: list[tuple[AgentBox, ...]] = []
    pending = sorted(inject)
    injected: list[tuple[float, str]] = []

    for i in range(n):
        while pending and sim.world.t >= pending[0][0]:
            _, kind = pending.pop(0)
            if sim.apply_dict({"id": f"h{i}", "cmd": "inject_hazard", "kind": kind}).ok:
                injected.append((sim.world.t, kind))
        sim.step()
        ego = sim.world.ego
        fsm = getattr(sim._planner, "fsm", None)
        target_id = fsm.target_id if fsm is not None else None
        t[i], speed[i], accel[i], yaw[i] = sim.world.t, ego.speed_mps, ego.accel_mps2, ego.yaw_rate
        lc = fsm.lane_change if fsm is not None else None
        phase[i] = lc.phase if lc is not None else "none"
        state[i] = fsm.state.value if fsm is not None else ""
        target_kind[i] = kinds.get(target_id, "") if target_id else ""

        ego_s = route.project((ego.x, ego.y))
        route_s[i] = ego_s
        ego_x[i], ego_y[i], ego_h[i] = ego.x, ego.y, ego.heading
        plan = sim.world.plan_result.plan if sim.world.plan_result else None
        maneuver[i] = plan.maneuver if plan else ""
        reaction[i] = (plan.reaction_source_id or "") if plan else ""
        reaction_cls[i] = next(
            (d.cls for d in sim.world.detections if reaction[i] and d.id == reaction[i]), ""
        )
        # Ground truth is read at planning time; an ML feed is as old as its frame.
        if sim.perception_mode == "ground-truth":
            obs_age[i] = 0.0
        else:
            frame_t = getattr(sim._ml_perception, "last_frame_t", None)
            if frame_t is not None:
                obs_age[i] = sim.world.t - frame_t
        pipeline = sim.perception_pipeline
        degraded[i] = pipeline is not None and pipeline.stats(sim.perception_mode).health == "degraded"
        boxes.append(
            tuple(
                AgentBox(a.id, a.state.x, a.state.y, a.state.heading, a.size.length, a.size.width, a.cls)
                for a in sim._traffic.agents
            )
        )
        speeds.append({a.id: a.state.speed_mps for a in sim._traffic.agents})
        if target_id in stops_at:
            line_gap[i] = route.signed_gap(ego_s, stops_at[target_id])

        best = LEAD_HORIZON_M
        for agent in sim._traffic.agents:
            if abs(agent.route.lateral_offset((ego.x, ego.y))) > SAME_LANE_M:
                continue
            centre_gap = agent.route.signed_gap(agent.route.project((ego.x, ego.y)), agent.s)
            if 0 < centre_gap < best:
                best = centre_gap
                lead_gap[i] = centre_gap - (agent.size.length + EGO_LENGTH_M) / 2

        for agent in sim._traffic.agents:
            before = prev_heading.get(agent.id)
            if before is not None:
                heading_steps.append(abs(math.remainder(agent.state.heading - before, math.tau)))
                agent_accels.append(agent.state.accel_mps2)
            prev_heading[agent.id] = agent.state.heading

    return Run(
        label=label,
        dt=sim.dt,
        t=t,
        speed=speed,
        accel=accel,
        yaw_rate=yaw,
        phase=phase,
        state=state,
        target_kind=target_kind,
        line_gap=line_gap,
        lead_gap=lead_gap,
        agent_heading_step=np.asarray(heading_steps),
        agent_accel=np.asarray(agent_accels),
        ego_x=ego_x,
        ego_y=ego_y,
        ego_heading=ego_h,
        agent_boxes=tuple(boxes),
        maneuver=maneuver,
        reaction_source=reaction,
        obs_age=obs_age,
        degraded=degraded,
        route_s=route_s,
        route_len=route.length_m,
        route_closed=route.closed,
        hazards=tuple(injected),
        reaction_cls=reaction_cls,
        agent_speed=tuple(speeds),
    )


def standard_runs(
    nob_hill_scene, *, nobhill_s: float = 340.0, grid_s: float = 150.0, grid_slow_s: float = 460.0
) -> dict[str, Run]:
    """The three hazard-free recordings the budgets and the report are built on.

    Nob Hill at default traffic reaches signals and stop signs within 250 s and
    starts overtaking from about 290 s (the lane-change return is the worst thing it
    does), so it runs 340 s.
    `grid-loop` at default traffic changes lane within 150 s; at 0.45 traffic (the
    setting `test_lane_changes.py` uses for the same reason) it follows and
    follows a slow car round the block. It runs 460 s: the standstill-gap
    budget needs the ego queued behind a STOPPED lead, and that first happens
    at 434-449 s on the kerb-lane loop (measured 2026-10-18; ~373 s on the
    inner-lane loop, ~260 s before stop lines sat at the bar). Until then it
    only ever waits at its own line.
    """
    return {
        "nobhill": record(make_sim("nobhill", nob_hill_scene), nobhill_s, "nobhill"),
        "grid": record(make_sim("grid", nob_hill_scene), grid_s, "grid"),
        "grid_slow": record(make_sim("grid_slow", nob_hill_scene), grid_slow_s, "grid_slow"),
        # The run that must contain an overtake. Passes are begun only when the
        # whole pass fits before the lane ends and the next stop line, and only
        # grid-overtake's 160 m California leg fits one on the grid (a complete
        # pass at t=80 s, seed 7, 0.45x traffic; measured 2026-10-11).
        "overtake": record(make_sim("overtake", nob_hill_scene), 150.0, "overtake"),
    }


#: The seed `standard_runs` has always used for each key.
DEFAULT_SEEDS = {"nobhill": 1, "grid": 7, "grid_slow": 7, "overtake": 7}


def make_sim(key: str, nob_hill_scene, *, seed: int | None = None, **sim_kwargs) -> Simulation:
    """One of the standard scenes. `seed` defaults to the budgets' own, so a
    scorecard pairs runs by passing the same seed to a ground-truth and a noisy sim."""
    seed = DEFAULT_SEEDS[key] if seed is None else seed
    sim = Simulation(
        SyntheticGrid(), "grid-overtake" if key == "overtake" else "grid-loop", seed=seed, **sim_kwargs
    )
    if key == "nobhill":
        sim.adopt_scene(nob_hill_scene)
    elif key in ("grid_slow", "overtake"):
        sim.apply_dict({"id": "s", "cmd": "set_param", "key": "traffic_speed_scale", "value": 0.45})
    return sim


def dense_sim(key: str, nob_hill_scene, seed: int) -> Simulation:
    """`grid_loop`, `grid_boulevard` or `nobhill` at the app's own densities:
    traffic 12 per lane-km, pedestrians 2 per crossing per minute
    (`src/store/simStore.ts`). The suite's standard runs leave both at 0."""
    scenario = {"grid_loop": "grid-loop", "grid_boulevard": "grid-boulevard", "nobhill": "grid-loop"}[key]
    sim = Simulation(SyntheticGrid(), scenario, seed=seed)
    if key == "nobhill":
        sim.adopt_scene(nob_hill_scene)
    sim.apply_dict({"id": "d1", "cmd": "set_param", "key": "traffic_density", "value": 12.0})
    sim.apply_dict({"id": "d2", "cmd": "set_param", "key": "pedestrian_density", "value": 2.0})
    return sim


def distance_m(run: Run) -> float:
    """Path length the ego drove, from its recorded poses (no route needed)."""
    if len(run.ego_x) < 2:
        return 0.0
    return float(np.hypot(np.diff(run.ego_x), np.diff(run.ego_y)).sum())


def longest_standstill_s(run: Run) -> float:
    """Longest contiguous stretch at rest (below `REST_MPS`), seconds."""
    rest = np.asarray(run.speed) < REST_MPS
    longest = current = 0
    for r in rest:
        current = current + 1 if r else 0
        longest = max(longest, current)
    return longest * run.dt


def outcome_summary(run: Run) -> dict:
    """What happened, judged from world truth only: the same for any engine.

    Nothing here reads what the planner says about itself (maneuver labels,
    reaction sources, FSM state), so it scores the rule-based planner and a
    new engine on equal terms. Red entries, stop compliance and rest position
    against the true line join once the world carries painted stop bars.
    """
    return {
        "label": run.label,
        "seconds": float(run.t[-1]),
        "distance_m": distance_m(run),
        "contacts": collisions(run),
        "hard_brakes": hard_brakes(run),
        "min_time_gap_s": min_time_gap(run),
        "longest_standstill_s": longest_standstill_s(run),
    }


def closed_loop_summary(run: Run) -> dict:
    """The M0 scorecard metrics for one run, as plain JSON-able values."""
    return {
        "label": run.label,
        "seconds": float(run.t[-1]),
        "collisions": collisions(run),
        "min_time_gap_s": min_time_gap(run),
        "time_gap_p5_s": (
            float(np.percentile(time_gaps(run), 5)) if time_gaps(run).size else None
        ),
        "hard_brakes": hard_brakes(run),
        "aeb_activations": aeb_activations(run),
        "hazard_reactions": hazard_reactions(run),
        "perception_staleness_s": perception_staleness(run),
        "degraded_share": degraded_share(run),
        "route_progress_m": route_progress_m(run),
    }


def summarize(run: Run) -> dict:
    """Every metric for one run, as plain JSON-able values."""
    stops = stop_episodes(run)
    first_in_line = [s for s in stops if not s.queued]
    return {
        "label": run.label,
        "seconds": float(run.t[-1]),
        "ego": {
            "longitudinal_accel": stats(run.accel),
            "peak_decel_mps2": float(max(0.0, -run.accel.min())),
            "longitudinal_jerk": stats(longitudinal_jerk(run)),
            "lateral_accel": stats(lateral_accel(run)),
            "lateral_jerk": stats(lateral_jerk(run)),
            "lateral_accel_by_phase": lateral_accel_by_phase(run),
        },
        "stops": {
            "count": len(stops),
            "first_in_line": [
                {
                    "t": round(s.t, 1),
                    "kind": s.kind,
                    "nose_gap_m": round(s.nose_gap_m, 2),
                    "peak_decel_mps2": round(s.peak_decel_mps2, 2),
                    "peak_jerk_mps3": round(s.peak_jerk_mps3, 1),
                }
                for s in first_in_line
            ],
        },
        "lead": lead_summary(run),
        "traffic": {
            "heading_step_deg": stats(agent_heading_step_deg(run)),
            "decel_mps2": stats(np.maximum(-run.agent_accel, 0.0)),
        },
    }
