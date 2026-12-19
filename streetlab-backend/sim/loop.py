"""The simulation itself, and the thread that runs it.

Two things live here, deliberately separated:

`Simulation` is pure and synchronous. Given a seed it is fully deterministic,
has no clock of its own and no threads, and can be stepped from a test or the
CLI as fast as the CPU allows. All the interesting behaviour is here.

`SimLoop` wraps it in a thread with a monotonic clock and a latest-wins slot.
The network layer reads the slot and never blocks the simulation; the simulation
never waits on a socket. Commands cross back the other way through a queue so
they are applied between steps rather than in the middle of one.

`assemble_state_update` is the single place in the backend that constructs a wire
message. That is what makes the non-finite guard tractable: there is exactly one
funnel to put it in.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from random import Random, SystemRandom
from typing import TYPE_CHECKING, Any, Callable, Sequence

from map.geocode import Place
from map.lanes import ARRIVAL_CONTROL_ID
from map.osm_source import describe_build_failure
from map.scene_build import LANE_W, BuiltScene, SceneSource
from perception.capture import CaptureSink
from perception.history import PoseHistory
from perception.ml_source import MlPerception
from perception.noisy_truth import NoisyTruthPerception
from perception.pipeline import PerceptionPipeline
from perception.driver_view import forward_visible, visible_to_driver
from perception.road_rules import RoadRulesObserver
from perception.scoring import Prediction, ScoreResult, TruthObject, score
from perception.service import MAX_RANGE_M, GroundTruthPerception, PerceptionSource
from perception.tracker import Tracker
from plan.behavior import COMFORT_DECEL_MPS2, STOP_MARGIN_M, BehaviorState
from plan.control import (
    _MAX_ACCEL_MPS2,
    _MAX_DECEL_MPS2,
    _SPEED_GAIN,
    CenterlineFollower,
    PlanContext,
    PlanLimits,
    Planner,
    PlanResult,
    _closest_lead,
)
from plan.hazard import Reaction
from plan.manual import (
    BRAKE_JERK_MPS3,
    COAST_DECEL_MPS2,
    MANUAL_MAX_DECEL_MPS2,
    NO_CONTROLS,
    THROTTLE_JERK_MPS3,
    Controls,
    ManualDriver,
    axis,
    jerk_limit,
    live,
    throttle_accel,
)
from schema import (
    Ack,
    Cruise,
    Detection,
    Ego,
    LaneNeighbor,
    LaneState,
    PerceptionMode,
    PerceptionStats,
    Plan,
    Pose,
    RadarPoint,
    RunSummary,
    SceneDescription,
    SignalState,
    TurnSignal,
    SimEvent,
    Size,
    StateUpdate,
    Subsystem,
    Telemetry,
    TrajectoryPrediction,
    TrajectorySample,
    Trip,
    VehicleStatus,
    WorldAgent,
    parse_command,
)
from sim.agents import IdmTraffic, TrafficModel, TrafficWorld
from sim.contact import Surroundings
from sim.levels import Levels
from sim.pedestrians import PedestrianFlow
from sim.route import estimate_travel_s
from sim.scorecard import Scorecard
from sim.vehicle import BicycleModel, VehicleState

if TYPE_CHECKING:  # pragma: no cover - `sim.presets` is imported lazily below
    from sim.presets import Preset

log = logging.getLogger("streetlab.sim")

# A build's progress: a short stage label, plus how far through the whole
# build that stage sits, 0..1. `SceneBuilder` is the shape `submit_scene`
# expects -- a zero-arg build wrapped in one more argument, the progress
# callback it may call zero or more times before returning.
ProgressCallback = Callable[[str, float], None]
SceneBuilder = Callable[[ProgressCallback], BuiltScene]

MPH = 0.44704
DEFAULT_DT = 1 / 60

# Signal timing, seconds. The all-red clearance is what guarantees the two
# groups are never green together even for one frame.
GREEN_S, YELLOW_S, ALL_RED_S = 12.0, 3.0, 1.0
_CYCLE_S = 2 * (GREEN_S + YELLOW_S + ALL_RED_S)
#: How long a signal with no cross traffic (group "ped": a mid-block crossing)
#: holds traffic each cycle, all-red included. Long enough to walk a street.
PED_RED_S = 8.0

# Trajectory graph: how far forward it predicts and how much history it keeps.
_TRAJECTORY_HORIZON_S = 4.0
_TRAJECTORY_HISTORY_S = 2.0
_TRAJECTORY_STEP_S = 0.25

# Backend-honoured parameters and their defaults, in the units the wire uses.
DEFAULT_PARAMS: dict[str, Any] = {
    "ego_speed_cap_mph": 45.0,
    # How far over the posted limit the ego may drive, mph.
    "speed_margin_mph": 5.0,
    "follow_distance_s": 1.5,
    "traffic_speed_scale": 1.0,
    # Ambient cars per lane-kilometre on every street, both ways. 0 here keeps
    # tests, contract fixtures and benchmarks pinned; `serve` defaults dense.
    "traffic_density": 0.0,
    # Walkers per crossing per minute (`sim.pedestrians`), plus a few on the
    # pavements. 0 here for the same reason as `traffic_density`.
    "pedestrian_density": 0.0,
    # Mean seconds between spontaneous cut-ins; 0 is off, so no scene gains
    # them unasked. Floored at `_CUTIN_MIN_PERIOD_S` when on.
    "cutin_period_s": 0.0,
    # Active safety for a person driving (Manual): emergency braking and
    # obstacle-aware acceleration. Planner modes brake for themselves. Presets
    # reset it, which is Tesla's "off for this drive only".
    "aeb": "on",
    # Lane Departure Avoidance while a person steers: "off", "warning" (the
    # client warns) or "assist" (the car steers back). Emergency Lane
    # Departure Avoidance runs whenever it is not "off".
    "lane_departure_avoidance": "warning",
    # Automatic Collision Evasion: "on" lets a Manual car about to hit a
    # vehicle hand itself to FSD, which steers round or brakes. Off by
    # default, as Tesla's is opt-in.
    "collision_evasion": "off",
}

#: Drive modes in which the planner steers (and so is scored).
_PLANNER_STEERS = ("autosteer", "fsd")
_DRIVE_MODE_LABELS = {"off": "Manual", "cruise": "Cruise", "autosteer": "Assist", "fsd": "FSD"}
#: How far off its route the ego may be and still hand back to Assist/FSD.
_ROUTE_OFFSET_M = 3.0
_ROUTE_HEADING_RAD = math.radians(45.0)
#: After a mode change, accel is jerk-limited for this long so a stale planner
#: (e.g. still honouring a stop the driver drove through) cannot lurch the car.
_HANDOVER_S = 1.0
#: Below this a set speed is seeded from the posted limit, not the crawl speed.
_MIN_SET_SPEED_MPS = 2.0
#: Modes in which a person steers, and so can hit things (see `sim/contact.py`).
_DRIVER_STEERS = ("off", "cruise")
#: Off the tarmac, anything faster than this (~5.6 mph) is dragged down hard.
_OFFROAD_MPS = 2.5
_OFFROAD_DECEL_MPS2 = 5.0
#: Overlap area below this (m^2) is float noise, not contact.
_CONTACT_EPS = 1e-6
#: A new `collision` needs the car to have backed this far clear first: a
#: blocked step leaves it a hair off the wall, and creeping back into the same
#: wall is the same crash, not a new one.
_CONTACT_RELEASE_M = 0.5
#: Slower than this the car counts as stopped, for shifting gear.
_STOPPED_MPS = 0.05

# Active safety while a person drives (see `_driver_safety`). The planner's own
# AEB fires early (3.0 m/s^2 demand, 2 m margin, on its tapering 4.5 m/s^2
# stopping model): right for a car that brakes itself, but it would brake a
# person creeping up to a queue. A person gets Tesla's last-moment kind: act
# when stopping short needs this much, then brake as hard as they could.
#: Manual AEB acts when stopping this far short needs at least this, m/s^2.
_DRIVER_AEB_MARGIN_M = 0.5
_DRIVER_AEB_TRIGGER_MPS2 = 5.0
#: A steer at least this hard is the driver swerving: AEB stands down.
_DRIVER_AEB_STEER = 0.6
#: Obstacle-Aware Acceleration: below Tesla's 16 km/h, with something this
#: close in the path (bumper to bumper; "immediate path" is unpublished), the
#: accelerator does nothing.
_OAA_MAX_MPS = 4.4
_OAA_GAP_M = 3.0
#: Automatic Collision Evasion hands a Manual car to FSD at this textbook
#: demand, earlier than Manual AEB's: the planner then has the room its own
#: AEB (4.5 m/s^2 on its tapering law) needs if it cannot steer round.
_ACE_TRIGGER_MPS2 = 3.0
#: Above Tesla's 22.5 mph floor would never arm on Nob Hill; a sim floor.
_ACE_MIN_MPS = 6.0
#: The accelerator is muted this long after an evasion engages FSD.
_ACE_MUTE_S = 8.0
_VEHICLES = frozenset({"car", "truck", "bus", "motorcycle"})
#: Lane departure avoidance arms above this. Tesla's 48-64 km/h floors would
#: never arm on a 25 mph Nob Hill street: a sim floor (10 mph), not Tesla's.
_LDA_MIN_MPS = 4.5
#: The assist hands back once the car is this close to its lane centre.
_LDA_DONE_M = 0.5
#: Past the lane boundary by this much, the car has changed lane on purpose.
_LDA_COMMITTED_M = 0.5
#: Emergency LDA's side zone (ego frame, m), as the client's blind-spot box,
#: and how far ahead an oncoming car counts.
_SIDE_BEHIND_M = 8.0
_SIDE_AHEAD_M = 4.0
_SIDE_INNER_M = 1.2
_SIDE_OUTER_M = 5.4
_ONCOMING_AHEAD_M = 60.0
_MOVING_MPS = 0.5
#: How long the brake (in D) or throttle (in R) must be held at a stop to shift.
_SHIFT_HOLD_S = 0.3


def route_ok(offset_m: float, heading_error_rad: float) -> bool:
    """Whether the planner can take the car from here: near the route, pointing along it."""
    return abs(offset_m) <= _ROUTE_OFFSET_M and abs(heading_error_rad) <= _ROUTE_HEADING_RAD


#: Trust-boundary floor on `cutin_period_s`: a wire param must not be able to
#: ask for a cut-in every frame.
_CUTIN_MIN_PERIOD_S = 5.0
#: How often a scheduled hazard the scene declined is retried in its window.
_HAZARD_RETRY_S = 0.5


@dataclass(frozen=True, slots=True)
class CommandOutcome:
    """What the server turns into an `Ack` (and possibly a new scene)."""

    ok: bool
    message: str | None = None
    scene: SceneDescription | None = None


@dataclass(slots=True)
class WorldState:
    """The simulation's own truth. Deliberately not a wire type.

    Keeping this separate from `StateUpdate` is what lets the sim carry things
    the frontend has no use for (arc-length positions, route handles, parameter
    state) without those leaking into the protocol.
    """

    t: float = 0.0
    seq: int = 0
    paused: bool = False
    ego: VehicleState = field(
        default_factory=lambda: VehicleState(x=0.0, y=0.0, heading=0.0, speed_mps=0.0)
    )
    params: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    events: list[SimEvent] = field(default_factory=list)
    # Frames still owed to a `step` command while paused.
    pending_steps: int = 0
    # Metres the ego has driven since the scene was loaded or reset.
    odometer_m: float = 0.0
    # Rolling history of lateral offsets, for the trajectory graph.
    history: list[tuple[float, float]] = field(default_factory=list)
    # The last fully finite ego state, used to repair a poisoned one.
    last_good_ego: VehicleState | None = None
    # The plan and detections computed for this tick by `_plan()`, reused by
    # `state_update()`. `plan_result` is None only before the first `_plan()`
    # of a scene -- `state_update()` is legitimately called before any `step()`,
    # and `step()` returns early while paused without refreshing either.
    plan_result: PlanResult | None = None
    detections: list[Detection] = field(default_factory=list)
    # The non-driving source's detections for this tick, mirroring
    # `detections`. `None` when there is no second source at all (no ML
    # pipeline); a real, possibly empty, list when both sources ran -- see
    # `_observe`'s docstring for why `[]` and `None` must stay distinct here.
    detections_shadow: list[Detection] | None = None
    # This tick's signal phases, computed once in `_plan()` and reused by the
    # wire so the phase the car obeyed and the phase the HUD shows cannot drift.
    signals: list[SignalState] = field(default_factory=list)
    # How many participants `sim/events.py` has spawned: the number in each
    # one's id. Not `seq`, which two injections share when they land in one
    # tick (`SimLoop._drain_commands` applies every queued command before the
    # step), and not a module-level count, which would make an id depend on
    # every other simulation the process has run. Never reset with the scene,
    # so an id names one participant for the simulation's whole life.
    hazard_spawns: int = 0
    # Who is driving: `off` (manual), `cruise`, `autosteer` (Assist) or `fsd`.
    drive_mode: str = "fsd"
    # The held speed in cruise/autosteer; None otherwise.
    set_speed_mps: float | None = None
    # The newest driver controls, stamped with the sim time they arrived.
    controls: Controls = NO_CONTROLS
    # When `drive_mode` last changed, for the hand-over jerk limit.
    mode_changed_t: float = -math.inf
    # "D" or "R". Only Manual ever reverses; every other mode is in D.
    gear: str = "D"
    # Seconds the shift pedal has been held at a stop (see `_shift`).
    shift_hold_s: float = 0.0
    # Latches so `collision` / `off_road` fire once per contact, not per tick.
    in_contact: bool = False
    off_road: bool = False
    # Latches so the driver-safety events fire once per intervention.
    aeb_source: str | None = None
    oaa_active: bool = False
    # The driver's indicator (Manual/Cruise); the planner's under Assist/FSD.
    driver_signal: str = "off"
    # Until when an evasion's FSD ignores the accelerator.
    evasion_until: float = -math.inf
    # Lane departure avoidance steering back: "lda" or "elda", or None.
    lda_active: str | None = None


class SignalController:
    """Two-phase fixed-time signals: north-south, then east-west."""

    def __init__(self, groups: dict[str, str]) -> None:
        self._groups = groups

    def state(self, t: float) -> list[SignalState]:
        phase_ns, left_ns = self._phase("ns", t)
        phase_ew, left_ew = self._phase("ew", t)
        phase_ped, left_ped = self._pedestrian_phase(t)
        out = []
        for light_id, group in self._groups.items():
            if group == "ped":
                phase, left = phase_ped, left_ped
            elif group == "ns":
                phase, left = phase_ns, left_ns
            else:
                phase, left = phase_ew, left_ew
            out.append(
                SignalState(id=light_id, phase=phase, time_to_change_s=round(left, 2))
            )
        return out

    def _phase(self, group: str, t: float) -> tuple[str, float]:
        # North-south runs in the first half of the cycle, east-west the second.
        offset = 0.0 if group == "ns" else _CYCLE_S / 2
        local = (t - offset) % _CYCLE_S
        if local < GREEN_S:
            return "green", GREEN_S - local
        if local < GREEN_S + YELLOW_S:
            return "yellow", GREEN_S + YELLOW_S - local
        return "red", _CYCLE_S - local

    @staticmethod
    def _pedestrian_phase(t: float) -> tuple[str, float]:
        """Mostly green: a short red for the crossing, on the same cycle length."""
        green = _CYCLE_S - YELLOW_S - PED_RED_S
        local = t % _CYCLE_S
        if local < green:
            return "green", green - local
        if local < green + YELLOW_S:
            return "yellow", green + YELLOW_S - local
        return "red", _CYCLE_S - local


class Simulation:
    """A deterministic, clock-free simulation. One instance is shared by clients."""

    def __init__(
        self,
        source: SceneSource,
        scenario_id: str | None = None,
        *,
        seed: int = 0,
        dt: float = DEFAULT_DT,
        perception: PerceptionSource | None = None,
        planner: Planner | None = None,
        perception_pipeline: PerceptionPipeline | None = None,
        ml_perception: PerceptionSource | None = None,
        capture: bool = False,
    ) -> None:
        self._source = source
        self._seed = seed
        self.dt = dt
        self._perception = perception or GroundTruthPerception()
        self._planner = planner or CenterlineFollower()
        self._model = BicycleModel()
        self._manual = ManualDriver(wheelbase_m=self._model.wheelbase_m)
        self._road_rules = RoadRulesObserver()
        self.world = WorldState()
        self.perception_pipeline = perception_pipeline
        # Built here, from the pipeline, so that every caller who asks for a
        # pipeline gets the source that consumes it -- `set_perception ml`
        # against a pipeline with nothing reading it would ack and change
        # nothing. Injectable all the same, for tests and for Phase 3.
        self._ml_perception = ml_perception or (
            None
            if perception_pipeline is None
            else MlPerception(perception_pipeline, Tracker())
        )
        # Cycle 5: `--capture` needs `pose_history` populated exactly like an
        # ML source does, but a plain capture run has no ML source at all --
        # see `_record_truth`'s docstring for the two consumers this now
        # serves and why their gating differs.
        self._capture = capture
        # One tracker for the simulation's life, so noisy-truth track ids never
        # repeat across scenes (see `Tracker.reset`); the source around it is
        # rebuilt per scene in `adopt_scene`, reseeding its own `Random`.
        self._noisy_tracker = Tracker()
        # Shadow is the default: the ML path runs and is measured, but ground
        # truth is what the planner drives on until someone asks otherwise.
        self.perception_mode: PerceptionMode = "ground-truth"
        # What was actually true, by sim time -- so a detection can be scored
        # against the instant its frame was captured, not against whatever
        # the world has become by the time the detector answers. See
        # `perception/history.py`.
        self.pose_history = PoseHistory()
        self.perception_score: ScoreResult | None = None
        # The frame_t last folded into `perception_score`, so `_observe` scores
        # a frame once -- at 60 Hz stepping and ~10 Hz frames the same
        # `last_frame_t` is seen roughly six times in a row.
        self._scored_frame_t: float | None = None
        # How `load_location` reaches the executor without a back-reference
        # to `SimLoop`. Set by `set_build_sink`; `None` until a loop wires
        # itself in. The build function it is handed takes a progress
        # callback (stage label, 0..1) so a slow build can report where it is
        # -- see `submit_scene`'s `emit_progress`.
        self._build_sink: Callable[[SceneBuilder], None] | None = None
        # Latches once per scene so a point-to-point trip's `trip_complete`
        # fires exactly once, at the moment the ego actually settles into
        # STOP at the route's own end -- not on every tick it stays there
        # afterwards. Reset alongside everything else scene-scoped in
        # `_reset_dynamics`.
        self._trip_complete_emitted = False
        self._load(scenario_id or source.scenarios()[0].id)

    @property
    def seed(self) -> int:
        return self._seed

    # -- lifecycle --------------------------------------------------------- #

    def _load(self, scenario_id: str) -> None:
        self.adopt_scene(self._source.build(scenario_id))

    def adopt_scene(self, scene: BuiltScene) -> None:
        """Install an already-built scene. The only mutation point for `scene`."""
        self.scene: BuiltScene = scene
        self._levels = Levels(self.scene.description.roads)
        self._traffic: TrafficModel = IdmTraffic(
            routes=self.scene.agent_routes,
            speed_limit_mps=self.scene.speed_limit_mps,
            seed=self._seed,
            speed_scale=float(self.world.params["traffic_speed_scale"]),
            lanes=self.scene.lanes,
            control_points=self.scene.control_points,
            ego_route=self.scene.ego_route,
            ambient=self.scene.ambient_lanes,
            density_per_lane_km=float(self.world.params["traffic_density"]),
            junctions=self.scene.junctions,
            levels=self._levels,
            parked=self.scene.parked,
        )
        self._peds = PedestrianFlow(self.scene, self._seed)
        self._signals = SignalController(self.scene.signal_groups)
        # Built on first need: only a person-driven car ever asks (`_surroundings`).
        self._contact_map: Surroundings | None = None
        # Every scene-scoped draw -- hazard schedule, placement jitter,
        # spontaneous cut-ins -- comes from this one stream, reseeded here so a
        # reset replays. A scene installed by anything but `_cmd_load_preset`
        # is not a preset's, which sets these back after `_load`.
        self.rng = Random(self._seed)
        # Its own stream, never `self.rng`: switching perception mode must not
        # shift a single hazard draw (the perception ladder depends on that).
        self._noisy = NoisyTruthPerception(
            self._seed, self.scene.description.buildings, self._noisy_tracker
        )
        self._preset: Preset | None = None
        self._timeline: list[tuple[float, float, str]] = []
        self._next_cutin_at: float | None = None
        self._reset_dynamics()

    def set_build_sink(self, sink: Callable[[SceneBuilder], None]) -> None:
        """How `load_location` reaches the executor without a back-reference."""
        self._build_sink = sink

    def _reset_dynamics(self) -> None:
        route = self.scene.ego_route
        x, y = route.point_at(0.0)
        self.world.t = 0.0
        self.world.ego = VehicleState(
            x=x, y=y, heading=route.heading_at(0.0), speed_mps=0.0
        )
        self.world.history = []
        self.world.pending_steps = 0
        self.world.odometer_m = 0.0
        # Every scene and reset starts under FSD with nothing held.
        self.world.drive_mode = "fsd"
        self.world.set_speed_mps = None
        self.world.controls = NO_CONTROLS
        self.world.mode_changed_t = -math.inf
        self.world.gear = "D"
        self.world.shift_hold_s = 0.0
        self.world.in_contact = False
        self.world.off_road = False
        self.world.aeb_source = None
        self.world.driver_signal = "off"
        self.world.lda_active = None
        self.world.evasion_until = -math.inf
        self.world.oaa_active = False
        self.world.plan_result = None
        self.world.detections = []
        self.world.detections_shadow = None
        self.world.signals = []
        # A scene swap invalidates every recorded instant -- the truth a
        # stale `t` pointed to no longer exists, and world.t restarts at 0.0
        # right above, so a stale entry could otherwise collide with a
        # genuinely new one.
        self.pose_history.clear()
        self._trip_complete_emitted = False
        # Preset-less; `_load_preset` swaps in one carrying its id and duration.
        self.scorecard = Scorecard()
        self._road_rules.reset()
        # Seeded at t = 0.0 right after the clear, because `state_update()` is
        # legitimately callable before any `step()` -- and because `world.t`
        # restarts at 0.0 above on every reset and scene swap, not just at
        # startup. Without this the first frame of each scene would carry a
        # `t` no snapshot answers to, and a detection stamped with it would be
        # silently unscoreable rather than scored. What it records is the
        # world as it stands now, which is exactly what that first frame shows.
        self._record_truth()
        self.perception_score = None
        self._scored_frame_t = None
        # `runtime_checkable` cannot enforce `reset`, and a user-supplied
        # planner predating it must not crash a scene swap.
        reset = getattr(self._planner, "reset", None)
        if reset is not None:
            reset()
        # Same duck-typing, same reason, for perception. A tracked object is a
        # world coordinate, and a swap onto the same scene leaves those
        # coordinates sitting on the new ego route -- close enough to be
        # picked as the lead and braked for. `GroundTruthPerception` has no
        # state and so no `reset`; `MlPerception` has both.
        for source in (self._perception, self._ml_perception, self._noisy):
            reset = getattr(source, "reset", None)
            if reset is not None:
                reset()

    # -- convenience accessors --------------------------------------------- #

    @property
    def t(self) -> float:
        return self.world.t

    @property
    def ego(self) -> VehicleState:
        return self.world.ego

    @ego.setter
    def ego(self, state: VehicleState) -> None:
        self.world.ego = state

    def scene_description(self) -> SceneDescription:
        """The scene as the wire carries it, with the hazard menu attached.

        Scene sources build `hazards=[]`: what can be injected is the
        simulation's business, not the map's. Attached here rather than in
        `adopt_scene`, which installs the scene exactly as built. Imported
        here for the reason `inject_hazard` gives. The preset menu, active
        preset and seed are the simulation's too, for the same reason.
        """
        from sim import events, presets

        return self.scene.description.model_copy(
            update={
                "hazards": events.catalog(),
                "presets": presets.catalog(),
                "preset_id": None if self._preset is None else self._preset.id,
                "seed": self._seed,
            }
        )

    # -- stepping ---------------------------------------------------------- #

    def step(self, dt: float | None = None) -> None:
        dt = self.dt if dt is None else dt
        if self.world.paused:
            if self.world.pending_steps <= 0:
                return
            self.world.pending_steps -= 1

        self._world_step(dt)
        accel, steer = self._ego_tick(dt)
        self._actuate(accel, steer, dt)

        self.world.t += dt
        self.world.seq += 1
        # Recorded *after* the increment, so the snapshot is keyed by the
        # instant it actually describes. `_traffic.step` and `_model.step`
        # above have both advanced the world to `t + dt`, and `world.t` only
        # becomes that value on the line above -- recording before it keyed a
        # snapshot of `t + dt` under `t`, so `pose_history.at(frame_t)`
        # returned the world one full step ahead of what the shutter saw and
        # folded 1/60 s of relative motion into `mean_pos_err_m`: precisely
        # the error this history exists to keep out. `_record_history` below
        # has always had this order right; the two now agree.
        self._record_truth()
        self._record_history()

        if self.world.drive_mode in _PLANNER_STEERS:
            self.scorecard.step(
                self.world,
                self._traffic.agents,
                getattr(self._planner, "fsm", None),
                self.scene.control_points,
                self.scene.ego_route,
                dt,
            )
        else:
            # The driver's braking and clearances are not FSD's to answer for;
            # only the distance still counts toward the run.
            self.scorecard.distance_m += abs(self.world.ego.speed_mps) * dt
        card = self.scorecard
        # A hair of slack: 5400 steps of 1/60 s sum to 89.999999999996, and
        # `streetlab run` steps exactly `duration * hz` times.
        if (
            card.duration_s is not None
            and not card.summarised
            and self.world.t >= card.duration_s - 1e-6
        ):
            card.summarised = True
            self._emit_summary(complete=True)

    # One tick is three stages, always in this order. The split is the seam
    # between the world (`_world_step`, `_actuate`) and the driving engine
    # (`_ego_tick`): the world moves everyone but the ego, the engine decides
    # the final command (mode blending and driver-assist safety included), and
    # the world applies that command to the ego's body.

    def _world_step(self, dt: float) -> None:
        """Hazards fire, then walkers and traffic move. The ego does not."""
        self._fire_due_hazards()
        # Same `t` the `_plan` call in `_ego_tick` evaluates, and the controller is a pure
        # function of it, so traffic, walkers and ego obey the identical phase.
        signals = {s.id: s for s in self._signals.state(self.world.t)}
        self._peds.step(
            self._traffic, self.world.ego, signals, float(self.world.params["pedestrian_density"]), dt
        )
        self._traffic.step(
            dt,
            TrafficWorld(
                ego=self._ego_ahead(),
                ego_route=self.scene.ego_route,
                t=self.world.t,
                signals=signals,
            ),
        )

    def _ego_tick(self, dt: float) -> tuple[float, float]:
        """This tick's final (accel, steer): the engine's plan blended with the driver's by mode."""
        self._guard_world()
        result = self._plan(dt)
        self._check_trip_complete()
        return self._drive(result, dt)

    def _actuate(self, accel: float, steer: float, dt: float) -> None:
        """Apply the final command to the ego's body."""
        before = self.world.ego
        self.world.ego = self._model.step(
            self.world.ego,
            accel_mps2=accel,
            steer_rad=steer,
            dt=dt,
            reverse=self.world.gear == "R",
        )
        if self.world.drive_mode in _DRIVER_STEERS:
            self.world.ego = self._resolve_contact(before, self.world.ego)
        self._guard_world()
        self.world.odometer_m += abs(self.world.ego.speed_mps) * dt

    def _drive(self, result: PlanResult, dt: float) -> tuple[float, float]:
        """This tick's (accel, steer): the planner's, the driver's, or a blend, by mode.

        The planner always runs (`_plan`), so its FSM and threat layer stay warm
        and the ribbon shows what FSD would do while you drive.
        """
        world, ego = self.world, self.world.ego
        mode = world.drive_mode
        controls = live(world.controls, world.t)
        # The reaction, not the label: a lane change relabels the plan while
        # the AEB rule is still braking.
        aeb = result.reaction.kind == "aeb" or result.plan.maneuver == "emergency_brake"

        if mode in _PLANNER_STEERS:
            steer = result.steer_rad
        else:
            steer = self._manual.steer(controls, ego, dt)
            if self._lane_departure_avoidance(controls):
                steer = result.steer_rad  # the planner's own lane keep, these ticks only
            # The planner's own steer-rate clamp starts from here when it takes
            # back over: that is the smooth pick-up, with no second code path.
            if hasattr(self._planner, "last_steer"):
                self._planner.last_steer = steer

        if mode == "off":
            self._shift(controls, dt)
            accel = self._manual.accel(controls, ego, dt, reverse=world.gear == "R")
            accel = self._driver_safety(result, controls, accel, dt)
            return self._kerb_drag(accel), steer

        accel = result.accel_mps2
        if mode == "cruise" and not self.route_available():
            # Off the route its stop lines and curves describe the wrong
            # street: just hold the set speed.
            target = world.set_speed_mps or 0.0
            accel = _SPEED_GAIN * (target - ego.speed_mps)
            accel = max(-_MAX_DECEL_MPS2, min(_MAX_ACCEL_MPS2, accel))
        if aeb:
            return accel, steer  # nothing overrides an emergency brake
        pedal = throttle_accel(controls, ego.speed_mps)
        if world.t < world.evasion_until:
            pedal = 0.0  # Tesla mutes the accelerator through an evasion
        if pedal > 0.0 and pedal > accel:
            accel = jerk_limit(pedal, ego.accel_mps2, dt, THROTTLE_JERK_MPS3)
        if world.t - world.mode_changed_t < _HANDOVER_S:
            accel = jerk_limit(accel, ego.accel_mps2, dt)
        if mode == "cruise":
            accel = self._kerb_drag(accel)
        return accel, steer

    def _lane_departure_avoidance(self, controls: Controls) -> bool:
        """Whether to steer the car back into its lane this tick (Manual/Cruise).

        Lane Departure Avoidance (Assist setting): a front wheel over the line
        with no indicator that way and hands off the steer. Emergency LDA (on
        unless the setting is Off): the same drift toward a moving vehicle
        beside the car, whatever the indicator says, or across a yellow centre
        line with oncoming traffic. The steer is the planner's own lane keep, so
        its 1.2 rad/s clamp blends it in and out; any steer input overpowers it.
        `ponytail:` it steers to the lane centre, more than Tesla's "safe
        position"; and only within half a metre past the line, so a car that has
        changed lane on purpose is never pulled back.
        """
        world, ego = self.world, self.world.ego
        setting = world.params.get("lane_departure_avoidance", "warning")
        if (
            setting == "off"
            or axis(controls.steer)
            or ego.speed_mps < _LDA_MIN_MPS
            or world.gear != "D"
            or not self.route_available()
        ):
            world.lda_active = None
            return False
        route = self.scene.ego_route
        off = route.lateral_offset((ego.x, ego.y), route.project((ego.x, ego.y)))
        if world.lda_active is not None:
            if abs(off) < _LDA_DONE_M:
                world.lda_active = None
            return world.lda_active is not None
        edge = LANE_W / 2.0 - self._model.width_m / 2.0
        if not edge < abs(off) < LANE_W / 2.0 + _LDA_COMMITTED_M:
            return False
        side = "left" if off > 0 else "right"
        kind = None
        if self._side_threat(side):
            kind = "elda"
        elif setting == "assist" and world.driver_signal != side:
            kind = "lda"
        if kind is None:
            return False
        world.lda_active = kind
        if kind == "elda":
            self._emit("lane_assist", f"steering away from a vehicle on the {side}", "critical")
        else:
            self._emit("lane_assist", "steering back into the lane", "warn")
        return True

    def _side_threat(self, side: str) -> bool:
        """Emergency LDA's two vehicle cases on `side`: a moving vehicle
        alongside, or, across a yellow centre line, one coming the other way.
        Ground truth, like the client's blind-spot light: the driving feed
        deliberately cannot see the flanks."""
        ego = self.world.ego
        c, s = math.cos(ego.heading), math.sin(ego.heading)
        sign = 1.0 if side == "left" else -1.0
        for agent in self._traffic.agents:
            st = agent.state
            if agent.cls == "pedestrian" or abs(st.speed_mps) < _MOVING_MPS:
                continue
            rx, ry = st.x - ego.x, st.y - ego.y
            along, lateral = c * rx + s * ry, sign * (-s * rx + c * ry)
            if not _SIDE_INNER_M <= lateral <= _SIDE_OUTER_M:
                continue
            same_way = math.cos(st.heading - ego.heading) > 0.0
            if same_way and -_SIDE_BEHIND_M <= along <= _SIDE_AHEAD_M:
                return True
            if not same_way and side == "left" and 0.0 <= along <= _ONCOMING_AHEAD_M:
                return True
        return False

    def _driver_safety(self, result: PlanResult, controls: Controls, accel: float, dt: float) -> float:
        """Manual: emergency braking and obstacle-aware acceleration.

        Both look at the nearest object in the car's lane ahead. Not the
        planner's AEB reaction: in Manual the planner's strip follows the line
        the planner WOULD drive (round the obstacle, say), not the car. Lanes
        are measured along the ego route, so both stand down off it
        (`route_available`), as Assist/FSD do. Neither touches a planner mode,
        so the contract fixtures cannot move.
        """
        world, ego = self.world, self.world.ego
        on = (
            world.gear == "D"
            and world.params.get("aeb", "on") != "off"
            and abs(axis(controls.steer)) < _DRIVER_AEB_STEER
            and self.route_available()
        )
        lead, bumper, closing = None, math.inf, 0.0
        if on:
            route = self.scene.ego_route
            lead, gap = _closest_lead(world.detections, route, route.project((ego.x, ego.y)))
            if lead is not None:
                bumper = gap - (self._model.length_m + lead.size.length) / 2.0
                lead_s = route.project((lead.pose.x, lead.pose.y))
                along = lead.speed_mps * math.cos(lead.pose.heading - route.heading_at(lead_s))
                closing = max(ego.speed_mps - along, 0.0)

        # Automatic Collision Evasion: about to hit a vehicle, hand the car to
        # FSD early enough that its own AEB still fits if it cannot steer round.
        if (
            lead is not None
            and world.params.get("collision_evasion", "off") == "on"
            and lead.cls in _VEHICLES
            and ego.speed_mps >= _ACE_MIN_MPS
            and closing > 0.0
        ):
            room = bumper - _DRIVER_AEB_MARGIN_M
            if room <= 0.0 or closing * closing / (2.0 * room) >= _ACE_TRIGGER_MPS2:
                self._change_drive_mode("fsd")
                world.evasion_until = world.t + _ACE_MUTE_S
                self._emit("collision_evasion", "FSD (Supervised) engaged for your safety", "critical")
                return accel

        # Emergency braking: latched on one object until the car stops, the
        # object leaves the lane, or the driver swerves or switches it off.
        if (
            lead is None
            or lead.id != world.aeb_source
            or closing <= 0.0  # matched its speed, or it pulled away
            or ego.speed_mps <= _STOPPED_MPS
        ):
            world.aeb_source = None
        if world.aeb_source is None and lead is not None and closing > 0.0:
            room = bumper - _DRIVER_AEB_MARGIN_M
            demand = math.inf if room <= 0.0 else closing * closing / (2.0 * room)
            if demand >= _DRIVER_AEB_TRIGGER_MPS2:
                world.aeb_source = lead.id
                self._emit("aeb", f"emergency braking for {lead.cls}", "critical")
        if world.aeb_source is not None:
            # A harder brake than this is the driver's own: `min` keeps it.
            return min(accel, jerk_limit(-MANUAL_MAX_DECEL_MPS2, ego.accel_mps2, dt, BRAKE_JERK_MPS3))

        # Obstacle-Aware Acceleration: the accelerator does nothing.
        blocked = (
            lead is not None
            and bool(axis(controls.throttle))
            and ego.speed_mps < _OAA_MAX_MPS
            and bumper < _OAA_GAP_M
        )
        if blocked and not world.oaa_active:
            self._emit("obstacle_aware", "accelerator limited: obstacle ahead", "warn")
        world.oaa_active = blocked
        if blocked:
            return min(accel, -COAST_DECEL_MPS2 if ego.speed_mps > _STOPPED_MPS else 0.0)
        return accel

    @property
    def _surroundings(self) -> Surroundings:
        if self._contact_map is None:
            self._contact_map = Surroundings(self.scene.description)
        return self._contact_map

    def prewarm_surroundings(self) -> None:
        """Build the contact map ahead of need, OFF the sim thread (`SimLoop`).

        Built lazily on the first Manual tick it froze the car at the very
        moment the driver took the wheel: 70 ms on Nob Hill's 2,224 buildings,
        four dropped frames. A map finished after the scene changed is dropped;
        if the driver beats this to it, `_surroundings` still builds on demand.
        """
        scene = self.scene
        if self._contact_map is not None:
            return
        built = Surroundings(scene.description)
        if self.scene is scene and self._contact_map is None:
            self._contact_map = built

    def _kerb_drag(self, accel: float) -> float:
        """Off the tarmac the car bumps along: above a crawl it is dragged
        down hard, whatever the pedals say. A penalty, not a wall -- driving
        onto the pavement is allowed, just slow."""
        ego = self.world.ego
        # ponytail: judged at the car's centre, so half a car on the pavement
        # is still "on the road". Probe the four wheels if that reads wrong.
        off = not self._surroundings.on_road(ego.x, ego.y)
        if off != self.world.off_road:
            self.world.off_road = off
            if off:
                self._emit("off_road", "left the road", "warn")
        if off and abs(ego.speed_mps) > _OFFROAD_MPS:
            return -math.copysign(_OFFROAD_DECEL_MPS2, ego.speed_mps)
        return accel

    def _resolve_contact(self, before: VehicleState, after: VehicleState) -> VehicleState:
        """Refuse a step that drives the car deeper into a wall or another
        car: it stops dead where it was. A step that backs out (or slides
        along without going deeper) is allowed, so the driver can always
        reverse or steer away."""
        size = (self._model.length_m, self._model.width_m)
        # A car on the deck above or the road below is not in the way.
        agents = [a for a in self._traffic.agents if not (self._levels and self._levels.apart(after, a.state))]
        depth, what = self._surroundings.overlap(after, size, agents)
        if depth <= _CONTACT_EPS:
            if self.world.in_contact:
                near, _ = self._surroundings.overlap(after, size, agents, _CONTACT_RELEASE_M)
                self.world.in_contact = near > _CONTACT_EPS
            return after
        if not self.world.in_contact:
            self.world.in_contact = True
            self._emit("collision", f"hit {what}", "critical")
        was, _ = self._surroundings.overlap(before, size, agents)
        if depth > was + _CONTACT_EPS:
            return replace(before, speed_mps=0.0, accel_mps2=0.0, yaw_rate=0.0)
        return after

    def _shift(self, controls: Controls, dt: float) -> None:
        """Manual gear changes: hold the brake at a stop to shift into reverse,
        hold the throttle at a stop to shift back into drive."""
        world, v = self.world, self.world.ego.speed_mps
        if world.gear == "D":
            want = bool(axis(controls.brake)) and v <= _STOPPED_MPS
        else:
            want = bool(axis(controls.throttle)) and v >= -_STOPPED_MPS
        world.shift_hold_s = world.shift_hold_s + dt if want else 0.0
        if world.shift_hold_s >= _SHIFT_HOLD_S:
            world.gear = "R" if world.gear == "D" else "D"
            world.shift_hold_s = 0.0
            self._emit("gear", "reverse" if world.gear == "R" else "drive")

    def _ego_ahead(self) -> VehicleState:
        """The ego as traffic, perception and the planner see it: never moving
        backward. They model a car that drives forward; a reversing ego reads as
        a stopped one rather than feeding negative speeds into gap and TTC maths."""
        ego = self.world.ego
        return ego if ego.speed_mps >= 0.0 else replace(ego, speed_mps=0.0)

    def route_available(self) -> bool:
        """Whether Assist/FSD may engage from the ego's current pose."""
        ego, route = self.world.ego, self.scene.ego_route
        s = route.project((ego.x, ego.y))
        offset = route.lateral_offset((ego.x, ego.y), s)
        heading_error = math.remainder(ego.heading - route.heading_at(s), math.tau)
        return route_ok(offset, heading_error)

    def _change_drive_mode(self, mode: str) -> None:
        world = self.world
        if mode == world.drive_mode:
            return
        world.drive_mode = mode
        world.mode_changed_t = world.t
        if mode in _PLANNER_STEERS:
            world.driver_signal = "off"  # the planner signals for itself now
        if mode in ("off", "fsd"):
            world.set_speed_mps = None
        elif world.set_speed_mps is None:
            v = world.ego.speed_mps
            world.set_speed_mps = v if v >= _MIN_SET_SPEED_MPS else self.posted_limit()
        self._emit("drive_mode", f"drive mode: {_DRIVE_MODE_LABELS[mode]}")

    def _fire_due_hazards(self) -> None:
        """Stage the preset's scheduled hazards that are due, then the
        spontaneous cut-in timer.

        A scheduled hazard the scene declines is retried every
        `_HAZARD_RETRY_S` until its window closes, then reported as
        `hazard_declined` -- a runner can only stage on a green, and the window
        is what lets it wait for one.
        """
        t = self.world.t
        while self._timeline and self._timeline[0][0] <= t:
            _, window_end, kind = self._timeline.pop(0)
            outcome = self.inject_hazard(kind)
            if outcome.ok:
                continue
            if t + _HAZARD_RETRY_S <= window_end:
                self._timeline.append((t + _HAZARD_RETRY_S, window_end, kind))
                self._timeline.sort()
            else:
                self._emit("hazard_declined", outcome.message or kind, "warn")

        period = float(self.world.params["cutin_period_s"])
        if period <= 0:
            self._next_cutin_at = None
            return
        if self._next_cutin_at is not None and t >= self._next_cutin_at:
            # A cut-in needs a legal lane beside the ego, which a scene has only
            # part of the time (grid-merge: ~10% of ticks): a declined one is
            # retried like a scheduled hazard, not lost for a whole interval.
            if self.inject_hazard("cut_in").ok:
                self._next_cutin_at = None
            else:
                self._next_cutin_at = t + _HAZARD_RETRY_S
        if self._next_cutin_at is None:
            rate = 1.0 / max(period, _CUTIN_MIN_PERIOD_S)
            self._next_cutin_at = t + self.rng.expovariate(rate)

    def _guard_world(self) -> None:
        """Repair a non-finite ego state before anything downstream reads it.

        The guard has to run here, not only in the wire assembler: perception
        projects the ego pose onto the route and would raise on a NaN long
        before the frame reached serialisation.
        """
        repaired, clamped = _repair_state(self.world.ego, self.world.last_good_ego)
        if clamped:
            log.warning(
                "non-finite ego state clamped in frame %d: %s",
                self.world.seq,
                ", ".join(clamped),
            )
            self.world.ego = repaired
        else:
            self.world.last_good_ego = repaired

    def _observe(self) -> tuple[list[Detection], list[Detection] | None]:
        """Run every perception source that exists; return (driving, shadow).

        `shadow` is the source NOT driving -- `None` when there is no second
        source at all (`self._ml_perception is None`), a real list (possibly
        empty) whenever both ran. `None` and `[]` are different claims here
        for the same reason `PoseHistory.at` (perception/history.py) keeps
        them apart: `None` means "no second source ran", `[]` means "it ran
        and saw nothing" -- a real, if uneventful, measurement. Collapsing
        them on the wire (`StateUpdate.detections_shadow`) would make "no ML
        running" indistinguishable from "ML saw an empty road".

        Both run, every step, whichever is driving -- that is what shadow
        mode means, and it is the default configuration. Running only the
        selected source would leave the ML path never executed until the
        moment a user switches to it, with a cold tracker: `birth_hits`
        frames during which it publishes nothing, the planner finds no lead,
        and the car accelerates to the speed limit exactly as perception
        changes hands. It also gives Phase 3 two sources that have been
        answering the same question continuously, which is what a comparison
        needs.

        The cost is one projection and one tracker update per *frame* -- not
        per step. `MlPerception.observe` guards both on a `_processed`
        identity check against the pipeline result it last consumed, so at
        60 Hz stepping and ~10 Hz frames the tracker advances roughly one
        step in six. That guard is load-bearing, not an optimisation:
        re-running the tracker on a frame it has already consumed would
        inflate hit streaks and, since every unmatched track takes a miss per
        call, age live tracks to death inside a single frame interval.
        Ground truth's own projection genuinely is per step.

        A deliberate documented deviation from the plan's first global
        constraint. That constraint ("nothing may run on the sim thread
        except the sim") names decode, inference, projection AND tracking as
        the executor's work; only decode and inference actually run there.
        Projection and tracking run here, on the sim thread, and the plan has
        been amended to record the exception rather than the code left
        quietly disagreeing with it. The reasons, in full, are in
        `docs/superpowers/plans/2026-08-20-cycle4-phase2-detector.md` under
        Global Constraints; in short: the cost is bounded (no I/O, a handful
        of boxes, ~10 Hz thanks to the `_processed` guard), and the
        `EgoFrame` half of `observe()` has to stay on the sim thread anyway,
        so moving the rest would split one seam across two threads. Do not
        read this as an accepted cost mentioned in passing -- it is a ruling.

        Which result is *consumed* is chosen per step, never captured at
        construction: `set_perception` flips `perception_mode` at runtime,
        and a source bound once would leave that command looking like it
        worked -- field set, event emitted -- while the car went on driving
        on the other one. Ground truth stays the default, and stays the
        answer whenever no ML source exists.
        """
        ego, agents, route = self._ego_ahead(), self._traffic.agents, self.scene.ego_route
        if self._levels:
            # Crossing above or below the ego, on a bridge or under one: not
            # in its world, whatever the flat sim says about (x, y).
            agents = [a for a in agents if not self._levels.apart(ego, a.state)]
        # Full ground truth stays available as the measurement reference /
        # shadow. The driving feed is what the cabin can resolve: FOV plus
        # building occlusion, with a short rear mirror cone so lane-change
        # still sees approaching traffic behind.
        ground_truth = self._perception.observe(ego, agents, route)
        driving = visible_to_driver(
            ego, ground_truth, self.scene.description.buildings
        )
        ml = None
        if self._ml_perception is not None:
            # Still run in noisy-truth mode, so its tracker stays warm.
            ml = self._ml_perception.observe(ego, agents, route)
        if self.perception_mode == "noisy-truth":
            # Run only while driving: it is not a shadow of anything, and
            # ground truth is the reference the scorecard measures it against.
            noisy = self._noisy.observe(ego, agents, route, self.world.t)
            self._score_shadow(noisy, self._noisy.last_frame_t)
            return noisy, driving
        if ml is None:
            return driving, None
        self._score_shadow(ml, getattr(self._ml_perception, "last_frame_t", None))
        if self.perception_mode == "ml":
            return ml, ground_truth
        return driving, ml

    def _score_shadow(
        self, detections: Sequence[Detection], frame_t: float | None
    ) -> None:
        """Score a non-ground-truth source's latest published frame (ML, or
        noisy-truth while it drives) against the truth recorded for that same
        instant, and cache the result on `perception_score` for
        `state_update` to thread onto the wire.

        Scored once per *frame*, mirroring the `_processed` guard in
        `MlPerception.observe`: `last_frame_t` is a plain read of the
        source's own state (never the world's -- see that property's
        docstring), so comparing it against the last-scored value is enough
        to tell whether this step's publish is the same frame already
        scored or a new one.

        Not every test double passed as `ml_perception` implements
        `last_frame_t` (only `MlPerception` does), so the read is duck-typed
        the same way `reset` is above -- a source with nothing to report
        here simply never gets scored.

        Ground truth for the ML detections' own frame comes from
        `pose_history`, not from `agents` above: `agents` is this step's
        positions, but the detections being scored describe a frame from
        several steps back. Scoring them against `agents` would fold
        perception's own transport latency into position error -- exactly
        what `pose_history` exists to keep separate (see its docstring).
        When the lookup misses -- the frame has aged out of the buffer, or a
        scene swap cleared it -- `perception_score` is left as it was rather
        than scored against the wrong world.

        One reference for every source, so the ladder's rungs compare: the
        recorded truth within `MAX_RANGE_M` that a forward-only camera at the
        recorded ego could resolve (`driver_view.forward_visible`, buildings
        occluding). Neither ML nor noisy-truth has a rear camera, and charging
        them for the blind spot measured scene geometry, not sensing -- recall
        0.14 for noisy-truth on grid-merge against all-around truth.
        """
        if frame_t is None or frame_t == self._scored_frame_t:
            return
        self._scored_frame_t = frame_t
        recorded = self.pose_history.at(frame_t)
        ego = self.pose_history.ego_at(frame_t)
        if recorded is None or ego is None:
            return
        headings = self.pose_history.headings_at(frame_t) or {}
        sizes = self.pose_history.sizes_at(frame_t) or {}
        buildings = self.scene.description.buildings
        truth = [
            o
            for o in recorded
            if o.id in sizes
            and math.hypot(o.x - ego.x, o.y - ego.y) <= MAX_RANGE_M
            and forward_visible(ego, o.x, o.y, headings.get(o.id, 0.0), sizes[o.id], buildings)
        ]
        predictions = [
            Prediction(cls=d.cls, x=d.pose.x, y=d.pose.y) for d in detections
        ]
        self.perception_score = score(predictions, truth)
        self.scorecard.on_score(self.perception_score)

    def _plan(self, dt: float | None = None) -> PlanResult:
        """Compute this tick's detections, signal phases and plan, and cache all three.

        The single place a plan is produced. `state_update()` reads the cache
        rather than recomputing, so the ribbon the frontend draws is the plan
        the integrator actually consumed.

        Ground-truth signal phases are cached on `world.signals` so the HUD and
        the 3D lamps show the real world. The planner receives a *separate*
        observed map from `RoadRulesObserver` — only devices the ego can see —
        so the car's stop/go decisions are driven by vision, not the sim clock.

        `dt` defaults to `self.dt` -- `state_update()` calls this with no
        argument when it needs to plan before any `step()` has run. `step()`
        itself always passes its own (possibly overridden) `dt` through, so
        `STOP_DWELL_S` accumulates against the same clock the world is
        actually advancing on rather than silently reverting to `self.dt`.
        """
        dt = self.dt if dt is None else dt
        detections, detections_shadow = self._observe()
        signals = self._signals.state(self.world.t)
        truth = {s.id: s for s in signals}
        desc = self.scene.description
        ego = self._ego_ahead()
        observed = self._road_rules.observe(
            ego,
            self.world.t,
            truth,
            desc.traffic_lights,
            desc.stop_signs,
            desc.buildings,
        )
        context = PlanContext(
            t=self.world.t,
            dt=dt,
            signals=observed,
            control_points=[*self.scene.control_points, *self.scene.crossings],
            # Wired at the same moment `CenterlineFollower` gains the
            # execution behind a lane-change decision (Task 5, Cycle 3
            # Phase 2) -- so the wire's `lane_change_left`/`_right` label and
            # the car's actual lateral motion arrive together, rather than
            # the FSM's decision (Task 4) being observable with nothing
            # behind it.
            lanes=self.scene.lanes,
        )
        result = self._planner.plan(
            ego,
            self.scene.ego_route,
            detections,
            self._limits(),
            context,
        )
        self.world.detections = detections
        self.world.detections_shadow = detections_shadow
        self.world.signals = signals
        self.world.plan_result = result
        return result

    def posted_limit(self) -> float:
        """The limit governing the street the ego is on right now.

        Falls back to the scene-wide figure whenever the route carries no
        per-segment limits -- `SyntheticGrid` never sets them, so the synthetic
        scenarios behave exactly as they did before this existed.

        Known artifact, measured rather than assumed: where the route grazes a
        service road at a junction, one route segment can match that road and
        the reported limit dips for a single frame. Over a 150 s Nob Hill lap
        that is 2 frames in 9000 (0.02%), each exactly one frame long, which at
        60 Hz moves the car by well under a tenth of a metre per second before
        it reverts. Deliberately not smoothed: hysteresis here would be state
        and tuning spent on an artifact three orders of magnitude smaller than
        the thing this method exists to fix (53.8% of that same lap posts a
        limit the old scene-wide scalar got wrong).
        """
        route = self.scene.ego_route
        if not route.segment_limits:
            return self.scene.speed_limit_mps
        s = route.project((self.world.ego.x, self.world.ego.y))
        return route.limit_at(s) or self.scene.speed_limit_mps

    def _limits(self) -> PlanLimits:
        """What the planner is held to. The limit is the posted one, lowered
        along a comfort braking curve into any slower zone within braking
        distance -- so the car slows before the sign, not after it. The HUD's
        `Ego.speed_limit_mps` stays `posted_limit()`, what the street posts."""
        p = self.world.params
        limit = self.posted_limit()
        route = self.scene.ego_route
        if route.segment_limits:
            v = self.world.ego.speed_mps
            look = v * v / (2 * COMFORT_DECEL_MPS2) + STOP_MARGIN_M
            s = route.project((self.world.ego.x, self.world.ego.y))
            ahead = route.limit_ahead(s, look, COMFORT_DECEL_MPS2)
            if ahead is not None:
                limit = min(limit, ahead)
        margin = float(p["speed_margin_mph"]) * MPH
        if self.world.set_speed_mps is not None:
            # Cruise/Assist: the driver's set speed replaces limit + margin.
            # Slower zones ahead and every other cap still apply in the planner.
            limit, margin = self.world.set_speed_mps, 0.0
        return PlanLimits(
            speed_limit_mps=limit,
            speed_cap_mps=float(p["ego_speed_cap_mph"]) * MPH,
            follow_distance_s=float(p["follow_distance_s"]),
            speed_margin_mps=margin,
        )

    def _record_history(self) -> None:
        offset = self.scene.ego_route.lateral_offset((self.world.ego.x, self.world.ego.y))
        self.world.history.append((self.world.t, offset))
        cutoff = self.world.t - _TRAJECTORY_HISTORY_S
        self.world.history = [h for h in self.world.history if h[0] >= cutoff]

    def _record_truth(self) -> None:
        """Snapshot where every agent actually is (and, alongside it, which
        way each one is facing), keyed by the instant those positions
        describe -- `world.t` *after* `step` has incremented it, which is
        the same `t` the `StateUpdate` assembled from this tick carries. A
        frame echoes that `t` back verbatim, so this is the key
        `pose_history.at(frame_t)` will later be asked for, and the snapshot
        under it is the world the shutter actually saw.

        Heading rides alongside position in the same snapshot, read back via
        `pose_history.headings_at(frame_t)`, for the same reason position
        does: `label_frame` (`perception/capture.py`) needs the heading *as
        of the instant the frame describes*, not whatever it has become by
        the time a capture handler gets around to reading it. Recording the
        two together, once, under one lock (`perception/history.py`) is what
        keeps a heading read from ever describing a different instant than
        the position it is paired with.

        Every step whenever either of two consumers exists, regardless of
        perception mode: Phase 3 scoring reads this after the fact, and a
        frame's `t` cannot be known in advance, so nothing short of recording
        continuously keeps the instant it eventually asks for in the buffer.
        `--capture` (Cycle 5) is the second consumer -- it labels a captured
        frame against exactly this snapshot (`perception/capture.py`), and
        needs it recorded even when no ML source is attached at all: a plain
        `streetlab serve --capture <dir>` run has `_ml_perception is None`.
        With neither consumer there is nobody to read this at all -- the
        shipped `.app` is ground-truth only -- so the early return below
        skips the work rather than allocating a snapshot and a hypot per
        agent for nobody. That is a statement about who consumes this, not
        about how expensive it would be to keep running; it is what keeps
        this as wide as the documented exception to "nothing runs on the sim
        thread except the sim", which covers projection and tracking, not
        this.

        The two consumers disagree on how *much* of the snapshot they need,
        so the gating differs by which one is asking:

        - ML scoring is gated to `MAX_RANGE_M` from ego, the same constant
          and the same straight-line measure both perception sources publish
          within (`perception/service.py`, `perception/ml_source.py`).
          `ScriptedTraffic` spreads agents around the whole scene so ego
          meets them at intervals -- recording every agent regardless of
          distance would count every far-away one as a false negative every
          step, and `recall` would measure how large the scene is rather
          than how the detector performs. Ungated precision and
          `mean_pos_err_m` are unaffected -- `GATE_M` in
          `perception/scoring.py` already keeps a distant truth from ever
          stealing a nearby prediction -- so only recall cared.
        - `--capture` is deliberately UNGATED. Its real visibility limit is
          `MIN_BOX_PX` in image space (`perception/capture.py`), not a
          world-space radius, and at `fov_y = 50 deg` and 640x384 that limit
          is set by a car's HEIGHT, not its width, in both orientations: a
          sedan is only ~1.5 m tall against 1.8-4.5 m wide, so the vertical
          extent of its projected box crosses `MIN_BOX_PX` first regardless
          of which way it is facing. Measured directly against
          `project_box`: a head-on car is 8.45x7.04 px at 90 m and 4.06x3.38
          px at 185 m, crossing the 4.0 px floor (on height) at roughly
          157 m; broadside is 20.80x6.93 px at 90 m and crosses (again on
          height) at roughly 155 m. So the real cutoff is ~155-157 m in
          either orientation, not the few-hundred-metre figure width alone
          would suggest -- still a real 65-67 m band (90-157 m) of visible,
          above-threshold vehicles that `MAX_RANGE_M` would leave unlabelled,
          and this capture is reused as a fine-tuning dataset, where an
          unlabelled visible car actively teaches "car = background". So
          capture records every agent and lets `label_frame`'s own clamp
          against `MIN_BOX_PX` decide visibility instead.

        The cost of that: a run with both `--capture` and an ML source
        active (`streetlab serve --capture <dir> --perception ml`) reports a
        `recall` that measures scene size, not detector performance --
        ungating for capture ungates the same snapshot `_score_ml` reads,
        since there is exactly one snapshot per instant, not one per
        consumer. That is the deliberate price of the ungating, stated here
        rather than left for someone to discover later while puzzling over a
        bad number: capture runs are not scoring runs, and nothing here
        tries to keep the two apart within one snapshot.

        One residual gap, deliberately left rather than chased here: the ML
        gate above uses the ego *as of the instant being recorded* -- the
        correct "frame time" ego for whichever future frame lands on this
        `t`. `MlPerception.observe` instead gates its publication against
        the ego of *now*, applied to a track computed from a frame captured
        one inference-latency earlier (see `EgoFrame.range_to`'s docstring,
        and `observe`'s own "Recomputed every step even so" note). The two
        egos are metres apart, not the scene-spanning miss this method
        fixes.
        """
        if (
            self._ml_perception is None
            and not self._capture
            and self.perception_mode != "noisy-truth"
        ):
            return
        if self._capture:
            agents = self._traffic.agents
        else:
            ex, ey = self.world.ego.x, self.world.ego.y
            agents = [
                a
                for a in self._traffic.agents
                if math.hypot(a.state.x - ex, a.state.y - ey) <= MAX_RANGE_M
            ]
        # `objects`, `headings` and `sizes` are built from the same filtered
        # `agents` list, in the same pass, so a heading or extent recorded
        # under this `t` is guaranteed to describe the same instant -- and
        # the same agent -- as the position recorded alongside it. See this
        # method's docstring on why that pairing matters, and
        # `PoseHistory.record` on why extents ride along even though an
        # agent's dimensions never change.
        objects = [
            TruthObject(id=a.id, cls=a.cls, x=a.state.x, y=a.state.y) for a in agents
        ]
        headings = {a.id: a.state.heading for a in agents}
        sizes = {a.id: a.size for a in agents}
        self.pose_history.record(self.world.t, objects, headings, sizes, self.world.ego)

    # -- frame assembly ---------------------------------------------------- #

    def _world_agents(self) -> list[WorldAgent]:
        """Ground truth for every agent: not range-gated, not perception-gated."""
        return [
            WorldAgent(
                id=a.id,
                cls=a.cls,
                pose=Pose(x=a.state.x, y=a.state.y, heading=a.state.heading),
                size=Size(length=a.size.length, width=a.size.width, height=a.size.height),
                speed_mps=a.state.speed_mps,
            )
            for a in self._traffic.agents
        ]

    def state_update(self) -> StateUpdate:
        self._guard_world()
        # Reuse this tick's plan rather than computing a second one. The frame
        # therefore carries a plan derived from the ego pose at the START of
        # the tick alongside the pose at the END -- a 1/60 s, 0.149 m skew at
        # the measured Nob Hill lap speed. Planning after integration instead
        # would remove the skew at the cost of a full frame of control delay in
        # the tracker, which is the worse trade.
        if self.world.plan_result is None:
            self._plan()
        plan = self.world.plan_result
        assert plan is not None  # `_plan()` above guarantees it
        detections = self.world.detections
        frame = assemble_state_update(
            world=self.world,
            scene=self.scene,
            detections=detections,
            world_agents=self._world_agents(),
            detections_shadow=self.world.detections_shadow,
            plan=plan.plan,
            # Reused from `_plan()` rather than recomputed, for the same
            # reason as `posted_limit_mps` below: the phase the car obeyed and
            # the phase the HUD shows must not be two separate computations
            # that can drift.
            signals=self.world.signals,
            sim_rate_hz=1 / self.dt,
            # The planner signals when it steers; a person signals for themself.
            turn_signal=(
                plan.turn_signal
                if self.world.drive_mode in _PLANNER_STEERS
                else self.world.driver_signal
            ),
            # Passed in rather than recomputed inside the assembler: this is
            # the same figure the planner was just given, so the speed the HUD
            # posts and the speed the car is actually holding to cannot drift
            # apart on a street where they differ.
            posted_limit_mps=self.posted_limit(),
            perception_pipeline=self.perception_pipeline,
            perception_mode=self.perception_mode,
            perception_quality=self.perception_score,
        )
        self.world.events = []
        return frame

    # -- commands ---------------------------------------------------------- #

    def apply_dict(self, raw: Any) -> CommandOutcome:
        """Validate a raw command off the wire and apply it. Never raises."""
        parsed = parse_command(raw)
        if not parsed.ok:
            return CommandOutcome(ok=False, message=f"invalid command: {parsed.error}")
        return self.apply(parsed.value)

    def apply(self, command: Any) -> CommandOutcome:
        handler = getattr(self, f"_cmd_{command.cmd}", None)
        if handler is None:
            # `toggle_layer` and `set_camera` are client concerns; acknowledging
            # them keeps the command path uniform.
            return CommandOutcome(ok=True, message=f"{command.cmd} is a client-side concern")
        return handler(command)

    def _cmd_set_paused(self, command) -> CommandOutcome:
        self.world.paused = command.paused
        return CommandOutcome(ok=True, message="paused" if command.paused else "running")

    def _cmd_step(self, command) -> CommandOutcome:
        self.world.pending_steps += command.frames
        return CommandOutcome(ok=True, message=f"stepping {command.frames} frames")

    def _cmd_reset(self, command) -> CommandOutcome:
        if self._preset is not None:
            # The whole preset load, on the same seed, so the params and the
            # hazard timeline replay along with the traffic.
            self._load_preset(self._preset, self._seed)
        else:
            self._load(self.scene.description.scenario_id)
        self._emit("reset", "scenario reset")
        return CommandOutcome(ok=True, message="reset")

    def _cmd_load_scenario(self, command) -> CommandOutcome:
        previous_seed = self._seed
        if command.seed is not None:
            self._seed = command.seed
        try:
            self._load(command.scenario_id)
        except KeyError:
            self._seed = previous_seed
            return CommandOutcome(
                ok=False, message=f"unknown scenario: {command.scenario_id}"
            )
        self._emit("scenario_loaded", f"loaded {command.scenario_id}")
        return CommandOutcome(ok=True, message="loaded", scene=self.scene_description())

    def _cmd_load_preset(self, command) -> CommandOutcome:
        """Load a walkthrough preset (`sim/presets.py`). The seed is the
        command's, else the preset's pinned one, else fresh -- so a fresh-seed
        preset differs on every load and still replays on `reset`."""
        from sim import presets

        preset = presets.PRESETS.get(command.preset_id)
        if preset is None:
            return CommandOutcome(ok=False, message=f"unknown preset: {command.preset_id}")
        seed = command.seed
        if seed is None:
            seed = preset.seed if preset.seed is not None else SystemRandom().randrange(1, 2**31)
        self._load_preset(preset, seed)
        return CommandOutcome(ok=True, message=f"loaded {preset.id}", scene=self.scene_description())

    def _load_preset(self, preset: Preset, seed: int) -> None:
        from sim import presets

        self._seed = seed
        # Before `_load`: traffic reads `traffic_speed_scale` at construction.
        # The recipe replaces every backend param, so an earlier preset's
        # override (say cut-in-gauntlet's `cutin_period_s`) cannot leak into
        # this one; `adopt_scene` then restarts the cut-in timer from it.
        self.world.params.update({**DEFAULT_PARAMS, **preset.params})
        # Also before `_load`: its t = 0 truth record and noisy reset depend on
        # the mode, so a first load from ground truth must already be noisy to
        # replay exactly like a Reset or Replay of the same seed.
        mode = self.select_perception(preset.perception)
        self._load(presets.resolve_scene(preset, self._source))
        self._preset = preset
        self.scorecard = Scorecard(preset.id, preset.duration_s)
        self._timeline = presets.schedule(preset, self.rng)
        if mode != preset.perception:
            self._emit(
                "preset_note",
                f"{preset.perception} perception is unavailable here; running on {mode}",
            )
        self._emit("preset_loaded", f"{preset.id}: seed {seed}")

    def perception_modes(self) -> set[str]:
        """The perception modes this simulation can drive on right now."""
        modes = {"ground-truth", "noisy-truth"}
        if self._ml_perception is not None:
            modes.add("ml")
        return modes

    def select_perception(self, mode: PerceptionMode) -> PerceptionMode:
        """Drive on `mode`, or on the best available stand-in, and say which.

        One fallback for every unavailable mode: `noisy-truth` where it exists
        (the nearest thing to a detector), otherwise ground truth.
        """
        available = self.perception_modes()
        if mode not in available:
            mode = "noisy-truth" if "noisy-truth" in available else "ground-truth"
        self._set_mode(mode)
        return mode

    def _set_mode(self, mode: PerceptionMode) -> None:
        # Entering noisy-truth starts it cold: tracks left from an earlier
        # stint are stale world coordinates the planner could brake for.
        if mode == "noisy-truth" and self.perception_mode != mode:
            self._noisy.reset()
        self.perception_mode = mode
        assessor = getattr(self._planner, "assessor", None)
        if assessor is not None:
            assessor.trust_speed = mode == "ground-truth"

    def _cmd_run_summary(self, command) -> CommandOutcome:
        s = self._emit_summary(complete=False)
        return CommandOutcome(
            ok=True,
            message=(
                f"run summary at {s.t_s:g}s: {s.distance_m:g} m, "
                f"{s.collisions} collisions, {s.hard_brakes} hard brakes"
            ),
        )

    def _emit_summary(self, *, complete: bool) -> RunSummary:
        summary = self.scorecard.summary(
            scenario_id=self.scene.description.scenario_id,
            seed=self._seed,
            t=self.world.t,
            perception_mode=self.perception_mode,
            complete=complete,
        )
        self.world.events.append(
            SimEvent(
                t=round(self.world.t, 3),
                level="info",
                code="run_summary",
                message="run complete" if complete else "run summary",
                summary=summary,
            )
        )
        return summary

    def _cmd_load_location(self, command) -> CommandOutcome:
        """Ack now, build later.

        The build takes seconds — geocode plus an Overpass fetch — so it goes to
        the executor and the finished scene reaches clients through the epoch
        push, not through this ack. Failures surface in `events[]`.
        """
        builder = getattr(self._source, "build_location", None)
        if builder is None:
            return CommandOutcome(
                ok=False,
                message=f"{type(self._source).__name__} does not support load_location",
            )
        if self._build_sink is None:
            return CommandOutcome(ok=False, message="no build executor attached")

        query, radius, destination = command.query, command.radius_m, command.destination
        # A picked suggestion's coordinates skip the second geocode. The label
        # text is the display name; the pair is both-or-neither (schema).
        picks: dict = {}
        if command.lat is not None and command.lon is not None:
            picks["place"] = Place(lat=command.lat, lon=command.lon, display_name=query)
        if destination and command.destination_lat is not None and command.destination_lon is not None:
            picks["destination_place"] = Place(
                lat=command.destination_lat, lon=command.destination_lon, display_name=destination
            )
        self._build_sink(
            lambda on_progress: builder(
                query, radius, destination=destination, on_progress=on_progress, **picks
            )
        )
        label = f"{query} → {destination}" if destination else query
        self._emit("location_requested", f"building {label}")
        return CommandOutcome(ok=True, message=f"building {label}")

    def _cmd_set_param(self, command) -> CommandOutcome:
        if command.key not in DEFAULT_PARAMS:
            # Render-only and unknown keys are accepted and ignored, so a newer
            # frontend cannot break an older backend.
            return CommandOutcome(ok=True, message=f"{command.key} ignored by the backend")
        if command.key in ("cutin_period_s", "traffic_density", "pedestrian_density"):
            # Read every tick by `_fire_due_hazards`, on the sim thread: a
            # string or a non-finite float would raise there and stop the
            # world. Zero or negative is a valid "off".
            value = command.value
            try:
                finite = math.isfinite(float(value))
            except (OverflowError, ValueError):  # a huge int, or a string
                finite = False
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not finite:
                return CommandOutcome(
                    ok=False, message=f"{command.key} must be a finite number, not {value!r}"
                )
        self.world.params[command.key] = command.value
        if command.key == "traffic_speed_scale":
            self._traffic.set_speed_scale(float(command.value))
        if command.key == "traffic_density":
            self._traffic.set_density(float(command.value))
        return CommandOutcome(ok=True, message=f"{command.key} = {command.value}")

    def _cmd_set_drive_mode(self, command) -> CommandOutcome:
        mode = command.mode
        if mode in _PLANNER_STEERS and not self.route_available():
            return CommandOutcome(
                ok=False, message=f"{_DRIVE_MODE_LABELS[mode]} unavailable: off route"
            )
        if mode != "off" and self.world.gear == "R":
            if self.world.ego.speed_mps < -_STOPPED_MPS:
                return CommandOutcome(
                    ok=False, message=f"{_DRIVE_MODE_LABELS[mode]}: stop reversing first"
                )
            self.world.gear = "D"
            self.world.shift_hold_s = 0.0
        self._change_drive_mode(mode)
        if command.set_speed_mps is not None and mode in ("cruise", "autosteer"):
            cap = float(self.world.params["ego_speed_cap_mph"]) * MPH
            self.world.set_speed_mps = min(command.set_speed_mps, cap)
        return CommandOutcome(ok=True, message=f"drive mode: {_DRIVE_MODE_LABELS[mode]}")

    def _cmd_drive_input(self, command) -> CommandOutcome:
        """Store the held controls and walk the hand-over ladder: steering under
        Assist/FSD drops to Cruise, braking under anything drops to Manual.

        Only on a fresh press (the axis crossing the deadband from rest): a
        released key ramps down over ~0.25 s client-side, and engaging a mode
        in that window must not be undone by the tail of the release."""
        world = self.world
        prev = live(world.controls, world.t)
        world.controls = Controls(
            steer=command.steer, throttle=command.throttle, brake=command.brake, t=world.t
        )
        pressed_steer = axis(command.steer) and not axis(prev.steer)
        pressed_brake = axis(command.brake) and not axis(prev.brake)
        if pressed_steer and world.drive_mode in _PLANNER_STEERS:
            self._change_drive_mode("cruise")
        if pressed_brake and world.drive_mode != "off":
            self._change_drive_mode("off")
        if command.signal is not None:
            world.driver_signal = command.signal
        return CommandOutcome(ok=True)

    def _cmd_lane_change(self, command) -> CommandOutcome:
        if self.world.drive_mode not in _PLANNER_STEERS:
            return CommandOutcome(ok=False, message="lane changes need Assist or FSD")
        fsm = getattr(self._planner, "fsm", None)
        if fsm is None or not hasattr(fsm, "request_lane_change"):
            return CommandOutcome(ok=False, message="this planner cannot change lanes")
        route, ego = self.scene.ego_route, self._ego_ahead()
        ok, message = fsm.request_lane_change(
            1 if command.direction == "left" else -1,
            ego,
            route,
            route.project((ego.x, ego.y)),
            self.scene.lanes,
            self.world.detections,
            self.scene.control_points,
            {s.id: s for s in self.world.signals},
        )
        return CommandOutcome(ok=ok, message=message)

    def _cmd_set_perception(self, command) -> CommandOutcome:
        if command.mode == "ml" and self.perception_pipeline is None:
            return CommandOutcome(
                ok=False, message="no perception pipeline: start with --perception ml"
            )
        if command.mode not in self.perception_modes():
            return CommandOutcome(ok=False, message=f"{command.mode} perception is unavailable")
        self._set_mode(command.mode)
        self._emit("perception_mode", f"perception: {command.mode}")
        return CommandOutcome(ok=True, message=f"perception: {command.mode}")

    def _cmd_inject_hazard(self, command) -> CommandOutcome:
        return self.inject_hazard(command.kind)

    def inject_hazard(self, kind: str) -> CommandOutcome:
        """Stage one of `sim/events.py`'s scenarios.

        This method used to BE the hazard set: one branch, and whatever `kind`
        arrived, the lead vehicle braked hard under that name. `kind` is a free
        string on the wire, so the registry needed no protocol change -- and an
        unknown kind still acks rather than raising, because a newer frontend
        must not be able to crash an older backend.

        Imported inside the method: `sim.events` stages against a `Simulation`
        and imports this module for the type, so a module-level import here
        would close the cycle.
        """
        from sim import events

        scenario = events.resolve(kind)
        if scenario is None:
            return CommandOutcome(ok=False, message=f"unknown hazard kind: {kind}")
        result = scenario.stage(self)
        if isinstance(result, events.Declined):
            return CommandOutcome(ok=False, message=f"{kind}: {result.reason}")
        self._emit(scenario.code, f"{scenario.code}: {result}", scenario.level)
        return CommandOutcome(ok=True, message=f"injected {scenario.code}: {result}")

    def _emit(self, code: str, message: str, level: str = "info") -> None:
        self.world.events.append(
            SimEvent(t=round(self.world.t, 3), level=level, code=code, message=message)
        )
        self.scorecard.on_event(code, self.world.t)

    def _check_trip_complete(self) -> None:
        """Emit `trip_complete` once the ego actually settles into STOP at an
        open route's own end -- not merely once it is nearby or slowing down,
        which would fire just as readily for a car stopped at a red light a
        block short of its destination. `fsm` is duck-typed the same way
        `reset` is elsewhere in this class: a user-supplied planner with no
        `.fsm` at all simply never reports arrival, same as before this
        existed.
        """
        if self._trip_complete_emitted:
            return
        fsm = getattr(self._planner, "fsm", None)
        if (
            fsm is not None
            and fsm.state is BehaviorState.STOP
            and fsm.target_id == ARRIVAL_CONTROL_ID
        ):
            self._emit("trip_complete", "arrived at destination")
            self._trip_complete_emitted = True


# --------------------------------------------------------------------------- #
# The wire boundary                                                            #
# --------------------------------------------------------------------------- #


def _lane_from_the_right(off: float, lo: float, count: int) -> int:
    """Which of `count` forward lanes contains `off`, counting 0 from the kerb.

    `off` and `lo` are both signed from the road's centreline, positive to the
    LEFT, with `lo` the kerbside edge of the forward carriageway. Containment,
    the same rule `lane_change_is_legal` fits a target lane by -- clamped,
    because an ego that has strayed past either edge is still in the nearest
    real lane and `lane_count` has to bound the index the wire carries.
    """
    return min(max(int(math.floor((off - lo) / LANE_W)), 0), count - 1)


def _lane_state(
    scene: BuiltScene,
    route,
    ego_s: float,
    offset: float,
    heading_error: float,
    detections: Sequence[Detection],
) -> LaneState:
    """Report the lane the ego is in, not the lane it was assumed to be in.

    The carriageway model is `map/lanes.py`'s, read back off the `LaneSet`
    rather than derived again: a road `(lanes_forward + lanes_backward) *
    LANE_W` wide has its forward half at `[-W/2, -W/2 + lanes_forward *
    LANE_W]` signed from its centreline, left-positive, and the car sits at its
    route's own offset from that centreline plus whatever it has strayed from
    the route. Which lane of that half contains the sum is the answer.

    What this replaces was the MIRROR of it -- `count - 1 - round(offset /
    LANE_W)` read the car's offset from its own ROUTE as an offset from the
    kerbside lane, on the premise that the ego drives kerbside. It does not:
    `EGO_LANE_INSET` is a half-lane inset from a centreline that means the
    DIVIDER on a two-way street, so wherever two lanes run the ego's way it is
    the inner one (`docs/superpowers/plans/2026-08-16-cycle3-phase2-revision.md`).
    On grid-loop's California St that made the wire say lane 1 of 2 for a car
    measurably in lane 0.

    `lane_index` counts from the LEFT because `LanePosition.tsx:47-48` reads it
    that way (`leftExists = lane_index > 0`); the carriageway counts from the
    right, so the two are converted here rather than either side changing
    convention.
    """
    lanes = scene.lanes
    count = lanes.count_at(ego_s) if lanes is not None else 1
    road = lanes.road_at(ego_s) if lanes is not None else None
    ego_off = lanes.ego_offset_at(ego_s) if lanes is not None else 0.0

    # The kerbside edge of the forward carriageway. With no matched road there
    # is no oncoming half to sit beside, which leaves the one forward lane
    # `count` then reports centred on the centreline -- the same lane 0 a
    # `LaneSet`-less scene has always reported.
    lo = -(count + (road.lanes_backward if road is not None else 0)) * LANE_W / 2.0
    car_off = ego_off + offset
    from_right = _lane_from_the_right(car_off, lo, count)
    # Where the ego's ROUTE sits in that carriageway. It differs from the car's
    # own lane whenever the car has crossed a boundary its route has not, and
    # that difference is what re-bases the offset below.
    route_from_right = _lane_from_the_right(ego_off, lo, count)
    index = count - 1 - from_right

    return LaneState(
        lane_index=index,
        lane_count=count,
        lane_width_m=LANE_W,
        # The car's offset from the centre of the lane THIS FRAME REPORTS, and
        # never further from it than half a lane. While the car is in its
        # route's own lane that is exactly `Route.lateral_offset`: the ego's
        # lane IS `ego_route` (`derive_lanes`), so nothing is re-based on the
        # frames -- the overwhelming majority -- where the two agree.
        #
        # Where they disagree the offset is measured from the reported lane's
        # GEOMETRIC centre instead. Subtracting whole `LANE_W`s from a
        # route-relative offset, which is what this did, silently assumes the
        # route sits on a lane centre; on Sacramento Street (oneway 2/0) it
        # sits within half a millimetre of a lane BOUNDARY, so 9 mm of drift
        # crossed it and the wire reported 3.591 m -- a full lane width of
        # displacement for a car driving straight, which `LanePosition.tsx:37`
        # draws by popping the ego icon into the next lane. It recurred on
        # every traversal.
        #
        # Only on the disagreeing frames, deliberately: measuring from the
        # geometric centre unconditionally would fold `EGO_LANE_INSET`'s
        # up-to-1.8 m misplacement of the ego route itself (ruling Q19) into
        # every frame of a car that is driving perfectly straight.
        offset_m=(
            offset
            if from_right == route_from_right
            else car_off - (lo + (from_right + 0.5) * LANE_W)
        ),
        heading_error=heading_error,
        # No forward lane to the left means this lane's left edge IS the centre
        # divider, so it reports what the road says is painted there -- "none"
        # on a oneway, which the `"double_yellow" if count > 1` guess this
        # replaces could not say at all.
        left_marking=(
            (road.center_marking if road is not None else "solid_white")
            if index == 0
            else "dashed_white"
        ),
        right_marking="solid_white" if from_right == 0 else "dashed_white",
        neighbors=[_neighbor(d, route, ego_s) for d in detections],
    )


def _trip(world: WorldState, scene: BuiltScene, ego_s: float, bad: list[str]) -> Trip:
    """The ego's place on its route, for the HUD.

    The ETA uses the same speed the planner is held to -- the posted limit
    where the route carries one, the scene-wide figure where not, never more
    than the Max speed cap -- through `estimate_travel_s`, the one estimate
    the catalog's durations use too.
    """
    route = scene.ego_route
    length = route.length_m
    remaining = max(0.0, length - ego_s)
    cap = float(world.params["ego_speed_cap_mph"]) * MPH
    margin = float(world.params["speed_margin_mph"]) * MPH
    eta = estimate_travel_s(
        route, ego_s, remaining, scene.speed_limit_mps, cap, scene.control_points, margin
    )
    driven = max(0.0, _finite("trip.distance_driven_m", world.odometer_m, bad))
    return Trip(
        route_length_m=length,
        distance_driven_m=driven,
        distance_remaining_m=remaining,
        eta_s=max(0.0, _finite("trip.eta_s", eta, bad)),
        laps=int(driven // length) if route.closed else 0,
        closed=route.closed,
    )


def assemble_state_update(
    *,
    world: WorldState,
    scene: BuiltScene,
    detections: Sequence[Detection],
    world_agents: Sequence[WorldAgent],
    detections_shadow: Sequence[Detection] | None,
    plan: Plan,
    signals: Sequence[SignalState],
    sim_rate_hz: float,
    turn_signal: TurnSignal = "off",
    posted_limit_mps: float | None = None,
    perception_pipeline: PerceptionPipeline | None = None,
    perception_mode: PerceptionMode = "ground-truth",
    perception_quality: ScoreResult | None = None,
) -> StateUpdate:
    """Build the one message the frontend consumes at frame rate.

    Every float that reaches the wire passes through `_finite` on the way. The
    reason is specific rather than defensive: `z.number()` on the other side
    rejects NaN, `parseServerMessage` drops the whole frame when it does, and the
    visible symptom is a car that stops moving with nothing in the log. Clamping
    and warning turns an invisible failure into a legible one.
    """
    bad: list[str] = []
    ego = world.ego
    route = scene.ego_route

    # Projecting onto the route is the most expensive thing in this function, so
    # it happens once and is threaded through everything that needs it.
    ego_s = route.project((ego.x, ego.y))
    offset = _finite("lane.offset", route.lateral_offset((ego.x, ego.y), ego_s), bad)
    lane_heading = route.heading_at(ego_s)
    heading_error = _finite(
        "lane.heading_error", math.remainder(ego.heading - lane_heading, math.tau), bad
    )

    speed = _finite("ego.speed_mps", ego.speed_mps, bad)
    target = _finite("plan.target_speed_mps", plan.target_speed_mps, bad, lo=0.0)
    ttc = _closest_ttc(detections)
    pose = Pose(
        x=_finite("ego.x", ego.x, bad),
        y=_finite("ego.y", ego.y, bad),
        heading=_finite("ego.heading", ego.heading, bad),
    )
    accel = _finite("ego.accel", ego.accel_mps2, bad)
    steering = _finite("ego.steering_angle", ego.steering_angle, bad)
    yaw_rate = _finite("ego.yaw_rate", ego.yaw_rate, bad)
    t = max(0.0, _finite("t", world.t, bad))
    drive_accel = -accel if world.gear == "R" else accel

    if bad:
        log.warning(
            "non-finite values clamped in frame %d: %s",
            world.seq,
            ", ".join(sorted(set(bad))),
        )

    return StateUpdate(
        seq=world.seq,
        t=t,
        sim_rate_hz=sim_rate_hz,
        paused=world.paused,
        assist_active=world.drive_mode != "off",
        scenario_id=scene.description.scenario_id,
        ego=Ego(
            pose=pose,
            speed_mps=speed,
            accel_mps2=accel,
            steering_angle=steering,
            yaw_rate=yaw_rate,
            # Pedals act along the gear's direction: in reverse, accelerating
            # backward is throttle and slowing toward zero is brake.
            throttle=_clamp01(max(0.0, drive_accel) / 2.2),
            brake=_clamp01(max(0.0, -drive_accel) / 4.5),
            gear="R" if world.gear == "R" else "D",
            speed_limit_mps=(
                scene.speed_limit_mps if posted_limit_mps is None else posted_limit_mps
            ),
            cruise=Cruise(
                mode=world.drive_mode,
                set_speed_mps=(
                    world.set_speed_mps
                    if world.set_speed_mps is not None
                    else target
                    if world.drive_mode == "fsd"
                    else abs(speed)  # a magnitude: reversing must not fail the wire's >= 0
                ),
                fsd_available=route_ok(offset, heading_error),
            ),
            size=Size(length=4.7, width=1.9, height=1.45),
            turn_signal=turn_signal,
        ),
        detections=list(detections),
        world_agents=list(world_agents),
        # Null when there is no second source at all; a real (possibly
        # empty) list whenever both sources ran -- see `_observe`'s
        # docstring. Never collapse `None` into `[]` here.
        detections_shadow=(
            None if detections_shadow is None else list(detections_shadow)
        ),
        plan=plan,
        telemetry=Telemetry(
            radar=_radar(ego, detections),
            lane=_lane_state(scene, route, ego_s, offset, heading_error, detections),
            ttc_s=ttc,
            vehicle=_vehicle_status(world, perception_mode),
            trajectory=_trajectory(world, offset),
            trip=_trip(world, scene, ego_s, bad),
        ),
        signals=list(signals),
        events=list(world.events),
        # Null distinguishes "no scored perception running" from "measured,
        # and zero": there is none unless `--perception ml` started a pipeline
        # or noisy-truth is driving.
        perception=(
            perception_pipeline.stats(perception_mode, quality=perception_quality)
            if perception_pipeline is not None
            else _noisy_stats(perception_quality)
            if perception_mode == "noisy-truth"
            else None
        ),
    )


_STATE_FIELDS = (
    "x",
    "y",
    "heading",
    "speed_mps",
    "yaw_rate",
    "accel_mps2",
    "steering_angle",
)


def _repair_state(
    state: VehicleState, last_good: VehicleState | None
) -> tuple[VehicleState, list[str]]:
    """Return a finite state plus the names of any fields that had to be fixed.

    A poisoned field falls back to its last known-good value rather than to
    zero, so the car holds its position for a frame instead of teleporting to
    the world origin.
    """
    broken = [f for f in _STATE_FIELDS if not math.isfinite(getattr(state, f))]
    if not broken:
        return state, []
    fallback = last_good or VehicleState(x=0.0, y=0.0, heading=0.0, speed_mps=0.0)
    fixed = {f: getattr(fallback, f) for f in broken}
    if "speed_mps" in fixed:
        fixed["speed_mps"] = max(0.0, fixed["speed_mps"])
    return replace(state, **fixed), broken


def _finite(name: str, value: float, bad: list[str], *, lo: float | None = None) -> float:
    if not math.isfinite(value):
        bad.append(name)
        return 0.0 if lo is None else lo
    return value


def _clamp01(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return 0.0 if v < 0 else 1.0 if v > 1 else v


def _closest_ttc(detections: Sequence[Detection]) -> float | None:
    ttcs = [d.ttc_s for d in detections if d.ttc_s is not None]
    return round(min(ttcs), 3) if ttcs else None


def _neighbor(d: Detection, route, ego_s: float) -> LaneNeighbor:
    return LaneNeighbor(
        id=d.id,
        cls=d.cls,
        lane_offset=d.lane_offset or 0,
        longitudinal_m=round(
            route.signed_gap(ego_s, route.project((d.pose.x, d.pose.y))), 2
        ),
        lateral_m=(d.lane_offset or 0) * LANE_W,
        speed_mps=d.speed_mps,
        hazard=d.hazard,
    )


def _radar(ego: VehicleState, detections: Sequence[Detection]) -> list[RadarPoint]:
    """One tracked return per detection, plus a little static clutter.

    The clutter exists so the polar plot does not read as a perfectly clean
    sensor; it is cosmetic and carries no meaning downstream.
    """
    points: list[RadarPoint] = []
    for d in detections:
        dx, dy = d.pose.x - ego.x, d.pose.y - ego.y
        rng = math.hypot(dx, dy)
        azimuth = math.remainder(math.atan2(dy, dx) - ego.heading, math.tau)
        closing = d.speed_mps - ego.speed_mps
        points.append(
            RadarPoint(
                id=d.id,
                azimuth=round(azimuth, 4),
                range_m=round(rng, 2),
                range_rate_mps=round(closing, 2),
                rcs_db=round(12.0 - min(rng, 90) * 0.08, 2),
                tracked=True,
            )
        )
    for i in range(6):
        # Deterministic pseudo-clutter: a fixed lattice in the sensor frame.
        points.append(
            RadarPoint(
                id=None,
                azimuth=round(-0.9 + i * 0.36, 4),
                range_m=round(14.0 + i * 11.0, 2),
                range_rate_mps=0.0,
                rcs_db=round(-6.0 - i, 2),
                tracked=False,
            )
        )
    return points


def _noisy_stats(quality: ScoreResult | None) -> PerceptionStats:
    """Noisy-truth's wire stats when no pipeline exists: no detector, no frames."""
    return PerceptionStats(
        mode="noisy-truth",
        pipeline=False,
        detector_ms=None,
        server_e2e_ms=None,
        frames_received=0,
        frames_dropped=0,
        precision=None if quality is None else quality.precision,
        recall=None if quality is None else quality.recall,
        mean_pos_err_m=None if quality is None else quality.mean_pos_err_m,
        health="ok",
    )


_PERCEPTION_DETAIL: dict[str, str] = {
    "ground-truth": "ground truth",
    "noisy-truth": "noisy truth",
    "ml": "ml detector",
}


def _vehicle_status(world: WorldState, mode: PerceptionMode) -> VehicleStatus:
    # Battery drains slowly with distance so the readout is not frozen.
    battery = max(4.0, 92.0 - world.t * 0.02)
    return VehicleStatus(
        battery_pct=round(battery, 2),
        range_km=round(battery * 4.4, 1),
        motor_temp_c=round(38.0 + min(world.t, 600) * 0.02, 1),
        tire_pressure_kpa=(248.0, 247.0, 245.0, 246.0),
        subsystems=[
            # The detail names what the planner is actually driving on. It
            # used to say "ground truth" unconditionally, which was true only
            # while `set_perception` could not change the answer.
            Subsystem(
                key="perception",
                label="Perception",
                status="ok",
                detail=_PERCEPTION_DETAIL[mode],
            ),
            Subsystem(key="planner", label="Planner", status="ok", detail="centerline"),
            Subsystem(key="control", label="Control", status="ok", detail=None),
            Subsystem(key="battery", label="Battery", status="ok", detail=None),
        ],
        overall="ok",
    )


def _trajectory(world: WorldState, offset: float) -> TrajectoryPrediction:
    """Observed lateral history (t < 0) followed by a decay toward the centreline,
    plus the prediction the planner is currently reacting to, if it is."""
    samples = [
        TrajectorySample(t=round(t - world.t, 3), lateral_m=round(d, 3))
        for t, d in world.history
        if t - world.t >= -_TRAJECTORY_HISTORY_S
    ]
    steps = int(_TRAJECTORY_HORIZON_S / _TRAJECTORY_STEP_S)
    for i in range(1, steps + 1):
        t = i * _TRAJECTORY_STEP_S
        # The planner pulls the car back to the centreline; model that as a
        # first-order decay rather than re-simulating the whole horizon.
        samples.append(
            TrajectorySample(t=round(t, 3), lateral_m=round(offset * math.exp(-t / 1.2), 3))
        )

    threat, label = _threat_series(world.plan_result.reaction if world.plan_result else None, steps)
    return TrajectoryPrediction(
        horizon_s=_TRAJECTORY_HORIZON_S,
        planned=samples,
        threat=threat,
        threat_label=label,
    )


_REACTION_VERBS = {"aeb": "Emergency braking", "yield_to_entry": "Yielding", "pull_over": "Pulling over"}


def _threat_series(
    reaction: Reaction | None, steps: int
) -> tuple[list[TrajectorySample] | None, str | None]:
    """The sideways path of the thing the planner is reacting to, over the horizon.

    This is the prediction the planner acts on -- `plan/hazard.py`'s strip
    window for its source -- not a separate guess: `offset + v_lat * t` relative
    to the line the ego is steering along, stopped at the far edge of the strip
    once it has crossed (it is no longer a threat beyond it). It replaced an
    exponential decay drawn for any detection flagged `hazard`, which showed a
    curve the planner knew nothing about.
    """
    if reaction is None or reaction.source_window is None:
        return None, None
    w = reaction.source_window
    series = []
    for i in range(steps + 1):
        t = i * _TRAJECTORY_STEP_S
        lateral = w.offset_m + w.lateral_speed_mps * t
        if w.lateral_speed_mps < 0:
            lateral = max(lateral, -w.strip_half_m)
        elif w.lateral_speed_mps > 0:
            lateral = min(lateral, w.strip_half_m)
        series.append(TrajectorySample(t=round(t, 3), lateral_m=round(lateral, 3)))
    verb = _REACTION_VERBS.get(reaction.kind, "Reacting")
    return series, f"{verb} for {w.cls}"


# --------------------------------------------------------------------------- #
# The threaded loop                                                            #
# --------------------------------------------------------------------------- #


class SimLoop:
    """Runs a `Simulation` on its own thread and publishes into a latest-wins slot.

    Frames are dropped rather than queued when nobody reads fast enough: a
    driving simulator wants the newest state, never a backlog of stale ones.
    """

    def __init__(
        self,
        sim: Simulation,
        *,
        hz: float = 60.0,
        capture_sink: CaptureSink | None = None,
    ) -> None:
        self.sim = sim
        self.hz = hz
        # `None` unless `--capture` was passed; `_Connection._capture_frame`
        # reads this to decide whether an incoming camera frame has anywhere
        # to go. Lives here, not on `Simulation`, because it survives across
        # reconnects the way `Simulation.capture` (the bool that un-gates
        # `_record_truth`) already does -- a `_Connection` is per-socket and
        # comes and goes, this does not.
        self.capture_sink = capture_sink
        # A frame number private to the sink's whole lifetime, handed out by
        # `next_capture_seq` below -- deliberately NOT the wire's own
        # `CameraFrameCmd.seq`, which restarts at zero on every reconnect
        # (see that method's docstring). Touched only from the asyncio
        # event-loop thread inside `_ingest_frame`, which never awaits
        # between reading and incrementing it, so plain increments are safe
        # with no lock: nothing else can run on that thread in between.
        self._capture_seq = 0
        self._latest: StateUpdate | None = None
        self._lock = threading.Lock()
        self._published = threading.Event()
        self._commands: queue.Queue[tuple[Any, Future]] = queue.Queue()
        # The newest `drive_input`, latest-wins: ~30 Hz of held controls must
        # neither queue up behind each other nor be acked one by one.
        self._drive_input: Any = None
        # The scene whose contact map has been handed to a background build.
        self._prewarmed_for: Any = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # Wall-clock cost of `sim.step()` + `sim.state_update()`, the last
        # ~300 ticks (~5s at 60Hz). Read by /health for the perf overlay.
        self._step_times_ms: deque[float] = deque(maxlen=300)
        # Slow work — geocoding, Overpass, disk — runs here so the sim thread
        # never waits on the network. One worker: two concurrent location
        # builds would race to swap, and the newest would win anyway.
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="streetlab-build"
        )
        # Latest-wins: a scene that finished while another was already waiting
        # is simply the newer answer.
        self._pending_scene: BuiltScene | None = None
        self._scene_epoch = 0
        # Events raised off-thread. `world.events` is rewritten by the sim
        # thread every frame, so an executor thread appending to it directly
        # would be a race; a queue is the same shape commands already use.
        self._events: queue.Queue[SimEvent] = queue.Queue()
        # Every event ever published, with a monotonic index, so a reader that
        # missed the frame an event rode on can still collect it.
        #
        # `Simulation.state_update()` DRAINS `world.events` into the frame it
        # builds, and `_run` builds one frame per tick while publishing only
        # the newest to `_latest`. A client reads `snapshot()` on its own
        # independent clock, so the two loops drift and the reader skips
        # frames -- taking their events with them, permanently. Measured: a
        # `location_failed` raised by an off-thread build was logged by the
        # backend every time and reached the browser only most of the time,
        # leaving the location search box disabled forever when it did not.
        # Hazards, `reset` and `scenario_loaded` ride the same channel.
        #
        # Bounded because this is a live stream, not a log: a client that
        # vanishes for a minute has no claim on a minute of backlog. 512 is
        # ~8 s at the fastest rate events are plausibly raised, and far beyond
        # the one-or-two-frame slip this exists to absorb.
        self._event_log: deque[tuple[int, SimEvent]] = deque(maxlen=512)
        self._event_seq = 0
        sim.set_build_sink(self.submit_scene)

    def _record_events(self, events: Sequence[SimEvent]) -> None:
        """Append this frame's events to the replayable log. Sim thread only."""
        if not events:
            return
        with self._lock:
            for event in events:
                self._event_seq += 1
                self._event_log.append((self._event_seq, event))

    def events_since(self, cursor: int) -> tuple[int, list[SimEvent]]:
        """Events newer than `cursor`, and the cursor to pass in next time.

        A caught-up reader gets `(cursor, [])`. A reader whose cursor has
        fallen off the back of the bounded log gets whatever is still there
        rather than an error -- dropping the oldest events is the documented
        cost of the bound, and it beats stalling the stream.
        """
        with self._lock:
            if not self._event_log:
                return self._event_seq, []
            fresh = [event for seq, event in self._event_log if seq > cursor]
            return self._event_seq, fresh

    def next_capture_seq(self) -> int:
        """A fresh, gap-free frame number for the capture sink.

        Deliberately decoupled from `CameraFrameCmd.seq`: that counter is
        `captureSeq++` in the frontend, restarted at zero by a reconnect, a
        scene swap, or a page reload, while this counter and the sink it
        numbers both live for the whole process. Reusing the wire `seq`
        would let a post-reconnect frame silently overwrite an earlier
        JPEG and duplicate a COCO `image_id` -- an "ordinary event, not a
        pathological one" per the task that added this. Labels are keyed by
        `sim_t` downstream: `CaptureSink.write` (`perception/capture.py`)
        never persists a `track_id` on the annotation records it writes
        (only the in-memory `LabelBox` carries one), so a determinism check
        comparing two runs keys annotations by `(sim_t, category_id, bbox)`
        rather than `(sim_t, track_id)` -- see the task-4 report for why
        that is an equally strict check here. Either way, nothing reads
        this counter's value as anything but a unique file name.
        """
        seq = self._capture_seq
        self._capture_seq += 1
        return seq

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def latest(self) -> StateUpdate | None:
        with self._lock:
            return self._latest

    @property
    def scene_epoch(self) -> int:
        """Bumped on every scene swap. Connections compare against it."""
        with self._lock:
            return self._scene_epoch

    def snapshot(self) -> tuple[int, StateUpdate | None]:
        """The epoch and the latest frame, read together as one pair.

        `scene_epoch` and `latest` are each individually lock-guarded, but
        reading them as two SEPARATE acquisitions guarantees nothing about
        their joint consistency. `_take_pending_scene` bumps `_scene_epoch`
        strictly before the `state_update()` call that produces the frame a
        later `_latest = frame` publishes — so within one `_run()` iteration,
        the epoch a reader sees is always at least as new as the frame it is
        paired with. A caller doing two separate reads can still straddle
        that ordering: read the OLD epoch (no mismatch, skip the scene push),
        then have a swap land, then read the NEW `latest` — and end up
        sending a `state_update` for a scenario it never announced. Taking
        both under this single `with self._lock:` closes that gap: whatever
        epoch and frame a caller gets here were never mutated by the sim
        thread in between, so the frame's generation can never be ahead of
        the epoch read alongside it.
        """
        with self._lock:
            return self._scene_epoch, self._latest

    def step_time_percentiles_ms(self) -> tuple[float, float]:
        """p50/p95 wall-clock step time over the recent window, in ms."""
        with self._lock:
            samples = sorted(self._step_times_ms)
        return _percentile(samples, 50.0), _percentile(samples, 95.0)

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="streetlab-sim", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        # `cancel_futures=True` only cancels builds that had not yet started;
        # one already running keeps going and lands in `_pending_scene`,
        # where nothing will ever consume it now that the loop is stopped.
        self._executor.shutdown(wait=False, cancel_futures=True)

    def submit(self, raw: Any) -> Future:
        """Queue a command for application between steps. Returns a Future."""
        future: Future = Future()
        self._commands.put((raw, future))
        return future

    def set_drive_input(self, raw: Any) -> None:
        """Stash held controls for the next tick. Never blocks, never acks."""
        with self._lock:
            self._drive_input = raw

    def submit_scene(self, build: SceneBuilder) -> None:
        """Build a scene off the sim thread and swap it in when it is ready."""

        def emit_progress(stage: str, fraction: float) -> None:
            # Called from the executor thread, same as the rest of `run()` --
            # `self._events` is a `queue.Queue`, already the cross-thread
            # channel `_drain_events` (sim thread) drains every tick, so a
            # progress update rides the same path a failure or a build note
            # already does. `self.sim.t` is read, never written, from here;
            # the exception handler below already reads it the same way.
            self._events.put(
                SimEvent(
                    t=round(self.sim.t, 3),
                    level="info",
                    code="location_progress",
                    message=stage,
                    progress=fraction,
                )
            )

        def run() -> None:
            try:
                scene = build(emit_progress)
            except Exception as exc:
                # Full detail goes to the server log; `describe_build_failure`
                # narrows what actually reaches a client to a plain sentence
                # -- a raw httpx/Nominatim exception string means nothing to
                # someone who just typed an address.
                log.warning("scene build failed: %s", exc)
                self._events.put(
                    SimEvent(
                        t=round(self.sim.t, 3),
                        level="warn",
                        code="location_failed",
                        message=describe_build_failure(exc),
                    )
                )
                return
            for code, message in scene.build_notes:
                self._events.put(
                    SimEvent(t=round(self.sim.t, 3), level="info", code=code, message=message)
                )
            with self._lock:
                self._pending_scene = scene

        self._executor.submit(run)

    def await_frame(self, timeout: float = 1.0) -> StateUpdate | None:
        """Block until a frame newer than the last one read is published."""
        self._published.clear()
        if not self._published.wait(timeout):
            return self.latest
        return self.latest

    def _run(self) -> None:
        period = 1.0 / self.hz
        next_at = time.monotonic()
        while not self._stop.is_set():
            self._drain_commands()
            self._take_drive_input()
            self._drain_events()
            self._take_pending_scene()
            self._prewarm_contact()
            step_start = time.perf_counter()
            self.sim.step()
            frame = self.sim.state_update()
            step_ms = (time.perf_counter() - step_start) * 1000.0
            # Before publishing: the log has to hold this frame's events even
            # if no reader ever sees this particular frame.
            self._record_events(frame.events)
            with self._lock:
                self._latest = frame
                self._step_times_ms.append(step_ms)
            self._published.set()

            next_at += period
            delay = next_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                # Fell behind: give up the missed frames rather than spiral into
                # an ever-growing catch-up debt.
                next_at = time.monotonic()

    def _drain_commands(self) -> None:
        while True:
            try:
                raw, future = self._commands.get_nowait()
            except queue.Empty:
                return

            try:
                outcome = self.sim.apply_dict(raw)
            except Exception as exc:  # pragma: no cover - defensive
                log.exception("command raised: %r", raw)
                outcome = CommandOutcome(ok=False, message=str(exc))

            # The caller may have timed out and cancelled while this sat in the
            # queue. Delivering to a cancelled future raises InvalidStateError,
            # which — thrown from here — would take the whole sim thread down
            # and silently stop the world.
            if future.set_running_or_notify_cancel():
                future.set_result(outcome)

    def _take_drive_input(self) -> None:
        with self._lock:
            raw, self._drive_input = self._drive_input, None
        if raw is not None:
            outcome = self.sim.apply_dict(raw)
            if not outcome.ok:
                log.debug("dropping drive_input: %s", outcome.message)

    def _drain_events(self) -> None:
        while True:
            try:
                self.sim.world.events.append(self._events.get_nowait())
            except queue.Empty:
                return

    def _prewarm_contact(self) -> None:
        """Once per scene, build its contact map on a background thread."""
        scene = self.sim.scene
        if self._prewarmed_for is scene or self.sim._contact_map is not None:
            return
        self._prewarmed_for = scene
        threading.Thread(
            target=self.sim.prewarm_surroundings, name="streetlab-contact", daemon=True
        ).start()

    def _take_pending_scene(self) -> None:
        """Swap at a step boundary — never mid-step, where half the world would
        belong to the old scene and half to the new."""
        with self._lock:
            scene = self._pending_scene
            self._pending_scene = None
        if scene is None:
            return
        self.sim.adopt_scene(scene)
        with self._lock:
            self._scene_epoch += 1


def _percentile(sorted_samples: list[float], pct: float) -> float:
    """Nearest-rank percentile of an already-sorted list. 0.0 if empty."""
    if not sorted_samples:
        return 0.0
    k = (len(sorted_samples) - 1) * (pct / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return sorted_samples[int(k)]
    return sorted_samples[lo] * (hi - k) + sorted_samples[hi] * (k - lo)


def make_ack(command_id: str, cmd: str, outcome: CommandOutcome, t: float) -> Ack:
    return Ack(
        id=command_id,
        cmd=cmd,
        ok=outcome.ok,
        message=outcome.message,
        t=round(t, 3),
    )
