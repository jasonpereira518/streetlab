# Driving fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the five driving faults in the design (stop-sign deadlock, box blocking, false AEB on right turns, pedestrians as junction rivals, pull-away snap), each at its root cause, and pin them with a dense-traffic regression run.

**Architecture:** Targeted fixes on the existing rules, never a new junction manager. Two shared pure helpers in `plan/behavior.py` (`queued_behind`, `exit_blocked`) are imported by both the ego FSM and traffic (`sim/agents.py` already imports from `plan.behavior`), so the two sides can't drift. Each fix lands with a failing staged test first; a `-m slow` module then records the app's real densities.

**Tech Stack:** Python 3.11 + `uv` + pytest (backend), TypeScript + three.js + vitest (frontend).

**Spec:** `docs/superpowers/specs/2026-11-29-driving-fixes-design.md` (approved by Jason 2026-12-06). Read it before any task.

All backend paths are under `streetlab-backend/`; run backend commands from there. Frontend paths are under `streetlab/`.

## Global Constraints

- Python 3.11 only. `filterwarnings = ["error"]`: a new warning fails the suite.
- No wire change, no `PROTOCOL_VERSION` bump.
- Anti-goals: no AEB debounce, delay or higher TTC threshold; no "stuck too long, just go" timer. Every real-hazard test that fires today fires on the same tick.
- Hazard-test assertions stay unchanged: `test_the_ego_never_touches_a_hazard`, the `stops_within_the_modelled_distance` family, the contract cut-in fixture.
- A fix on one side (ego or traffic) gets its twin on the other.
- Contract fixtures may be regenerated (`uv run pytest ../contract --update-fixtures`) when behaviour moves the `grid-merge` frames; the cut-in fixture must still contain its hazard frame, and the diff is read as behaviour.
- `BASELINE_FAILS` in `tests/test_driving_budgets.py` are strict xfails: a fix that closes one deletes its row.
- Shared constants already in `plan/behavior.py`: `WAIT_MIN_M = 6.0`, `WAIT_MAX_M = 22.0`, `MOVING_MPS = 0.5`, `CREEP_MPS = 2.5`, `STOP_ZONE_M = 7.0`, `JUNCTION_CLEAR_M = 14.0`. Reuse, don't copy.
- New constants (my calls from the spec, each with its reason in a comment): `QUEUE_COS = 0.9`, `QUEUE_LATERAL_M = 2.0`, `EXIT_MARGIN_M = 2.0`, `PULLAWAY_JERK_MPS3 = 6.0` (= `MAX_JERK_MPS3`; fallback 20.0), `PULLAWAY_S = 1.0`, frontend spring `ω = 18 rad/s` (~0.25 s settle).
- Use `git grep` or `command grep`, never plain `grep` (it skips gitignored files).
- Commit per task on `claude/driving-fixes`. Never push or open a PR without Jason's go-ahead. Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never commit `docs/screenshots/.hero-midframe-preview.png`.

## Review Focus

1. **Closed routes wrap.** `grid-loop` is closed, so an exit window can span the route's `s = 0` seam. Expected: a blocker just past the seam still blocks. Test in Task 2.
2. **Turning exits.** A car turning right at a junction exits onto the cross street; the room check must follow the route round the corner, not look straight ahead. Expected: a stopped car on the cross street holds the turner; one straight ahead doesn't. Test in Task 4.
3. **A walker standing in the exit lane.** Expected: pedestrians never count as "no room" (Fix 4's rule applies to the room check too); the crosswalk ceiling and AEB still handle them. Test in Task 5.
4. **A stalled hazard car just past a junction.** Today the ego enters the box, stops behind it, and passes it. With the box rule it holds at the line. Expected: it still gets past within 60 s. Test in Task 5; if it fails, the ego's room check skips detections with `hazard=True`, and that is recorded in the write-up.
5. **An ego braking hard into a pull-away.** The pull-away limit only caps rises in accel; it must never delay a brake. Expected: any tick where the law or a reaction asks for less accel than the previous tick gets it unchanged. Test in Task 7.

---

### Task 1: Dense-run metrics, baseline with AEB sources

Records what each baseline AEB episode was for (the spec's first task), and adds the helpers Task 9 asserts with.

**Files:**
- Modify: `evaluation/driving_metrics.py` (`Run`, `record`, new functions after `aeb_activations`)
- Create: `../scripts/dense_driving_report.py`
- Test: `tests/test_dense_metrics.py`

**Interfaces:**
- Produces:
  - `Run.reaction_cls: np.ndarray` (`"<U16"`, default empty): the `cls` of the detection on that frame whose id equals `reaction_source_id`, `""` if none.
  - `Run.agent_speed: tuple[dict[str, float], ...]`: per frame, agent id → speed (m/s). Default `()`.
  - `longest_true_run(mask: np.ndarray, dt: float) -> tuple[float, int]`: (duration s, start index) of the longest contiguous True run; `(0.0, -1)` if none.
  - `aeb_episodes(run: Run) -> list[AebEpisode]`, `@dataclass(frozen=True) AebEpisode(t: float, duration_s: float, source_id: str, cls: str)`, one per contiguous `maneuver == "emergency_brake"` stretch, source and cls from its first frame.
  - `longest_standstill(run: Run) -> tuple[float, float]`: (duration s, start time) of the longest stretch with `speed < 0.1`.
  - `controlled_boxes(sim: Simulation) -> list[tuple[tuple[float, float], float]]`: `(centre, radius_m)` of every `sim._traffic._junctions` entry whose centre is within 2 m of a `stop_sign` or `signal` control point position (scene control points plus every ambient lane's).
  - `traffic_box_stall_s(run: Run, boxes) -> float`: longest time any one agent spent with speed `< MOVING_MPS` and centre inside a box disc.
  - `dense_sim(key: Literal["grid_loop", "grid_boulevard", "nobhill"], nob_hill_scene, seed: int) -> Simulation`: `Simulation(SyntheticGrid(), "grid-loop" | "grid-boulevard", seed=seed)` (Nob Hill via `adopt_scene`), then `set_param traffic_density 12.0` and `pedestrian_density 2.0`.

- [ ] **Step 1: Write the failing tests** in `tests/test_dense_metrics.py`:

```python
def test_longest_true_run_finds_the_longest_stretch():
    m = np.array([0, 1, 1, 0, 1, 1, 1, 0], dtype=bool)
    assert longest_true_run(m, 0.5) == (1.5, 4)
    assert longest_true_run(np.zeros(3, dtype=bool), 0.5) == (0.0, -1)

def test_aeb_episodes_carry_their_source_class():
    sim = make_sim("grid", None, seed=7)   # density 0, short
    run = record(sim, 5.0, "t")
    assert run.reaction_cls.shape == run.reaction_source.shape
    assert aeb_episodes(run) == [] or all(e.cls for e in aeb_episodes(run))

def test_dense_sim_uses_the_apps_densities(nob_hill_scene):
    sim = dense_sim("grid_loop", nob_hill_scene, seed=1)
    assert sim.world.params["traffic_density"] == 12.0
    assert sim.world.params["pedestrian_density"] == 2.0

def test_controlled_boxes_cover_the_grid_stop_and_signal_junctions(nob_hill_scene):
    boxes = controlled_boxes(dense_sim("grid_loop", nob_hill_scene, seed=1))
    assert boxes and all(r > 0 for _c, r in boxes)
```

- [ ] **Step 2: Run, confirm fail:** `uv run pytest -q tests/test_dense_metrics.py` → ImportError.
- [ ] **Step 3: Implement** the Interfaces above. `reaction_cls` is filled in `record` next to `reaction[i]` (line ~473) from the frame's detections; `agent_speed` next to the agent boxes. `longest_standstill` and `traffic_box_stall_s` are built on `longest_true_run`.
- [ ] **Step 4: Run, confirm pass**, plus `uv run pytest -q tests/test_driving_budgets.py` (nothing else changed).
- [ ] **Step 5: Write `scripts/dense_driving_report.py`**: for keys `grid_loop`, `grid_boulevard`, `nobhill` × seeds `1, 7`, record 300 s and write JSON with share at rest, `longest_standstill`, AEB episodes (t, duration, source, cls), contacts (`collisions`), `traffic_box_stall_s`, mean and p95 wall time per `sim.step()`. Arg `--out PATH`.
- [ ] **Step 6: Run the baseline in the background** (6 × 300 s; about 10-20 min): `uv run python ../scripts/dense_driving_report.py --out /private/tmp/claude-501/s/344884432065/scratchpad/dense_before.json`. Expected: matches the spec's baseline table within run noise, now with each AEB episode classed. Keep the JSON for the write-up (Task 10).
- [ ] **Step 7: Commit** `evaluation/driving_metrics.py tests/test_dense_metrics.py ../scripts/dense_driving_report.py`: "Driving metrics: AEB source class, standstill and box-stall measures, dense report".

### Task 2: Shared junction helpers

**Files:**
- Modify: `plan/behavior.py` (module-level functions after the `CREEP_MPS` block)
- Test: `tests/test_junction_rules.py`

**Interfaces:**
- Produces:
  - `queued_behind(ref: tuple[float, float, float], other: tuple[float, float, float]) -> bool`: both `(x, y, heading)`. True when `other` is behind `ref` along `ref`'s heading by `0 < back <= WAIT_MAX_M`, `cos(other.h - ref.h) > QUEUE_COS`, and `|cross| < QUEUE_LATERAL_M`.
  - `exit_blocked(route: Route, s_from: float, s_to: float, others: Iterable[tuple[float, float, float]]) -> bool`: `others` are `(x, y, speed)`. True if any has `speed < MOVING_MPS`, projects onto `route` at an arc length within `[s_from, s_to]` measured forward with `route.signed_gap` (so closed routes wrap), and has `|route.lateral_offset(...)| < QUEUE_LATERAL_M`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_queued_behind_only_on_the_same_approach():
    ref = (0.0, 0.0, 0.0)
    assert queued_behind(ref, (-8.0, 0.5, 0.05))
    assert not queued_behind(ref, (-8.0, 3.0, 0.0))        # next lane
    assert not queued_behind(ref, (8.0, 0.0, 0.0))         # ahead
    assert not queued_behind(ref, (-8.0, 0.0, math.pi/2))  # crossing
    assert not queued_behind(ref, (-25.0, 0.0, 0.0))       # past WAIT_MAX_M

STRAIGHT = Route([(0.0, 0.0), (100.0, 0.0)], closed=False)

def test_exit_blocked_by_a_stopped_car_in_the_window_only():
    assert exit_blocked(STRAIGHT, 50.0, 62.0, [(55.0, 0.3, 0.0)])
    assert not exit_blocked(STRAIGHT, 50.0, 62.0, [(55.0, 0.3, 3.0)])  # moving
    assert not exit_blocked(STRAIGHT, 50.0, 62.0, [(55.0, 3.5, 0.0)])  # other lane
    assert not exit_blocked(STRAIGHT, 50.0, 62.0, [(70.0, 0.0, 0.0)])  # beyond

def test_exit_window_wraps_the_seam_of_a_closed_route():
    loop = Route([(0, 0), (100, 0), (100, 100), (0, 100)], closed=True)
    assert exit_blocked(loop, 395.0, 405.0, [(2.0, 0.2, 0.0)])  # s = 2 is past the seam
```

- [ ] **Step 2: Run, confirm fail:** `uv run pytest -q tests/test_junction_rules.py` → ImportError.
- [ ] **Step 3: Implement both functions** and the three constants (`QUEUE_COS`, `QUEUE_LATERAL_M`, `EXIT_MARGIN_M`). `exit_blocked` skips points farther than `(s_to - s_from) + 10 m` from `route.point_at(s_from)` before projecting (cheap prefilter).
- [ ] **Step 4: Run, confirm pass.**
- [ ] **Step 5: Commit** "Junction rules: shared queue and exit-room tests".

### Task 3: Queue check on both sides (Fix 1) and pedestrians out (Fix 4)

Both edit `_track_waiters`, so they share a task.

**Files:**
- Modify: `sim/agents.py:1616-1618` (`_may_take_box`, ego rival), `plan/behavior.py` `_track_waiters` (:723) and `_intersection_clear` (:1029)
- Test: `tests/test_ambient_traffic.py`, `tests/test_behavior.py`

**Interfaces:**
- Consumes: `queued_behind` (Task 2).
- Produces: nothing new.

- [ ] **Step 1: Write the failing tests.**
  - `tests/test_ambient_traffic.py::test_an_ego_queued_behind_a_car_is_not_its_rival_at_an_all_way_stop`: staged as `test_a_car_queued_behind_you_is_not_ahead_of_you_at_an_all_way_stop` (grid-arterial, eastbound lane at (-80, -80)). `front` at `target.s - 1.0`, speed 0; ego `VehicleState` at `lane.route.point_at(target.s - 9.0)` with the route's heading there, speed 0; `traffic._waiting[front.id] = ((-80, -80), 5.0)`; `traffic._ego_waiting[_junction_key(target.position)] = 4.0`. Assert `traffic._may_take_box(front, target, world)`.
  - `tests/test_ambient_traffic.py::test_an_ego_waiting_at_another_line_still_goes_first`: same, but the ego at rest on the junction's southern approach facing north, 10 m from the centre. Assert `not traffic._may_take_box(front, target, world)`.
  - `tests/test_behavior.py::test_a_car_queued_behind_the_ego_is_not_its_rival(road)`: centre (59, 0), stop sign at s=50. Give `_waiting_car` a `det_id="waiting"` kwarg. For 1 s, ego at x=44 rolling 2 m/s with a car at rest at (38, 0, heading 0); then ego at rest at x=47 for 4 s with the same car. Assert the decision reaches `CREEP`.
  - `tests/test_behavior.py::test_a_pedestrian_waiting_on_the_corner_does_not_hold_the_ego(road)`: as `test_at_an_all_way_stop_a_car_that_stopped_first_goes_first`, but the waiter has `cls="pedestrian"` and stays put. Assert `CREEP` within 3 s of the ego's dwell.
  - `tests/test_behavior.py::test_a_walker_on_the_crosswalk_still_stops_the_ego_at_a_junction(road)`: a `crosswalk` control point at s=52 with `extent` across the road, a pedestrian on it in the ego's path; ego released from the stop sign. Assert the decision's ceiling is 0 at the line (the `_crossing_ceiling` path), so it does not creep onto the crossing.
- [ ] **Step 2: Run, confirm the first, third and fourth fail** (`uv run pytest -q tests/test_ambient_traffic.py tests/test_behavior.py -k "queued_behind or another_line or corner or crosswalk_still"`); the second and fifth already pass and stay as guards.
- [ ] **Step 3: Implement.**
  - `_may_take_box`: append the ego to `rivals` only if `not queued_behind((agent.state.x, agent.state.y, agent.state.heading), (ego.x, ego.y, ego.heading))`.
  - `_track_waiters`: gains `ego: VehicleState`; skips `d.cls == "pedestrian"` and any `d` with `queued_behind((ego.x, ego.y, ego.heading), (d.pose.x, d.pose.y, d.pose.heading))`. Update its caller in `_junction_step`.
  - `_intersection_clear`: skip `d.cls == "pedestrian"`.
- [ ] **Step 4: Run, confirm pass**, then the junction suites: `uv run pytest -q -m "not slow" tests/test_ambient_traffic.py tests/test_behavior.py tests/test_junctions.py tests/test_junction_yield.py tests/test_crosswalks.py tests/test_right_of_way.py`.
- [ ] **Step 5: Commit** "All-way stops: no rival queued behind, no pedestrian rivals (both sides)".

### Task 4: Don't block the box, traffic side (Fix 2)

**Files:**
- Modify: `sim/agents.py`: `_may_take_box` (last line), `_obey` signal branch (:1522-1524), new method `_exit_has_room`
- Test: `tests/test_right_of_way.py`, `tests/test_ambient_traffic.py`

**Interfaces:**
- Consumes: `exit_blocked`, `EXIT_MARGIN_M` (Task 2).
- Produces: `IdmTraffic._exit_has_room(self, agent: Agent, target: ControlPoint, world: TrafficWorld) -> bool`. Box radius `r`: `self._box_r[key]` if present, else the nearest `Junction.radius_m` within `radius + _CONTROL_REACH_M` (the lookup `_right_of_way` already does), else 6.0. Window on `agent.route`: from `s_c = agent.route.project(target.position)` to `s_c + r + agent.size.length + EXIT_MARGIN_M`. Others: `self._near(target.position, r + agent.size.length + EXIT_MARGIN_M + 10)` minus `agent`, plus the ego.

- [ ] **Step 1: Write the failing tests.**
  - `tests/test_ambient_traffic.py::test_a_car_at_an_all_way_stop_holds_its_line_and_its_turn_while_the_exit_is_full`: grid-arterial staging as above, `front` past its dwell, nobody waiting, a stopped agent spawned on `front`'s route at `s_c + r + 3` with `target_speed_mps = 0`. Assert `not _may_take_box(front, target, world)` and `front.id in traffic._waiting`. Remove the blocker (`traffic._agents.remove`); assert `_may_take_box` is now True.
  - `tests/test_right_of_way.py::test_a_car_waits_at_a_green_while_its_exit_is_full`: `EAST` with a signal control point at the box (use `_world` with a green `SignalState`), a blocker on `EAST` at s = 80 + 4.6 + 3 held with `target_speed_mps = 0`, a car spawned at s = 40, 10 m/s. Run 8 s. Assert the car's front (`s + length/2`) stays `<=` the line's s + 0.5, and it is at rest.
  - `tests/test_right_of_way.py::test_a_right_turner_is_held_by_a_car_stopped_round_the_corner`: an L route east-then-south through `BOX` with a signal; a blocker stopped on the southbound leg past the box. Assert the turner holds at the line. Same with the blocker straight ahead on an eastbound continuation instead: assert it goes. (Review Focus 2.)
- [ ] **Step 2: Run, confirm they fail.**
- [ ] **Step 3: Implement.**
  - `_may_take_box`: final `return True` becomes `return self._exit_has_room(agent, target, world)`. The waiting entry is not popped, so the place in the order is kept.
  - `_obey` signal branch: `must_stop = _signal_says_stop(state, gap, speed) or (_phase(state) == "green" and agent.size.length / 2 < gap <= speed**2 / (2 * _IDM_COMFORT_DECEL) + _STOP_ZONE_M and not self._exit_has_room(agent, target, world))`. Nose past the line (`gap <= length / 2`) is committed.
- [ ] **Step 4: Run, confirm pass**, then all traffic suites: `uv run pytest -q -m "not slow" tests/test_ambient_traffic.py tests/test_right_of_way.py tests/test_junction_pinning.py tests/test_lane_changes.py`.
- [ ] **Step 5: Measure the tick cost.** Rerun the dense report for `nobhill` seed 1 only and compare step p95 with Task 1's. Expected: within 10%; if not, cache `_exit_has_room` per (agent, tick).
- [ ] **Step 6: Commit** "Traffic: don't enter a junction box without room to leave it (stops and greens)".

### Task 5: Don't block the box, ego side (Fix 2)

**Files:**
- Modify: `plan/behavior.py` `_junction_step` (:631-718), new method `_exit_has_room`
- Test: `tests/test_behavior.py`, `tests/test_hazard_closed_loop.py`

**Interfaces:**
- Consumes: `exit_blocked`, `EXIT_MARGIN_M`.
- Produces: `BehaviorFSM._exit_has_room(self, ego: VehicleState, route: Route, target: ControlPoint, detections: Sequence[Detection]) -> bool`. Window from `s_c = route.project(target.position)` to `s_c + JUNCTION_CLEAR_M * 0.45 + EGO_LENGTH_M + EXIT_MARGIN_M`; others are non-pedestrian detections as `(x, y, speed_mps)`.

- [ ] **Step 1: Write the failing tests** (`tests/test_behavior.py`, fixture `road`, centre (59, 0)):
  - `test_the_ego_holds_its_stop_line_while_the_exit_is_full`: stop sign at s=50, ego at rest at x=47 past its dwell, nobody waiting, a car at rest at (68, 0, heading 0). Assert `STOP` for 3 s; then without the car assert `CREEP`.
  - `test_the_ego_waits_at_a_green_it_is_stopped_at_while_the_exit_is_full`: signal at s=50, green, ego at rest at x=47, same blocker. Assert `STOP`.
  - `test_a_slow_ego_at_a_green_line_stops_for_a_full_exit`: green, ego at x=47.5 rolling 1.5 m/s, same blocker. Assert `APPROACH`.
  - `test_a_rolling_ego_keeps_its_green_latch`: green, ego at x=30 at 10 m/s, same blocker. Assert `CRUISE` (unchanged behaviour, by Jason's scope).
  - `test_a_walker_in_the_exit_lane_does_not_hold_the_ego`: as the first, with the blocker a pedestrian. Assert `CREEP`. (Review Focus 3.)
  - `tests/test_hazard_closed_loop.py::test_the_ego_gets_past_a_stalled_car_just_beyond_a_junction`: stage `stalled_vehicle` with the car 3 m past a stop-sign box on the ego route (grid-loop); run 60 s. Assert the ego's route progress passes the stalled car and no contact. (Review Focus 4; if it fails, skip `hazard=True` detections in `_exit_has_room` and record it.)
- [ ] **Step 2: Run, confirm the first three fail** and the rolling-latch and walker tests pass as guards.
- [ ] **Step 3: Implement** in `_junction_step`:
  - STOP branch (:674-678): release only if `self._may_proceed(...)` and then `self._exit_has_room(...)`. Call `_may_proceed` first so its clocks (`box_clear_since_s`, `stopped_at_s`) keep running and the ego keeps its turn.
  - Before the rolling-through branch (:692): if `target.kind == "signal"`, `0.0 < distance <= STOP_ZONE_M`, `ego.speed_mps < CREEP_MPS` and `not self._exit_has_room(...)`, return the `APPROACH` decision with `self._stop_ceiling(target, distance, ego.speed_mps)`.
- [ ] **Step 4: Run, confirm pass**, then `uv run pytest -q -m "not slow" tests/test_behavior.py tests/test_junctions.py tests/test_hazard_closed_loop.py tests/test_hazard.py tests/test_control.py`.
- [ ] **Step 5: Commit** "Ego: hold the line while the junction exit is full (stops; greens from rest)".

### Task 6: Oncoming movers judged where their path meets the route (Fix 3)

**Files:**
- Modify: `plan/hazard.py` `strip_window` (:209-240), new function `_closest_approach_station`
- Test: `tests/test_hazard.py`

**Interfaces:**
- Produces: `_closest_approach_station(det: Detection, route: Route, ego_heading: float) -> float | None`: for a detection moving at least `MOVING_MPS` whose heading differs from `ego_heading` by more than 120° (`_OPPOSING_COS = -0.5`), sample its straight-line path every 0.25 s over `_CROSSING_HORIZON_S` (4.0 s, 17 samples), project each sample onto `route`, and return the arc length of the sample with the smallest `|lateral offset|`. Otherwise `None`.
- In `strip_window`, when `_crossing_station` returns `None`, `ds = _closest_approach_station(...)` if not None, else the current `route.project(...)`. `along_off` stays 0. Offset is still measured from the detection's current position against the tangent at `ds`.

- [ ] **Step 1: Write the failing tests** in `tests/test_hazard.py`:
  - `test_an_oncoming_car_going_straight_past_a_right_turn_never_enters_the_strip`: route east along y=0 to x=40, a 10 m-radius right-turn arc sampled every 1 m, then south along x=50. Ego at (20, 0), heading 0, 8 m/s. Oncoming car at (70, 3.5), heading π, 10 m/s. Assert `w is None or conflict_time(w) is None` for `w = strip_window(det, ego, route, route.project((20, 0)))`.
  - `test_an_oncoming_car_swerving_into_the_ego_lane_still_conflicts`: straight route, ego at (0, 0) 10 m/s, car at (40, 3.5) heading `π + 0.15` (toward the ego's lane), 10 m/s. Assert `conflict_time(w) is not None`.
- [ ] **Step 2: Run, confirm the first fails, the second passes** (`uv run pytest -q tests/test_hazard.py -k oncoming`).
- [ ] **Step 3: Implement** with a `# ponytail: straight-line extrapolation; a mover turning across the path is the crossing-station path's job` comment.
- [ ] **Step 4: Run, confirm pass**, then the hazard guards: `uv run pytest -q tests/test_hazard.py tests/test_hazard_reactions.py tests/test_hazard_overrides.py tests/test_hazard_closed_loop.py ../contract`. All assertions unchanged. If a contract frame moves, regenerate per Global Constraints and check the cut-in fixture still has its hazard frame.
- [ ] **Step 5: Commit** "Hazard: judge an oncoming mover where its path comes closest to the route".

### Task 7: Pull-away ramp, backend (Fix 5)

**Files:**
- Modify: `plan/control.py` (the planner class holding `plan()`, :193; the accel at :289-291)
- Test: `tests/test_control.py`

**Interfaces:**
- Consumes: `jerk_limit(target, previous, dt, rate)` from `plan/manual.py:93`.
- Produces: planner fields `_prev_state: BehaviorState` and `_pullaway_left_s: float`. Constants `PULLAWAY_JERK_MPS3 = 6.0`, `PULLAWAY_S = 1.0` in `plan/control.py`.
- Rule: on an FSM transition `STOP -> CREEP` or `CREEP -> CRUISE`, set `_pullaway_left_s = PULLAWAY_S`. While it is above 0 and `reaction.kind == "none"`: `accel = min(accel, jerk_limit(accel, ego.accel_mps2, context.dt, PULLAWAY_JERK_MPS3))`, i.e. only the rise is capped. Count it down by `context.dt`; end it early once the law's accel is not above the capped value.

- [ ] **Step 1: Write the failing tests** in `tests/test_control.py`:
  - `test_pull_away_ramps_the_accel`: `record(make_sim("grid", None, seed=7), 150.0, "g")`. For every index `i` where `state[i-1] == "stop"` and `state[i] == "creep"` (and likewise creep → cruise), assert `max(np.diff(run.accel[i-1:i+60])) <= PULLAWAY_JERK_MPS3 * sim.dt + 1e-6`, and that at least one such transition was found.
  - `test_pull_away_never_delays_a_brake` (Review Focus 5): drive the planner directly with a released FSM (state CREEP set from STOP) and a lead detection that makes the law ask for -3 m/s² on the next tick; assert `result.accel_mps2` equals the unlimited law's value (computed with `_pullaway_left_s = 0`).
- [ ] **Step 2: Run, confirm the first fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the hazard guards:** `uv run pytest -q -m "not slow" tests ../contract`. If hazard tests break as the October slews did, change `PULLAWAY_JERK_MPS3` to 20.0 (`THROTTLE_JERK_MPS3`), rerun, and record the failures and the switch for the write-up.
- [ ] **Step 5: Budgets.** Run `uv run pytest -q tests/test_driving_budgets.py`. Delete any `BASELINE_FAILS` row that now passes. Lower `BUDGET.ego_jerk_max` (`evaluation/driving_metrics.py:62`) only to a measured new maximum plus 10%, with the measurement in its comment.
- [ ] **Step 6: Commit** "Control: ramp the accel at stop->creep and creep->cruise".

### Task 8: Damped body pitch and roll, frontend (Fix 5)

**Files:**
- Modify: `streetlab/src/three/ego.ts:372-375` (`setAttitude`), `streetlab/src/three/Renderer.tsx:578`
- Test: `streetlab/tests/three.test.ts:747-755`

**Interfaces:**
- Produces: `setAttitude(steering: number, accel: number, dt: number): void`. Target pitch and roll are today's clamped values. Each axis follows a critically damped spring, `ω = 18`: `v += (ω²(target − x) − 2ωv)·dt; x += v·dt`, with `dt` clamped to `[0, 1/30]`. The first call after construction snaps to the target.
- `Renderer.tsx:578` passes the frame's seconds since the last frame (the delta already used for the frame).

- [ ] **Step 1: Update and add tests** in `tests/three.test.ts`: the existing case settles by calling `setAttitude(0.4, 2, 1/60)` 120 times before asserting today's values. New `pitch is damped, not set in one frame`: after a snap at accel 0, one call with accel 2 and dt 1/60 moves `mesh.rotation.z` less than 25% of the way to `0.024`.
- [ ] **Step 2: Run, confirm fail:** `cd ../streetlab && npx vitest run tests/three.test.ts`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `npx vitest run && npx tsc --noEmit`, both clean.
- [ ] **Step 5: Commit** "Ego model: damp body pitch and roll".

### Task 9: Dense-traffic regression module

**Files:**
- Create: `tests/test_dense_driving.py` (every test `@pytest.mark.slow`)
- Test: itself

**Interfaces:**
- Consumes: Task 1's `dense_sim`, `longest_standstill`, `aeb_episodes`, `controlled_boxes`, `traffic_box_stall_s`, plus the existing `collisions`.

- [ ] **Step 1: Confirm the 45 s limit.** Read the signal schedule (`sim/loop.py:330-372`, `_phase`) and compute the longest red any grid approach sees. Put it in the module as `LONGEST_RED_S` with a comment, and add `assert LONGEST_RED_S < STANDSTILL_MAX_S` (`STANDSTILL_MAX_S = 45.0`). If it is not under 45, set the limit to the longest red plus 10 s and say so in the write-up.
- [ ] **Step 2: Write the module.** One recording per `(key, seed)` for keys `grid_loop`, `grid_boulevard`, `nobhill` and seeds `1, 7`, 300 s each, cached at module scope. Parametrised tests:
  - `test_the_ego_never_stands_still_longer_than_a_red`: `longest_standstill(run)[0] <= STANDSTILL_MAX_S`.
  - `test_no_emergency_brake_for_a_vehicle`: no `aeb_episodes(run)` entry with `cls != "pedestrian"`. Pedestrian episodes are printed (`-rA` shows them), not asserted.
  - `test_no_contacts`: `collisions(run) == 0`.
  - `test_traffic_never_parks_in_a_controlled_box`: `traffic_box_stall_s(run, controlled_boxes(sim)) <= 5.0`.
- [ ] **Step 3: Run** `uv run pytest -q -m slow tests/test_dense_driving.py -rA` in the background (about 20 min). Expected: all pass. A failure is a real finding: diagnose with `superpowers:systematic-debugging` and fix it in the task that owns the rule, not by loosening the limit.
- [ ] **Step 4: Commit** "Tests: dense-traffic regression run at the app's densities".

### Task 10: Verification, write-up, live lap

**Files:**
- Create: `docs/measurements/2026-11-29-driving-fixes.md`

- [ ] **Step 1: After numbers:** `uv run python ../scripts/dense_driving_report.py --out /private/tmp/claude-501/s/344884432065/scratchpad/dense_after.json`.
- [ ] **Step 2: Full suites on the branch tip:**
  - `cd streetlab-backend && uv run pytest -q tests ../contract` (full, slow included, about 10 min, in the background);
  - `cd streetlab && npx vitest run && npx tsc --noEmit`;
  - `cd streetlab && npm run test:e2e`.
  All green; if e2e shows the known pause-clock flake, rerun once and record it.
- [ ] **Step 3: Write `docs/measurements/2026-11-29-driving-fixes.md`** with the commit and date: the before/after table in the spec's format (per scene and seed: share at rest, longest standstill, AEB episodes by class, contacts, longest box stall), every new constant and its reason, the measured longest red, the pull-away rate actually used, any `BASELINE_FAILS` rows removed, any regenerated fixture and why, and the per-tick cost from Task 4.
- [ ] **Step 4: Live lap.** Start the backend with stdin held open (`tail -f /dev/null | uv run streetlab serve --source osm`) and the dev app via `preview_start`; watch one Nob Hill lap and the "Junction conflicts" preset. Note in the write-up: any standstill at a junction, any AEB banner with nothing in the path, and how the pull-away looks.
- [ ] **Step 5: Commit** the write-up. Then stop: pushing and the PR wait for Jason.
