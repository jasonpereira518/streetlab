# StreetLab driving fixes: design

Date: 2026-11-29. Base: `origin/main` at `3520f48`. Branch: `claude/driving-fixes`.

## Why

After the graphics and layout pass (PR #76), Jason asked for a review of the
driving, the models and the environment, and chose to fix the driving first.
A viewer of the demo sees these faults first. A car standing still at a stop
sign for two minutes, or an emergency-braking banner with nothing in front of
the car, reads as "the simulator is broken" no matter how good it looks.

Success: with the traffic and pedestrian settings the app actually ships with,
the ego never stands still at a junction for long, never emergency-brakes
without something in its path, and pulls away without a visible nose snap.
And everything the suite already holds stays green.

## The faults, and what causes them

Measured with the app's defaults: `traffic_density` 12 per lane-km and
`pedestrian_density` 2 per crossing per minute (`src/store/simStore.ts:161-180`,
`server/cli.py:109`). The suite's standard runs (`evaluation/driving_metrics.py`
`make_sim`) leave both at the `Simulation` default of 0, so they only meet the
scenario's own scripted cars. That's why none of this shows up in tests.

Baseline on `3520f48`: 300 s per run, hazard-free, recorded with
`evaluation.driving_metrics.record` (scratch script, not in the repo).

| Scene | Seed | Share of time at rest | Longest standstill | AEB episodes | Contacts |
|---|---|---|---|---|---|
| grid-boulevard | 1 | 78% | 205 s (from 35 s), maneuver `stop` | 1 | 0 |
| grid-boulevard | 7 | 61% | 50 s; also 47 s in `cruise` | 14 (8 in one 0.2 s flicker at 113 s) | 0 |
| grid-loop | 1 | 61% | 95 s (from 45 s), `stop` | 7 (six between 183 and 192 s) | 0 |
| grid-loop | 7 | 55% | 70 s, `stop`/`approach` | 4 | 0 |
| Nob Hill | 1 | 12% | 15 s | 0 | 0 |
| Nob Hill | 7 | 13% | 16 s | 1 (3.1 s at 193 s) | 0 |

The grid scenes are where the demo breaks. Nob Hill's ambient traffic is
capped (`sim/agents.py:556`) and barely meets the ego. The script did not
record which detection each AEB episode was for. The first task of the plan
re-runs it with the reaction source logged, so that each episode can be put
down to fault 3, a real walker, or something else.

1. **Stop-sign deadlock.** Both sides keep a "first to stop goes first" clock
   per all-way stop. Traffic (`sim/agents.py:1601-1625`) leaves a traffic car
   queued behind it on its own approach out of its rivals, but always adds the
   ego (`ego_since`), wherever the ego is. If the ego comes to rest in the
   queue, within `WAIT_MAX_M` (22 m) of the centre, before the car ahead has
   come to rest at the line, that car waits for the ego, and the ego is
   physically behind it. Neither moves until something leaves. The ego's clock
   (`plan/behavior.py:723-773` `_track_waiters`/`_my_turn`) has the mirror
   gap: it never leaves out a vehicle queued behind the ego.
2. **No "don't block the box" rule.** A car released at a stop or a green
   enters the junction even when its exit lane is full, stops inside, and
   blocks the cross street. It's the same jam in a second form, and it spreads
   to the next junction.
3. **False emergency braking for an oncoming car as the ego turns right.**
   `strip_window` (`plan/hazard.py:226-275`) leaves aligned and opposing movers
   out of the crossing-station path (`_crossing_station`, `:192`) and projects
   them to the nearest point of the route. On a route that turns right, the
   nearest point to an oncoming car beyond the junction is on the curve, where
   the route's tangent is turned 45-90 degrees. In that frame, a car driving
   straight past looks like it's moving sideways into the strip, so `t_in` is
   small and AEB fires.
4. **Pedestrians treated as junction traffic.** `_intersection_clear`
   (`plan/behavior.py:1029`) and `_track_waiters` count any detection,
   pedestrians included (`_crossing_due` already skips them). A person waiting
   on the corner, at rest and facing the junction, becomes an all-way-stop
   rival who "stopped first", and a person walking along the pavement near
   the centre reads as cross traffic in the box. A pedestrian actually stepping
   into the car's path is the hazard layer's job (`strip_window`), and it
   already does it.
5. **Pedal snap at pull-away.** The speed law is proportional with no slew
   (`plan/control.py:289-291`). At `stop -> creep` the accel goes from about
   -0.1 to +2.1 m/s^2 in one tick, and at `creep -> cruise` it jumps again
   (measured 2026-10-19, `docs/measurements/2026-10-19-ego-jerk.md`). The
   renderer then pitches the body by `accel * 0.012` with no damping
   (`src/three/ego.ts:372-374`), so the nose snaps up on the same tick.

## Goals

- No junction deadlock between the ego and traffic, in either direction.
- No car, ego or traffic, enters a junction box without room to leave it.
- No AEB for an oncoming car that never enters the ego's path.
- Pedestrians never hold the ego at a junction unless they are in, or about to
  enter, its path.
- A smooth pull-away: no single-tick accel jump at `stop -> creep` or
  `creep -> cruise`, and no instant nose snap on screen.
- A regression run at the app's real densities that fails on any of the above.

## Non-goals

- A shared junction manager or reservation system. Considered and declined
  (Approaches).
- Smoothing acceleration in general. Three slews were tried in October; each
  broke 9-23 tests because Cycle 6's hazard model is built on the unsmoothed
  law (memory note "StreetLab driving realism", 2026-10-19). Only the two
  pull-away transitions change.
- Traffic brake lights and turn signals. They need new wire fields and a
  `PROTOCOL_VERSION` bump, so they belong to the models pass.
- Pop-in at the 40 m spawn edge, walkers never yielding, the yellow-onset stops
  at 2.74-2.98 m/s^2 (already listed as strict xfails), the bus using the car
  fillet, ambient cyclists. Listed for later, not in this piece.

## Anti-goals

- Weakening AEB to hide a false trigger: no debounce, no delay, no higher TTC
  threshold. Every real-hazard test that fires today must still fire on the
  same tick.
- A "stuck too long, just go" timer as the fix for the deadlock. A timer
  already exists (`BOX_TIMEOUT_S`) for genuine four-way ties. The deadlock is a
  wrong rival, and the fix removes the wrong rival.
- Changing the wire. None of these fixes needs a protocol bump.

## Constraints

- Python 3.11, `uv`. `filterwarnings = ["error"]`: a new warning fails the suite.
- The ego's rules and traffic's rules are mirrors that share constants
  (`sim/agents.py:25` imports `WAIT_MAX_M`, `STOP_TIE_S`, ...). A fix on one
  side gets its twin on the other, or the clocks drift apart again; that is
  how the earlier "two clocks" bug in `_note_waiting` happened.
- The hazard tests are the guard on AEB: `test_the_ego_never_touches_a_hazard`,
  the `stops_within_the_modelled_distance` family, the contract cut-in fixture.
  Their assertions must stay green and unchanged.
- *My call:* contract fixtures may be regenerated
  (`uv run pytest ../contract --update-fixtures`) when a behaviour change moves
  the `grid-merge` frames. That is not a wire change, so there is no protocol
  bump. The regenerated cut-in fixture must still contain its hazard frame, and
  the diff is reviewed as behaviour, not waved through.
- The budget tests' `BASELINE_FAILS` are strict xfails. A fix that happens to
  close one must delete its row.
- Full suite before merge (~10 min). PRs run `-m "not slow"`.

## Approaches

1. **Targeted fixes, each proven by a failing test first (chosen by Jason).**
   One change per fault, at the root cause, with its twin on the other side
   where there is one. Plus a dense-traffic regression run. This keeps every
   rule that has been tuned over a dozen PRs, and the change stays small enough
   to review.
2. **A shared junction manager.** One arbiter that hands out turns at every
   junction to the ego and to traffic. This removes the whole class of
   rival-clock bugs, but it rewrites code tuned over many PRs, and much of the
   test suite would change. Declined for now. Worth revisiting if a third
   rival-clock bug shows up after this.
3. **Symptom patches.** A stuck-timer and an AEB debounce. These are the
   cheapest, but they hide the bugs and weaken the braking the demo shows.
   Declined (Anti-goals).

## The design

### 1. Queue check on both sides

A vehicle queued behind another on the same approach can't go first, so it
isn't a rival.

- **Traffic side** (`sim/agents.py` `_may_take_box`): add the ego to `rivals` only
  if it is not queued behind `agent` on `agent`'s approach. The ego is not on a
  traffic route, so route identity doesn't work. Use geometry instead: the ego
  is behind `agent` (negative along `agent`'s heading), within `WAIT_MAX_M` of
  it, roughly the same heading (cos > 0.9), and laterally within a lane width
  (`|cross| < 2.0 m`).
- **Ego side** (`plan/behavior.py` `_track_waiters`): don't note a detection
  that is behind the ego on the ego's approach, by the same test with the ego
  as the reference.
- The test for "same approach" lives once, as a helper both import, so the two
  sides can't drift.

### 2. Don't block the box

**Scope (Jason, 2026-12-04: "Stops and greens"):** every all-way stop and
every signal showing green. Two-way stops, yield lines and uncontrolled
junctions (traffic's `_right_of_way`) are out of scope. Most of those are on
Nob Hill, where the dense runs show no jam.

- **Room beyond:** a car may enter only if its exit path has room. That means
  no vehicle at rest, or slower than `MOVING_MPS`, within the car's own length
  plus a 2 m margin past the box edge.
- **All-way stops:**
  - Traffic checks room in `_may_take_box`.
  - The ego checks it at the APPROACH -> CREEP release
    (`plan/behavior.py:662-678`).
  - Without room, the car holds at its line and keeps its place in the
    first-come order. It holds rather than dropping out, so it doesn't lose
    its turn.
- **Greens:**
  - Traffic: `_signal_says_stop` is stateless, so a car approaching a green
    treats a full exit as a stop at its line, re-checked every tick. Once its
    nose is past the line it is committed and goes on.
  - Ego: the check applies only when the ego is at rest or below `CREEP_MPS`
    at the line, such as following a slow lead in. Then a full exit holds it at
    the line. An ego already rolling through at speed keeps today's
    `_committed`/`honoured` latching and yellow logic untouched. Those were
    tuned in earlier PRs, and stopping a moving car short of a green is its
    own risk.
- **How each side reads room:** the ego from its detections along its route
  past the box; traffic from the agents on its route past the box.

### 3. Oncoming movers judged where their path meets the route

- In `strip_window`, a mover that `_crossing_station` leaves out as
  opposing-direction (relative heading > 120 degrees to the ego) gets its
  offset and lateral speed from the route tangent at the point its
  straight-line path comes closest to the route over `_CROSSING_HORIZON_S`.
  The tangent at its current nearest point is no longer used.
- A car driving straight on the far side of a right turn then shows its true
  lateral speed, near zero, and never enters the strip.
- Same-direction movers (the lead car, cars on the same curve) are unchanged,
  so following, the measured 27-false-AEB case in `grid-merge` and the
  red-light-runner case keep working.
- `ponytail:` this is still a straight-line extrapolation of the mover. A mover
  that is itself turning across the ego's path is still caught by the
  crossing-station path, not here.

### 4. Pedestrians out of the junction checks

- `_intersection_clear` and `_track_waiters` skip `d.cls == "pedestrian"`, as
  `_crossing_due` already does.
- Pedestrians crossing in front of the car stay covered by the hazard layer.
- Check by test that the crosswalk stop still happens: a walker on the
  crosswalk in the ego's path at a junction still stops the ego.

### 5. Pull-away smoothing

- **Backend:** at the `stop -> creep` and `creep -> cruise` transitions only,
  limit the rise in commanded accel with the existing `jerk_limit`
  (`sim/loop.py:68`) until accel reaches the law's value. Deceleration,
  reactions and AEB are never limited.
- *My call:* the rate is `MAX_JERK_MPS3` (6 m/s^3, the hand-over ramp), which
  makes a real ramp of about 0.35 s. That is not `THROTTLE_JERK_MPS3` (20,
  the manual pedal), which only removes the single-tick jump.
- If 6 breaks the hazard tests the way the October slews did, fall back to 20,
  leave the visible smoothing to the frontend spring, and record why.
- `BUDGET.ego_jerk_max` is lowered only to a value that is then measured.
- **Frontend:** in `EgoModel.setAttitude`, run the pitch and roll through a
  critically damped spring (about 0.25 s settle) instead of setting them
  straight from accel and steering. It's display only and changes nothing in
  the sim.

### 6. Dense-traffic regression run

- A new `-m slow` test module records `grid-loop`, `grid-boulevard` and Nob
  Hill at the app's defaults (traffic 12, pedestrians 2), 300 s each, two
  seeds.
- It asserts:
  - no ego standstill longer than 45 s. *My call:* 45 s is longer than any
    red the grid's signals give. The builder confirms it against the signal
    timing and records the real longest red next to it.
  - zero AEB episodes whose source is a vehicle. *My call:* walkers don't
    yield (a non-goal), so a walker stepping into the path can rightly fire
    AEB. Pedestrian-sourced episodes are counted and reported, not asserted,
    until walker yielding is its own piece of work.
  - zero contacts;
  - traffic never at rest for more than 5 s inside the box of an all-way stop
    or a signalised junction (the junctions the box rule covers).
- A `-m "not slow"` test per fix reproduces the fault in a small staged scene
  (two or three cars), so PR CI catches a regression without the 300 s runs.

## Left to the builder

- Exact thresholds: the "same approach" cone, the box-exit margin, the spring
  constant, the 1 s pull-away window. Pick from measurement; write each down
  with its reason.
- Whether the "room beyond" check for traffic reuses `_lane_end` / the IDM
  leader lookup or needs its own scan.
- How the per-fix staged scenes are built (likely `sim/presets.py` stagings or
  direct `TrafficModel` setup, as `test_right_of_way` does).

## Verification

- Every fix lands with its failing test first.
- Before merging, on the branch tip:
  - `uv run pytest -q tests ../contract` (full, including slow);
  - `npx vitest run && npx tsc --noEmit`;
  - `npm run test:e2e`;
  - a before/after write-up of the dense runs in
    `docs/measurements/2026-11-29-driving-fixes.md`.
- One look at a live app lap on Nob Hill and the "Junction conflicts" preset
  after the fixes, since a live lap has never been watched (memory, 2026-10-19).
