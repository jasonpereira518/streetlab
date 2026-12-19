# StreetLab demo

A simulation and portfolio project. Nothing here is a real-world safety or
self-driving claim — it's a driving-simulator UI talking to a deterministic
Python simulator over a validated WebSocket contract.

## What this walks through

Launch it, load a scenario, and inject a hazard — watch the planner react.
This is what's actually built today: Cycle 1's synthetic 3×3 grid,
ground-truth perception and centerline tracker; Cycle 2's real OpenStreetMap
data — either behind `--source osm` at startup or typed into the running app's
address box; Cycle 3's junction compliance, lane changes, reactive
IDM/MOBIL traffic and five distinct hazard scenarios; and Cycle 4's real ONNX
detector, which runs and is measured honestly — including the result that it
can't drive the car yet. See the [roadmap](docs/ARCHITECTURE.md#roadmap) for
what's deliberately not built yet.

Two ways to run it — pick one:

## Option A: the packaged app (fastest)

```bash
bash scripts/build_app.sh
open streetlab/src-tauri/target/release/bundle/macos/StreetLab.app
```

That's it — no arguments, no second terminal. The app spawns its own Python
sidecar as a subprocess, connects to it over an ephemeral port, and renders a
live scene. Quitting the app (⌘Q, or force-quitting it) leaves no orphaned
sidecar process behind — verified by launching, quitting normally, and
separately `kill -9`-ing the app itself, confirming the sidecar exits either
way.

The packaged app starts on **real OpenStreetMap geometry**, not the synthetic
grid: it passes `--source osm` to its own sidecar, and the opening Nob Hill
scene is served from the extract bundled inside the `.app`, so it renders with
**no network at all**. The address box is live here too — that one does need
network, since an address nobody has typed before has to be geocoded and
fetched.

Requires a Rust toolchain (`rustup`) and Python 3.11 + [`uv`](https://docs.astral.sh/uv/)
to build; nothing extra to run the built `.app` afterward.

## Option B: two plain processes (for development)

Useful when iterating on either side with hot reload.

**Start the backend:**

```bash
cd streetlab-backend
uv run streetlab serve
```

You'll see:

```
StreetLab serving grid-loop on ws://127.0.0.1:8765 (sim 60 Hz, tick 60 Hz)
Point the frontend at:  ?backend=ws://127.0.0.1:8765
```

(This human-readable banner goes to stderr. Stdout carries exactly one line,
`STREETLAB_READY {...}`, for a parent process to parse — see the backend
design doc if you're curious why.)

**Start the frontend**, in a second terminal:

```bash
cd streetlab
npm run dev
```

Open `http://localhost:1420`. With no arguments on either side, the frontend
already defaults to `ws://127.0.0.1:8765` — the backend CLI's own default
port — so **no query parameter is needed** for this to just work. The top
toolbar's connection chip shows `ws://127.0.0.1:8765` once connected.

(To force the offline in-process mock instead — no backend required —
open `http://localhost:1420/?mock=1`.)

## Watch it drive itself

The left sidebar lists the backend's scenario catalog (`Nob Hill Loop`,
`California Arterial`, `Signal Ladder`, `Hyde Street Merge`, `Outer Circuit`).
Load one. The centre viewport shows the car keeping its lane under the
centerline planner, with a blue plan ribbon ahead of it; the six telemetry
cards along the bottom (speed, lane position, radar, vehicle status,
trajectory, steering) update live from the real simulation, not the mock.

## Take the wheel

The toolbar's **Manual · Cruise · Assist · FSD** switch says who is driving.
Click into the viewport and drive with **W/S** or the arrow keys (throttle,
brake) and **A/D** (steer). Touching the controls hands over the way a
driver-assist car does: steering under Assist or FSD drops to Cruise (speed
held, you steer), braking drops to Manual, and the throttle speeds you up
without taking the wheel. **F**, **L** and **C** engage FSD, Assist and Cruise,
and **[ / ]** move the set speed by 5 mph. A full brake in Manual stops much harder than FSD's comfort braking, and holding **S** at a standstill shifts into reverse (W brakes; hold W at a stop to go back to Drive). Drive into a building or another car and you stop dead against it (reverse to back out); drive onto the pavement and the car is dragged down to a crawl. Both show a notice over the road. FSD and Assist never leave the road, so none of this applies to them. Under Assist or FSD, **Q / E** signal left / right: the car changes lane when it is legal and safe and holds the new lane (signal back to return); a refusal says why. A gamepad works too: left stick steers, RT / LT are throttle and brake, Y / X / B are FSD / Assist / Cruise, the d-pad moves the set speed and LB / RB signal. Assist and FSD pick up from wherever
the car is, blending the steering and acceleration back in rather than
snapping. They grey out while the car is more than 3 m or 45° off its route.
Only time under Assist or FSD counts toward a run's scorecard. A hint line over the road always shows what the keys do in the current mode, and **On-screen controls** adds gas, brake and steering buttons (on by default on a touch screen). Press **?** for
the full key list.

## Make room for the road

Each panel folds away from the handle on its edge, and the toolbar's **Focus
view** button (or **.**) folds all three at once so the road fills the window.
The app remembers what you folded. Below about 1100 px wide (a tablet) the side
panels become drawers over the road instead: one open at a time, closed by
tapping the dimmed road or pressing Escape, and the telemetry cards scroll
sideways. A phone gets a notice first, with **Continue anyway**.

Set **Lighting** to night in the Params tab to see the lamps glow: the
traffic lights and the car's own head, tail and brake lights are the only things
that bloom.

## Active safety while you drive

StreetLab imitates the active-safety features Tesla documents for its cars
(owner's manuals, 2024-2026 release notes). It is a simulator: none of this is
a safety system, and the thresholds Tesla does not publish are sim guesses
(`docs/measurements/2026-10-25-active-safety.md` lists them). Settings live in
**Parameters → Active safety**.

- **Warnings with a chime**, in any mode: Forward Collision Warning (Off, Late,
  Medium, Early), a speed-limit warning that enlarges the limit sign (Display or
  Chime, relative to the limit or a fixed speed), "Stop ahead" when you are
  closing on a red light or stop sign too fast in Manual or Cruise, an optional
  green-light chime, lane departure (Manual and Cruise, over a marked line with
  no indicator), and a blind-spot light that blinks when you signal toward a
  moving car beside you. The first key or click unlocks sound.
- **Emergency braking in Manual.** Drive at a stopped car and, at the last
  moment, the car brakes as hard as you could. Swerving or switching it off
  (**Emergency braking: Off**, back on with the next preset) stands it down.
  Below 10 mph with something within 3 m, the accelerator does nothing.
- **Lane Departure Avoidance.** Set it to Assist and, with your hands off the
  keys, a drift over the line is steered back. Even on Warning, drifting toward
  a moving car beside you, or across a yellow line with oncoming traffic, is
  steered back (Tesla's Emergency Lane Departure Avoidance).
- **Q / E** are the indicator in Manual and Cruise (press again to cancel); they
  silence the lane-departure warning that way and blink the blind-spot light.
- **Hazard lights** come on by themselves after an emergency or hard stop, after
  a collision, and when the car stops for an emergency vehicle; the
  accelerator turns them off. Above 50 km/h hard braking strobes the brake
  lights.
- **Driver attention** (off by default, so FSD can be watched hands-off): under
  Assist or FSD with no key, click or pad input, a prompt, then a flashing
  banner and chimes, then a strike: FSD drops to Assist, the car slows to a stop
  with its hazards on, and Assist and FSD stay unavailable until you reset.
  **On, quick** uses 8 / 12 / 16 s instead of 30 / 40 / 50 s.
- **Automatic Collision Evasion** (off by default, as Tesla's is opt-in): in
  Manual, about to hit a vehicle, the car hands itself to FSD, which steers round
  where it legally can and brakes where it cannot; the accelerator is muted for
  a few seconds.

All of the Manual interventions measure the car against its route, so they go
quiet once you are more than 3 m or 45° off it, the same rule that greys out
Assist and FSD.

## Run a walkthrough preset

Above the scenario catalog, the left sidebar's **Walkthrough** list holds
curated example runs: a scene, a seed, a perception mode and a hazard
timeline. Press **Run** on a card. The right panel switches to its **Run**
tab, and a scorecard lands when the run ends. **Replay** reruns the same
seed, so you can compare the two columns. What each preset is for, what a
good scorecard looks like, and the honest limits (per-tab hosted worlds with
a session cap, assumed noisy-truth parameters, a detector with no vehicle true positives)
are in [`docs/walkthrough.md`](docs/walkthrough.md).

## Load any address, or drive a trip

The left sidebar has two boxes, **Start address** and **Destination (optional)**,
and a **Go** button. Both boxes suggest as you type (after three characters, five
suggestions); Enter in either box also submits. Option A's packaged app already
runs on real map data, so this works there with no extra flags. Under Option B it
only does anything useful when you started the backend with real map data
yourself:

```bash
cd streetlab-backend
uv run streetlab serve --source osm
```

(`--source osm` swaps the synthetic 3×3 grid for real OpenStreetMap street
layouts and building footprints — see the root [`README.md`](README.md).
Option B's plain `uv run streetlab serve` above, with no `--source`, still
serves the synthetic grid; typing an address against it acks immediately
with "does not support load_location" instead of building anything, and the
box re-enables itself so you can carry on. That recovery is deliberate: the
rejection arrives in the ack alone, with no `location_failed` event and no
new scene, and those were the only two things that used to clear the pending
state — so the search box *and* every scenario play button stayed disabled
until you reloaded.)

**Start only** drives a loop near that address, found for you. **Start and
destination** drives a trip: the car routes from one to the other, once, and
stops. The route respects one-way streets (including roundabouts), leaves out
private-access ways, and avoids driveways and parking aisles unless it has to use
one. While the trip runs the toolbar shows the distance remaining and an ETA;
on arrival the maneuver label reads **Arrived** and the sidebar says
`Arrived at destination.` Two addresses at the same intersection, a destination
more than 8 km (straight-line) away, or two points the map data doesn't connect
are refused with a plain sentence rather than a half-built scene.

Picking a suggestion sends its coordinates along with the text, so the address
you picked is the address that gets built. Typing without picking works too: the
backend geocodes the text instead. Suggestions come from Photon (Nominatim's
usage policy forbids client-side as-you-type use); a submitted address is
geocoded by Nominatim at no more than one request per second, and the answer is cached on disk.

The sidebar shows `Building <query>…` with a progress bar and the current stage
the instant you press Go — before anything has actually been fetched — and
disables itself, along with the scenario list, until the build finishes or fails.
The new scene arrives a few seconds later, unannounced, over the same mechanism a
scenario swap uses, not as a direct reply to the command; the sidebar's location
heading and the `© OpenStreetMap contributors` attribution update together with
it. A bad address — one that can't be geocoded, or one with no drivable roads in
range — surfaces as a `location_failed` entry in the right panel's **Events** tab
instead of leaving the box stuck disabled forever. (`e2e/location.spec.ts` proves
both paths against a real backend subprocess: a real address loading and driving,
and a bad one surfacing that event and re-enabling the box.)

**Offline.** The first load of a brand-new address needs network: a geocode call,
then an Overpass fetch for that neighbourhood's streets and buildings, typically a
few seconds and occasionally longer if Overpass is under load. If Overpass
answers with a truncated or error body it is rejected and never cached, and a
busy server's `Retry-After` is honoured before falling back to a mirror. Once an
address has been built, the map extract and the address's coordinates are cached on
disk, whether you typed it or picked it from the suggestions, so loading the same
text again — this session or a later one — needs no network. (Picking it from the
dropdown again does, because the dropdown itself is a live lookup.) The app's one
bundled location, Nob Hill, ships its own extract and never touches the network
at all, even on a completely fresh install.

**Size limits.** A loop looks within 500 m of the address and widens the search
up to 5 km if it finds no drivable road; a trip fetches a box around both
addresses. Either way the scene keeps the 5,000 buildings and 2,000 trees nearest
the route and says so in the Events tab when it trims.

## Inject a hazard

Open the right panel's **Params** tab and, in the **Inject hazard** menu,
click **Cut-in**.
A neighbouring vehicle slides into the ego's lane 1.5 seconds of travel ahead
at half the ego's speed, and the ack log shows `injected cut_in: veh_NN
cutting in N m ahead`. Watch the TTC readout in the toolbar drop and the
planner respond. At cruising speed the orange hazard overlay renders around
the flagged vehicle in the 3D view and the ordinary following law slows the
car; below ~4 m/s the cut-in lands too close for that, so the planner
emergency-brakes before the car reaches the lane — closing speed collapses, TTC
never flags it, and you see the `Emergency braking` label and the trajectory
graph's threat curve instead of the overlay.

The menu offers every scenario in `streetlab-backend/sim/events.py`, grouped
Ahead, Crossing and Behind. A hazard the scene cannot host right now acks
false and says why — no signal ahead, a one-way street, no lane beside the
ego for a cut-in to come from, buildings that would hide a red-light runner
until it is on top of the ego:

| `kind` | What it stages |
|---|---|
| `cut_in` | A neighbour merges into the ego's lane from a lane beside it that exists and may be crossed, close and slower |
| `sudden_brake` | The vehicle leading the ego's lane stops dead for 8 s (a lead is staged, at least the ego's stopping distance ahead, when none is within 60 m) |
| `jaywalker` | A pedestrian crosses the ego's path (up to 60 m ahead, and before the next signal or stop sign), timed to reach the lane as the ego does, then leaves |
| `obstacle` | Something stationary and unclassifiable sits in the lane 40 m ahead |
| `emergency_vehicle` | The nearest vehicle behind runs lights and siren, wanting 1.6× the limit, and queues behind the ego |
| `stalled_vehicle` | A broken-down car sits in the ego's lane 40 m ahead until it is towed |
| `cyclist_drift` | A cyclist 25 m ahead drifts slowly in from the kerb |
| `tailgater` | A car pulls up close behind the ego and holds that gap for up to 30 s (it keeps its own target speed, so a fast ego can leave it behind sooner) |
| `oncoming_drift` | An oncoming car drifts 0.6 m over the centre line as it reaches the ego |
| `red_light_runner` | A car runs the red across the ego's green, timed to arrive when the ego does; only staged when the ego is far enough from the signal to stop and could see the car coming |

An unknown `kind` acks false rather than raising, so a newer client cannot
break an older backend.

### What the car does about each one

Cycle 6 Phase 2 added a threat layer (`plan/hazard.py`) that can only *lower*
the car's speed ceiling. It brakes at the cap for anything it cannot stop for
gently (`Emergency braking`) and yields to something about to step or drive
into its path (`Yield`). The plan ribbon, target speed and trajectory graph all
show it.

| `kind` | The ego |
|---|---|
| `cut_in` | Follows the car down at speed; emergency-brakes if it lands too close (see above) |
| `sudden_brake` | Follows the lead down smoothly; emergency-brakes only if it cannot stop gently |
| `jaywalker` | Yields as the pedestrian steps out; emergency-brakes if it is too late; does nothing for one standing still at the kerb |
| `cyclist_drift` | Brakes or yields as the cyclist drifts into the lane; passes where it can |
| `red_light_runner` | Emergency-brakes if it is moving; a car already stopped at the red has nothing to do |
| `obstacle`, `stalled_vehicle` | Changes lane around it where that is legal; emergency-brakes if it cannot; otherwise stops short and waits |
| `oncoming_drift` | Emergency-brakes or yields as it crosses the line (measured on every scene); the nudge to the right is Cycle 6 Phase 3 |
| `emergency_vehicle` | Slows to a stop in its lane at comfort braking (`Pulling over`), hazards on, and drives on once it has passed or after 60 s; no move to the kerb, so on a one-lane street it waits behind. Only ground-truth perception sees its lights |
| `tailgater` | **No reaction yet** — Cycle 6 Phase 3 |

Measured on `grid-loop`, `grid-loop` at 0.45x traffic speed and Nob Hill across
five seeds each (`docs/measurements/2026-10-09-hazard-reactions.md`), the ego
reacted to and cleared `sudden_brake`, `jaywalker`, `obstacle`, `stalled_vehicle`,
`cyclist_drift` and `oncoming_drift` on every scene, and `cut_in` and
`red_light_runner` on the scenes that can host them. It still ends in contact
with a car beside it that the driving feed cannot see (`cut_in` and
`tailgater` on `grid-loop`) and with an emergency vehicle that swings past it.
That is a measurement of these runs, not a safety claim.

## See it survive a dropped connection

With Option B running, kill the backend process (Ctrl-C in its terminal)
while the frontend is still open. The toolbar's connection chip goes to
`reconnecting`; after a couple of failed attempts a "Can't reach the simulator"
card appears with a Retry button (it keeps retrying on its own and disappears
when the backend returns). The 3D view and telemetry cards keep rendering
their last known state rather than crashing, and restarting `uv run streetlab serve`
gets you a fresh scene automatically — no page reload needed.
(`e2e/faultInjection.spec.ts` proves this programmatically against a real
backend subprocess, not just a mocked socket.)

## Run the hosted build locally

The web build talks to whatever `VITE_BACKEND_WS_URL` named when it was built
(see `streetlab/.env.example`); `?backend=ws://host:port` in the page URL overrides it
without rebuilding. To rehearse the hosted setup on your machine:

```bash
docker build -t streetlab-sim streetlab-backend
docker run --rm -p 8080:8080 streetlab-sim                 # per-connection sessions, cap 2
uv run --project streetlab-backend python scripts/smoke_hosted.py --url ws://127.0.0.1:8080
cd streetlab && npm run dev                                # then open /?backend=ws://127.0.0.1:8080
```

Open two tabs: each has its own world (pausing in one does nothing to the other). A
third tab shows "The simulator is busy" with a Retry button; a dead or refusing
backend shows its own distinct message instead of an empty viewport.

## Check the performance overlay

Click the activity-icon button in the toolbar. It shows live FPS, the
observed `StateUpdate` tick rate, p95 wire frame size, and — polled from the
backend's `/health` endpoint at 1 Hz — the backend's own sim-step time
(p50/p95) and resident memory. All six numbers come from the real running
processes, not fixture data.

## See the ML detector — and what it doesn't see

Cycle 4 added a real RT-DETR ONNX detector running on rendered camera
frames. It's worth seeing run, and worth seeing what it actually finds,
which is nothing — a genuine result, not a placeholder.

```bash
cd streetlab-backend
uv run streetlab serve --perception ml
```

(Option A's packaged app always runs ground-truth only, so this needs
Option B.) Start the frontend as above and load a scenario. `--perception ml`
does not change who drives — ground truth still does — it starts the
detector pipeline running *alongside* it, in shadow: both sources answer the
same question every frame, so the numbers below are live from the first
scenario load, not from the moment you switch anything.

Open the right panel's **Params** tab and find the **Perception** field
at the bottom. `frames` and `detector` (ms) tick up in real time — the
pipeline is genuinely decoding JPEGs and running the model at ~10 Hz. Watch
`precision`, `recall`, and `mean position error` instead: in every frame
measured they read `0.00` or `—`. That's not a UI bug — it's the detector
scoring zero matched vehicles against exact ground truth, frame after frame.

Now look at the 3D view. The right panel's **Layers** tab has a
**Detections** toggle (on by default) that gates three things together: the
solid traffic meshes, the hazard overlay, and the shadow source's purple
wireframe outlines (`detections_shadow` — whichever source is *not*
currently driving, drawn unfilled so the two readings stay visually
distinct). Ground truth is still driving right now, so traffic renders
solid and normal. In every frame measured, not one of those solid vehicles
gets a purple outline: that absence is the visual read on the gap the
panel's numbers report — the detector isn't drawing boxes around the wrong
things, it's drawing none around cars at all, because its highest-confidence
guesses per frame land on unmapped COCO classes (umbrella, vase, stop sign —
a class StreetLab genuinely has; see
`docs/measurements/2026-08-20-detector-comparison.md` for the full
diagnosis).

Switch driving to it from the toolbar: click the eye-icon **Perception**
menu and select **ML** (it carries an **Experimental** badge, both on the
trigger and in the menu — that label is earned, not decorative). Ground
truth and the ML source trade places, and the traffic on screen changes
with them: the solid meshes and the hazard overlay are drawn from the wire's
`detections` field, the one the *driving* source publishes — and with ML
now driving and detecting nothing, that field is empty. **The road empties
out.** All that's left are the purple ground-truth outlines, still drawn in
shadow, now marking cars the car itself can no longer see. That's the
strongest single piece of visual evidence in this demo, and it's an honest
one: it isn't a rendering glitch, it's exactly what zero detections looks
like once something is actually driving on them. Switch back to
**Ground truth** before continuing the demo. This is why Cycle 4's roadmap
entry reads "Built" and not "working": the pipeline is real end to end, and
it was measured honestly enough to say plainly that it can't drive the car
yet.

## What this demo does not show

- Turn restrictions, streaming map tiles, or OSM-driven signal phase timing
  — a loaded address builds one extract up front (a loop near it, or a box
  around a trip's two ends), routing ignores turn restrictions, and every
  intersection uses the same fixed-timing signal controller as the synthetic
  grid regardless of what the real signals actually do.
- A perception model that works (Cycle 5) — Cycle 4's detector is real and
  runs real inference (see above), but it's COCO-pretrained and untuned for
  this renderer's geometry, and it detects zero vehicles here. That
  zero-detections result survives every configuration Cycle 5 Phase 2
  tested; the *causal* half of the sentence is what narrowed. The shipped
  weights are **int8-quantized**, and unquantized fp32 weights of the same
  architecture more than double the peak car score on a 60-frame benchmark
  — so "untuned for this geometry" was, for two cycles, measured only on
  quantized weights nobody had compared against. Fine-tuning on
  sim-generated data is Cycle 5's job, not this one's.
- Code signing or notarization — the built `.app` is unsigned, fine for local
  use but not for distributing to another machine.
