# WebGPU efficiency pass: equivalence and frame times

**Date:** 2026-12-04. **Before:** `6553f45` (PR #76 head). **After:** the commit that adds this file.
Raw numbers: `2026-12-04-webgpu-efficiency.json`.

The rule for this pass was:
- nothing the simulator computes or the detector sees may change;
- on slow machines, only the user's view may get cheaper.

Equivalence is therefore the first result, and frame times the second.

## Method

- **Machine:** Apple M4 Pro. Headless Google Chrome with WebGPU (apple metal-3).
- **Builds:** each tree ran its own production build and its own copy of `streetlab/scripts/capture_frametimes.mjs`.
- **Order:** before and after captures were interleaved.
- **GPU and CPU time:** `--gpu-time` loads the app with `?gputime=1`. That gives per-frame GPU ms from timestamp
  queries (all passes) and the CPU ms of the render loop body.
- **Load:**
  - 4.5 at the start, 11 at the end.
  - Up to 141 during the `--ml` captures. That load is mostly the measured workload: the onnxruntime backend uses
    about 4 cores, plus Chrome's GPU and renderer processes.
  - Other sessions were also running on the machine.

### Equivalence (`--equiv` / `--compare`)

1. The app is loaded with `?quality=high` and the WebSocket is routed. The plan-path layer is hidden.
2. The sim is paused, reset and stepped 300 ticks.
3. It shoots chase, cockpit and night poses after a 6 s settle each, 1440 × 900 at DPR 1, with `--ml` so the
   detector camera runs.
4. For each pose it keeps:
   - a canvas PNG;
   - the SHA-256 of the last detector JPEG.

Two runs of the same build already differ on the canvas. Same-build max channel difference reached 86/255 (chase),
240 (cockpit) and 140 (night), on 1.1-8.8% of pixels. The cause is shaders animated by the wall clock, such as the
path ribbon and the cockpit screen.

So `--compare A,B --noise A2,B2` masks every pixel that moves between two runs of either build, then diffs what is
left.

## Results

### Detector frames: byte-identical

The detector JPEG SHA-256 was the same on both builds and on every run:
- chase and cockpit: `db830c98…`;
- night: `5a9a619c…`.

That covers two runs per build, the final build, and the after build pinned to the **low** tier (half resolution,
no bloom).

The first after-build failed this check. With `antialias: false`, the renderer's MSAA count was 0. The detector's
tonemap pass runs through three's internal frame-buffer target, which three creates with the renderer's own sample
count, so the detector silently lost its 4×. `detectorCamera.ts` now gives its own pass 4× back.

### Canvas

After the noise mask, chase still differs on 0.59% of pixels, cockpit on 1.3-2.5% and night on 0.05%.

Rendered as images, every one of those pixels lies on one of two things:
- the rim of the animated path ribbon, where two runs per build are too few to catch every animated pixel;
- the stats chip's draw count, which legitimately changed.

No pixel on ground, roads, buildings, cars or sky changed. At the low tier the canvas changes on 20-42% of pixels,
as intended.

### Frame times, Nob Hill (`--ml`)

**Uncapped, DPR 2, 1440 × 900, two runs per side, tier pinned high.**

| segment | fps before | fps after | GPU p50 ms before | GPU p50 ms after |
|---|---|---|---|---|
| chase | 498-628 | 526-558 | 2.54-2.59 | 2.58-2.73 |
| cockpit | 532-614 | 636-638 | 2.17-2.18 | 2.12-2.13 |
| night | 512-544 | 511-605 | 2.58-2.74 | 2.46-2.65 |

Steady-state differences are inside run-to-run noise.

The scene switch is the one clear result:

| switch | before | after |
|---|---|---|
| worst frame | 243 and 492 ms | 113 and 129 ms |
| largest long task | 182 and 421 ms | 113 and 129 ms |

That is Phase 1 at work:
- the precompile now targets the scene pass's real render target (2-attachment, half-float, 4× MSAA), not the
  canvas;
- the world build yields inside the roads loop and between building cells.

**`--profile weak` (2560 × 1440 at DPR 2 = 5120 × 2880, CPU throttled 4×, vsync on), two runs per side.**

- **Steady state:** every segment held 57-60 fps on both builds, with GPU p50 about 7-11 ms and CPU p50 about
  6-9 ms against a 16.7 ms budget. On this GPU even 5120 × 2880 does not miss frames, so the profile cannot show a
  steady-state difference.
- **Scene switch:** worst frames were 850-1367 ms before against 300-1167 ms after. That spread is too wide to
  claim.
- **`auto` tier:** stayed `high` throughout (now recorded per segment), which is correct, since high held the
  frame rate.

GPU p95 on this machine tracks outside GPU load. It moved by 2× between captures of the same build, so only medians
are compared.

### Frame times, mock scene, uncapped

**DPR 2, 1440 × 900, three interleaved runs per side, moving then paused.**

| | GPU p50 ms before | GPU p50 ms after |
|---|---|---|
| moving | 1.49, 1.51, 1.67 | 1.35, 1.41, 1.60 |
| paused | 1.47, 1.52, 1.78 | 1.40, 1.46, 1.51 |

GPU time is 4-10% lower in every pair. Frame intervals stayed about 1 ms on both: at this size the M4 Pro is not
GPU-bound, so the saving does not become fps here.

The likely sources:
- the ground plane is now drawn after the roads and blocks that cover it, instead of shading the whole screen
  first;
- the canvas is no longer a 4× MSAA buffer resolved every frame for one full-screen triangle.

Which of the two matters more was not separated.

### Bundle

The main chunk went from 399.7 to 388.3 KB gzip. The mock server (14 KB) now loads only for `?mock=1`.

## What this does not show

- **A GPU that is actually slow.** On Apple's tile-based GPUs an MSAA resolve stays in tile memory, so removing the
  canvas MSAA should matter more on Intel, AMD and NVIDIA integrated graphics, which go through memory. That
  expectation is untested: no such machine was measured.
- **The quality governor stepping down on real hardware.** Its logic is unit-tested (`tests/quality.test.ts`). The
  detector stays identical at the low tier (above).
- **A 120 Hz headed run.** Not taken: it opens a window on the user's display.
- **The packaged Tauri app (WKWebView, WebGL2).**

## Tried and removed

**Shadow map only when something moved.** A signature of every shadow-casting mesh under the ego and the traffic
fleet decided when to refresh the shadow map. Counted with the `?gputime` probe, it refreshed on **every** frame,
paused or not, because:
- the ego's wheels roll by the display frame's `dt` at the frame's speed, so a paused car's wheels keep turning;
- while driving, the ego and traffic move every frame anyway.

Making it engage would change the ego's shadow, which the detector sees. It saved nothing measurable, so it was
removed. Wheels spinning on a paused car is a separate, existing quirk.

## Not done, and why

| item | reason |
|---|---|
| Re-send fewer frames while paused | The stream re-sends an unchanged frame once a period on purpose, so reusing the frame object would not cut wire traffic. Cutting traffic means invalidating on every command a paused user sends. That is backend-only and a correctness risk. |
| Detector JPEG encode in a Worker | The `--ml` runs show long tasks in steady segments on both builds (chase: 3-9 per segment, up to 180 ms), but nothing ties them to the encode. Profile them first. |
| Traffic instancing | Its condition (CPU and draw submission dominating) was not met: CPU p50 is 6-9 ms of 16.7 even throttled 4×. |
| `/assets` cache headers, `manualChunks` for three | The hosted domain is not in the repo, so current headers could not be checked. Both help only repeat visits across deploys. |
| Chase-camera raycast, FSD screen redraw, tree cells, headlight `visible` | No measurement here showed CPU or draws limiting. Left until a slow machine does. |
