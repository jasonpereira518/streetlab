# Scene switch: sliced build and async compile (graphics pass, Phase 6)

**Date:** 2026-11-26. **Before:** `b50011e` (Phases 0-5). **After:** Phase 6, committed as `411c587`.
Plan: `docs/superpowers/plans/2026-11-23-graphics-layout-pass.md`. Raw numbers: `2026-11-26-scene-switch.json`.

## What changed

- `buildWorld` is now a generator (`buildWorldSteps`) that yields between sections and every 250 buildings.
  `buildWorld` still drains it synchronously, so tests are unchanged.
- The renderer steps it for about 6 ms per frame and keeps the previous world on screen under a
  "Building scene..." veil. When the build finishes it runs `renderer.compileAsync`, then swaps. A newer epoch
  cancels and disposes a partial build. No detector frames are captured mid-switch.
- Buildings are merged per 256 m cell into a `buildings` group, not one city-sized mesh.
- Entering or leaving cockpit dips to black for 140 ms. This is skipped under reduced motion.

## Method

`streetlab/scripts/capture_frametimes.mjs --dpr 1 --runs 3` against each production build:
- **Before:** the Phase 5 build, from a clean worktree at `b50011e`.
- **After:** the Phase 6 working tree.

The two captures ran back to back on installed Chrome with WebGPU (apple metal-3), headless, at 1440 × 900, on an
Apple M4 Pro. The switch segment clicks the active scenario's Load button and records 15 s.

Load average was 11.8 at the start, 12.3 between the captures and 11.0 at the end. That is similar to the baseline's
clean run, and the same load for both sides.

## Results (scene switch segment)

| run | before: longest frame | before: long tasks (n, total, max) | after: longest frame | after: long tasks (n, total, max) |
|---|---|---|---|---|
| 1 | 1350 ms | 2, 1376 ms, 1132 | 350 ms | 3, 456 ms, 304 |
| 2 | 500 ms | 2, 504 ms, 367 | 300 ms | 3, 384 ms, 232 |
| 3 | 933 ms | 2, 956 ms, 763 | 233 ms | 3, 346 ms, 194 |

Results by segment:
- **Scene switch:** the worst freeze dropped from 0.5-1.35 s (median 933 ms) to 0.23-0.35 s (median 300 ms).
- **Steady segments** (chase, cockpit, night): p99 16.8 ms on both sides.

The JS build itself is only part of the freeze. Timed in Node on the Nob Hill fixture, the whole build takes
100-170 ms, with the largest slices being roads (45-65 ms), the buildings batches (10-30 ms) and terrain (about
30 ms). The remaining 200-300 ms task is most likely the first render of the new world: buffer upload, and pipelines
`compileAsync` does not cover because the display chain renders into its own target. That is inferred, not
profiled.

## Draw calls and cell size

The capture above used 128 m cells. Draws rose:
- **Chase:** about 100 → 117-127.
- **Night:** about 132 → 153-165.

Every visible chunk is a draw, and so is each chunk in the shadow pass. Frame time is capped at 60 Hz here, so this
capture cannot show whether culling pays that back.

Widened to 256 m, a quarter-length spot check read:
- **Chase:** 96 draws.
- **Night:** 88 draws.
- **Switch:** worst frame 317 ms.

That is back at baseline draw counts, so 256 m shipped.

## Not measured

- Uncapped GPU headroom (`--uncapped`), so the culling win itself is unproven.
- The packaged Tauri app (WKWebView).
- A location search: that needs the network.
