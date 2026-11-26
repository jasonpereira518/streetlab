# Display chain, shadows and atmosphere (graphics pass, Phase 3)

**Date:** 2026-11-26. **Before:** `f9facf4` (Phases 0-2 merged). **After:** `25648e3` (Phase 3).
Plan: `docs/superpowers/plans/2026-11-23-graphics-layout-pass.md`.

## Method

Stills come from production builds (`vite preview`) in mock mode, on installed Chrome with WebGPU (apple metal-3) at
1440 × 900:
- Midday, golden and night, each in chase, cockpit and overhead, before on the left and after on the right.
- Nob Hill on the live OSM backend, three moments, from both builds.

The sheets are in `2026-11-26-display-chain/`.

## What it shows

- **Grade:**
  - Midday: exposure 0.82, contrast 1.12 around 18% grey, saturation 1.1, in linear light before tone mapping.
  - Golden and night: richer colour.
  - Tail and brake lamps glow; nothing else blooms.
- **Night:**
  - Signal lamps read as lit points at distance.
  - The far street no longer fades to grey, because the fog colour sits below the moonlit road.
- **Driven line:** a translucent band, no longer an opaque near-black stripe.
- **Overhead:** a 36° lens from 1.5× higher; building walls no longer frame the shot.
- **Facades:** distant window bands fade to their mean, not moiré.
- **Not changed:** the detector camera and the cockpit's centre screen are not graded, because both call
  `renderer.render` directly.

## Numbers

- **Frame rate:** 60 fps in every still. The steady segments of the later frame-time captures (Phase 6 write-up,
  same chain) are p99 16.8 ms.
- **Draw calls:**
  - Mock scene: 52-66 before, 68-78 after (the bloom chain).
  - Nob Hill: 75-88 before, 83-88 after.
  - Night after Phase 6: 88-165 depending on position and cell size; see that write-up.
- **Orange-pixel hazard check** (`e2e/app.spec.ts`): passes under the grade, with no threshold change.

## Notes

- Nob Hill's facades are dark before and after. The OSM colours are dark browns and navies, and those walls are in
  shade. The grade adds a little contrast but did not cause it. It belongs to the environment pass.

## Detector check (in place of the ML gate run)

The ML gates (`docs/measurements/2026-08-26-cycle5-phase2-gates.md`) score a frozen 60-frame benchmark, so they
cannot see a renderer change. The live closed-loop runner (`scripts/closed_loop_eval.cjs`) is still a stub.

Instead I ran a live check, the same way on both sides:
- **Backend:** `streetlab serve --source osm --perception ml --seed 7`, with the ML pipeline running in shadow
  beside ground truth.
- **Frontend:** driven by Playwright for 90 s after a 10 s warm-up, on the `f9facf4` build and then the Phase 7
  build.
- **Recorded:** every `state_update`'s `perception` block, read off the socket.

| build | ticks | detector frames received / dropped | detector ms (mean) | recall | precision | degraded |
|---|---|---|---|---|---|---|
| before (`f9facf4`) | 5092 | 1004 / 23 | 79.1 | 0 | null | 0 |
| after (`0c5bed8`) | 5249 | 995 / 4 | 74.4 | 0 | null | 0 |

On both builds the detector matches no ground-truth vehicle on Nob Hill. That is the Cycle 4 and Cycle 5 result:
zero vehicle detections there. So this check cannot show a regression; recall has nowhere lower to go.

What it does show:
- **Pipeline health:** the pipeline receives the new renderer's frames at the same rate and latency, never reports
  degraded, and the display grade does not reach it.
- **Effect on detection:** unmeasurable while recall is zero. Whether the shadow, fog and lamp changes help or hurt
  detection needs a scene where the detector detects something.

## Packaged app

`bash scripts/build_app.sh` produced a 53 MB `StreetLab.app` with a 49 MB sidecar. Launched, the app reported:
- **Backend:** WebGL2. WKWebView takes the fallback.
- **Frame rate:** 60-61 fps on Nob Hill, about 100 draws.

On WebGL2 the chain ran and the image is correctly exposed: grade, shadows and no dark frame.

## Not measured

- Uncapped headroom inside WKWebView.
