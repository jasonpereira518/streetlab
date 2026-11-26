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

## Not done

- The ML gate run. Shadows (now ego-casting, with a fixed layer mask), fog and lamp emission reach the detector's
  frames.
- The packaged Tauri app (WKWebView, possibly WebGL2), to see the chain there.
- Uncapped headroom.
