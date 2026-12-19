# Uncapped frame times: before and after the graphics pass

**Date:** 2026-11-26. **Before:** `f9facf4` (Phases 0-2). **After:** `0c5bed8` (Phases 0-7).
Raw numbers: `2026-11-26-uncapped-headroom.json`.

## Method

`streetlab/scripts/capture_frametimes.mjs --dpr 1 --runs 2 --uncapped`:
- **Builds:** each tree ran its own copy of the script against its own production build.
- **Browser and machine:** headless Chrome with WebGPU (apple metal-3), vsync and the frame-rate limit off, 1440 ×
  900, Apple M4 Pro. The scene was Nob Hill from the bundled offline OSM extract.
- **Load:** 7.1 at the start, 30 between the captures (other sessions), 5.5 at the end. The after capture ran under
  the higher load.

## Results

Frame interval in ms, two runs per side.

| segment | before p50 | before p95 | before p99 | after p50 | after p95 | after p99 | fps before → after |
|---|---|---|---|---|---|---|---|
| chase | 1.1 | 11.8-12.5 | 14.3-14.9 | 1.0-1.1 | 2.1-2.3 | 3.4-3.9 | 524-530 → 762-833 |
| cockpit | 1.0-1.1 | 1.9-2.1 | 2.7-3.6 | 1.0 | 1.8 | 2.1-2.2 | 796-892 → 908-942 |
| night | 1.2 | 12.3-13.3 | 14.1-16.0 | 1.2-1.4 | 2.1-2.4 | 2.6-3.1 | 449-509 → 662-772 |
| switch (worst frame) | | | | | | | 501-626 ms → 228-245 ms |

## Reading it

1. **Periodic slow frames are gone.** Before, about one frame in twenty took 12-15 ms in chase and night, against a
   1 ms median. That is invisible under the 60 Hz cap but eats the whole budget on a slower GPU. After, p99 is
   2-4 ms. Phase 4 removed the likely causes:
   - backdrop blur on the chips over the canvas, re-blurred every frame;
   - per-tick store churn re-rendering the toolbar and Params tab;
   - telemetry canvases and the Map tab redrawing unchanged content.

   Which of these mattered most was not profiled.
2. **The Phase 3 post chain is affordable.** It adds a scene pass to an MRT target, a bloom mip chain and a grade.
   Median frame time did not rise.
3. **Draw calls vary with position more than with code.** After the pass:
   - **Chase:** 107-111.
   - **Night:** 142-150.
   - **Cockpit:** 125-160. Cockpit renders the scene twice (the centre screen), and each building chunk is a draw in
     both passes and in the shadow pass.

   Frame time shows no cost from this. The e2e draw ceiling of 150 applies to the mock scene, not to Nob Hill.

## Not measured

- The packaged Tauri app (WKWebView).
- A machine without Apple-silicon GPU headroom.
