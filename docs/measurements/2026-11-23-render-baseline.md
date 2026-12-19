# Render baseline: frame pacing and layout before the graphics pass

**Date:** 2026-11-23. **Code measured:** `main` at `04789ba`. Plan: `docs/superpowers/plans/2026-11-23-graphics-layout-pass.md`.
Raw numbers: `2026-11-23-render-baseline.json`.

## Method

`streetlab/scripts/capture_frametimes.mjs` starts its own backend (`streetlab serve --source osm`, the bundled offline
Nob Hill extract) and `vite preview` of a production build. It then drives one Playwright page per run through four
segments:

1. **chase:** 60 s
2. **cockpit:** 30 s
3. **night:** 30 s, chase camera
4. **switch:** 15 s starting with a click on the active scenario's Load button

Before the first segment it waits 8 s for shaders to compile and the car to reach speed. In each segment the page
records `requestAnimationFrame` intervals and `longtask` entries.

Machine and browser:
- **Browser:** installed Google Chrome, headless, WebGPU flags as in `capture_screenshots.mjs`, window 1440 × 900.
  It runs at device scale factors 1 and 2, three runs each.
- **Frame rate cap:** headless Chrome paces frames at 60 Hz, so a frame that fits its budget reads 16.7 ms. The
  numbers that matter are the tail (p99, max) and the counts over 25 and 50 ms.
- **Machine:** Apple M4 Pro, 14 cores.
- **Load:** recorded with `uptime` at start and end. This session had macOS background work running (contacts sync,
  Spotlight), so treat absolute times as indicative.
- **Why not the preview pane:** it throttles background tabs (see the captures-need-Playwright note), so the earlier
  preview-pane fps readings (13-72 fps) are not used here.

The switch segment reloads the active scenario. On the OSM source this is the only rebuild every run can trigger: it
has one saved scenario, and every walkthrough preset falls back to it (`sim/presets.py:81`). The new
`scene_description` epoch makes the frontend rebuild the whole world on the main thread (`Renderer.tsx` `rebuildWorld`).

**Load during the capture.** The capture ran from 00:45 to 01:00. Load average was 11.5 at the start and 148 at the
end. Two other Claude sessions began worktree setup partway through the dpr 1 runs. **dpr 1 run 1 is the clean run**;
treat later runs' hitches in steady segments as load, not renderer.

## Results

Frame interval in ms. "Long" is long tasks: count, then total ms. Draws is the stats chip at the end of the segment.

| run | segment | fps | p50 | p99 | max | >25 ms | >50 ms | long (n, ms) | draws |
|---|---|---|---|---|---|---|---|---|---|
| dpr 1 #1 | chase | 60.0 | 16.7 | 16.8 | 50.1 | 1 | 1 | 0, 0 | 91 |
| | cockpit | 60.0 | 16.7 | 16.8 | 33.4 | 1 | 0 | 0, 0 | 61 |
| | night | 60.0 | 16.7 | 16.8 | 16.8 | 0 | 0 | 0, 0 | 130 |
| | **switch** | 57.1 | 16.7 | 16.8 | **733** | 3 | 1 | 2, **747** (max 551) | 75 |
| dpr 1 #2 | switch | 56.6 | 16.7 | 16.8 | 917 | 3 | 2 | 3, 993 (max 731) | 74 |
| dpr 1 #3 | switch | 55.2 | 16.7 | 16.8 | 1233 | 3 | 1 | 2, 1257 (max 1073) | 75 |
| dpr 2 #1 | chase | 59.9 | 16.7 | 16.8 | 33.3 | 7 | 0 | 0, 0 | 84 |
| | cockpit | 59.9 | 16.7 | 16.8 | 83.3 | 1 | 1 | 0, 0 | 56 |
| | night | 60.0 | 16.7 | 16.8 | 33.4 | 1 | 0 | 0, 0 | 120 |
| | switch | 55.7 | 16.7 | 16.8 | 933 | 4 | 3 | 2, 955 (max 761) | 75 |
| dpr 2 #2 | switch | 54.3 | 16.7 | 16.8 | 1483 | 2 | 1 | 2, 1469 (max 1282) | 75 |
| dpr 2 #3 | switch | 50.9 | 16.7 | 33.3 | 2017 | 8 | 4 | 4, 2218 (max 1595) | 75 |

Every steady segment of every run is in the JSON. Under the load spike, chase and night picked up 100-470 ms
hitches with long tasks. Those are not reproduced in the clean runs, so they are not attributed to the renderer.

## What this says

1. **Steady driving holds 60 Hz at both scale factors.** On this machine the p99 is 16.8 ms in every clean segment.
   The 60 Hz cap hides how much headroom there is. Measuring it needs `--uncapped` on a quiet machine, which has not
   been run.
2. **A scene (re)load freezes the view for 0.7-2.0 s.** Every switch segment, in all six runs, has one or two long
   tasks totalling 0.75-2.2 s, scaling with load. This is the synchronous `buildWorld`. It is the largest smoothness
   defect measured, and the target of plan Phase 6. The visible freeze is the max interval: 733 ms on the clean run.
3. **Draw calls:** 56-101 in chase and cockpit, 117-130 at night. Night costs more because headlights turn the two
   spot lights on. All are under the e2e ceiling of 150. Night at 130 is close, so Phase 3 (bloom adds about 12 draws)
   must recheck it.

## Layout at five window sizes (mock transport)

`streetlab/scripts/capture_layout.mjs`, PNGs in `2026-11-23-render-baseline/`.

| window | `.app` scrollWidth | overflow |
|---|---|---|
| 768 × 1024 | 1214 | 446 px cut off |
| 1024 × 768 | 1214 | 190 px cut off |
| 1180 × 760 (Tauri minimum) | 1214 | 34 px cut off |
| 1440 × 900 (Tauri default) | 1440 | none |
| 1920 × 1080 | 1920 | none |

The shell cannot shrink below 1214 px. At 1024 the inspector is clipped mid-label and the toolbar loses its right
group. That is the target of plan Phases 1 and 5.

## Not measured yet

- Uncapped headroom (`--uncapped`) on a quiet machine.
- The packaged Tauri app: WKWebView, and possibly WebGL2. These numbers are Chrome and WebGPU.
- A location search: it needs the network, so the offline reload stands in for it.

## Tooling notes

- Playwright 1.62.1 here expects Chromium build 1234, but the cache holds 1254. The scripts default to the installed
  Chrome (`--channel chrome`). `npm run test:e2e` needs `npx playwright install chromium` before it runs on this
  machine.
- `playwright.config.ts` now sets `reducedMotion: 'reduce'`, so the UI transitions added in later phases are zeroed
  under test.
