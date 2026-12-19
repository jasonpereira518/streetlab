# StreetLab graphics and layout pass

## Context

Jason asked for a full pass over the graphics and layout of StreetLab, to make it as smooth as possible. This plan covers the 2D interface, the rendering pipeline and frame smoothness. Driving behaviour, vehicle and pedestrian models, and environment content are a separate pass he will ask for next, so they are out of scope here.

I read the UI and renderer code at `04789ba` and ran the mock app (`?mock=1`) at five window sizes. Nothing in this plan changes the wire protocol, so there is no `PROTOCOL_VERSION` bump and no Cloud Run redeploy.

### What is wrong today

| Area | Finding | Evidence |
|---|---|---|
| Layout | The toolbar cannot shrink below about 1,225 px, so the app scrolls sideways at the Tauri minimum window (1180 × 760) and 42 px is cut off | measured in the browser |
| Layout | The 3D view gets 39% of the window at 1180 × 760 | measured |
| Layout | The drive hint wraps to two lines and sits on top of the car; at 800 px it runs off the right edge | seen |
| Layout | Help and the perf overlay share one corner; four overlays are positioned with hand-written `calc()` against panel widths | `styles.css:273, 301, 1801, 1832` |
| Layout | Nothing below 1320 px adapts; on a phone the 3D column is 0 px wide | `styles.css:1716` |
| Motion | Traffic is drawn about 0.1 s behind the ego (1.1 to 1.5 m at city speed), and detection boxes lead the car they outline | `agents.ts:100-105`, computed |
| Motion | A scenario switch rebuilds the whole city synchronously on the main thread | `Renderer.tsx:450-476` |
| Motion | Shadow edges crawl while driving (no texel snapping); entering cockpit is a hard cut | `Renderer.tsx:601-607` |
| Motion | The toolbar and Params tab re-render on every sim tick in ML and noisy-truth modes; the centred toolbar group shifts sideways as numbers change width | `simStore.ts:855-857`, `styles.css:407-411` |
| 3D look | Midday is washed out; distant facade bands blur (shader aliasing, which MSAA cannot fix); night is murky because the fog is brighter than the road, and nothing glows | seen, `theme.ts:87-94`, `world.ts:1892` |
| 3D look | No post-processing of any kind | `Renderer.tsx` |
| Polish | About 13 button styles, 14 font sizes, 37 bare hex colours, 200 `var()` fallbacks of which several disagree with the tokens | `styles.css` |
| Polish | Faint grey text is 2.4:1 on white (33 uses); accent text and white-on-accent buttons are 2.5:1 | computed from `theme.ts` |
| Polish | Every panel, menu, toast and dialog appears and disappears with no transition | `styles.css` |
| Polish | `'Inter'` is named first in the font stack but never loaded, so the font differs by machine | `theme.ts:58` |

There is no trustworthy frame-time number yet: the preview pane throttles the tab. Phase 0 fixes that before anything is claimed.

### Jason's decisions (2026-11-22)

- All four areas matter: choppy motion, flat 3D look, cramped layout, unpolished UI.
- Layout: keep the panels docked, tighten them, slim the telemetry strip, add one Focus control that slides every panel away.
- Theme: light only, cleaned up. No dark theme.
- Small screens: tablet and up (about 768 px). Phones get a notice with a "continue anyway" link.

### Approaches considered

1. **Incremental, two tracks (chosen).** A UI track and a renderer track that touch different files, each phase its own PR.
2. **3D fills the window with floating panels.** Declined: about 2.4× the pixels to render, a camera re-centring problem, and the layout tests rewritten.
3. **Dark theme.** Declined.

## Plan

Each phase is one PR off `main` in its own worktree. Phases 1, 4 and 5 (UI track) touch `src/ui/`, `src/styles.css`, `src/store/`. Phases 2, 3 and 6 (renderer track) touch `src/three/`. The two tracks can run side by side; within a track the phases are serial. All paths are under `streetlab/` unless they start with `docs/` or `scripts/`.

First commit: copy this plan to `docs/superpowers/plans/2026-11-23-graphics-layout-pass.md` (repo convention).

### Phase 0. Baseline and guardrails

- New `scripts/capture_frametimes.mjs`: production build via `vite preview`, backend spawned with `--source osm` and stdin held open (pattern in `scripts/run_capture.sh`; `spawnBackend` in `e2e/location.spec.ts`), Playwright-driven Chromium with the WebGPU flags from `scripts/capture_screenshots.mjs`. Records `requestAnimationFrame` deltas and long tasks for four segments: 60 s chase, 30 s cockpit, 30 s night, one location reload. Reports p50, p95, p99, max, counts over 25 and 50 ms, backend, draw count.
- Fix the stale selector in `scripts/capture_screenshots.mjs:94` ("Inject cut-in hazard" is now "Cut-in") and capture a before set at 768, 1024, 1180, 1440 and 1920 wide.
- Write up as `docs/measurements/2026-11-23-render-baseline.md` with commit and date.
- Set `reducedMotion: 'reduce'` in `playwright.config.ts` so the transitions added later cannot make layout assertions race. The existing global kill switch (`styles.css:1706`) zeroes them.

### Phase 1. Layout that never overflows (UI track)

- **Toolbar** (`ui/TopToolbar.tsx`, `styles.css:391-560`): three zones on a grid, `auto minmax(0, 1fr) auto`. Make the toolbar a size container and drop detail in priority order as it narrows: brand sub-line, trip ETA text, mode-chip sub-line, link-chip label (keeps its dot), then menu labels (icons keep their `aria-label`). Must fit at 768.
- **No sideways jitter:** readouts get `font-variant-numeric: tabular-nums` and a fixed `ch` width; the set-speed cluster sits in a fixed-width slot so mounting it does not move its neighbours.
- **Telemetry strip:** `--telemetry-h` 180 → about 132 px, tuned in the browser until all six widgets still read.
- **Focus control:** one toolbar button and one key that toggle all three `collapsed` flags (`simStore.ts:507`). `H` looks free; confirm against `SHORTCUTS` (`HelpDialog.tsx:10`) and `input/driveKeys.ts`, and add it to the Help list.
- **Remember collapse state** in `localStorage`, reusing the bookmark persistence pattern (`LeftScenarioSidebar.tsx:14-31`).
- **Overlay anchors:** move `PerfOverlay`, `AckToast`, `HelpDialog` and `SessionNoticeBanner` from the app root into `<main className="stage-main">` (`App.tsx:83`), which is already `position: relative`. They become `position: absolute` and the four `calc()` insets go away. The perf overlay moves to bottom-left above the stats chip, so it no longer shares a corner with Help. The session notice is then centred on the 3D view, not the window.
- **Drive hint** (`ui/DriveHud.tsx`, `styles.css:1885-1972`): one line, shorter copy per mode, anchored bottom-right (the stats chip owns bottom-left), fades to low opacity a few seconds after a mode change and returns on hover. The on-screen-controls toggle becomes an icon button beside it. The car stays uncovered.
- **Controls that do nothing:** `setRightTab` and `loadPreset` (`simStore.ts:686, 646`) also un-collapse the inspector, so Settings always does something. Bookmarked scenarios sort first, so the bookmark button has an effect.
- **Tests:** extend `e2e/shell.spec.ts` with "no horizontal overflow" (`.app` `scrollWidth === innerWidth`) at 768, 1024, 1180, 1280, 1440 and 1920. Keep `--gutter` and `--pad-panel` as they are; the spec reads them.

### Phase 2. One clock for everything that moves (renderer track)

- `three/renderTimeline.ts`: keep `StateUpdate` references in history, add `prev`, `next` and `u` to the sample, and export one helper `poseBetween(prevList, cur, i, u, out)` (same-index fast path, then a linear id scan).
- `three/agents.ts` `TrafficFleet.update`, `three/hazardOverlay.ts`, `three/shadowBoxes.ts`: take `prev` and `u` with defaults that keep today's behaviour for callers that omit them; delete the exponential damping at `agents.ts:100-105`. An agent with no match in `prev` snaps in; one missing from `next` is released.
- `three/Renderer.tsx` `applyFrame`: read agents, detections, signals, brake and turn signal from the sample.
- Allocation cleanups that ride along: scratch sample and plan array in `sample()`, `for…of` over `this.slots` (`agents.ts:113`), a loop for `filter().slice()` (`hazardOverlay.ts:146`), early return in `PathRibbon.setIntent`, array compare for the `Map` and string keys in the signal update (`world.ts:1641`).
- **Tests:** drop the `1 / 60` argument at `tests/three.test.ts:683, 688, 691, 701` and `tests/detectorLayers.test.ts:57`. `tests/renderTimeline.test.ts` pushes partial frames, so never read `world_agents` at push time.
- **Side effect to record:** traffic in detector frames becomes about 80 ms fresher relative to the stamped time. Note it in the write-up; changing the stamp is a separate decision.

### Phase 3. Display chain, shadows and atmosphere (renderer track)

Verified in `node_modules/three` r0.185.1: the post chain class is `THREE.RenderPipeline` (`PostProcessing` is deprecated); `pass`, `mrt`, `output`, `emissive`, `cdl` come from `three/tsl`; bloom is `three/addons/tsl/display/BloomNode.js`.

- **Chain** (`three/Renderer.tsx` only; `detectorCamera.ts` and `fsdScreen.ts` untouched): scene pass with an emissive MRT buffer, a contrast and saturation grade via `cdl`, plus restrained bloom fed from the emissive buffer only. Replace the `renderer.render` at `:657` with `pipeline.render()` inside the same `renderTargetBusy()` gate. Wrap it in `try/finally` that restores `renderer.toneMapping` and the output colour space, because an exception mid-chain would recreate the dark-detector-frame bug in `docs/measurements/2026-08-22-renderer-lever.md`.
- **Why the detector and the cockpit screen stay ungraded:** both call `renderer.render` directly, so the chain never runs for them. Keep `antialias: true` and the renderer's Neutral tone mapping and 1.05 exposure as constants; per-preset exposure is a uniform inside the chain, added to the `lighting` presets in `ui/theme.ts`.
- **Signal lamps** (`world.ts:1937` `lampMaterial`): black base colour plus `emissiveNode`, so they land in the emissive buffer and look unchanged elsewhere. Do not use `material.mrtNode`.
- **Software renderer:** detect SwiftShader or llvmpipe and keep today's direct render there, so CI's fps and draw-count checks are unaffected.
- **Pixel ratio:** re-read it in `resize()` (`:510`) and on a `matchMedia('(resolution: …dppx)')` change.
- **Shadows:** snap the shadow target to texel size (160 m / 2048) in light space (`:405`, `:601-607`) and give the shadow camera an explicit layer mask (`:347`), which also stops shadows depending on which camera rendered first.
- **Facade bands** (`world.ts:1892` `buildingMaterial`): fade the band pattern to its mean by `fwidth` so it stops shimmering at distance.
- **Night:** make `lighting.night.horizon` darker than the moonlit road so fog stops washing it out.
- **Small visual fixes:** lane markings and crosswalks set `receiveShadow`; the black driven-line band gets a softer, translucent material (geometry and height unchanged, tests pin those); the overhead view gets a narrower field of view from higher up so building walls stop framing the shot. Each checked with before and after screenshots.
- **Starting grade values:** gain 0.82, contrast 1.12, saturation at most 1.2. `e2e/app.spec.ts:166-192` counts "orange" pixels with a green floor of 75; the hazard orange computes to about (238, 93, 5) under this grade. Measure with the existing `orangePixels` helper before touching the threshold.
- **Not doing:** cascaded shadows (they would tie the detector's shadows to the user's camera), ambient occlusion, FXAA/SMAA/TRAA, a new sky model, a tone-mapper swap, adaptive resolution. Revisit ambient occlusion and adaptive resolution only if the baseline shows headroom or a need.
- **To confirm by running:** the chain on the WebGL2 fallback with a real GPU; the cockpit shadow flicker inferred from `ShadowNode.js`.
- One ML gate run at the end, because shadow, fog and lamp changes are visible to the detector.

### Phase 4. Visual system, UI motion and UI jank (UI track)

- **Tokens** (`ui/theme.ts`): add ink shades for text (`accentInk`, `okInk`, `warnInk`, `dangerInk`), a caution colour, a spacing scale, a six-step type scale, one popover shadow, a z-index scale and motion tokens (two durations, one ease). Remove `'Inter'` from the stack so every machine gets its system font; no new dependency.
- **One source of truth:** strip the 200 inline `var()` fallbacks in `styles.css` (keep one for the `body` background, which paints before the script runs) and replace the bare hex and `rgba()` values with tokens.
- **Contrast:** body text stops using `textFaint`; accent and warn text use the ink shades; filled buttons use a darker accent under white. New `tests/themeContrast.test.ts` computes WCAG ratios for every text and background token pair and fails under 4.5:1.
- **Consolidate without renaming** (tests select by class): group the 13 button classes onto four shared rule sets (filled, quiet, icon, segmented); one popover surface for toast, notice, help, menus and the address list; one eyebrow style in place of five.
- **Motion:** enter transitions with CSS `@starting-style` for popovers and blocking overlays; panel collapse animates the grid tracks over about 180 ms; the determinate progress bar gets a width transition. `ponytail:` exits stay instant apart from the toast; add exit transitions if that grates. If resizing the WebGPU canvas every frame during a collapse hitches, resize the drawing buffer on `transitionend` only.
- **Jank:** guard the `perception` write in `simStore.ts:855-857` so its identity only changes when a value does, and have the toolbar subscribe to the `hasPipeline` boolean. `MapTab` (`RightPanel.tsx:321-345`) draws roads and buildings once to an offscreen canvas per scene and blits it. `useTelemetryCanvas` (`store/hooks.ts:133`) skips a redraw when the frame has not changed. Drop `backdrop-filter` from the always-visible chips over the canvas.
- **Accessibility:** blocking overlays set `inert` on the content behind them; focus ring uses `accentInk`, and text inputs keep the outline; tabs and menus get arrow-key navigation; telemetry canvases get `role="img"` and a label; set-speed buttons get a 24 px hit area.
- **States:** "No matches" and a pending row in address search; `useFrameValue` (`store/hooks.ts:65`) resets when the frame bus resets so readouts do not show the previous scenario; the version-mismatch overlay gets a real Reload button to match its copy.
- **Dead code:** eight unused icons in `ui/Icons.tsx`, `IconButton`'s `tone` prop, `.tbadge--ok`, the stale comments at `styles.css:1729-1737` and `theme.ts:2-5`.

### Phase 5. Tablet layout and phone notice (UI track)

- Below 1100 px the side panels become slide-over drawers: their grid tracks go to zero and the panel is absolutely positioned over the stage with a scrim. One drawer open at a time; both start closed at these widths unless a saved preference exists.
- The telemetry strip scrolls horizontally with scroll-snap at a minimum card width, in place of six 55 px cards.
- `touch-action: none` on the 3D canvas so free-orbit drags do not scroll the page. Skipped: pinch-zoom; add it if tablet use shows up.
- Below 768 px, a notice built on the existing `.startup-overlay` card with a still image and a "continue anyway" link remembered in `sessionStorage`. This departs from the "demo GIF" wording in the question: `docs/screenshots/hero.gif` is 5.1 MB, which is too heavy for mobile data. Swap in a short clip when the hero GIF is regenerated.
- Extend the overflow test from Phase 1 to cover drawer open and closed at 768 and 1024.

### Phase 6. Scene switches and the cockpit cut (renderer track, last)

- **Chunk buildings** (`world.ts:1289-1343`): merge per 128 m cell into a Group named `buildings`. This gives frustum culling, cheaper shadow passes, and a cheap chase-camera occlusion ray with no BVH dependency (three already rejects meshes whose bounding sphere is beyond the ray's `far`). `tests/renderInvariants.test.ts:454` must iterate the group's children.
- **Time-slice the build:** `function* buildWorldSteps(scene)` that yields between sections; `buildWorld` drains it synchronously so every vitest suite is unchanged; `rebuildWorld` (`Renderer.tsx:450`) steps it for about 6 ms per frame, holds the last image under a "Building scene…" veil, and swaps when done. A newer scene epoch cancels and disposes the partial build. Not a Web Worker: it would need a second code path for tests and still leaves upload and shader compile on the main thread.
- **Cockpit:** a 140 ms dip to black on entering or leaving cockpit (`filter: brightness(0)` on the canvas), skipped under reduced motion. `ponytail:` a dip, not a fly-in, because the cabin is modelled to be seen from the eye point only.
- Measure the reload segment before deciding whether `compileAsync` is also needed.

### Phase 7. Wrap-up

- Re-run the frame-time capture and the screenshot set; one write-up per renderer phase in `docs/measurements/`, with commit and date.
- Regenerate the README screenshots and `hero.gif` (`scripts/capture_screenshots.mjs`, `capture_hero_gif.mjs`); update the UI descriptions in `DEMO.md`. No performance number goes in the README unless it was measured.

## As built (2026-11-26)

All seven phases are on the local branch `claude/graphics-pass`, which is unpushed with no PRs:

| Phase | Commit |
|---|---|
| 0 | `fc8eb5e` |
| 1 | `a41593f` |
| 2 | `e772a95`, `c89f6f1` |
| 3 | `25648e3` |
| 4 | `666e6eb` |
| 5 | `b50011e` |
| 6 | `411c587`, `69a81c9` |
| 7 | this commit |

Each phase passed vitest, tsc and the Chrome e2e suite before its commit. The only failure seen was
`location.spec.ts`, which needs live Overpass; it fails identically on `main` and passed on a clean run.

Departures from the plan:
- **Phase 1:**
  - The Focus key is `.`, not `H`.
  - The telemetry strip is 148 px, not 132: the Vehicle card's battery row collided below that.
- **Phase 3:**
  - The grade is a pivot contrast plus `saturation()`, not `cdl`. `cdl` computes luma before slope, which shifts
    hue once slope is not 1.
  - Exposure is a per-preset field in `lighting`.
  - The shadow camera mask is the detector mask plus EGO.
- **Phase 4:**
  - Text never uses `textFaint`. Body text moved to `textMuted`, and semantic text to new ink shades.
  - The spacing scale exists as tokens but was not swept through the stylesheet.
  - Exits stay instant.
- **Phase 5:** with one drawer open, the other's rail sits under the scrim. The toolbar's Settings, a tab, or a
  preset opens the inspector and closes the sidebar.
- **Phase 6:**
  - Building cells are 256 m, not 128: 128 added about 25 draws at night with no measurable gain under the 60 Hz cap.
  - `compileAsync` runs before the swap.
  - About 200-300 ms of first-render work remains.
- **Phase 7:** `address-search.png` was not regenerated. Overpass returned 502 during capture, so the old image is
  kept.

Still open:
- `address-search.png`, when Overpass is up.
- A detector-quality check on a scene where the ML detector detects anything. Live ML recall is 0 on Nob Hill both
  before and after (`docs/measurements/2026-11-26-display-chain.md`).

Done after the phases:
- The uncapped capture: chase and night p99 fell from 14-16 ms to 3-4 ms
  (`docs/measurements/2026-11-26-uncapped-headroom.md`).
- The packaged app: WebGL2 in WKWebView, 60 fps, with the chain working.

## Held for the models and environment pass

Found during this survey and deliberately not planned here: pedestrians, cyclists and motorcycles are drawn as scaled-down cars; traffic cars have no lit lamps, so bloom has nothing to pick up on them; stop-sign backs are red; there are no street lamps or lit windows; unlit sign faces glow at night.

## Verification

Per phase, on the merged tree before merging:

```bash
cd streetlab && npm ci && npx vitest run && npx tsc --noEmit
cd streetlab && npm run test:e2e
cd streetlab-backend && uv run pytest -q -m "not slow" tests ../contract
```

- **Layout:** the new overflow cases in `e2e/shell.spec.ts`; screenshots at 768, 1024, 1180, 1440 and 1920 compared with the Phase 0 set; open the app in the preview pane at 1180 × 760 and confirm the toolbar, drive hint and overlays by eye.
- **Contrast:** `tests/themeContrast.test.ts`.
- **Motion and frame pacing:** `scripts/capture_frametimes.mjs` before and after Phases 2, 3 and 6, written up in `docs/measurements/`. For Phase 2, also confirm in the app that a detection box stays locked to its car at speed.
- **Rendering:** before and after screenshots for midday, golden and night in chase, cockpit and overhead; the orange-pixel count from the existing helper; one ML gate run after Phase 3.
- **Packaged app:** `bash scripts/build_app.sh` once after Phase 3 to check the chain on the Tauri WebView, and note which backend the stats chip reports.
