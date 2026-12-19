# Frame times before and after "one clock for everything that moves"

**Date:** 2026-11-23. **Code:** before `3520f48` (origin/main), after `e772a95` (plan Phase 2). Raw numbers:
`2026-11-23-one-clock-frametimes.json`.

## Method

The same as `2026-11-23-render-baseline.md`, using its script (`capture_frametimes.mjs`, commit `0e7930f` on
`claude/render-baseline`):
- `--dpr 1 --runs 2`, on installed Chrome, headless, WebGPU (apple metal-3).
- The real Nob Hill backend, through four segments: chase 60 s, cockpit 30 s, night 30 s, and a scenario switch of 15 s.

The "before" build came from a `git archive` of `3520f48`. The script is the same, except its commit stamp is fixed,
because the archive is not a git repository.

**Load:** other Claude sessions were running, so absolute times are indicative.
- The two runs compared here started at load averages 6.6 (before) and 8.5 (after), and ended at 8.0 and 10.7.
- An earlier "after" run at load 42-61 is in the JSON as `after_loaded`. It is not compared, because of its load.

## Results

Frame interval in ms. Headless Chrome paces at 60 Hz, so p50 is 16.7 ms throughout.

| code | run | segment | fps | p99 | max | >25 ms | >50 ms | long (n, ms) |
|---|---|---|---|---|---|---|---|---|
| before | 1 | chase | 60.0 | 16.8 | 16.8 | 0 | 0 | 0, 0 |
| | | cockpit | 59.7 | 16.8 | 183.4 | 1 | 1 | 0, 0 |
| | | night | 60.0 | 16.8 | 33.3 | 1 | 0 | 0, 0 |
| | | switch | 57.0 | 16.8 | 783.2 | 2 | 1 | 2, 802 |
| before | 2 | chase | 60.0 | 16.8 | 16.8 | 0 | 0 | 0, 0 |
| | | cockpit | 60.0 | 16.8 | 16.8 | 0 | 0 | 0, 0 |
| | | night | 60.0 | 16.8 | 16.8 | 0 | 0 | 0, 0 |
| | | switch | 56.1 | 16.8 | 1016.6 | 2 | 1 | 2, 1037 |
| after | 1 | chase | 59.9 | 16.8 | 66.7 | 2 | 1 | 1, 62 |
| | | cockpit | 60.0 | 16.8 | 16.8 | 0 | 0 | 0, 0 |
| | | night | 60.0 | 16.8 | 16.8 | 0 | 0 | 0, 0 |
| | | switch | 56.3 | 16.8 | 949.9 | 3 | 1 | 2, 971 |
| after | 2 | chase | 60.0 | 16.8 | 33.4 | 2 | 0 | 0, 0 |
| | | cockpit | 60.0 | 16.8 | 16.8 | 0 | 0 | 0, 0 |
| | | night | 60.0 | 16.8 | 33.4 | 1 | 0 | 0, 0 |
| | | switch | 56.8 | 16.8 | 766.7 | 3 | 2 | 2, 787 |

## What this says

1. **No regression and no measurable gain at the 60 Hz cap.** Every steady segment holds p99 16.8 ms both before and
   after. The isolated 33-183 ms intervals appear on both sides and in different segments from run to run, so they
   are load, not code.
2. **The switch freeze is unchanged** at 0.77-1.02 s, as expected. It is the synchronous `buildWorld` (plan Phase 6).
3. **Not measured:**
   - The allocation savings, which would need `--uncapped` or a heap profile on a quiet machine.
   - Whether outlines stay locked to their cars. That is checked by a unit test (`three.test.ts`, "one clock for
     traffic and its outlines") and by screenshots of a live mock cut-in, not by frame times.
4. **Draw calls:** the stats chip read 57-146 in cockpit, depending on what was in view. 146 is close to the e2e
   ceiling of 150, and this change adds no draws. Phase 3 should recheck it.
