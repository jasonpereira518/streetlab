#!/usr/bin/env python3
"""Drive grid-loop, grid-boulevard and Nob Hill at the app's own densities and
report how the ego and traffic fare at junctions.

The suite's standard runs leave traffic and pedestrians at 0; the app ships
with 12 per lane-km and 2 per crossing per minute. This is the before/after
measure for `docs/superpowers/specs/2026-11-29-driving-fixes-design.md`.

Run from `streetlab-backend/`:

    uv run python ../scripts/dense_driving_report.py --out dense.json
    uv run python ../scripts/dense_driving_report.py --keys nobhill --seeds 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "streetlab-backend"))

from driving_baseline import _nob_hill_scene  # noqa: E402
from evaluation.driving_metrics import (  # noqa: E402
    aeb_episodes,
    collisions,
    controlled_boxes,
    dense_sim,
    longest_standstill,
    record,
    traffic_box_stall_s,
)


def _timed_record(sim, seconds: float, label: str):
    """`record`, with the wall time of every `sim.step()`."""
    times: list[float] = []
    step = sim.step

    def timed(*a, **k):
        t0 = time.perf_counter()
        step(*a, **k)
        times.append(time.perf_counter() - t0)

    sim.step = timed
    try:
        run = record(sim, seconds, label)
    finally:
        sim.step = step
    return run, np.asarray(times)


def report(key: str, seed: int, seconds: float, scene) -> dict:
    sim = dense_sim(key, scene, seed=seed)
    run, step_s = _timed_record(sim, seconds, f"{key}-{seed}")
    standstill, at = longest_standstill(run)
    return {
        "key": key,
        "seed": seed,
        "seconds": seconds,
        "share_at_rest": float(np.mean(run.speed < 0.1)),
        "longest_standstill_s": standstill,
        "longest_standstill_from_s": at,
        "aeb": [e.__dict__ for e in aeb_episodes(run)],
        "contacts": collisions(run, levels=sim._traffic._levels),  # not a car on a deck overhead
        "traffic_box_stall_s": traffic_box_stall_s(run, controlled_boxes(sim)),
        "step_ms_mean": float(step_s.mean() * 1e3),
        "step_ms_p95": float(np.percentile(step_s, 95) * 1e3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keys", nargs="+", default=["grid_loop", "grid_boulevard", "nobhill"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 7])
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    scene = _nob_hill_scene() if "nobhill" in args.keys else None
    rows = []
    for key in args.keys:
        for seed in args.seeds:
            row = report(key, seed, args.seconds, scene)
            rows.append(row)
            by_cls: dict[str, int] = {}
            for e in row["aeb"]:
                by_cls[e["cls"] or "?"] = by_cls.get(e["cls"] or "?", 0) + 1
            print(
                f"{key:15} seed {seed}: rest {row['share_at_rest']:.0%}, "
                f"standstill {row['longest_standstill_s']:.0f} s (from {row['longest_standstill_from_s']:.0f} s), "
                f"AEB {by_cls or 0}, contacts {row['contacts']}, box stall {row['traffic_box_stall_s']:.1f} s, "
                f"step p95 {row['step_ms_p95']:.2f} ms",
                flush=True,
            )
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
