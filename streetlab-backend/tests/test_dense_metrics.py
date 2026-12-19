"""Measures for the dense-traffic runs (driving-fixes plan, Task 1)."""

from __future__ import annotations

import numpy as np

from evaluation.driving_metrics import (
    aeb_episodes,
    controlled_boxes,
    dense_sim,
    longest_standstill,
    longest_true_run,
    make_sim,
    record,
    traffic_box_stall_s,
)


def test_longest_true_run_finds_the_longest_stretch():
    m = np.array([0, 1, 1, 0, 1, 1, 1, 0], dtype=bool)
    assert longest_true_run(m, 0.5) == (1.5, 4)
    assert longest_true_run(np.zeros(3, dtype=bool), 0.5) == (0.0, -1)


def test_aeb_episodes_carry_their_source_class():
    sim = make_sim("grid", None, seed=7)
    run = record(sim, 5.0, "t")
    assert run.reaction_cls.shape == run.reaction_source.shape
    assert len(run.agent_speed) == len(run.t)
    assert aeb_episodes(run) == [] or all(e.cls for e in aeb_episodes(run))
    duration, _start = longest_standstill(run)
    assert 0.0 <= duration <= 5.0


def test_dense_sim_uses_the_apps_densities(nob_hill_scene):
    sim = dense_sim("grid_loop", nob_hill_scene, seed=1)
    assert sim.world.params["traffic_density"] == 12.0
    assert sim.world.params["pedestrian_density"] == 2.0


def test_controlled_boxes_cover_the_grid_stop_and_signal_junctions(nob_hill_scene):
    sim = dense_sim("grid_loop", nob_hill_scene, seed=1)
    boxes = controlled_boxes(sim)
    assert boxes and all(r > 0 for _c, r in boxes)
    run = record(sim, 3.0, "t")
    assert traffic_box_stall_s(run, boxes) >= 0.0
