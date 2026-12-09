"""The two junction tests the ego and traffic share (`plan/behavior.py`):
who is queued behind whom, and whether a junction's exit has room."""

from __future__ import annotations

import math

from plan.behavior import exit_blocked, queued_behind
from sim.route import Route


def test_queued_behind_only_on_the_same_approach():
    ref = (0.0, 0.0, 0.0)
    assert queued_behind(ref, (-8.0, 0.5, 0.05))
    assert not queued_behind(ref, (-8.0, 3.0, 0.0))  # next lane
    assert not queued_behind(ref, (8.0, 0.0, 0.0))  # ahead
    assert not queued_behind(ref, (-8.0, 0.0, math.pi / 2))  # crossing
    assert not queued_behind(ref, (-25.0, 0.0, 0.0))  # past WAIT_MAX_M


STRAIGHT = Route([(0.0, 0.0), (100.0, 0.0)], closed=False)


def test_exit_blocked_by_a_stopped_car_in_the_window_only():
    assert exit_blocked(STRAIGHT, 50.0, 62.0, [(55.0, 0.3, 0.0)])
    assert not exit_blocked(STRAIGHT, 50.0, 62.0, [(55.0, 0.3, 3.0)])  # moving
    assert not exit_blocked(STRAIGHT, 50.0, 62.0, [(55.0, 3.5, 0.0)])  # other lane
    assert not exit_blocked(STRAIGHT, 50.0, 62.0, [(70.0, 0.0, 0.0)])  # beyond
    assert not exit_blocked(STRAIGHT, 50.0, 62.0, [(40.0, 0.0, 0.0)])  # before


def test_exit_window_wraps_the_seam_of_a_closed_route():
    loop = Route([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)], closed=True)
    assert loop.length_m == 400.0
    assert exit_blocked(loop, 395.0, 405.0, [(2.0, 0.2, 0.0)])  # s = 2, past the seam
