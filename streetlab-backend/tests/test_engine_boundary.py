"""The wall between the world and the driving engine.

The engine (`drive/`) may receive only what a car can sense, what its driver
asks for, and its own config. These tests keep that true structurally:

1. `drive/` imports nothing but the standard library, numpy and itself, and
   only the composition root may import `drive`.
2. Every leaf of the boundary types is a bool, int, float or numeric array, so
   nothing can reach the engine as a string or an object reference.

World-side code must also stop depending on the rule-based ego planner that the
new engine replaces. `LEGACY_VIOLATIONS` lists the imports that remain; it is
strict, so it can only shrink, and it must be empty before that planner is
deleted.
"""

from __future__ import annotations

import ast
import dataclasses
import sys
import typing
from enum import IntEnum
from pathlib import Path

import numpy as np

from drive import types

BACKEND = Path(__file__).resolve().parent.parent
RUNTIME_PACKAGES = ("server", "sim", "map", "perception", "plan", "evaluation")
#: Runtime modules allowed to import `drive`: the composition root and the sensor.
MAY_IMPORT_DRIVE = {"sim/loop.py", "perception/sensor.py"}
#: The rule-based ego planner the new engine replaces.
BASELINE_MODULES = {"plan.behavior", "plan.control", "plan.hazard", "plan.ttc"}
#: World-side imports of the baseline still present: (file, module).
LEGACY_VIOLATIONS = {
    ("sim/loop.py", "plan.behavior"),
    ("sim/loop.py", "plan.control"),
    ("sim/loop.py", "plan.hazard"),
    ("perception/service.py", "plan.ttc"),
}


def _imports(path: Path) -> set[str]:
    """Absolute module names imported anywhere in the file, lazy imports included."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module)
    return found


def _top(module: str) -> str:
    return module.split(".")[0]


def _files(package: str) -> list[Path]:
    return sorted((BACKEND / package).rglob("*.py"))


def _blank_observation() -> types.Observation:
    return types.Observation(
        seq=0, t=0.0, speed_mps=0.0, yaw_rate=0.0, accel_long_mps2=0.0,
        accel_lat_mps2=0.0, steer_rad=0.0, reverse=False,
    )


def test_drive_imports_only_stdlib_numpy_and_itself():
    allowed = set(sys.stdlib_module_names) | {"__future__", "numpy", "drive"}
    offenders = {
        (str(f.relative_to(BACKEND)), m)
        for f in _files("drive")
        for m in _imports(f)
        if _top(m) not in allowed
    }
    assert offenders == set()


def test_only_the_composition_root_imports_drive():
    offenders = {
        rel
        for package in RUNTIME_PACKAGES
        for f in _files(package)
        if (rel := str(f.relative_to(BACKEND))) not in MAY_IMPORT_DRIVE
        and any(_top(m) == "drive" for m in _imports(f))
    }
    assert offenders == set()


def test_world_side_imports_of_the_baseline_planner_only_shrink():
    found = {
        (str(f.relative_to(BACKEND)), m)
        for package in RUNTIME_PACKAGES
        if package != "plan"
        for f in _files(package)
        for m in _imports(f)
        if m in BASELINE_MODULES
    }
    assert found - LEGACY_VIOLATIONS == set(), "new world-side import of the baseline planner"
    assert LEGACY_VIOLATIONS - found == set(), "fixed: remove it from LEGACY_VIOLATIONS"


_LEAF_TYPES = (bool, int, float, np.ndarray)
_BOUNDARY = (types.Observation, types.DriverCommand, types.EngineConfig, types.Actuation)


def test_boundary_type_leaves_are_numbers_or_numeric_arrays():
    for cls in _BOUNDARY:
        hints = typing.get_type_hints(cls)
        for f in dataclasses.fields(cls):
            hint = hints[f.name]
            ok = hint in _LEAF_TYPES or (isinstance(hint, type) and issubclass(hint, IntEnum))
            assert ok, f"{cls.__name__}.{f.name}: {hint!r}"


def test_default_boundary_values_hold_only_numbers():
    for obj in (_blank_observation(), types.DriverCommand(), types.EngineConfig(), types.Actuation()):
        for f in dataclasses.fields(obj):
            value = getattr(obj, f.name)
            if isinstance(value, np.ndarray):
                assert value.dtype.kind in "biuf", f"{type(obj).__name__}.{f.name}: {value.dtype}"
            else:
                assert isinstance(value, (bool, int, float)), f"{type(obj).__name__}.{f.name}: {value!r}"


def test_observation_column_layouts_match_the_default_arrays():
    obs = _blank_observation()
    assert obs.objects.shape[1] == len(types.OBJECT_COLS)
    assert obs.paint.shape[1] == len(types.PAINT_COLS)
    assert obs.signs.shape[1] == len(types.SIGN_COLS)
    assert obs.heads.shape[1] == len(types.HEAD_COLS)
    assert not any("time" in col or "countdown" in col for col in types.HEAD_COLS)
