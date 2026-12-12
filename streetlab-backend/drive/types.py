"""The driving engine's boundary: everything it may receive, and what it returns.

This module is the wall between the world and the engine. The engine
(`drive/`) is a pure function of an `Observation` stream, a `DriverCommand`
stream and its `EngineConfig`; it returns an `Actuation`. Nothing else reaches
it: no world ids, no absolute pose, no route or map, no signal countdowns, no
agent intent, no friction, no scenario or preset, no world seed or clock.

Every leaf of these types is a bool, an int, a float or a numeric numpy array
(`tests/test_engine_boundary.py` checks this), so nothing can ride in on a
string or an object reference. Arrays in an `Observation` are in the ego frame
at capture time and sorted by bearing, then range, so row order carries
nothing about the world's internal order.

Column layouts are named by the `*_COLS` tuples below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Protocol

import numpy as np

# -- column layouts ---------------------------------------------------------- #

#: Detected objects. `yaw` is NaN when it cannot be observed; `cls` is a
#: `ObjectClass`; lamp columns are 0/1 and pass the same line of sight and
#: dropout as the object itself.
OBJECT_COLS = (
    "x", "y", "z", "yaw", "length", "width", "cls", "conf",
    "brake_lamp", "indicator_left", "indicator_right", "beacon",
)
#: Painted markings sampled in the ego frame; `kind` is a `PaintKind`.
PAINT_COLS = ("x", "y", "z", "kind")
#: Signs; `kind` is a `SignKind`, `value` is what is printed on it (a limit in
#: m/s for speed-limit signs, otherwise 0).
SIGN_COLS = ("x", "y", "z", "facing", "kind", "value")
#: Signal heads; `colour` is a `Lamp`. There is never a countdown column.
HEAD_COLS = ("x", "y", "z", "facing", "colour", "conf")


class ObjectClass(IntEnum):
    UNKNOWN = 0
    CAR = 1
    TRUCK = 2
    BUS = 3
    MOTORCYCLE = 4
    CYCLIST = 5
    PEDESTRIAN = 6


class PaintKind(IntEnum):
    WHITE_DASHED = 0
    WHITE_SOLID = 1
    YELLOW = 2
    ROAD_EDGE = 3
    STOP_BAR = 4
    CROSSWALK = 5


class SignKind(IntEnum):
    STOP = 0
    YIELD = 1
    SPEED_LIMIT = 2
    ONE_WAY = 3
    DO_NOT_ENTER = 4


class Lamp(IntEnum):
    UNKNOWN = 0
    OFF = 1
    RED = 2
    YELLOW = 3
    GREEN = 4


class Mode(IntEnum):
    MANUAL = 0
    CRUISE = 1
    ASSIST = 2
    FSD = 3


class Override(IntEnum):
    """When the engine overrules a human driver in Manual or Cruise."""

    NONE = 0
    AEB = 1
    LANE_KEEP = 2
    EVADE = 3


def _empty(cols: tuple[str, ...]) -> np.ndarray:
    return np.zeros((0, len(cols)), dtype=np.float32)


# -- inputs ------------------------------------------------------------------ #


@dataclass(frozen=True)
class Observation:
    """One sensor frame plus proprioception, in the ego frame at capture."""

    #: Frame counter and time, both counted from engine reset (never world time).
    seq: int
    t: float
    # Proprioception, measured (not commanded).
    speed_mps: float
    yaw_rate: float
    accel_long_mps2: float
    accel_lat_mps2: float
    steer_rad: float
    reverse: bool
    #: Nearest return per degree of bearing, 0..359, counter-clockwise from the
    #: nose; `inf` where nothing is seen within range.
    depth_m: np.ndarray = field(default_factory=lambda: np.full(360, np.inf, dtype=np.float32))
    objects: np.ndarray = field(default_factory=lambda: _empty(OBJECT_COLS))
    paint: np.ndarray = field(default_factory=lambda: _empty(PAINT_COLS))
    signs: np.ndarray = field(default_factory=lambda: _empty(SIGN_COLS))
    heads: np.ndarray = field(default_factory=lambda: _empty(HEAD_COLS))
    #: Microphone: (level 0..1, bearing in radians); level 0 means silence.
    siren: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))


@dataclass(frozen=True)
class DriverCommand:
    """What the driver asks for: live inputs, the only non-sensed thing the engine gets."""

    mode: Mode = Mode.MANUAL
    set_speed_mps: float = 0.0
    follow_time_s: float = 1.5
    #: -1 left, 0 none, +1 right.
    stalk: int = 0
    steer: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    aeb: bool = True
    lane_departure_avoidance: bool = True
    collision_evasion: bool = True


@dataclass(frozen=True)
class EngineConfig:
    """The engine's own settings. Never set by a scenario or preset."""

    #: The engine's own random stream (turn choice). Not the world's seed.
    seed: int = 0
    #: Heavy stages run once per this many 60 Hz ticks.
    cycle_ticks: int = 6


# -- output ------------------------------------------------------------------ #


@dataclass(frozen=True)
class Actuation:
    """The engine's command to the vehicle. The world applies its own limits."""

    steer_rad: float = 0.0
    #: An acceleration request; the vehicle (kinematic today, physics later)
    #: turns it into motion with its own limits and lag.
    accel_request_mps2: float = 0.0
    reverse: bool = False
    #: -1 left, 0 off, +1 right.
    indicator: int = 0
    hazards: bool = False
    override: Override = Override.NONE


class Engine(Protocol):
    """A driving engine: modular now, learned later."""

    def reset(self, config: EngineConfig) -> None: ...

    def tick(self, obs: Observation | None, cmd: DriverCommand) -> Actuation:
        """One 60 Hz tick. `obs` is None on ticks with no new sensor frame."""
        ...
