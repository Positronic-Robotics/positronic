"""Robot arm drivers package.

This package provides drivers for various robot arms including Franka, Kinova, and SO-101.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum, StrEnum

import numpy as np

from positronic import geom

# Import command submodule to make it accessible as roboarm.command
from . import command


class RobotStatus(IntEnum):
    """Whether a command sent to the robot now will reach it.

    - AVAILABLE: tracking what it was last commanded, and will take another command.
    - BUSY: the driver is putting it somewhere itself, and leaves the command stream unread until it arrives.
    - ERROR: the robot is in an error state.

    State is published every tick whatever the status; only who is driving the robot changes.
    """

    # These numbers are written into recorded datasets and sent over the wire
    AVAILABLE = 0
    BUSY = 1
    ERROR = 3

    @classmethod
    def _missing_(cls, value: object) -> 'RobotStatus | None':
        # The wire protocol also publishes 2, an arm travelling towards a setpoint while still taking commands
        return cls.AVAILABLE if value == 2 else None


class BoxSide(StrEnum):
    """A side of the workspace box, by the name that the guard of an arm reports."""

    DESK = 'desk'
    FRONT = 'front'
    LEFT = 'left'
    RIGHT = 'right'
    BACK = 'back'


@dataclass(frozen=True)
class GuardReport:
    """What the guard of an arm reports while the arm holds a workspace box. Counts and depths run from the time
    that the box was set."""

    # Per side, the moves that the guard shortened or braked at that side.
    bindings: dict[BoxSide, int]
    # The moves that the guard shortened or braked to keep the arm links apart.
    self_bindings: int
    # Per side, how far in metres a bounded part of the arm went past its floor at that side; 0 if none did.
    deepest: dict[BoxSide, float]
    # The joint target of the last move after the guard; None before the first move.
    committed_target: np.ndarray | None


class State(ABC):
    """
    Abstract state of the robot. Each robot must have its own implementation of this class.
    """

    @property
    @abstractmethod
    def q(self) -> np.ndarray:
        """Joints positions of the robot."""
        pass

    @property
    @abstractmethod
    def dq(self) -> np.ndarray:
        """Joints velocities of the robot."""
        pass

    @property
    @abstractmethod
    def ee_pose(self) -> geom.Transform3D:
        """Position of the robot's end-effector."""
        pass

    @property
    @abstractmethod
    def status(self) -> RobotStatus:
        """Robot status."""
        pass

    @property
    def ee_wrench(self) -> np.ndarray | None:
        """Wrench of the robot's end-effector in its own coordinate frame."""
        return None

    # rules-allow: widened-contract — each arm with a guard reports it here; an arm without one has none, as ee_wrench
    @property
    def guard(self) -> GuardReport | None:
        """The report of the guard while the arm holds a workspace box; None with no box."""
        return None

    # rules-allow: widened-contract — an arm whose driver holds back a target reports it; another has none, as guard
    @property
    def at_reach_limit(self) -> bool | None:
        """Whether the driver held back the last target it took because the target is past the reach of the arm: it
        refused the target, or moved it inside the joint limits. None for a driver that does not tell."""
        return None


@dataclass(frozen=True)
class Setpoint:
    """The joint positions and the grip that an arm's driver sent to the arm last. ``grip`` is 0 open, 1 closed."""

    q: np.ndarray
    grip: float


__all__ = ['BoxSide', 'GuardReport', 'RobotStatus', 'Setpoint', 'State', 'command']
