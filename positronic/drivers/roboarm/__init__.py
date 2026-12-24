"""Robot arm drivers package.

This package provides drivers for various robot arms including Franka, Kinova, and SO-101.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING

import numpy as np

import pimm
from positronic import geom
from positronic.drivers.recording import COMMAND_EMITTED_WALL

# Import command submodule to make it accessible as roboarm.command
from . import command

if TYPE_CHECKING:
    from positronic.drivers.utils import CommandReceipt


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
    """What the guard of an arm reports while the arm holds a workspace box or keeps clear of another arm. Counts and
    depths run from the time that the box was set. With no box, each count and depth of the box is 0."""

    # Per side, the commands that the box kept the arm short of at that side. A command counts once at a side, whether
    # the IK, the clip of the target or a brake held it there.
    bindings: dict[BoxSide, int]
    # The commands that the arm itself kept the arm short of, so that its links stay apart.
    self_bindings: int
    # Per side, how far in metres a bounded part of the arm went past its floor at that side; 0 if none did.
    deepest: dict[BoxSide, float]
    # The joint target of the last move after the guard; None before the first move.
    committed_target: np.ndarray | None
    # The commands that the other arm of a shared work space held this arm short of, since the driver opened the arm. An
    # arm that hears nothing from the other arm counts here too. None for an arm that keeps clear of no other arm.
    other_arm_bindings: int | None = None


@dataclass(frozen=True)
class JointBrakeReport:
    """What the joint range brake of an arm reports. The brake slows the reference of a joint near a limit of its
    range, so that the joint stops at the limit. Counts run from the connection to the arm."""

    # Per joint, the control ticks in which the brake slowed the reference
    braked_ticks: np.ndarray
    # Per joint, the targets that the brake moved inside the range where it can stop the joint
    clamps: np.ndarray
    # Per joint, the distance in rad from the measured position to the nearer limit of the range
    margin: np.ndarray


@dataclass(frozen=True)
class MotorTemperatures:
    """The temperatures in C of the motors of an arm, in the order of its joints, then its gripper motor where the
    gripper shares the chain of the arm."""

    # Of the MOSFETs that drive each motor
    mos: np.ndarray
    # Of the coil of each motor
    rotor: np.ndarray


@dataclass(frozen=True)
class SelfPairDistance:
    """Two parts of an arm, as ``('link2', 'wrist_camera')``, and the distance between them in metres."""

    parts: tuple[str, str]
    distance: float


@dataclass(frozen=True)
class MoveHold:
    """What held a move that the guard of an arm cut short: the sides of the box, the parts of the arm that came too
    close, or else a joint limit."""

    # The joint target of the move, and the joints where the arm settled
    target: np.ndarray
    reached: np.ndarray
    # Each side of the box that held the move
    sides: tuple[BoxSide, ...]
    # Where the guard held the move to keep the parts of the arm apart: the pair of parts nearest to its least
    # distance at ``reached``
    self_pair: SelfPairDistance | None

    @property
    def joint_limit(self) -> bool:
        return not self.sides and self.self_pair is None

    @property
    def held_by(self) -> str:
        """What held the move, in words: ``the desk side of the box``, ``the parts link2 and link5 at 4.8 mm``."""
        if self.joint_limit:
            return 'a joint limit'
        parts = []
        if self.sides:
            names = ' and '.join(side.value for side in self.sides)
            parts.append(f'the {names} side{"s" if len(self.sides) > 1 else ""} of the box')
        if self.self_pair is not None:
            first, second = self.self_pair.parts
            parts.append(f'the parts {first} and {second} at {self.self_pair.distance * 1000:.1f} mm')
        return ' and '.join(parts)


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

    # rules-allow: widened-contract — each arm with a joint range brake reports it here; an arm without one has none,
    # as ee_wrench
    @property
    def joint_brake(self) -> JointBrakeReport | None:
        """The report of the joint range brake of the arm; None where the arm has no such brake."""
        return None

    # rules-allow: widened-contract — each arm that names its faults counts them here; an arm that names none has no
    # counts, as ee_wrench
    @property
    def fault_counts(self) -> np.ndarray | None:
        """Per fault that the arm names, how many readings raised it; None where the arm names no fault."""
        return None

    # rules-allow: widened-contract — each arm whose motors report a temperature reports it here; an arm with no such
    # report has none, as ee_wrench
    @property
    def motor_temperatures(self) -> MotorTemperatures | None:
        """The temperatures of the motors of the arm; None where its motors report none."""
        return None

    # rules-allow: widened-contract — each arm whose gripper motor reports its torque reports it here; an arm with no
    # such report has none, as ee_wrench
    @property
    def gripper_effort(self) -> float | None:
        """The torque in Nm that the gripper motor reads, with the sign of its chain; None where it reports none."""
        return None


class JointTargetCommands(pimm.ControlSystemReceiver[command.CommandType]):
    """The command port of an arm that reports the joint target it requests for each streamed command."""

    def __init__(self, owner: pimm.ControlSystem):
        super().__init__(owner)
        self.requested_joints = pimm.ControlSystemEmitter[pimm.shared_memory.NumpySMAdapter](owner)

    def report(self, target: np.ndarray, receipt: 'CommandReceipt | None') -> None:
        if not self.requested_joints.num_bound or receipt is None or receipt.emitted_wall_ns is None:
            return
        stamp = pimm.Time(**{COMMAND_EMITTED_WALL: receipt.emitted_wall_ns})
        try:
            self.requested_joints.emit(pimm.shared_memory.NumpySMAdapter.lazy_init(target, None), time=stamp)
        except (OSError, EOFError, BufferError) as exc:
            # An optional recording can miss a request the arm has already received.
            logging.getLogger(__name__).error(
                'Cannot record the joint request at %d ns: %s', receipt.emitted_wall_ns, exc
            )


@dataclass(frozen=True)
class Setpoint:
    """The joint positions and the grip that an arm's driver sent to the arm last. ``grip`` is 0 open, 1 closed.
    ``from_servo`` says whether the servo of a stream of world poses (``roboarm.servo``) sent them."""

    q: np.ndarray
    grip: float
    from_servo: bool


__all__ = [
    'BoxSide',
    'GuardReport',
    'JointBrakeReport',
    'JointTargetCommands',
    'MotorTemperatures',
    'MoveHold',
    'RobotStatus',
    'SelfPairDistance',
    'Setpoint',
    'State',
    'command',
]
