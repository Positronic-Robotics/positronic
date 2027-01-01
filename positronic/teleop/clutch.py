from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from positronic import geom
from positronic.utils import check_finite_positive

# The axes of a Quest controller in the frame of the headset, as a teleoperator holds it: x to the right, y back to
# the teleoperator, z down. A quarter turn about the x axis; checked by an operator on the CRON stand. The default of
# `Tracker`; a station with another controller or grip sets its own.
CONTROLLER_AXES = geom.Rotation.from_rotvec(np.array([np.pi / 2, 0.0, 0.0]))
# The axes of the controller in the frame of the gripper (`models.GRIPPER_SITE`) for tool rotation: forward along the
# approach axis z, right along -y, the image right of the wrist camera in the Trossen MJCF, and up along -x.
TOOL_AXES = geom.Rotation.from_rotation_matrix(np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]))


class Tracker:
    """Map a hand pose to a robot pose while control is on. Control starts from the robot pose, so it does not jump.

    With no ``operator_position``, control is always on and the hand pose is the robot pose (UMI mode).

    With ``controller_axes``, a shift or a turn of the hand counts in the axes of the headset turned by the heading of
    the controller when control came on: its turn about the vertical. So the way the operator faces does not count,
    and a tilt of the controller does not count either: up stays up. ``controller_axes`` puts the axes of the
    controller in the frame of the headset, as the operator holds it. With None, a shift right in the room is a shift
    right of the robot, whichever way the controller points.

    With ``tool_rotation`` at `turn_on`, a turn of the hand turns the gripper about its own axes, through
    `TOOL_AXES`. A shift stays in the axes above.
    """

    def __init__(
        self, operator_position: geom.Transform3D | None, controller_axes: geom.Rotation | None = CONTROLLER_AXES
    ):
        self._operator_position = operator_position
        self._controller_axes = controller_axes
        self.tool_rotation = False
        # The axes of the moves of the hand in the robot frame
        self._axes = geom.Rotation.identity
        self._robot_start = geom.Transform3D()
        self._hand_start = geom.Transform3D()
        self.on = self.is_umi_mode

    @property
    def is_umi_mode(self):
        return self._operator_position is None

    @staticmethod
    def _angle_about_z(turn: geom.Rotation) -> float:
        """The angle of ``turn`` about the z axis, when ``turn`` is a tilt after a turn about z."""
        w, _, _, z = turn.as_quat
        # A half turn about an axis in the xy plane has no turn about z
        return 0.0 if np.hypot(w, z) < 1e-9 else float(2.0 * np.arctan2(z, w))

    def turn_on(self, robot_pos: geom.Transform3D, hand_pos: geom.Transform3D, tool_rotation: bool = False):
        operator = self._operator_position
        if operator is None:
            return

        self.on, self.tool_rotation = True, tool_rotation
        self._axes = operator.rotation
        if self._controller_axes is not None:
            # How far the controller is turned from the way the operator holds it facing ahead, in the robot frame
            turned = operator.rotation * self._controller_axes * hand_pos.rotation.inv * operator.rotation.inv
            heading = geom.Rotation.from_rotvec(np.array([0.0, 0.0, self._angle_about_z(turned)]))
            self._axes = heading * operator.rotation
        # Copies: a driver can hand out views of the state that it writes again at each tick
        self._robot_start, self._hand_start = robot_pos.copy(), hand_pos.copy()

    def change_turn_mapping(self, robot_pos: geom.Transform3D, hand_pos: geom.Transform3D, tool_rotation: bool):
        """Go on from ``robot_pos`` at ``hand_pos`` with the turn mapping ``tool_rotation``. The shift axes stay."""
        self.tool_rotation = tool_rotation
        self._robot_start, self._hand_start = robot_pos.copy(), hand_pos.copy()

    def turn_off(self):
        if self.is_umi_mode:
            return
        self.on = False

    def update(self, tracker_pos: geom.Transform3D):
        operator = self._operator_position
        if operator is None:
            return tracker_pos

        axes, start, robot = self._axes, self._hand_start, self._robot_start
        shift = axes(tracker_pos.translation - start.translation)
        if self.tool_rotation:
            turn = TOOL_AXES * start.rotation.inv * tracker_pos.rotation * TOOL_AXES.inv
            return geom.Transform3D(robot.translation + shift, robot.rotation * turn)
        turn = axes * tracker_pos.rotation * start.rotation.inv * axes.inv
        return geom.Transform3D(robot.translation + shift, turn * robot.rotation)


@dataclass(frozen=True)
class LeadCap:
    """How far a target may lead the robot pose: a shift of ``shift_m`` metres and a turn of ``turn_rad`` radians.
    ``None`` caps that part not at all."""

    shift_m: float | None = None
    turn_rad: float | None = None

    def __post_init__(self) -> None:
        for name, cap in (('shift_m', self.shift_m), ('turn_rad', self.turn_rad)):
            if cap is not None:
                check_finite_positive(cap, name)

    def hold(self, target: geom.Transform3D, robot: geom.Transform3D) -> geom.Transform3D:
        """``target``, with its shift and its turn from ``robot`` each held at the cap, on the way to ``target``."""
        translation, rotation = target.translation, target.rotation
        if self.shift_m is not None:
            distance = float(np.linalg.norm(translation - robot.translation))
            if distance > self.shift_m:
                translation = robot.translation + self.shift_m / distance * (translation - robot.translation)
        if self.turn_rad is not None:
            angle = (robot.rotation.inv * rotation).angle
            if angle > self.turn_rad:
                rotation = robot.rotation.interpolate(rotation, self.turn_rad / angle)
        return geom.Transform3D(translation, rotation)


class HandFilter:
    """A first-order low-pass filter on the pose of one hand, on the shift and on the turn, at ``cutoff_hz``. It lags
    the hand by ``1 / (2 pi cutoff_hz)``. ``step`` skips a pose that is not finite, which would stay in the filter."""

    def __init__(self, cutoff_hz: float):
        check_finite_positive(cutoff_hz, 'cutoff_hz')
        self._time_constant = 1.0 / (2.0 * np.pi * cutoff_hz)
        self._pose: geom.Transform3D | None = None
        self._at_ns = 0

    def reset(self) -> None:
        """Start again at the next pose, as when the headset does not track the hand."""
        self._pose = None

    def step(self, pose: geom.Transform3D, at_ns: int) -> geom.Transform3D | None:
        """The filtered pose after ``pose`` at the instant ``at_ns``, or None before the first finite pose."""
        if not (np.all(np.isfinite(pose.translation)) and np.all(np.isfinite(pose.rotation.as_quat))):
            return self._pose
        if self._pose is None:
            self._pose, self._at_ns = pose.copy(), at_ns
            return self._pose
        dt = max(at_ns - self._at_ns, 0) / 1e9
        self._at_ns = at_ns
        self._pose = self._pose.interpolate(pose, dt / (dt + self._time_constant))
        return self._pose


class OperatorPosition(Enum):
    # map xyz -> zxy
    FRONT = geom.Transform3D(rotation=geom.Rotation.from_quat([0.5, 0.5, 0.5, 0.5]))
    # map xyz -> zxy + flip x and y
    BACK = geom.Transform3D(rotation=geom.Rotation.from_quat([-0.5, -0.5, 0.5, 0.5]))

    def __reduce_ex__(self, proto: object) -> tuple[Any, ...]:
        # A member pickles by its name: a ``Transform3D`` value has no equality to look the member up by.
        return getattr, (type(self), self.name)
