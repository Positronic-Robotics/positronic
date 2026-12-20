"""Fakes for the ``roboarm`` interfaces, for tests that drive an arm without a driver."""

import numpy as np

import pimm
from positronic import geom
from positronic.drivers.roboarm import GuardReport, JointBrakeReport, RobotStatus, State


class StopFlag(pimm.SignalReceiver[bool]):
    """``should_stop`` under the test's control."""

    def __init__(self):
        self.stopped = False

    def read(self) -> pimm.Message[bool]:
        return pimm.Message(self.stopped)


class FakeRobotState(State):
    """A ``State`` over the values it is given, copied on read so a caller cannot reach the arrays
    a producer keeps emitting from."""

    def __init__(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ee_pose: geom.Transform3D,
        status: RobotStatus,
        ee_wrench: np.ndarray | None = None,
        guard: GuardReport | None = None,
        joint_brake: JointBrakeReport | None = None,
        fault_counts: np.ndarray | None = None,
    ) -> None:
        self._q = q
        self._dq = dq
        self._ee_pose = ee_pose
        self._status = status
        self._ee_wrench = ee_wrench
        self._guard = guard
        self._joint_brake = joint_brake
        self._fault_counts = fault_counts

    @property
    def q(self) -> np.ndarray:
        return self._q.copy()

    @property
    def dq(self) -> np.ndarray:
        return self._dq.copy()

    @property
    def ee_pose(self) -> geom.Transform3D:
        return geom.Transform3D(translation=self._ee_pose.translation.copy(), rotation=self._ee_pose.rotation)

    @property
    def status(self) -> RobotStatus:
        return self._status

    @property
    def ee_wrench(self) -> np.ndarray | None:
        return None if self._ee_wrench is None else self._ee_wrench.copy()

    @property
    def guard(self) -> GuardReport | None:
        return self._guard

    @property
    def joint_brake(self) -> JointBrakeReport | None:
        return self._joint_brake

    @property
    def fault_counts(self) -> np.ndarray | None:
        return self._fault_counts


def make_robot_state(translation, joints, status: RobotStatus = RobotStatus.AVAILABLE) -> FakeRobotState:
    """A stationary arm at ``translation`` with identity rotation: zero joint velocity throughout."""
    translation = np.asarray(translation, dtype=np.float32)
    joints = np.asarray(joints, dtype=np.float32)
    pose = geom.Transform3D(translation=translation, rotation=geom.Rotation.identity)
    return FakeRobotState(joints, np.zeros_like(joints), pose, status)
