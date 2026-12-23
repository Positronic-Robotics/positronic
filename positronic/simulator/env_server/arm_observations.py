"""The arm observations of a remote env: the wire fields of each arm decoded into an ``ArmState`` and a grip."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

import pimm
from positronic import geom, keys
from positronic.drivers.roboarm import RobotStatus, State
from positronic.simulator.env_server import protocol


class ArmState(State, pimm.shared_memory.NumpySMAdapter):
    """The state of an arm with any number of joints, as an env server reports it."""

    def __init__(self, joints: int):
        super().__init__(shape=(2 * joints + 8,), dtype=np.dtype(np.float32))
        self._joints = joints

    def instantiation_params(self) -> tuple[Any, ...]:
        return (self._joints,)

    @property
    def q(self) -> np.ndarray:
        return self.array[: self._joints].copy()

    @property
    def dq(self) -> np.ndarray:
        return self.array[self._joints : 2 * self._joints].copy()

    @property
    def ee_pose(self) -> geom.Transform3D:
        pose = self.array[2 * self._joints : 2 * self._joints + 7].copy()
        return geom.Transform3D(pose[:3], geom.Rotation.from_quat(pose[3:]))

    @property
    def status(self) -> RobotStatus:
        return RobotStatus(int(self.array[-1]))

    def encode(self, q: np.ndarray, dq: np.ndarray, ee_pose: geom.Transform3D, status: RobotStatus) -> None:
        pose_at = 2 * self._joints
        self.array[: self._joints] = q
        self.array[self._joints : pose_at] = dq
        self.array[pose_at : pose_at + 3] = ee_pose.translation
        self.array[pose_at + 3 : pose_at + 7] = ee_pose.rotation.as_quat
        self.array[-1] = status.value


def arm_observations(
    raw_obs: dict[str, Any],
    arms: Sequence[str | None],
    grip_arms: Sequence[str | None],
    measure: Callable[[geom.Transform3D, np.ndarray, str | None], geom.Transform3D],
) -> dict[str, Any]:
    """The arm state of each arm in ``arms``, and the grip of each arm in ``grip_arms``; an arm of None reads and writes
    the bare channels.

    ``measure`` takes the env's pose and joints of an arm and gives the pose at the embodiment's grip site.
    """
    obs: dict[str, Any] = {}
    for arm in arms:
        observed = protocol.ArmObs.decode(raw_obs, arm)
        q = observed.joint_pos.reshape(-1)
        pose = measure(geom.Transform3D(observed.eef_pos, geom.Rotation.from_quat(observed.eef_quat)), q, arm)
        state = ArmState(q.size)
        status = RobotStatus.ERROR if observed.arm_error else RobotStatus.AVAILABLE
        state.encode(q, observed.joint_vel, pose, status)
        obs[keys.arm_channel(keys.ROBOT_STATE, arm)] = state
        if arm in grip_arms:
            obs[keys.arm_channel(keys.GRIP, arm)] = observed.grip
    return obs
