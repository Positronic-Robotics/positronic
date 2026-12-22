"""The state that the driver of a six-joint arm publishes for one arm."""

from typing import Any

import numpy as np

import pimm
from positronic import geom

from . import GuardReport, MotorTemperatures, RobotStatus, State
from .guard import GuardSlots


class SixJointState(State, pimm.shared_memory.NumpySMAdapter):
    """The state of one arm of six joints, as the YAM and Trossen drivers publish it. The motor temperatures are NaN,
    and ``motor_temperatures`` None, from an arm that reads none, such as i2rt's sim chain. The gripper effort is NaN,
    and ``gripper_effort`` None, from an arm that reads no torque of its gripper motor, such as a Trossen arm. The joint
    limit margin is NaN, and ``joint_limit_margin`` None, from a driver that reports none, such as a Trossen arm."""

    Q_OFFSET = 0
    DQ_OFFSET = Q_OFFSET + 6
    EE_POSE_OFFSET = DQ_OFFSET + 6
    STATUS_OFFSET = EE_POSE_OFFSET + 7
    GUARD = GuardSlots(STATUS_OFFSET + 1, 6)
    TEMP_MOS_OFFSET = GUARD.end  # 6 joint motors, then the gripper motor
    TEMP_ROTOR_OFFSET = TEMP_MOS_OFFSET + 7
    GRIPPER_EFFORT_OFFSET = TEMP_ROTOR_OFFSET + 7
    JOINT_LIMIT_MARGIN_OFFSET = GRIPPER_EFFORT_OFFSET + 1
    TOTAL = JOINT_LIMIT_MARGIN_OFFSET + 1

    def __init__(self):
        super().__init__(shape=(SixJointState.TOTAL,), dtype=np.dtype(np.float32))

    def instantiation_params(self) -> tuple[Any, ...]:
        return ()

    @property
    def q(self) -> np.ndarray:
        return self.array[SixJointState.Q_OFFSET : SixJointState.Q_OFFSET + 6].copy()

    @property
    def dq(self) -> np.ndarray:
        return self.array[SixJointState.DQ_OFFSET : SixJointState.DQ_OFFSET + 6].copy()

    @property
    def ee_pose(self) -> geom.Transform3D:
        pose = self.array[SixJointState.EE_POSE_OFFSET : SixJointState.EE_POSE_OFFSET + 7].copy()
        return geom.Transform3D(pose[:3], geom.Rotation.from_quat(pose[3:7]))

    @property
    def status(self) -> RobotStatus:
        return RobotStatus(int(self.array[SixJointState.STATUS_OFFSET]))

    @property
    def guard(self) -> GuardReport | None:
        return SixJointState.GUARD.read(self.array)

    @property
    def motor_temperatures(self) -> MotorTemperatures | None:
        mos = self.array[SixJointState.TEMP_MOS_OFFSET : SixJointState.TEMP_MOS_OFFSET + 7].copy()
        rotor = self.array[SixJointState.TEMP_ROTOR_OFFSET : SixJointState.TEMP_ROTOR_OFFSET + 7].copy()
        return None if np.isnan(mos).any() else MotorTemperatures(mos=mos, rotor=rotor)

    @property
    def gripper_effort(self) -> float | None:
        effort = float(self.array[SixJointState.GRIPPER_EFFORT_OFFSET])
        return None if np.isnan(effort) else effort

    @property
    def joint_limit_margin(self) -> float | None:
        margin = float(self.array[SixJointState.JOINT_LIMIT_MARGIN_OFFSET])
        return None if np.isnan(margin) else margin

    def encode(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ee_pose: geom.Transform3D,
        status: RobotStatus,
        guard: GuardReport | None,
        temperatures: MotorTemperatures | None = None,
        gripper_effort: float | None = None,
        joint_limit_margin: float | None = None,
    ):
        self.array[SixJointState.Q_OFFSET : SixJointState.Q_OFFSET + 6] = q
        self.array[SixJointState.DQ_OFFSET : SixJointState.DQ_OFFSET + 6] = dq
        self.array[SixJointState.EE_POSE_OFFSET : SixJointState.EE_POSE_OFFSET + 3] = ee_pose.translation
        self.array[SixJointState.EE_POSE_OFFSET + 3 : SixJointState.EE_POSE_OFFSET + 7] = ee_pose.rotation.as_quat
        self.array[SixJointState.STATUS_OFFSET] = status.value
        SixJointState.GUARD.write(self.array, guard)
        mos, rotor = (np.nan, np.nan) if temperatures is None else (temperatures.mos, temperatures.rotor)
        self.array[SixJointState.TEMP_MOS_OFFSET : SixJointState.TEMP_MOS_OFFSET + 7] = mos
        self.array[SixJointState.TEMP_ROTOR_OFFSET : SixJointState.TEMP_ROTOR_OFFSET + 7] = rotor
        self.array[SixJointState.GRIPPER_EFFORT_OFFSET] = np.nan if gripper_effort is None else gripper_effort
        self.array[SixJointState.JOINT_LIMIT_MARGIN_OFFSET] = (
            np.nan if joint_limit_margin is None else joint_limit_margin
        )
