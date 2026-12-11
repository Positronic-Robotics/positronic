"""The state that the YAM driver publishes for one arm."""

from typing import Any

import numpy as np

import pimm
from positronic import geom

from .. import GuardReport, MotorTemperatures, RobotStatus, State
from ..guard import GuardSlots


class YamState(State, pimm.shared_memory.NumpySMAdapter):
    """The state of one YAM arm. The motor temperatures are NaN, and ``motor_temperatures`` None, from a chain that
    reads none, such as i2rt's sim chain."""

    Q_OFFSET = 0
    DQ_OFFSET = Q_OFFSET + 6
    EE_POSE_OFFSET = DQ_OFFSET + 6
    STATUS_OFFSET = EE_POSE_OFFSET + 7
    GUARD = GuardSlots(STATUS_OFFSET + 1, 6)
    TEMP_MOS_OFFSET = GUARD.end  # 6 joint motors, then the gripper motor
    TEMP_ROTOR_OFFSET = TEMP_MOS_OFFSET + 7
    JOINT_LIMIT_MARGIN_OFFSET = TEMP_ROTOR_OFFSET + 7
    TOTAL = JOINT_LIMIT_MARGIN_OFFSET + 1

    def __init__(self):
        super().__init__(shape=(YamState.TOTAL,), dtype=np.dtype(np.float32))

    def instantiation_params(self) -> tuple[Any, ...]:
        return ()

    @property
    def q(self) -> np.ndarray:
        return self.array[YamState.Q_OFFSET : YamState.Q_OFFSET + 6].copy()

    @property
    def dq(self) -> np.ndarray:
        return self.array[YamState.DQ_OFFSET : YamState.DQ_OFFSET + 6].copy()

    @property
    def ee_pose(self) -> geom.Transform3D:
        pose = self.array[YamState.EE_POSE_OFFSET : YamState.EE_POSE_OFFSET + 7].copy()
        return geom.Transform3D(pose[:3], geom.Rotation.from_quat(pose[3:7]))

    @property
    def status(self) -> RobotStatus:
        return RobotStatus(int(self.array[YamState.STATUS_OFFSET]))

    @property
    def guard(self) -> GuardReport | None:
        return YamState.GUARD.read(self.array)

    @property
    def motor_temperatures(self) -> MotorTemperatures | None:
        mos = self.array[YamState.TEMP_MOS_OFFSET : YamState.TEMP_MOS_OFFSET + 7].copy()
        rotor = self.array[YamState.TEMP_ROTOR_OFFSET : YamState.TEMP_ROTOR_OFFSET + 7].copy()
        return None if np.isnan(mos).any() else MotorTemperatures(mos=mos, rotor=rotor)

    @property
    def joint_limit_margin(self) -> float | None:
        margin = float(self.array[YamState.JOINT_LIMIT_MARGIN_OFFSET])
        return None if np.isnan(margin) else margin

    def encode(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ee_pose: geom.Transform3D,
        status: RobotStatus,
        guard: GuardReport | None,
        temperatures: MotorTemperatures | None = None,
        joint_limit_margin: float | None = None,
    ):
        self.array[YamState.Q_OFFSET : YamState.Q_OFFSET + 6] = q
        self.array[YamState.DQ_OFFSET : YamState.DQ_OFFSET + 6] = dq
        self.array[YamState.EE_POSE_OFFSET : YamState.EE_POSE_OFFSET + 3] = ee_pose.translation
        self.array[YamState.EE_POSE_OFFSET + 3 : YamState.EE_POSE_OFFSET + 7] = ee_pose.rotation.as_quat
        self.array[YamState.STATUS_OFFSET] = status.value
        YamState.GUARD.write(self.array, guard)
        mos, rotor = (np.nan, np.nan) if temperatures is None else (temperatures.mos, temperatures.rotor)
        self.array[YamState.TEMP_MOS_OFFSET : YamState.TEMP_MOS_OFFSET + 7] = mos
        self.array[YamState.TEMP_ROTOR_OFFSET : YamState.TEMP_ROTOR_OFFSET + 7] = rotor
        self.array[YamState.JOINT_LIMIT_MARGIN_OFFSET] = np.nan if joint_limit_margin is None else joint_limit_margin
