"""Adapt DROID observations at the flange to Spirit's Franka processor and executor."""

from pathlib import Path

import numpy as np
from frankarobot.processing import FrankaProcessor
from inference import SpiritExecutor
from scipy.spatial.transform import Rotation

from . import keys

# Spirit's Franka processor reads the DROID robot state under this name.
_STATE = 'observation.state'


class Policy:
    """Spirit's own Franka conversions around one `SpiritExecutor`.

    The state is DROID's `cartesian_position` and `gripper_position`: the flange pose as xyz and extrinsic xyz Euler
    angles, and the grip closure. Each action is a flange pose in the same form and a binary grip target.
    """

    def __init__(self, checkpoint: Path, *, device: str, used_chunk_size: int, gripper_threshold: float):
        self._processor = FrankaProcessor.from_checkpoint(str(checkpoint), gripper_threshold=gripper_threshold)
        self._executor = SpiritExecutor(str(checkpoint), device)
        horizon = self._executor.policy.config.horizon
        if not 1 <= used_chunk_size <= horizon:
            raise ValueError(f'used_chunk_size must be from 1 to the checkpoint horizon {horizon}')
        self.used_chunk_size = used_chunk_size

    @staticmethod
    def _pose_vector(value) -> np.ndarray:
        pose = np.asarray(value, dtype=np.float64)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError(f'{keys.EE_POSE} must be a finite [x, y, z, qw, qx, qy, qz] pose, got shape {pose.shape}')
        return pose

    @staticmethod
    def _grip(value) -> float:
        grip = np.asarray(value, dtype=np.float64).reshape(-1)
        if grip.shape != (1,) or not 0.0 <= grip[0] <= 1.0:
            raise ValueError(f'{keys.GRIP} must be one value in [0, 1]')
        return float(grip[0])

    def predict(self, observation: dict) -> np.ndarray:
        """The next actions as `[x, y, z, qw, qx, qy, qz, grip]` rows, poses at the flange."""
        task = observation[keys.TASK]
        if not isinstance(task, str) or not task.strip():
            raise ValueError(f'{keys.TASK} must be a nonempty string')
        pose = self._pose_vector(observation[keys.EE_POSE])
        euler = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_euler('xyz')
        state = np.concatenate((pose[:3], euler, [self._grip(observation[keys.GRIP])])).astype(np.float32)
        batch = self._processor.preprocess({**{name: observation[name] for name in keys.CAMERAS}, _STATE: state})
        actions = self._executor.infer(batch, task, embodiment=keys.EMBODIMENT)
        chunk = self._processor.postprocess(actions, batch[_STATE])[: self.used_chunk_size]
        quat = Rotation.from_euler('xyz', chunk[:, 3:6]).as_quat()[:, [3, 0, 1, 2]]
        result = np.concatenate((chunk[:, :3], quat, chunk[:, 6:7]), axis=-1).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError('Spirit returned a non-finite action chunk')
        return result

    def close(self) -> None:
        del self._executor
