"""The workspace guard of one YAM arm: the box of the rig and the self pairs, from ``shared_kinematics``."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from positronic import geom
from positronic.drivers import vendor_import
from positronic.drivers.roboarm import keys as roboarm_keys

from ..models import bundled_yam_model

if TYPE_CHECKING:
    import shared_kinematics as sk  # pyright: ignore[reportMissingImports]

_ARM_TABLE = 'yam'
_GRIPPER_TABLE = 'linear_4310'
_HINT = 'Re-run with the yam extra:\n  uv run --locked --extra yam ...\n'
# The clearance of each fingertip pad from each side, and of each other part
PAD_MARGIN_M = 0.005
RIGID_MARGIN_M = 0.010


def yam_box(
    sides: Sequence['sk.Side'], pad_margin_m: float = PAD_MARGIN_M, rigid_margin_m: float = RIGID_MARGIN_M
) -> 'sk.Box':
    """The box of ``sides`` with the clearance of each fingertip pad and of each other part, in m.

    A rig with more sag or a less exact measure of its sides sets larger clearances.
    """
    with vendor_import('shared_kinematics', 'the YAM guard', hint=_HINT):
        import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    return sk.Box(sides=list(sides), pad_margin=pad_margin_m, margin=rigid_margin_m)


class YamGuard:
    """Keeps the commands of one YAM arm inside ``box`` and its links clear of each other.

    ``base_pose`` places the arm base in the frame of the box, as it places it in the world frame of the driver.
    """

    def __init__(self, box: 'sk.Box', base_pose: geom.Transform3D):
        with vendor_import('shared_kinematics', 'the YAM guard', hint=_HINT):
            import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        pose = np.eye(4)
        pose[:3, :3] = base_pose.rotation.as_rotation_matrix
        pose[:3, 3] = base_pose.translation
        model = sk.load_arm(
            bundled_yam_model()[roboarm_keys.URDF],
            sk.arm_table(_ARM_TABLE),
            sk.gripper_table(_GRIPPER_TABLE),
            base_pose=pose,
            gripper_self_pairs=True,
        )
        self._guard = sk.guard(model, box)

    def clip(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        """The joints on the straight move from ``q_from`` toward ``q_to`` where the first check stops it."""
        return np.asarray(self._guard.clip(q_from, q_to).q, dtype=np.float64)

    def step(self, sent: np.ndarray, read: np.ndarray, target: np.ndarray, dt: float) -> np.ndarray:
        """The joints to send in a tick of ``dt`` toward ``target``, from the joints ``sent`` last.

        The step slows near a side at the joints sent and at the joints read, so a joint that sags past a floor does
        not step farther out.
        """
        clipped = self.clip(sent, target)
        step = clipped - sent
        if not np.any(step):
            return clipped
        scale = min(self._guard.speed_scale(sent, step, dt).s, self._guard.speed_scale(read, step, dt).s)
        return sent + scale * step
