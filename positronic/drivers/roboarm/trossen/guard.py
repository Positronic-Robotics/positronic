"""The workspace guard of the Trossen WidowX AI arm with its wxai_v0 follower gripper, from ``shared_kinematics``."""

import numpy as np

from positronic.drivers import vendor_import

from .. import keys as roboarm_keys
from ..guard import (
    ArmGuard,
    Guard,
    JointSpring,
    WorkspaceBox,
    refuse_box_past_rest,
    shared_arm,
    shared_box,
    shared_gripper,
)
from ..models import TROSSEN_REST_JOINTS, bundled_trossen_model

_HINT = 'Re-run with the trossen extra:\n  uv run --locked --extra trossen ...\n'


class TrossenGuard(ArmGuard):
    """Keeps the commands of the arm inside the box of ``guard``, and its parts clear of each other where
    ``guard.clip_self_collision`` is on. The box places the arm base in the rig frame. With a box, it keeps the
    ``GuardReport`` since it took the box. A box that the arm at ``TROSSEN_REST_JOINTS`` is past raises ValueError.

    The pads use the allowance of the box in streamed steps only, where ``step`` limits their press. They stop at each
    side in a move that the controller plans, and in each move until ``set_joint_stiffness`` gives a joint stiffness."""

    def __init__(self, guard: Guard):
        super().__init__()
        with vendor_import('shared_kinematics', 'the Trossen guard', hint=_HINT):
            import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        self._model = shared_arm(
            bundled_trossen_model()[roboarm_keys.URDF],
            sk.arm_table('wxai'),
            shared_gripper('wxai_v0_follower', guard),
            guard.attachments,
            clip_self_collision=guard.clip_self_collision,
        )
        self._stiffness: np.ndarray | None = None
        self.set_box(guard.box)

    def set_box(self, box: WorkspaceBox | None) -> None:
        """Keep the commands inside ``box`` from now on, and start a new report. None keeps the self-collision clip
        only. A box that the arm at rest is past raises ValueError and changes nothing."""
        import shared_kinematics as sk  # noqa: PLC0415

        pose = np.eye(4) if box is None else box.base_pose.as_matrix
        shared = None if box is None else shared_box(box)
        model = sk.ArmModel(self._model.chain, self._model.bodies, self._model.self_collision, pose)
        guard = sk.guard(model, shared)
        refuse_box_past_rest(guard, TROSSEN_REST_JOINTS)
        self.take(guard, shared, pose)

    def set_joint_stiffness(self, stiffness: np.ndarray | None) -> None:
        """Limit the press of the pads with the joint ``stiffness`` of the controller, in Nm/rad. With None, the pads
        stop at each side."""
        self._stiffness = stiffness
        self.let_pads_press(stiffness is not None)

    def spring(self, compensation_efforts: np.ndarray) -> JointSpring | None:
        """The joint spring under the weight that ``compensation_efforts``, in Nm, would hold. The controller does not
        add them in position mode, so the arm hangs under the joints sent."""
        if self._stiffness is None:
            return None
        return JointSpring(self._stiffness, sag=-compensation_efforts / self._stiffness)
