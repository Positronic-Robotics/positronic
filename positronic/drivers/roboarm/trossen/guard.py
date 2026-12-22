"""The workspace guard of the Trossen WidowX AI arm with its wxai_v0 follower gripper, from ``shared_kinematics``."""

from typing import TYPE_CHECKING

import numpy as np

from positronic.drivers import vendor_import

from .. import keys as roboarm_keys
from ..guard import ArmGuard, Guard, WorkspaceBox, refuse_box_past_rest, shared_attachments, shared_box
from ..models import TROSSEN_REST_JOINTS, bundled_trossen_model

if TYPE_CHECKING:
    pass

_HINT = 'Re-run with the trossen extra:\n  uv run --locked --extra trossen ...\n'


class TrossenGuard(ArmGuard):
    """Keeps the commands of the arm inside the box of ``guard``, and its parts clear of each other where
    ``guard.clip_self_collision`` is on. The box places the arm base in the rig frame. With a box, it keeps the
    ``GuardReport`` since it took the box. A box that the arm at ``TROSSEN_REST_JOINTS`` is past raises ValueError."""

    def __init__(self, guard: Guard):
        super().__init__()
        with vendor_import('shared_kinematics', 'the Trossen guard', hint=_HINT):
            import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        model = sk.load_arm(
            bundled_trossen_model()[roboarm_keys.URDF],
            sk.arm_table('wxai'),
            sk.gripper_table('wxai_v0_follower'),
            shared_attachments(guard.attachments),
            gripper_self_pairs=guard.clip_self_collision,
        )
        if not guard.clip_self_collision:
            no_pairs = sk.SelfCollision([], [], model.self_collision.clearance)
            model = sk.ArmModel(model.chain, model.bodies, no_pairs, model.base_pose)
        self._model = model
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
