"""The workspace guard of the Trossen WidowX AI arm with its wxai_v0 follower gripper, from ``shared_kinematics``."""

from typing import TYPE_CHECKING

import numpy as np

from positronic.drivers import vendor_import

from .. import keys as roboarm_keys
from ..guard import ArmGuard, Guard, WorkspaceBox, shared_attachments, shared_box, shared_gripper
from ..models import TROSSEN_REST_JOINTS, bundled_trossen_model

if TYPE_CHECKING:
    import shared_kinematics as sk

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
            shared_gripper('wxai_v0_follower', guard),
            shared_attachments(guard.attachments),
            gripper_self_pairs=guard.clip_self_collision,
        )
        if not guard.clip_self_collision:
            no_pairs = sk.SelfCollision([], [], model.self_collision.clearance)
            model = sk.ArmModel(model.chain, model.bodies, no_pairs, model.base_pose)
        self._model = model
        self.set_box(guard.box)

    @staticmethod
    def _sides_past(guard: 'sk.Guard', q: np.ndarray) -> list[str]:
        return sorted({row.side for row in guard.distances(q).planes if row.distance < row.floor})

    def set_box(self, box: WorkspaceBox | None) -> None:
        """Keep the commands inside ``box`` from now on, and start a new report. None keeps the self-collision clip
        only. A box that the arm at rest is past raises ValueError and changes nothing."""
        import shared_kinematics as sk  # noqa: PLC0415

        pose = np.eye(4) if box is None else box.base_pose.as_matrix
        shared = None if box is None else shared_box(box)
        model = sk.ArmModel(self._model.chain, self._model.bodies, self._model.self_collision, pose)
        guard = sk.guard(model, shared)
        if sides := self._sides_past(guard, TROSSEN_REST_JOINTS):
            raise ValueError(f'the arm at rest is past the {", ".join(sides)} side of the workspace box')
        self.take(guard, shared, pose)

    def sides_past(self, q: np.ndarray) -> list[str]:
        """The sides whose floor a part of the arm at ``q`` is past."""
        return self._sides_past(self._guard, q)
