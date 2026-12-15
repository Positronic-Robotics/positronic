"""The workspace guard of the Trossen WidowX AI arm with its wxai_v0 follower gripper, from ``shared_kinematics``."""

from typing import TYPE_CHECKING, Any

import numpy as np

from positronic.drivers import vendor_import

from .. import GuardReport
from .. import keys as roboarm_keys
from ..guard import Guard, GuardTally, WorkspaceBox, bounds_hash, shared_attachments, shared_box, workspace_bounds_meta
from ..models import TROSSEN_REST_JOINTS, bundled_trossen_model

if TYPE_CHECKING:
    import shared_kinematics as sk

_HINT = 'Re-run with the trossen extra:\n  uv run --locked --extra trossen ...\n'


class TrossenGuard:
    """Keeps the commands of the arm inside the box of ``guard``, and its parts clear of each other where
    ``guard.clip_self_collision`` is on. The box places the arm base in the rig frame. With a box, it keeps the
    ``GuardReport`` since it took the box. A box that the arm at ``TROSSEN_REST_JOINTS`` is past raises ValueError."""

    def __init__(self, guard: Guard):
        with vendor_import('shared_kinematics', 'the Trossen guard', hint=_HINT):
            import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        model = sk.load_arm(
            bundled_trossen_model()[roboarm_keys.URDF],
            sk.arm_table('wxai'),
            sk.gripper_table('wxai_v0_follower'),
            shared_attachments(guard),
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
        self._guard: sk.Guard = guard
        self._tally = None if box is None else GuardTally()
        self._bounds_meta = None
        if shared is not None:
            planes, speed, cap = shared.planes(), shared.touch_speed, shared.press_cap
            self._bounds_meta = workspace_bounds_meta(planes, pose, speed, cap, bounds_hash(planes, pose, speed, cap))

    @property
    def report(self) -> GuardReport | None:
        """The report since the guard took its box; None with no box."""
        return None if self._tally is None else self._tally.report

    @property
    def bounds_meta(self) -> dict[str, Any] | None:
        """The box as the arm meta key ``roboarm_keys.WORKSPACE_BOUNDS`` holds it; None with no box."""
        return self._bounds_meta

    def record_depth(self, q: np.ndarray) -> None:
        """Keep, per side, the deepest pass of a bounded part past its floor at the joints ``q``."""
        if self._tally is not None:
            self._tally.record_depth(self._guard.distances(q))

    def sides_past(self, q: np.ndarray) -> list[str]:
        """The sides whose floor a part of the arm at ``q`` is past."""
        return self._sides_past(self._guard, q)

    def clip(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        """The joints on the straight move from ``q_from`` toward ``q_to`` where the first check stops it."""
        return np.asarray(self._guard.clip(q_from, q_to).q, dtype=np.float64)

    def commit(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        """``clip`` for the target of a move that the arm takes: the report counts the cut and keeps the target."""
        clip = self._guard.clip(q_from, q_to)
        return np.asarray(clip.q, dtype=np.float64) if self._tally is None else self._tally.commit(q_to, clip)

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
