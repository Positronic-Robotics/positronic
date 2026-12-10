"""The workspace guard of one YAM arm: the box of the rig and the self pairs, from ``shared_kinematics``, and the
arm-to-arm guard of a pair of arms."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

import pimm
from positronic import geom
from positronic.drivers import vendor_import
from positronic.drivers.roboarm import BoxSide, GuardReport
from positronic.drivers.roboarm import keys as roboarm_keys

from ..guard import GuardTally, bounds_hash, workspace_bounds_meta
from ..models import bundled_yam_model
from .arm_to_arm import ArmToArm, Claim, ProposalOutcome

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


Segment = tuple[np.ndarray, np.ndarray]


class YamGuard:
    """Keeps the commands of one YAM arm inside ``box`` and its links clear of each other. With a side in ``box``, it
    keeps the ``GuardReport`` of the run.

    ``base_pose`` places the arm base in the frame of the box, as it places it in the world frame of the driver. A side
    whose name is not a ``BoxSide`` raises ValueError.
    """

    # The claims sweep with fewer capsules than the checks of one arm
    _CLAIM_SPACING_M = 0.02
    _CLAIM_SAMPLES = 16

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
        self._model = model
        self._guard = sk.guard(model, box)
        self._sweeps = sk.guard(
            model, None, sk.GuardParams(swept_spacing=self._CLAIM_SPACING_M, max_swept_samples=self._CLAIM_SAMPLES)
        )
        self._world_capsules = sk.WorldCapsule
        self._others: tuple[list[np.ndarray], list[list[sk.WorldCapsule]]] = ([], [])
        if unknown := [side.name for side in box.sides if side.name not in {name.value for name in BoxSide}]:
            raise ValueError(f'the sides {unknown} are not box sides; name each by a BoxSide: {[*map(str, BoxSide)]}')
        self._tally = GuardTally() if box.sides else None
        planes = box.planes()
        self._bounds_meta = workspace_bounds_meta(planes, pose, bounds_hash(planes, pose)) if planes else None

    @property
    def report(self) -> GuardReport | None:
        """The report since the guard was built; None with no side."""
        return None if self._tally is None else self._tally.report

    @property
    def bounds_meta(self) -> dict[str, Any] | None:
        """The box as the arm meta key ``roboarm_keys.WORKSPACE_BOUNDS`` holds it; None with no side."""
        return self._bounds_meta

    def record_depth(self, q: np.ndarray) -> None:
        """Keep, per side, the deepest pass of a bounded part past its floor at the joints ``q``."""
        if self._tally is not None:
            self._tally.record_depth(self._guard.distances(q))

    def _bodies(self, others: Sequence[np.ndarray]) -> list[list['sk.WorldCapsule']]:
        """``others`` as the other bodies of ``shared_kinematics``; the last ones are kept, as they seldom change."""
        held, bodies = self._others
        if len(held) != len(others) or any(a is not b for a, b in zip(held, others, strict=True)):
            bodies = [[self._world_capsules(row[:3], row[3:6], row[6]) for row in other] for other in others]
            self._others = (list(others), bodies)
        return bodies

    def clip(self, q_from: np.ndarray, q_to: np.ndarray, others: Sequence[np.ndarray] = ()) -> np.ndarray:
        """The joints on the straight move from ``q_from`` toward ``q_to`` where the first check stops it.

        ``others`` are capsule sets of other bodies, as ``arm_to_arm`` gives them.
        """
        return np.asarray(self._guard.clip(q_from, q_to, self._bodies(others)).q, dtype=np.float64)

    def commit(
        self, q_from: np.ndarray, q_to: np.ndarray, others: Sequence[np.ndarray] = (), *, count: bool = True
    ) -> np.ndarray:
        """``clip`` for the target of a move that the arm takes: the report keeps the target, and with ``count``
        counts the cut."""
        clip = self._guard.clip(q_from, q_to, self._bodies(others))
        if self._tally is None:
            return np.asarray(clip.q, dtype=np.float64)
        return self._tally.commit(q_to, clip, count=count)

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

    def tracker(
        self,
        fk: Callable[[np.ndarray], geom.Transform3D],
        max_speed_rad_s: float,
        max_accel_rad_s2: float,
        max_dt: float,
    ) -> 'YamTracker':
        """A tracker of streamed targets on this guard, at the caps of each joint. Its tool is the frame of ``fk``, in
        the arm-base frame; a late tick counts ``max_dt`` s at most."""
        with vendor_import('shared_kinematics', 'the YAM tracker', hint=_HINT):
            import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        flange = self._model.chain.find(sk.arm_table(_ARM_TABLE).flange)
        # The frame of ``fk`` is fixed to the flange: any joints give the same offset
        joints = np.zeros(len(sk.arm_table(_ARM_TABLE).joints))
        tool = np.linalg.inv(sk.ReachSolver(self._guard, flange).tool_pose(joints)) @ fk(joints).as_matrix
        count = len(joints)
        params = sk.TrackParams(
            max_speed=np.full(count, max_speed_rad_s), max_accel=np.full(count, max_accel_rad_s2), max_dt=max_dt
        )
        return YamTracker(sk.Tracker(self._guard, flange, tool, params), self._bodies, self._tally)

    def swept(self, segments: Sequence[Segment], grow_m: float) -> np.ndarray:
        """Capsules that hold each part of the arm over each straight joint move of ``segments``, grown by ``grow_m``,
        in the ``arm_to_arm`` rows."""
        rows = [
            [*c.a, *c.b, c.radius + grow_m]
            for q_from, q_to in segments
            for c in self._sweeps.swept_capsules(q_from, q_to)
        ]
        return np.array(rows, dtype=np.float64).reshape(-1, 7)


StreamTarget = np.ndarray | geom.Transform3D  # joints, or a pose of the tool in the arm-base frame


class YamTracker:
    """Follows the streamed targets of one YAM arm with the tracker of ``shared_kinematics``. It never refuses a
    target, and keeps the posture of the arm. Where a target is out of reach, the arm holds still. With a side in the
    box, the report of the guard counts what the tracker meets."""

    def __init__(
        self,
        tracker: 'sk.Tracker',
        bodies: Callable[[Sequence[np.ndarray]], list[list['sk.WorldCapsule']]],
        tally: GuardTally | None,
    ):
        with vendor_import('shared_kinematics', 'the YAM tracker', hint=_HINT):
            import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        self._tracker, self._bodies, self._tally = tracker, bodies, tally
        self._joint_target, self._pose_target = sk.JointTarget, sk.PoseTarget

    def reset(self, q: np.ndarray) -> None:
        """Start the next step from the joints ``q`` at rest."""
        self._tracker.reset(q)

    def step(
        self, target: StreamTarget, read: np.ndarray, dt: float, others: Sequence[np.ndarray] = (), *, fresh: bool
    ) -> 'sk.TrackStep':
        """The joints to send in a tick of ``dt`` toward ``target``, from the joints sent last and the joints ``read``.
        ``others`` are capsule sets of other bodies, as ``arm_to_arm`` gives them; ``fresh`` marks a new target."""
        if isinstance(target, np.ndarray):
            goal = self._joint_target(target)
        else:
            goal = self._pose_target(target.as_matrix)
        step = self._tracker.step(goal, read, dt, self._bodies(others))
        if self._tally is not None:
            self._tally.track(step, fresh=fresh)
        return step


@dataclass(frozen=True)
class SharedSpace:
    """The arm shares its work space with one other arm: it moves only inside a claim that the other arm grants.

    Where both arms propose the same space at once, the arm that ``wins_ties`` takes it. A blocking move waits at most
    ``grant_timeout_s`` for the other arm to grant its claim.
    """

    wins_ties: bool
    arm_gap_m: float = 0.03  # the least gap between the commanded parts of two arms
    claim_slack_m: float = 0.01  # how far a commanded part may leave the moves of its claim
    grant_timeout_s: float = 5.0


class ArmToArmGuard:
    """Keeps the commands of one arm inside its claim, and sends the claim to the other arm.

    The claim holds the moves from the joints read to the joints sent and on to the goal, each part grown by half of
    ``SharedSpace.arm_gap_m`` and by ``SharedSpace.claim_slack_m``. A command that leaves the claim waits at the joints
    sent, while the arm proposes the claim of its next move to the other arm.
    """

    # The arm sends its claim at each change and at least this often, so a lost message comes again
    RESEND_S = 0.1
    # The arm shrinks its claim at most this often while it moves inside it
    SHRINK_S = 0.1

    def __init__(
        self,
        guard: YamGuard,
        shared: SharedSpace,
        run: int,
        out: pimm.SignalEmitter[Claim],
        other: pimm.SignalReceiver[Claim],
        clock: pimm.Clock,
    ):
        self._guard, self.shared, self._run = guard, shared, run
        self.space: ArmToArm | None = None  # None until the first command, which gives the joints of the arm
        self._out, self._other, self._clock = out, other, clock
        self._sent_at = self._shrunk_at = -np.inf

    def take_other_claim(self) -> list[np.ndarray]:
        """Take the newest message of the other arm, and return the space that the arm keeps clear."""
        if self.space is None:
            return []
        message = self._other.read()
        self.space.receive(None if message is None else message.data)
        return self.space.others()

    def _claim(self, read: np.ndarray, sent: np.ndarray, goal: np.ndarray) -> np.ndarray:
        return self._guard.swept(
            [(read, sent), (sent, goal), (read, goal)], self.shared.arm_gap_m / 2 + self.shared.claim_slack_m
        )

    def _space(self, sent: np.ndarray, read: np.ndarray) -> ArmToArm:
        if self.space is None:
            self.space = ArmToArm(self._claim(read, sent, sent), run=self._run, wins_ties=self.shared.wins_ties)
            self.take_other_claim()
        return self.space

    def _send(self, space: ArmToArm, now: float) -> None:
        if space.changed or now - self._sent_at >= self.RESEND_S:
            self._out.emit(space.message())
            self._sent_at = now

    def admit(self, sent: np.ndarray, read: np.ndarray, joints: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """The joints to send: ``joints`` where the move to them from ``sent`` stays inside the claim, else ``sent``.

        Where the move leaves the claim, propose the claim of the move to ``goal``, or to ``joints`` where the other arm
        holds part of the way to ``goal``.
        """
        space, now = self._space(sent, read), self._clock.now()
        self.take_other_claim()
        moves = self.holds_move(sent, joints)
        if not moves and space.proposal is None:
            for target in (goal, joints):
                if space.propose(self._claim(read, sent, target)) is not ProposalOutcome.REFUSED:
                    break
        elif moves and now - self._shrunk_at >= self.SHRINK_S:
            space.shrink(self._guard.swept([(read, joints), (joints, goal)], self.shared.arm_gap_m / 2))
            self._shrunk_at = now
        self._send(space, now)
        return joints if moves else sent

    def holds_move(self, sent: np.ndarray, goal: np.ndarray) -> bool:
        """Whether the claim holds the move from ``sent`` to ``goal``, with no proposal open."""
        space = self.space
        return (
            space is not None
            and space.proposal is None
            and space.holds(self._guard.swept([(sent, goal)], self.shared.arm_gap_m / 2))
        )

    def claim_move(self, sent: np.ndarray, read: np.ndarray, goal: np.ndarray) -> None:
        """Take the newest message of the other arm, propose the claim of the move from ``sent`` to ``goal`` where the
        claim does not hold it, and send the claim."""
        space = self._space(sent, read)
        self.take_other_claim()
        if not self.holds_move(sent, goal) and space.proposal is None:
            space.propose(self._claim(read, sent, goal))
        self._send(space, self._clock.now())

    def finish(self) -> None:
        """Send the final claim: the arm does not move again in this run."""
        if self.space is not None:
            self.space.finish()
            self._send(self.space, self._clock.now())
