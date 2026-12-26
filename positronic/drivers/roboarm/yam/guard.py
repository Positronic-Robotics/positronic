"""The workspace guard of one YAM arm: the box of the rig and the self pairs, from ``shared_kinematics``, and the
arm-to-arm guard of a pair of arms."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

import pimm
from positronic import geom
from positronic.drivers import vendor_import
from positronic.drivers.roboarm import BoxSide
from positronic.drivers.roboarm import keys as roboarm_keys

from ..arm_to_arm import ArmParts
from ..guard import ArmGuard, Attachment, refuse_box_past_rest, shared_arm
from ..models import YAM_PARK_JOINTS, bundled_yam_model
from .arm_to_arm import ArmToArm, Claim, ProposalOutcome

if TYPE_CHECKING:
    import shared_kinematics as sk  # pyright: ignore[reportMissingImports]

_ARM_TABLE = 'yam'
_GRIPPER_TABLE = 'linear_4310'
_HINT = 'Re-run with the yam extra:\n  uv run --locked --extra yam ...\n'
# The clearance of each fingertip pad from each side, and of each other part
PAD_MARGIN_M = 0.0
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

# At the 2.0 of `shared_kinematics`, the fingers reach the desk about 1 s later, after a gripper that a policy closes.
# From 6.0 on, an arm that follows its setpoint 0.09 s late passes the desk after a move at full speed.
SLIDE_APPROACH_PER_S = 4.0


class YamGuard(ArmGuard):
    """Keeps the commands of one YAM arm inside ``box``, and its parts clear of each other where
    ``clip_self_collision`` is on. With a side in ``box``, it keeps the ``GuardReport`` since it took the box.

    ``base_pose`` places the arm base in the frame of the box, as it places it in the world frame of the driver.
    ``attachments`` join the box, the self pairs and the claims. Each pad stops at each side until ``let_pads_press``.
    With ``slide_along_sides``, a side of each box takes only the part of a move toward it, so the arm goes on along it,
    and a part nears a side at most at ``slide_approach_per_s`` times its distance to the side; None is
    ``SLIDE_APPROACH_PER_S``. With ``slide_along_own_links``, a self pair at its limit also takes only the part of a
    move toward it. It needs ``slide_along_sides``, whose step keeps the joint bounds and the obstacles of a turned
    move.
    A side whose name is not a ``BoxSide``, a box that the arm at ``YAM_PARK_JOINTS`` is past, or without
    ``slide_along_sides`` a box whose ``side_rule`` is ``toward_part`` or ``slide_along_own_links``, raises
    ValueError.
    """

    # The claims sweep with fewer capsules than the checks of one arm
    _CLAIM_SPACING_M = 0.02
    _CLAIM_SAMPLES = 16

    def __init__(
        self,
        box: 'sk.Box',
        base_pose: geom.Transform3D,
        attachments: Sequence[Attachment] = (),
        clip_self_collision: bool = True,
        slide_along_sides: bool = False,
        slide_approach_per_s: float | None = None,
        slide_along_own_links: bool = False,
    ):
        super().__init__()
        if slide_along_own_links and not slide_along_sides:
            raise ValueError('slide_along_own_links needs slide_along_sides; set both on the arm')
        with vendor_import('shared_kinematics', 'the YAM guard', hint=_HINT):
            import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        pose = base_pose.as_matrix
        model = shared_arm(
            bundled_yam_model()[roboarm_keys.URDF],
            sk.arm_table(_ARM_TABLE),
            sk.gripper_table(_GRIPPER_TABLE),
            attachments,
            clip_self_collision=clip_self_collision,
            base_pose=pose,
        )
        self.clip_self_collision, self.slide_along_sides = clip_self_collision, slide_along_sides
        self.slide_approach_per_s = SLIDE_APPROACH_PER_S if slide_approach_per_s is None else slide_approach_per_s
        self.slide_along_own_links = slide_along_own_links
        self._model, self._pose = model, pose
        self._sweeps = sk.guard(
            model, None, sk.GuardParams(swept_spacing=self._CLAIM_SPACING_M, max_swept_samples=self._CLAIM_SAMPLES)
        )
        self.set_box(box)

    def set_box(self, box: 'sk.Box') -> None:
        """Keep the commands inside ``box`` from now on, and start a new report. A box that the guard refuses, or that
        the arm at park is past, raises ValueError and changes nothing."""
        with vendor_import('shared_kinematics', 'the YAM guard', hint=_HINT):
            import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        if unknown := [side.name for side in box.sides if side.name not in {name.value for name in BoxSide}]:
            raise ValueError(f'the sides {unknown} are not box sides; name each by a BoxSide: {[*map(str, BoxSide)]}')
        if box.side_rule == 'toward_part' and not self.slide_along_sides:
            raise ValueError('the box slides along its sides (side_rule toward_part); set slide_along_sides on the arm')
        params = None
        if self.slide_along_sides:
            box = box.model_copy(update={'side_rule': 'toward_part'})
            params = sk.GuardParams(approach_gain=self.slide_approach_per_s, self_slides=self.slide_along_own_links)
        guard = sk.guard(self._model, box, params)
        refuse_box_past_rest(guard, YAM_PARK_JOINTS)
        self.take(guard, box, self._pose)

    def swept(self, segments: Sequence[Segment], grow_m: float) -> np.ndarray:
        """Capsules that hold each part of the arm over each straight joint move of ``segments``, grown by ``grow_m``,
        in the ``arm_to_arm`` rows."""
        capsules = [c for q_from, q_to in segments for c in self._sweeps.swept_capsules(q_from, q_to)]
        rows = np.empty((len(capsules), 7))
        rows[:, :3] = np.reshape([c.a for c in capsules], (-1, 3))
        rows[:, 3:6] = np.reshape([c.b for c in capsules], (-1, 3))
        rows[:, 6] = [c.radius + grow_m for c in capsules]
        return rows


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


# The gripper for the arm-to-arm guard, in the axes of the flange: the ends of each capsule and its radius, in m. They
# hold the meshes tighter than the gripper table, whose one capsule per finger reaches 2 cm past the finger. The finger
# capsules hold both fingers at every opening.
_HOUSING = (
    ((0.0, 0.0336, -0.0494), (0.0, -0.0347, -0.0479), 0.0369),
    ((0.0, 0.0, -0.0083), (0.0, 0.0, -0.0083), 0.0352),
)
_FINGERS = (
    ((0.0004, -0.0458, -0.1163), (0.0, -0.0115, -0.1186), 0.0302),
    ((-0.0189, 0.028, -0.0721), (-0.0167, -0.0473, -0.0763), 0.0318),
    ((0.0138, -0.0152, -0.0841), (0.0174, -0.0561, -0.0784), 0.0273),
    ((-0.0009, 0.0439, -0.1157), (-0.0001, 0.0142, -0.1188), 0.0312),
    ((-0.0139, 0.0119, -0.0837), (-0.013, 0.0573, -0.0815), 0.0257),
    ((0.0194, -0.0331, -0.0743), (0.0187, 0.0505, -0.0764), 0.0308),
)


def yam_parts(base_pose: geom.Transform3D, attachments: Sequence[Attachment]) -> ArmParts:
    """The parts of a YAM arm at ``base_pose`` in the world frame, with its ``attachments``."""
    with vendor_import('shared_kinematics', 'the arm-to-arm guard', hint=_HINT):
        import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        from shared_kinematics.tables import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
            MountedCapsule,
        )

    arm, gripper = sk.arm_table(_ARM_TABLE), sk.gripper_table(_GRIPPER_TABLE)
    capsules = [
        MountedCapsule(name=f'{part}_{i}', a=a, b=b, radius=radius)
        for part, rows in (('housing', _HOUSING), ('fingers', _FINGERS))
        for i, (a, b, radius) in enumerate(rows)
    ]
    model = shared_arm(
        bundled_yam_model()[roboarm_keys.URDF],
        arm,
        gripper.model_copy(update={'capsules': capsules}),
        attachments,
        clip_self_collision=False,
        base_pose=base_pose.as_matrix,
    )
    first_finger = len(arm.capsules) + len(_HOUSING)
    return ArmParts(model, range(first_finger, first_finger + len(_FINGERS)))
