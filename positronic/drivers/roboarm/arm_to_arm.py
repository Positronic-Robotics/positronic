"""The arm-to-arm guard of one arm of a pair: it stops each step that brings a part of the arm too near a part of the
other arm.

Each arm sends the capsules of its parts to the other arm in each control tick, as an ``ArmPose`` through a pimm port.
A step is checked at the joints sent and at the joints read, against the other arm at its joints sent and read. An arm
that hears nothing from the other arm holds still.
"""

import logging
from collections import deque
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

import numpy as np

import pimm
from pimm.logging import LogEvery
from positronic.drivers.roboarm.motion import StepRange

if TYPE_CHECKING:
    import shared_kinematics as sk  # pyright: ignore[reportMissingImports]

    from positronic import geom

    from .mjcf_kinematics import MjcfKinematics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SharedSpace:
    """How an arm shares its work space with one other arm.

    A link of the arm keeps ``arm_gap_m`` from each link of the other arm. The parts of a hand are the gripper body, the
    fingers and the attachments fixed to the link that carries the gripper. A part of a hand keeps ``hand_gap_m`` from
    each part of the other arm, but a finger may touch each part of the other hand.

    Where each arm holds the other for ``mutual_hold_s``, the arm that ``goes_back`` goes back along its own path,
    ``back_rad`` at most, and waits ``wait_s`` at most for the other arm to move on. Exactly one arm of a pair goes
    back.

    An arm holds still while the newest pose of the other arm is older than ``silent_s``. A blocking move waits
    ``meet_timeout_s`` at most for a pose of the other arm, and ``blocked_timeout_s`` longer than a free move while the
    other arm is in its way.

    An arm with an ``Aim`` rests where a slide along the other arm turns its joints ``slide_rad`` and brings it no
    nearer to a still target than ``nearer_m``. At rest, a step goes apart where it widens the least room by
    ``apart_m_per_rad`` per radian of joint turn; a slide widens it less.
    """

    goes_back: bool
    arm_gap_m: float = 0.025
    hand_gap_m: float = 0.005
    mutual_hold_s: float = 0.3
    back_rad: float = 0.5
    wait_s: float = 1.0
    silent_s: float = 0.06
    meet_timeout_s: float = 30.0
    blocked_timeout_s: float = 10.0
    slide_rad: float = 0.03
    nearer_m: float = 1e-4
    apart_m_per_rad: float = 0.15


@dataclass(frozen=True)
class PartCapsules:
    """The parts of an arm in the world frame, one capsule per row: the ends ``a`` and ``b``, then the radius, in m."""

    links: np.ndarray  # with the attachments fixed to them
    hand: np.ndarray  # the parts of the hand but the fingers
    fingers: np.ndarray

    @property
    def rigid(self) -> np.ndarray:
        """The links and the hand without its fingers."""
        return np.concatenate([self.links, self.hand])


@dataclass(frozen=True)
class ArmPose:
    """What one arm sends to the other arm."""

    at: float  # the time of the send, on the clock that both arms read
    sent: PartCapsules  # at the joints sent
    read: PartCapsules  # at the joints read
    held_s: float  # how long the other arm holds this arm
    parked: bool = False  # the arm parked and let go, so this pose stands until a newer one comes


@runtime_checkable
class PairedArm(Protocol):
    """An arm that can share its work space with one other arm."""

    shared_space: SharedSpace | None  # None: the arm runs no arm-to-arm guard
    # How many commands the other arm held this arm short of; an arm with a ``shared_space`` sends it with each state
    other_arm_bindings: pimm.ControlSystemEmitter[int]
    pose: pimm.ControlSystemEmitter[ArmPose]
    other_pose: pimm.ControlSystemReceiver[ArmPose]


def connect_shared_space(world: pimm.World, devices: Iterable[object]) -> None:
    """Send the pose of each arm in ``devices`` that has a ``SharedSpace`` to the other such arm. Raise ``ValueError``
    where these arms are not one pair, with one arm that goes back."""
    spaces = [
        (arm, arm.shared_space)
        for arm in devices
        if isinstance(arm, PairedArm) and isinstance(arm.shared_space, SharedSpace)
    ]
    if not spaces:
        return
    if len(spaces) != 2:
        raise ValueError(f'two arms share a work space, so two arms need a SharedSpace, not {len(spaces)}')
    (one, space), (other, other_space) = spaces
    if space.goes_back == other_space.goes_back:
        raise ValueError('exactly one arm of a shared work space goes back: give goes_back=True to one SharedSpace')
    world.connect(one.pose, other.other_pose)
    world.connect(other.pose, one.other_pose)


@dataclass(frozen=True)
class Aim:
    """Where a streamed command asks an arm to go. ``target`` holds the numbers of the target: a target that stands
    still keeps each of them. ``miss`` gives how far the arm at some joints is from the target, in m."""

    target: np.ndarray
    miss: Callable[[np.ndarray], float]

    @classmethod
    def at_pose(cls, target: 'geom.Transform3D', kin: 'MjcfKinematics') -> 'Aim':
        """The aim of a command that asks for the arm-base pose ``target``."""
        return cls(np.concatenate([target.translation, target.rotation.as_quat]), lambda q: kin.miss_m(target, q))


class HeldByOtherArm(TimeoutError):
    """A blocking move that the other arm held until its deadline."""


@dataclass(frozen=True)
class ArmParts:
    """The parts of one arm: its model, and the indices of the fingers in the bodies of the model."""

    model: 'sk.ArmModel'
    fingers: Collection[int]


class GapChecks:
    """The checks of the ``parts`` of one arm against the parts of another arm, with the gaps of a ``SharedSpace``."""

    def __init__(self, parts: ArmParts, arm_gap_m: float, hand_gap_m: float):
        import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        model, params = parts.model, sk.GuardParams(other_clearance=hand_gap_m)
        hand_links = {model.bodies[i].capsule.link for i in parts.fingers}
        links, hand, fingers = [], [], []
        for i, body in enumerate(model.bodies):
            (fingers if i in parts.fingers else hand if body.capsule.link in hand_links else links).append(body)
        self._links, self._hand, self._fingers = (
            sk.guard(sk.ArmModel(model.chain, bodies, model.self_collision, model.base_pose), None, params)
            for bodies in (links, hand, fingers)
        )
        self._hand_gap_m = hand_gap_m
        self._link_widening_m = arm_gap_m - hand_gap_m  # a check of two links adds it to the clearance of the checks

    def at(self, joints: np.ndarray) -> PartCapsules:
        return PartCapsules(*(guard.capsule_rows_at(joints) for guard in (self._links, self._hand, self._fingers)))

    def _wider(self, rows: np.ndarray) -> np.ndarray:
        rows = rows.copy()
        rows[:, 6] += self._link_widening_m
        return rows

    def _against(self, others: Sequence[PartCapsules]) -> tuple[tuple['sk.Guard', list[np.ndarray]], ...]:
        """Each check, with the parts of the ``others`` that it keeps clear of."""
        links = [other.links for other in others]
        wide_links = [self._wider(rows) for rows in links]
        hands = [other.hand for other in others]
        fingers = [other.fingers for other in others]
        return ((self._links, [*wide_links, *hands, *fingers]), (self._hand, [*links, *hands]), (self._fingers, links))

    def least_room(self, joints: np.ndarray, others: Sequence[PartCapsules]) -> float:
        """How far, in m, the pair with the least room may still come together with the arm at ``joints``; below zero
        where a pair is nearer than its gap."""
        pairs = (pair for guard, bodies in self._against(others) for pair in guard.distances(joints, bodies).others)
        return min(pair.clearance for pair in pairs) - self._hand_gap_m

    def clear_step(self, starts: Sequence[np.ndarray], step: np.ndarray, others: Sequence[PartCapsules]) -> np.ndarray:
        """``step``, or the part of it, with one slide, that each check lets through from each of ``starts``. A pair
        nearer than its gap may only stay or go apart."""
        checks = self._against(others)
        for start in starts:
            for guard, bodies in checks:
                clip = guard.clip(start, start + step, bodies)
                if clip.others_bound:
                    step = np.asarray(clip.q, dtype=np.float64) - start
        return step


class _Mode(Enum):
    FOLLOW = auto()  # the arm follows its command
    BACK = auto()  # it goes back along its own path
    WAIT = auto()  # it waits for the other arm to move on


@dataclass
class _Slide:
    """The slide of an arm along the other arm, while its target stands still and the other arm rests."""

    target: np.ndarray
    at: np.ndarray  # the joints sent when the other arm turned a step last
    miss: float = np.inf  # how far ``at`` is from the target, as ``Aim.miss``
    nearest: float = np.inf  # the least ``miss`` of the slide
    turned_rad: float = 0.0  # how far the joints turned since the slide came to ``nearest``
    over: bool = False  # the slide comes no nearer: the arm rests


class ArmToArmGuard:
    """Keeps the parts of one arm clear of the other arm, and sends its own pose to the other arm."""

    # A step that keeps less than half of its joint motion is held. A smaller step counts as rest
    _STEP_RAD = 1e-4
    # A free time up to this long does not end a hold
    _HOLD_GAP_S = 0.055
    # The points of the path that the arm keeps, and the joint distance between two of them
    _PATH_POINTS, _PATH_SPACING_RAD = 400, 0.01
    # A path point this near counts as reached
    _REACHED_RAD = 0.02
    _BACK_TIMEOUT_S = 2.0
    # The arm goes back or waits at least this long before it looks whether the other arm moves on
    _SETTLE_S = 0.1
    # An arm that goes back and does not move for this long is blocked
    _STUCK_S = 0.2
    # The other arm rests when no capsule end gets this far from where it was, for this long
    _REST_M, _REST_S = 2e-4, 0.05
    # How often a cut step goes through the other checks of the arm and back before the arm holds
    _ROUNDS = 3
    _ROUNDING_RAD = 1e-9
    # A pair nearer than its gap by less than this is at its gap
    _ROUNDING_M = 1e-5
    _LOG_EVERY_S = 5.0

    def __init__(
        self,
        parts: ArmParts,
        shared: SharedSpace,
        out: pimm.SignalEmitter[ArmPose],
        other: pimm.SignalReceiver[ArmPose],
        clock: pimm.Clock,
    ):
        self.shared = shared
        self._checks = GapChecks(parts, shared.arm_gap_m, shared.hand_gap_m)
        self._out, self._in, self._clock = out, other, clock
        self._log = LogEvery(logger, clock, self._LOG_EVERY_S)
        self._pose: ArmPose | None = None  # the newest pose of the other arm
        self._other_moved_at = -np.inf
        self._other_rest: np.ndarray | None = None  # the rigid parts of the other arm when it moved last
        self._last: ArmPose | None = None  # the pose that this arm sent last
        self.holding = False  # the last step was held
        self.holds = 0  # the commands that the other arm kept this arm short of, and the rests of a slide
        self._counted = True  # the command in force is in ``holds``
        self._slide: _Slide | None = None  # None until the other arm turns a step toward a still target
        self._held_since: float | None = None
        self._free_since: float | None = None
        self._mode = _Mode.FOLLOW
        self._since = -np.inf  # when the mode began
        self._path: deque[np.ndarray] = deque(maxlen=self._PATH_POINTS)  # where the arm was, the newest point last
        self._turned_at = np.zeros(0)  # the joints where the arm turned back, or waits
        # When the arm that goes back moved last, and its joints then
        self._stepped_at, self._stepped_to = -np.inf, self._turned_at

    def _listen(self) -> None:
        """Take the newest pose of the other arm."""
        message = self._in.read()
        if message is None or message.data is self._pose:
            return
        pose, last = message.data, self._pose
        # A clock that stands still between two events gives the pose of a park the time of the pose before it
        if last is not None and (pose.at, pose.parked) <= (last.at, last.parked):
            return
        if self._other_rest is None or np.max(np.abs(pose.sent.rigid - self._other_rest)) > self._REST_M:
            self._other_moved_at, self._other_rest = pose.at, pose.sent.rigid
        self._pose = pose

    @property
    def silent(self) -> bool:
        """Whether the newest pose of the other arm is missing or too old to move by."""
        self._listen()
        pose = self._pose
        return pose is None or not (pose.parked or self._clock.now() - pose.at <= self.shared.silent_s)

    @property
    def other_arm_in_the_way(self) -> bool:
        """Whether the other arm held the last step, or this arm makes way for it."""
        return self.holding or self._mode is not _Mode.FOLLOW

    def waits_to_meet(self, since: float) -> bool:
        """Whether a blocking move that waits from ``since`` has no pose of the other arm to move by. Raise
        ``TimeoutError`` after ``SharedSpace.meet_timeout_s``."""
        if not self.silent:
            return False
        if self._clock.now() - since > self.shared.meet_timeout_s:
            raise TimeoutError(
                f'the arm does not move: it heard nothing from the other arm for {self.shared.meet_timeout_s:g}s'
            )
        return True

    def move_deadline_s(self, free_s: float) -> float:
        """How long a blocking move may take beside the other arm, where it may take ``free_s`` alone."""
        return free_s + self.shared.blocked_timeout_s

    def holds_move(self, elapsed_s: float, deadline_s: float) -> bool:
        """Whether the other arm holds up a blocking move that runs for ``elapsed_s``. After ``deadline_s``, raise
        ``HeldByOtherArm`` where the other arm is in the way, and ``TimeoutError`` where it is silent."""
        if not self.other_arm_in_the_way:
            return False
        if elapsed_s > deadline_s:
            if self.silent:
                raise TimeoutError(f'the other arm is silent, and the move did not end in {elapsed_s:g}s')
            raise HeldByOtherArm(f'the other arm is in the way, and the move did not end in {elapsed_s:g}s')
        return True

    def start_command(self) -> None:
        """A new command is in force: it counts once in ``holds`` where the other arm holds it."""
        self._counted = False

    def way_out(self, sent: np.ndarray) -> np.ndarray | None:
        """The joints to go to from ``sent`` in place of the command, while the arm goes back or waits; else None."""
        if self._mode is _Mode.FOLLOW:
            return None
        if self._mode is _Mode.WAIT:
            return self._turned_at
        while len(self._path) > 1 and np.max(np.abs(self._path[-1] - sent)) < self._REACHED_RAD:
            self._path.pop()
        return self._path[-1]

    def stay(self) -> None:
        """Make way no more: the arm follows its command again from its next step."""
        if self._mode is not _Mode.FOLLOW:
            self._enter(_Mode.FOLLOW, self._clock.now(), self._turned_at)

    def step(
        self,
        sent: np.ndarray,
        read: np.ndarray,
        joints: np.ndarray,
        within: StepRange,
        checked: Callable[[np.ndarray], np.ndarray],
        *,
        shutting_down: bool,
        aim: Aim | None = None,
    ) -> np.ndarray:
        """The joints to send in place of ``joints``, from the joints ``sent`` last and the joints ``read``. The other
        arm gets the pose of the arm there. A step that the other arm turns stays inside ``within``, the
        ``turned_step_range`` of the step to ``joints``. ``checked`` gives joints that the other checks of the arm let
        through: a cut step goes through them again. An arm that is ``shutting_down`` parks also past an arm that is
        silent. With the ``aim`` of a streamed command, an arm rests where a slide along the other arm comes no nearer
        to a target that stands still."""
        silent = self.silent
        admitted = sent if silent and not shutting_down else self._admitted(sent, read, joints, within, checked)
        turned = bool(np.max(np.abs(admitted - joints)) > self._ROUNDING_RAD) and not silent
        self._track_slide(aim, sent, turned=turned)
        rests = turned and self._rests(aim, sent, read, admitted)
        if rests:
            admitted = sent
        now = self._clock.now()
        wanted = np.max(np.abs(joints - sent))
        self.holding = rests or bool(wanted > self._STEP_RAD and np.max(np.abs(admitted - sent)) < wanted / 2)
        if self.holding:
            self._report_hold(silent)
        self._advance(admitted, now, blocked=self.holding and not silent)
        held_s = 0.0 if self._held_since is None else now - self._held_since
        self._last = ArmPose(now, self._checks.at(admitted), self._checks.at(read), held_s)
        self._out.emit(self._last)
        return admitted

    def _admitted(
        self,
        sent: np.ndarray,
        read: np.ndarray,
        joints: np.ndarray,
        within: StepRange,
        checked: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        if self._pose is None:
            return joints
        for _ in range(self._ROUNDS):
            step = joints - sent
            clear = self._checks.clear_step((read, sent), step, (self._pose.sent, self._pose.read))
            if np.max(np.abs(clear - step)) <= self._ROUNDING_RAD:
                return joints
            # A slide turns joints that the step did not turn; no joint goes farther than the farthest one of the step
            most, farthest = np.max(np.abs(step)), np.max(np.abs(clear))
            joints = checked(sent + np.clip(clear * min(1.0, most / max(farthest, 1e-12)), *within))
        return sent

    def _track_slide(self, aim: Aim | None, sent: np.ndarray, *, turned: bool) -> None:
        """Follow the slide toward ``aim`` to the joints ``sent``, from which the other arm ``turned`` the next step or
        not. A new target or a move of the other arm ends it. A slide that is over counts once in ``holds``."""
        other_moves = self._clock.now() - self._other_moved_at <= self._REST_S
        if aim is None or self._mode is not _Mode.FOLLOW or other_moves:
            self._slide = None
            return
        if self._slide is not None and not np.array_equal(self._slide.target, aim.target):
            self._slide = None
        if not turned:
            return
        slide = self._slide
        if slide is None:
            slide = self._slide = _Slide(aim.target, sent)
        slide.miss = aim.miss(sent)
        if slide.miss < slide.nearest - self.shared.nearer_m:
            slide.nearest, slide.turned_rad = slide.miss, 0.0
        else:
            slide.turned_rad += float(np.max(np.abs(sent - slide.at)))
        slide.at = sent
        if not slide.over and slide.turned_rad > self.shared.slide_rad:
            slide.over = True
            self.holds += 1

    def _rests(self, aim: Aim | None, sent: np.ndarray, read: np.ndarray, admitted: np.ndarray) -> bool:
        """Whether the arm rests at the joints ``sent`` in place of a turned step to ``admitted``: the slide is over,
        and the step brings the arm no nearer to the target. A step that takes a pair nearer than its gap clearly apart
        is free."""
        slide = self._slide
        if aim is None or slide is None or not slide.over or aim.miss(admitted) < slide.miss:
            return False
        return not self._goes_apart(sent, read, admitted - sent)

    def _goes_apart(self, sent: np.ndarray, read: np.ndarray, step: np.ndarray) -> bool:
        """Whether a pair is nearer than its gap at the joints ``sent`` or ``read``, and ``step`` takes it apart."""
        least = self.shared.apart_m_per_rad * float(np.max(np.abs(step)))
        pose = cast(ArmPose, self._pose)
        others = (pose.sent, pose.read)
        for start in (sent, read):
            room = self._checks.least_room(start, others)
            if room < -self._ROUNDING_M and self._checks.least_room(start + step, others) - room > least:
                return True
        return False

    def _report_hold(self, silent: bool) -> None:
        if not self._counted:
            self.holds += 1
            self._counted = True
        if silent:
            self._log.warning('The arm holds still: it hears nothing from the other arm', key='silent')

    def _enter(self, mode: _Mode, now: float, at: np.ndarray) -> None:
        self._mode, self._since, self._turned_at = mode, now, at.copy()
        self._held_since = self._free_since = None

    def _advance(self, sent: np.ndarray, now: float, *, blocked: bool) -> None:
        """Choose what the arm does after the step to ``sent``. ``blocked`` says that the other arm held the step."""
        match self._mode:
            case _Mode.FOLLOW:
                self._time_hold(now, blocked)
                if not self._path or np.max(np.abs(sent - self._path[-1])) > self._PATH_SPACING_RAD:
                    self._path.append(sent.copy())
                if self.shared.goes_back and blocked and self._each_arm_holds_the_other(now):
                    logger.info('Each arm holds the other, so this arm goes back along its path')
                    self._enter(_Mode.BACK, now, sent)
                    self._stepped_at, self._stepped_to = now, sent.copy()
            case _Mode.BACK:
                if np.max(np.abs(sent - self._stepped_to)) > self._STEP_RAD:
                    self._stepped_at, self._stepped_to = now, sent.copy()
                if self._back_ends(sent, now):
                    self._enter(_Mode.WAIT, now, sent)
            case _Mode.WAIT:
                waited, rested = now - self._since, now - self._other_moved_at
                if waited >= self.shared.wait_s or (waited > self._SETTLE_S and rested > self._REST_S):
                    self._enter(_Mode.FOLLOW, now, sent)

    def _time_hold(self, now: float, blocked: bool) -> None:
        if blocked:
            self._held_since, self._free_since = now if self._held_since is None else self._held_since, None
        elif self._free_since is None:
            self._free_since = now
        elif now - self._free_since > self._HOLD_GAP_S:
            self._held_since = None

    def _each_arm_holds_the_other(self, now: float) -> bool:
        since, least = self._held_since, self.shared.mutual_hold_s
        return since is not None and now - since >= least and self._pose is not None and self._pose.held_s >= least

    def _back_ends(self, sent: np.ndarray, now: float) -> bool:
        gone = now - self._since
        other_is_free = self._pose is not None and self._pose.held_s == 0.0 and gone > self._SETTLE_S
        at_the_start = len(self._path) == 1 and np.max(np.abs(self._path[0] - sent)) < self._REACHED_RAD
        return bool(
            np.max(np.abs(sent - self._turned_at)) >= self.shared.back_rad
            or at_the_start
            or other_is_free
            or gone > self._BACK_TIMEOUT_S
            or now - self._stepped_at > self._STUCK_S
        )

    def send_parked_pose(self) -> None:
        """Tell the other arm that this arm parked and lets go: its last pose stands."""
        if self._last is not None:
            self._out.emit(ArmPose(self._clock.now(), self._last.sent, self._last.read, 0.0, parked=True))
