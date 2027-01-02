"""How an arm follows a stream of arm-base poses on a `PoseSolver`, from tick to tick.

Each tick follows the target with the damped least squares ``follow`` from the joints sent. At the edge of reach the
follow holds, and a step that brings the tool almost no nearer is not taken. A target that the posture misses for
``FollowTuning.turn_after_s`` starts a search of the postures, and the arm turns to the IK answer in another posture
where that answer costs less.
"""

import logging
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple, Protocol

import numpy as np

import pimm
from positronic import geom

from .dls import Room
from .mjcf_kinematics import CHECK_STEPS, FOLLOW_ITERATIONS, FOLLOW_STEPS

logger = logging.getLogger(__name__)

# A followed step that brings the tool nearer by less than this per radian of joint turn is not taken
MIN_PROGRESS_M_PER_RAD = 0.02
# A followed pose this far from its target, for `FollowTuning.turn_after_s`, is checked by `PoseSolver.reach_steps`
MISS_M, MISS_RAD = 0.01, np.radians(5.0)
# A target that stays this near one pose for STILL_S is still: the noise of a sensor, not a move
STILL_M, STILL_RAD, STILL_S = 0.005, np.radians(2.0), 0.3
# The nearest pose of a stream is found by this many follows at most, to keep a tick short
REACH_FOLLOWS = 8
# A turn that comes no nearer than this to its next joints in `turn_after_s` stalls. The same turn, to within
# FAILED_TURN_RAD, does not start again for a target within FAILED_TURN_M and MISS_RAD of the one it stalled for.
STALLED_RAD = 0.01
# A goal of a turn solved again within this of the last one is the same goal, for the stall check
SAME_GOAL_RAD = 0.1
FAILED_TURN_RAD, FAILED_TURN_M = 0.2, 0.05
# An IK answer whose parts are nearer to each other than their limit by more than this is not turned to
OWN_ROOM_MISS_M = 0.001
# Beside a limit of its own parts, an arm that turns its joints by SWING_RAD in all and brings the tool no nearer than
# NEARER_M to a target that stands still swings: it rests until the target moves
SWING_RAD, NEARER_M = 0.2, 1e-4
# A turn to another posture ends this near its joints
TURNED_RAD = 1e-6
# A turn that an obstacle stops this near its goal ends there: its fold goes back to where the turn started
FOLD_AFTER_RAD = 0.2


class PoseSolver(Protocol):
    """The IK that `PoseFollow` follows a target with; `MjcfKinematics` is one. A search counts its work in the
    steps that ``reach_steps`` and ``ik_steps`` yield, in the units of ``FOLLOW_STEPS`` and ``CHECK_STEPS``."""

    def follow(
        self,
        target: geom.Transform3D,
        seed: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        iterations: int,
        room: Callable[[np.ndarray], Room | None] | None,
    ) -> np.ndarray:
        """The joints ``iterations`` local steps from ``seed`` toward ``target``, inside ``[lower, upper]`` and the
        ``room`` at each step, in the posture of ``seed``."""
        ...

    def progress_per_rad(self, target: geom.Transform3D, before: np.ndarray, after: np.ndarray) -> float:
        """How much nearer the joints ``after`` take the tool to ``target`` than ``before``, per radian of the joint
        that turns farthest; infinite where no joint turns."""
        ...

    def miss(self, target: geom.Transform3D, q: np.ndarray) -> tuple[float, float]:
        """How far the tool at joints ``q`` is from ``target``: meters, radians."""
        ...

    def miss_m(self, target: geom.Transform3D, q: np.ndarray) -> float:
        """``miss`` as one number, in meters, with a weight for the turn."""
        ...

    def reach_steps(
        self,
        target: geom.Transform3D,
        seed: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        follows: int,
        room: Callable[[np.ndarray], Room | None] | None,
    ) -> Generator[int, None, np.ndarray]:
        """The nearest pose to ``target`` in the posture of ``seed`` that ``follows`` follows find, as steps."""
        ...

    def ik_steps(
        self,
        target: geom.Transform3D,
        current_q: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        accept: Callable[[np.ndarray], bool],
    ) -> Generator[int, None, np.ndarray | None]:
        """An IK answer at ``target`` in any posture that ``accept`` takes, as steps; None where none is found."""
        ...


@dataclass(frozen=True)
class FollowTuning:
    """How a followed Cartesian target and a turn to another posture move an arm.

    A followed target that the posture misses for ``turn_after_s`` turns the arm to the IK answer in another posture
    where that answer costs less, at ``turn_speed_rad_s``. The turn, and a followed target that the search of the
    postures found out of reach, hold after ``turn_after_s`` with no command. The cost of a posture is its miss, a turn
    of 1 rad weighing as 0.1 m, plus ``travel_cost_m_per_rad`` for each radian of the joint that travels farthest to it.
    ``search_steps_per_tick`` caps the LM steps of a search of the postures in a tick; it holds one follow
    (``mjcf_kinematics.FOLLOW_STEPS``) at least, the largest piece of a search.
    ``follow_iterations`` sets the damped least squares steps that follow the target in each tick; the follows of a
    search keep ``mjcf_kinematics.FOLLOW_ITERATIONS``.
    """

    turn_speed_rad_s: float = 1.5
    turn_after_s: float = 0.3
    travel_cost_m_per_rad: float = 0.02
    search_steps_per_tick: int = 10
    follow_iterations: int = FOLLOW_ITERATIONS

    def __post_init__(self):
        rates = (self.turn_speed_rad_s, self.turn_after_s, self.travel_cost_m_per_rad)
        for value in rates:
            if isinstance(value, bool) or not (np.isfinite(value) and value > 0):
                raise ValueError(f'a stream setting needs a finite positive value, not {value!r}')
        for count, least in ((self.search_steps_per_tick, FOLLOW_STEPS), (self.follow_iterations, 1)):
            if isinstance(count, bool) or not isinstance(count, int) or count < least:
                raise ValueError(f'a count of steps needs an int of {least} or more, not {count!r}')


# The follow defaults
DEFAULT_FOLLOW = FollowTuning()


class _Search(NamedTuple):
    """A search of the postures that runs over ticks, and the arm-base target it searches for."""

    steps: Generator[int, None, np.ndarray | None]  # yields the LM steps of work of each piece; returns the answer
    target: geom.Transform3D


class _Leg(Enum):
    """The path of a turn to another posture."""

    STRAIGHT = auto()  # straight to the IK answer
    FOLDED = auto()  # back, fold, turn joint 1, unfold
    BACK = auto()  # straight back to the joints where the turn started, after the folded path stalled


@dataclass
class _Turn:
    """A turn of the arm to another posture of the followed target."""

    to: np.ndarray  # the joints of the IK answer that the arm moves to
    start: np.ndarray  # the joints sent when the turn started
    target: geom.Transform3D  # the arm-base target that ``to`` is for
    checked_at: float  # when ``to`` was last solved
    # When the turn was last checked, the joints sent then, and the joints it moved to then
    moved: tuple[float, np.ndarray, np.ndarray]
    via: list[np.ndarray] = field(default_factory=list)  # the joints that the turn passes before ``to``
    leg: _Leg = _Leg.STRAIGHT  # the path that the turn takes


class PoseFollow:
    """A stream of arm-base poses that an arm follows from tick to tick, inside the joint range ``[lower, upper]``.
    Joints sent by any other command end it: the caller starts a new one.

    ``tuck`` holds joints 2 on of a fold of the arm near the axis of joint 1, which a folded turn passes. ``blocked``
    says whether the arm at some joints is inside the clearance of an obstacle: such a posture counts as a miss.
    ``own_room`` gives how far the parts of the arm at some joints may still come toward each other, where a guard keeps
    them apart: a follow that asks for more than the guard lets through can stand still far from its target.
    ``warn_out_of_reach`` takes the warning that a target is out of reach, which a search repeats each
    ``turn_after_s``; the caller says how often it logs it.
    """

    def __init__(
        self,
        kinematics: PoseSolver,
        lower: np.ndarray,
        upper: np.ndarray,
        tuning: FollowTuning,
        clock: pimm.Clock,
        tuck: np.ndarray,
        blocked: Callable[[np.ndarray], bool],
        warn_out_of_reach: Callable[[str], None],
        own_room: Callable[[np.ndarray], Room | None] | None = None,
    ):
        self._kin = kinematics
        self._range = (lower, upper)
        self._tuning = tuning
        self._clock = clock
        self._tuck = tuck
        self._blocked = blocked
        self._warn_out_of_reach = warn_out_of_reach
        self._own_room = own_room
        self._sent = np.zeros(len(lower))  # the joints sent before this tick, which a search reads as it runs
        self._target: geom.Transform3D | None = None  # the arm-base target of the last step
        self._missing_since: float | None = None  # when the followed pose started to miss its target
        self._out_of_reach = False  # whether `PoseSolver.reach_steps` last found the followed target out of reach
        self._still_near: geom.Transform3D | None = None  # the arm-base target that the stream stays near
        self._still_since = 0.0  # since when the stream stays near ``_still_near``
        self._commanded_at = -np.inf  # when the stream last sent a command
        self._stepped = np.zeros(len(lower))  # the last joint step that the follow took
        # The move of the target in the last command: its shift and its turn from the target before. It holds over ticks
        # with no command, so that a stream slower than the control loop still moves on
        self._moving = np.zeros(6)
        self._stepped_with = np.zeros(6)  # ``_moving`` in the tick of ``_stepped``
        self._nearest = np.inf  # the least miss of the joints sent, for a target that stays near ``_still_near``
        self._turned = 0.0  # how far the joints turned since then beside a limit of the own parts, rad
        self._turn: _Turn | None = None
        # The goal and the arm-base target of a turn that stalled
        self._failed: tuple[np.ndarray, geom.Transform3D] | None = None
        # The search of the postures that runs, and the arm-base target it searches for: the followed target, or the
        # goal of the turn
        self._search: _Search | None = None

    @property
    def out_of_reach(self) -> bool:
        """Whether the last search of the postures found the target out of reach of the posture of the arm."""
        return self._out_of_reach

    @property
    def turning(self) -> bool:
        """Whether the arm turns to another posture, at ``FollowTuning.turn_speed_rad_s``."""
        return self._turn is not None

    def step(self, goal: geom.Transform3D, sent: np.ndarray, commanded: bool) -> np.ndarray:
        """The joints toward the arm-base ``goal`` from the joints ``sent``, for one tick. ``commanded`` says whether a
        command asked for ``goal`` in this tick. A turn to another posture, and a followed pose whose target the search
        of the postures found out of reach, move only while commands come: they hold after ``turn_after_s`` with no
        command."""
        turned, self._sent = float(np.max(np.abs(sent - self._sent))), sent
        now = self._clock.now()
        if commanded:
            self._commanded_at = now
            last = self._target or goal
            self._moving = np.concatenate([
                goal.translation - last.translation,
                (last.rotation.inv * goal.rotation).as_rotvec,
            ])
        turn = self._turn
        # A stream that stops holds a turn and a reach toward a target out of reach: its last target is no reason to
        # swing the arm around unseen, or to move it toward a pose that it never gets to
        stopped = now - self._commanded_at > self._tuning.turn_after_s
        if turn is not None:
            if stopped:
                turn.moved = (now, sent, turn.via[0] if turn.via else turn.to)  # a held turn does not stall
            elif (to := self._turn_on(turn, goal, sent)) is None:
                self._turn = self._search = turn = None
            else:
                turn.to = to
        if turn is None:
            joints = self._followed_joints(goal, sent, turned)  # can start a turn
            if stopped and (self._out_of_reach or self._turn is not None):
                joints = sent
        elif stopped:
            joints = sent
        else:
            self._nearest = np.inf
            joints = turn.via[0] if turn.via else turn.to
        self._target = goal
        return joints

    def _followed_joints(self, target: geom.Transform3D, sent: np.ndarray, turned: float) -> np.ndarray:
        joints = self._kin.follow(target, sent, *self._range, self._tuning.follow_iterations, self._own_room)
        # Near the nearest pose to a target out of reach, the steps turn the joints and bring the tool almost no
        # nearer, so the arm would keep moving after the target stops, and at full stretch a step can undo the last
        # one. Such a step is not taken once the target has stayed within the noise of a sensor for ``STILL_S``, or
        # where it turns the joints back against the last step taken while the target moves on the same way.
        now = self._clock.now()
        if self._still_near is None or not self._near(self._still_near, target, STILL_M, STILL_RAD):
            self._still_near, self._still_since, self._nearest = target, now, np.inf
        step = joints - sent
        undoes = float(step @ self._stepped) < 0.0 and float(self._moving @ self._stepped_with) > 0.0
        if (
            self._out_of_reach
            and self._kin.progress_per_rad(target, sent, joints) < MIN_PROGRESS_M_PER_RAD
            and (now - self._still_since >= STILL_S or undoes)
        ):
            joints = sent
        elif self._swings(target, sent, turned):
            joints = sent
        elif np.any(step != 0.0):
            self._stepped, self._stepped_with = step, self._moving
        return self._checked_reach(target, sent, joints)

    def _swings(self, target: geom.Transform3D, sent: np.ndarray, turned: float) -> bool:
        """Whether the arm swings beside a limit of its own parts, after its joints ``turned`` to ``sent``. The follow
        knows the nearest points of two parts only, and these can jump from one surface to another: the guard then cuts
        each step to a side, and the arm goes back and forth."""
        miss = self._kin.miss_m(target, sent)
        if miss < self._nearest - NEARER_M:
            self._nearest, self._turned = miss, 0.0
        elif self._own_room is not None and (room := self._own_room(sent)) is not None:
            self._turned += turned * bool(np.any(room.distances < OWN_ROOM_MISS_M))
        return self._turned > SWING_RAD

    def _checked_reach(self, target: geom.Transform3D, sent: np.ndarray, joints: np.ndarray) -> np.ndarray:
        """``joints``, followed toward the arm-base ``target``, or the IK answer in another posture that the
        arm turns to. A followed pose that misses its target for ``turn_after_s`` starts a search of the postures."""
        pos, rot = self._kin.miss(target, joints)
        now = self._clock.now()
        if pos <= MISS_M and rot <= MISS_RAD:
            self._missing_since, self._out_of_reach, self._search = None, False, None
            return joints
        if self._missing_since is None:
            self._missing_since = now
        if self._search is not None and not self._same_target(self._search.target, target):
            self._search = None  # its answer turns the arm to a pose of a target gone by
        if self._search is None and now - self._missing_since >= self._tuning.turn_after_s:
            self._missing_since = now
            self._search = _Search(self._posture_search(target, sent, joints), target)
        answer = self._searched()
        return joints if answer is None else answer

    def _searched(self) -> np.ndarray | None:
        """Run the search of the postures for ``FollowTuning.search_steps_per_tick``, and return its answer if it ends.
        The budget keeps a tick from running a whole reach or IK."""
        spent = 0
        budget = self._tuning.search_steps_per_tick
        # A piece of work starts only where the largest piece still fits
        while self._search is not None and spent + FOLLOW_STEPS <= budget:
            try:
                spent += next(self._search.steps)
            except StopIteration as done:
                self._search = None
                return done.value
        return None

    @classmethod
    def _same_target(cls, one: geom.Transform3D, other: geom.Transform3D) -> bool:
        """Whether the arm-base targets ``one`` and ``other`` are the same to within the miss of a followed pose, so
        that an answer for one of them serves the other."""
        return cls._near(one, other, MISS_M, MISS_RAD)

    @staticmethod
    def _near(one: geom.Transform3D, other: geom.Transform3D, shift_m: float, turn_rad: float) -> bool:
        """Whether the arm-base poses ``one`` and ``other`` are within ``shift_m`` and ``turn_rad`` of each other."""
        shift = float(np.linalg.norm(one.translation - other.translation))
        return shift <= shift_m and (one.rotation.inv * other.rotation).angle <= turn_rad

    def _posture_search(
        self, target: geom.Transform3D, sent: np.ndarray, joints: np.ndarray
    ) -> Generator[int, None, np.ndarray | None]:
        """Find the nearest pose to ``target`` in the posture of the followed ``joints``, and where that misses, the IK
        answer in another posture. Start a turn to that answer where it costs less, and return it."""
        nearest = yield from self._kin.reach_steps(target, joints, *self._range, REACH_FOLLOWS, self._own_room)
        if self._blocked(nearest):  # an obstacle stops the arm on its way there
            nearest = sent
        yield CHECK_STEPS
        pos, rot = self._kin.miss(target, nearest)
        self._out_of_reach = pos > MISS_M or rot > MISS_RAD
        if not self._out_of_reach:  # the followed joints lag the target, and catch up
            return None
        answer = yield from self._kin.ik_steps(target, sent, *self._range, accept=self._can_turn_to)
        failed = self._failed
        if (
            answer is not None
            and failed is not None
            and np.max(np.abs(answer - failed[0])) < FAILED_TURN_RAD
            and np.linalg.norm(target.translation - failed[1].translation) < FAILED_TURN_M
            and (target.rotation.inv * failed[1].rotation).angle <= MISS_RAD
        ):
            answer = None  # the same turn stalled for about the same target
        now = self._clock.now()
        sent = self._sent  # the arm followed on while the search ran
        if answer is not None and self._cost(target, answer, sent) < self._cost(target, nearest, sent):
            logger.warning(
                f'{target} is {pos * 1000:.0f} mm and {np.degrees(rot):.0f}° from the nearest pose of this posture; '
                f'turning the joints to {np.round(answer, 3)}, at most '
                f'{np.degrees(np.max(np.abs(answer - sent))):.0f}° a joint'
            )
            self._turn = _Turn(answer, sent, target, now, (now, sent, answer))
            self._missing_since, self._out_of_reach = None, False
            return answer
        where = 'out of reach' if answer is None else 'reached only in a posture that costs more to turn to'
        self._warn_out_of_reach(
            f'{target} is {where}; the arm reaches toward it, {pos * 1000:.0f} mm and {np.degrees(rot):.0f}° off'
        )
        return None

    def _turn_on(self, turn: _Turn, target: geom.Transform3D, sent: np.ndarray) -> np.ndarray | None:
        """The joints that the turn ends at, or None where it ends: it arrives, or it comes no nearer to its next joints
        for ``turn_after_s`` on its straight path, then on its folded path, then on its way back to where it started, as
        where an obstacle stops it. A goal solved again elsewhere leaves the folded path."""
        if turn.via and np.max(np.abs(sent - turn.via[0])) <= TURNED_RAD:
            turn.via.pop(0)
        now = self._clock.now()
        turning_to = turn.to
        ahead = turn.via[0] if turn.via else turning_to
        checked_at, checked, checked_ahead = turn.moved
        if np.max(np.abs(ahead - checked_ahead)) > SAME_GOAL_RAD:  # a new leg, or a goal that moved
            turn.moved = (now, sent, ahead)
        elif now - checked_at >= self._tuning.turn_after_s:
            if np.max(np.abs(ahead - sent)) > np.max(np.abs(ahead - checked)) - STALLED_RAD:
                pos, rot = self._kin.miss(target, sent)
                if pos <= MISS_M and rot <= MISS_RAD:  # an obstacle holds it just short of its goal
                    return None
                near = np.max(np.abs(turning_to - sent)) <= FOLD_AFTER_RAD  # a fold costs more than it can gain
                turned_from = turn.start
                if turn.leg is _Leg.STRAIGHT and not near:  # the straight path is blocked: back, fold, turn, unfold
                    turn.via, turn.leg = self._folded_path(turned_from, turning_to), _Leg.FOLDED
                    return turning_to
                if turn.leg is _Leg.FOLDED and not near:  # the arm goes back to where it reached from before the turn
                    logger.warning(
                        f'The turn to {np.round(turning_to, 3)} stalls at {np.round(sent, 3)}; going back to '
                        f'{np.round(turned_from, 3)}'
                    )
                    self._failed, turn.via, turn.leg = (turning_to, target), [], _Leg.BACK
                    return turned_from
                way = 'way back' if turn.leg is _Leg.BACK else 'turn'
                logger.warning(f'The {way} to {np.round(turning_to, 3)} stops at {np.round(sent, 3)}; following')
                return None
            turn.moved = (now, sent, ahead)
        if not turn.via and np.max(np.abs(sent - turning_to)) <= TURNED_RAD:
            return None
        if turn.leg is _Leg.BACK:  # a goal solved again can be the turn that stalled
            return turning_to
        solved = self._turn_goal(turn, target)
        if turn.via and np.max(np.abs(solved - turning_to)) > SAME_GOAL_RAD:
            turn.via = []  # the turn goes elsewhere, as back to the posture it started from
        return solved

    def _folded_path(self, start: np.ndarray, answer: np.ndarray) -> list[np.ndarray]:
        """The joints that a folded turn passes: the arm goes back to the joints ``start`` where the turn started, then
        the elbow and the wrist fold, then joint 2, then joint 1 turns, and the arm unfolds, so that it sweeps near the
        base. The way back opens the gap that the straight turn closed: an arm that rests against an obstacle can come
        nearer to it as it folds. Folding the elbow first takes the arm nearer to the base."""
        return [
            start,
            np.concatenate([start[:2], self._tuck[1:]]),
            np.concatenate([[start[0]], self._tuck]),
            np.concatenate([[answer[0]], self._tuck]),
        ]

    def _turn_goal(self, turn: _Turn, target: geom.Transform3D) -> np.ndarray:
        """The joints that ``turn`` moves to: the answer of the last search that ended, also where the target moved on
        while the search ran. A search starts for ``target`` every ``turn_after_s``, and at once where ``target`` left
        the target of that answer. Thus the turn does not wait for a moving target to stop."""
        now = self._clock.now()
        if self._search is None and (
            now - turn.checked_at >= self._tuning.turn_after_s or not self._same_target(turn.target, target)
        ):
            turn.checked_at = now
            self._search = _Search(self._goal_search(turn, target), target)
        search = self._search
        if search is None or (solved := self._searched()) is None:
            return turn.to
        turn.target = search.target
        return solved

    def _goal_search(self, turn: _Turn, target: geom.Transform3D) -> Generator[int, None, np.ndarray]:
        """Of the IK answer for the arm-base ``target`` from the joints sent and the nearest pose of the posture that
        ``turn`` started from, the one of least cost."""
        sent = self._sent
        back = yield from self._kin.reach_steps(target, turn.start, *self._range, REACH_FOLLOWS, self._own_room)
        blocked = self._blocked(back)
        yield CHECK_STEPS
        answer = yield from self._kin.ik_steps(target, sent, *self._range, accept=self._can_turn_to)
        if answer is None:  # the IK from the joints part way through the turn can miss the answer the turn goes to
            answer = turn.to
        sent = self._sent  # the turn went on while the search ran
        if blocked:  # an obstacle stops the arm on its way back
            back = sent
        return back if self._cost(target, back, sent) <= self._cost(target, answer, sent) else answer

    def _can_turn_to(self, q: np.ndarray) -> bool:
        """Whether the arm can turn to the joints ``q``: a turn that its own parts stop starts again and again."""
        room = None if self._own_room is None else self._own_room(q)
        return not self._blocked(q) and (room is None or bool(np.all(room.distances >= -OWN_ROOM_MISS_M)))

    def _cost(self, target: geom.Transform3D, q: np.ndarray, sent: np.ndarray) -> float:
        """The cost of the posture ``q`` for the arm-base ``target`` from the joints ``sent``."""
        travel = float(np.max(np.abs(q - sent)))
        return self._kin.miss_m(target, q) + self._tuning.travel_cost_m_per_rad * travel
