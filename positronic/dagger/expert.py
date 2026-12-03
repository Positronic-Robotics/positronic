"""The parts that the scripted experts of the simulated tasks share: the statics of an arm, the commanded pose that
moves toward a goal, the idle arm, the grasp of an object from above, the path that the source that drives keeps to,
the console that takes over and hands back, the expert policy, and the readers of an observation and of the ground
truth.

An expert is the teleoperator of a DAgger run, the manager of a ``Dagger``. It observes the pose at ``GRIPPER_SITE``
and the grip of each arm. It reads the ground truth of the scene through a receiver of its own, which the rig connects
to the ``gt_state`` signal of the sim. While it drives, it sends a pose at ``GRIPPER_SITE`` and a grip on the channels
of each arm. While it watches, it sends no commands. An arm of ``None`` is the one arm of a rig whose channels carry no
arm name.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar, Generic, Protocol, TypeVar

import numpy as np
from eval_vocabulary.episode import GT_STATE_GRIPPER_CONTACT, GT_STATE_OBJECTS, GT_STATE_POSE, GT_STATE_SIGNAL

import pimm
from positronic import geom, keys
from positronic.drivers.roboarm.command import CartesianPosition
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, ee_frames_entry
from positronic.policy.base import Commands, Obs, Policy, PolicyRun, Runtime, Step
from positronic.policy.keys import LICENSE, TYPE

# The rotation of a grip point whose approach axis z points down.
DOWN = geom.Rotation.from_euler([np.pi, 0.0, 0.0])
# The phases of the path of an expert.
PhaseT = TypeVar('PhaseT', bound=Enum)
# The grip point of an arm whose grip closes at ``GRIPPER_SITE``.
AT_GRIPPER_SITE = geom.Transform3D()
PERIOD_NS = 20_000_000  # the time between two steps of an expert
APPROACH_HEIGHT = 0.08  # m, the height of the grip point above the grasp pose before the expert goes down


@dataclass(frozen=True)
class CommandTuning:
    """How the commanded pose of a grip point moves toward a goal and how far it can get from the grip point. When the
    grip point is at a sub-goal, keeps to its path or is stuck short of it. When the grip is open, and how long it
    closes and opens."""

    speed: float = 0.15  # m/s, the largest speed of the commanded pose
    turn_speed: float = 1.5  # rad/s, the largest turn speed of the commanded pose
    track_m: float = 0.05  # the largest distance of the commanded pose from the grip point before it goes back there
    track_rad: float = 0.3  # the largest angle of the commanded pose from the grip point before it goes back there
    still_m: float = 0.003  # the largest move of a grip point that stays still
    still_rad: float = 0.03  # the largest turn of a grip point that stays still
    stuck_sec: float = 0.5  # how long a grip point stays still, short of its goal, before the expert takes it as stuck
    reach_m: float = 0.012  # the largest distance from a sub-goal pose of a grip point that is at it
    reach_rad: float = 0.15  # the largest angle from a sub-goal pose of a grip point that is at it
    keep_m: float = 0.025  # the largest distance from its path of a grip point that keeps to it
    keep_rad: float = 0.3  # the largest angle from its path of a grip point that keeps to it
    open_grip: float = 0.1  # the largest observed grip of an open grip
    # How long the grip closes, from the first observed grip past ``open_grip``, before the expert checks that it holds
    # the object.
    close_sec: float = 0.6
    open_sec: float = 0.6  # how long the grip opens before the expert checks where the object is


# The command tuning of an expert that gets none.
COMMAND_TUNING = CommandTuning()


@dataclass(frozen=True)
class ArmStatics:
    """What an expert knows of an arm that its observation does not give."""

    grip_point: geom.Transform3D  # where the grip closes, measured from ``GRIPPER_SITE``
    mount: np.ndarray  # the base of the arm in the rig's world frame
    # Where the expert moves the grip point to get the arm out of the way, measured from the mount. The grip point
    # points down there, so the IK must reach it with the grip down.
    park: np.ndarray
    command: CommandTuning = field(default=COMMAND_TUNING, kw_only=True)  # how the expert commands the arm


def yaw(rotation: geom.Rotation) -> float:
    """The angle about z of the x axis of ``rotation``."""
    x_axis = rotation.as_rotation_matrix[:, 0]
    return float(np.arctan2(x_axis[1], x_axis[0]))


def down(rotation: geom.Rotation) -> geom.Rotation:
    """The rotation of a grip point that points down, with the yaw of ``rotation``."""
    return geom.Rotation.from_euler([0.0, 0.0, yaw(rotation)]) * DOWN


def wrap(angle: float) -> float:
    """``angle`` in [-pi, pi]."""
    return float(np.angle(np.exp(1j * angle)))


def apart(first: geom.Transform3D, second: geom.Transform3D, limit_m: float, limit_rad: float) -> bool:
    """Whether ``first`` is more than ``limit_m`` or ``limit_rad`` from ``second``."""
    far = np.linalg.norm(first.translation - second.translation) > limit_m
    return bool(far or (first.rotation.inv * second.rotation).angle > limit_rad)


def toward(pose: geom.Transform3D, goal: geom.Transform3D, step_m: float, step_rad: float) -> geom.Transform3D:
    """``pose`` moved toward ``goal`` by not more than ``step_m`` and ``step_rad``."""
    move = np.linalg.norm(goal.translation - pose.translation) / step_m
    steps = max(move, (pose.rotation.inv * goal.rotation).angle / step_rad)
    return goal if steps <= 1.0 else pose.interpolate(goal, float(1.0 / steps))


def holds(
    pose: geom.Transform3D,
    grip: float,
    position: np.ndarray,
    contact: bool,
    hold_m: float,
    held_grip: tuple[float, float],
) -> bool:
    """Whether a grip point at ``pose`` with the observed ``grip`` holds the object at ``position``, which a finger
    touches if ``contact``: the object is not more than ``hold_m`` from the grip point, and the grip closed on it to a
    value in the range ``held_grip``."""
    in_grip = held_grip[0] <= grip <= held_grip[1]
    return bool(contact and in_grip and np.linalg.norm(pose.translation - position) <= hold_m)


class CommandedPose:
    """The commanded pose of a grip point. It moves toward a goal as ``tuning`` says, and goes back to the grip point
    when the arm does not follow it."""

    def __init__(self, start: geom.Transform3D, now_ns: int, tuning: CommandTuning):
        self._tuning = tuning
        self.restart(start, now_ns)

    def restart(self, pose: geom.Transform3D, now_ns: int) -> None:
        """Command ``pose``, the pose of the grip point at ``now_ns``."""
        self.pose = pose
        self._time_ns = now_ns

    def follow(self, pose: geom.Transform3D) -> None:
        """Go back to ``pose``, the pose of the grip point, if the commanded pose is too far from it."""
        if apart(pose, self.pose, self._tuning.track_m, self._tuning.track_rad):
            self.pose = pose

    def advance(self, goal: geom.Transform3D, now_ns: int) -> geom.Transform3D:
        seconds, self._time_ns = (now_ns - self._time_ns) / 1e9, now_ns
        if seconds > 0:
            self.pose = toward(self.pose, goal, self._tuning.speed * seconds, self._tuning.turn_speed * seconds)
        return self.pose


class Stillness:
    """The time from which a grip point stays still: not more than the ``still_m`` and the ``still_rad`` of ``tuning``
    from where it was then."""

    def __init__(self, start: geom.Transform3D, now_ns: int, tuning: CommandTuning):
        self._tuning = tuning
        self.restart(start, now_ns)

    def restart(self, pose: geom.Transform3D, now_ns: int) -> None:
        """Watch the grip point from ``pose`` at ``now_ns``."""
        self._pose, self.since_ns = pose, now_ns

    def update(self, pose: geom.Transform3D, now_ns: int) -> None:
        """Restart at ``pose`` if the grip point moved past the still limits."""
        if apart(pose, self._pose, self._tuning.still_m, self._tuning.still_rad):
            self.restart(pose, now_ns)

    def stuck(self, now_ns: int, since_ns: int | None = None) -> bool:
        """Whether a grip point that stays still from ``since_ns``, or from ``since_ns`` of this watch, is stuck at
        ``now_ns``: still for the ``stuck_sec`` of ``tuning``."""
        return now_ns - (self.since_ns if since_ns is None else since_ns) >= self._tuning.stuck_sec * 1e9


class IdleArm:
    """The commands of an arm that does not do the task: its grip point moves to the park position of the arm, with the
    grip open."""

    def __init__(self, arm: str | None, statics: ArmStatics, obs: Obs, now_ns: int):
        self._arm, self._statics = arm, statics
        self._command = CommandedPose(grip_pose(obs, arm, statics.grip_point), now_ns, statics.command)

    def commands(self, obs: Obs, now_ns: int, drives: bool) -> dict[str, Any]:
        """The commands of the arm at ``now_ns``. While the expert does not drive, the commanded pose stays at the grip
        point."""
        pose = grip_pose(obs, self._arm, self._statics.grip_point)
        if drives:
            self._command.follow(pose)
        else:
            self._command.restart(pose, now_ns)
        goal = geom.Transform3D(self._statics.mount + self._statics.park, down(self._command.pose.rotation))
        return arm_commands(self._command.advance(goal, now_ns), 0.0, self._arm, self._statics.grip_point)


class GraspPhase(Enum):
    """A sub-goal of an arm that takes an object from above, in the order of its path."""

    RISE = 'rise'  # up to the approach height, with the grip open
    ABOVE = 'above'  # to the approach pose above the grasp pose
    DOWN = 'down'  # to the grasp pose
    CLOSE = 'close'  # close the grip at the grasp pose


class Grasp:
    """The grasp sub-goal of an arm, which it picks from the state at each step as ``tuning`` says, and the pose of that
    sub-goal. So that an arm that sags gets to the approach height, ``RISE`` goes ``rise_margin`` past it. An arm in
    ``ABOVE`` that sags by more than ``rise_margin`` goes back to ``RISE``."""

    def __init__(self, rise_margin: float, tuning: CommandTuning):
        self._rise_margin = rise_margin
        self._tuning = tuning
        # The time at which the observed grip first got past the ``open_grip`` of ``tuning`` in ``CLOSE``, or ``None``.
        self._closing_ns: int | None = None

    def pick(
        self, last: Enum | None, pose: geom.Transform3D, grip: float, grasp: geom.Transform3D, keep: bool, now_ns: int
    ) -> GraspPhase:
        """The sub-goal of a grip point at ``pose`` with the observed ``grip``, for the grasp pose ``grasp``, after the
        phase ``last``. ``keep`` holds the arm in ``DOWN`` and ``CLOSE`` at the keep limits, as in those phases."""
        if last != GraspPhase.CLOSE:
            self._closing_ns = None
        offset, tuning = pose.translation - grasp.translation, self._tuning
        keep = keep or last in (GraspPhase.DOWN, GraspPhase.CLOSE)
        limit_m, limit_rad = (tuning.keep_m, tuning.keep_rad) if keep else (tuning.reach_m, tuning.reach_rad)
        if last == GraspPhase.CLOSE and grip > tuning.open_grip and np.linalg.norm(offset) <= limit_m:
            self._closing_ns = now_ns if self._closing_ns is None else self._closing_ns
            if now_ns - self._closing_ns < tuning.close_sec * 1e9:
                return GraspPhase.CLOSE
        turn = (pose.rotation.inv * grasp.rotation).angle
        if grip <= tuning.open_grip and np.linalg.norm(offset[:2]) <= limit_m and turn <= limit_rad:
            if abs(offset[2]) <= tuning.reach_m:
                return GraspPhase.CLOSE
            if 0.0 < offset[2] <= APPROACH_HEIGHT + tuning.reach_m:
                return GraspPhase.DOWN
        if offset[2] < APPROACH_HEIGHT - (self._rise_margin if last == GraspPhase.ABOVE else tuning.reach_m):
            return GraspPhase.RISE
        return GraspPhase.ABOVE

    def goal(self, phase: GraspPhase, grasp: geom.Transform3D, here: geom.Transform3D) -> geom.Transform3D:
        """The pose of the sub-goal ``phase`` for the grasp pose ``grasp``. ``here`` is the commanded pose."""
        if phase == GraspPhase.RISE:
            height = grasp.translation[2] + APPROACH_HEIGHT + self._rise_margin
            return geom.Transform3D(np.append(here.translation[:2], height), grasp.rotation)
        height = APPROACH_HEIGHT if phase == GraspPhase.ABOVE else 0.0
        return geom.Transform3D(grasp.translation + [0.0, 0.0, height], grasp.rotation)


@dataclass(frozen=True)
class PathTuning:
    """When the source that drives leaves the path of an expert: its grip point gets ``leave_m`` past its nearest
    distance to the sub-goal, or it gets no ``progress_m`` nearer for ``stall_sec``."""

    leave_m: float = 0.04
    progress_m: float = 0.005
    stall_sec: float = 1.5


# The tuning of the path of an expert that gets none.
PATH_TUNING = PathTuning()


class PathState(Enum):
    """The state of the source that drives on the path of an expert, as ``PathWatch`` gives it."""

    ON = 'on'  # it keeps to the path
    LEFT = 'left'  # it moved the arm, then left the path or got no nearer for the stall time
    STILL = 'still'  # it did not move the arm for longer than the stall time


class PathWatch(Generic[PhaseT]):
    """Whether the source that drives keeps to the path of an expert: it moves the arm on toward each sub-goal, and
    never back to an earlier phase. ``rank`` gives how far each phase is along the path, and ``tuning`` says when the
    source leaves it."""

    def __init__(self, rank: Mapping[PhaseT, int], tuning: PathTuning):
        self._rank = rank
        self._tuning = tuning
        self.restart()

    def restart(self) -> None:
        """Watch the path from the next step."""
        self._phase: PhaseT | None = None
        self._nearest = np.inf
        self._since_ns = 0
        # The source that drives moved the arm since the restart: to a later phase, or nearer to a sub-goal
        self._moved = False

    def update(self, phase: PhaseT, distance: float, now_ns: int) -> PathState:
        """Watch the step at ``now_ns``, with the arm in ``phase`` at ``distance`` from its sub-goal."""
        if self._phase is not None and self._rank[phase] < self._rank[self._phase]:
            return PathState.LEFT
        if phase != self._phase or distance < self._nearest - self._tuning.progress_m:
            self._moved = self._moved or self._phase is not None
            self._phase, self._nearest, self._since_ns = phase, distance, now_ns
        if distance > self._nearest + self._tuning.leave_m:
            return PathState.LEFT
        if now_ns - self._since_ns > self._tuning.stall_sec * 1e9:
            return PathState.LEFT if self._moved else PathState.STILL
        return PathState.ON


class ExpertState(Enum):
    """The state of an expert, as ``Console`` gives it."""

    DRIVES = 'drives'  # it sends commands
    WATCHES = 'watches'  # it sends no commands


class Console(Generic[PhaseT]):
    """When an expert drives, as the console of a person says it. ``rank`` gives how far each phase is along the path of
    the expert. The expert takes over when the source that drives leaves its path, as ``path`` says. After a takeover,
    it hands back at a phase of a higher rank than at the takeover, and not lower than ``hand_back_from``. An expert
    that takes over from a source that did not move the arm, as from ``RoundZeroPolicy``, never hands back."""

    def __init__(self, rank: Mapping[PhaseT, int], hand_back_from: PhaseT, *, path: PathTuning):
        self._rank = rank
        self._hand_back_rank = rank[hand_back_from]
        self._path = PathWatch(rank, path)
        self._state = ExpertState.WATCHES
        # The rank of the phase at the takeover, while the expert drives and hands back after
        self._taken_rank: int | None = None

    def update(self, phase: PhaseT, distance: float, now_ns: int) -> ExpertState:
        """Take over or hand back at ``now_ns``, with the arm in ``phase`` at ``distance`` from its sub-goal."""
        rank = self._rank[phase]
        if self._state is ExpertState.WATCHES:
            path_state = self._path.update(phase, distance, now_ns)
            self._state = ExpertState.WATCHES if path_state is PathState.ON else ExpertState.DRIVES
            self._taken_rank = rank if path_state is PathState.LEFT else None
        elif self._taken_rank is not None and self._taken_rank < rank and rank >= self._hand_back_rank:
            self._state, self._taken_rank = ExpertState.WATCHES, None
            self._path.restart()
        return self._state


@dataclass(frozen=True)
class Move:
    """What an expert does at a step: its commands, the phase of the arm that does the task, and the distance of the
    grip point of that arm from the sub-goal of the phase."""

    commands: Commands
    phase: Enum
    distance: float


class Script(Protocol):
    """What a scripted expert does in one episode. ``RANK`` gives how far each phase is along its path: a phase of a
    lower rank after a phase is a step back. The expert hands back from the phase ``HAND_BACK_FROM`` on."""

    RANK: ClassVar[Mapping[Any, int]]
    HAND_BACK_FROM: ClassVar[Enum]

    def move(self, obs: Obs, truth: Mapping[str, Any], now_ns: int, drives: bool) -> Move:
        """The move at ``now_ns`` for ``obs`` and the ground truth ``truth``, while the expert ``drives`` or not."""
        ...


class MakeScript(Protocol):
    """Makes the script of an episode from ``now_ns``, whose first observation is ``obs`` and ground truth ``truth``."""

    def __call__(self, obs: Obs, truth: Mapping[str, Any], now_ns: int) -> Script: ...


class ScriptedExpert(Policy):
    """A scripted expert, a teleoperator, which states the identity ``name``, the license ``license`` and the frames
    ``frames``. ``truth`` gets the ground truth of the sim. ``script`` makes the script of each episode. ``path`` says
    when the source that drives leaves the path of the script."""

    def __init__(
        self,
        truth: pimm.SignalReceiver[Mapping[str, Any]],
        *,
        name: str,
        license: str,
        frames: Mapping[str, EEFrame],
        script: MakeScript,
        path: PathTuning = PATH_TUNING,
    ):
        self._truth = truth
        self._name = name
        self._license = license
        self._frames = dict(frames)
        self._script = script
        self._path = path

    def meta(self) -> dict[str, Any]:
        return {TYPE: self._name, LICENSE: self._license, **ee_frames_entry(self._frames)}

    def run(self, runtime: Runtime) -> PolicyRun:
        obs = yield
        script = self._script(obs, read_truth(self._truth), runtime.time_ns)
        console = Console(script.RANK, script.HAND_BACK_FROM, path=self._path)
        drives = False
        while True:
            now = runtime.time_ns
            move = script.move(obs, read_truth(self._truth), now, drives)
            drives = console.update(move.phase, move.distance, now) is ExpertState.DRIVES
            obs = yield Step(move.commands if drives else {}, now + PERIOD_NS)


def frames(arms: Iterable[str | None]) -> dict[str, EEFrame]:
    """The frame of each pose that an expert reads and commands on the arms ``arms``: ``GRIPPER_SITE``."""
    poses = []
    for arm in arms:
        poses += [f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}']
        poses += [f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.POSE_SUFFIX}']
    return dict.fromkeys(poses, EEFrame(site=GRIPPER_SITE))


def grip_pose(obs: Obs, arm: str | None = None, grip_point: geom.Transform3D = AT_GRIPPER_SITE) -> geom.Transform3D:
    """The pose of the grip point ``grip_point`` of ``arm`` in ``obs``, in the rig's world frame."""
    ee_pose = np.asarray(obs[f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}'])
    return geom.Transform3D.from_vector(ee_pose, geom.Rotation.Representation.QUAT) * grip_point


def grip(obs: Obs, arm: str | None = None) -> float:
    """The observed grip of ``arm`` in ``obs``: 0 open, 1 closed."""
    return float(obs[keys.arm_channel(keys.GRIP, arm)])


def arm_commands(
    pose: geom.Transform3D, grip: float, arm: str | None = None, grip_point: geom.Transform3D = AT_GRIPPER_SITE
) -> dict[str, Any]:
    """The commands that move the grip point ``grip_point`` of ``arm`` to ``pose`` and set its grip."""
    return {
        keys.arm_channel(keys.ROBOT_COMMAND, arm): CartesianPosition(pose * grip_point.inv),
        keys.arm_channel(keys.TARGET_GRIP, arm): grip,
    }


def object_key(name: str, field: str) -> str:
    """The key of ``field`` of the object ``name`` in a value of the ``gt_state`` signal of a sim."""
    return f'.{GT_STATE_OBJECTS}.{name}.{field}'


def read_truth(truth: pimm.SignalReceiver[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The last ground truth that ``truth`` got. Raise ``ValueError`` when it got none."""
    message = truth.read()
    if message is None:
        raise ValueError(
            f'The scripted expert has no ground truth. Connect its receiver to the {GT_STATE_SIGNAL} signal of the sim'
        )
    return message.data


def object_pose(truth: Mapping[str, Any], name: str) -> np.ndarray:
    """The pose of the object ``name`` in the ground truth ``truth``: [x, y, z, qw, qx, qy, qz]. Raise ``ValueError``
    when ``truth`` gives no pose of the object."""
    if object_key(name, GT_STATE_POSE) not in truth:
        raise ValueError(
            f'The scripted expert has no ground truth of {name!r}. Connect its receiver to the {GT_STATE_SIGNAL} '
            'signal of the sim'
        )
    return np.asarray(truth[object_key(name, GT_STATE_POSE)], dtype=np.float64)


def touched(truth: Mapping[str, Any], name: str) -> bool:
    """Whether a finger touches the object ``name`` in the ground truth ``truth``."""
    return bool(truth[object_key(name, GT_STATE_GRIPPER_CONTACT)])
