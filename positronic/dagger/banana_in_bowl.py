"""The scripted expert of RoboLab's ``BananaInBowlTask``: the teleoperator of a run. It puts the banana in the bowl with
one arm of the two-arm YAM.

The expert observes the pose and the grip of each arm. It reads the ground truth of the scene through a receiver of its
own, as the RoboLab env server sends it. It sends a pose at ``GRIPPER_SITE`` and a grip on the channels of each arm. At
each step it picks its sub-goal from the state. So it can take over at any pose and grip.

The expert sends no commands while it watches. It takes over when the source that drives leaves its path, drives to
its next sub-goal, and hands back. It does not hand back before the grip holds the banana, so that a correction before
the grasp holds the descent too. An expert that takes over from a source that did not move the arm, as in round 0 of
DAgger, never hands back::

    expert = BananaInBowlExpert.for_yam(
        '...', truth, grip_point=grip_point, reach=reach, rest_yaw=rest_yaw, wrist_turn=wrist_turn, park=park
    )
    rollout = Rollout(task, SwitchHold(Dagger(policy, expert), embodiment.commands, {}), writer)

``positronic.cfg.dagger.banana_in_bowl_expert`` gives the statics of the YAM.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Self

import numpy as np

import pimm
from positronic import geom, keys
from positronic.dagger.expert import (
    COMMAND_TUNING,
    DOWN,
    PATH_TUNING,
    ArmStatics,
    CommandedPose,
    CommandTuning,
    Grasp,
    GraspPhase,
    IdleArm,
    Move,
    PathTuning,
    ScriptedExpert,
    Stillness,
    arm_commands,
    down,
    frames,
    grip,
    grip_pose,
    holds,
    object_pose,
    touched,
    wrap,
    yaw,
)
from positronic.policy.base import Obs
from positronic.simulator.robolab import keys as robolab_keys
from positronic.simulator.robolab import yam_spec

BANANA = 'banana'
BOWL = 'bowl'
# The YCB banana of RoboLab, in its own frame, whose origin is the centre of its bounding box. The grasp point is in the
# thick middle of its body, and the long axis is the direction of the body at that point.
GRASP_POINT = np.array([-0.034, -0.015, 0.0])
LONG_AXIS = np.array([0.11, 0.994, 0.0]) / np.linalg.norm([0.11, 0.994, 0.0])
BOWL_HALF_HEIGHT = 0.0275  # m, of the YCB bowl of RoboLab, whose origin is the centre of its bounding box
# m, the largest distance in the plane of the banana origin from the bowl centre at which the banana is in the bowl. A
# banana that falls on the rim and off it rests farther.
IN_BOWL_M = 0.05
DROP_M = 0.03  # m, the largest distance in the plane of the banana origin from the bowl centre at which it lets go
# m, how far from the bowl centre toward the mount of the arm the expert carries the banana origin
DROP_SHIFT = 0.02
GRASP_HEIGHT = 0.005  # m, the height of the grip point above the grasp point when the grip closes
CARRY_CLEAR = 0.07  # m, the height of the grip point above the bowl rim while it carries the banana
RELEASE_CLEAR = 0.035  # m, the height of the grip point above the bowl rim when it lets go
# The default tilt of the approach axis away from the mount, for a goal past the reach of the arm: the tilt per m past
# it, and the largest tilt.
TILT_PER_M = np.radians(60.0) / 0.16
MAX_TILT = np.radians(60.0)
HOLD_M = 0.1  # the largest distance from the grip point of the origin of a banana in the grip
HELD_GRIP = (0.3, 0.9)  # the default observed grip of a grip that closes on the banana and stops before its end
CLEAR_M = 0.12  # m, the least distance in y of the grip point of an arm out of the way from the banana
# The poses of the banana and the bowl in the scene file of ``BananaInBowlTask``, from the env origin: the position, and
# the rotation as a quaternion wxyz.
BANANA_AT = ((0.5097271, -0.1158069, 0.0211774), (0.99999917, -0.00061546825, -0.0011157601, -0.0000106499065))
BOWL_AT = ((0.5611013, 0.1526149, 0.0303494), (0.9999998, -0.00038121603, -0.00044255334, 0.00005450022))
LAYOUT_APART_M = 0.2  # m, the least distance in the plane between the banana and the bowl of a layout


class Phase(Enum):
    """A sub-goal of the expert besides the grasp, in the order of its path."""

    LIFT = 'lift'  # up to the carry height with the banana in the grip
    CARRY = 'carry'  # at the carry height, until the banana is above the bowl
    LOWER = 'lower'  # down to the release height above the bowl
    OPEN = 'open'  # open the grip, so that the banana falls into the bowl
    RETREAT = 'retreat'  # up to the carry height with the grip open, while the banana is in the bowl
    PARK = 'park'  # to the park position, while another arm is in the way


@dataclass(frozen=True)
class ReachStatics(ArmStatics):
    """The statics of an arm that say where its grip point can point straight down, how it tilts past that, and the
    observed grip that holds the banana."""

    reach: float  # m, the distance in the horizontal plane from the mount up to which the grip point can point down
    # The yaw of the grip point, measured from the direction from the mount to it, at which the wrist is in the middle
    # of its range, and the largest turn from it that the wrist can take, in rad.
    rest_yaw: float
    wrist_turn: float
    # m, the margin of ``Grasp``, and how far past the carry height ``LIFT`` goes, so that an arm that sags gets to it.
    # An arm in ``CARRY`` that sags by more than this goes back to ``LIFT``.
    rise_margin: float = 0.03
    tilt_per_m: float = TILT_PER_M  # rad/m, the tilt per m past ``reach``
    max_tilt: float = MAX_TILT  # rad, the largest tilt
    held_grip: tuple[float, float] = HELD_GRIP  # the range of the observed grip of a grip that holds the banana

    def __post_init__(self):
        # Above pi / 2, one of two grasp yaws pi apart is in the range. At pi, the wrist has no limit.
        if not np.pi / 2 < self.wrist_turn <= np.pi:
            raise ValueError(
                'The wrist turn must be above 90 and not above 180 degrees, '
                f'not {np.degrees(self.wrist_turn):.10g} degrees'
            )


def in_bowl(banana: np.ndarray, bowl: np.ndarray) -> bool:
    """Whether the origin of ``banana`` is near the centre of ``bowl`` and below the middle of the bowl wall. A banana
    that rests on the rim is higher."""
    inside = np.linalg.norm(banana[:2] - bowl[:2]) <= IN_BOWL_M
    return bool(inside and banana[2] <= bowl[2] + BOWL_HALF_HEIGHT / 2)


def grasp_point(banana: np.ndarray) -> np.ndarray:
    """The grasp point of ``banana``, a pose in the layout of ``gt_state``, in the rig's world frame."""
    return geom.Transform3D(banana[:3], geom.Rotation.from_quat(banana[3:]))(GRASP_POINT)


def grasp_yaw(banana: np.ndarray) -> float:
    """A yaw of the grip that closes across the long axis of ``banana``. The yaw plus pi closes the same way."""
    axis = geom.Rotation.from_quat(banana[3:])(LONG_AXIS)
    return float(np.arctan2(axis[1], axis[0]) + np.pi / 2)


def layout(rng: np.random.Generator, move_m: float, turn_rad: float) -> dict[str, Any]:
    """A scene state of ``BananaInBowlTask``, as ``robolab_keys.STATE`` takes it. It moves the banana and the bowl up to
    ``move_m`` in x and in y from the scene file, ``LAYOUT_APART_M`` or more apart, and turns the banana up to
    ``turn_rad`` about z."""
    while True:
        banana = np.add(BANANA_AT[0], [*rng.uniform(-move_m, move_m, 2), 0.0])
        bowl = np.add(BOWL_AT[0], [*rng.uniform(-move_m, move_m, 2), 0.0])
        if np.linalg.norm(banana[:2] - bowl[:2]) > LAYOUT_APART_M:
            break
    spin = geom.Rotation.from_euler([0.0, 0.0, rng.uniform(-turn_rad, turn_rad)])
    quat = (spin * geom.Rotation.from_quat(BANANA_AT[1])).as_quat
    return {
        robolab_keys.STATE_RIGID_OBJECTS: {
            BANANA: {robolab_keys.STATE_ROOT_POSE: [*banana.tolist(), *quat.tolist()]},
            BOWL: {robolab_keys.STATE_ROOT_POSE: [*bowl.tolist(), *BOWL_AT[1]]},
        }
    }


class BananaInBowl:
    """The sub-goal of the arm that puts the banana in the bowl, which it picks from the state at each step, and the
    pose that it commands. The grasp points down, with the grip across the long axis of the banana."""

    def __init__(self, start: geom.Transform3D, statics: ReachStatics, now_ns: int):
        """``start`` is the pose of the grip point."""
        self._statics = statics
        self.phase: GraspPhase | Phase | None = None
        self.goal = start  # the pose of the sub-goal of the phase
        self._grasp = Grasp(statics.rise_margin, statics.command)
        self._command = CommandedPose(start, now_ns, statics.command)
        self._phase_ns = now_ns
        self._yaw = wrap(yaw(start.rotation) - self._heading(start.translation))  # from the heading, before the tilt
        self._still = Stillness(start, now_ns, statics.command)
        self._turned = False  # whether the arm took the other grasp rotation as it stayed still, since the last grasp

    def _heading(self, point: np.ndarray) -> float:
        """The angle about z of the direction from the mount to ``point``."""
        away = point[:2] - self._statics.mount[:2]
        return float(np.arctan2(away[1], away[0]))

    def _tilted(self, turn: float, goal: np.ndarray) -> geom.Rotation:
        """The rotation of a grip point at ``goal`` with the yaw ``turn`` from the heading of ``goal``, tilted away
        from the mount past the reach."""
        away = np.linalg.norm(goal[:2] - self._statics.mount[:2])
        tilt = float(np.clip((away - self._statics.reach) * self._statics.tilt_per_m, 0.0, self._statics.max_tilt))
        return (
            geom.Rotation.from_euler([0.0, 0.0, self._heading(goal)])
            * geom.Rotation.from_euler([0.0, -tilt, 0.0])
            * geom.Rotation.from_euler([0.0, 0.0, turn])
            * DOWN
        )

    def _grasp_pose(self, banana: np.ndarray) -> geom.Transform3D:
        point = grasp_point(banana)
        across = grasp_yaw(banana) - self._heading(point)
        near, far = sorted((across, across + np.pi), key=lambda turn: abs(wrap(turn - self._yaw)))
        rests = abs(wrap(near - self._statics.rest_yaw)) <= self._statics.wrist_turn
        self._yaw = near if rests or self._turned else far
        return geom.Transform3D(point + [0.0, 0.0, GRASP_HEIGHT], self._tilted(self._yaw, point))

    def _drop(self, pose: geom.Transform3D, banana: np.ndarray, bowl: np.ndarray) -> np.ndarray:
        """Where the grip point carries the banana: the point at the carry height that puts the banana origin above
        the bowl centre, ``DROP_SHIFT`` toward the mount."""
        toward_mount = self._statics.mount[:2] - bowl[:2]
        target = bowl[:2] + DROP_SHIFT * toward_mount / np.linalg.norm(toward_mount)
        xy = target - (banana[:2] - pose.translation[:2])
        return np.append(xy, bowl[2] + BOWL_HALF_HEIGHT + CARRY_CLEAR)

    def _pick(
        self,
        pose: geom.Transform3D,
        grip: float,
        banana: np.ndarray,
        bowl: np.ndarray,
        contact: bool,
        clear: bool,
        now_ns: int,
    ) -> GraspPhase | Phase:
        statics, tuning = self._statics, self._statics.command
        if holds(pose, grip, banana[:3], contact, HOLD_M, statics.held_grip):
            release_z = bowl[2] + BOWL_HALF_HEIGHT + RELEASE_CLEAR
            if np.linalg.norm(banana[:2] - bowl[:2]) <= DROP_M:
                # An arm that stays still above the release height cannot get lower, most often as the banana touches
                # the bowl.
                low = pose.translation[2] <= release_z + tuning.reach_m
                stuck = self.phase in (Phase.LOWER, Phase.OPEN) and self._still.stuck(now_ns)
                return Phase.OPEN if low or stuck else Phase.LOWER
            carry_z = bowl[2] + BOWL_HALF_HEIGHT + CARRY_CLEAR
            if pose.translation[2] >= carry_z - (statics.rise_margin if self.phase == Phase.CARRY else tuning.reach_m):
                return Phase.CARRY
            return Phase.LIFT
        if self.phase == Phase.OPEN and now_ns - self._phase_ns < tuning.open_sec * 1e9:
            return Phase.OPEN
        if in_bowl(banana, bowl):
            return Phase.RETREAT
        if not clear:
            return Phase.PARK
        # An arm that stays still near the approach pose cannot get closer to it, most often at the edge of its reach.
        keep = self._still.stuck(now_ns)
        return self._grasp.pick(self.phase, pose, grip, self._grasp_pose(banana), keep, now_ns)

    def _goal(
        self, phase: GraspPhase | Phase, pose: geom.Transform3D, banana: np.ndarray, bowl: np.ndarray
    ) -> geom.Transform3D:
        here = self._command.pose
        carry_z = bowl[2] + BOWL_HALF_HEIGHT + CARRY_CLEAR
        match phase:
            case Phase.LIFT | Phase.RETREAT:
                return geom.Transform3D(
                    np.append(here.translation[:2], carry_z + self._statics.rise_margin), here.rotation
                )
            case Phase.CARRY:
                drop = self._drop(pose, banana, bowl)
                return geom.Transform3D(drop, self._tilted(self._yaw, drop))
            case Phase.LOWER:
                release = np.append(here.translation[:2], bowl[2] + BOWL_HALF_HEIGHT + RELEASE_CLEAR)
                return geom.Transform3D(release, here.rotation)
            case Phase.OPEN:
                return here
            case Phase.PARK:
                return geom.Transform3D(self._statics.mount + self._statics.park, down(here.rotation))
            case GraspPhase():
                return self._grasp.goal(phase, self._grasp_pose(banana), here)

    def command(
        self,
        pose: geom.Transform3D,
        grip: float,
        banana: np.ndarray,
        bowl: np.ndarray,
        contact: bool,
        clear: bool,
        now_ns: int,
        drives: bool,
    ) -> tuple[geom.Transform3D, float]:
        """The pose and the grip that the arm takes at ``now_ns``. ``pose`` and ``grip`` are what the arm is at.
        ``banana`` and ``bowl`` are poses in the layout of ``gt_state``: [x, y, z, qw, qx, qy, qz]. ``contact`` is
        whether a finger touches the banana. ``clear`` is whether each other arm is out of the way. While the expert
        does not drive, the commanded pose stays at ``pose``, so that a takeover starts there."""
        phase = self._pick(pose, grip, banana, bowl, contact, clear, now_ns)
        if phase != self.phase:
            self.phase, self._phase_ns = phase, now_ns
            grasping = phase in (GraspPhase.RISE, GraspPhase.ABOVE, GraspPhase.DOWN, Phase.PARK)
            self._turned = self._turned and grasping
        if not drives:
            self._command.restart(pose, now_ns)
            self._still.restart(pose, now_ns)
        self._still.update(pose, now_ns)
        goal, tuning = self._goal(phase, pose, banana, bowl), self._statics.command
        short = (pose.rotation.inv * goal.rotation).angle > tuning.reach_rad
        limit_m = tuning.reach_m if phase == GraspPhase.DOWN else tuning.keep_m
        far = np.linalg.norm(goal.translation - pose.translation) > limit_m
        # Still since the phase began, or longer
        stuck = self._still.stuck(now_ns, max(self._still.since_ns, self._phase_ns))
        if (short or far) and stuck and phase in (GraspPhase.RISE, GraspPhase.ABOVE, GraspPhase.DOWN):
            self._yaw, self._turned = self._yaw + np.pi, True
            self._command.pose = pose
            self._still.restart(pose, now_ns)
            goal = self._goal(phase, pose, banana, bowl)
        self._command.follow(pose)
        self.goal = goal
        closed = phase in (GraspPhase.CLOSE, Phase.LIFT, Phase.CARRY, Phase.LOWER)
        return self._command.advance(goal, now_ns), 1.0 if closed else 0.0


class _Script:
    """The script of the expert in one episode, which starts with ``obs`` and the ground truth ``truth``. ``arms``
    gives the statics of each arm as its channels name it. It picks the arm that holds the banana, or else the arm
    whose mount is nearer the banana. It moves the grip point of each other arm to its park position, with the grip
    open."""

    def __init__(self, arms: Mapping[str, ReachStatics], obs: Obs, truth: Mapping[str, Any], now_ns: int):
        self._arms = arms
        self._arm = self._pick_arm(obs, truth)
        self._task = BananaInBowl(self._grip_pose(obs, self._arm), arms[self._arm], now_ns)
        self._others = [other for other in arms if other != self._arm]
        self._idle = [IdleArm(other, arms[other], obs, now_ns) for other in self._others]

    def _grip_pose(self, obs: Obs, arm: str) -> geom.Transform3D:
        return grip_pose(obs, arm, self._arms[arm].grip_point)

    def _clear(self, obs: Obs, arm: str, banana: np.ndarray) -> bool:
        """Whether the grip point of ``arm`` is ``CLEAR_M`` or more from the banana, to the side of its mount."""
        side = np.sign(self._arms[arm].mount[1] - banana[1])
        return bool((self._grip_pose(obs, arm).translation[1] - banana[1]) * side >= CLEAR_M)

    def _pick_arm(self, obs: Obs, truth: Mapping[str, Any]) -> str:
        banana, contact = object_pose(truth, BANANA), touched(truth, BANANA)
        for arm in self._arms:
            if holds(self._grip_pose(obs, arm), grip(obs, arm), banana[:3], contact, HOLD_M, self._arms[arm].held_grip):
                return arm
        return min(self._arms, key=lambda arm: float(np.linalg.norm(self._arms[arm].mount[:2] - banana[:2])))

    def move(self, obs: Obs, truth: Mapping[str, Any], now_ns: int, drives: bool) -> Move:
        commands = {}
        for each in self._idle:
            commands.update(each.commands(obs, now_ns, drives))
        banana, bowl = (object_pose(truth, name) for name in (BANANA, BOWL))
        clear = all(self._clear(obs, other, banana) for other in self._others)
        here = self._grip_pose(obs, self._arm)
        contact = touched(truth, BANANA)
        pose, closed = self._task.command(here, grip(obs, self._arm), banana, bowl, contact, clear, now_ns, drives)
        commands.update(arm_commands(pose, closed, self._arm, self._arms[self._arm].grip_point))
        assert self._task.phase is not None, 'a command picks a phase'
        return Move(commands, self._task.phase, float(np.linalg.norm(self._task.goal.translation - here.translation)))


class BananaInBowlExpert(ScriptedExpert):
    """The scripted expert of ``BananaInBowlTask``, a teleoperator, which states the license ``license``. ``arms`` gives
    the statics of each arm as its channels name it. ``truth`` gets the ground truth of the env server. ``path`` says
    when the source that drives leaves the path of the expert."""

    WIRE_NAME = 'robolab_banana_in_bowl_expert'
    OBJECT = BANANA
    # How far each phase is along the path of the expert. ``PARK`` is off the path, at the rank of its start. A phase of
    # a lower rank after a phase is a step back.
    RANK = {
        Phase.PARK: 0,
        **{phase: rank for rank, phase in enumerate((*GraspPhase, *Phase)) if phase is not Phase.PARK},
    }
    HAND_BACK_FROM = Phase.LIFT

    def __init__(
        self,
        arms: Mapping[str, ReachStatics],
        license: str,
        truth: pimm.SignalReceiver[Mapping[str, Any]],
        *,
        path: PathTuning = PATH_TUNING,
    ):
        super().__init__(license, truth, frames(arms), path)
        self._arms = dict(arms)

    @classmethod
    def for_yam(
        cls,
        license: str,
        truth: pimm.SignalReceiver[Mapping[str, Any]],
        *,
        grip_point: geom.Transform3D,
        reach: float,
        rest_yaw: float,
        wrist_turn: float,
        park: np.ndarray,
        rise_margin: float = 0.03,
        tilt_per_m: float = TILT_PER_M,
        max_tilt: float = MAX_TILT,
        held_grip: tuple[float, float] = HELD_GRIP,
        command: CommandTuning = COMMAND_TUNING,
        path: PathTuning = PATH_TUNING,
    ) -> Self:
        """The expert of the two-arm YAM of the RoboLab env server (``yam_spec``), with the path tuning ``path``. Each
        arm has the statics ``grip_point``, ``park``, ``reach``, ``rest_yaw``, ``wrist_turn``, ``rise_margin``,
        ``tilt_per_m``, ``max_tilt``, ``held_grip`` and ``command`` of ``ReachStatics``."""
        arms = {
            side: ReachStatics(
                grip_point,
                np.add(yam_spec.ROOT_IN_RIG_WORLD, yam_spec.mount_xyz(side)),
                np.asarray(park, dtype=np.float64),
                reach=reach,
                rest_yaw=rest_yaw,
                wrist_turn=wrist_turn,
                rise_margin=rise_margin,
                tilt_per_m=tilt_per_m,
                max_tilt=max_tilt,
                held_grip=held_grip,
                command=command,
            )
            for side in keys.BIMANUAL_ARMS
        }
        return cls(arms, license, truth, path=path)

    @property
    def arms(self) -> Mapping[str, ReachStatics]:
        return self._arms

    def _script(self, obs: Obs, truth: Mapping[str, Any], now_ns: int) -> _Script:
        return _Script(self._arms, obs, truth, now_ns)
