"""The ``lift_cube`` task of ``MujocoSim`` and its scripted expert. The task is one red cube on the table of
``franka_table.xml``, and the ``done`` signal ends an episode with success when the cube is ``LIFT_HEIGHT`` above the
table top. The expert lifts the cube with the Franka arm. It reads the pose of the cube and the finger contact from the
``gt_state`` signal of ``GroundTruthSim``::

    sim = GroundTruthSim(model_path, loaders, objects={CUBE_NAME: CUBE.body_name}, gt_state_fps=50.0)
    done = LiftCubeDone()
    world.connect(sim.gt_state, done.gt_state)
    expert = LiftCubeExpert('internal', world.pair(sim.gt_state))
    rollout = Rollout(task, SwitchHold(Dagger(policy, expert), embodiment.commands, {}), writer)

At each step the expert picks its sub-goal from the state: the grasp sub-goals of ``expert.Grasp``, or up past
``LIFT_HEIGHT`` with the cube in the grip. So it can take over at any pose and grip.

The expert sends no commands while it watches. It takes over when the source that drives leaves its path, drives to
its next sub-goal, and hands back. It does not hand back before the grip holds the cube, so that a correction before
the grasp holds the descent too. An expert that takes over from a source that did not move the arm, as in round 0 of
DAgger, never hands back.
"""

from collections.abc import Iterator, Mapping
from enum import Enum
from typing import Any

import numpy as np

import pimm
from positronic import geom, keys
from positronic.dagger.expert import (
    COMMAND_TUNING,
    DOWN,
    PATH_TUNING,
    CommandedPose,
    CommandTuning,
    Grasp,
    GraspPhase,
    Move,
    PathTuning,
    ScriptedExpert,
    Stillness,
    apart,
    arm_commands,
    frames,
    grip,
    grip_pose,
    holds,
    object_pose,
    touched,
    wrap,
    yaw,
)
from positronic.eval import keys as eval_keys
from positronic.policy.base import Obs
from positronic.simulator.mujoco.transforms import AddBox

CUBE_NAME = 'cube'
CUBE_HALF = 0.02  # m, half the edge of the cube
CUBE = AddBox(
    name=CUBE_NAME,
    size=(CUBE_HALF, CUBE_HALF, CUBE_HALF),
    pos=(0.0, 0.0, CUBE_HALF),
    rgba=(1.0, 0.0, 0.0, 1.0),
    freejoint=True,
)
TABLE_TOP = 0.3  # m, the height of the table top of ``franka_table.xml``
LIFT_HEIGHT = 0.04  # m, how far the bottom of the cube must be above the table top for success
HOLD_M = 0.03  # the largest distance from the grip point of the centre of a cube in the grip
HELD_GRIP = (0.15, 0.9)  # the default observed grip of a grip that closes on a cube and stops before its end
# The frames of the poses that the expert reads and commands: the frames of the one-arm rig.
FRAMES = frames(keys.ONE_ARM)


class LiftCubeDone(pimm.ControlSystem):
    """Emit ``done`` with success when the cube gets ``LIFT_HEIGHT`` above the table top. It emits once for each lift,
    so a cube that stays up after the episode ends does not end the next episode."""

    def __init__(self):
        self.gt_state = pimm.ControlSystemReceiver[Mapping[str, Any]](self)
        self.done = pimm.ControlSystemEmitter[dict](self)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Sleep]:
        lifted = False
        while not should_stop.value:
            if (truth := pimm.value_updated(self.gt_state)) is not None:
                up = object_pose(truth, CUBE_NAME)[2] - CUBE_HALF >= TABLE_TOP + LIFT_HEIGHT
                if up and not lifted:
                    self.done.emit({eval_keys.SUCCESS: True})
                lifted = up
            yield pimm.Sleep(0.01)


class Phase(Enum):
    """The sub-goal of the expert after the grasp."""

    LIFT = 'lift'  # up past the lift height, and hold


class LiftCube:
    """The script of the expert in one episode: the sub-goal of the arm for the cube, which it picks from the state at
    each step, and the pose that it commands.

    The grasp points down with x along a face of the cube. Of the four such rotations, it takes the one nearest the
    last that it took. When the arm stops short of the commanded pose for the ``stuck_sec`` of ``command``, the IK of
    the sim finds no solution there, most often for a joint at its limit. Then it takes the next rotation the other way.

    ``rise_margin`` is the margin of ``Grasp``. So that an arm that sags gets to the lift height, ``LIFT`` goes
    ``lift_margin`` past ``LIFT_HEIGHT``. A grip holds the cube at an observed grip in the range ``held_grip``.
    """

    def __init__(
        self,
        start: geom.Transform3D,
        now_ns: int,
        *,
        rise_margin: float,
        lift_margin: float,
        held_grip: tuple[float, float],
        command: CommandTuning,
    ):
        """``start`` is the pose of the grip point."""
        self._phase: GraspPhase | Phase | None = None
        self._held_grip = held_grip
        self._grasp = Grasp(rise_margin, command)
        self._lift_z = TABLE_TOP + CUBE_HALF + LIFT_HEIGHT + lift_margin
        self._tuning = command
        self._command = CommandedPose(start, now_ns, command)
        self._yaw = yaw(start.rotation)  # the yaw of the grasp
        self._still = Stillness(start, now_ns, command)

    def _grasp_pose(self, cube: np.ndarray) -> geom.Transform3D:
        cube_yaw = yaw(geom.Rotation.from_quat(cube[3:]))
        self._yaw = min((cube_yaw + k * np.pi / 2 for k in range(4)), key=lambda turn: abs(wrap(turn - self._yaw)))
        return geom.Transform3D(cube[:3], geom.Rotation.from_euler([0.0, 0.0, self._yaw]) * DOWN)

    def _goal(self, phase: GraspPhase | Phase, cube: np.ndarray) -> geom.Transform3D:
        here = self._command.pose
        if phase == Phase.LIFT:
            return geom.Transform3D(np.append(here.translation[:2], self._lift_z), here.rotation)
        return self._grasp.goal(phase, self._grasp_pose(cube), here)

    def move(self, obs: Obs, truth: Mapping[str, Any], now_ns: int, drives: bool) -> Move:
        """The commands of the arm at ``now_ns``. While the expert does not drive, the commanded pose stays at the grip
        point, so that a takeover starts there."""
        pose, grip_now = grip_pose(obs), grip(obs)
        cube, contact = object_pose(truth, CUBE_NAME), touched(truth, CUBE_NAME)
        if holds(pose, grip_now, cube[:3], contact, HOLD_M, self._held_grip):
            phase: GraspPhase | Phase = Phase.LIFT
        else:
            phase = self._grasp.pick(self._phase, pose, grip_now, self._grasp_pose(cube), False, now_ns)
        self._phase = phase
        if not drives:
            self._command.restart(pose, now_ns)
            self._still.restart(pose, now_ns)
        self._still.update(pose, now_ns)
        short = apart(pose, self._command.pose, self._tuning.reach_m, self._tuning.reach_rad)
        if short and self._still.stuck(now_ns) and phase not in (GraspPhase.CLOSE, Phase.LIFT):
            self._yaw -= (1.0 if wrap(self._yaw - yaw(pose.rotation)) >= 0 else -1.0) * np.pi / 2
            self._command.pose = pose
            self._still.restart(pose, now_ns)
        self._command.follow(pose)
        goal = self._goal(phase, cube)
        closed = 1.0 if phase in (GraspPhase.CLOSE, Phase.LIFT) else 0.0
        commands = arm_commands(self._command.advance(goal, now_ns), closed)
        return Move(commands, phase, float(np.linalg.norm(goal.translation - pose.translation)))


class LiftCubeExpert(ScriptedExpert):
    """The scripted expert of ``lift_cube``, a teleoperator, which states the license ``license``. ``truth`` gets the
    ``gt_state`` signal of the sim. ``rise_margin``, ``lift_margin`` and ``command`` tune the motion of the arm, and
    ``held_grip`` the check of the hold, as ``LiftCube`` says. ``path`` says when the source that drives leaves the path
    of the expert."""

    WIRE_NAME = 'mujoco_lift_cube_expert'
    OBJECT = CUBE_NAME
    # How far each phase is along the path of the expert. A phase of a lower rank after a phase is a step back.
    RANK = {phase: rank for rank, phase in enumerate((*GraspPhase, *Phase))}
    HAND_BACK_FROM = Phase.LIFT

    def __init__(
        self,
        license: str,
        truth: pimm.SignalReceiver[Mapping[str, Any]],
        *,
        rise_margin: float = 0.03,
        lift_margin: float = 0.06,
        held_grip: tuple[float, float] = HELD_GRIP,
        command: CommandTuning = COMMAND_TUNING,
        path: PathTuning = PATH_TUNING,
    ):
        super().__init__(license, truth, FRAMES, path)
        self._rise_margin = rise_margin
        self._lift_margin = lift_margin
        self._held_grip = held_grip
        self._command = command

    def _script(self, obs: Obs, truth: Mapping[str, Any], now_ns: int) -> LiftCube:
        return LiftCube(
            grip_pose(obs),
            now_ns,
            rise_margin=self._rise_margin,
            lift_margin=self._lift_margin,
            held_grip=self._held_grip,
            command=self._command,
        )
