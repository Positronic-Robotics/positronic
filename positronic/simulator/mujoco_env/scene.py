"""The task scenes of the MuJoCo env server: a table, cubes and lights, and the tasks on them.

This module must work in an isolated interpreter without positronic installed.

The world frame of a scene is the rig's world frame. The table top is on the plane of the robot's frame, and the cubes
start in front of the robot. The seed of a reset sets where the cubes start::

    scene = task_scene(TASKS['lift_cube'], origin)
    place_cubes(TASKS['lift_cube'], origin, model, data, np.random.default_rng(seed))
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

CUBE_HALF = 0.02  # m, half the side of a cube
CUBE_MASS = 0.05  # kg
# The table top, measured from the robot's frame: the centre of the top face in x, and the half sizes in x and y.
TABLE_CENTER_X = 0.3
TABLE_HALF = (0.5, 0.7)
TABLE_HEIGHT = 0.75  # m, from the floor to the top face
# Where the centre of a cube can start on the table top, measured from the robot's frame, in metres.
CUBE_REGION = ((0.2, 0.4), (-0.15, 0.15))
MIN_CUBE_GAP = 0.08  # m, the least distance between the centres of two cubes at the start
LIFT_HEIGHT = 0.05  # m, how far ``lift_cube`` lifts its cube above the table top to succeed
CUBE_PREFIX = 'cube/'
TABLE = 'table'
FLOOR = 'floor'


@dataclass(frozen=True)
class Cube:
    name: str  # the body and the free joint, after ``CUBE_PREFIX``
    rgba: tuple[float, float, float, float]


RED = Cube('red', (0.8, 0.1, 0.1, 1.0))
GREEN = Cube('green', (0.1, 0.7, 0.2, 1.0))


@dataclass(frozen=True)
class Condition:
    """A part of the success of a task."""

    cube: str  # the name of the cube under which ``gt_state`` gives the progress of the condition
    name: str
    # Whether the condition holds, from the position of the centre of each cube, by name, and the height of the
    # table top
    met: Callable[[dict[str, np.ndarray], float], bool]


@dataclass(frozen=True)
class Task:
    name: str
    instruction: str
    cubes: tuple[Cube, ...]
    conditions: tuple[Condition, ...]  # the task succeeds when each condition holds

    def succeeded(self, cubes: dict[str, np.ndarray], table_top: float) -> bool:
        return all(condition.met(cubes, table_top) for condition in self.conditions)


def _lifted(cubes: dict[str, np.ndarray], table_top: float) -> bool:
    return bool(cubes[RED.name][2] - CUBE_HALF >= table_top + LIFT_HEIGHT)


def _stacked(cubes: dict[str, np.ndarray], table_top: float) -> bool:
    top, bottom = cubes[GREEN.name], cubes[RED.name]
    on_table = abs(bottom[2] - CUBE_HALF - table_top) < 0.005
    centred = np.linalg.norm(top[:2] - bottom[:2]) < CUBE_HALF
    return bool(on_table and centred and abs(top[2] - bottom[2] - 2 * CUBE_HALF) < 0.005)


TASKS = {
    task.name: task
    for task in (
        Task('lift_cube', 'Pick up the red cube.', (RED,), (Condition(RED.name, 'lifted', _lifted),)),
        Task(
            'stack_cubes',
            'Pick up the green cube and place it on the red cube.',
            (RED, GREEN),
            (Condition(GREEN.name, 'stacked', _stacked),),
        ),
    )
}


def task_scene(task: Task, origin: tuple[float, float, float]) -> mujoco.MjSpec:
    """The scene of ``task`` with no robot, for a robot whose frame is at ``origin`` in the rig's world frame."""
    scene = mujoco.MjSpec()
    scene.visual.headlight.ambient = np.full(3, 0.3, dtype=np.float32)
    scene.worldbody.add_light(pos=(origin[0], origin[1], origin[2] + 2.0), dir=(0.0, 0.0, -1.0), castshadow=False)
    floor_z = origin[2] - TABLE_HEIGHT
    scene.worldbody.add_geom(name=FLOOR, type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05), pos=(0, 0, floor_z))
    table = scene.worldbody.add_body(name=TABLE, pos=(origin[0] + TABLE_CENTER_X, origin[1], origin[2]))
    table.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(*TABLE_HALF, TABLE_HEIGHT / 2),
        pos=(0.0, 0.0, -TABLE_HEIGHT / 2),
        rgba=(0.6, 0.5, 0.4, 1.0),
    )
    for cube in task.cubes:
        body = scene.worldbody.add_body(name=CUBE_PREFIX + cube.name, pos=(origin[0], origin[1], origin[2] + CUBE_HALF))
        body.add_freejoint(name=CUBE_PREFIX + cube.name)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(CUBE_HALF,) * 3, mass=CUBE_MASS, rgba=cube.rgba)
    return scene


def place_cubes(
    task: Task, origin: tuple[float, float, float], model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator
) -> None:
    """Put each cube of ``task`` at rest on the table top, at a place and a turn about z that ``rng`` draws."""
    placed: list[np.ndarray] = []
    for cube in task.cubes:
        while True:
            xy = np.array([rng.uniform(*CUBE_REGION[0]), rng.uniform(*CUBE_REGION[1])]) + origin[:2]
            if all(np.linalg.norm(xy - other) >= MIN_CUBE_GAP for other in placed):
                break
        placed.append(xy)
        yaw = rng.uniform(-math.pi, math.pi)
        joint = model.joint(CUBE_PREFIX + cube.name)
        address = joint.qposadr[0]
        data.qpos[address : address + 7] = (*xy, origin[2] + CUBE_HALF, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        data.qvel[joint.dofadr[0] : joint.dofadr[0] + 6] = 0.0


def cube_positions(task: Task, data: mujoco.MjData) -> dict[str, np.ndarray]:
    """The position of the centre of each cube of ``task``, by name."""
    return {cube.name: data.body(CUBE_PREFIX + cube.name).xpos.copy() for cube in task.cubes}


def cube_poses(task: Task, data: mujoco.MjData) -> dict[str, np.ndarray]:
    """The pose of each cube of ``task``, by name: the position of its centre, then its quaternion, wxyz."""
    bodies = {cube.name: data.body(CUBE_PREFIX + cube.name) for cube in task.cubes}
    return {name: np.concatenate([body.xpos, body.xquat]) for name, body in bodies.items()}
