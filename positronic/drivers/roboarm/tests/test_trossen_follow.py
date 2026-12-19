"""A streamed pose moves the Trossen arm a capped step a tick, and as near to the pose as its posture allows.

``TROSSEN_FOLLOW_SEEDS`` sets the count of random poses (default 3); the nightly YAM harness job runs 12.
"""

import os

import numpy as np
import pytest

from positronic import geom
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm.tests.test_trossen import ARM, HOME, FakeArm, _driven, _homed
from positronic.drivers.roboarm.trossen import driver as trossen_driver
from positronic.drivers.roboarm.trossen import pace as trossen_pace
from positronic.drivers.roboarm.trossen.kinematics import TrossenKinematics
from positronic.tests.testing_coutils import ManualCommandReceiver

KIN = TrossenKinematics()
TICKS_PER_POSE = 10  # each pose of the path is sent on 10 ticks of the 100 Hz loop, as a hand stream sends it
SETTLE_TICKS = 300  # and the last one on 300 ticks more
STEP_M = 0.02  # a straight path at 0.2 m/s
NEAR_M = 0.01  # how much nearer to the pose the posture of the arm may reach than the arm does
SEEDS = int(os.environ.get('TROSSEN_FOLLOW_SEEDS', '3'))


def _streamed(path: list[geom.Transform3D]) -> tuple[np.ndarray, np.ndarray]:
    """Each setpoint that the driver writes while it follows ``path``, and the joints it holds at the end."""
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop, ticks=400)
    start = len(arm.goals)
    for pose in [*path[:-1], *[path[-1]] * (SETTLE_TICKS // TICKS_PER_POSE)]:
        for _ in range(TICKS_PER_POSE):
            commands.push(command.CartesianPosition(pose))
            next(loop)
    goals = np.asarray([goal[:ARM] for goal in arm.goals[start:]])
    return goals, goals[-1]


def _step_cap() -> np.ndarray:
    limits = FakeArm().get_joint_limits()
    return np.array([limits[i].velocity_max for i in range(ARM)]) * trossen_pace.COMMANDED_SHARE / trossen_driver._HZ


def _assert_smooth_and_near(path: list[geom.Transform3D]) -> None:
    goals, held = _streamed(path)
    assert np.all(np.abs(np.diff(goals, axis=0)) <= _step_cap() + 1e-9)
    target = path[-1]
    best = KIN.reach(target, held, KIN.lower, KIN.upper)
    assert KIN.miss(target, held)[0] <= KIN.miss(target, best)[0] + NEAR_M


def _line(start: geom.Transform3D, goal: geom.Transform3D) -> list[geom.Transform3D]:
    count = max(2, int(np.linalg.norm(goal.translation - start.translation) / STEP_M) + 1)
    turn = (start.rotation.inv * goal.rotation).as_rotvec
    return [
        geom.Transform3D(
            start.translation + (goal.translation - start.translation) * s,
            start.rotation * geom.Rotation.from_rotvec(turn * s),
        )
        for s in np.linspace(0.0, 1.0, count)
    ]


@pytest.mark.parametrize('seed', range(SEEDS))
def test_a_streamed_line_to_a_random_pose_moves_the_arm_smoothly_as_near_as_its_posture_reaches(seed):
    rng = np.random.default_rng(seed)
    while (goal := KIN.fk(rng.uniform(KIN.lower, KIN.upper))).translation[2] < 0.05:  # above the table
        pass
    _assert_smooth_and_near(_line(KIN.fk(HOME), goal))


# A teleoperated drawer opening, recorded on another arm and moved to start near the home pose: translation, then
# quaternion. The gripper goes low and turns past what the wrist of this arm reaches, and comes back into reach.
DRAWER = [
    [0.495, 0.166, 0.114, 0.555, 0.0, 0.832, -0.0],
    [0.498, 0.153, 0.112, 0.582, 0.0, 0.813, -0.002],
    [0.508, 0.111, 0.102, 0.662, 0.001, 0.749, -0.009],
    [0.519, 0.069, 0.092, 0.736, 0.001, 0.677, -0.017],
    [0.529, 0.027, 0.081, 0.802, 0.001, 0.597, -0.024],
    [0.539, -0.015, 0.071, 0.859, 0.002, 0.511, -0.031],
    [0.549, -0.057, 0.061, 0.907, 0.002, 0.419, -0.037],
    [0.559, -0.099, 0.051, 0.945, 0.002, 0.323, -0.043],
    [0.57, -0.077, 0.085, 0.937, 0.009, 0.348, -0.025],
    [0.568, -0.133, 0.069, 0.948, 0.006, 0.316, -0.033],
    [0.566, -0.19, 0.054, 0.958, 0.004, 0.284, -0.042],
    [0.572, -0.179, 0.056, 0.954, 0.043, 0.297, -0.028],
    [0.571, -0.197, 0.066, 0.943, 0.153, 0.295, 0.001],
    [0.57, -0.213, 0.076, 0.923, 0.251, 0.29, 0.029],
    [0.569, -0.231, 0.087, 0.889, 0.357, 0.281, 0.058],
    [0.568, -0.247, 0.096, 0.848, 0.448, 0.269, 0.084],
    [0.567, -0.263, 0.106, 0.798, 0.535, 0.255, 0.109],
    [0.566, -0.279, 0.116, 0.739, 0.616, 0.237, 0.133],
    [0.567, -0.282, 0.111, 0.698, 0.661, 0.232, 0.15],
    [0.568, -0.302, 0.096, 0.685, 0.674, 0.227, 0.157],
    [0.595, -0.324, 0.079, -0.679, -0.683, -0.22, -0.154],
    [0.58, -0.299, 0.074, -0.679, -0.683, -0.22, -0.154],
]


def test_a_recorded_path_past_the_reach_of_the_wrist_and_back_moves_the_arm_back_to_it():
    corners = [geom.Transform3D.from_vector(np.array(row), geom.Rotation.Representation.QUAT) for row in DRAWER]
    path = [pose for start, goal in zip([KIN.fk(HOME), *corners], corners, strict=False) for pose in _line(start, goal)]
    _assert_smooth_and_near(path)
