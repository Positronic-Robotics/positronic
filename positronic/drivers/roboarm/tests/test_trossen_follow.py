"""A streamed pose moves the Trossen arm a capped step a tick, and as near to the pose as its posture allows."""

import numpy as np
import pytest

from pimm.tests.testing import MockClock
from positronic import geom
from positronic.drivers.roboarm import BoxSide, command
from positronic.drivers.roboarm.guard import Guard, Side, WorkspaceBox
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.drivers.roboarm.tests.test_trossen import ARM, HOME, FakeArm
from positronic.drivers.roboarm.trossen import driver as trossen_driver
from positronic.drivers.roboarm.trossen import pace as trossen_pace
from positronic.drivers.roboarm.trossen.kinematics import TrossenKinematics
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter

KIN = TrossenKinematics()
TICKS_PER_POSE = 10  # each pose of the path is sent on 10 ticks of the 100 Hz loop, as a hand stream sends it
SETTLE_TICKS = 1000  # and the last one on 1000 ticks more, which a turn to another posture takes
STEP_M = 0.02  # a straight path at 0.2 m/s
NEAR_M = 0.01  # how much nearer to the pose the posture of the arm may reach than the arm does


class _Stream:
    """A homed driver over a fake arm that takes one Cartesian target a tick, on a clock that ticks at the rate of
    the loop."""

    def __init__(self, guard: Guard | None = None):
        self.arm = FakeArm()
        self.clock = MockClock()
        driver = trossen_driver.Robot('192.168.1.4', HOME.tolist(), guard=guard, connect=lambda ip: self.arm)
        driver.state._bind(RecordingEmitter(), clock=self.clock)
        self.loop = driver.run(StopFlag(), self.clock)
        self.commands = ManualCommandReceiver()
        driver.commands._bind(self.commands)
        for _ in range(400):
            self._tick()

    def _tick(self) -> None:
        next(self.loop)
        self.clock.advance(1.0 / trossen_driver._HZ)

    def poses(self, poses: list[geom.Transform3D], every: int = 1) -> np.ndarray:
        """Tick once for each of ``poses``, push the pose of every ``every``-th tick, and return the arm setpoint after
        each tick."""
        held = []
        for i, pose in enumerate(poses):
            if i % every == 0:
                self.commands.push(command.CartesianPosition(pose))
            self._tick()
            held.append(self.arm.goals[-1][:ARM])
        return np.asarray(held)


def _streamed(path: list[geom.Transform3D]) -> tuple[np.ndarray, np.ndarray]:
    """The setpoint of each tick while the driver follows ``path``, and the joints it holds at the end."""
    poses = [
        pose for pose in [*path[:-1], *[path[-1]] * (SETTLE_TICKS // TICKS_PER_POSE)] for _ in range(TICKS_PER_POSE)
    ]
    goals = _Stream().poses(poses)
    return goals, goals[-1]


def _step_cap() -> np.ndarray:
    limits = FakeArm().get_joint_limits()
    return (
        np.array([limits[i].velocity_max for i in range(ARM)])
        * trossen_pace.DEFAULT_PACE_LIMITS.commanded_share
        / trossen_driver._HZ
    )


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


@pytest.mark.parametrize('seed', range(12))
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


def _around_the_base(degrees: np.ndarray) -> list[geom.Transform3D]:
    """The tool at home carried around the base, turning with it."""
    home = KIN.fk(HOME)
    poses = []
    for angle in degrees:
        turn = geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.radians(angle)]))
        poses.append(geom.Transform3D(turn(home.translation), turn * home.rotation))
    return poses


def test_a_cartesian_stream_past_the_end_of_joint_0_turns_the_arm_around_to_reach_the_target():
    stream = _Stream()
    path = _around_the_base(np.linspace(0.0, -230.0, 800))
    asked = stream.poses(path + [path[-1]] * 1500)
    assert np.linalg.norm(KIN.fk(asked[-1]).translation - path[-1].translation) < 0.002
    assert asked[-1][0] > np.radians(90), 'joint 0 did not turn around the other way'
    assert np.all(np.abs(np.diff(asked, axis=0)) <= _step_cap() + 1e-9)


def test_a_turn_does_not_go_to_a_posture_past_a_side_of_the_guard():
    left = WorkspaceBox({BoxSide.LEFT: Side('virtual', (0.0, -1.0, 0.0), 0.2)})  # nothing more than 0.2 m to the left
    stream = _Stream(Guard(left))
    path = _around_the_base(np.linspace(0.0, -230.0, 800))
    asked = stream.poses(path + [path[-1]] * 1500)
    assert np.all(asked[:, 0] <= 0.0), 'the arm turned to a posture past the left side'


FAR = np.array([1.0, 0.0, 0.3])  # the arm reaches about 0.7 m


def _left_far_out(stream: _Stream) -> geom.Transform3D:
    """Carry the target from home to ``FAR``, out of reach, and leave it there until the arm settles."""
    home = KIN.fk(HOME)
    far = geom.Transform3D(FAR, home.rotation)
    stream.poses([*_line(home, far), *[far] * 300])
    return far


def test_an_arm_left_at_a_target_out_of_reach_comes_to_rest():
    stream = _Stream()
    far = _left_far_out(stream)
    held = stream.poses([far] * 500)
    assert np.all(held == held[0]), 'the arm moved at a still target out of reach'


@pytest.mark.parametrize('noise_m', [0.0003, 0.001])
def test_an_arm_at_a_noisy_target_out_of_reach_comes_to_rest(noise_m: float):
    stream = _Stream()
    far = _left_far_out(stream)
    rng = np.random.default_rng(0)
    held = stream.poses([geom.Transform3D(FAR + rng.normal(0.0, noise_m, 3), far.rotation) for _ in range(500)])
    # A step that brings the tool nearer the target is taken, but the noise does not keep the arm moving
    assert np.all(held[-300:] == held[-300]), 'the noise of the target kept the arm moving'


@pytest.mark.parametrize('every', [1, 3])
def test_a_slow_target_out_of_reach_takes_the_arm_along_with_no_buzz(every: int):
    stream = _Stream()
    far = _left_far_out(stream)
    moving = [geom.Transform3D(FAR + np.array([0.0, 0.001 * k, 0.0]), far.rotation) for k in range(1, 301)]
    steps = np.diff(stream.poses(moving, every), axis=0)
    # At full stretch a step can undo the last one, so the wrist turns back and forth at the speed cap
    assert np.sum(np.abs(steps[:, 3:])) < np.radians(90), 'the wrist went back and forth'
    assert np.sum(np.abs(steps[:, 0])) > np.radians(10), 'joint 0 did not take the arm along'
