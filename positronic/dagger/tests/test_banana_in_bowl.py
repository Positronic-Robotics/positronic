import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from eval_vocabulary.episode import GT_STATE_GRIPPER_CONTACT, GT_STATE_POSE

import pimm
from positronic import geom, keys
from positronic.dagger import banana_in_bowl as expert
from positronic.dagger.banana_in_bowl import BANANA, BOWL, BananaInBowl, ReachStatics
from positronic.dagger.expert import APPROACH_HEIGHT, DOWN, CommandTuning, object_key, wrap, yaw
from positronic.dagger.keys import CONTROL, PRESS_FIELDS, PRESS_HAND_BACK, PRESS_TAKE_OVER
from positronic.dagger.takeover import ControlObservation, Driver
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.command import CartesianPosition
from positronic.drivers.roboarm.models import GRIPPER_SITE, parse_ee_frames
from positronic.eval import InferenceCharge
from positronic.policy.base import Obs
from positronic.policy.executor import Executor
from positronic.policy.keys import LICENSE, TYPE
from positronic.simulator.robolab import keys as robolab_keys
from positronic.simulator.robolab import yam_spec

LEFT, RIGHT = keys.BIMANUAL_ARMS
# The two arms of a YAM in the rig's world frame, whose grip point is off ``GRIPPER_SITE``, with a wrist that has no
# limit.
_GRIP_POINT = geom.Transform3D(np.array([0.0, 0.04, -0.003]))
_PARK = np.array([0.2, 0.0, 0.2])
_ARMS = {
    LEFT: ReachStatics(
        _GRIP_POINT, np.array([0.3, 0.305, 0.31]), reach=0.52, rest_yaw=0.0, wrist_turn=np.pi, park=_PARK
    ),
    RIGHT: ReachStatics(
        _GRIP_POINT, np.array([0.3, -0.305, 0.31]), reach=0.52, rest_yaw=0.0, wrist_turn=np.pi, park=_PARK
    ),
}
_TABLE = 0.293
# A banana that lies along y, near the right mount, and a bowl near the left mount.
_BANANA = np.array([0.81, -0.116, _TABLE + 0.018, 1.0, 0.0, 0.0, 0.0])
_BOWL = np.array([0.86, 0.153, _TABLE + expert.BOWL_HALF_HEIGHT, 1.0, 0.0, 0.0, 0.0])
_PERIOD_NS = 66_666_667
# The control steps of RoboLab in the stuck time of the arms.
_STUCK_STEPS = int(_ARMS[RIGHT].command.stuck_sec * 1e9) // _PERIOD_NS
_OPEN_NS = int(_ARMS[RIGHT].command.open_sec * 1e9)  # the open time of the grip of the arms
_HELD_GRIP = 0.6
# A commanded pose that gets to its goal in one step and never goes back to the grip point.
_AT_ONCE = CommandTuning(speed=100.0, turn_speed=1000.0, track_m=10.0, track_rad=10.0)
_RIGHT_AT_ONCE = replace(_ARMS[RIGHT], command=_AT_ONCE)
_RIM = _BOWL[2] + expert.BOWL_HALF_HEIGHT
_CARRY_Z = _RIM + expert.CARRY_CLEAR


class _Truth(pimm.SignalReceiver[Mapping[str, Any]]):
    """The receiver of the ground truth of an expert, which a test sets before each step."""

    def __init__(self):
        self.message: pimm.Message[Mapping[str, Any]] | None = None

    def read(self) -> pimm.Message[Mapping[str, Any]] | None:
        return self.message

    def put(self, data: Mapping[str, Any]) -> None:
        self.message = pimm.Message(data)


def _control(source: Driver = Driver.TELEOPERATOR) -> dict:
    """The ``CONTROL`` observation of a step where ``source`` drives."""
    return ControlObservation(source=source).model_dump(mode='json')


def _truth(banana: np.ndarray, bowl: np.ndarray, contact: bool) -> dict:
    """The ground truth of a scene with ``banana`` and ``bowl``, as the ``gt_state`` signal of the sim sends it."""
    return {
        object_key(BANANA, GT_STATE_POSE): banana.astype(np.float32),
        object_key(BOWL, GT_STATE_POSE): bowl.astype(np.float32),
        object_key(BANANA, GT_STATE_GRIPPER_CONTACT): contact,
        object_key(BOWL, GT_STATE_GRIPPER_CONTACT): False,
    }


def _ee_pose(arm: str) -> str:
    return f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}'


def _arm(arm: str, grip_point: geom.Transform3D, grip: float) -> Obs:
    """The observation of ``arm`` with its grip point at ``grip_point``, as the harness gives it."""
    ee_pose = grip_point * _ARMS[arm].grip_point.inv
    return {_ee_pose(arm): ee_pose.as_vector(geom.Rotation.Representation.QUAT), keys.arm_channel(keys.GRIP, arm): grip}


def _down_at(position, turn: float = 0.0) -> geom.Transform3D:
    return geom.Transform3D(np.asarray(position, dtype=np.float64), geom.Rotation.from_euler([0.0, 0.0, turn]) * DOWN)


_PARKED = _down_at(_ARMS[LEFT].mount + _PARK)
_RIGHT_PARKED = _down_at(_ARMS[RIGHT].mount + _PARK)


def _obs(
    right: geom.Transform3D,
    grip: float = 0.0,
    left: geom.Transform3D = _PARKED,
    left_grip: float = 0.0,
    source: Driver = Driver.TELEOPERATOR,
) -> Obs:
    return {**_arm(RIGHT, right, grip), **_arm(LEFT, left, left_grip), CONTROL: _control(source)}


class _Run:
    """An expert that a test feeds one observation and one ground truth per control step of RoboLab."""

    def __init__(self):
        self.time_ns = 0
        self.truth = _Truth()
        self.runtime = Executor(lambda: self.time_ns, simulated=True, charge=InferenceCharge.NONE)
        self.run = self.runtime.start(expert.BananaInBowlExpert(_ARMS, 'test', self.truth))
        self.started = False

    def element(self, obs: Obs) -> dict:
        """The element of the expert for ``obs`` and the ground truth in its receiver, one control step later."""
        step = self.run.send(obs)
        assert step is not None
        self.started = True
        self.time_ns += _PERIOD_NS
        return dict(step.commands)

    def send(
        self,
        right: geom.Transform3D,
        grip: float = 0.0,
        *,
        banana: np.ndarray = _BANANA,
        contact: bool = False,
        left: geom.Transform3D = _PARKED,
        left_grip: float = 0.0,
        bowl: np.ndarray = _BOWL,
        source: Driver = Driver.TELEOPERATOR,
    ) -> dict:
        """The element of the expert one control step after it gets the state. The first command of an expert does not
        move the arm, so a new expert gets the state twice."""
        self.truth.put(_truth(banana, bowl, contact))
        obs = _obs(right, grip, left, left_grip, source)
        if not self.started:
            self.element(obs)
        return self.element(obs)

    def close(self) -> None:
        self.run.close()
        self.runtime.close()


@pytest.fixture
def run():
    made = _Run()
    yield made
    made.close()


class _Task:
    """The sub-goal of the right arm, which a test feeds one state per control step of RoboLab. Its commanded pose gets
    to the goal in one step unless ``statics`` gives another command tuning."""

    def __init__(self, statics: ReachStatics = _RIGHT_AT_ONCE):
        self.statics = statics
        self.time_ns = 0
        self.task: BananaInBowl | None = None

    def send(
        self,
        right: geom.Transform3D,
        grip: float = 0.0,
        *,
        banana: np.ndarray = _BANANA,
        contact: bool = False,
        bowl: np.ndarray = _BOWL,
    ) -> tuple[geom.Transform3D, float]:
        """The pose and the grip that the arm takes one control step after it gets the state. The first command of a
        new sub-goal does not move the arm, so a new sub-goal gets the state twice."""
        if self.task is None:
            self.task = BananaInBowl(right, self.statics, self.time_ns)
            self._command(right, grip, banana, bowl, contact)
        return self._command(right, grip, banana, bowl, contact)

    def _command(self, right, grip, banana, bowl, contact) -> tuple[geom.Transform3D, float]:
        assert self.task is not None
        command = self.task.command(right, grip, banana, bowl, contact, True, self.time_ns, True)
        self.time_ns += _PERIOD_NS
        return command


@pytest.fixture
def task():
    return _Task()


def _pose(commands: dict, arm: str = RIGHT) -> geom.Transform3D:
    command = commands[keys.arm_channel(keys.ROBOT_COMMAND, arm)]
    assert isinstance(command, CartesianPosition)
    return command.pose * _ARMS[arm].grip_point


def _grip(commands: dict, arm: str = RIGHT) -> float:
    return commands[keys.arm_channel(keys.TARGET_GRIP, arm)]


def _grasp(banana: np.ndarray = _BANANA) -> geom.Transform3D:
    return _down_at(expert.grasp_point(banana) + [0.0, 0.0, expert.GRASP_HEIGHT], expert.grasp_yaw(banana))


def _above_grasp(banana: np.ndarray = _BANANA) -> geom.Transform3D:
    return _grasp(banana) * geom.Transform3D(np.array([0.0, 0.0, -APPROACH_HEIGHT]))


def _from_bowl(pose: geom.Transform3D, at: geom.Transform3D, banana: np.ndarray) -> float:
    """The distance in the plane from the bowl centre of ``banana``, which the grip carries from ``at`` to ``pose``."""
    return float(np.linalg.norm(pose.translation[:2] + banana[:2] - at.translation[:2] - _BOWL[:2]))


def _moves_toward(start: geom.Transform3D, commanded: geom.Transform3D, goal: np.ndarray) -> bool:
    return bool(np.dot(commanded.translation - start.translation, goal - start.translation) > 0.0)


def test_the_expert_states_its_identity_its_license_and_the_frame_of_each_pose_of_each_arm():
    meta = expert.BananaInBowlExpert(_ARMS, 'CC-BY-4.0', _Truth()).meta()

    assert (meta[TYPE], meta[LICENSE]) == (expert.BananaInBowlExpert.WIRE_NAME, 'CC-BY-4.0')
    frames = parse_ee_frames(meta[roboarm_keys.EE_FRAMES])
    poses = {_ee_pose(arm) for arm in _ARMS} | {
        f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.POSE_SUFFIX}' for arm in _ARMS
    }
    assert frames.keys() == poses
    assert {frame.site for frame in frames.values()} == {GRIPPER_SITE}


def test_the_expert_of_the_yam_has_each_arm_at_the_mount_that_the_env_server_sends_with_the_statics_it_gets():
    statics = {'grip_point': _GRIP_POINT, 'reach': 0.48, 'rest_yaw': 1.5, 'wrist_turn': 1.7, 'park': _PARK}
    arms = expert.BananaInBowlExpert.for_yam('test', _Truth(), **statics).arms

    assert set(arms) == set(keys.BIMANUAL_ARMS)
    for arm, each in arms.items():
        assert np.allclose(each.mount, np.add(yam_spec.mount_xyz(arm), yam_spec.ROOT_IN_RIG_WORLD))
        assert each.grip_point == _GRIP_POINT and np.array_equal(each.park, _PARK)
        assert (each.reach, each.rest_yaw, each.wrist_turn) == (0.48, 1.5, 1.7)


@pytest.mark.parametrize('wrist_turn', [1.5, 3.2, 100.0])
def test_a_wrist_turn_that_is_not_in_rad_above_pi_over_2_and_not_above_pi_fails(wrist_turn):
    with pytest.raises(ValueError, match='wrist turn'):
        replace(_ARMS[RIGHT], wrist_turn=wrist_turn)


@pytest.mark.parametrize('degrees,shown', [(80.0, '80'), (180.0001, '180.0001')])
def test_the_message_of_a_wrist_turn_out_of_range_gives_the_range_and_the_turn_in_degrees(degrees, shown):
    with pytest.raises(ValueError) as error:
        replace(_ARMS[RIGHT], wrist_turn=np.radians(degrees))

    assert str(error.value) == f'The wrist turn must be above 90 and not above 180 degrees, not {shown} degrees'


def test_the_arm_whose_mount_is_nearer_the_banana_goes_above_it_with_the_grip_open_and_the_other_arm_parks(run):
    start, left = _down_at([0.6, -0.2, 0.55]), _down_at([0.5, 0.3, 0.5])
    commands = run.send(start, left=left)

    assert _grip(commands) == 0.0 and _grip(commands, LEFT) == 0.0
    point = expert.grasp_point(_BANANA)
    moved = _pose(commands).translation[:2] - start.translation[:2]
    assert np.dot(moved, point[:2] - start.translation[:2]) > 0.0
    assert _moves_toward(left, _pose(commands, LEFT), _PARKED.translation)


@pytest.mark.parametrize('turn', [0.0, 0.7, -2.0])
def test_the_grip_closes_across_the_long_axis_of_the_banana(turn):
    banana = np.concatenate([_BANANA[:3], geom.Rotation.from_euler([0.0, 0.0, turn]).as_quat])
    closing = geom.Rotation.from_euler([0.0, 0.0, expert.grasp_yaw(banana)]).as_rotation_matrix[:, 0]
    long_axis = geom.Rotation.from_quat(banana[3:])(expert.LONG_AXIS)
    assert abs(np.dot(closing, long_axis)) < 1e-6


def test_above_the_banana_and_aligned_the_expert_goes_down_and_at_the_grasp_pose_it_closes(task):
    pose, grip = task.send(_above_grasp())
    assert grip == 0.0
    np.testing.assert_allclose(pose.translation, _grasp().translation, atol=1e-9)

    pose, grip = task.send(_grasp())
    assert grip == 1.0
    np.testing.assert_allclose(pose.translation, _grasp().translation, atol=1e-9)


def _at_once(**tuning: float) -> ReachStatics:
    """The statics of the right arm with a commanded pose that gets to its goal in one step, and ``tuning``."""
    return replace(_RIGHT_AT_ONCE, command=replace(_AT_ONCE, **tuning))


@pytest.mark.parametrize(('reach_m', 'goes_down'), [(0.012, False), (0.02, True)])
def test_an_arm_goes_down_from_the_approach_pose_within_the_reach_distance_of_its_command_tuning(reach_m, goes_down):
    task = _Task(_at_once(reach_m=reach_m))
    above = _above_grasp()
    pose, grip = task.send(geom.Transform3D(above.translation - [0.016, 0.0, 0.0], above.rotation))
    assert grip == 0.0
    np.testing.assert_allclose(pose.translation, (_grasp() if goes_down else above).translation, atol=1e-9)


@pytest.mark.parametrize(('keep_m', 'keeps'), [(0.025, True), (0.015, False)])
def test_an_arm_in_down_keeps_to_its_path_within_the_keep_distance_of_its_command_tuning(keep_m, keeps):
    task = _Task(_at_once(keep_m=keep_m))
    halfway = _grasp() * geom.Transform3D(np.array([0.0, 0.0, -APPROACH_HEIGHT / 2]))
    pose, _ = task.send(halfway)
    np.testing.assert_allclose(pose.translation, _grasp().translation, atol=1e-9)

    pose, grip = task.send(geom.Transform3D(halfway.translation - [0.02, 0.0, 0.0], halfway.rotation))
    assert grip == 0.0
    if keeps:
        np.testing.assert_allclose(pose.translation, _grasp().translation, atol=1e-9)
    else:
        assert pose.translation[2] > _above_grasp().translation[2]


@pytest.mark.parametrize('close_sec', [0.6, 1.0])
def test_a_grip_that_closes_late_at_the_grasp_pose_stays_closed_for_its_close_time_and_then_opens_and_rises(close_sec):
    task = _Task(_at_once(close_sec=close_sec))
    commands = []
    for index in range(40):  # open for 1 s, then closing
        grip = 0.0 if index < 15 else min(0.05 * (index - 14), 0.25)
        commands.append(task.send(_grasp(), grip=grip))
    # The check of the hold comes ``close_sec`` after the grip got past ``OPEN``, at step 17.
    closing = 17 + math.ceil(close_sec * 1e9 / _PERIOD_NS)
    assert [grip for _, grip in commands[:closing]] == [1.0] * closing
    pose, grip = commands[closing]
    assert grip == 0.0 and pose.translation[2] > _above_grasp().translation[2]


def test_the_expert_with_no_pose_of_the_banana_in_the_ground_truth_says_to_connect_its_receiver(run):
    run.truth.put({'sim_state': np.zeros(3)})
    with pytest.raises(ValueError, match='The scripted expert has no ground truth of'):
        run.element(_obs(_grasp()))


def test_a_grip_on_the_banana_lifts_it_then_carries_it_toward_the_bowl(task):
    at_grasp = _grasp()
    pose, grip = task.send(at_grasp, grip=_HELD_GRIP, contact=True)
    assert grip == 1.0
    lift = np.append(at_grasp.translation[:2], _CARRY_Z + _RIGHT_AT_ONCE.rise_margin)
    np.testing.assert_allclose(pose.translation, lift, atol=1e-9)

    high = _down_at(np.append(at_grasp.translation[:2], _CARRY_Z), expert.grasp_yaw(_BANANA))
    lifted = np.array([*_BANANA[:2], _CARRY_Z - at_grasp.translation[2] + _BANANA[2], 1.0, 0.0, 0.0, 0.0])
    pose, grip = task.send(high, grip=_HELD_GRIP, banana=lifted, contact=True)
    assert grip == 1.0 and pose.translation[2] == pytest.approx(_CARRY_Z)
    assert _from_bowl(pose, high, lifted) == pytest.approx(expert.DROP_SHIFT)


@pytest.mark.parametrize(('held_grip', 'lifts'), [((0.3, 0.9), False), ((0.2, 0.9), True)])
def test_a_grip_on_the_banana_lifts_it_at_an_observed_grip_in_the_held_grip_of_its_statics(held_grip, lifts):
    task = _Task(replace(_RIGHT_AT_ONCE, held_grip=held_grip))
    pose, grip = task.send(_grasp(), grip=0.25, contact=True)
    assert grip == (1.0 if lifts else 0.0)
    lift_z = _CARRY_Z + _RIGHT_AT_ONCE.rise_margin
    assert (pose.translation[2] == pytest.approx(lift_z)) == lifts


def test_the_grip_carries_the_banana_with_the_yaw_from_the_heading_of_the_grasp(task):
    def from_heading(pose: geom.Transform3D) -> float:
        away = pose.translation[:2] - _ARMS[RIGHT].mount[:2]
        return wrap(yaw(pose.rotation) - np.arctan2(away[1], away[0]))

    # A bowl within the reach of the arm, so that the carry pose does not tilt.
    bowl = np.array([0.6, 0.05, _BOWL[2], 1.0, 0.0, 0.0, 0.0])
    at_grasp = _grasp()
    high = geom.Transform3D(np.append(at_grasp.translation[:2], _CARRY_Z), at_grasp.rotation)
    lifted = np.concatenate([_BANANA[:2], [_CARRY_Z - at_grasp.translation[2] + _BANANA[2]], _BANANA[3:]])
    pose, grip = task.send(high, grip=_HELD_GRIP, banana=lifted, contact=True, bowl=bowl)
    assert grip == 1.0 and pose.translation[2] == pytest.approx(_CARRY_Z)

    assert abs(wrap(yaw(pose.rotation) - yaw(high.rotation))) > 0.3
    assert from_heading(pose) == pytest.approx(from_heading(high), abs=1e-6)


def test_a_banana_above_the_bowl_goes_down_and_the_grip_opens_at_the_release_height(task):
    banana = np.concatenate([_BOWL[:2], [_RIM + 0.08], _BANANA[3:]])
    release = _down_at(np.append(_BOWL[:2], _RIM + expert.RELEASE_CLEAR))
    pose, grip = task.send(_down_at(banana[:3] + [0.0, 0.0, 0.02]), grip=_HELD_GRIP, banana=banana, contact=True)
    assert grip == 1.0
    np.testing.assert_allclose(pose.translation, release.translation, atol=1e-9)

    pose, grip = task.send(release, grip=_HELD_GRIP, banana=banana, contact=True)
    assert grip == 0.0
    np.testing.assert_allclose(pose.translation, release.translation, atol=1e-9)


def test_after_the_banana_falls_into_the_bowl_the_expert_retreats_up_with_the_grip_open(task):
    release = _down_at(np.append(_BOWL[:2], _RIM + expert.RELEASE_CLEAR))
    in_bowl = np.concatenate([_BOWL[:3], _BANANA[3:]])
    task.send(release, grip=_HELD_GRIP, banana=in_bowl, contact=True)
    task.time_ns += _OPEN_NS

    pose, grip = task.send(release, grip=0.0, banana=in_bowl)
    assert grip == 0.0
    retreat = np.append(_BOWL[:2], _CARRY_Z + _RIGHT_AT_ONCE.rise_margin)
    np.testing.assert_allclose(pose.translation, retreat, atol=1e-9)


def test_the_expert_keeps_the_grip_open_for_the_open_time_of_its_command_tuning_before_it_retreats():
    task = _Task(_at_once(open_sec=1.0))
    release = _down_at(np.append(_BOWL[:2], _RIM + expert.RELEASE_CLEAR))
    in_bowl = np.concatenate([_BOWL[:3], _BANANA[3:]])
    task.send(release, grip=_HELD_GRIP, banana=in_bowl, contact=True)
    task.time_ns += _OPEN_NS

    pose, grip = task.send(release, grip=0.0, banana=in_bowl)
    assert grip == 0.0
    np.testing.assert_allclose(pose.translation, release.translation, atol=1e-9)
    task.time_ns += 1_000_000_000 - _OPEN_NS
    pose, grip = task.send(release, grip=0.0, banana=in_bowl)
    assert grip == 0.0
    retreat = np.append(_BOWL[:2], _CARRY_Z + _RIGHT_AT_ONCE.rise_margin)
    np.testing.assert_allclose(pose.translation, retreat, atol=1e-9)


# Where a banana rests after the grip opens above the bowl and the banana does not get in: on the table far from the
# bowl, on the table beside the bowl after it falls off the rim, and on the rim.
_OUT_OF_BOWL = {
    'on the table': _BANANA,
    'beside the bowl': np.concatenate([_BOWL[:2] - [0.06, 0.0], _BANANA[2:]]),
    'on the rim': np.concatenate([_BOWL[:2] + [0.03, 0.0], [_BOWL[2] + 0.03], _BANANA[3:]]),
}


@pytest.mark.parametrize('banana', _OUT_OF_BOWL.values(), ids=_OUT_OF_BOWL.keys())
def test_a_banana_that_does_not_get_in_the_bowl_after_the_grip_opens_is_grasped_again(task, banana):
    release = _down_at(np.append(_BOWL[:2], _RIM + expert.RELEASE_CLEAR))
    task.send(release, grip=_HELD_GRIP, banana=np.concatenate([_BOWL[:3], _BANANA[3:]]), contact=True)
    task.time_ns += _OPEN_NS

    pose, grips = release, []
    while len(grips) < 6 and 1.0 not in grips:
        pose, grip = task.send(pose, banana=banana)
        grips.append(grip)
    assert grips[-1] == 1.0 and set(grips[:-1]) == {0.0}
    np.testing.assert_allclose(pose.translation, _grasp(banana).translation, atol=1e-9)


def test_a_new_expert_carries_a_banana_that_the_grip_holds_with_no_new_grasp(task):
    high = _down_at([0.75, 0.0, _CARRY_Z])
    banana = np.concatenate([high.translation - [0.0, 0.0, 0.01], _BANANA[3:]])
    pose, grip = task.send(high, grip=_HELD_GRIP, banana=banana, contact=True)
    assert grip == 1.0 and pose.translation[2] == pytest.approx(_CARRY_Z)
    assert _from_bowl(pose, high, banana) == pytest.approx(expert.DROP_SHIFT)


def test_the_arm_that_holds_the_banana_carries_it_and_the_arm_nearer_the_banana_parks(run):
    banana = np.concatenate([[0.7, -0.05, 0.4], _BANANA[3:]])
    left, right = _down_at(banana[:3] + [0.0, 0.0, 0.01]), _down_at([0.6, -0.2, 0.55])
    commands = run.send(right, banana=banana, contact=True, left=left, left_grip=_HELD_GRIP)

    assert _grip(commands, LEFT) == 1.0 and _grip(commands, RIGHT) == 0.0
    assert _moves_toward(right, _pose(commands), _RIGHT_PARKED.translation)


def test_an_arm_in_the_way_holds_the_other_arm_in_park(run):
    start = _down_at([0.6, -0.2, 0.55])
    commands = run.send(start, left=_down_at(_BANANA[:3] + [0.0, 0.05, 0.1]))

    assert _grip(commands) == 0.0
    assert _moves_toward(start, _pose(commands), _RIGHT_PARKED.translation)


def test_past_the_reach_of_the_arm_the_approach_axis_tilts_away_from_the_mount():
    mount = _ARMS[RIGHT].mount

    def approach(away_m: float) -> tuple[np.ndarray, np.ndarray]:
        banana = np.concatenate([mount[:2] + [away_m, 0.0], _BANANA[2:]])
        pose, _ = _Task().send(_down_at([0.6, -0.2, 0.5]), banana=banana)
        return pose.rotation(np.array([0.0, 0.0, 1.0])), expert.grasp_point(banana)[:2] - mount[:2]

    flat, _ = approach(0.4)
    assert np.allclose(flat, [0.0, 0.0, -1.0])
    tilted, away = approach(0.65)
    assert np.dot(tilted[:2], away) > 0.0 and tilted[2] < 0.0
    assert abs(tilted[0] * away[1] - tilted[1] * away[0]) < 1e-9


@pytest.mark.parametrize(
    ('tilt_per_m', 'max_tilt'),
    [(np.radians(60.0) / 0.16, np.radians(60.0)), (np.radians(30.0) / 0.16, np.radians(60.0)), (5.0, np.radians(20.0))],
)
def test_past_the_reach_of_the_arm_the_approach_axis_tilts_by_the_tilt_per_m_of_its_statics_up_to_the_largest_tilt(
    tilt_per_m, max_tilt
):
    statics = replace(_RIGHT_AT_ONCE, tilt_per_m=tilt_per_m, max_tilt=max_tilt)
    banana = np.concatenate([statics.mount[:2] + [0.65, 0.0], _BANANA[2:]])
    pose, _ = _Task(statics).send(_down_at([0.6, -0.2, 0.5]), banana=banana)
    away = np.linalg.norm(expert.grasp_point(banana)[:2] - statics.mount[:2])
    tilt = np.arccos(-pose.rotation(np.array([0.0, 0.0, 1.0]))[2])
    assert tilt == pytest.approx(min((away - statics.reach) * tilt_per_m, max_tilt))


def test_an_arm_that_stays_still_short_of_the_approach_pose_goes_down_from_where_it_is(task):
    above = _above_grasp()
    short = geom.Transform3D(above.translation - [0.018, 0.0, 0.0], above.rotation)
    pose, _ = task.send(short)
    np.testing.assert_allclose(pose.translation, above.translation, atol=1e-9)

    for _ in range(_STUCK_STEPS):
        task.send(short)
    pose, grip = task.send(short)
    assert grip == 0.0
    np.testing.assert_allclose(pose.translation, _grasp().translation, atol=1e-9)


def test_an_arm_that_stays_still_short_of_the_approach_pose_waits_the_stuck_time_of_its_command_tuning():
    task = _Task(replace(_RIGHT_AT_ONCE, command=replace(_AT_ONCE, stuck_sec=1.0)))
    above = _above_grasp()
    short = geom.Transform3D(above.translation - [0.018, 0.0, 0.0], above.rotation)
    task.send(short)

    for _ in range(_STUCK_STEPS):
        task.send(short)
    pose, _ = task.send(short)
    np.testing.assert_allclose(pose.translation, above.translation, atol=1e-9)
    for _ in range(_STUCK_STEPS):
        task.send(short)
    pose, _ = task.send(short)
    np.testing.assert_allclose(pose.translation, _grasp().translation, atol=1e-9)


def test_an_arm_that_stays_still_above_the_release_height_opens_the_grip(task):
    banana = np.concatenate([_BOWL[:2], [_RIM + 0.08], _BANANA[3:]])
    above = _down_at(banana[:3] + [0.0, 0.0, 0.02])
    pose, grip = task.send(above, grip=_HELD_GRIP, banana=banana, contact=True)
    assert grip == 1.0 and pose.translation[2] == pytest.approx(_RIM + expert.RELEASE_CLEAR)

    for _ in range(_STUCK_STEPS):
        task.send(above, grip=_HELD_GRIP, banana=banana, contact=True)
    _, grip = task.send(above, grip=_HELD_GRIP, banana=banana, contact=True)
    assert grip == 0.0


@pytest.mark.parametrize(('away', 'height'), [([0.05, 0.0, APPROACH_HEIGHT], APPROACH_HEIGHT), ([0.0, 0.0, 0.03], 0.0)])
def test_an_arm_that_stays_still_short_of_its_goal_takes_the_other_grasp_rotation(task, away, height):
    grasp = _grasp()
    short = geom.Transform3D(grasp.translation + away, grasp.rotation)
    pose, _ = task.send(short)
    np.testing.assert_allclose(pose.translation, grasp.translation + [0.0, 0.0, height], atol=1e-9)
    before = yaw(pose.rotation)

    for _ in range(_STUCK_STEPS + 1):
        pose, _ = task.send(short)
    assert abs(wrap(yaw(pose.rotation) - before)) == pytest.approx(np.pi)


@pytest.mark.parametrize('turned', [False, True])
def test_the_grasp_takes_the_rotation_within_the_wrist_turn_unless_the_arm_took_the_other(turned):
    statics = _RIGHT_AT_ONCE
    point = expert.grasp_point(_BANANA)
    away = point[:2] - statics.mount[:2]
    across = wrap(expert.grasp_yaw(_BANANA) - np.arctan2(away[1], away[0]))
    # A reach past the banana, so that the grasp pose does not tilt.
    task = _Task(replace(statics, reach=1.0, rest_yaw=across + np.pi, wrist_turn=1.75))
    short = geom.Transform3D(_grasp().translation + [0.05, 0.0, APPROACH_HEIGHT], _grasp().rotation)
    pose, _ = task.send(short)
    if turned:
        for _ in range(_STUCK_STEPS + 1):
            pose, _ = task.send(short)

    pose_away = pose.translation[:2] - statics.mount[:2]
    from_heading = wrap(yaw(pose.rotation) - np.arctan2(pose_away[1], pose_away[0]))
    assert abs(wrap(from_heading - across)) == pytest.approx(0.0 if turned else np.pi, abs=1e-6)


def _root_poses(state: dict) -> tuple[np.ndarray, np.ndarray]:
    objects = state[robolab_keys.STATE_RIGID_OBJECTS]
    return np.array(objects[BANANA][robolab_keys.STATE_ROOT_POSE]), np.array(
        objects[BOWL][robolab_keys.STATE_ROOT_POSE]
    )


@pytest.mark.parametrize('seed', range(5))
def test_a_layout_moves_the_banana_and_the_bowl_within_the_move_apart_and_turns_the_banana_about_z(seed):
    banana, bowl = _root_poses(expert.layout(np.random.default_rng(seed), 0.05, np.radians(30.0)))

    for pose, scene_file in ((banana, expert.BANANA_AT), (bowl, expert.BOWL_AT)):
        assert np.all(np.abs(pose[:2] - scene_file[0][:2]) <= 0.05)
        assert pose[2] == pytest.approx(scene_file[0][2])
    assert np.linalg.norm(banana[:2] - bowl[:2]) > expert.LAYOUT_APART_M
    np.testing.assert_allclose(bowl[3:], expert.BOWL_AT[1])
    turn = geom.Rotation.from_quat(banana[3:]) * geom.Rotation.from_quat(expert.BANANA_AT[1]).inv
    assert turn.angle <= np.radians(30.0) + 1e-6
    np.testing.assert_allclose(turn(np.array([0.0, 0.0, 1.0])), [0.0, 0.0, 1.0], atol=1e-6)


def test_an_expert_that_drives_from_its_first_element_never_presses_take_over_or_hand_back(run):
    start = _down_at([0.6, -0.2, 0.55])
    pose, fields = start, []
    run.truth.put(_truth(_BANANA, _BOWL, False))
    for _ in range(60):
        fields.append(run.element(_obs(pose, source=Driver.TELEOPERATOR)))
        pose = _pose(fields[-1])

    assert [(each[PRESS_TAKE_OVER], each[PRESS_HAND_BACK]) for each in fields] == [(None, None)] * len(fields)
    assert _moves_toward(start, pose, _grasp().translation)


def test_while_another_source_drives_the_expert_commands_the_pose_where_the_arm_is(run):
    start = _down_at([0.6, -0.2, 0.55])

    commands = run.send(start, source=Driver.POLICY)

    np.testing.assert_allclose(_pose(commands).as_matrix, start.as_matrix, atol=1e-9)
    assert commands[PRESS_TAKE_OVER] is None


def test_the_expert_takes_over_from_a_source_that_takes_the_arm_back_to_an_earlier_phase(run):
    above = _grasp() * geom.Transform3D(np.array([0.0, 0.0, -0.03]))
    commands = run.send(above, source=Driver.POLICY)
    assert commands[PRESS_TAKE_OVER] is None

    commands = run.send(_down_at([0.6, -0.2, 0.55]), source=Driver.POLICY)
    assert commands[PRESS_TAKE_OVER] == run.time_ns - _PERIOD_NS


def test_after_a_takeover_before_the_grasp_the_expert_drives_until_the_grip_holds_the_banana_and_hands_back(run):
    above = _grasp() * geom.Transform3D(np.array([0.0, 0.0, -0.03]))
    run.send(above, source=Driver.POLICY)
    run.send(_down_at([0.6, -0.2, 0.55]), source=Driver.POLICY)
    commands = run.send(_down_at([0.6, -0.2, 0.55]))
    assert commands[PRESS_HAND_BACK] is None

    commands = run.send(above)
    assert commands[PRESS_HAND_BACK] is None

    commands = run.send(_grasp(), grip=_HELD_GRIP, contact=True)
    assert _grip(commands) == 1.0 and commands[PRESS_HAND_BACK] == run.time_ns - _PERIOD_NS


# The env origin of the kinematic scene in the rig's world frame, and the reach of a grip that closes on the banana.
_ORIGIN = np.array([0.3, 0.0, _TABLE - expert.BANANA_AT[0][2] + 0.018])
_GRAB_M = 0.02
_START = {arm: _down_at(statics.mount + [0.2, 0.0, 0.15]) for arm, statics in _ARMS.items()}


class _KinematicScene:
    """A kinematic stand-in of ``BananaInBowlTask``: each arm takes the pose of its command at once, so the test does
    not depend on how a pose is solved. A grip that closes near the grasp point holds the banana. An open grip lets go
    of the banana, which falls into the bowl or onto the table.

    A fake takeover picks the source that drives from the press fields, in the step of the press: Take over gives the
    arm to the expert, and Hand back gives it back to the policy. ``source`` drives first."""

    def __init__(self, seed: int, source: Driver = Driver.POLICY):
        banana, bowl = _root_poses(expert.layout(np.random.default_rng(seed), 0.05, np.radians(30.0)))
        banana[:3] += _ORIGIN
        bowl[:3] += _ORIGIN
        self.banana, self.bowl = banana, bowl
        self.rest_z = self.banana[2]
        self.arms = dict(_START)
        self.grips = dict.fromkeys(_ARMS, 0.0)
        self.held: tuple[str, geom.Transform3D] | None = None  # the arm that holds the banana, and its banana pose
        self.source = source
        self.presses: dict = {PRESS_TAKE_OVER: None, PRESS_HAND_BACK: None}
        self.sources = [self.source]

    def obs(self) -> Obs:
        observed = {arm: self.grips[arm] * (_HELD_GRIP if self.held and self.held[0] == arm else 1.0) for arm in _ARMS}
        return _obs(self.arms[RIGHT], observed[RIGHT], self.arms[LEFT], observed[LEFT], self.source)

    def truth(self) -> dict:
        return _truth(self.banana, self.bowl, self.held is not None)

    def select(self, fields: Mapping[str, Any]) -> None:
        pressed = {name: fields[name] != self.presses[name] for name in self.presses}
        self.presses = {name: fields[name] for name in self.presses}
        if self.source == Driver.POLICY and pressed[PRESS_TAKE_OVER]:
            self.source = Driver.TELEOPERATOR
        elif self.source == Driver.TELEOPERATOR and pressed[PRESS_HAND_BACK]:
            self.source = Driver.POLICY
        if self.source != self.sources[-1]:
            self.sources.append(self.source)

    def apply(self, commands: dict) -> None:
        for arm, statics in _ARMS.items():
            command = commands[keys.arm_channel(keys.ROBOT_COMMAND, arm)]
            self.arms[arm] = command.pose * statics.grip_point
            self.grips[arm] = 1.0 if commands[keys.arm_channel(keys.TARGET_GRIP, arm)] >= 0.5 else 0.0
        if self.held is not None:
            arm, in_grip = self.held
            if self.grips[arm] == 0.0:
                self._let_go()
            else:
                pose = self.arms[arm] * in_grip
                self.banana = np.concatenate([pose.translation, pose.rotation.as_quat])
        for arm in _ARMS:
            near = np.linalg.norm(self.arms[arm].translation - expert.grasp_point(self.banana)) <= _GRAB_M
            if self.held is None and self.grips[arm] == 1.0 and near:
                banana = geom.Transform3D(self.banana[:3], geom.Rotation.from_quat(self.banana[3:]))
                self.held = arm, self.arms[arm].inv * banana

    def _let_go(self) -> None:
        self.held = None
        inside = np.linalg.norm(self.banana[:2] - self.bowl[:2]) <= expert.IN_BOWL_M
        self.banana[2] = self.bowl[2] if inside else self.rest_z

    def done(self) -> bool:
        return self.held is None and expert.in_bowl(self.banana, self.bowl)


def _drive(scene: _KinematicScene, policy, steps: int = 600) -> int | None:
    """Run ``scene`` for not more than ``steps`` control steps, with ``policy(index, scene)`` as the source and the
    expert as the teleoperator. The step at which the banana rests in the bowl, or None."""
    run = _Run()
    try:
        for index in range(steps):
            run.truth.put(scene.truth())
            commands = run.element(scene.obs())
            scene.select(commands)
            if scene.source == Driver.TELEOPERATOR:
                scene.apply({name: value for name, value in commands.items() if name not in PRESS_FIELDS})
            else:
                scene.apply(policy(index, scene))
            if scene.done():
                return index + 1
        return None
    finally:
        run.close()


def _hold(index: int, scene: _KinematicScene) -> dict:
    """A policy that commands each arm where it is, with the grip as it is."""
    return {
        name: value
        for arm in _ARMS
        for name, value in {
            keys.arm_channel(keys.ROBOT_COMMAND, arm): CartesianPosition(scene.arms[arm] * _ARMS[arm].grip_point.inv),
            keys.arm_channel(keys.TARGET_GRIP, arm): scene.grips[arm],
        }.items()
    }


def _pull_back(index: int, scene: _KinematicScene) -> dict:
    """A policy that moves the grip point of each arm back toward its mount and up for 30 steps, and then holds."""
    commands = _hold(index, scene)
    if index < 30:
        for arm in _ARMS:
            pose = scene.arms[arm]
            moved = geom.Transform3D(pose.translation + [-0.005, 0.0, 0.004], pose.rotation)
            commands[keys.arm_channel(keys.ROBOT_COMMAND, arm)] = CartesianPosition(moved * _ARMS[arm].grip_point.inv)
    return commands


@pytest.mark.parametrize('seed', range(5))
def test_an_expert_that_drives_from_the_start_puts_the_banana_in_the_bowl_and_never_hands_back_as_in_round_0(seed):
    scene = _KinematicScene(seed, source=Driver.TELEOPERATOR)

    assert _drive(scene, _hold) is not None
    assert scene.sources == [Driver.TELEOPERATOR]


@pytest.mark.parametrize('seed', range(5))
def test_the_expert_takes_over_from_a_policy_that_leaves_its_path_hands_back_and_puts_the_banana_in_the_bowl(seed):
    scene = _KinematicScene(seed)

    assert _drive(scene, _pull_back) is not None
    assert scene.sources[:4] == [Driver.POLICY, Driver.TELEOPERATOR, Driver.POLICY, Driver.TELEOPERATOR]
