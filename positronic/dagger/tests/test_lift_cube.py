from dataclasses import replace

import numpy as np
import pytest
from eval_vocabulary.episode import GT_STATE_GRIPPER_CONTACT, GT_STATE_POSE

import pimm
from positronic import geom, keys
from positronic.dagger.expert import APPROACH_HEIGHT, DOWN, CommandTuning, object_key
from positronic.dagger.lift_cube import CUBE_HALF, CUBE_NAME, LIFT_HEIGHT, TABLE_TOP, LiftCube, LiftCubeDone
from positronic.drivers.roboarm.command import CartesianPosition
from positronic.eval import keys as eval_keys
from positronic.policy.base import Commands
from positronic.tests.testing_coutils import drive_scheduler

UP = TABLE_TOP + CUBE_HALF + LIFT_HEIGHT
_CUBE = np.array([0.5, 0.0, TABLE_TOP + CUBE_HALF, 1.0, 0.0, 0.0, 0.0])  # a cube on the table
# A commanded pose that gets to its goal in one step and never goes back to the grip point.
_AT_ONCE = CommandTuning(speed=100.0, turn_speed=1000.0, track_m=10.0, track_rad=10.0)
# The observed grip of a grip that closes on a cube and stops before its end.
_HELD_GRIP = (0.15, 0.9)


def _truth(cube: np.ndarray, contact: bool) -> dict:
    return {object_key(CUBE_NAME, GT_STATE_POSE): cube, object_key(CUBE_NAME, GT_STATE_GRIPPER_CONTACT): contact}


def _obs(pose: geom.Transform3D, grip: float) -> dict:
    return {keys.EE_POSE: pose.as_vector(geom.Rotation.Representation.QUAT), keys.GRIP: grip}


def _commanded(commands: Commands) -> tuple[geom.Transform3D, float]:
    command = commands[keys.ROBOT_COMMAND]
    assert isinstance(command, CartesianPosition)
    return command.pose, commands[keys.TARGET_GRIP]


def test_the_done_of_lift_cube_comes_once_for_each_lift_of_the_cube_past_the_lift_height():
    done = LiftCubeDone()
    with pimm.World(virtual_time=True) as world:
        truth = world.pair(done.gt_state)
        ended = world.pair(done.done)
        scheduler = world.start([done])
        emitted = []
        for z in (TABLE_TOP + CUBE_HALF, UP + 0.001, UP + 0.01, TABLE_TOP + CUBE_HALF, UP + 0.001):
            truth.emit(_truth(np.array([0.5, 0.0, z, 1.0, 0.0, 0.0, 0.0]), False))
            drive_scheduler(scheduler, steps=2)
            emitted.append(pimm.value_updated(ended))
    assert emitted == [None, {eval_keys.SUCCESS: True}, None, None, {eval_keys.SUCCESS: True}]


def test_the_expert_commands_the_rise_and_the_lift_past_their_heights_by_its_margins():
    beside = geom.Transform3D(_CUBE[:3] + [0.2, 0.0, 0.01], DOWN)
    lift = LiftCube(beside, 0, rise_margin=0.05, lift_margin=0.1, held_grip=_HELD_GRIP, command=_AT_ONCE)

    rise, grip = _commanded(lift.move(_obs(beside, 0.0), _truth(_CUBE, False), 20_000_000, True).commands)
    assert grip == 0.0
    assert rise.translation[2] == pytest.approx(_CUBE[2] + APPROACH_HEIGHT + 0.05)
    held = geom.Transform3D(_CUBE[:3], DOWN)
    up, grip = _commanded(lift.move(_obs(held, 0.5), _truth(_CUBE, True), 40_000_000, True).commands)
    assert grip == 1.0
    assert up.translation[2] == pytest.approx(UP + 0.1)


@pytest.mark.parametrize(('reach_m', 'goes_down'), [(0.012, False), (0.02, True)])
def test_the_expert_goes_down_from_the_approach_pose_within_the_reach_distance_of_its_command_tuning(
    reach_m, goes_down
):
    short = geom.Transform3D(_CUBE[:3] + [0.016, 0.0, APPROACH_HEIGHT], DOWN)
    command = replace(_AT_ONCE, reach_m=reach_m)
    lift = LiftCube(short, 0, rise_margin=0.03, lift_margin=0.06, held_grip=_HELD_GRIP, command=command)

    pose, grip = _commanded(lift.move(_obs(short, 0.0), _truth(_CUBE, False), 20_000_000, True).commands)
    assert grip == 0.0
    np.testing.assert_allclose(pose.translation, _CUBE[:3] + [0.0, 0.0, 0.0 if goes_down else APPROACH_HEIGHT])


@pytest.mark.parametrize(('open_grip', 'goes_down'), [(0.1, False), (0.3, True)])
def test_the_expert_goes_down_from_the_approach_pose_with_a_grip_at_the_open_grip_of_its_command_tuning_or_below(
    open_grip, goes_down
):
    above = geom.Transform3D(_CUBE[:3] + [0.0, 0.0, APPROACH_HEIGHT], DOWN)
    command = replace(_AT_ONCE, open_grip=open_grip)
    lift = LiftCube(above, 0, rise_margin=0.03, lift_margin=0.06, held_grip=_HELD_GRIP, command=command)

    pose, grip = _commanded(lift.move(_obs(above, 0.2), _truth(_CUBE, False), 20_000_000, True).commands)
    assert grip == 0.0
    np.testing.assert_allclose(pose.translation, _CUBE[:3] + [0.0, 0.0, 0.0 if goes_down else APPROACH_HEIGHT])


@pytest.mark.parametrize(('held_grip', 'lifts'), [((0.15, 0.9), False), ((0.05, 0.9), True)])
def test_the_expert_lifts_a_cube_that_the_grip_holds_at_an_observed_grip_in_its_held_grip(held_grip, lifts):
    grasp = geom.Transform3D(_CUBE[:3], DOWN)
    lift = LiftCube(grasp, 0, rise_margin=0.03, lift_margin=0.06, held_grip=held_grip, command=_AT_ONCE)

    pose, grip = _commanded(lift.move(_obs(grasp, 0.1), _truth(_CUBE, True), 20_000_000, True).commands)
    assert grip == 1.0
    assert pose.translation[2] == pytest.approx(UP + 0.06 if lifts else _CUBE[2])


@pytest.mark.parametrize('close_sec', [0.6, 1.0])
def test_a_grip_that_closes_on_no_cube_stays_closed_for_the_close_time_of_its_command_tuning_and_then_opens(close_sec):
    grasp = geom.Transform3D(_CUBE[:3], DOWN)
    command = replace(_AT_ONCE, close_sec=close_sec)
    lift = LiftCube(grasp, 0, rise_margin=0.03, lift_margin=0.06, held_grip=_HELD_GRIP, command=command)

    def commanded(grip: float, now_ns: int) -> tuple[geom.Transform3D, float]:
        return _commanded(lift.move(_obs(grasp, grip), _truth(_CUBE, False), now_ns, True).commands)

    assert commanded(0.0, 0)[1] == 1.0
    closing_ns = 20_000_000  # the grip gets past open here
    for now_ns in (closing_ns, closing_ns + int(close_sec * 1e9) - 1):
        assert commanded(0.5, now_ns)[1] == 1.0
    opens_ns = closing_ns + int(close_sec * 1e9)
    assert commanded(0.5, opens_ns)[1] == 0.0
    pose, grip = commanded(0.5, opens_ns + 20_000_000)
    assert grip == 0.0 and pose.translation[2] > _CUBE[2] + APPROACH_HEIGHT
