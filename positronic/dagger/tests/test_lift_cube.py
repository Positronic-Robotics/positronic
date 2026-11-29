import numpy as np
import pytest

import pimm
from positronic import geom
from positronic.dagger.expert import DOWN, CommandTuning
from positronic.dagger.lift_cube import (
    APPROACH_HEIGHT,
    CUBE_HALF,
    CUBE_POSE,
    LIFT_HEIGHT,
    TABLE_TOP,
    LiftCube,
    LiftCubeDone,
    Phase,
)
from positronic.eval import keys as eval_keys
from positronic.tests.testing_coutils import drive_scheduler

UP = TABLE_TOP + CUBE_HALF + LIFT_HEIGHT
_CUBE = np.array([0.5, 0.0, TABLE_TOP + CUBE_HALF, 1.0, 0.0, 0.0, 0.0])  # a cube on the table


def test_the_done_of_lift_cube_comes_once_for_each_lift_of_the_cube_past_the_lift_height():
    done = LiftCubeDone()
    with pimm.World(virtual_time=True) as world:
        truth = world.pair(done.gt_state)
        ended = world.pair(done.done)
        scheduler = world.start([done])
        emitted = []
        for z in (TABLE_TOP + CUBE_HALF, UP + 0.001, UP + 0.01, TABLE_TOP + CUBE_HALF, UP + 0.001):
            truth.emit({CUBE_POSE: [0.5, 0.0, z, 1.0, 0.0, 0.0, 0.0]})
            drive_scheduler(scheduler, steps=2)
            emitted.append(pimm.value_updated(ended))
    assert emitted == [None, {eval_keys.SUCCESS: True}, None, None, {eval_keys.SUCCESS: True}]


def test_the_expert_commands_the_rise_and_the_lift_past_their_heights_by_its_margins():
    beside = geom.Transform3D(_CUBE[:3] + [0.2, 0.0, 0.01], DOWN)
    lift = LiftCube(beside, 0, rise_margin=0.05, lift_margin=0.1, command=CommandTuning())

    lift.command(beside, 0.0, _CUBE, False, 0, True)
    assert lift.phase == Phase.RISE
    assert lift.goal.translation[2] == pytest.approx(_CUBE[2] + APPROACH_HEIGHT + 0.05)
    lift.command(geom.Transform3D(_CUBE[:3], DOWN), 0.5, _CUBE, True, 20_000_000, True)
    assert lift.phase == Phase.LIFT
    assert lift.goal.translation[2] == pytest.approx(UP + 0.1)


@pytest.mark.parametrize(('reach_m', 'phase'), [(0.012, Phase.ABOVE), (0.02, Phase.DOWN)])
def test_the_expert_goes_down_from_the_approach_pose_within_the_reach_distance_of_its_command_tuning(reach_m, phase):
    short = geom.Transform3D(_CUBE[:3] + [0.016, 0.0, APPROACH_HEIGHT], DOWN)
    lift = LiftCube(short, 0, rise_margin=0.03, lift_margin=0.06, command=CommandTuning(reach_m=reach_m))

    lift.command(short, 0.0, _CUBE, False, 0, True)
    assert lift.phase == phase


@pytest.mark.parametrize('close_sec', [0.6, 1.0])
def test_a_grip_that_closes_on_no_cube_stays_in_close_for_the_close_time_of_its_command_tuning(close_sec):
    grasp = geom.Transform3D(_CUBE[:3], DOWN)
    lift = LiftCube(grasp, 0, rise_margin=0.03, lift_margin=0.06, command=CommandTuning(close_sec=close_sec))
    lift.command(grasp, 0.0, _CUBE, False, 0, True)
    assert lift.phase == Phase.CLOSE

    closing_ns = 20_000_000  # the grip gets past open here
    for now_ns in (closing_ns, closing_ns + int(close_sec * 1e9) - 1):
        lift.command(grasp, 0.5, _CUBE, False, now_ns, True)
        assert lift.phase == Phase.CLOSE
    lift.command(grasp, 0.5, _CUBE, False, closing_ns + int(close_sec * 1e9), True)
    assert lift.phase != Phase.CLOSE
