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
    cube = np.array([0.5, 0.0, TABLE_TOP + CUBE_HALF, 1.0, 0.0, 0.0, 0.0])
    beside = geom.Transform3D(cube[:3] + [0.2, 0.0, 0.01], DOWN)
    lift = LiftCube(beside, 0, rise_margin=0.05, lift_margin=0.1, command=CommandTuning())

    lift.command(beside, 0.0, cube, False, 0, True)
    assert lift.phase == Phase.RISE
    assert lift.goal.translation[2] == pytest.approx(cube[2] + APPROACH_HEIGHT + 0.05)
    lift.command(geom.Transform3D(cube[:3], DOWN), 0.5, cube, True, 20_000_000, True)
    assert lift.phase == Phase.LIFT
    assert lift.goal.translation[2] == pytest.approx(UP + 0.1)
