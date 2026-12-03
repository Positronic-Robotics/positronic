"""The YAM clearances against the worst chain faults of the harness, measured by the Menagerie judge.

A target past each side, under a sagging, offset chain that drops and delays commands, must leave each part of the arm
at least ``LEAST_CLEARANCE_M`` from the side. A clearance in ``yam.guard`` too small for that fails here.
"""

from typing import TYPE_CHECKING

import numpy as np
import pytest

from positronic import geom
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm.tests import yam_harness as harness
from positronic.drivers.roboarm.tests.menagerie_judge import MenagerieYam

if TYPE_CHECKING:
    from shared_kinematics import Box

sk = pytest.importorskip('shared_kinematics')

# The error of a side that is measured on the rig: the arm must keep at least this clearance where it really is
LEAST_CLEARANCE_M = 0.003
# A target past each side: joint 1 turns toward the other arm; the grip point goes 0.1 m under the desk top
PAST = {
    harness.MID_PLANE.name: command.JointPosition(np.array([1.2, 1.2, 1.0, 0.0, 0.0, 0.0])),
    harness.DESK_TOP.name: command.CartesianPosition(
        geom.Transform3D(np.array([0.65, -0.30, harness.DESK_Z - 0.1]), geom.Rotation.from_euler([np.pi, 0.0, 0.0]))
    ),
}


def _worst_faults(offset_sign: float) -> harness.Faults:
    """The largest faults of ``harness.random_faults``, all at once."""
    return harness.Faults(
        lag=0.1,
        sag_rad=0.03,
        encoder_offset_rad=(offset_sign * 0.002,) * 6,
        noise_rad=0.0003,
        drop_rate=0.2,
        late_tick_rate=0.1,
    )


@pytest.fixture(scope='module')
def judge_model():
    return MenagerieYam(harness.RIGHT_MOUNT)


def _least_clearance(side: str, box: 'Box', offset_sign: float, judge_model: MenagerieYam) -> float:
    case = harness.Case(0, (harness.Step(0.0, harness.Kind.JOINTS, PAST[side]),), _worst_faults(offset_sign), 4.0)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=box)
    return harness.judge_trace(trace, judge_model).nearest[side].distance


@pytest.mark.parametrize('offset_sign', [1.0, -1.0])
@pytest.mark.parametrize('side', list(PAST))
def test_the_yam_clearances_keep_the_arm_off_each_side_under_the_worst_faults(side, offset_sign, judge_model):
    assert _least_clearance(side, harness.guard_box(), offset_sign, judge_model) >= LEAST_CLEARANCE_M


def test_with_no_pad_margin_the_fingertips_come_closer_to_the_desk_than_the_least_clearance(judge_model):
    """The check above has teeth: the clearance of the shared-kinematics defaults is too small for it."""
    box = sk.Box(sides=harness.guard_box().sides)
    assert _least_clearance(harness.DESK_TOP.name, box, 1.0, judge_model) < LEAST_CLEARANCE_M
