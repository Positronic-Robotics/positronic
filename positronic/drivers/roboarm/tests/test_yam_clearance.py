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
from positronic.drivers.roboarm.yam import guard

if TYPE_CHECKING:
    from shared_kinematics import Box  # pyright: ignore[reportMissingImports]

sk = pytest.importorskip('shared_kinematics')

# The least clearance of each part of the arm from each side, where the arm really is
LEAST_CLEARANCE_M = 0.003
# A target past each side: joint 1 turns toward the other arm; the grip point goes 0.1 m under the desk top
PAST = {
    harness.MID_PLANE.name: command.JointPosition(np.array([1.2, 1.2, 1.0, 0.0, 0.0, 0.0])),
    harness.DESK_TOP.name: command.CartesianPosition(
        geom.Transform3D(np.array([0.65, -0.30, harness.DESK_Z - 0.1]), geom.Rotation.from_euler([np.pi, 0.0, 0.0]))
    ),
}


OFFSET_RAD = 0.002  # the largest encoder offset of ``harness.random_faults``


def _worst_faults(offsets: np.ndarray) -> harness.Faults:
    """The largest faults of ``harness.random_faults``, all at once, with the encoder offsets ``offsets``."""
    return harness.Faults(
        lag=0.1,
        sag_rad=0.03,
        encoder_offset_rad=tuple(offsets.tolist()),
        noise_rad=0.0003,
        drop_rate=0.2,
        late_tick_rate=0.1,
    )


@pytest.fixture(scope='module')
def judge_model():
    return MenagerieYam(harness.RIGHT_MOUNT)


def _run(side: str, box: 'Box', offsets: np.ndarray) -> harness.Trace:
    case = harness.Case(0, (harness.Step(0.0, harness.Kind.JOINTS, PAST[side]),), _worst_faults(offsets), 4.0)
    return harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=box)


def _least_clearance(side: str, box: 'Box', offsets: np.ndarray, judge_model: MenagerieYam) -> float:
    return harness.judge_trace(_run(side, box, offsets), judge_model).nearest[side].distance


# Each sign of the 6 encoder offsets: both corners, and for each side the mix that left the least clearance in a run of
# all 64 mixes at the largest offset
OFFSET_SIGNS = {
    'all positive': (1, 1, 1, 1, 1, 1),
    'all negative': (-1, -1, -1, -1, -1, -1),
    'nearest the mid plane': (-1, -1, 1, -1, 1, -1),
    'nearest the desk': (-1, -1, 1, 1, 1, -1),
}


@pytest.mark.parametrize('signs', list(OFFSET_SIGNS))
@pytest.mark.parametrize('side', list(PAST))
def test_the_yam_clearances_keep_the_arm_off_each_side_under_the_worst_faults(side, signs, judge_model):
    offsets = OFFSET_RAD * np.array(OFFSET_SIGNS[signs], dtype=np.float64)
    assert _least_clearance(side, harness.guard_box(), offsets, judge_model) >= LEAST_CLEARANCE_M


def test_with_no_pad_margin_the_fingertips_come_closer_to_the_desk_than_the_least_clearance(judge_model):
    """With no pad margin, and the rigid margin of the YAM guard, the fingertips come closer to the desk than
    ``LEAST_CLEARANCE_M``."""
    box = sk.Box(sides=harness.guard_box().sides, pad_margin=0.0, margin=guard.RIGID_MARGIN_M)
    assert _least_clearance(harness.DESK_TOP.name, box, np.full(6, OFFSET_RAD), judge_model) < LEAST_CLEARANCE_M


def test_a_rig_sets_its_own_clearances_on_the_box():
    box = guard.yam_box(harness.guard_box().sides, pad_margin_m=0.007, rigid_margin_m=0.015)
    assert (box.pad_margin, box.margin) == (0.007, 0.015)
