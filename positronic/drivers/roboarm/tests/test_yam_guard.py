"""The YAM guard through the YAM driver: random commands and chain faults with the guard on and off, judged by the
independent Menagerie YAM model. The guard needs ``shared_kinematics``; the ``yam-harness`` CI job installs it.
"""

import numpy as np
import pytest

from positronic.drivers.roboarm import command
from positronic.drivers.roboarm.tests import yam_harness as harness
from positronic.drivers.roboarm.tests.menagerie_judge import MenagerieYam, Source
from positronic.drivers.roboarm.tests.test_yam_harness import CASES
from positronic.drivers.roboarm.yam.guard import YamGuard
from positronic.drivers.roboarm.yam.settle import PARK_SETTLE
from positronic.drivers.utils import MoveStatus

pytest.importorskip('shared_kinematics')

BOX = harness.guard_box()  # the mid plane between the two arms, and the desk top
ACROSS = command.JointPosition(np.array([1.2, 1.2, 1.0, 0.0, 0.0, 0.0]))  # joint 1 turns toward the other arm


@pytest.fixture(scope='module')
def judge_model():
    return MenagerieYam(harness.RIGHT_MOUNT)


def _one_step(cmd: command.CommandType, kind: harness.Kind) -> harness.Case:
    return harness.Case(0, (harness.Step(0.0, kind, cmd),), harness.Faults(), duration_s=3.0)


def test_a_streamed_target_across_the_mid_plane_stops_the_arm_short_of_it(judge_model):
    case = _one_step(ACROSS, harness.Kind.JOINTS)
    off = harness.judge_trace(harness.run_case(case, base_pose=harness.RIGHT_MOUNT), judge_model)
    on = harness.judge_trace(harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX), judge_model)
    assert off.nearest[harness.MID_PLANE.name].distance < -0.1
    assert on.nearest[harness.MID_PLANE.name].distance >= 0.0
    assert not on.contacts


def test_a_blocking_move_across_the_mid_plane_answers_bounded_where_the_guard_cut_it(judge_model):
    case = _one_step(ACROSS, harness.Kind.BLOCKING)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert trace.answers == [MoveStatus.BOUNDED]
    assert not harness.judge_trace(trace, judge_model).contacts


def test_a_blocking_move_that_the_guard_does_not_cut_answers_arrived():
    inside = command.JointPosition(np.array([-0.3, 1.2, 1.0, 0.0, 0.0, 0.0]))  # joint 1 turns away from the other arm
    trace = harness.run_case(_one_step(inside, harness.Kind.BLOCKING), base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert trace.answers == [MoveStatus.ARRIVED]


@pytest.mark.parametrize('seed', range(CASES))
def test_with_the_guard_no_random_case_sends_the_arm_past_a_side(seed, judge_model):
    """The judge checks the joints that the driver sent."""
    trace = harness.run_case(harness.random_case(seed), base_pose=harness.RIGHT_MOUNT, box=BOX)
    verdict = harness.judge_trace(trace, judge_model)
    sent = [c for c in verdict.contacts if c.source is Source.SENT]
    assert not sent, sent[0]


# A real YAM park rests 22-27 mrad short of the parking pose on joints 2-4, so it corrects past the stops
PARK_GAP_RAD = 0.027


def test_with_the_guard_a_park_that_rests_above_the_stops_presses_onto_them():
    case = harness.Case(0, (), harness.Faults(sag_rad=PARK_GAP_RAD), duration_s=1.0)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert np.min(trace.sent[:, harness.SAG_JOINT]) < -PARK_GAP_RAD + PARK_SETTLE.tolerance_rad
    np.testing.assert_allclose(trace.where[-1][:6], np.zeros(6), atol=PARK_SETTLE.tolerance_rad)


def test_a_park_press_past_the_range_waits_until_the_guard_passes_the_move(monkeypatch):
    """A guard that holds joint 2 above its stop holds the press below the stop too."""
    floor = 0.02  # where the guard holds joint 2, within a park correction of the stop
    step = YamGuard.step

    def held_above_the_stop(guard, sent, read, target, dt):
        joints = step(guard, sent, read, target, dt).copy()
        joints[harness.SAG_JOINT] = max(joints[harness.SAG_JOINT], floor)
        return joints

    monkeypatch.setattr(YamGuard, 'step', held_above_the_stop)
    case = harness.Case(0, (), harness.Faults(sag_rad=PARK_GAP_RAD), duration_s=1.0)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert np.min(trace.sent[1:, harness.SAG_JOINT]) >= floor  # the first command, at the boot pose, has no step
