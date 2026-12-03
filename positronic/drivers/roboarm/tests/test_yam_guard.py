"""The YAM guard through the YAM driver: random commands and chain faults with the guard on and off, judged by the
independent Menagerie YAM model. The guard needs ``shared_kinematics``; the ``yam-harness`` CI job installs it.
"""

import numpy as np
import pytest

from positronic.drivers.roboarm import command
from positronic.drivers.roboarm.tests import yam_harness as harness
from positronic.drivers.roboarm.tests.menagerie_judge import MenagerieYam, Source
from positronic.drivers.roboarm.tests.test_yam_harness import CASES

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


def test_a_blocking_move_across_the_mid_plane_arrives_where_the_guard_cut_it(judge_model):
    case = _one_step(ACROSS, harness.Kind.BLOCKING)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert len(trace.answers) == 1 and not isinstance(trace.answers[0], Exception)
    assert not harness.judge_trace(trace, judge_model).contacts


@pytest.mark.parametrize('seed', range(CASES))
def test_with_the_guard_no_random_case_sends_the_arm_past_a_side(seed, judge_model):
    """The judge checks the joints that the driver sent."""
    trace = harness.run_case(harness.random_case(seed), base_pose=harness.RIGHT_MOUNT, box=BOX)
    verdict = harness.judge_trace(trace, judge_model)
    sent = [c for c in verdict.contacts if c.source is Source.SENT]
    assert not sent, sent[0]
