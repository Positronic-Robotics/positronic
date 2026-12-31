"""The arm-to-arm guard through both YAM drivers: two arms that reach into the same space, over a link between them
that loses, delays or stops messages, judged by two Menagerie YAM models. The guard needs ``shared_kinematics``; the
``yam-harness`` CI job installs it.

``YAM_PAIR_CASES`` sets the count of random cases of two arms (default 2); the CI job of the YAM driver runs more.
"""

import dataclasses
import os

import numpy as np
import pytest

from pimm.tests.testing import MockClock
from positronic import geom
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.arm_to_arm import GapChecks
from positronic.drivers.roboarm.tests import yam_harness as harness
from positronic.drivers.roboarm.tests import yam_pair_harness as pair_harness
from positronic.drivers.roboarm.tests.menagerie_judge import MenagerieYam, MenagerieYamPair, PairVerdict, Source
from positronic.drivers.roboarm.yam.driver import DEFAULT_MOTION
from positronic.drivers.roboarm.yam.guard import yam_parts
from positronic.drivers.roboarm.yam.kinematics import YamKinematics
from positronic.drivers.roboarm.yam.settle import MOVE_SETTLE
from positronic.drivers.utils import MoveAbandoned, MoveStatus

pytest.importorskip('shared_kinematics')

CASES = int(os.environ.get('YAM_PAIR_CASES', '2'))
# The least gap between the two arms where they are, under the faults of a case
LEAST_GAP_M = 0.005
TURN_RAD = 1.2  # joint 1 of each arm turns this far toward the other arm
CLEAN_LINK = pair_harness.LinkFaults()


def test_the_link_loses_only_a_message_that_a_newer_message_replaces():
    """A pimm port keeps the newest message, so the last message of an arm comes, as the pose of a parked arm does."""
    clock = MockClock()
    link = pair_harness._Link(clock, pair_harness.LinkFaults(drop_rate=1.0), np.random.default_rng(0))
    link.emit('first')
    link.emit('newest')
    message = link.read()
    assert message is not None and message.data == 'newest'


@pytest.mark.parametrize('seed', range(20))
def test_a_read_of_the_link_gives_the_newest_message_that_has_come(seed):
    """Messages come out of order, and a read after both have come gives the newer one."""
    clock = MockClock()
    link = pair_harness._Link(clock, pair_harness.LinkFaults(delay_s=0.1), np.random.default_rng(seed))
    link.emit('older')
    link.emit('newest')
    clock.set(0.2)
    message = link.read()
    assert message is not None and message.data == 'newest'


def test_the_pair_report_names_how_each_blocking_move_ended():
    answers = [
        MoveStatus.ARRIVED,
        MoveStatus.BOUNDED,
        DeviceFault('lost', FaultKind.ARM),
        MoveAbandoned(),
        ValueError(),
    ]
    assert [pair_harness.MoveEnd.of(answer) for answer in answers] == list(pair_harness.MoveEnd)


@pytest.fixture(scope='module')
def judge_model() -> MenagerieYamPair:
    return MenagerieYamPair(pair_harness.MOUNTS)


@pytest.mark.parametrize('opening', [0.0, 0.5, 1.0])
def test_the_parts_of_an_arm_hold_the_meshes_of_its_links_and_its_gripper(opening: float):
    """The fingers count as fingers alone: no part of the housing or a link is in the free pair."""
    model = MenagerieYam(geom.Transform3D.identity)
    joints = np.array([0.3, 1.0, 1.2, 0.2, -0.3, 0.4])
    model.pose(joints, opening)
    parts = GapChecks(yam_parts(geom.Transform3D.identity, ()), 0.025, 0.005).at(joints)
    for part, points in zip(model.parts, model.corners(), strict=True):
        rows = parts.fingers if part.body.endswith('_finger') else parts.rigid
        a, along = rows[:, :3], rows[:, 3:6] - rows[:, :3]
        offset = points[:, None] - a
        at = np.clip(np.sum(offset * along, axis=-1) / np.maximum(np.sum(along**2, axis=-1), 1e-12), 0.0, 1.0)
        outside = np.linalg.norm(offset - at[..., None] * along, axis=-1) - rows[:, 6]
        assert np.max(np.min(outside, axis=1)) <= 0.0, part.body


def _into_the_middle(
    kind: harness.Kind = harness.Kind.JOINTS,
    link: pair_harness.LinkFaults = CLEAN_LINK,
    at_s: tuple[float, float] = (0.0, 0.0),
    duration_s: float = 4.0,
) -> pair_harness.PairCase:
    """Each arm turns toward the other arm, into the space between them; the left arm starts at ``at_s[0]``, the right
    arm at ``at_s[1]``."""
    arms = []
    for sign, start_s in zip((-1.0, 1.0), at_s, strict=True):
        target = command.JointPosition(np.array([sign * TURN_RAD, 1.2, 1.0, 0.0, 0.0, 0.0]))
        arms.append(harness.Case(0, (harness.Step(start_s, kind, target),), harness.Faults(), duration_s=duration_s))
    return pair_harness.PairCase(0, tuple(arms), link, duration_s=duration_s)


def _gaps(case: pair_harness.PairCase, judge_model: MenagerieYamPair, guarded: bool):
    trace = pair_harness.run_pair(case, guarded)
    return trace, pair_harness.judge_pair(trace, judge_model)


def test_without_the_guard_two_arms_that_reach_into_the_middle_touch(judge_model: MenagerieYamPair):
    _, gaps = _gaps(_into_the_middle(), judge_model, guarded=False)
    assert gaps[Source.ARM].touches > 0 and gaps[Source.SENT].touches > 0


def _assert_apart(gaps: dict[Source, PairVerdict]) -> None:
    for source, verdict in gaps.items():
        assert verdict.touches == 0 and verdict.nearest.distance >= LEAST_GAP_M, (source, verdict)


@pytest.mark.parametrize(
    'link',
    [
        pair_harness.LinkFaults(),
        pair_harness.LinkFaults(delay_s=0.03),
        pair_harness.LinkFaults(drop_rate=0.5, delay_s=0.03),
    ],
    ids=['clean', 'late', 'lossy-and-late'],
)
def test_two_arms_that_reach_into_the_middle_at_once_stay_apart_and_one_goes_back(
    link: pair_harness.LinkFaults, judge_model: MenagerieYamPair
):
    trace, gaps = _gaps(_into_the_middle(link=link), judge_model, guarded=True)
    _assert_apart(gaps)
    right = trace.traces[1]
    turned = right.sent[(right.times > right.start_s) & (right.times < right.start_s + 4.0), 0]
    assert np.min(np.diff(turned)) < -1e-3  # it went back from the middle
    assert 0.25 < pair_harness.mutual_hold_s(trace.poses) < 0.4


@pytest.mark.parametrize('servo_on', [False, True], ids=['follow', 'servo'])
def test_an_arm_that_went_back_goes_on_to_its_last_pose_with_no_new_command(
    servo_on: bool, judge_model: MenagerieYamPair
):
    arms = []
    for sign, mount in zip((-1.0, 1.0), pair_harness.MOUNTS, strict=True):
        pose = mount * YamKinematics().fk(np.array([sign * 0.9, 1.2, 1.0, 0.0, 0.0, 0.0]))
        steps = (harness.Step(0.0, harness.Kind.POSE, command.CartesianPosition(pose)),)
        arms.append(harness.Case(0, steps, harness.Faults(), duration_s=6.0))
    case = pair_harness.PairCase(0, (arms[0], arms[1]), CLEAN_LINK, duration_s=6.0)
    trace = pair_harness.run_pair(case, guard=True, servo_on=servo_on)
    _assert_apart(pair_harness.judge_pair(trace, judge_model))
    right = trace.traces[1]
    turned = right.sent[(right.times > right.start_s) & (right.times < right.start_s + 6.0), 0]
    back = int(np.argmax(np.diff(turned) < -1e-3))
    assert back > 0
    assert np.max(np.diff(turned[back:])) > 1e-3  # it goes on


def _hand_sent(trace: pair_harness.PairTrace, arm: int, from_s: float, to_s: float) -> np.ndarray:
    """Where the joints sent put the hand of ``arm`` in the world frame, between two times of the case."""
    sent, mount, kin = trace.traces[arm], pair_harness.MOUNTS[arm], YamKinematics()
    span = (sent.times > sent.start_s + from_s) & (sent.times < sent.start_s + to_s)
    return np.array([(mount * kin.fk(q[:6])).translation for q in sent.sent[span]])


def _travel(hand: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(hand, axis=0), axis=1)))


@pytest.mark.parametrize('servo_on', [False, True], ids=['follow', 'servo'])
def test_a_hand_that_the_other_arm_keeps_from_a_still_target_rests_near_it(
    servo_on: bool, judge_model: MenagerieYamPair
):
    """The left arm stands in the way of the right hand, whose target stands still from 2 s."""
    joints = ([-0.9402, 1.691, 0.9511, -0.2708, -0.0202, -0.5269], [0.6838, 1.1482, 0.8627, -0.7467, -0.3307, 0.2465])
    targets = (
        geom.Transform3D(np.array([0.5156, -0.0371, 0.4064]), geom.Rotation.from_quat([0.3644, 0.7681, 0.5254, 0.035])),
        geom.Transform3D(np.array([0.493, -0.0822, 0.4097]), geom.Rotation.from_quat([0.0142, 0.4839, 0.8257, 0.2896])),
    )
    duration_s = 8.0
    arms = []
    for start, target in zip(joints, targets, strict=True):
        steps = (
            harness.Step(0.0, harness.Kind.JOINTS, command.JointPosition(np.array(start))),
            harness.Step(2.0, harness.Kind.POSE, command.CartesianPosition(target)),
        )
        arms.append(harness.Case(0, steps, harness.Faults(), duration_s=duration_s))
    case = pair_harness.PairCase(0, (arms[0], arms[1]), CLEAN_LINK, duration_s=duration_s)
    trace = pair_harness.run_pair(case, guard=True, servo_on=servo_on)
    _assert_apart(pair_harness.judge_pair(trace, judge_model))
    hand = _hand_sent(trace, 1, 5.0, duration_s)
    assert _travel(hand) < 0.005
    assert np.linalg.norm(hand[-1] - targets[1].translation) < 0.045


@pytest.mark.parametrize(
    ('joints', 'at_s'),
    [
        (([-1.08, 1.71, 0.82, 0.54, 0.52, -0.93], [0.79, 1.93, 1.02, 0.55, -0.35, -0.26]), (0.31, 0.33)),
        (([-0.96, 1.93, 1.17, 0.58, 0.56, -0.62], [1.25, 1.71, 1.25, -0.45, -0.36, -0.57]), (0.51, 0.08)),
    ],
    ids=['right-slides', 'left-slides'],
)
def test_two_arms_on_the_servo_that_keep_each_other_from_still_targets_both_rest(
    joints: tuple[list[float], list[float]], at_s: tuple[float, float], judge_model: MenagerieYamPair
):
    duration_s, kin = 9.0, YamKinematics()
    targets = [mount * kin.fk(np.array(q)) for mount, q in zip(pair_harness.MOUNTS, joints, strict=True)]
    arms = []
    for target, start_s in zip(targets, at_s, strict=True):
        steps = (harness.Step(start_s, harness.Kind.POSE, command.CartesianPosition(target)),)
        arms.append(harness.Case(0, steps, harness.Faults(), duration_s=duration_s))
    case = pair_harness.PairCase(0, (arms[0], arms[1]), CLEAN_LINK, duration_s=duration_s)
    trace = pair_harness.run_pair(case, guard=True, servo_on=True)
    _assert_apart(pair_harness.judge_pair(trace, judge_model))
    for arm, target in enumerate(targets):
        hand = _hand_sent(trace, arm, 5.5, duration_s)
        assert np.linalg.norm(hand[-1] - target.translation) > 0.02  # the other arm keeps it from its target
        assert _travel(hand) < 0.005


def test_with_no_box_two_arms_that_reach_into_the_middle_stay_apart(judge_model: MenagerieYamPair):
    trace = pair_harness.run_pair(_into_the_middle(), guard=True, clear_boxes=True)
    _assert_apart(pair_harness.judge_pair(trace, judge_model))
    for arm in trace.traces:
        assert arm.arm_meta is not None
        assert roboarm_keys.WORKSPACE_BOUNDS not in arm.arm_meta


@pytest.mark.parametrize('box', [True, False], ids=['box', 'no-box'])
def test_an_arm_counts_the_command_that_the_other_arm_holds_once(box: bool):
    """The right arm stands in the middle when the left arm reaches into it."""
    trace = pair_harness.run_pair(_into_the_middle(at_s=(1.5, 0.0)), guard=box, shared=True)
    left, right = trace.other_arm_bindings
    assert (left[-1], right[-1]) == (1, 0)
    for arm in trace.traces:
        assert arm.arm_meta is not None
        assert (arm.arm_meta[roboarm_keys.ARM_GAP], arm.arm_meta[roboarm_keys.HAND_GAP]) == (0.025, 0.005)


@pytest.mark.parametrize('box', [True, False], ids=['box', 'no-box'])
def test_an_arm_with_no_shared_space_sends_no_count_of_the_other_arm(box: bool):
    trace = pair_harness.run_pair(_into_the_middle(duration_s=1.0), guard=box, shared=False)
    assert trace.other_arm_bindings == ([], [])
    for arm in trace.traces:
        assert arm.arm_meta is not None
        assert (arm.arm_meta[roboarm_keys.ARM_GAP], arm.arm_meta[roboarm_keys.HAND_GAP]) == (None, None)


@pytest.mark.parametrize('at_s', [(0.0, 0.0), (0.5, 0.0)], ids=['at-once', 'right-first'])
def test_two_blocking_moves_into_the_same_space_each_get_an_answer_and_stay_apart(
    at_s: tuple[float, float], judge_model: MenagerieYamPair
):
    case = _into_the_middle(harness.Kind.BLOCKING, at_s=at_s, duration_s=20.0)
    trace, gaps = _gaps(case, judge_model, guarded=True)
    _assert_apart(gaps)
    answers = [answer for arm in trace.traces for answer in arm.answers]
    assert len(answers) == 2
    assert MoveStatus.BOUNDED in answers and set(answers) <= {MoveStatus.ARRIVED, MoveStatus.BOUNDED}


@pytest.mark.parametrize('pushes_at_s', [5.8, 6.2])
def test_a_blocking_move_that_ends_on_the_way_back_answers_once_the_arm_stays(
    pushes_at_s: float, judge_model: MenagerieYamPair
):
    """The left arm stands in the way of the right arm, and pushes on just before the timeout of the right arm."""

    def reach(sign: float, turn_rad: float) -> command.JointPosition:
        return command.JointPosition(np.array([sign * turn_rad, 1.2, 1.0, 0.0, 0.0, 0.0]))

    duration_s = 9.0
    left = (
        harness.Step(0.0, harness.Kind.JOINTS, reach(-1.0, 0.9)),
        harness.Step(pushes_at_s, harness.Kind.JOINTS, reach(-1.0, 1.5)),
    )
    right = (harness.Step(0.5, harness.Kind.BLOCKING, reach(1.0, TURN_RAD)),)
    arms = tuple(harness.Case(0, steps, harness.Faults(), duration_s=duration_s) for steps in (left, right))
    case = pair_harness.PairCase(0, (arms[0], arms[1]), CLEAN_LINK, duration_s=duration_s)
    trace = pair_harness.run_pair(case, guard=True, blocked_timeout_s=0.0)
    _assert_apart(pair_harness.judge_pair(trace, judge_model))
    arm, (answered_at,) = trace.traces[1], trace.answered_at[1]
    assert arm.answers == [MoveStatus.BOUNDED]
    before = (arm.times > arm.start_s) & (arm.times < answered_at)
    assert np.min(np.diff(arm.sent[before, 0])) < -1e-3  # the arm was on its way back
    after = (arm.times >= answered_at) & (arm.times < arm.start_s + duration_s)
    assert np.count_nonzero(after) > 50
    assert np.max(np.ptp(arm.sent[after, :6], axis=0)) == 0.0
    assert np.max(np.ptp(arm.where[after, :6], axis=0)) < MOVE_SETTLE.still_position_rad


def test_a_step_that_the_other_arm_turns_keeps_the_motion_limits_of_each_joint():
    """The wrist is slower than the other joints, and a slide along the other arm turns it."""
    speed, accel = np.array([np.pi] * 3 + [0.3] * 3), 12.0
    motion = dataclasses.replace(DEFAULT_MOTION, speed=speed, accel=np.full(6, accel))
    trace = pair_harness.run_pair(_into_the_middle(), guard=True, clear_boxes=True, motion=motion)
    for arm in trace.traces:
        in_case = (arm.times > arm.start_s) & (arm.times < arm.start_s + 4.0)
        dt = np.diff(arm.times[in_case])[:, None]
        speeds = np.diff(arm.sent[in_case, :6], axis=0) / dt
        assert np.max(np.abs(speeds[:, 3:])) > 0.01  # the other arm turned the wrist
        assert np.all(np.abs(speeds) <= speed + 1e-9)
        # A joint may stop at once, but it gains speed only within the acceleration limit
        same_way = np.sign(speeds[1:]) == np.sign(speeds[:-1])
        gained = np.abs(speeds[1:]) - np.where(same_way, np.abs(speeds[:-1]), 0.0)
        assert np.all(gained <= accel * dt[1:] + 1e-9)


def test_a_blocking_move_that_the_other_arm_turns_stays_in_the_joint_range(monkeypatch: pytest.MonkeyPatch):
    """The range of joint 4 ends beside the straight wrist of the move, and there is no box."""
    limits = harness.CHAIN_LIMITS.copy()
    limits[3] = [-0.16, 0.16]
    monkeypatch.setattr(harness, 'CHAIN_LIMITS', limits)
    case = _into_the_middle(harness.Kind.BLOCKING, duration_s=9.0)
    trace = pair_harness.run_pair(case, guard=True, clear_boxes=True)
    for arm in trace.traces:
        assert np.max(np.abs(arm.sent[:, 3])) <= 0.01 + 1e-9


def test_a_blocking_move_beside_a_silent_arm_answers_a_device_fault_and_does_not_move():
    """The process of the right arm stops before the left arm asks for a blocking move."""
    link = pair_harness.LinkFaults(stop_at_s=0.2, stopped_arm=1)
    case = _into_the_middle(harness.Kind.BLOCKING, link=link, at_s=(0.5, 60.0), duration_s=40.0)
    left = pair_harness.run_pair(case, guard=True).traces[0]
    assert [type(answer) for answer in left.answers] == [DeviceFault]
    in_case = (left.times > left.start_s) & (left.times < left.start_s + case.duration_s)
    assert np.max(np.ptp(left.sent[in_case, :6], axis=0)) < 0.01


def test_a_blocking_move_that_the_end_of_the_case_cuts_short_still_has_its_answer():
    """The case ends before either move arrives; the drivers stop and answer each move while the arms park."""
    trace = pair_harness.run_pair(_into_the_middle(harness.Kind.BLOCKING, duration_s=0.3), guard=True)
    assert [len(t.answers) for t in trace.traces] == [1, 1]


def test_an_arm_holds_still_once_the_process_of_the_other_arm_stops(judge_model: MenagerieYamPair):
    """The right arm moves first and its process stops on the way; then the left arm reaches into the middle."""
    link = pair_harness.LinkFaults(stop_at_s=0.4, stopped_arm=1)
    trace, gaps = _gaps(_into_the_middle(link=link, at_s=(1.0, 0.0)), judge_model, guarded=True)
    _assert_apart(gaps)
    left, right = trace.traces
    assert right.sent[-1, 0] > 0.05  # the right arm stopped on its way
    in_case = (left.times > left.start_s + 1.0) & (left.times < left.start_s + 4.0)
    assert np.max(np.ptp(left.sent[in_case, :6], axis=0)) == 0.0
    assert np.max(np.abs(left.sent[-1, :6])) < 0.1  # the stop of the driver still parks it


def test_an_arm_holds_still_while_the_chain_of_the_other_arm_is_lost(judge_model: MenagerieYamPair):
    """The motors of the right arm lose their torque on its way, so its joints are not known."""
    case = _into_the_middle(at_s=(1.0, 0.0))
    lost = dataclasses.replace(case.arms[1], faults=harness.Faults(stop_at_s=0.4))
    trace = pair_harness.run_pair(dataclasses.replace(case, arms=(case.arms[0], lost)), guard=True)
    left = trace.traces[0]
    in_case = (left.times > left.start_s + 1.0) & (left.times < left.start_s + 4.0)
    assert np.max(np.ptp(left.sent[in_case, :6], axis=0)) == 0.0


def test_a_case_of_two_arms_frees_both_drivers_when_it_returns(added_yam_drivers):
    pair_harness.run_pair(_into_the_middle(duration_s=1.0), guard=True)
    assert added_yam_drivers() == 0


@pytest.mark.parametrize('seed', range(CASES))
def test_with_the_guard_no_random_case_of_two_arms_touches(seed: int, judge_model: MenagerieYamPair):
    trace = pair_harness.run_pair(pair_harness.random_pair_case(seed), guard=True)
    _assert_apart(pair_harness.judge_pair(trace, judge_model))


def test_an_arm_that_the_other_arm_does_not_hold_sends_the_same_joints_as_with_the_guard_off():
    """The guard changes a step only where the other arm is near: here each arm stays on its own side."""
    arms = []
    for sign in (1.0, -1.0):
        steps = (
            harness.Step(
                0.0, harness.Kind.JOINTS, command.JointPosition(np.array([sign * 0.6, 1.4, 1.2, 0.2, 0.3, 0.1]))
            ),
            harness.Step(
                1.0, harness.Kind.JOINTS, command.JointPosition(np.array([sign * 0.2, 1.1, 1.3, 0.0, 0.1, 0.4]))
            ),
        )
        arms.append(harness.Case(0, steps, harness.Faults(), duration_s=2.0))
    case = pair_harness.PairCase(0, (arms[0], arms[1]), CLEAN_LINK, duration_s=2.0)
    off, on = (pair_harness.run_pair(case, guard=False, shared=shared) for shared in (False, True))
    assert not any(off.poses)
    assert all(on.poses)
    for without, with_guard in zip(off.traces, on.traces, strict=True):
        paths = []
        for trace in (without, with_guard):
            sent = trace.sent[(trace.times >= trace.start_s - 0.05) & (trace.times < trace.start_s + 2.0)]
            # A command can reach the driver one tick later, so the runs compare the joints without the rests
            paths.append(sent[1:][np.any(np.diff(sent, axis=0) != 0.0, axis=1)])
        assert len(paths[0]) > 30
        np.testing.assert_array_equal(*paths)
