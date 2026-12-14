"""The arm-to-arm guard through both YAM drivers: two arms that reach into the same space, over a link between them
that loses, delays or stops messages, judged by two Menagerie YAM models. The guard needs ``shared_kinematics``; the
``yam-harness`` CI job installs it.

``YAM_PAIR_CASES`` sets the count of random cases of two arms (default 2); the CI job of the YAM driver runs more.
"""

import os

import numpy as np
import pytest

from pimm.tests.testing import MockClock
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.tests import yam_harness as harness
from positronic.drivers.roboarm.tests import yam_pair_harness as pair_harness
from positronic.drivers.roboarm.tests.menagerie_judge import MenagerieYamPair, Source
from positronic.drivers.roboarm.yam import guard
from positronic.drivers.roboarm.yam.arm_to_arm import ArmToArm, ProposalOutcome
from positronic.drivers.utils import MoveAbandoned, MoveStatus

pytest.importorskip('shared_kinematics')

CASES = int(os.environ.get('YAM_PAIR_CASES', '2'))
# The least gap between the two arms where they are, under the faults of a case
LEAST_GAP_M = 0.01
TURN_RAD = 1.2  # joint 1 of each arm turns this far toward the other arm
CLEAN_LINK = pair_harness.LinkFaults()


def test_the_link_loses_only_a_message_that_a_newer_message_replaces():
    """A pimm port keeps the newest message, so the last message of an arm comes, as a final claim does."""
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


@pytest.mark.filterwarnings('error')
def test_the_pair_judge_builds_with_no_warning():
    MenagerieYamPair(pair_harness.MOUNTS)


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
    if guarded:
        assert not pair_harness.overlapping_claims(trace)
    return trace, pair_harness.judge_pair(trace, judge_model)


def test_without_the_guard_two_arms_that_reach_into_the_middle_touch(judge_model):
    _, gaps = _gaps(_into_the_middle(), judge_model, guarded=False)
    assert gaps[Source.ARM].touches > 0 and gaps[Source.SENT].touches > 0


@pytest.mark.parametrize(
    'link',
    [
        pair_harness.LinkFaults(),
        pair_harness.LinkFaults(drop_rate=0.5),
        pair_harness.LinkFaults(delay_s=0.1),
        pair_harness.LinkFaults(drop_rate=0.5, delay_s=0.1),
    ],
    ids=['clean', 'lossy', 'late', 'lossy-and-late'],
)
def test_two_arms_that_reach_into_the_middle_at_once_stay_apart_and_the_first_arrives(link, judge_model):
    trace, gaps = _gaps(_into_the_middle(link=link), judge_model, guarded=True)
    for source in Source:
        verdict = gaps[source]
        assert verdict.touches == 0 and verdict.nearest.distance >= LEAST_GAP_M, verdict
    # Where both proposals are open at once, the left arm keeps its own. The right arm arrives only where the left arm
    # granted a new proposal of the right arm before it proposed: a late link can bring it first
    left, claims = trace.traces[0], trace.claims[0]
    before = [claim.granted for t, claim in claims if t < left.start_s]
    proposed = min(t for t, claim in claims if t >= left.start_s and claim.proposal is not None)
    granted = {claim.granted for t, claim in claims if left.start_s <= t <= proposed} - {None, *before[-1:]}
    first = 1 if granted else 0
    reached = np.abs(trace.traces[first].sent[:, 0] - (-TURN_RAD, TURN_RAD)[first]) < 1e-6
    assert np.any(reached), (first, granted)


def test_with_no_box_from_set_bounds_two_arms_that_reach_into_the_middle_stay_apart(judge_model):
    trace = pair_harness.run_pair(_into_the_middle(), guard=True, clear_boxes=True)
    assert not pair_harness.overlapping_claims(trace)
    gaps = pair_harness.judge_pair(trace, judge_model)
    for source in Source:
        assert gaps[source].touches == 0 and gaps[source].nearest.distance >= LEAST_GAP_M, gaps[source]
    for arm in trace.traces:
        assert arm.arm_meta is not None
        assert roboarm_keys.WORKSPACE_BOUNDS not in arm.arm_meta


# The left arm turns its wrist into its forearm from the start pose; only the self pairs stop it
FOLD = command.JointPosition(np.array([0.0, 1.047, 1.047, 0.0, 1.57, 0.0]))


@pytest.mark.parametrize('guarded', [False, True])
def test_with_no_box_from_set_bounds_the_self_pairs_stop_a_wrist_that_turns_into_its_arm(guarded):
    left = harness.Case(0, (harness.Step(0.0, harness.Kind.JOINTS, FOLD),), harness.Faults(), duration_s=3.0)
    right = harness.Case(0, (), harness.Faults(), duration_s=3.0)
    case = pair_harness.PairCase(0, (left, right), CLEAN_LINK, duration_s=3.0)
    trace = pair_harness.run_pair(case, guard=guarded, clear_boxes=guarded)
    wrist = trace.traces[0].sent[:, 4]
    if guarded:
        assert np.max(wrist) < FOLD.positions[4] - 0.2
    else:
        assert np.max(wrist) == pytest.approx(FOLD.positions[4])


@pytest.mark.parametrize(
    ('at_s', 'answers'),
    [
        ((0.0, 0.0), ([MoveStatus.ARRIVED], [MoveStatus.BOUNDED])),
        ((0.5, 0.0), ([MoveStatus.BOUNDED], [MoveStatus.ARRIVED])),
        ((0.0, 0.5), ([MoveStatus.ARRIVED], [MoveStatus.BOUNDED])),
    ],
    ids=['at-once', 'right-first', 'left-first'],
)
def test_of_two_blocking_moves_into_the_middle_the_first_arrives_and_the_other_answers_bounded(
    at_s, answers, judge_model
):
    """At once, the left arm wins the tie. The claim of the first arm cuts the move of the other arm."""
    trace, gaps = _gaps(_into_the_middle(harness.Kind.BLOCKING, at_s=at_s), judge_model, guarded=True)
    assert gaps[Source.ARM].touches == 0 and gaps[Source.ARM].nearest.distance >= LEAST_GAP_M
    assert (trace.traces[0].answers, trace.traces[1].answers) == answers


def test_a_blocking_move_that_gets_no_grant_answers_a_device_fault():
    """The process of the right arm stops before the left arm asks for a blocking move, so no grant comes."""
    link = pair_harness.LinkFaults(stop_at_s=0.2, stopped_arm=1)
    case = _into_the_middle(harness.Kind.BLOCKING, link=link, at_s=(0.5, 60.0), duration_s=8.0)
    trace = pair_harness.run_pair(case, guard=True)
    assert [type(answer) for answer in trace.traces[0].answers] == [DeviceFault]


def test_a_blocking_move_that_the_end_of_the_case_cuts_short_still_has_its_answer():
    """The case ends before either move arrives; the drivers stop and answer each move while the arms park."""
    trace = pair_harness.run_pair(_into_the_middle(harness.Kind.BLOCKING, duration_s=0.3), guard=True)
    assert [len(t.answers) for t in trace.traces] == [1, 1]


def test_an_arm_stays_out_of_the_claim_of_an_arm_whose_process_stopped(judge_model):
    """The right arm moves first and its process stops on the way; then the left arm reaches into the middle."""
    link = pair_harness.LinkFaults(stop_at_s=0.4, stopped_arm=1)
    trace, gaps = _gaps(_into_the_middle(link=link, at_s=(1.0, 0.0)), judge_model, guarded=True)
    assert gaps[Source.ARM].touches == 0 and gaps[Source.ARM].nearest.distance >= LEAST_GAP_M
    assert trace.traces[1].sent[-1, 0] > 0.05  # the right arm stopped on its way


def test_a_case_of_two_arms_frees_both_drivers_when_it_returns(added_yam_drivers):
    pair_harness.run_pair(_into_the_middle(duration_s=1.0), guard=True)
    assert added_yam_drivers() == 0


@pytest.mark.parametrize('seed', range(CASES))
def test_with_the_guard_no_random_case_of_two_arms_touches(seed, judge_model):
    trace = pair_harness.run_pair(pair_harness.random_pair_case(seed), guard=True)
    assert not pair_harness.overlapping_claims(trace)
    gaps = pair_harness.judge_pair(trace, judge_model)
    for source in Source:
        verdict = gaps[source]
        assert verdict.touches == 0 and verdict.nearest.distance >= LEAST_GAP_M, (source, verdict)


class _TakesWithoutGrant(ArmToArm):
    """An arm that takes each of its proposals at once, with no grant."""

    def propose(self, capsules: np.ndarray) -> ProposalOutcome:
        if super().propose(capsules) is ProposalOutcome.REFUSED:
            return ProposalOutcome.REFUSED
        self.capsules, self.proposal = capsules, None
        return ProposalOutcome.TAKEN


def test_arms_that_take_space_with_no_grant_claim_the_same_space(monkeypatch):
    """Both arms propose the middle before they hear each other, and both take it."""
    monkeypatch.setattr(guard, 'ArmToArm', _TakesWithoutGrant)
    case = _into_the_middle(link=pair_harness.LinkFaults(delay_s=0.1))
    assert pair_harness.overlapping_claims(pair_harness.run_pair(case, guard=True))
