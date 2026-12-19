"""The claims of two arms never overlap: proposals at once, lost, late and reordered messages, a stop, a restart.

``ARM_TO_ARM_SEEDS`` sets the count of random runs of two arms (default 5); the nightly YAM harness job runs 40.
"""

import dataclasses
import os
from dataclasses import dataclass, field

import numpy as np
import pytest

from positronic.drivers.roboarm.yam.arm_to_arm import (
    ArmToArm,
    Claim,
    Grant,
    ProposalOutcome,
    lies_inside,
    overlap,
    touching,
)

RADIUS = 0.05
SEEDS = int(os.environ.get('ARM_TO_ARM_SEEDS', '5'))


def capsule(a, b=None, radius: float = RADIUS) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = a if b is None else np.asarray(b, dtype=np.float64)
    return np.concatenate([a, b, [radius]])[None, :]


def _sampled_distance(first: np.ndarray, second: np.ndarray) -> float:
    s = np.linspace(0.0, 1.0, 201)[:, None]
    p = first[:3] + s * (first[3:6] - first[:3])
    q = second[:3] + s * (second[3:6] - second[:3])
    return float(np.min(np.linalg.norm(p[:, None, :] - q[None, :, :], axis=2)))


@pytest.mark.parametrize('scale', [1.0, 1e-3, 1e-4], ids=['1 m', '1 mm', '0.1 mm'])
def test_two_capsules_overlap_where_their_radii_reach_over_the_least_distance_of_their_segments(scale):
    rng = np.random.default_rng(0)
    rows = scale * rng.uniform(-1.0, 1.0, (300, 12))
    rows[::7, 3:6] = rows[::7, :3]  # a point
    rows[::11, 9:12] = rows[::11, 6:9]
    rows[::13, 9:12] = rows[::13, 6:9] + 2.0 * (rows[::13, 3:6] - rows[::13, :3])  # parallel
    for row in rows:
        sampled = _sampled_distance(row[:6], row[6:])  # at most 0.02 * scale above the least distance
        touch = sampled / 2 + 1e-9 * scale
        assert overlap(capsule(row[:3], row[3:6], sampled / 2), capsule(row[6:9], row[9:12], touch)), row
        if sampled > 0.05 * scale:
            reach = sampled / 2 - 0.025 * scale
            assert not overlap(capsule(row[:3], row[3:6], reach), capsule(row[6:9], row[9:12], reach)), row


def test_two_short_capsules_that_cross_overlap():
    short = capsule([0.0, 0.0, 0.0], [0.0005, 0.0, 0.0], 0.0001)
    assert overlap(short, capsule([0.00025, -0.00025, 0.0], [0.00025, 0.00025, 0.0], 0.0001))


def test_overlap_is_a_touch_of_two_capsules():
    rod = capsule([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert overlap(rod, capsule([0.5, 0.09, 0.0]))
    assert not overlap(rod, capsule([0.5, 0.11, 0.0]))
    assert not overlap(capsule([0.5, 0.11, 0.0]), np.concatenate([capsule([5.0, 0.0, 0.0]), rod]))
    assert overlap(capsule([1.09, 0.0, 0.0]), rod) and not overlap(capsule([1.11, 0.0, 0.0]), rod)
    assert not overlap(rod, np.zeros((0, 7)))


@pytest.mark.parametrize('scale', [1.0, 1e-3, 1e-6], ids=['1 m', '1 mm', '1 um'])
def test_a_capsule_lies_inside_itself(scale):
    rng = np.random.default_rng(1)
    for _ in range(200):
        own = capsule(*(scale * rng.uniform(-1.0, 1.0, (2, 3))))
        assert lies_inside(own, own), own


def test_a_capsule_lies_inside_a_capsule_that_holds_both_its_ends():
    rod = capsule([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], radius=0.1)
    assert lies_inside(capsule([0.2, 0.0, 0.0], [0.8, 0.04, 0.0]), rod)
    assert not lies_inside(capsule([0.2, 0.0, 0.0], [0.8, 0.06, 0.0]), rod)
    assert not lies_inside(capsule([0.2, 0.0, 0.0], [1.2, 0.0, 0.0]), rod)
    two = np.concatenate([rod, capsule([1.0, 0.0, 0.0], [1.0, 1.0, 0.0], radius=0.1)])
    assert lies_inside(np.concatenate([capsule([0.5, 0.0, 0.0]), capsule([1.0, 0.5, 0.0])]), two)


@pytest.mark.parametrize('scale', [1.0, 1e-3, 1e3], ids=['1 m', '1 mm', '1 km'])
def test_a_point_on_the_axis_of_a_slanted_capsule_of_the_same_radius_lies_inside_it(scale):
    rng = np.random.default_rng(2)
    for _ in range(200):
        a, b = scale * rng.uniform(-1.0, 1.0, (2, 3))
        on_axis = a + rng.uniform(0.0, 1.0) * (b - a)
        assert lies_inside(capsule(on_axis, radius=0.05 * scale), capsule(a, b, radius=0.05 * scale)), (a, b)
    assert lies_inside(capsule([0.1, 0.1, 0.1]), capsule([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))


@pytest.mark.parametrize('scale', [1.0, 1e-3, 1e3], ids=['1 m', '1 mm', '1 km'])
def test_a_point_a_micron_off_the_axis_of_a_capsule_of_the_same_radius_lies_outside_it(scale):
    rng = np.random.default_rng(3)
    for _ in range(200):
        a, b = scale * rng.uniform(-1.0, 1.0, (2, 3))
        normal = np.cross(b - a, rng.normal(size=3))
        off_axis = a + rng.uniform(0.0, 1.0) * (b - a) + 1e-6 * scale * normal / np.linalg.norm(normal)
        assert not lies_inside(capsule(off_axis, radius=0.05 * scale), capsule(a, b, radius=0.05 * scale)), (a, b)


def _capsule_set(rng: np.random.Generator, count: int, scale: float) -> np.ndarray:
    """Capsules of mixed lengths and radii, packed close so that some touch and some do not."""
    a = scale * rng.uniform(-0.3, 0.3, (count, 3))
    b = a + scale * rng.uniform(-0.15, 0.15, (count, 3))
    b[::5] = a[::5]  # a point
    return np.column_stack([a, b, scale * rng.uniform(0.005, 0.05, count)])


@pytest.mark.parametrize('scale', [1.0, 1e-3, 1e3], ids=['1 m', '1 mm', '1 km'])
def test_a_capsule_of_a_set_touches_the_other_set_where_it_overlaps_one_of_its_capsules(scale: float):
    rng = np.random.default_rng(4)
    for _ in range(10):
        first, second = _capsule_set(rng, 40, scale), _capsule_set(rng, 30, scale) + scale * np.array([0.3] * 6 + [0.0])
        each = [any(overlap(one[None], other[None]) for other in second) for one in first]
        assert 0 < sum(each) < len(first)
        np.testing.assert_array_equal(touching(first, second), each)


@pytest.mark.parametrize('scale', [1.0, 1e-3, 1e3], ids=['1 m', '1 mm', '1 km'])
def test_a_set_of_capsules_lies_inside_another_set_where_each_capsule_lies_inside_one_of_it(scale: float):
    rng = np.random.default_rng(5)
    inside = 0
    for _ in range(40):
        outer = _capsule_set(rng, 60, scale)
        # Capsules about the axes of some outer capsules: some lie inside one, and some stick out
        along = outer[rng.integers(len(outer), size=2)]
        ends = [along[:, :3] + rng.uniform(0.0, 1.0, (2, 1)) * (along[:, 3:6] - along[:, :3]) for _ in range(2)]
        inner = np.column_stack([*ends, scale * np.full(2, 0.003)])
        inner[:, :6] += scale * rng.normal(0.0, 0.005, (2, 6))
        assert lies_inside(outer, outer) and lies_inside(outer[::-3], outer)
        each = all(any(lies_inside(one[None], other[None]) for other in outer) for one in inner)
        assert lies_inside(inner, outer) == each
        inside += each
    assert 0 < inside < 40


def _pair(left_at=(-1.0, 0.0, 0.0), right_at=(1.0, 0.0, 0.0)) -> tuple[ArmToArm, ArmToArm]:
    left = ArmToArm(capsule(left_at), run=1, wins_ties=True)
    right = ArmToArm(capsule(right_at), run=1, wins_ties=False)
    right.receive(left.message())
    left.receive(right.message())
    return left, right


def _exchange(*arms: ArmToArm, rounds: int = 3) -> None:
    first, second = arms
    for _ in range(rounds):
        second.receive(first.message())
        first.receive(second.message())


def test_a_granted_proposal_becomes_the_claim():
    left, right = _pair()
    move = capsule([-1.0, 0.0, 0.0], [-0.5, 0.0, 0.0])
    assert left.propose(move) is ProposalOutcome.OPENED
    assert not np.array_equal(left.capsules, move)
    _exchange(left, right)
    assert np.array_equal(left.capsules, move) and left.proposal is None


def test_with_proposals_at_once_into_the_same_space_only_the_arm_that_wins_ties_commits():
    left, right = _pair()
    assert left.propose(capsule([-1.0, 0.0, 0.0], [0.1, 0.0, 0.0])) is ProposalOutcome.OPENED
    assert right.propose(capsule([1.0, 0.0, 0.0], [-0.1, 0.0, 0.0])) is ProposalOutcome.OPENED
    to_right, to_left = left.message(), right.message()  # both messages cross
    right.receive(to_right)
    left.receive(to_left)
    assert right.proposal is None  # right drops its own and grants
    _exchange(left, right)
    assert left.capsules[0, 3] == pytest.approx(0.1)
    assert not overlap(left.capsules, right.capsules)
    assert right.propose(capsule([1.0, 0.0, 0.0], [-0.1, 0.0, 0.0])) is ProposalOutcome.REFUSED  # left holds it


def test_a_lost_grant_commits_nothing_until_the_next_message_comes():
    left, right = _pair()
    assert left.propose(capsule([-1.0, 0.0, 0.0], [-0.5, 0.0, 0.0])) is ProposalOutcome.OPENED
    right.receive(left.message())
    right.message()  # the grant is lost
    assert left.proposal is not None
    left.receive(right.message())
    assert left.proposal is None


def test_a_late_grant_of_a_dropped_proposal_commits_nothing():
    left, right = _pair()
    assert right.propose(capsule([1.0, 0.0, 0.0], [0.2, 0.0, 0.0])) is ProposalOutcome.OPENED
    left.receive(right.message())  # left grants it
    late = left.message()
    right.finish()  # right drops its proposal before the grant comes
    right.receive(late)
    assert right.proposal is None and np.array_equal(right.capsules, capsule([1.0, 0.0, 0.0]))


def test_an_older_grant_after_the_commit_changes_nothing():
    left, right = _pair()
    assert right.propose(capsule([1.0, 0.0, 0.0], [-0.1, 0.0, 0.0])) is ProposalOutcome.OPENED
    left.receive(right.message())  # left grants it
    late = left.message()
    assert left.propose(capsule([-1.0, 0.0, 0.0], [-0.5, 0.0, 0.0])) is ProposalOutcome.OPENED
    right.receive(left.message())
    assert right.proposal is None and np.array_equal(right.capsules, capsule([1.0, 0.0, 0.0], [-0.1, 0.0, 0.0]))
    # right committed with the newer message; the late one is older and does not count
    right.receive(late)
    assert right.proposal is None


def test_a_reordered_older_message_does_not_release_a_granted_proposal():
    left, right = _pair()
    old = right.message()
    assert right.propose(capsule([1.0, 0.0, 0.0], [0.0, 0.0, 0.0])) is ProposalOutcome.OPENED
    left.receive(right.message())
    left.receive(old)  # it shows no proposal, but it is older
    assert left.propose(capsule([-1.0, 0.0, 0.0], [-0.02, 0.0, 0.0])) is ProposalOutcome.REFUSED


def test_while_the_other_arm_is_stopped_nothing_commits_and_nothing_enters_its_space():
    left, right = _pair()
    assert right.propose(capsule([1.0, 0.0, 0.0], [0.2, 0.0, 0.0])) is ProposalOutcome.OPENED
    left.receive(right.message())  # left grants; right stops before it hears
    assert left.propose(capsule([-1.0, 0.0, 0.0], [0.3, 0.0, 0.0])) is ProposalOutcome.REFUSED
    assert left.propose(capsule([-1.0, 0.0, 0.0], [-0.5, 0.0, 0.0])) is ProposalOutcome.OPENED
    for _ in range(10):
        left.receive(None)
    assert left.proposal is not None and np.array_equal(left.capsules, capsule([-1.0, 0.0, 0.0]))


def test_a_proposal_into_space_that_an_earlier_run_granted_is_not_granted():
    left, right = _pair()
    into = capsule([1.0, 0.0, 0.0], [0.2, 0.0, 0.0])
    assert right.propose(into) is ProposalOutcome.OPENED
    left.receive(right.message())
    grant = left.message()  # the left arm restarts before right hears; the grant is still on its way
    restarted = ArmToArm(capsule([-1.0, 0.0, 0.0]), run=2, wins_ties=True)
    right.receive(grant)
    assert np.array_equal(right.capsules, into)
    # it does not know of the grant
    assert restarted.propose(capsule([-1.0, 0.0, 0.0], [0.3, 0.0, 0.0])) is ProposalOutcome.OPENED
    right.receive(restarted.message())
    restarted.receive(right.message())
    assert restarted.proposal is None and np.array_equal(restarted.capsules, capsule([-1.0, 0.0, 0.0]))


def test_after_a_final_claim_a_clear_proposal_commits_without_a_grant():
    left, right = _pair()
    right.finish()
    left.receive(right.message())
    assert left.propose(capsule([-1.0, 0.0, 0.0], [0.96, 0.0, 0.0])) is ProposalOutcome.REFUSED  # right holds it
    move = capsule([-1.0, 0.0, 0.0], [0.5, 0.0, 0.0])
    assert left.propose(move) is ProposalOutcome.TAKEN
    assert np.array_equal(left.capsules, move) and left.proposal is None


def test_final_claims_from_before_a_restart_of_both_arms_let_nothing_in_without_a_grant():
    """A port keeps its last message, so each restarted arm can first read the final claim of the old run."""
    left, right = _pair()
    left.finish()
    right.finish()
    stale_left, stale_right = left.message(), right.message()
    left = ArmToArm(capsule([-1.0, 0.0, 0.0]), run=2, wins_ties=True)
    right = ArmToArm(capsule([1.0, 0.0, 0.0]), run=2, wins_ties=False)
    left.receive(stale_right)
    right.receive(stale_left)
    assert left.propose(capsule([-1.0, 0.0, 0.0], [0.1, 0.0, 0.0])) is ProposalOutcome.OPENED
    assert right.propose(capsule([1.0, 0.0, 0.0], [-0.1, 0.0, 0.0])) is ProposalOutcome.OPENED
    _exchange(left, right)
    assert not overlap(left.capsules, right.capsules)


@dataclass
class _Arm:
    """An arm on a line: it moves only inside its claim, and it proposes random moves."""

    guard: ArmToArm
    at: np.ndarray
    rng: np.random.Generator
    stopped: bool = False
    sent_at: int = -100
    inbox: list[tuple[int, Claim]] = field(default_factory=list)

    def act(self, other: '_Arm') -> None:
        guard = self.guard
        if guard.proposal is None and self.rng.random() < 0.3:
            toward = other.at if self.rng.random() < 0.3 else self.at  # at times right at the other arm
            guard.propose(capsule(self.at, toward + self.rng.normal(0.0, 0.4, 3) * [1.0, 0.2, 0.2]))
        elif guard.proposal is None and self.rng.random() < 0.5:
            moved = self.at + self.rng.uniform(0.0, 1.0) * (guard.capsules[-1, 3:6] - self.at)
            if guard.holds(capsule(self.at, moved)):
                self.at = moved
        elif guard.proposal is None and self.rng.random() < 0.3:
            guard.shrink(capsule(self.at))

    def restart(self) -> None:
        """Start again where the arm is, as a new run that knows nothing."""
        self.guard = type(self.guard)(capsule(self.at), run=self.guard.run + 1, wins_ties=self.guard.wins_ties)


def _run_two_arms(seed: int, arm_type: type[ArmToArm] = ArmToArm) -> None:
    """Random moves of two arms over a link that loses, delays and reorders messages; an arm may restart or stop."""
    rng = np.random.default_rng(seed)
    arms = [
        _Arm(arm_type(capsule(at), run=1, wins_ties=wins), np.array(at), np.random.default_rng(seed + k))
        for k, (at, wins) in enumerate((([-0.3, 0.0, 0.0], True), ([0.3, 0.0, 0.0], False)))
    ]
    lost, late = rng.uniform(0.0, 0.5), int(rng.integers(0, 4))
    stop_at = int(rng.integers(50, 300)) if rng.random() < 0.3 else None
    restart_at = int(rng.integers(1, 300)) if rng.random() < 0.5 else None
    for tick in range(300):
        if tick == stop_at:
            arms[int(rng.integers(2))].stopped = True
        if tick == restart_at:
            arms[int(rng.integers(2))].restart()
        for me, other in (arms, arms[::-1]):
            if me.stopped:
                continue
            for _, claim in sorted((m for m in me.inbox if m[0] <= tick), key=lambda m: m[0]):
                me.guard.receive(claim)
            me.inbox = [m for m in me.inbox if m[0] > tick]
            me.act(other)
            if me.guard.changed or tick - me.sent_at >= 5:
                claim, me.sent_at = me.guard.message(), tick
                if rng.random() >= lost:
                    other.inbox.append((tick + int(rng.integers(0, late + 1)), claim))
            left, right = arms[0].guard.capsules, arms[1].guard.capsules
            assert not overlap(left, right), f'seed {seed}, tick {tick}: the claims overlap'
            assert all(arm.guard.holds(capsule(arm.at)) for arm in arms)


@pytest.mark.parametrize('seed', range(SEEDS))
def test_the_claims_of_two_arms_never_overlap(seed):
    _run_two_arms(seed)


class _GrantsEach(ArmToArm):
    """An arm that grants each proposal of the other arm, clear or not."""

    heard: Claim | None = None

    def receive(self, claim: Claim | None) -> None:
        super().receive(claim)
        self.heard = claim or self.heard

    def message(self) -> Claim:
        sent = super().message()
        if self.heard is None or self.heard.proposal is None:
            return sent
        return dataclasses.replace(sent, granted=Grant(self.heard.run, self.heard.proposal.id))


class _TakesWithoutGrant(ArmToArm):
    """An arm that takes each of its proposals at once, with no grant."""

    def propose(self, capsules: np.ndarray) -> ProposalOutcome:
        if super().propose(capsules) is ProposalOutcome.REFUSED:
            return ProposalOutcome.REFUSED
        self.capsules, self.proposal = capsules, None
        return ProposalOutcome.TAKEN


@pytest.mark.parametrize('broken', [_GrantsEach, _TakesWithoutGrant])
def test_the_random_runs_find_an_overlap_of_a_broken_arm_to_arm_guard(broken):
    with pytest.raises(AssertionError, match='the claims overlap'):
        for seed in range(40):
            _run_two_arms(seed, broken)
