"""The arm-to-arm guard of two arms on one clock, with the parts of two YAM arms: where a step stops, what a missing
message does, and how two arms that hold each other get apart."""

import itertools
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import pytest

import pimm
from pimm.tests.testing import MockClock
from positronic import geom
from positronic.drivers.roboarm.arm_to_arm import (
    ArmPose,
    ArmToArmGuard,
    GapChecks,
    HeldByOtherArm,
    PartCapsules,
    SharedSpace,
    connect_shared_space,
)
from positronic.drivers.roboarm.guard import Attachment

sk = pytest.importorskip('shared_kinematics')

from positronic.drivers.roboarm.yam.guard import yam_parts  # noqa: E402

GAP_M = 0.025
TICK_S = 0.01
STEP_RAD = 0.01  # how far a joint of a test arm turns in one tick
ROUNDING_M = 2e-4
CAMERA = Attachment('camera', 'wrist', 'link5', (0.02, 0.0, 0.075), (0.05, 0.0, 0.075), 0.03)
MOUNTS = (geom.Transform3D(np.array([0.0, 0.3, 0.0])), geom.Transform3D(np.array([0.0, -0.3, 0.0])))
ANY_STEP = np.full(6, -np.inf), np.full(6, np.inf)
HOME = np.array([0.0, 1.047, 1.047, 0.0, 0.0, 0.0])
# The left arm stands here in the way of a right arm that turns to ``INTO_MIDDLE[1]``
IN_THE_WAY = np.array([-0.7, 1.2, 1.0, 0.0, 0.0, 0.0])
INTO_MIDDLE = (np.array([-1.2, 1.2, 1.0, 0.0, 0.0, 0.0]), np.array([1.2, 1.2, 1.0, 0.0, 0.0, 0.0]))


class _Port(pimm.SignalEmitter[ArmPose], pimm.SignalReceiver[ArmPose]):
    """The link from one arm to the other: it keeps the newest message, and carries nothing while ``cut``."""

    def __init__(self):
        self.cut = False
        self.sent: list[ArmPose] = []
        self.last: pimm.Message[ArmPose] | None = None

    def _emit(self, data: ArmPose, time: pimm.Time) -> None:
        self.sent.append(data)
        if not self.cut:
            self.last = pimm.Message(data)

    def read(self) -> pimm.Message[ArmPose] | None:
        return self.last


class _Arm:
    """An arm that moves on a straight joint line toward ``target``, and reads ``sag`` off the joints sent."""

    def __init__(self, side: int, clock: MockClock, out: _Port, other: _Port, joints: np.ndarray, gap_m: float):
        parts, shared = yam_parts(MOUNTS[side], [CAMERA]), SharedSpace(goes_back=side == 1, arm_gap_m=gap_m)
        self.checks = GapChecks(parts, gap_m)
        self.guard = ArmToArmGuard(parts, shared, out, other, clock)
        self.step_rad = STEP_RAD
        self.sent, self.target = joints.copy(), joints.copy()
        self.came: list[np.ndarray] = []  # the joints sent in each tick
        self.shutting_down = False
        self.sag = np.zeros(6)
        self.checked: Callable[[np.ndarray], np.ndarray] = lambda joints: joints
        self.within = ANY_STEP

    def tick(self) -> None:
        away = self.guard.way_out(self.sent)
        move = (self.target if away is None else away) - self.sent
        joints = self.checked(self.sent + move * min(1.0, self.step_rad / max(np.max(np.abs(move)), 1e-12)))
        self.sent = self.guard.step(
            self.sent, self.sent + self.sag, joints, self.within, self.checked, shutting_down=self.shutting_down
        )
        self.came.append(self.sent)


class _Pair:
    def __init__(self, left: np.ndarray = HOME, right: np.ndarray = HOME, gap_m: float = GAP_M):
        self.clock = MockClock()
        self.ports = _Port(), _Port()
        self.arms = tuple(
            _Arm(side, self.clock, self.ports[side], self.ports[1 - side], joints, gap_m)
            for side, joints in enumerate((left, right))
        )

    def run(self, seconds: float, only: int | None = None, each: Callable[[], None] = lambda: None) -> None:
        for _ in range(round(seconds / TICK_S)):
            for side, arm in enumerate(self.arms):
                if only is None or side == only:
                    arm.tick()
            each()
            self.clock.advance(TICK_S)

    def nearest(self, sag: bool = False) -> 'NearestPair':
        """The nearest pair of the pairs that keep a gap, at the joints sent, or with ``sag`` at the joints read."""
        left, right = (arm.checks.at(arm.sent + sag * arm.sag) for arm in self.arms)
        return min(_nearest(left, right), _nearest(right, left), key=lambda pair: pair.gap_m)


def _gaps(rigid: np.ndarray, parts: np.ndarray) -> np.ndarray:
    """The gap of each capsule of ``rigid`` to each capsule of ``parts``: from points along the first to the segment of
    the second."""
    points = rigid[:, None, :3] + np.linspace(0.0, 1.0, 41)[:, None] * (rigid[:, 3:6] - rigid[:, :3])[:, None]
    along = parts[:, 3:6] - parts[:, :3]
    offset = points[:, :, None] - parts[:, :3]
    at = np.clip(np.sum(offset * along, axis=-1) / np.maximum(np.sum(along**2, axis=-1), 1e-12), 0.0, 1.0)
    apart = np.linalg.norm(offset - at[..., None] * along, axis=-1).min(axis=1)
    return apart - rigid[:, None, 6] - parts[None, :, 6]


def _pair_gaps(one: PartCapsules, other: PartCapsules) -> np.ndarray:
    """The gap of each rigid part of ``one`` to each part of ``other``, and of its fingers to each rigid part."""
    parts = np.concatenate([other.rigid, other.fingers])
    return np.concatenate([_gaps(one.rigid, parts).ravel(), _gaps(other.rigid, one.fingers).ravel()])


# The kind of each row of ``PartCapsules.rigid`` of a YAM arm with a camera
RIGID = ('link',) * len(sk.arm_table('yam').capsules) + ('housing',) * 2 + ('camera',)
FINGER = 'finger'


@dataclass(frozen=True)
class NearestPair:
    """The two nearest parts of two arms, of the pairs that keep a gap."""

    gap_m: float
    kinds: tuple[str, str]  # in the order of the alphabet


def _nearest(one: PartCapsules, other: PartCapsules) -> NearestPair:
    """The rigid part of ``one`` and the part of ``other`` that are nearest."""
    gaps = _gaps(one.rigid, np.concatenate([other.rigid, other.fingers]))
    i, j = np.unravel_index(np.argmin(gaps), gaps.shape)
    first, second = sorted((RIGID[i], (*RIGID, *(FINGER,) * len(other.fingers))[j]))
    return NearestPair(float(gaps[i, j]), (first, second))


# The joints of the left arm, and the move of the right arm that brings one pair of parts together first
APPROACHES = {
    ('camera', 'housing'): (
        [-1.6, 1.1, 0.9, 0.5, 0.7, 0.4],
        [0.4, 1.7, 2.2, 0.6, -0.3, 0.2],
        [1.3, 1.9, 1.9, -0.9, -0.1, 0.9],
    ),
    ('housing', 'link'): (
        [-0.8, 2.4, 2.0, -0.2, -0.7, 1.2],
        [-1.2, 2.3, 0.7, -0.9, -0.3, 1.1],
        [1.2, 2.1, 1.0, 0.9, 0.8, 0.6],
    ),
    ('link', 'link'): (
        [1.3, 0.4, 1.2, -0.1, -0.8, -0.5],
        [-0.3, 0.4, 1.3, -0.8, -0.2, -0.9],
        [-1.3, 0.4, 1.5, -1.0, -0.2, -1.3],
    ),
    ('finger', 'link'): (
        [-1.3, 2.0, 2.2, -0.5, 0.9, -0.5],
        [-0.8, 0.6, 2.5, 1.0, 0.6, -0.6],
        [-1.0, 2.0, 2.2, 0.4, -1.0, -1.2],
    ),
    ('finger', 'housing'): (
        [-1.4, 1.6, 1.4, 0.9, 0.2, 0.2],
        [-1.5, 2.3, 1.3, -0.5, 0.0, 1.3],
        [0.8, 0.5, 1.6, -0.1, -0.7, 0.5],
    ),
    ('camera', 'finger'): (
        [0.1, 1.6, 1.8, -0.3, -0.7, 0.7],
        [0.2, 2.3, 2.2, -0.9, -0.8, 1.1],
        [1.4, 1.8, 2.0, 1.0, -0.5, -1.5],
    ),
    ('camera', 'link'): (
        [-0.9, 2.0, 1.3, -0.4, 0.5, 0.9],
        [-0.2, 2.1, 2.1, -0.8, 0.6, 0.1],
        [1.3, 2.3, 0.3, 0.0, 0.4, -0.9],
    ),
    ('camera', 'camera'): (
        [1.4, 0.6, 2.6, 0.6, 0.9, -1.5],
        [-0.4, 0.3, 2.0, 0.4, 0.9, -1.3],
        [-1.0, 0.5, 1.3, 0.2, 0.1, 1.0],
    ),
}


@pytest.mark.parametrize('pair', APPROACHES, ids='-'.join)
def test_an_approach_stops_at_the_gap_of_each_pair_that_keeps_one(pair: tuple[str, str]):
    left, start, goal = map(np.array, APPROACHES[pair])
    arms = _Pair(left, start)
    arms.arms[1].target = goal
    found = []
    for _ in range(200):
        arms.run(2 * TICK_S)
        found.append(arms.nearest())
    first = next(nearest.kinds for nearest in found if nearest.gap_m < GAP_M + 0.003)
    assert first == pair
    assert GAP_M - ROUNDING_M <= min(nearest.gap_m for nearest in found) <= GAP_M + 0.001


def test_the_gap_of_the_shared_space_is_the_gap_that_the_arms_keep():
    arms = _Pair(IN_THE_WAY, gap_m=0.04)
    arms.arms[1].target = INTO_MIDDLE[1]
    arms.run(3.0)
    assert arms.nearest().gap_m == pytest.approx(0.04, abs=1e-3)


def test_an_approach_of_the_two_housings_stops_at_the_gap():
    """The fingers of an arm reach past its housing, so here the other arm is its housing alone, and only the two
    housings count."""
    left, right = (arm.checks for arm in _Pair().arms)
    housing = left.at(np.array([-1.3, 1.2, 1.0, 0.0, 0.0, 0.0])).rigid[8:10]
    other, step = PartCapsules(housing, np.empty((0, 7))), np.array([STEP_RAD, 0.0, 0.0, 0.0, 0.0, 0.0])
    joints = np.array([0.0, 1.2, 1.0, 0.0, 0.0, 0.0])
    while np.max(np.abs(clear := right.clear_step((joints,), step, (other,)))) > STEP_RAD / 2:
        joints = joints + clear
        assert joints[0] < np.pi / 2
        assert np.min(_gaps(right.at(joints).rigid[8:10], housing)) >= GAP_M - ROUNDING_M


def test_a_finger_may_touch_a_finger():
    """The tips of the two hands meet, and the step takes the right hand deeper into the left hand."""
    arms = _Pair(np.array([-1.3, 0.9, 1.3, 0.0, -0.1, 0.2]), np.array([1.35, 0.9, 1.3, 0.0, 0.1, -0.2]))
    left, right = arms.arms
    assert arms.nearest().gap_m > 2 * GAP_M  # every other pair is far
    tips = [arm.checks.at(arm.sent).fingers for arm in arms.arms]
    apart = min(np.linalg.norm(a[:3] - b[:3]) - a[6] - b[6] for a in tips[0] for b in tips[1])
    assert apart < GAP_M / 2
    step = np.array([STEP_RAD, 0.0, 0.0, 0.0, 0.0, 0.0])
    other = left.checks.at(left.sent)
    np.testing.assert_array_equal(right.checks.clear_step((right.sent,), step, (other, other)), step)


def test_the_joints_read_also_stop_an_approach():
    """The arm sags toward the other arm, so the joints read come to the gap before the joints sent."""
    arms = _Pair(IN_THE_WAY)
    arms.arms[1].sag = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    arms.arms[1].target = INTO_MIDDLE[1]
    arms.run(3.0)
    assert arms.nearest(sag=True).gap_m == pytest.approx(GAP_M, abs=1e-3)
    assert arms.nearest().gap_m > GAP_M + 0.001


def test_the_joints_that_the_other_arm_reads_also_stop_an_approach():
    arms = _Pair(IN_THE_WAY)
    arms.arms[0].sag = np.array([-0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    arms.arms[1].target = INTO_MIDDLE[1]
    arms.run(3.0)
    assert arms.nearest(sag=True).gap_m == pytest.approx(GAP_M, abs=1e-3)


@pytest.mark.parametrize('tick_s', [0.01, 0.04])
def test_the_gap_loses_one_step_at_most_where_each_arm_sees_the_other_one_tick_late(tick_s: float):
    """Both arms go into the middle at 2 rad/s, so a longer tick has a longer step and can lose more of the gap."""
    arms = _Pair(np.array([-0.1, 1.2, 1.0, 0.0, 0.0, 0.0]), np.array([0.1, 1.2, 1.0, 0.0, 0.0, 0.0]))
    for arm, port, goal in zip(arms.arms, arms.ports, INTO_MIDDLE, strict=True):
        arm.step_rad, arm.target, port.cut = 2.0 * tick_s, goal, True

    def ends() -> list[np.ndarray]:
        parts = [arm.checks.at(arm.sent) for arm in arms.arms]
        return [np.concatenate([part.rigid, part.fingers])[:, :6].reshape(-1, 3) for part in parts]

    gaps = [arms.nearest().gap_m]
    for _ in range(round(2.0 / tick_s)):
        before = ends()
        for arm in arms.arms:
            arm.tick()
        for port in arms.ports:
            port.last = pimm.Message(port.sent[-1])
        arms.clock.advance(tick_s)
        gaps.append(arms.nearest().gap_m)
        steps = [np.max(np.linalg.norm(now - then, axis=1)) for now, then in zip(ends(), before, strict=True)]
        assert gaps[-1] >= min(GAP_M, gaps[-2]) - min(steps) - ROUNDING_M
    assert 0.0 < min(gaps) < GAP_M


@pytest.mark.parametrize('deeper_rad', [0.0, 0.15], ids=['at the gap', 'past the gap'])
def test_a_step_that_takes_each_near_pair_apart_is_free(deeper_rad: float):
    arms = _Pair(IN_THE_WAY)
    left, right = arms.arms
    right.target = INTO_MIDDLE[1]
    arms.run(3.0)
    joints = right.sent + deeper_rad * np.sign(INTO_MIDDLE[1] - right.sent)
    other = left.checks.at(left.sent)
    before = _pair_gaps(right.checks.at(joints), other)
    assert (np.min(before) < GAP_M - 0.005) == bool(deeper_rad)
    near = before < GAP_M + 0.02  # no farther pair comes to the gap in one step
    free = 0
    for step in np.random.default_rng(0).uniform(-STEP_RAD, STEP_RAD, (200, 6)):
        change = _pair_gaps(right.checks.at(joints + step), other) - before
        if np.min(change[near]) > ROUNDING_M:
            np.testing.assert_array_equal(right.checks.clear_step((joints,), step, (other, other)), step)
            free += 1
    assert free > 10


@pytest.mark.parametrize('first', [0, 1], ids=['left first', 'right first'])
def test_an_arm_holds_still_until_the_other_arm_starts(first: int):
    arms = _Pair()
    arms.arms[first].target = HOME + 0.1
    arms.run(1.0, only=first)
    np.testing.assert_array_equal(arms.arms[first].sent, HOME)
    assert arms.arms[first].guard.silent and arms.arms[first].guard.holding
    arms.run(1.0)
    np.testing.assert_allclose(arms.arms[first].sent, HOME + 0.1)


def test_an_arm_holds_still_while_no_new_message_comes_and_goes_on_with_the_next():
    arms = _Pair()
    right = arms.arms[1]
    right.target = HOME + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    arms.run(0.2)
    arms.ports[0].cut = True
    arms.run(SharedSpace(goes_back=True).silent_s + 2 * TICK_S)
    stopped = right.sent
    arms.run(1.0)
    np.testing.assert_array_equal(right.sent, stopped)
    arms.ports[0].cut = False
    arms.run(1.5)
    np.testing.assert_allclose(right.sent, right.target)


class _Device(pimm.ControlSystem):
    """An arm with the ports of a pair. It keeps the last pose that it hears."""

    def __init__(self, goes_back: bool | None):
        self.shared_space = None if goes_back is None else SharedSpace(goes_back)
        self.pose = pimm.ControlSystemEmitter[ArmPose](self)
        self.other_pose = pimm.ControlSystemReceiver[ArmPose](self)
        self.other_arm_bindings = pimm.ControlSystemEmitter[int](self)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Command]:
        yield pimm.Sleep(0.01)


def test_two_arms_that_share_a_space_hear_each_other():
    """A device with no shared space hears nothing."""
    left, right, alone = _Device(False), _Device(True), _Device(None)
    parts = PartCapsules(np.empty((0, 7)), np.empty((0, 7)))
    with pimm.World() as world:
        connect_shared_space(world, [None, left, alone, right])
        world.start([left, right, alone])
        for at, arm in enumerate((left, right, alone)):
            arm.pose.emit(ArmPose(float(at), parts, parts, 0.0))
        heard = [arm.other_pose.read() for arm in (left, right, alone)]
    assert [None if message is None else message.data.at for message in heard] == [1.0, 0.0, None]


@pytest.mark.parametrize(
    ('goes_back', 'problem'),
    [((True,), 'not 1'), ((True, False, False), 'not 3'), ((True, True), 'exactly one'), ((False, False), 'exactly')],
)
def test_arms_that_are_not_one_pair_are_refused(goes_back: tuple[bool, ...], problem: str):
    with pimm.World() as world, pytest.raises(ValueError, match=problem):
        connect_shared_space(world, [_Device(side) for side in goes_back])


def test_a_blocking_move_waits_for_the_first_pose_of_the_other_arm_until_the_timeout():
    arms = _Pair()
    guard, since = arms.arms[0].guard, arms.clock.now()
    assert guard.waits_to_meet(since)
    arms.clock.advance(guard.shared.meet_timeout_s + TICK_S)
    with pytest.raises(TimeoutError, match='heard nothing'):
        guard.waits_to_meet(since)
    arms.run(TICK_S)
    assert not guard.waits_to_meet(since)


def test_a_held_move_ends_after_its_deadline_by_what_holds_it():
    """An arm in the way ends the move as held; an arm that is silent ends it with a plain timeout."""
    arms = _Pair(IN_THE_WAY)
    right = arms.arms[1]
    deadline = right.guard.move_deadline_s(2.0)
    assert deadline == 2.0 + right.guard.shared.blocked_timeout_s
    assert not right.guard.holds_move(deadline + 1.0, deadline)
    right.target = INTO_MIDDLE[1]
    arms.run(3.0)
    assert right.guard.holds_move(deadline, deadline)
    with pytest.raises(HeldByOtherArm):
        right.guard.holds_move(deadline + 1.0, deadline)
    arms.ports[0].cut = True
    arms.run(2 * right.guard.shared.silent_s)
    assert right.guard.holds_move(deadline, deadline)
    with pytest.raises(TimeoutError, match='silent') as silent:
        right.guard.holds_move(deadline + 1.0, deadline)
    assert not isinstance(silent.value, HeldByOtherArm)


def test_an_arm_that_moves_sends_the_joints_that_it_reads():
    """The joints read are where the arm is; the step of the tick is still to come."""
    arms = _Pair()
    right = arms.arms[1]
    right.sag = np.array([0.0, 0.1, 0.0, 0.0, 0.0, 0.0])
    right.target = HOME + 0.1
    arms.run(0.05)
    read = right.checks.at(right.sent + right.sag)
    right.tick()
    pose = arms.ports[1].sent[-1]
    np.testing.assert_array_equal(pose.read.rigid, read.rigid)
    np.testing.assert_array_equal(pose.read.fingers, read.fingers)
    np.testing.assert_array_equal(pose.sent.rigid, right.checks.at(right.sent).rigid)


def test_a_message_older_than_the_newest_one_changes_nothing():
    """The older message is too old to move by, so an arm that takes it holds still."""
    arms = _Pair()
    right = arms.arms[1]
    arms.run(0.2)
    arms.ports[0].cut = True
    arms.ports[0].last = pimm.Message(arms.ports[0].sent[0])
    right.target = HOME + 0.1
    arms.run(0.03, only=1)
    assert not right.guard.silent
    np.testing.assert_allclose(right.sent, HOME + 3 * STEP_RAD)


def test_the_pose_of_a_parked_arm_stands_after_the_arm_goes():
    arms = _Pair(IN_THE_WAY)
    arms.run(0.1)
    arms.arms[0].guard.send_parked_pose()
    arms.arms[1].target = INTO_MIDDLE[1]
    arms.run(3.0, only=1)
    assert arms.nearest().gap_m == pytest.approx(GAP_M, abs=1e-3)


def test_an_arm_takes_the_parked_pose_that_the_other_arm_sends_at_the_time_of_its_last_pose():
    """A virtual clock stands still between two events, so the two poses can carry one time."""
    arms = _Pair()
    left, right = arms.arms
    left.tick()
    assert not right.guard.silent  # it took the pose before the park
    left.guard.send_parked_pose()
    assert not right.guard.silent
    arms.clock.advance(2 * right.guard.shared.silent_s)
    assert not right.guard.silent


@pytest.mark.parametrize('heard', [True, False])
def test_the_last_park_goes_past_a_silent_arm_but_not_through_its_last_pose(heard: bool):
    arms = _Pair(IN_THE_WAY)
    if heard:
        arms.run(0.1)
    right = arms.arms[1]
    right.shutting_down = True
    right.target = INTO_MIDDLE[1]
    arms.run(3.0, only=1)
    if heard:
        assert arms.nearest().gap_m == pytest.approx(GAP_M, abs=1e-3)
    else:
        np.testing.assert_allclose(right.sent, right.target)


def _run_until_the_right_arm_turns_back(arms: _Pair) -> None:
    right, started = arms.arms[1], arms.clock.now()
    while right.guard.way_out(right.sent) is None:
        arms.run(TICK_S)
        assert arms.clock.now() < started + 5.0


def _into_each_other() -> _Pair:
    """Two arms that each turn into the middle, up to where each holds the other and the right arm turns back."""
    arms = _Pair()
    for arm, target in zip(arms.arms, INTO_MIDDLE, strict=True):
        arm.target = target
    _run_until_the_right_arm_turns_back(arms)
    return arms


def test_where_each_arm_holds_the_other_the_right_arm_goes_back_waits_and_the_left_arm_goes_on():
    arms = _into_each_other()
    left, right = arms.arms
    met = [arm.sent for arm in arms.arms]
    for port in arms.ports:  # each held the other for 0.3 s, and no longer than a few ticks more
        assert 0.3 <= max(pose.held_s for pose in port.sent) < 0.35
    farthest, least = [], []

    def watch() -> None:
        farthest.append(float(np.max(np.abs(right.sent - met[1]))))
        least.append(arms.nearest().gap_m)

    arms.run(1.0, each=watch)
    assert 0.1 < max(farthest) <= 0.5 + 2 * STEP_RAD
    assert min(least) >= GAP_M - ROUNDING_M
    assert np.max(np.abs(left.sent - met[0])) > 0.05
    assert left.guard.way_out(left.sent) is None


def test_an_arm_that_is_told_to_stay_makes_way_no_more():
    arms = _into_each_other()
    right = arms.arms[1]
    arms.run(0.1)
    assert right.guard.way_out(right.sent) is not None
    right.guard.stay()
    right.target = stopped = right.sent
    arms.run(1.0)
    np.testing.assert_array_equal(right.sent, stopped)


def test_an_arm_that_went_back_waits_while_the_other_arm_moves_on_slowly():
    """A part of the left arm moves about 0.1 mm in a tick, so two poses in a row are almost the same."""
    arms = _into_each_other()
    left, right = arms.arms
    left.step_rad = 2e-4
    waits = []

    def watch() -> None:
        aim = right.guard.way_out(right.sent)
        waits.append(aim is not None and np.max(np.abs(aim - right.sent)) <= 1e-9)

    arms.run(1.5, each=watch)
    longest = max(len(list(run)) for wait, run in itertools.groupby(waits) if wait)
    assert longest * TICK_S > 0.5 * SharedSpace(goes_back=True).wait_s


def test_two_arms_that_ask_for_the_same_space_hold_each_other_for_a_short_time_only():
    arms = _into_each_other()
    arms.run(8.0)
    np.testing.assert_allclose(arms.arms[0].sent, INTO_MIDDLE[0])  # the left arm arrives
    assert max(pose.held_s for port in arms.ports[:1] for pose in port.sent) < 2.0


def test_the_way_back_follows_the_path_that_the_arm_came():
    """The right arm turns its wrist on the way into the middle and back, so its path is not the shortest one."""
    arms = _Pair()
    left, right = arms.arms
    left.target, right.target = np.array([-0.6, 1.2, 1.0, 0.0, 0.0, 0.0]), np.array([0.6, 1.2, 1.0, 0.6, 0.0, 0.0])
    arms.run(0.7)
    left.target, right.target = INTO_MIDDLE
    _run_until_the_right_arm_turns_back(arms)
    met, came = right.sent, right.came.copy()
    back = []
    arms.run(0.2, each=lambda: back.append(right.sent))
    assert np.max(np.abs(back[-1] - met)) > 0.1
    for joints in back:
        assert min(np.max(np.abs(joints - point)) for point in came) < 0.03


def test_a_way_back_that_another_check_blocks_ends_and_the_arm_waits():
    arms = _into_each_other()
    right = arms.arms[1]
    side = right.sent[0] - 0.05
    right.checked = lambda joints: np.concatenate([[max(joints[0], side)], joints[1:]])  # a side of the box
    rounding_rad = 1e-9
    joint, goes_back = [], []

    def watch() -> None:
        aim = right.guard.way_out(right.sent)
        joint.append(right.sent[0])
        goes_back.append(aim is not None and np.max(np.abs(aim - right.sent)) > rounding_rad)

    arms.run(3.0, each=watch)
    assert min(joint) == pytest.approx(side)
    longest = max(len(list(run)) for back, run in itertools.groupby(goes_back) if back)
    assert longest * TICK_S < 1.0


def test_a_step_that_the_other_arm_turns_stays_inside_its_range():
    """Without a range, the slide along the left arm turns joints 4 to 6 of the right arm too."""
    turns = []
    for still in (False, True):
        arms = _Pair(IN_THE_WAY)
        right = arms.arms[1]
        right.target = INTO_MIDDLE[1]
        if still:
            most = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
            right.within = -most, most
        arms.run(3.0)
        assert arms.nearest().gap_m >= GAP_M - ROUNDING_M
        turns.append(np.max(np.abs(np.array(right.came)[:, 3:])))
    assert turns[0] > 1e-3
    assert turns[1] == 0.0


def test_a_cut_step_that_the_other_checks_do_not_let_through_holds_the_arm():
    """The slide along the other arm goes through the other checks too: here they let through only the whole step."""
    arms = _Pair(IN_THE_WAY)
    right = arms.arms[1]
    right.target = INTO_MIDDLE[1]
    arms.run(3.0)
    stopped = right.sent
    move = INTO_MIDDLE[1] - stopped
    whole = stopped + move * STEP_RAD / np.max(np.abs(move))
    cuts = []

    def refuse(joints: np.ndarray) -> np.ndarray:
        cuts.append(joints)
        return whole

    np.testing.assert_array_equal(
        right.guard.step(stopped, stopped, whole, ANY_STEP, refuse, shutting_down=False), stopped
    )
    assert cuts


def test_a_command_counts_once_however_long_the_other_arm_holds_it():
    arms = _Pair(IN_THE_WAY)
    right = arms.arms[1]
    arms.run(0.1)
    right.guard.start_command()
    right.target = INTO_MIDDLE[1]
    arms.run(4.0)
    assert right.guard.held_commands == 1
    right.guard.start_command()
    arms.run(0.5)
    assert right.guard.held_commands == 2


def test_the_gripper_table_has_the_capsules_that_the_parts_of_a_yam_arm_replace():
    """``model_copy`` does not check the name of the field that it replaces."""
    assert 'capsules' in sk.GripperTable.model_fields


def test_a_step_takes_a_small_part_of_a_control_tick():
    arms = _into_each_other()
    right = arms.arms[1]
    took = []
    for _ in range(200):
        started = time.process_time()
        right.guard.step(right.sent, right.sent, right.sent + STEP_RAD, ANY_STEP, right.checked, shutting_down=False)
        took.append(time.process_time() - started)
    assert np.median(took) < TICK_S / 4
