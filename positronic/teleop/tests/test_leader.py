import math
import time

import numpy as np
import pytest

from positronic.teleop.leader import KeyClutch, LeaderFollow, LeaderReading, RestCheck, RestOutcome, travel_to_rest

FOLLOWER = np.array([0.0, 0.5, -0.5, 0.0, 0.2, 0.0])


def test_a_follower_follows_only_after_the_clutch_and_once_its_leader_is_near():
    follow = LeaderFollow(meet_rad=0.1)
    follow.meet(FOLLOWER, FOLLOWER)
    assert not follow.on and not follow.waiting

    follow.wait()
    assert follow.gap is None
    far = np.array([0.0, 0.5, -0.5, 0.0, 0.2, 0.3])
    follow.meet(far, FOLLOWER)
    assert follow.waiting and not follow.on
    assert follow.gap == pytest.approx(0.3)

    near = np.array([0.05, 0.45, -0.45, 0.0, 0.25, 0.08])
    follow.meet(near, FOLLOWER)
    assert follow.on and not follow.waiting
    assert follow.gap is None

    follow.turn_off()
    assert not follow.on and not follow.waiting


def test_a_leader_with_a_value_that_is_not_finite_never_meets_its_follower():
    follow = LeaderFollow(meet_rad=0.1)
    follow.wait()
    follow.meet(np.array([np.nan, *FOLLOWER[1:]]), FOLLOWER)
    assert follow.waiting and not follow.on


def test_a_leader_with_another_joint_count_is_refused():
    follow = LeaderFollow(meet_rad=0.1)
    follow.wait()
    with pytest.raises(ValueError, match='a leader with 5 joints cannot lead a follower with 6'):
        follow.meet(FOLLOWER[:5], FOLLOWER)


@pytest.mark.parametrize('meet_rad', [0.0, -0.1, float('nan'), float('inf')])
def test_a_meet_distance_that_is_not_finite_and_positive_is_refused(meet_rad: float):
    with pytest.raises(ValueError, match='meet_rad must be finite and positive'):
        LeaderFollow(meet_rad)


def test_a_key_clutch_holds_after_its_delay_and_the_next_press_releases_it_also_in_the_countdown():
    clutch = KeyClutch(delay_sec=10.0)
    assert not clutch.held(0) and clutch.seconds_left(0) is None

    clutch.press(1_000_000_000)
    assert not clutch.held(10_999_999_999)
    assert clutch.seconds_left(6_000_000_000) == pytest.approx(5.0)
    assert clutch.held(11_000_000_000) and clutch.seconds_left(12_000_000_000) == 0.0

    clutch.press(12_000_000_000)
    assert not clutch.held(12_000_000_000) and clutch.seconds_left(12_000_000_000) is None

    clutch.press(13_000_000_000)
    clutch.press(14_000_000_000)
    assert not clutch.held(30_000_000_000)


@pytest.mark.parametrize('delay_sec', [-1.0, float('nan'), float('inf')])
def test_a_key_delay_that_is_not_finite_and_nonnegative_is_refused(delay_sec: float):
    with pytest.raises(ValueError, match='delay_sec'):
        KeyClutch(delay_sec)


class _Traveller:
    """A leader arm that stops ``offset`` rad from each target, at once."""

    def __init__(self, offset: float):
        self.offset = offset
        self.joints = np.zeros(6)
        self.travels: list[np.ndarray | None] = []
        self.ends = -math.inf

    def reading(self) -> LeaderReading:
        return LeaderReading(self.joints, 0.0, time.monotonic_ns())

    def travel_to(self, joints: np.ndarray | None) -> None:
        self.travels.append(joints)
        self.ends = time.monotonic()
        if joints is not None:
            self.joints = joints + self.offset

    def travel_started(self) -> bool:
        return True

    def travel_ends(self) -> float:
        return self.ends


@pytest.mark.parametrize(('tolerance_rad', 'outcome'), [(0.2, RestOutcome.AT_REST), (0.05, RestOutcome.NOT_AT_REST)])
def test_a_leader_is_at_rest_within_the_tolerance_of_its_rest_check(tolerance_rad: float, outcome: RestOutcome):
    leader = _Traveller(offset=0.1)
    check = RestCheck(tolerance_rad=tolerance_rad, margin_s=0.05)
    assert travel_to_rest(leader, 'The leader', FOLLOWER, check, poll_s=0.001) is outcome
    assert len(leader.travels) == 1


class _RestartedTraveller:
    """A leader arm whose link drops 10 ms into its travel to rest, a travel of ``first_s``. The link comes back
    ``restart_s`` after the ask, and the travel starts again and reaches rest ``travel_s`` later."""

    def __init__(self, restart_s: float, travel_s: float, first_s: float = 0.02):
        self.first_s = first_s
        self.restart_s = restart_s
        self.travel_s = travel_s
        self.rest: np.ndarray | None = None
        self.asked_at = math.inf

    def _since_ask(self) -> float:
        return time.monotonic() - self.asked_at

    def reading(self) -> LeaderReading:
        if self.rest is None:
            return LeaderReading(np.zeros(6), 0.0, time.monotonic_ns())
        at_rest = self._since_ask() >= self.restart_s + self.travel_s
        return LeaderReading(self.rest if at_rest else self.rest + 0.5, 0.0, time.monotonic_ns())

    def travel_to(self, joints: np.ndarray | None) -> None:
        self.rest = joints
        self.asked_at = time.monotonic()

    def travel_started(self) -> bool:
        return not 0.01 <= self._since_ask() < self.restart_s

    def travel_ends(self) -> float:
        since = self._since_ask()
        if since < 0.01:
            return self.asked_at + self.first_s
        if since < self.restart_s:
            return -math.inf
        return self.asked_at + self.restart_s + self.travel_s


@pytest.mark.parametrize('first_s', [0.02, 0.5])
def test_a_leader_whose_travel_to_rest_starts_again_is_at_rest_at_the_end_of_the_new_travel(first_s: float):
    leader = _RestartedTraveller(restart_s=0.05, travel_s=0.2, first_s=first_s)
    check = RestCheck(margin_s=0.1)
    started = time.monotonic()
    assert travel_to_rest(leader, 'The leader', FOLLOWER, check, poll_s=0.001) is RestOutcome.AT_REST
    assert time.monotonic() - started < leader.restart_s + leader.travel_s + check.margin_s


class _RelinkingTraveller:
    """A leader arm whose link comes back each ``period_s``. Each time, its travel to rest starts again and ends two
    periods later, and it never reaches rest."""

    def __init__(self, period_s: float):
        self.period_s = period_s
        self.rest: np.ndarray | None = None
        self.asked_at = math.inf

    def reading(self) -> LeaderReading:
        joints = np.zeros(6) if self.rest is None else self.rest + 0.5
        return LeaderReading(joints, 0.0, time.monotonic_ns())

    def travel_to(self, joints: np.ndarray | None) -> None:
        self.rest = joints
        self.asked_at = time.monotonic()

    def travel_started(self) -> bool:
        return True

    def travel_ends(self) -> float:
        starts = math.floor((time.monotonic() - self.asked_at) / self.period_s)
        return self.asked_at + (starts + 2) * self.period_s


def test_a_leader_whose_travel_to_rest_keeps_starting_again_is_not_at_rest_after_the_last_travel_of_its_check():
    leader = _RelinkingTraveller(period_s=0.05)
    check = RestCheck(margin_s=0.1, max_travels=3)
    started = time.monotonic()
    assert travel_to_rest(leader, 'The leader', FOLLOWER, check, poll_s=0.001) is RestOutcome.NOT_AT_REST
    assert time.monotonic() - started < 4 * leader.period_s


@pytest.mark.parametrize('value', [0.0, -1.0, float('nan'), float('inf')])
def test_a_rest_check_that_is_not_finite_and_positive_is_refused(value: float):
    with pytest.raises(ValueError):
        RestCheck(tolerance_rad=value)
    with pytest.raises(ValueError):
        RestCheck(margin_s=value)


@pytest.mark.parametrize('value', [0, -1, 1.5])
def test_a_rest_check_whose_travel_count_is_not_a_positive_integer_is_refused(value: float):
    with pytest.raises(ValueError):
        RestCheck(max_travels=value)  # pyright: ignore[reportArgumentType]
