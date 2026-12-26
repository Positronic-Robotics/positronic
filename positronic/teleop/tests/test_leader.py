import logging
import math
import threading
import time
from collections.abc import Callable

import numpy as np
import pytest

from positronic.teleop import leader as leader_module
from positronic.teleop.leader import (
    KeyClutch,
    LeaderFollow,
    LeaderLink,
    LeaderReading,
    LinkState,
    RestCheck,
    RestOutcome,
    travel_to_rest,
)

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


class _Arm:
    """A leader arm that counts its opens and its closes, and that comes to rest when ``at_rest``."""

    joint_count = 6

    def __init__(self):
        self.opens, self.closes, self.rests = 0, 0, 0
        self.at_rest = True
        self.open_fails: Exception | None = None
        self.rest_fails: Exception | None = None
        self.travels: list[np.ndarray | None] = []
        # The opens wait for this event
        self.may_open = threading.Event()
        self.may_open.set()

    def reading(self) -> None:
        return None

    def travel_to(self, joints: np.ndarray | None) -> None:
        self.travels.append(joints)

    def rest(self) -> RestOutcome:
        self.rests += 1
        if self.rest_fails is not None:
            raise self.rest_fails
        return RestOutcome.AT_REST if self.at_rest else RestOutcome.NOT_AT_REST

    def __enter__(self) -> '_Arm':
        assert self.may_open.wait(10), 'the test never let the leader open'
        if self.open_fails is not None:
            raise self.open_fails
        self.opens += 1
        return self

    def __exit__(self, *exc: object) -> None:
        self.closes += 1


def _until(condition: Callable[[], bool], seconds: float = 10.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, 'the condition never held'
        time.sleep(0.005)


def test_a_link_opens_once_and_a_release_closes_it_with_each_leader_at_rest():
    arms: dict[str | None, _Arm] = {'left': _Arm(), 'right': _Arm()}
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    assert link.state is LinkState.CLOSED
    link.open()
    link.open()
    assert link.state is LinkState.HELD
    assert [arm.opens for arm in arms.values()] == [1, 1]
    link.release()
    _until(lambda: link.state is LinkState.CLOSED)
    assert [(arm.rests, arm.closes) for arm in arms.values()] == [(1, 1), (1, 1)]


def test_a_leader_that_is_not_at_rest_keeps_the_link_held_until_the_close():
    arms: dict[str | None, _Arm] = {'left': _Arm(), 'right': _Arm()}
    arms['right'].at_rest = False
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    link.open()
    link.release()
    _until(lambda: arms['right'].rests == 1 and link.state is LinkState.HELD)
    assert [arm.closes for arm in arms.values()] == [0, 0]
    link.close()
    assert link.state is LinkState.CLOSED
    assert [arm.closes for arm in arms.values()] == [1, 1]


def test_a_leader_that_does_not_open_closes_the_others_and_the_next_open_tries_again():
    arms: dict[str | None, _Arm] = {'left': _Arm(), 'right': _Arm()}
    arms['right'].open_fails = ConnectionError('no answer')
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    with pytest.raises(ConnectionError, match='no answer'):
        link.open()
    assert link.state is LinkState.CLOSED
    assert (arms['left'].opens, arms['left'].closes) == (1, 1)
    arms['right'].open_fails = None
    link.open()
    assert link.state is LinkState.HELD


def test_a_later_release_comes_after_the_hold_time_unless_a_session_opens_the_link_first():
    arms: dict[str | None, _Arm] = {'left': _Arm()}
    link = LeaderLink(arms, hold_sec=0.3)
    link.start()
    link.open()
    link.release_later()
    time.sleep(0.1)
    link.open()
    time.sleep(0.4)
    assert link.state is LinkState.HELD, 'an open cancels the later release before it'
    link.release_later()
    _until(lambda: link.state is LinkState.CLOSED)
    assert arms['left'].closes == 1


def test_a_link_that_opens_in_the_background_holds_the_leaders_for_the_next_open():
    arms: dict[str | None, _Arm] = {'left': _Arm()}
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    link.start_opening()
    _until(lambda: link.state is LinkState.HELD)
    link.open()
    assert arms['left'].opens == 1


def test_a_leader_whose_rest_fails_keeps_the_link_held_and_the_close_still_closes_each_leader():
    arms: dict[str | None, _Arm] = {'left': _Arm(), 'right': _Arm()}
    arms['left'].rest_fails = ConnectionError('no answer')
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    link.open()
    link.release()
    _until(lambda: arms['left'].rests == 1 and link.state is LinkState.HELD)
    link.close()
    assert link.state is LinkState.CLOSED
    assert [(arm.rests, arm.closes) for arm in arms.values()] == [(2, 1), (2, 1)]


def test_a_link_with_no_hold_time_stays_held_after_a_later_release():
    arms: dict[str | None, _Arm] = {'left': _Arm()}
    link = LeaderLink(arms, hold_sec=None)
    link.start()
    link.open()
    link.release_later()
    time.sleep(0.1)
    assert link.state is LinkState.HELD
    link.close()
    assert arms['left'].closes == 1


def test_a_leader_that_is_not_at_rest_after_a_release_is_free_before_the_link_is_held_again():
    arms: dict[str | None, _Arm] = {'left': _Arm(), 'right': _Arm()}
    arms['right'].at_rest = False
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    link.open()
    link.release()
    _until(lambda: arms['right'].rests == 1 and link.state is LinkState.HELD)
    assert [arm.travels for arm in arms.values()] == [[None], [None]]
    link.close()


def test_a_release_while_the_leaders_open_releases_them_once_they_are_held():
    arms: dict[str | None, _Arm] = {'left': _Arm()}
    arms['left'].may_open.clear()
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    link.start_opening()
    _until(lambda: link.state is LinkState.OPENING)
    link.release()
    assert link.state is LinkState.OPENING, 'a release does not wait for the open'
    arms['left'].may_open.set()
    _until(lambda: link.state is LinkState.CLOSED)
    assert (arms['left'].opens, arms['left'].rests, arms['left'].closes) == (1, 1, 1)


def test_a_later_release_while_the_leaders_open_releases_them_after_the_hold_time():
    arms: dict[str | None, _Arm] = {'left': _Arm()}
    arms['left'].may_open.clear()
    link = LeaderLink(arms, hold_sec=0.2)
    link.start()
    link.start_opening()
    _until(lambda: link.state is LinkState.OPENING)
    link.release_later()
    time.sleep(0.4)
    arms['left'].may_open.set()
    _until(lambda: link.state is LinkState.CLOSED)
    assert arms['left'].closes == 1


def test_a_close_while_the_leaders_open_in_the_background_closes_them_once_they_are_held():
    arms: dict[str | None, _Arm] = {'left': _Arm()}
    arms['left'].may_open.clear()
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    link.start_opening()
    closer = threading.Thread(target=link.close)
    closer.start()
    _until(lambda: link.state is LinkState.OPENING)
    arms['left'].may_open.set()
    closer.join(10)
    assert not closer.is_alive()
    assert link.state is LinkState.CLOSED
    assert (arms['left'].opens, arms['left'].rests, arms['left'].closes) == (1, 1, 1)


def test_an_open_while_the_leaders_open_in_the_background_waits_and_opens_them_once():
    arms: dict[str | None, _Arm] = {'left': _Arm()}
    arms['left'].may_open.clear()
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    link.start_opening()
    opener = threading.Thread(target=link.open)
    opener.start()
    _until(lambda: link.state is LinkState.OPENING)
    assert opener.is_alive(), 'an open waits for the leaders'
    arms['left'].may_open.set()
    opener.join(10)
    assert link.state is LinkState.HELD
    assert arms['left'].opens == 1
    link.close()


def test_a_link_after_its_close_refuses_an_open_and_takes_the_other_commands_as_no_change():
    arms: dict[str | None, _Arm] = {'left': _Arm()}
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    link.open()
    link.close()
    with pytest.raises(RuntimeError, match='does not run'):
        link.open()
    link.start_opening()
    link.release_later()
    link.release()
    link.close()
    assert link.state is LinkState.CLOSED
    assert (arms['left'].opens, arms['left'].closes) == (1, 1)


def test_a_link_before_its_start_refuses_an_open_and_closes_at_once():
    arms: dict[str | None, _Arm] = {'left': _Arm()}
    link = LeaderLink(arms, hold_sec=60.0)
    with pytest.raises(RuntimeError, match='does not run'):
        link.open()
    link.release()
    link.close()
    assert link.state is LinkState.CLOSED
    assert arms['left'].opens == 0


def test_a_free_that_fails_keeps_the_link_held_and_in_the_log(caplog: pytest.LogCaptureFixture):
    arms: dict[str | None, _Arm] = {'left': _Arm()}
    arms['left'].at_rest = False
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    link.open()

    def no_answer(joints: np.ndarray | None) -> None:
        raise ConnectionError('no answer')

    arms['left'].travel_to = no_answer
    link.release()
    _until(lambda: 'did not release' in caplog.text)
    assert link.state is LinkState.HELD
    link.open()
    assert arms['left'].opens == 1
    link.close()
    assert arms['left'].closes == 1


def test_a_free_that_fails_for_one_leader_still_frees_the_others():
    arms: dict[str | None, _Arm] = {'left': _Arm(), 'right': _Arm()}
    arms['right'].at_rest = False
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    link.open()

    def no_answer(joints: np.ndarray | None) -> None:
        raise ConnectionError('no answer')

    arms['left'].travel_to = no_answer
    link.release()
    _until(lambda: arms['right'].travels == [None])
    _until(lambda: link.state is LinkState.HELD)
    link.close()


def test_a_slow_log_handler_does_not_hold_up_a_caller_that_does_not_wait():
    arms: dict[str | None, _Arm] = {'left': _Arm()}
    link = LeaderLink(arms, hold_sec=60.0)
    link.start()
    may_log = threading.Event()

    class SlowHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            may_log.wait(10)

    handler = SlowHandler()
    leader_module.logger.addHandler(handler)
    leader_module.logger.setLevel(logging.INFO)
    try:
        link.start_opening()
        started = time.monotonic()
        link.release_later()
        link.release()
        assert time.monotonic() - started < 1.0
    finally:
        may_log.set()
        leader_module.logger.removeHandler(handler)
        leader_module.logger.setLevel(logging.NOTSET)
    _until(lambda: link.state is LinkState.CLOSED)
    link.close()
