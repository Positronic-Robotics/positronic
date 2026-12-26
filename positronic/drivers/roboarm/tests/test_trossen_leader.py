import logging
import time
from collections.abc import Callable
from ipaddress import IPv4Address
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import trossen_arm  # pyright: ignore[reportMissingImports]

from positronic.drivers.roboarm.models import TROSSEN_REST_JOINTS
from positronic.drivers.roboarm.trossen import leader as leader_module
from positronic.drivers.roboarm.trossen.leader import TRAVEL_PEAK_ACCEL, TRAVEL_PEAK_SPEED, TrossenLeader
from positronic.drivers.roboarm.trossen.pace import MIN_MOVE_TIME_S
from positronic.teleop.leader import LeaderReading, RestCheck, RestOutcome

HZ = 500
JOINTS = np.array([0.1, 0.9, 0.7, 0.0, -0.2, 0.3])
# What a wxai_v0 controller reports for the gripper joint
CLOSED_M, OPEN_M = 0.0, 0.04
# The limit of each arm joint of the fake controller
JOINT_LIMIT_RAD = 3.0
# The peak speed and the peak acceleration of a rest-to-rest quintic, over distance / time and distance / time^2
QUINTIC_PEAK_SPEED, QUINTIC_PEAK_ACCEL = 15 / 8, 10 / np.sqrt(3)


class FakeLeader:
    """The part of ``TrossenArmDriver`` that a leader uses, with the link under the control of the test."""

    def __init__(self):
        self.positions = np.append(JOINTS, OPEN_M)
        self.stamp = 0
        self.frozen = False
        self.raises: Exception | None = None
        self.free_raises: Exception | None = None
        self.modes: list[Any] = []
        self.efforts: list[list[float]] = []
        self.sessions = 0
        self.cleaned_up = False
        self.friction = [SimpleNamespace(friction_constant_term=0.1) for _ in range(7)]
        self.friction_writes: list[float] = []
        # Each `set_all_positions`: the goal of the seven joints and the goal time
        self.travels: list[tuple[list[float], float]] = []
        # Whether an arm that travels is at once at the goal of the travel
        self.arrives = True
        # Whether an arm that travels moves at a steady speed to the goal in the goal time, instead
        self.glides = False
        self._glide: tuple[np.ndarray, np.ndarray, float, float] | None = None

    def configure(self, model: Any, end_effector: Any, ip: str, clear_error: bool, timeout: float) -> None:
        assert end_effector is trossen_arm.StandardEndEffector.wxai_v0_leader
        self.sessions += 1
        # A configuration loads the characteristics that the controller stores
        self.friction = [SimpleNamespace(friction_constant_term=0.1) for _ in range(7)]
        self.raises = None
        self.frozen = False

    def get_joint_limits(self) -> list[Any]:
        arm = SimpleNamespace(position_min=-JOINT_LIMIT_RAD, position_max=JOINT_LIMIT_RAD)
        return [arm] * 6 + [SimpleNamespace(position_min=CLOSED_M, position_max=OPEN_M)]

    def set_all_positions(self, goal_positions: list[float], goal_time: float, blocking: bool) -> None:
        assert self.modes[-1] is trossen_arm.Mode.position and not blocking
        self.travels.append((list(goal_positions), goal_time))
        if self.glides:
            self._glide = (self.positions.copy(), np.array(goal_positions, dtype=float), time.monotonic(), goal_time)
        elif self.arrives:
            self.positions = np.array(goal_positions, dtype=float)

    def get_joint_characteristics(self) -> list[Any]:
        return self.friction

    def set_joint_characteristics(self, characteristics: list[Any]) -> None:
        self.friction_writes.append(characteristics[6].friction_constant_term)

    def set_all_modes(self, mode: Any) -> None:
        self.modes.append(mode)

    def set_all_external_efforts(self, efforts: list[float], goal_time: float, blocking: bool) -> None:
        if self.free_raises is not None:
            raise self.free_raises
        self.efforts.append(list(efforts))

    def get_robot_output(self) -> Any:
        if self.raises is not None:
            raise self.raises
        if not self.frozen:
            self.stamp += 1
        if self._glide is not None:
            start, goal, started, seconds = self._glide
            self.positions = start + min(1.0, (time.monotonic() - started) / seconds) * (goal - start)
        arm = SimpleNamespace(positions=self.positions[:6].copy())
        gripper = SimpleNamespace(position=float(self.positions[6]))
        return SimpleNamespace(
            joint=SimpleNamespace(arm=arm, gripper=gripper), header=SimpleNamespace(timestamp=self.stamp)
        )

    def cleanup(self) -> None:
        self.cleaned_up = True


def _until(condition: Callable[[], bool], seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, 'the condition never held'
        time.sleep(0.002)


def _leader(arm: FakeLeader, **kwargs: Any) -> TrossenLeader:
    return TrossenLeader(
        IPv4Address('192.0.2.1'), connect=lambda ip: cast(trossen_arm.TrossenArmDriver, arm), hz=HZ, **kwargs
    )


def _reading(leader: TrossenLeader) -> LeaderReading:
    reading = leader.reading()
    assert reading is not None
    return reading


def test_a_leader_travels_by_its_motors_to_a_pose_in_its_limits_and_a_travel_to_none_frees_it():
    arm = FakeLeader()
    with _leader(arm) as leader:
        _until(lambda: leader.reading() is not None)
        target = JOINTS + np.array([1.2, 0.0, 0.0, 0.0, 0.0, 9.0])
        leader.travel_to(target)
        _until(lambda: len(arm.travels) == 1)
        goal, seconds = arm.travels[0]
        np.testing.assert_allclose(goal, [*target[:5], JOINT_LIMIT_RAD, OPEN_M])
        assert seconds == pytest.approx(QUINTIC_PEAK_SPEED * (JOINT_LIMIT_RAD - JOINTS[5]) / TRAVEL_PEAK_SPEED)
        assert arm.modes[-1] is trossen_arm.Mode.position

        leader.travel_to(None)
        _until(lambda: arm.modes[-1] is trossen_arm.Mode.external_effort)
        assert arm.efforts[-1] == [0.0] * 7
        with pytest.raises(ValueError, match='6 finite joint positions'):
            leader.travel_to(np.full(6, np.nan))


@pytest.mark.parametrize('travel', [0.05, 0.5, 1.5, 2.8])
def test_a_travel_peaks_within_the_travel_speed_and_acceleration_of_a_leader(travel: float):
    """The firmware moves the arm along a quintic from rest to rest in the goal time."""
    arm = FakeLeader()
    with _leader(arm) as leader:
        _until(lambda: leader.reading() is not None)
        leader.travel_to(JOINTS + np.array([0.0, 0.0, 0.0, 0.0, travel, 0.0]))
        _until(lambda: len(arm.travels) == 1)
    _, seconds = arm.travels[0]
    assert QUINTIC_PEAK_SPEED * travel / seconds <= TRAVEL_PEAK_SPEED + 1e-9
    assert QUINTIC_PEAK_ACCEL * travel / seconds**2 <= TRAVEL_PEAK_ACCEL + 1e-9


def test_a_new_target_waits_for_the_end_of_the_running_travel():
    """A travel starts from rest, so a new target does not change the speed of the arm in the middle of a travel."""
    arm = FakeLeader()
    with _leader(arm) as leader:
        _until(lambda: leader.reading() is not None)
        leader.travel_to(JOINTS + 0.05)
        _until(lambda: len(arm.travels) == 1)
        asked = time.monotonic()
        leader.travel_to(JOINTS - 0.05)
        _until(lambda: len(arm.travels) == 2)
        assert time.monotonic() - asked >= arm.travels[0][1] - 0.1
        np.testing.assert_allclose(arm.travels[1][0][:6], JOINTS - 0.05)


def test_a_travel_to_none_frees_the_arm_while_the_controller_clock_stands_still():
    arm = FakeLeader()
    with _leader(arm) as leader:
        _until(lambda: leader.reading() is not None)
        leader.travel_to(JOINTS)
        _until(lambda: len(arm.travels) == 1)
        arm.frozen = True
        leader.travel_to(None)
        _until(lambda: arm.modes[-1] is trossen_arm.Mode.external_effort, seconds=0.5)
        assert arm.sessions == 0


def test_a_new_session_starts_the_travel_that_the_caller_asked_for_again(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr('positronic.drivers.roboarm.trossen.leader._RECONNECT_EVERY_S', 0.0)
    arm = FakeLeader()
    with _leader(arm) as leader:
        _until(lambda: leader.reading() is not None)
        leader.travel_to(JOINTS)
        _until(lambda: len(arm.travels) == 1)
        arm.raises = trossen_arm.RuntimeError('link down')
        _until(lambda: len(arm.travels) == 2)
        assert arm.sessions == 1


def test_a_leader_frees_the_arm_and_reads_its_joints_and_grip():
    arm = FakeLeader()
    with _leader(arm) as leader:
        _until(lambda: leader.reading() is not None)
        reading = _reading(leader)
        np.testing.assert_allclose(reading.joints, JOINTS)
        assert reading.grip == pytest.approx(0.0)
        assert arm.modes == [trossen_arm.Mode.external_effort]
        assert arm.efforts == [[0.0] * 7]

        arm.positions[6] = CLOSED_M + 0.01
        _until(lambda: _reading(leader).grip == pytest.approx(0.75))
    assert arm.modes[-1] is trossen_arm.Mode.idle
    assert arm.cleaned_up


def test_a_reading_ages_while_the_controller_clock_stands_still():
    arm = FakeLeader()
    with _leader(arm) as leader:
        _until(lambda: leader.reading() is not None)
        arm.frozen = True
        time.sleep(0.05)
        taken_ns = _reading(leader).taken_ns
        time.sleep(0.05)
        assert _reading(leader).taken_ns == taken_ns


def test_a_leader_whose_read_fails_opens_a_new_session_and_frees_the_arm_again(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr('positronic.drivers.roboarm.trossen.leader._RECONNECT_EVERY_S', 0.0)
    arm = FakeLeader()
    with _leader(arm) as leader:
        _until(lambda: leader.reading() is not None)
        arm.raises = trossen_arm.RuntimeError('link down')
        _until(lambda: arm.sessions == 1)
        _until(lambda: arm.modes.count(trossen_arm.Mode.external_effort) == 2)


def test_a_leader_whose_controller_clock_stands_still_opens_a_new_session(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr('positronic.drivers.roboarm.trossen.leader._RECONNECT_EVERY_S', 0.0)
    monkeypatch.setattr('positronic.drivers.roboarm.trossen.leader._STILL_CLOCK_S', 0.05)
    arm = FakeLeader()
    with _leader(arm) as leader:
        _until(lambda: leader.reading() is not None)
        arm.frozen = True
        _until(lambda: arm.sessions == 1)
        taken_ns = _reading(leader).taken_ns
        _until(lambda: _reading(leader).taken_ns > taken_ns)


def test_a_gripper_friction_constant_holds_for_the_run_and_the_arm_gets_its_own_back():
    arm = FakeLeader()
    with _leader(arm, gripper_friction_constant=0.5):
        assert arm.friction_writes == [0.5]
    assert arm.friction_writes == [0.5, 0.1]


def test_a_new_session_sets_the_gripper_friction_constant_again_before_it_frees_the_arm(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr('positronic.drivers.roboarm.trossen.leader._RECONNECT_EVERY_S', 0.0)
    arm = FakeLeader()
    with _leader(arm, gripper_friction_constant=0.5) as leader:
        _until(lambda: leader.reading() is not None)
        arm.raises = trossen_arm.RuntimeError('link down')
        _until(lambda: arm.modes.count(trossen_arm.Mode.external_effort) == 2)
        assert arm.friction_writes == [0.5, 0.5]
    assert arm.friction_writes == [0.5, 0.5, 0.1]


def test_a_leader_that_cannot_be_freed_closes_the_controller():
    arm = FakeLeader()
    arm.free_raises = trossen_arm.RuntimeError('refused')
    with pytest.raises(trossen_arm.RuntimeError):
        _leader(arm).__enter__()
    assert arm.modes[-1] is trossen_arm.Mode.idle
    assert arm.cleaned_up


def test_the_exit_drives_the_leader_to_rest_before_it_sets_the_arm_idle(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.INFO)
    arm = FakeLeader()
    with _leader(arm) as leader:
        _until(lambda: leader.reading() is not None)
        assert leader.rest() is RestOutcome.AT_REST
        assert arm.modes[-1] is trossen_arm.Mode.position
    goal, _ = arm.travels[-1]
    np.testing.assert_allclose(goal, [*TROSSEN_REST_JOINTS, OPEN_M])
    assert arm.modes[-2:] == [trossen_arm.Mode.position, trossen_arm.Mode.idle]
    assert 'is at rest' in caplog.text
    assert arm.cleaned_up


def test_a_reopened_leader_does_not_travel_to_the_rest_of_its_last_session_when_its_link_comes_back(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr('positronic.drivers.roboarm.trossen.leader._RECONNECT_EVERY_S', 0.0)
    arm = FakeLeader()
    leader = _leader(arm)
    with leader:
        _until(lambda: leader.reading() is not None)
    travels, sessions = len(arm.travels), arm.sessions
    with leader:
        arm.raises = trossen_arm.RuntimeError('link down')
        _until(lambda: arm.sessions == sessions + 1)
        stamp = arm.stamp
        _until(lambda: arm.stamp >= stamp + 5)
        assert len(arm.travels) == travels
        assert arm.modes[-1] is trossen_arm.Mode.external_effort


def test_a_leader_that_does_not_come_to_rest_goes_idle_after_the_travel_time_and_says_that_it_can_fall(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    arm = FakeLeader()
    arm.positions, arm.arrives = np.append(np.full(6, 0.2), OPEN_M), False
    with _leader(arm, rest_check=RestCheck(margin_s=0.1)) as leader:
        _until(lambda: leader.reading() is not None)
        started = time.monotonic()
        assert leader.rest() is RestOutcome.NOT_AT_REST
        assert arm.modes[-1] is trossen_arm.Mode.position, 'a leader that is not at rest stays held'
    waited = time.monotonic() - started
    assert 2 * MIN_MOVE_TIME_S <= waited < 2 * MIN_MOVE_TIME_S + 6.0
    assert arm.modes[-1] is trossen_arm.Mode.idle
    assert '0.20 rad from rest, and it can fall when it goes idle' in caplog.text


def test_a_rest_during_a_travel_that_passes_rest_waits_for_its_own_travel(monkeypatch: pytest.MonkeyPatch):
    arm = FakeLeader()
    arm.positions, arm.glides = np.append(TROSSEN_REST_JOINTS, OPEN_M), True
    with _leader(arm, rest_check=RestCheck(margin_s=0.1)) as leader:
        _until(lambda: leader.reading() is not None)
        leader.travel_to(TROSSEN_REST_JOINTS + 1.0)
        _until(lambda: len(arm.travels) == 1)
        assert leader.rest() is RestOutcome.AT_REST
        assert len(arm.travels) == 2, 'the rest travel ran'
        assert np.max(np.abs(_reading(leader).joints - TROSSEN_REST_JOINTS)) <= RestCheck().tolerance_rad


def test_a_rest_waits_for_the_time_of_its_own_travel_from_where_the_running_travel_ends(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(leader_module, 'TRAVEL_PEAK_SPEED', 1.0)
    arm = FakeLeader()
    arm.positions, arm.glides = np.append(TROSSEN_REST_JOINTS + 0.1, OPEN_M), True
    with _leader(arm, rest_check=RestCheck(margin_s=0.1)) as leader:
        _until(lambda: leader.reading() is not None)
        leader.travel_to(TROSSEN_REST_JOINTS + 1.5)
        _until(lambda: len(arm.travels) == 1)
        assert leader.rest() is RestOutcome.AT_REST
        _, seconds = arm.travels[1]
    assert seconds > 2 * MIN_MOVE_TIME_S, 'the rest travel starts where the running travel ends'


def test_a_leader_with_no_reading_goes_idle_with_no_travel(caplog: pytest.LogCaptureFixture):
    arm = FakeLeader()
    arm.raises = trossen_arm.RuntimeError('down')
    with _leader(arm):
        pass
    assert arm.travels == []
    assert arm.modes[-1] is trossen_arm.Mode.idle
    assert 'gave no reading, so it does not travel to rest' in caplog.text
