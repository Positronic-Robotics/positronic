import time
from collections.abc import Callable
from ipaddress import IPv4Address
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import trossen_arm  # pyright: ignore[reportMissingImports]

from positronic.drivers.roboarm.trossen.leader import TrossenLeader
from positronic.teleop.leader import LeaderReading

HZ = 500
JOINTS = np.array([0.1, 0.9, 0.7, 0.0, -0.2, 0.3])
# What a wxai_v0 controller reports for the gripper joint
CLOSED_M, OPEN_M = 0.0, 0.04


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

    def configure(self, model: Any, end_effector: Any, ip: str, clear_error: bool, timeout: float) -> None:
        assert end_effector is trossen_arm.StandardEndEffector.wxai_v0_leader
        self.sessions += 1
        # A configuration loads the characteristics that the controller stores
        self.friction = [SimpleNamespace(friction_constant_term=0.1) for _ in range(7)]
        self.raises = None
        self.frozen = False

    def get_joint_limits(self) -> list[Any]:
        return [SimpleNamespace(position_min=CLOSED_M, position_max=OPEN_M)] * 7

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
