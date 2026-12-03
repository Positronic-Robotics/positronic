import contextlib
import dataclasses
import functools
import logging
import math
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Iterator
from enum import Enum
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

import pimm
import positronic.cfg.embodiment as embodiment_cfg
import positronic.cfg.hardware.roboarm as roboarm_cfg
from pimm.tests.testing import MockClock, wire_call
from positronic import geom, keys, telemetry, wire
from positronic.cfg.eval.real import yam as yam_eval
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.roboarm import RobotStatus, command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm import yam as yam_package
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.models import (
    GRIPPER_SITE,
    YAM_BASE_IN_EARLIER_BASE,
    YAM_FINGER_JOINT_NAMES,
    YAM_GRASP_SITE_FRAME,
    YAM_GRIPPER_BODIES,
    YAM_JOINT_NAMES,
    YAM_MJCF_PATH,
    bundled_yam_model,
)
from positronic.drivers.roboarm.tests.earlier_yam_model import EARLIER_MODEL_POSES, SAME_POSE_M, SAME_POSE_RAD
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.drivers.roboarm.yam import driver as yam
from positronic.drivers.roboarm.yam import kinematics as yam_kinematics
from positronic.drivers.roboarm.yam.compensation import I2RT_COMPENSATION, Compensation, FrictionFade
from positronic.drivers.roboarm.yam.grasp import DEFAULT_GRASP, Grasp, GraspTuning
from positronic.drivers.roboarm.yam.kinematics import IK_POS_TOL, YamKinematics
from positronic.drivers.roboarm.yam.stream import UNLIMITED_STREAM, Box, StreamTuning
from positronic.drivers.utils import RecoveryOutcome
from positronic.eval import Embodiment, Task
from positronic.eval import keys as eval_keys
from positronic.policy.base import Policy, PolicyRun, Step
from positronic.policy.harness import Harness, Rollout
from positronic.simulator.amazon_abc import mapping as abc_mapping
from positronic.telemetry_keys import ATTR_COMMAND_SYNC, SPAN_DRIVER_COMMAND
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter
from positronic.utils import package_assets_path

PARK = np.zeros(6)
RAISED = np.array([0.0, 1.047, 1.047, 0.0, 0.0, 0.0])
DEFAULT_TUNING = yam.PARK_SETTLE
MAX_STREAMED_STEP = yam._Arm._MAX_STREAMED_JOINT_SPEED_RAD_S / yam._CONTROL_HZ
OPEN, CLOSED = 0.0, 1.0
_GRIP_TOL = 0.05
# The compensation of the yambox station
STATION_GRAVITY_COMP = [1.0, 0.96, 1.041, 0.994, 0.944, 1.0]
STATION_EE_MASS = 0.925
STATION_COULOMB_FRICTION = [0.0, 0.85, 1.0, 0.04, 0.07, 0.0]
STATION_COMPENSATION = Compensation(
    gravity_comp_factor=STATION_GRAVITY_COMP,
    ee_mass=STATION_EE_MASS,
    use_coulomb_friction=True,
    coulomb_friction=STATION_COULOMB_FRICTION,
)
STATION_FADE = FrictionFade(zero_below_rad_s=0.01, full_from_rad_s=0.02)
STATION_FADE_META = {'zero_below_rad_s': 0.01, 'full_from_rad_s': 0.02}  # how the arm meta records it
# The joint ranges of the i2rt YAM arm model, and the limits an i2rt chain reports: those ranges widened by
# 0.15 rad (i2rt get_robot.py:196).
I2RT_YAM_RANGES = np.array([
    [-2.61799, 3.14159],
    [-8.88178e-16, 3.66519],
    [0.0, 3.14159],
    [-1.69297, 1.5708],
    [-1.5708, 1.5708],
    [-2.0944, 2.0944],
])
I2RT_YAM_LIMITS = I2RT_YAM_RANGES + np.array([-0.15, 0.15])
I2RT_GRAVITY_COMP = [1.0, 1.1, 1.1, 1.2, 1.0, 1.0]  # i2rt's own factors for the YAM arm
I2RT_COULOMB_FRICTION = [0.3, 0.3, 0.3, 0.06, 0.06, 0.06]  # i2rt's own Coulomb friction for the YAM arm, in Nm
# The arm meta of a chain that runs that compensation, and of one that runs i2rt's own
STATION_ARM_META = {
    roboarm_keys.GRAVITY_COMP_FACTOR: [*STATION_GRAVITY_COMP, 1.0],
    roboarm_keys.EE_MASS: STATION_EE_MASS,
    roboarm_keys.USE_COULOMB_FRICTION: True,
    roboarm_keys.COULOMB_FRICTION: [*STATION_COULOMB_FRICTION, 0.0],
    roboarm_keys.COULOMB_FRICTION_FADE: None,
}
I2RT_ARM_META = {
    roboarm_keys.GRAVITY_COMP_FACTOR: [*I2RT_GRAVITY_COMP, 1.0],
    roboarm_keys.EE_MASS: None,
    roboarm_keys.USE_COULOMB_FRICTION: False,
    roboarm_keys.COULOMB_FRICTION: [*I2RT_COULOMB_FRICTION, 0.0],
    roboarm_keys.COULOMB_FRICTION_FADE: None,
}


CONTACT_RAD = 1e-6
# What i2rt's control loop raises when a motor does not answer, as after an e-stop press (can_interface.py:71)
SILENT_MOTOR = AssertionError('fail to communicate with the motor 1 on can_arm at can channel can0')


class FakeControlLoop:
    """Stands for the CAN motor chain of i2rt, whose control loop runs until a cycle of ``_set_commands`` raises."""

    def __init__(self):
        self.running = True
        self.error: Exception | None = None

    def _set_commands(self, commands: list[Any]) -> list[Any]:
        if self.error is not None:
            raise self.error
        return []

    def fail(self, error: Exception) -> None:
        """Run one cycle that raises ``error``, and stop the loop as i2rt does."""
        self.error = error
        try:
            self._set_commands([])
        except Exception:
            self.running = False


class FakeYam(yam._FakeYam):
    """A ``_FakeYam`` that misses its command the two ways a real chain does.

    ``bias`` offsets every joint. ``gives_back`` is the fraction of the way from ``floats_at`` to the command
    that the chain travels. ``stops`` places the lower stops of joints 2 and 3, and a joint closer than
    ``CONTACT_RAD`` to a stop rests on it. ``speed`` is the fraction of its usual step toward each command that
    the chain takes. ``motor_chain`` stands for the CAN motor chain of i2rt, whose control loop runs until
    ``stop_loop``.
    """

    def __init__(self):
        super().__init__()
        self.bias = np.zeros(6)
        self.gives_back = 1.0
        self.floats_at = np.zeros(6)
        self.stops = np.zeros(2)
        self.speed = 1.0
        self.joint_limits = I2RT_YAM_LIMITS.copy()
        self.stuck = False
        self.targets = []
        self.released_at = []
        self.closed = False
        self.motor_chain = FakeControlLoop()

    def stop_loop(self, error: Exception | None = SILENT_MOTOR):
        """Stop the control loop as i2rt does when a cycle raises ``error``, or when a joint passes its limit for
        ``None``: the readings freeze and the commands go nowhere."""
        if error is None:
            self.motor_chain.running = False
        else:
            self.motor_chain.fail(error)
        self.stuck = True

    def command_joint_pos(self, joint_pos):
        self.targets.append(joint_pos.copy())
        if not self.stuck:
            position = joint_pos.copy()
            position[:6] += self.bias
            position[:6] = self.floats_at + self.gives_back * (position[:6] - self.floats_at)
            position[1:3] = np.maximum(position[1:3], self.stops)
            position[:6] = self._pos[:6] + self.speed * (position[:6] - self._pos[:6])
            super().command_joint_pos(position)
            on_stop = np.abs(self._pos[1:3] - self.stops) < CONTACT_RAD
            self._pos[1:3] = np.where(on_stop, self.stops, self._pos[1:3])

    def zero_torque_mode(self):
        self.released_at.append(self._pos.copy())
        super().zero_torque_mode()

    def close(self):
        assert self.released_at, 'connection closed before releasing torque'
        self.closed = True


class Site(Enum):
    """Every collaborator call the driver makes while the motors are enabled, as (port, method)."""

    CHAIN_READ = ('vendor', 'get_observations')
    CHAIN_COMMAND = ('vendor', 'command_joint_pos')
    INFO_READ = ('vendor', 'get_robot_info')
    META_EMIT = ('robot_meta', '_emit')
    ARM_META_EMIT = ('arm_meta', '_emit')
    STATE_EMIT = ('state', '_emit')
    GRIP_EMIT = ('grip', '_emit')
    COMMANDS_READ = ('commands', 'read')
    TARGET_GRIP_READ = ('target_grip', 'read')
    IDLE_PARK_READ = ('idle_park_on', 'read')
    GRIPPER_FORCE_CAP_READ = ('gripper_force_cap_n', 'read')


# Calls made after torque is released, outside the protected region.
TEARDOWN_CALLS = {('vendor', 'zero_torque_mode'), ('vendor', 'close')}


class Watch:
    """Records every collaborator call, and raises ``error`` at ``site`` once armed."""

    def __init__(self, site=None, persistent=False):
        self.site, self.persistent, self.armed = site, persistent, False
        self.error = OSError('collaborator failed')
        self.seen = set()

    def raise_at(self, call):
        self.seen.add(call)
        if self.armed and self.site is not None and call == self.site.value:
            self.armed = self.persistent
            # A fresh error per raise: raising one object again grows its traceback.
            raise type(self.error)(*self.error.args) if self.persistent else self.error


class Watched:
    """Forwards to ``target``, reporting each method call on ``port`` to ``watch`` first."""

    def __init__(self, target, port, watch):
        self._target, self._port, self._watch = target, port, watch

    def __getattr__(self, name):
        attr = getattr(self._target, name)
        if not callable(attr):
            return attr

        def call(*args, **kwargs):
            self._watch.raise_at((self._port, name))
            return attr(*args, **kwargs)

        return call


class Rig:
    def __init__(
        self,
        park_tuning=DEFAULT_TUNING,
        move_tuning=yam.MOVE_SETTLE,
        watch=None,
        park_after_idle_s=1.0,
        compensation=I2RT_COMPENSATION,
        gripper_force_cap_n=None,
        grasp_tuning=None,
        stream=UNLIMITED_STREAM,
        base_pose=None,
        driver: yam.Robot | None = None,
    ):
        self.vendor = FakeYam()
        self.commands = ManualCommandReceiver()
        self.grip = ManualCommandReceiver()
        self.idle_park_on = ManualCommandReceiver()
        self.gripper_force_cap = ManualCommandReceiver()
        self.states = RecordingEmitter()
        ports: dict[str, Any] = {
            'vendor': self.vendor,
            'commands': self.commands,
            'target_grip': self.grip,
            'idle_park_on': self.idle_park_on,
            'gripper_force_cap_n': self.gripper_force_cap,
            'state': self.states,
        }
        self.grips = RecordingEmitter()
        self.arm_metas = RecordingEmitter()
        ports |= {'grip': self.grips, 'robot_meta': RecordingEmitter(), 'arm_meta': self.arm_metas}
        if watch is not None:
            ports = {port: Watched(target, port, watch) for port, target in ports.items()}
        self.driver = driver or yam.Robot(
            connect=lambda channel, sim, compensation: ports['vendor'],
            compensation=compensation,
            park_after_idle_s=park_after_idle_s,
            park_tuning=park_tuning,
            move_tuning=move_tuning,
            grasp_tuning=grasp_tuning,
            gripper_force_cap_n=gripper_force_cap_n,
            stream=stream,
            base_pose=base_pose,
        )
        self.clock = MockClock()
        self.driver.commands._bind(ports['commands'])
        self.driver.target_grip._bind(ports['target_grip'])
        self.driver.idle_park_on._bind(ports['idle_park_on'])
        self.driver.gripper_force_cap_n._bind(ports['gripper_force_cap_n'])
        self.driver.state._bind(ports['state'], clock=self.clock)
        self.driver.grip._bind(ports['grip'], clock=self.clock)
        self.driver.robot_meta._bind(ports['robot_meta'], clock=self.clock)
        self.driver.arm_meta._bind(ports['arm_meta'], clock=self.clock)
        self.stop = StopFlag()
        self.loop = self.driver.run(self.stop, self.clock)

    def tick(self, seconds=0.01):
        deadline = self.clock.now() + seconds
        while self.clock.now() < deadline:
            wait = next(self.loop)
            if isinstance(wait, pimm.Sleep):
                self.clock.advance(wait.seconds)

    def finish(self, within_s=120.0):
        """Stop the driver and run it to its end. A blocked shutdown never ends, so it fails the test."""
        self.stop.stopped = True
        deadline = self.clock.now() + within_s
        for wait in self.loop:
            if isinstance(wait, pimm.Sleep):
                self.clock.advance(wait.seconds)
            assert self.clock.now() < deadline, 'shutdown blocked: the driver kept the arm powered'

    def ready(self):
        """Run until the start move ends."""
        while not self.states.emitted or self.states.emitted[-1][1].status == RobotStatus.BUSY:
            self.tick()

    def rest(self):
        """Run past the start move and the idle park after it, until the arm rests at the parking pose."""
        self.tick(12)
        np.testing.assert_allclose(self.vendor._pos[:6], PARK, atol=0.005)

    def raise_arm(self):
        self.ready()
        self.commands.push(command.JointPosition(RAISED))
        self.tick(0.5)
        np.testing.assert_allclose(self.vendor._pos[:6], RAISED, atol=0.005)


@pytest.fixture
def rig():
    result = Rig()
    yield result
    result.loop.close()


def test_idle_parks_once_and_a_new_command_moves_the_arm(rig, caplog):
    caplog.set_level(logging.INFO, logger=yam.__name__)
    rig.raise_arm()
    rig.tick(0.5)
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=0.005)
    rig.tick(5)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)
    parked = caplog.text.count('Arm parked')
    rig.tick(10)
    assert caplog.text.count('Arm parked') == parked
    assert not rig.vendor.released_at
    rig.raise_arm()


@pytest.mark.parametrize('object_width', [0.2, 0.6])
def test_idle_parking_preserves_an_obstructed_gripper(rig, monkeypatch, object_width):
    rig.raise_arm()
    send = rig.vendor.command_joint_pos

    def hold_object(joint_pos):
        send(joint_pos)
        rig.vendor._pos[6] = max(rig.vendor._pos[6], object_width)
        rig.vendor._vel[6] = 0.0

    monkeypatch.setattr(rig.vendor, 'command_joint_pos', hold_object)
    rig.grip.push(1.0)
    rig.tick(0.5)
    assert rig.vendor._pos[6] == pytest.approx(object_width)
    rig.tick(5)
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE
    np.testing.assert_allclose(rig.vendor.targets[-1], np.append(PARK, object_width), atol=0.005)
    assert not rig.vendor.released_at
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0], np.append(PARK, object_width), atol=0.005)


def test_repeated_identical_grip_commands_delay_parking_until_they_stop(rig):
    rig.raise_arm()
    for _ in range(600):
        rig.grip.push(0.0)
        rig.tick()
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=0.005)
    rig.tick(0.8)
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=0.005)
    rig.tick(5)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)


def test_sync_move_starts_idle_time_at_completion(world, rig):
    rig.rest()
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](rig.driver)
    wire_call(world, caller, rig.driver.sync_move)
    answer = caller(command.JointPosition(RAISED))
    while not answer.done():
        rig.tick()
    answer.result()
    rig.tick(0.8)
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=0.005)
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE
    rig.tick(5)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)


def test_arm_and_grip_commands_reset_idle_time(rig):
    rig.raise_arm()
    for _ in range(5):
        rig.commands.push(command.JointPosition(RAISED))
        rig.tick(0.5)
    rig.grip.push(0.7)
    rig.tick(0.8)
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=0.005)
    rig.tick(5)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)
    assert rig.vendor._pos[6] == pytest.approx(0.3, abs=0.005)


def test_measured_motion_does_not_reset_command_idle_time(rig):
    rig.raise_arm()
    rig.vendor._vel[:6] = 0.1
    rig.tick(5)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)


def test_disabling_idle_parking_still_parks_on_exit(rig):
    rig.driver._park_after_idle_s = None
    rig.raise_arm()
    rig.tick(60)
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=0.005)
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed


def test_an_arm_whose_idle_park_is_off_stays_where_its_last_command_left_it(rig):
    rig.raise_arm()
    rig.idle_park_on.push(False)
    rig.tick(10)
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=0.005)
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE


def test_an_idle_park_turned_on_again_parks_after_the_idle_time_counted_from_then(rig):
    rig.raise_arm()
    rig.idle_park_on.push(False)
    rig.tick(10)
    rig.idle_park_on.push(True)
    rig.tick(0.8)
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=0.005)
    rig.tick(5)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)


def test_an_idle_park_turned_off_stops_where_it_is_and_parks_once_turned_on_again(rig):
    rig.raise_arm()
    rig.tick(1.5)  # one second into the park
    rig.idle_park_on.push(False)
    rig.tick(0.1)
    stopped_at = rig.vendor._pos[:6].copy()
    rig.tick(10)
    np.testing.assert_allclose(rig.vendor._pos[:6], stopped_at, atol=0.005)
    assert not np.allclose(stopped_at, PARK, atol=0.05) and not np.allclose(stopped_at, RAISED, atol=0.05)
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE
    rig.idle_park_on.push(True)
    rig.tick(0.8)
    np.testing.assert_allclose(rig.vendor._pos[:6], stopped_at, atol=0.005)
    rig.tick(5)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)


def test_a_parked_arm_does_not_park_again_when_its_idle_park_turns_on(rig):
    rig.vendor.bias[:] = 0.01  # a park corrects for the bias, so a second park sends targets the hold does not
    rig.rest()
    sent = len(rig.vendor.targets)
    held = rig.vendor.targets[-1].copy()
    rig.idle_park_on.push(False)
    rig.tick(0.1)
    rig.idle_park_on.push(True)
    rig.tick(10)
    np.testing.assert_allclose(rig.vendor.targets[sent:], [held] * (len(rig.vendor.targets) - sent), atol=1e-9)


def test_an_idle_park_left_on_parks_after_the_idle_time(rig):
    rig.raise_arm()
    rig.idle_park_on.push(True)
    rig.tick(5)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)


def test_an_arm_whose_idle_park_is_off_still_parks_on_exit(rig):
    rig.raise_arm()
    rig.idle_park_on.push(False)
    rig.tick(10)
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed


def test_the_start_raises_the_arm_and_opens_the_gripper(rig):
    rig.vendor._pos[6] = 0.4
    rig.ready()
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)
    assert rig.vendor._pos[6] == pytest.approx(1.0, abs=0.005)  # the chain's 1 is open


def test_an_arm_left_alone_after_the_start_parks_after_the_idle_time(rig):
    rig.ready()
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)
    rig.tick(5)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)


def test_an_arm_that_cannot_reach_the_start_pose_reads_error_and_takes_commands(rig, caplog):
    rig.vendor.stuck = True
    rig.ready()
    assert 'did not reach the start pose' in caplog.text
    assert rig.states.emitted[-1][1].status == RobotStatus.ERROR
    rig.vendor.stuck = False
    rig.commands.push(command.JointPosition(RAISED))
    rig.tick(0.5)
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=0.005)


def test_shutdown_preserves_the_gripper(rig):
    rig.raise_arm()
    rig.grip.push(0.6)
    rig.tick(0.5)
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0], np.append(PARK, 0.4), atol=0.005)


# A bench chain: a correction lands about two thirds of the way, and joints 2-4 float 66 mrad above the stops.
GIVES_BACK = 0.65
FLOATS_AT = np.array([0.0, 0.066, 0.066, 0.066, 0.0, 0.0])
MAX_CORRECTION = DEFAULT_TUNING.max_correction_rad


def _asked(rig):
    return np.array([target[:6] for target in rig.vendor.targets])


def test_parking_closes_a_steady_servo_gap_before_releasing(rig):
    rig.raise_arm()
    rig.vendor.bias = np.array([0.0, 0.01, 0.025, 0.025, 0.0, 0.0])
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert np.min(_asked(rig)) >= -MAX_CORRECTION
    assert rig.vendor.closed


def test_a_chain_that_gives_back_part_of_a_correction_still_lands_on_its_stops(rig):
    """Corrections from the latest gap alone oscillate by about 14 mrad on this chain and never land."""
    rig.raise_arm()
    rig.vendor.gives_back = GIVES_BACK
    rig.vendor.floats_at = FLOATS_AT
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=DEFAULT_TUNING.tolerance_rad)
    assert rig.vendor.closed


def test_a_gap_wider_than_the_correction_bound_keeps_the_arm_powered(rig, caplog):
    rig.raise_arm()
    rig.vendor.bias = np.array([0.0, 0.0, 0.12, 0.0, 0.0, 0.0])
    rig.stop.stopped = True
    rig.tick(30)
    assert 'Parking failed; arm still powered' in caplog.text
    assert not rig.vendor.released_at
    assert np.min(_asked(rig)) >= -MAX_CORRECTION


def _block_joints_2_and_3_at(rig, rad):
    """Put an object under the arm, which stops joints 2 and 3 at ``rad`` on their way down to the parking pose."""
    rig.vendor.stops = np.array([rad, rad])


def test_an_idle_park_that_stops_against_an_object_holds_there_reads_error_and_pushes_no_harder(rig, caplog):
    rig.raise_arm()
    _block_joints_2_and_3_at(rig, 0.3)
    sent = len(rig.vendor.targets)
    rig.tick(20)
    stopped_at = rig.vendor._pos[:6].copy()
    np.testing.assert_allclose(stopped_at[1:3], [0.3, 0.3], atol=0.005)
    assert np.min(_asked(rig)[sent:]) >= 0.0  # no reference past the parking pose
    np.testing.assert_allclose(rig.vendor.targets[-1][:6], stopped_at, atol=0.005)
    assert rig.states.emitted[-1][1].status == RobotStatus.ERROR
    assert 'something blocks it' in caplog.text
    assert not rig.vendor.released_at


def test_a_ready_call_takes_an_arm_whose_park_stopped_to_the_start_pose(world, rig):
    rig.raise_arm()
    _block_joints_2_and_3_at(rig, 0.3)
    rig.tick(20)
    _block_joints_2_and_3_at(rig, 0.0)  # the operator takes the object away
    answer = _readier(world, rig)(None)
    _until_answered(rig, answer)
    answer.result()
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE
    rig.tick(5)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)


def test_a_ready_call_on_an_arm_that_parked_answers_with_no_move(world, rig):
    rig.rest()
    sent = len(rig.vendor.targets)
    answer = _readier(world, rig)(None)
    _until_answered(rig, answer)
    answer.result()
    np.testing.assert_allclose(_asked(rig)[sent:], np.zeros((len(rig.vendor.targets) - sent, 6)), atol=0.005)


def test_an_object_at_the_edge_of_the_largest_correction_gets_no_correction(rig, caplog):
    rig.raise_arm()
    _block_joints_2_and_3_at(rig, MAX_CORRECTION + DEFAULT_TUNING.tolerance_rad)
    sent = len(rig.vendor.targets)
    rig.tick(20)
    assert np.min(_asked(rig)[sent:]) >= 0.0  # no reference past the parking pose
    assert rig.states.emitted[-1][1].status == RobotStatus.ERROR
    assert 'something blocks it' in caplog.text


def test_a_gap_the_largest_correction_still_closes_is_corrected_and_not_taken_for_an_object(rig, caplog):
    rig.raise_arm()
    rig.vendor.bias = np.array([0.0, 0.0, MAX_CORRECTION + DEFAULT_TUNING.tolerance_rad / 2, 0.0, 0.0, 0.0])
    rig.tick(20)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=DEFAULT_TUNING.tolerance_rad)
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE
    assert 'something blocks it' not in caplog.text


def test_a_bench_with_a_wider_gap_is_tuned_not_edited():
    rig = Rig(dataclasses.replace(DEFAULT_TUNING, max_correction_rad=0.2))
    rig.raise_arm()
    rig.vendor.bias = np.array([0.0, 0.0, 0.12, 0.0, 0.0, 0.0])
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed


class NoisyReadings:
    """Readings of a still chain, with a velocity spike on every other read and joint 1 alternating by
    ``wobble_rad``."""

    def __init__(self, rig, monkeypatch, *, spike_rad_s=0.0, wobble_rad=0.0):
        self.read, self.spike_rad_s, self.wobble_rad, self.reads = (
            rig.vendor.get_observations,
            spike_rad_s,
            wobble_rad,
            0,
        )
        monkeypatch.setattr(rig.vendor, 'get_observations', self)

    def __call__(self):
        obs = self.read()
        self.reads += 1
        sign = 1.0 if self.reads % 2 else -1.0
        obs[yam._JOINT_VEL] = obs[yam._JOINT_VEL] + (self.spike_rad_s if sign > 0 else 0.0)
        obs[yam._JOINT_POS][0] += sign * self.wobble_rad / 2
        return obs


def test_velocity_spikes_at_rest_do_not_stop_a_park(monkeypatch):
    """A real chain reports speed spikes of 0.1-0.3 rad/s at rest."""
    rig = Rig()
    rig.raise_arm()
    NoisyReadings(rig, monkeypatch, spike_rad_s=0.3)
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed


@pytest.mark.parametrize(
    ('min_ramp_s', 'still_time_s'), [(DEFAULT_TUNING.min_ramp_s, DEFAULT_TUNING.still_time_s), (4.0, 1.0)]
)
def test_the_shortest_ramp_and_the_still_window_are_tuned_per_arm(min_ramp_s, still_time_s):
    tuning = dataclasses.replace(DEFAULT_TUNING, min_ramp_s=min_ramp_s, still_time_s=still_time_s)
    rig = Rig(tuning)
    rig.raise_arm()
    stopped = rig.clock.now()
    rig.finish()
    ramp_s = max(min_ramp_s, float(np.max(RAISED)) / tuning.max_speed_rad_s)
    assert ramp_s + still_time_s <= rig.clock.now() - stopped < ramp_s + still_time_s + 0.5
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)


@pytest.mark.parametrize(('still_position_rad', 'parks'), [(DEFAULT_TUNING.still_position_rad, False), (0.005, True)])
def test_an_arm_with_noisy_position_readings_is_tuned_not_edited(monkeypatch, still_position_rad, parks):
    rig = Rig(dataclasses.replace(DEFAULT_TUNING, still_position_rad=still_position_rad))
    rig.raise_arm()
    NoisyReadings(rig, monkeypatch, wobble_rad=0.003)
    if parks:
        rig.finish()
        np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    else:
        rig.stop.stopped = True
        rig.tick(30)
        assert not rig.vendor.released_at


@pytest.mark.parametrize(('grip_tolerance', 'arrives'), [(yam.MOVE_SETTLE.grip_tolerance, False), (0.1, True)])
def test_an_arm_whose_fingers_read_off_is_tuned_not_edited(world, monkeypatch, grip_tolerance, arrives):
    rig = Rig(move_tuning=dataclasses.replace(yam.MOVE_SETTLE, grip_tolerance=grip_tolerance))
    rig.rest()
    read = rig.vendor.get_observations

    def fingers_read_off():
        obs = read()
        obs[yam._GRIPPER_POS] = obs[yam._GRIPPER_POS] - 0.08
        return obs

    monkeypatch.setattr(rig.vendor, 'get_observations', fingers_read_off)
    answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
    _until_answered(rig, answer)
    if arrives:
        answer.result()
    else:
        with pytest.raises(DeviceFault) as answered:
            answer.result()
        assert answered.value.kind is FaultKind.ARM
        assert isinstance(answered.value.__cause__, TimeoutError)
    rig.loop.close()


def test_the_hardware_configs_give_each_arm_its_own_tuning():
    wide = dataclasses.replace(DEFAULT_TUNING, max_correction_rad=0.2)
    slow = dataclasses.replace(yam.MOVE_SETTLE, max_speed_rad_s=0.2)
    arm = roboarm_cfg.yam.override(**{
        'park_tuning.max_correction_rad': 0.2,
        'move_tuning.max_speed_rad_s': 0.2,
    }).instantiate()
    assert (arm._park_tuning, arm._move_tuning) == (wide, slow)
    bimanual = embodiment_cfg.yam_bimanual.override(
        cameras={}, **{'park_tuning.left.max_correction_rad': 0.2, 'move_tuning.right.max_speed_rad_s': 0.2}
    )
    arms = [system for system in bimanual.instantiate().control_systems if isinstance(system, yam.Robot)]
    assert [(arm._park_tuning, arm._move_tuning) for arm in arms] == [(wide, yam.MOVE_SETTLE), (DEFAULT_TUNING, slow)]


def test_the_bimanual_embodiment_states_a_frame_for_each_pose_signal_of_both_arms():
    static_meta = embodiment_cfg.yam_bimanual.override(cameras={}).instantiate().static_meta
    frames = ee_frames({**static_meta, roboarm_keys.URDF: bundled_yam_model()[roboarm_keys.URDF]})
    assert set(frames) == set(static_meta[eval_keys.POSE_SIGNALS])
    for side in (keys.LEFT_ARM, keys.RIGHT_ARM):
        assert frames[f'{keys.ROBOT_STATE}.{side}{keys.EE_POSE_SUFFIX}'].site == GRIPPER_SITE
        assert frames[f'{keys.ROBOT_COMMAND}.{side}{keys.POSE_SUFFIX}'].site == GRIPPER_SITE


def test_the_yambox_stream_places_the_plate_and_the_table_of_the_station_in_its_world_frame():
    plate, table = roboarm_cfg.yambox_stream.instantiate().obstacles
    # The feet stand at z 0.3125 on a plate 23.5 mm thick, and the table top is level with the bottom of the plate
    np.testing.assert_allclose([plate.lower, plate.upper], [[0.07, -0.38, 0.289], [0.34, 0.38, 0.3125]], atol=1e-9)
    np.testing.assert_allclose(table.lower[:2], [0.07, -0.585], atol=1e-9)
    np.testing.assert_allclose(table.upper, [1.47, 0.615, 0.289], atol=1e-9)


def test_the_yambox_station_streams_with_its_stream_and_the_other_bimanual_yams_with_the_speed_cap_alone():
    assert embodiment_cfg.yam_bimanual_yambox.kwargs['stream'].instantiate() == roboarm_cfg.yambox_stream.instantiate()
    assert embodiment_cfg.yam_bimanual.kwargs['stream'].instantiate() == UNLIMITED_STREAM


# The height of the arm-base frame of each bimanual embodiment under the earlier model.
EARLIER_MOUNT_Z = [(embodiment_cfg.yam_bimanual, 0.311), (embodiment_cfg.yam_bimanual_yambox, 0.322)]
# The 7 µm between the two models moves an IK answer by less than this.
SAME_JOINTS_RAD = 3e-4


def _earlier_world_poses(embodiment, earlier_z):
    """``(mount, q, pose)`` per arm and per earlier pose: ``pose`` is the world pose the earlier model reported."""
    mounts = embodiment.override(cameras={}).instantiate().static_meta[eval_keys.MOUNTS]
    for mount in mounts.values():
        earlier_mount = geom.Transform3D(np.array([*mount[:2], earlier_z]))
        for q, translation, quat in EARLIER_MODEL_POSES:
            pose = earlier_mount * geom.Transform3D(np.array(translation), geom.Rotation.from_quat(quat))
            yield geom.Transform3D(np.array(mount)), np.array(q), pose


@pytest.mark.parametrize('embodiment, earlier_z', EARLIER_MOUNT_Z, ids=['default', 'yambox'])
def test_each_bimanual_yam_reports_the_ee_pose_that_the_earlier_model_reported(embodiment, earlier_z):
    kinematics = YamKinematics()
    for mount, q, earlier in _earlier_world_poses(embodiment, earlier_z):
        reported = mount * kinematics.fk(q)
        assert np.linalg.norm(reported.translation - earlier.translation) < SAME_POSE_M
        assert (reported.rotation.inv * earlier.rotation).angle < SAME_POSE_RAD


@pytest.mark.parametrize('embodiment, earlier_z', EARLIER_MOUNT_Z, ids=['default', 'yambox'])
def test_each_bimanual_yam_solves_an_earlier_pose_to_the_joints_that_the_earlier_model_reached_it_at(
    embodiment, earlier_z
):
    kinematics = YamKinematics()
    for mount, q, earlier in _earlier_world_poses(embodiment, earlier_z):
        start = np.clip(q + 0.05, kinematics.lower, kinematics.upper)
        solved = kinematics.ik(mount.inv * earlier, start, kinematics.lower, kinematics.upper)
        assert solved is not None
        assert np.max(np.abs(solved - q)) < SAME_JOINTS_RAD


def test_the_yam_legacy_frame_is_the_grasp_site_of_the_earlier_model():
    """``grasp_site`` of the earlier model, at the first joints of ``EARLIER_MODEL_POSES``."""
    _, translation, quat = EARLIER_MODEL_POSES[0]
    grasp_site = geom.Transform3D(
        np.array([0.327502184, 0.103479486, 0.194780095]),
        geom.Rotation.from_quat([0.353978092, 0.500946103, 0.761194692, 0.210559145]),
    )
    gripper = geom.Transform3D(np.array(translation), geom.Rotation.from_quat(quat))
    np.testing.assert_allclose((gripper * YAM_GRASP_SITE_FRAME).as_matrix, grasp_site.as_matrix, atol=1e-8)


def test_at_its_base_in_the_earlier_base_the_bundled_yam_model_reports_the_earlier_poses():
    kinematics = YamKinematics()
    for q, translation, quat in EARLIER_MODEL_POSES:
        reported = YAM_BASE_IN_EARLIER_BASE * kinematics.fk(np.array(q))
        assert np.linalg.norm(reported.translation - np.array(translation)) < SAME_POSE_M
        assert (reported.rotation.inv * geom.Rotation.from_quat(quat)).angle < SAME_POSE_RAD


def test_abc_puts_the_bundled_yam_base_where_positronic_puts_it():
    np.testing.assert_array_equal(abc_mapping.BUNDLED_YAM_BASE, YAM_BASE_IN_EARLIER_BASE.translation)


def test_the_single_arm_yam_reports_and_records_the_ee_pose_that_the_earlier_model_reported():
    """The earlier single arm reported in its own base frame."""
    embodiment = embodiment_cfg.yam.instantiate()
    (robot,) = [system for system in embodiment.control_systems if isinstance(system, yam.Robot)]
    recorded = geom.Transform3D(np.array(embodiment.static_meta[eval_keys.MOUNTS][keys.JOINTS]))
    kinematics = YamKinematics()
    for q, translation, quat in EARLIER_MODEL_POSES:
        for mount in (robot.base_pose, recorded):
            reported = mount * kinematics.fk(np.array(q))
            assert np.linalg.norm(reported.translation - np.array(translation)) < SAME_POSE_M
            assert (reported.rotation.inv * geom.Rotation.from_quat(quat)).angle < SAME_POSE_RAD


def test_failed_shutdown_parking_keeps_the_arm_powered(rig, caplog):
    rig.raise_arm()
    rig.vendor.stuck = True
    rig.stop.stopped = True
    rig.tick(120)
    assert 'Parking failed; arm still powered' in caplog.text
    assert rig.states.emitted[-1][1].status == RobotStatus.ERROR
    assert not rig.vendor.closed
    assert not rig.vendor.released_at
    np.testing.assert_allclose(rig.vendor.targets[-1][:6], RAISED, atol=0.005)


def test_a_shutdown_releases_a_chain_whose_control_loop_stopped_with_no_park_and_no_hold(rig, caplog):
    rig.raise_arm()
    sent = len(rig.vendor.targets)
    rig.vendor.stop_loop()
    rig.finish()
    assert 'its motors take no commands' in caplog.text
    assert 'arm still powered' not in caplog.text
    assert len(rig.vendor.targets) == sent
    assert rig.vendor.released_at and rig.vendor.closed


def test_stop_during_a_move_answers_the_caller_and_parks(world, rig):
    rig.rest()
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](rig.driver)
    wire_call(world, caller, rig.driver.sync_move)
    answer = caller(command.JointPosition(RAISED))
    rig.tick(0.5)
    rig.finish()
    with pytest.raises(yam.MoveAbandoned):
        answer.result()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)


@pytest.mark.parametrize('timeout', [0, -1, float('inf'), float('nan')])
def test_invalid_idle_timeout_is_rejected(timeout):
    with pytest.raises(ValueError, match='park_after_idle_s'):
        yam.Robot(park_after_idle_s=timeout)


def test_parking_from_zero_still_measures_the_gap_after_commanding_the_target(rig):
    rig.rest()
    rig.vendor.bias = np.array([0.0, 0.01, 0.025, 0.025, 0.0, 0.0])
    sent = len(rig.vendor.targets)
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert np.min(_asked(rig)[sent:]) < 0.0


def test_ordinary_move_can_arrive_with_an_error_that_parking_closes(world, rig):
    rig.rest()
    rig.vendor.bias = np.array([0.0, 0.01, 0.0, 0.0, 0.0, 0.0])
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](rig.driver)
    wire_call(world, caller, rig.driver.sync_move)
    answer = caller(command.JointPosition(RAISED))
    rig.tick(3.5)
    assert answer.done()
    answer.result()
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE
    np.testing.assert_array_equal(rig.vendor.targets[-1][:6], RAISED)
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)


def _sync_caller(world, rig):
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](rig.driver)
    wire_call(world, caller, rig.driver.sync_move)
    return caller


def _until_answered(rig, answer, within_s=60.0):
    deadline = rig.clock.now() + within_s
    while not answer.done():
        assert rig.clock.now() < deadline, 'the move was never answered'
        rig.tick()


def test_a_blocking_move_opens_the_gripper_and_keeps_it_open(world, rig):
    rig.raise_arm()
    rig.grip.push(0.8)
    rig.tick(0.5)
    assert rig.vendor._pos[6] == pytest.approx(0.2, abs=0.005)
    answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
    _until_answered(rig, answer)
    answer.result()
    rig.tick(0.5)
    assert rig.vendor._pos[6] == pytest.approx(1.0, abs=0.005)  # the chain's 1 is open
    assert rig.vendor.targets[-1][6] == pytest.approx(1.0)


def test_a_move_the_servo_holds_short_of_its_tolerance_settles_onto_its_target(world, rig):
    """The servo holds joint 3 short by 28.5 mrad, past the 20 mrad tolerance."""
    rig.rest()
    rig.vendor.bias = np.array([0.0, 0.0, -0.0285, 0.0, 0.0, 0.0])
    answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
    _until_answered(rig, answer)
    answer.result()
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE


@pytest.mark.parametrize('distance', [0.5, 1.047, 2.0])
def test_a_blocking_move_is_paced_by_the_distance_it_travels(world, rig, monkeypatch, distance):
    rig.rest()
    target = np.array([0.0, distance, distance, 0.0, 0.0, 0.0])
    commands = []
    send = rig.vendor.command_joint_pos

    def record(joint_pos):
        commands.append((rig.clock.now(), joint_pos[:6].copy()))
        send(joint_pos)

    monkeypatch.setattr(rig.vendor, 'command_joint_pos', record)
    started = rig.clock.now()
    answer = _sync_caller(world, rig)(command.JointPosition(target))
    _until_answered(rig, answer)
    answer.result()
    times = np.array([time for time, _ in commands])
    targets = np.array([target for _, target in commands])
    speed = yam.MOVE_SETTLE.max_speed_rad_s
    assert np.all(np.abs(np.diff(targets, axis=0)) <= speed * np.diff(times)[:, None] + 1e-10)
    assert rig.clock.now() - started >= distance / speed


def test_a_blocking_move_never_corrects_past_a_joint_limit(world, rig):
    rig.rest()
    rig.vendor.bias = np.array([0.0, 0.03, 0.0, 0.0, 0.0, 0.0])
    near_the_stop = np.array([0.0, 0.01, 1.0, 0.0, 0.0, 0.0])
    sent = len(rig.vendor.targets)
    answer = _sync_caller(world, rig)(command.JointPosition(near_the_stop))
    _until_answered(rig, answer)
    with pytest.raises(DeviceFault) as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, TimeoutError)
    assert min(target[1] for target in rig.vendor.targets[sent:]) >= I2RT_YAM_RANGES[1, 0] - 1e-12


def test_a_streamed_target_one_tick_of_travel_away_reaches_the_chain_unchanged_and_uncorrected(rig):
    rig.rest()
    rig.vendor.bias = np.array([0.0, 0.0, -0.0285, 0.0, 0.0, 0.0])
    target = np.array([0.0, MAX_STREAMED_STEP, MAX_STREAMED_STEP / 2, 0.0, -MAX_STREAMED_STEP, 0.0])
    rig.commands.push(command.JointPosition(target))
    rig.tick()
    # The cap can trim ~1e-16 rad: the mock clock's elapsed time carries float rounding.
    np.testing.assert_allclose(rig.vendor.targets[-1][:6], target, rtol=0, atol=1e-12)
    sent = len(rig.vendor.targets)
    rig.tick(0.5)  # inside the rig's one-second idle limit, so no park takes over
    assert all(np.array_equal(asked, target) for asked in _asked(rig)[sent:])


def test_a_far_streamed_target_is_approached_in_a_line_at_the_speed_cap(rig):
    rig.rest()
    sent = len(rig.vendor.targets)
    rig.commands.push(command.JointPosition(RAISED))
    rig.tick(0.5)
    asked = _asked(rig)[sent - 1 :]
    steps = np.max(np.abs(np.diff(asked, axis=0)), axis=1)
    assert steps[0] == pytest.approx(MAX_STREAMED_STEP)
    assert np.all(steps <= MAX_STREAMED_STEP * (1 + 1e-9))
    np.testing.assert_array_equal(asked[:, 1], asked[:, 2])
    assert not asked[:, [0, 3, 4, 5]].any()
    np.testing.assert_array_equal(asked[-1], RAISED)


def test_a_late_tick_moves_the_streamed_target_no_faster_than_the_cap(rig, monkeypatch):
    rig.rest()
    sent_at = []
    command_joint_pos = rig.vendor.command_joint_pos

    def timed(joint_pos):
        sent_at.append(rig.clock.now())
        command_joint_pos(joint_pos)

    monkeypatch.setattr(rig.vendor, 'command_joint_pos', timed)
    rig.commands.push(command.JointPosition(RAISED))
    rig.tick(0.05)
    rig.clock.advance(0.0095)  # the loop wakes 9.5 ms late, and its next tick comes 0.5 ms later
    rig.tick(0.05)
    steps = np.max(np.abs(np.diff(_asked(rig)[-len(sent_at) :], axis=0)), axis=1)
    assert np.all(steps <= yam._Arm._MAX_STREAMED_JOINT_SPEED_RAD_S * np.diff(sent_at) + 1e-12)


def test_a_stalled_loop_moves_the_streamed_target_one_tick_at_most_when_it_wakes(rig):
    rig.rest()
    rig.commands.push(command.JointPosition(RAISED))
    rig.tick(0.05)
    sent = len(rig.vendor.targets)
    rig.clock.advance(0.2)  # the loop stalls for twenty ticks
    rig.tick()
    asked = _asked(rig)[sent - 1 :]
    assert np.max(np.abs(np.diff(asked, axis=0))) <= MAX_STREAMED_STEP * (1 + 1e-9)


# A joint step between two commands of a 15 Hz policy, which the cap must pass before the next command
POLICY_STEP_RAD, POLICY_HZ = 0.12, 15.0


def test_the_speed_cap_lands_a_policy_step_before_the_next_command(rig):
    rig.raise_arm()
    target = RAISED + np.array([0.0, 0.0, 0.0, POLICY_STEP_RAD, 0.0, 0.0])
    rig.commands.push(command.JointPosition(target))
    rig.tick(1 / POLICY_HZ)
    np.testing.assert_array_equal(rig.vendor.targets[-1][:6], target)


@pytest.mark.parametrize(
    'past_the_range',
    [
        command.JointPosition(RAISED + np.array([0.0, 0.0, 0.0, 3.0, 0.0, -3.0])),
        command.JointDelta(np.array([0.0, 0.0, 0.0, 3.0, 0.0, -3.0])),
    ],
)
def test_a_streamed_target_past_the_joint_range_stops_at_the_limit(rig, past_the_range):
    rig.raise_arm()
    sent = len(rig.vendor.targets)
    rig.commands.push(past_the_range)
    rig.tick(0.9)
    asked = _asked(rig)[sent:]
    assert np.all((asked >= I2RT_YAM_RANGES[:, 0] - 1e-12) & (asked <= I2RT_YAM_RANGES[:, 1] + 1e-12))
    assert asked[-1][3] == pytest.approx(I2RT_YAM_RANGES[3, 1])
    assert asked[-1][5] == pytest.approx(I2RT_YAM_RANGES[5, 0])


def test_the_joint_range_is_the_range_of_the_i2rt_arm_model():
    rig = Rig(park_after_idle_s=10.0)
    rig.raise_arm()
    for side, past in ((0, I2RT_YAM_RANGES[:, 0] - 0.5), (1, I2RT_YAM_RANGES[:, 1] + 0.5)):
        rig.commands.push(command.JointPosition(past))
        rig.tick(2.0)
        np.testing.assert_allclose(_asked(rig)[-1], I2RT_YAM_RANGES[:, side], atol=1e-12)
    rig.loop.close()


def test_a_cartesian_target_that_needs_joint_4_below_minus_half_pi_reaches_the_chain(rig):
    rig.raise_arm()
    wrist_down = RAISED.copy()
    wrist_down[3] = -1.62  # past -pi/2, inside the -1.69297 of the i2rt arm model
    rig.commands.push(command.CartesianPosition(YamKinematics().fk(wrist_down)))
    rig.tick(0.9)
    np.testing.assert_allclose(_asked(rig)[-1], wrist_down, atol=1e-6)


def _stream_poses(rig, poses):
    """Push one Cartesian target a tick, and return the joints the chain was asked for meanwhile."""
    sent = len(rig.vendor.targets)
    for pose in poses:
        rig.commands.push(command.CartesianPosition(pose))
        rig.tick()
    return _asked(rig)[sent:]


def _line(start: np.ndarray, end: np.ndarray, rotation: geom.Rotation, seconds: float) -> list[geom.Transform3D]:
    ticks = int(seconds * yam._CONTROL_HZ)
    return [geom.Transform3D(start + (end - start) * (i + 1) / ticks, rotation) for i in range(ticks)]


class _GripperMesh:
    """Each vertex of the gripper meshes of the YAM MJCF, with the fingers closed and open."""

    def __init__(self):
        self._model = mujoco.MjModel.from_xml_path(package_assets_path(YAM_MJCF_PATH))
        self._data = mujoco.MjData(self._model)
        body = mujoco.mjtObj.mjOBJ_BODY
        self._geoms = [
            g
            for g in range(self._model.ngeom)
            if self._model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            and mujoco.mj_id2name(self._model, body, self._model.geom_bodyid[g]) in YAM_GRIPPER_BODIES
        ]

    def at(self, q: np.ndarray) -> np.ndarray:
        """The vertices at arm joints ``q``, in the arm-base frame."""
        model, data = self._model, self._data
        vertices = []
        for open_share in (0.0, 1.0):
            data.qpos[:] = 0.0
            for name, value in zip(YAM_JOINT_NAMES, q, strict=True):
                data.qpos[model.joint(name).qposadr.item()] = value
            for name in YAM_FINGER_JOINT_NAMES:
                data.qpos[model.joint(name).qposadr.item()] = open_share * model.joint(name).range[1]
            mujoco.mj_kinematics(model, data)
            for g in self._geoms:
                first, count = model.mesh_vertadr[model.geom_dataid[g]], model.mesh_vertnum[model.geom_dataid[g]]
                mesh = model.mesh_vert[first : first + count]
                vertices.append(mesh @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
        return np.vstack(vertices)


@functools.cache
def _gripper_mesh() -> _GripperMesh:
    return _GripperMesh()


def _gripper_heights(joints, boxes=None, base=geom.Transform3D.identity) -> np.ndarray:
    """How far the lowest vertex of the gripper meshes over a box of ``boxes`` (the table) is above the top of that
    box, at each of ``joints``."""
    heights = []
    for q in joints:
        x, y, z = (_gripper_mesh().at(q) @ base.rotation.as_rotation_matrix.T + base.translation).T
        over = [
            (b, (b.lower[0] <= x) & (x <= b.upper[0]) & (b.lower[1] <= y) & (y <= b.upper[1]))
            for b in boxes or (TABLE,)
        ]
        heights.append(min((z[inside] - b.upper[2]).min(initial=np.inf) for b, inside in over))
    return np.array(heights)


def test_a_cartesian_stream_past_the_end_of_joint_1_holds_joint_1_at_its_limit_and_never_turns_it_back(rig):
    rig.ready()
    kinematics = YamKinematics()
    start = kinematics.fk(RAISED)
    poses = _line(start.translation, np.array([0.3, 0.0, 0.25]), start.rotation, 2.0)
    for degrees in np.linspace(0.0, -200.0, 700):  # around the base to the right, past the end of joint 1
        turn = geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.radians(degrees)]))
        poses.append(geom.Transform3D(turn(np.array([0.3, 0.0, 0.25])), turn * start.rotation))
    asked = _stream_poses(rig, poses)
    lowest = I2RT_YAM_RANGES[0, 0]
    assert asked[-1][0] == pytest.approx(lowest, abs=1e-6)
    assert np.all(np.diff(asked[:, 0]) <= 1e-9), 'joint 1 turned back toward its other end'


def test_a_cartesian_stream_above_the_arm_follows_the_target_with_no_jump_to_another_posture(rig):
    rig.ready()
    kinematics = YamKinematics()
    up_and_forward = geom.Rotation.from_rotvec(np.array([0.0, -np.pi / 3, 0.0])) * kinematics.fk(RAISED).rotation
    start, end = np.array([0.10, -0.25, 0.60]), np.array([0.10, 0.25, 0.60])
    _stream_poses(
        rig,
        _line(kinematics.fk(RAISED).translation, start, up_and_forward, 3.0)
        + [geom.Transform3D(start, up_and_forward)] * 100,
    )
    sweep = _line(start, end, up_and_forward, 5.0)
    asked = _stream_poses(rig, sweep)
    gaps = [
        np.linalg.norm(kinematics.fk(q).translation - pose.translation) for q, pose in zip(asked, sweep, strict=True)
    ]
    assert max(gaps) < 0.02


def test_a_capped_acceleration_starts_and_stops_a_followed_cartesian_move_within_the_cap():
    accel = 25.0
    rig = Rig(park_after_idle_s=60.0, stream=StreamTuning(max_joint_accel_rad_s2=accel))
    rig.ready()
    sent = len(rig.vendor.targets)
    start = YamKinematics().fk(RAISED)
    there = geom.Transform3D(start.translation + np.array([0.0, 0.30, -0.10]), start.rotation)  # a 32 cm jump
    asked = _stream_poses(rig, [there] * 150)
    asked = np.vstack([_asked(rig)[sent - 1], asked])
    speeds = np.diff(asked, axis=0) * yam._CONTROL_HZ
    assert np.max(np.abs(np.diff(speeds, axis=0))) <= accel / yam._CONTROL_HZ * (1 + 1e-6)
    assert np.linalg.norm(YamKinematics().fk(asked[-1]).translation - there.translation) < 0.002
    rig.loop.close()


def test_a_streamed_joint_target_keeps_the_speed_cap_alone_under_an_acceleration_cap():
    rig = Rig(stream=StreamTuning(max_joint_accel_rad_s2=1.0))
    rig.rest()
    sent = len(rig.vendor.targets)
    rig.commands.push(command.JointPosition(RAISED))
    rig.tick(0.2)
    first = _asked(rig)[sent] - _asked(rig)[sent - 1]
    assert np.max(np.abs(first)) == pytest.approx(MAX_STREAMED_STEP, rel=1e-6)
    rig.loop.close()


def _in_the_right_arm_frame(box: Box) -> Box:
    """``box``, given in the world frame of the yambox station, in the arm-base frame of its right arm."""
    x, y, z = roboarm_cfg.YAMBOX_FEET
    foot = np.array([x, -y, z])
    lower_x, lower_y, lower_z = (np.asarray(box.lower) - foot).tolist()
    upper_x, upper_y, upper_z = (np.asarray(box.upper) - foot).tolist()
    return Box((lower_x, lower_y, lower_z), (upper_x, upper_y, upper_z))


PLATE, TABLE = (_in_the_right_arm_frame(box) for box in roboarm_cfg.yambox_stream.instantiate().obstacles)
MARGIN_M = 0.01
ABOVE_THE_TABLE = StreamTuning(obstacles=(TABLE,), obstacle_margin_m=MARGIN_M)
# The gripper of a followed target rests this near it
FOLLOW_TOL_M = 0.001
# A followed step, a park, a start move or a blocking move may take the gripper this much below the margin
RAMP_TOL_M = 0.003


def test_a_cartesian_target_below_the_table_takes_the_gripper_to_the_margin_above_it_and_no_lower():
    rig = Rig(park_after_idle_s=10.0, stream=ABOVE_THE_TABLE)
    rig.ready()
    kinematics = YamKinematics()
    down = geom.Rotation.from_rotvec(np.array([0.0, np.pi / 2, 0.0])) * kinematics.fk(RAISED).rotation
    start = kinematics.fk(RAISED).translation
    below = np.array([0.35, -0.10, TABLE.upper[2] - 0.04])
    asked = _stream_poses(rig, _line(start, below, down, 3.0) + [geom.Transform3D(below, down)] * 200)
    heights = _gripper_heights(asked)
    assert heights.min() >= MARGIN_M - FOLLOW_TOL_M
    assert heights[-1] == pytest.approx(MARGIN_M, abs=FOLLOW_TOL_M)


def test_a_tilted_open_gripper_keeps_its_fingers_above_the_table():
    rig = Rig(park_after_idle_s=60.0, stream=ABOVE_THE_TABLE)
    rig.ready()
    kinematics = YamKinematics()
    start = kinematics.fk(RAISED)
    # Pointing down and tilted 45 deg about x: an open finger reaches 34 mm lower than the tool point
    down = geom.Rotation.from_rotvec(np.array([0.0, np.pi / 2, 0.0])) * start.rotation
    tilted = geom.Rotation.from_rotvec(np.array([np.pi / 4, 0.0, 0.0])) * down
    turn = (start.rotation.inv * tilted).as_rotvec
    above = np.array([0.33, -0.05, 0.10])
    turn_down = [
        geom.Transform3D(
            start.translation + (above - start.translation) * s, start.rotation * geom.Rotation.from_rotvec(turn * s)
        )
        for s in np.linspace(0.005, 1.0, 200)
    ]
    below = np.array([0.33, -0.05, TABLE.upper[2] - 0.04])
    asked = _stream_poses(rig, turn_down + _line(above, below, tilted, 1.5) + [geom.Transform3D(below, tilted)] * 100)
    heights = _gripper_heights(asked)
    assert heights.min() >= MARGIN_M - FOLLOW_TOL_M
    assert heights[-1] == pytest.approx(MARGIN_M, abs=FOLLOW_TOL_M)
    rig.loop.close()


def test_a_tilted_gripper_lowered_onto_the_table_rests_with_its_lowest_mesh_vertex_at_the_margin():
    margin = 0.002  # `yambox_stream`
    rig = Rig(park_after_idle_s=60.0, stream=StreamTuning(obstacles=(TABLE,), obstacle_margin_m=margin))
    rig.ready()
    kinematics = YamKinematics()
    start = kinematics.fk(RAISED)
    down = geom.Rotation.from_rotvec(np.array([0.0, np.pi / 2, 0.0])) * start.rotation
    tilted = (
        geom.Rotation.from_rotvec(np.radians([12.0, 0.0, 0.0]))
        * geom.Rotation.from_rotvec(np.radians([0.0, -29.0, 0.0]))
        * down
    )
    turn = (start.rotation.inv * tilted).as_rotvec
    above = np.array([0.35, -0.10, 0.10])
    turn_down = [
        geom.Transform3D(
            start.translation + (above - start.translation) * s, start.rotation * geom.Rotation.from_rotvec(turn * s)
        )
        for s in np.linspace(0.005, 1.0, 200)
    ]
    below = np.array([0.35, -0.10, TABLE.upper[2] - 0.04])
    asked = _stream_poses(rig, turn_down + _line(above, below, tilted, 1.5) + [geom.Transform3D(below, tilted)] * 150)
    assert _gripper_heights(asked[-1:])[0] == pytest.approx(margin, abs=1e-6)
    rig.loop.close()


def test_a_followed_target_whose_turn_the_wrist_cannot_reach_keeps_the_gripper_above_the_table():
    rig = Rig(park_after_idle_s=60.0, stream=dataclasses.replace(ABOVE_THE_TABLE, max_joint_accel_rad_s2=12.0))
    rig.ready()
    start = YamKinematics().fk(RAISED)
    # The wrist stops at its limits short of this turn, so the gripper reaches lower than at the target turn
    turned = geom.Rotation.from_quat(np.array([0.2171, 0.5653, -0.7902, 0.0939]))
    turn = (start.rotation.inv * turned).as_rotvec
    above, below = np.array([0.399, 0.101, 0.12]), np.array([0.399, 0.101, TABLE.upper[2] - 0.03])
    turn_down = [
        geom.Transform3D(
            start.translation + (above - start.translation) * s, start.rotation * geom.Rotation.from_rotvec(turn * s)
        )
        for s in np.linspace(0.005, 1.0, 300)
    ]
    asked = _stream_poses(rig, turn_down + _line(above, below, turned, 1.5) + [geom.Transform3D(below, turned)] * 150)
    assert _gripper_heights(asked).min() >= MARGIN_M - RAMP_TOL_M
    rig.loop.close()


def _beside_the_table(stream: StreamTuning) -> tuple[Rig, np.ndarray, np.ndarray, geom.Rotation]:
    """A rig whose gripper points down beside the table, below its top; that point, one over the table, and the turn."""
    rig = Rig(park_after_idle_s=60.0, stream=stream)
    rig.ready()
    kinematics = YamKinematics()
    down = geom.Rotation.from_rotvec(np.array([0.0, np.pi / 2, 0.0])) * kinematics.fk(RAISED).rotation
    beside = np.array([0.30, TABLE.lower[1] - 0.06, TABLE.upper[2] - 0.05])
    over = np.array([0.30, TABLE.lower[1] + 0.08, TABLE.upper[2] - 0.05])
    q_beside = kinematics.ik(geom.Transform3D(beside, down), RAISED, *I2RT_YAM_RANGES.T)
    assert q_beside is not None
    rig.commands.push(command.JointPosition(q_beside))
    rig.tick(3.0)
    return rig, beside, over, down


def test_a_followed_target_that_comes_over_the_table_from_beside_it_below_its_top_keeps_the_gripper_out_of_it():
    rig, beside, over, down = _beside_the_table(ABOVE_THE_TABLE)
    asked = _stream_poses(rig, _line(beside, over, down, 0.5) + [geom.Transform3D(over, down)] * 150)
    assert _gripper_heights(asked).min() > 0
    rig.loop.close()


def test_a_followed_step_that_the_table_raises_or_holds_moves_no_joint_faster_than_the_speed_cap():
    rig, beside, over, down = _beside_the_table(ABOVE_THE_TABLE)
    sent = len(rig.vendor.targets)
    _stream_poses(rig, _line(beside, over, down, 0.5) + [geom.Transform3D(over, down)] * 150)
    up = over + np.array([0.0, 0.0, 0.25])
    _stream_poses(rig, _line(over, up, down, 3.0) + [geom.Transform3D(up, down)] * 200)
    assert np.max(np.abs(np.diff(_asked(rig)[sent - 1 :], axis=0))) <= MAX_STREAMED_STEP * (1 + 1e-9)
    rig.loop.close()


def test_a_followed_target_that_comes_over_the_table_from_beside_it_takes_the_gripper_no_higher_than_it_asks():
    stream = StreamTuning(max_joint_accel_rad_s2=12.0, obstacles=(TABLE,), obstacle_margin_m=0.002)
    rig, beside, over, down = _beside_the_table(stream)
    kinematics = YamKinematics()
    sent = len(rig.vendor.targets)
    asked = _stream_poses(rig, _line(beside, over, down, 0.5) + [geom.Transform3D(over, down)] * 150)
    lifted = kinematics.fk(asked[-1]).translation[2]  # at rest on the lifted target
    assert max(kinematics.fk(q).translation[2] for q in asked) <= lifted + 0.03
    speeds = np.diff(_asked(rig)[sent - 1 :], axis=0) * yam._CONTROL_HZ
    assert np.max(np.abs(speeds)) <= yam._Arm._MAX_STREAMED_JOINT_SPEED_RAD_S * (1 + 1e-6)
    rig.loop.close()


def test_a_gripper_led_from_the_table_over_the_plate_reaches_its_target():
    stream = StreamTuning(max_joint_accel_rad_s2=12.0, obstacles=(PLATE, TABLE), obstacle_margin_m=0.002)
    rig = Rig(park_after_idle_s=60.0, stream=stream)
    rig.ready()
    kinematics = YamKinematics()
    start = kinematics.fk(RAISED)
    down = geom.Rotation.from_rotvec(np.array([0.0, np.pi / 2, 0.0])) * start.rotation
    above, on = np.array([0.156, 0.081, 0.10]), np.array([0.156, 0.081, TABLE.upper[2]])
    turn = (start.rotation.inv * down).as_rotvec
    turn_down = [
        geom.Transform3D(
            start.translation + (above - start.translation) * s, start.rotation * geom.Rotation.from_rotvec(turn * s)
        )
        for s in np.linspace(0.005, 1.0, 200)
    ]
    _stream_poses(rig, turn_down + _line(above, on, down, 1.5) + [geom.Transform3D(on, down)] * 100)
    over_the_plate = np.array([-0.002, 0.081, TABLE.upper[2]])
    asked = _stream_poses(rig, _line(on, over_the_plate, down, 1.0) + [geom.Transform3D(over_the_plate, down)] * 300)
    np.testing.assert_allclose(kinematics.fk(asked[-1]).translation[:2], over_the_plate[:2], atol=0.005)
    assert _gripper_heights(asked, (PLATE, TABLE)).min() >= 0.002 - RAMP_TOL_M
    rig.loop.close()


def test_an_arm_at_the_side_of_the_table_follows_a_target_that_rises_over_it():
    rig, beside, over, down = _beside_the_table(ABOVE_THE_TABLE)
    _stream_poses(rig, _line(beside, over, down, 0.5) + [geom.Transform3D(over, down)] * 150)
    up = over + np.array([0.0, 0.0, 0.25])
    asked = _stream_poses(rig, _line(over, up, down, 3.0) + [geom.Transform3D(up, down)] * 200)
    assert _gripper_heights(asked).min() > 0
    np.testing.assert_allclose(YamKinematics().fk(asked[-1]).translation, up, atol=0.005)
    rig.loop.close()


def test_a_followed_move_down_to_the_table_at_the_station_margin_rests_above_it_at_its_target():
    margin = 0.002  # `yambox_stream`
    stream = StreamTuning(max_joint_accel_rad_s2=12.0, obstacles=(TABLE,), obstacle_margin_m=margin)
    rig = Rig(park_after_idle_s=60.0, stream=stream)
    rig.ready()
    start = YamKinematics().fk(RAISED)
    a = geom.Transform3D(np.array([0.3635, 0.153, -0.0743]), geom.Rotation.from_quat([0.2001, 0.8304, 0.5164, 0.0604]))
    b = geom.Transform3D(
        np.array([0.4009, 0.1346, -0.0225]), geom.Rotation.from_quat([0.0044, 0.6474, 0.7477, -0.1477])
    )

    def towards(p, q, seconds):
        turn = (p.rotation.inv * q.rotation).as_rotvec
        return [
            geom.Transform3D(
                p.translation + (q.translation - p.translation) * s, p.rotation * geom.Rotation.from_rotvec(turn * s)
            )
            for s in np.linspace(0.0, 1.0, int(seconds * yam._CONTROL_HZ))[1:]
        ]

    _stream_poses(rig, towards(start, a, 3.0) + [a] * 100)
    asked = _stream_poses(rig, towards(a, b, 0.3) + [b] * 500)  # 0.2 m/s
    heights = _gripper_heights(asked)
    assert heights.min() >= margin - RAMP_TOL_M
    assert heights[-1] == pytest.approx(margin, abs=0.001)
    rig.loop.close()


def _down_on_the_table(stream):
    """A rig whose gripper points down and rests at the margin above the table, and that pose."""
    rig = Rig(park_after_idle_s=60.0, stream=stream)
    rig.ready()
    kinematics = YamKinematics()
    start = kinematics.fk(RAISED)
    down = geom.Rotation.from_rotvec(np.array([0.0, np.pi / 2, 0.0])) * start.rotation
    above = np.array([0.35, -0.05, 0.10])
    on = np.array([0.35, -0.05, TABLE.upper[2] - 0.02])
    turn = (start.rotation.inv * down).as_rotvec
    turn_down = [
        geom.Transform3D(
            start.translation + (above - start.translation) * s, start.rotation * geom.Rotation.from_rotvec(turn * s)
        )
        for s in np.linspace(0.005, 1.0, 200)
    ]
    _stream_poses(rig, turn_down + _line(above, on, down, 1.5) + [geom.Transform3D(on, down)] * 50)
    return rig, on, down


def test_a_gripper_held_at_the_margin_above_the_table_slides_along_it():
    rig, on, down = _down_on_the_table(dataclasses.replace(ABOVE_THE_TABLE, max_joint_accel_rad_s2=12.0))
    kinematics = YamKinematics()
    start = kinematics.fk(_asked(rig)[-1]).translation
    aside = on + np.array([0.0, 0.15, 0.0])
    asked = _stream_poses(rig, _line(on, aside, down, 2.0) + [geom.Transform3D(aside, down)] * 100)
    assert kinematics.fk(asked[-1]).translation[1] - start[1] == pytest.approx(0.15, abs=0.01)
    assert _gripper_heights(asked).min() >= MARGIN_M - FOLLOW_TOL_M
    rig.loop.close()


def test_a_fast_move_down_to_the_table_brakes_about_at_the_acceleration_cap_and_stops_above_it():
    accel = 12.0
    rig, _, down = _down_on_the_table(dataclasses.replace(ABOVE_THE_TABLE, max_joint_accel_rad_s2=accel))
    above, below = np.array([0.35, -0.10, 0.12]), np.array([0.35, -0.10, -0.10])
    _stream_poses(rig, _line(YamKinematics().fk(_asked(rig)[-1]).translation, above, down, 1.0))
    rig.tick(0.5)
    asked = _stream_poses(rig, _line(above, below, down, 0.37) + [geom.Transform3D(below, down)] * 100)  # 0.6 m/s
    speeds = np.diff(asked, axis=0) * yam._CONTROL_HZ
    # A step that the margin raises can pass the cap a little
    assert np.max(np.abs(np.diff(speeds, axis=0))) <= 1.25 * accel / yam._CONTROL_HZ
    assert _gripper_heights(asked).min() > 0
    rig.loop.close()


def test_an_arm_left_at_a_target_out_of_reach_comes_to_rest():
    rig = Rig(park_after_idle_s=60.0, stream=StreamTuning(max_joint_accel_rad_s2=12.0))
    rig.ready()
    start = YamKinematics().fk(RAISED)
    yawed = geom.Rotation.from_rotvec(np.array([0.0, 0.0, 2 * np.pi / 3])) * start.rotation  # past the wrist range
    there = np.array([0.35, 0.0, 0.25])
    turn = (start.rotation.inv * yawed).as_rotvec
    _stream_poses(
        rig,
        [
            geom.Transform3D(
                start.translation + (there - start.translation) * s,
                start.rotation * geom.Rotation.from_rotvec(turn * s),
            )
            for s in np.linspace(0.005, 1.0, 200)
        ],
    )
    rig.tick(2.0)  # the last target stays; no command comes
    sent = len(rig.vendor.targets)
    rig.tick(5.0)
    held = _asked(rig)[sent:]
    assert np.max(np.abs(held - held[0])) < np.radians(0.5)
    rig.loop.close()


# A pose with the open gripper 16 mm above the table, from where the joint ramp takes it 14 mm into the table to the
# park pose, and 7 mm to the start pose
LOW_OVER_THE_TABLE = np.radians([53.0, 100.0, 25.0, -66.0, 46.0, 107.0])


def _assert_kept_clear(asked, start: np.ndarray) -> None:
    floor = min(MARGIN_M, _gripper_heights([start])[0]) - RAMP_TOL_M
    assert _gripper_heights(asked).min() >= floor


def test_an_idle_park_from_low_over_the_table_keeps_the_gripper_clear_of_it():
    rig = Rig(park_after_idle_s=1.0, stream=ABOVE_THE_TABLE)
    rig.ready()
    rig.commands.push(command.JointPosition(LOW_OVER_THE_TABLE))
    rig.tick(0.9)
    sent = len(rig.vendor.targets)
    rig.tick(12.0)
    _assert_kept_clear(_asked(rig)[sent:], LOW_OVER_THE_TABLE)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)
    rig.loop.close()


def test_a_start_move_from_low_over_the_table_on_a_chain_just_opened_keeps_the_gripper_clear_of_it():
    rig = Rig(park_after_idle_s=60.0, stream=ABOVE_THE_TABLE)
    rig.vendor._pos[:6] = LOW_OVER_THE_TABLE  # the arm lies where a released chain left it
    rig.ready()
    _assert_kept_clear(_asked(rig), LOW_OVER_THE_TABLE)
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=0.005)
    rig.loop.close()


def test_a_blocking_move_from_low_over_the_table_keeps_the_gripper_clear_of_it(world):
    rig = Rig(park_after_idle_s=60.0, stream=ABOVE_THE_TABLE)
    rig.ready()
    rig.commands.push(command.JointPosition(LOW_OVER_THE_TABLE))
    rig.tick(3.0)
    start = rig.vendor._pos[:6].copy()
    sent = len(rig.vendor.targets)
    answer = _sync_caller(world, rig)(command.JointPosition(PARK))
    _until_answered(rig, answer)
    answer.result()
    _assert_kept_clear(_asked(rig)[sent:], start)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)
    rig.loop.close()


def test_an_idle_park_brakes_its_raise_to_rest_within_the_acceleration_cap_before_its_joint_ramp():
    accel = 12.0
    rig = Rig(park_after_idle_s=1.0, stream=dataclasses.replace(ABOVE_THE_TABLE, max_joint_accel_rad_s2=accel))
    rig.ready()
    rig.commands.push(command.JointPosition(LOW_OVER_THE_TABLE))
    rig.tick(0.9)
    sent = len(rig.vendor.targets)
    rig.tick(12.0)
    speeds = np.diff(_asked(rig)[sent - 1 :], axis=0) * yam._CONTROL_HZ
    rises = int(np.flatnonzero(np.any(speeds != 0, axis=1))[0])
    rests = rises + int(np.flatnonzero(np.all(speeds[rises:] == 0, axis=1))[0])
    assert np.max(np.abs(np.diff(speeds[: rests + 1], axis=0))) <= accel / yam._CONTROL_HZ * (1 + 1e-6)
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)
    rig.loop.close()


def test_an_idle_park_under_an_acceleration_cap_raises_the_tool_straight_up():
    rig = Rig(park_after_idle_s=1.0, stream=dataclasses.replace(ABOVE_THE_TABLE, max_joint_accel_rad_s2=12.0))
    rig.ready()
    rig.commands.push(command.JointPosition(LOW_OVER_THE_TABLE))
    rig.tick(0.9)
    sent = len(rig.vendor.targets)
    rig.tick(12.0)
    asked = _asked(rig)[sent - 1 :]
    moving = np.any(np.diff(asked, axis=0) != 0, axis=1)
    rises = int(np.flatnonzero(moving)[0])
    rests = rises + int(np.flatnonzero(~moving[rises:])[0])
    tool = np.array([YamKinematics().fk(q).translation for q in asked[rises : rests + 1]])
    assert tool[:, 2].max() - tool[0, 2] > 0.01
    assert np.max(np.linalg.norm(tool[:, :2] - tool[0, :2], axis=1)) < 0.006
    rig.loop.close()


# A raise too short to make a ramp from low over the table keep clear
NO_ROOM_TO_RISE = dataclasses.replace(ABOVE_THE_TABLE, raise_m=0.001)


def test_a_park_whose_ramp_does_not_keep_clear_holds_the_arm_and_reads_error():
    rig = Rig(park_after_idle_s=1.0, stream=NO_ROOM_TO_RISE)
    rig.ready()
    rig.commands.push(command.JointPosition(LOW_OVER_THE_TABLE))
    rig.tick(0.9)
    rig.tick(6.0)
    assert np.max(np.abs(rig.vendor._pos[:6] - PARK)) > 0.1
    assert rig.states.emitted[-1][1].status == RobotStatus.ERROR
    rig.loop.close()


def test_a_start_move_whose_ramp_does_not_keep_clear_holds_the_arm_and_reads_error():
    rig = Rig(park_after_idle_s=60.0, stream=NO_ROOM_TO_RISE)
    rig.vendor._pos[:6] = LOW_OVER_THE_TABLE  # the arm lies where a released chain left it
    rig.ready()
    rig.tick(3.0)
    assert np.max(np.abs(rig.vendor._pos[:6] - RAISED)) > 0.1
    assert rig.states.emitted[-1][1].status == RobotStatus.ERROR
    rig.loop.close()


def test_world_frame_obstacles_keep_their_place_under_a_turned_and_shifted_base():
    base = geom.Transform3D(np.array([0.30, -0.305, 0.3125]), geom.Rotation.from_rotvec(np.array([0.0, 0.0, 0.5])))
    world_table = Box((-1.0, -1.0, 0.25), (2.0, 1.0, 0.289))
    rig = Rig(
        park_after_idle_s=60.0,
        stream=StreamTuning(obstacles=(world_table,), obstacle_margin_m=MARGIN_M),
        base_pose=base,
    )
    rig.ready()
    kinematics = YamKinematics()
    down = geom.Rotation.from_rotvec(np.array([0.0, np.pi / 2, 0.0])) * kinematics.fk(RAISED).rotation
    start = base * kinematics.fk(RAISED)
    below = base * geom.Transform3D(np.array([0.35, -0.10, -0.10]), down)
    asked = _stream_poses(rig, _line(start.translation, below.translation, below.rotation, 3.0) + [below] * 200)
    heights = _gripper_heights(asked, (world_table,), base)
    assert heights.min() >= MARGIN_M - FOLLOW_TOL_M
    assert heights[-1] == pytest.approx(MARGIN_M, abs=FOLLOW_TOL_M)
    rig.loop.close()


def test_a_parked_arm_with_obstacles_does_not_move_up_when_the_driver_stops():
    rig = Rig(stream=ABOVE_THE_TABLE)
    rig.rest()
    sent = len(rig.vendor.targets)
    rig.finish()
    np.testing.assert_allclose(_asked(rig)[sent:], np.tile(PARK, (len(rig.vendor.targets) - sent, 1)), atol=0.02)


def test_a_blocking_move_to_a_pose_below_the_table_stops_the_margin_above_it(world):
    rig = Rig(park_after_idle_s=60.0, stream=ABOVE_THE_TABLE)
    rig.raise_arm()
    kinematics = YamKinematics()
    down = geom.Rotation.from_rotvec(np.array([0.0, np.pi / 2, 0.0])) * kinematics.fk(RAISED).rotation
    answer = _sync_caller(world, rig)(command.CartesianPosition(geom.Transform3D(np.array([0.35, 0.0, -0.10]), down)))
    _until_answered(rig, answer)
    answer.result()
    assert _gripper_heights([rig.vendor._pos[:6]])[0] == pytest.approx(MARGIN_M, abs=0.005)
    rig.loop.close()


@pytest.mark.parametrize(
    'fields',
    [
        {'max_joint_accel_rad_s2': 0.0},
        {'max_joint_accel_rad_s2': math.nan},
        {'obstacle_margin_m': -1e-3},
        {'raise_m': -0.06},
        {'raise_timeout_s': math.inf},
    ],
)
def test_a_stream_tuning_that_is_not_finite_and_positive_is_refused(fields):
    with pytest.raises(ValueError):
        StreamTuning(**fields)


def test_a_box_whose_corners_are_not_ordered_is_refused():
    with pytest.raises(ValueError):
        Box(lower=(0.0, 0.0, 0.0), upper=(1.0, -1.0, 1.0))


# i2rt halts the chain when a joint reads this far past its limits (i2rt motor_chain_robot.py:254).
I2RT_HALT_PAST_LIMIT_RAD = 0.1
JOINT3 = 2


def test_a_streamed_target_past_the_chain_limit_stops_short_of_where_the_chain_halts(rig):
    rig.raise_arm()
    folded = RAISED.copy()
    folded[JOINT3] = 3.6  # past the chain's range
    sent = len(rig.vendor.targets)
    rig.commands.push(command.JointPosition(folded))
    rig.tick(0.9)
    asked = _asked(rig)[sent:]
    halts_above = I2RT_YAM_LIMITS[JOINT3, 1] + I2RT_HALT_PAST_LIMIT_RAD
    assert np.max(asked[:, JOINT3]) < halts_above - yam._Arm._CHAIN_LIMIT_MARGIN_RAD
    assert asked[-1][JOINT3] == pytest.approx(I2RT_YAM_LIMITS[JOINT3, 1] - yam._Arm._CHAIN_LIMIT_MARGIN_RAD)


def test_a_streamed_target_inside_the_chain_limits_reaches_the_chain_unchanged(rig):
    rig.raise_arm()
    folded = RAISED.copy()
    folded[JOINT3] = 3.0
    rig.commands.push(command.JointPosition(folded))
    rig.tick(0.9)
    np.testing.assert_array_equal(_asked(rig)[-1], folded)


def test_a_blocking_move_past_the_chain_limit_never_sends_a_target_past_it(world, rig):
    rig.raise_arm()
    folded = RAISED.copy()
    folded[JOINT3] = 3.6
    sent = len(rig.vendor.targets)
    answer = _sync_caller(world, rig)(command.JointPosition(folded))
    _until_answered(rig, answer)
    with pytest.raises(DeviceFault):
        answer.result()
    assert np.max(_asked(rig)[sent:, JOINT3]) <= I2RT_YAM_LIMITS[JOINT3, 1] - yam._Arm._CHAIN_LIMIT_MARGIN_RAD + 1e-12


def test_a_blocking_move_past_the_joint_range_is_not_taken_for_an_object(world, rig):
    rig.raise_arm()
    folded = RAISED.copy()
    folded[JOINT3] = 3.6
    answer = _sync_caller(world, rig)(command.JointPosition(folded))
    _until_answered(rig, answer)
    with pytest.raises(DeviceFault, match='rests') as answered:
        answer.result()
    assert 'something blocks it' not in str(answered.value)


def test_the_park_holds_its_correction_past_the_joint_range(rig):
    rig.raise_arm()
    rig.vendor.bias = np.array([0.0, 0.0, 0.025, 0.0, 0.0, 0.0])
    rig.tick(10)
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE
    sent = len(rig.vendor.targets)
    rig.tick(0.5)
    held = _asked(rig)[sent:]
    assert np.all(held[:, 2] < YamKinematics().lower[2])
    assert all(np.array_equal(asked, held[0]) for asked in held)


def _solver_answers(monkeypatch, posture: np.ndarray, *, success: bool) -> None:
    """Make the LM solver answer ``posture`` from every start, and report ``success``."""

    def solve(model, data, *_args, **_kwargs):
        data.qpos[[model.joint(name).qposadr.item() for name in YAM_JOINT_NAMES]] = posture
        return data.qpos, 0.0, success

    monkeypatch.setattr(yam_kinematics, 'qpos_from_site_pose', solve)


# Reaching forward and down. At this joint-3 angle, links 2 and 3 are on one line (MJCF joint-4 offset 0.245, 0.06).
STRETCHED = np.array([0.0, 2.9, np.pi - np.arctan2(0.06, 0.245), -0.6, 0.0, 0.0])


def past_full_stretch(kinematics, distance_m: float) -> geom.Transform3D:
    """The pose at ``STRETCHED``, ``distance_m`` farther from the arm base."""
    pose = kinematics.fk(STRETCHED)
    away = pose.translation / np.linalg.norm(pose.translation)
    return geom.Transform3D(pose.translation + distance_m * away, pose.rotation)


def test_ik_takes_an_answer_the_solver_reports_as_failed_when_it_is_inside_the_tolerance(monkeypatch):
    kinematics = YamKinematics()
    _solver_answers(monkeypatch, STRETCHED, success=False)
    target = past_full_stretch(kinematics, IK_POS_TOL / 2)
    np.testing.assert_array_equal(kinematics.ik(target, STRETCHED, kinematics.lower, kinematics.upper), STRETCHED)


def test_ik_accepts_a_target_past_full_stretch_inside_the_tolerance_from_every_nearly_equal_start():
    kinematics = YamKinematics()
    target = past_full_stretch(kinematics, 0.8 * IK_POS_TOL)
    for k in range(20):
        assert kinematics.ik(target, STRETCHED + k * 1e-12, kinematics.lower, kinematics.upper) is not None


def test_ik_refuses_a_target_farther_past_full_stretch_than_the_tolerance():
    kinematics = YamKinematics()
    target = past_full_stretch(kinematics, 5 * IK_POS_TOL)
    assert kinematics.ik(target, STRETCHED, kinematics.lower, kinematics.upper) is None


def test_ik_clamps_a_joint_just_below_its_range_to_its_lower_limit(monkeypatch):
    kinematics = YamKinematics()
    asked = RAISED.copy()
    asked[3] = kinematics.lower[3] - 0.002
    _solver_answers(monkeypatch, asked, success=True)
    held = asked.copy()
    held[3] = kinematics.lower[3]
    np.testing.assert_array_equal(kinematics.ik(kinematics.fk(asked), RAISED, kinematics.lower, kinematics.upper), held)


def test_ik_wraps_a_joint_a_full_turn_below_its_range_back_into_it(monkeypatch):
    kinematics = YamKinematics()
    inside = RAISED.copy()
    inside[0] = 2.98  # a full turn below is past joint 1's lower limit, and the turn fits its range
    a_turn_below = inside.copy()
    a_turn_below[0] -= 2 * np.pi
    _solver_answers(monkeypatch, a_turn_below, success=True)
    solution = kinematics.ik(kinematics.fk(inside), RAISED, kinematics.lower, kinematics.upper)
    assert solution is not None
    np.testing.assert_allclose(solution, inside)


@pytest.mark.parametrize('positions', [[np.nan, 1.047, 1.047, 0.0, 0.0, 0.0], [0.5]])
def test_a_streamed_target_that_is_not_six_finite_joints_is_refused(rig, caplog, positions):
    rig.raise_arm()
    sent = len(rig.vendor.targets)
    rig.commands.push(command.JointPosition(np.array(positions)))
    rig.tick(0.1)
    assert all(np.array_equal(asked, RAISED) for asked in _asked(rig)[sent:])
    assert 'not applied' in caplog.text


def test_a_streamed_pose_a_little_past_the_reach_is_followed_to_full_stretch():
    rig = Rig(park_after_idle_s=60.0)
    rig.raise_arm()
    target = past_full_stretch(YamKinematics(), 0.1)
    rig.commands.push(command.CartesianPosition(target))
    rig.tick(4.0)
    reached = YamKinematics().fk(_asked(rig)[-1]).translation
    assert np.linalg.norm(reached - target.translation) < 0.05
    rig.loop.close()


def test_a_streamed_pose_far_past_the_reach_is_refused(rig, caplog):
    rig.raise_arm()
    sent = len(rig.vendor.targets)
    rig.commands.push(command.CartesianPosition(past_full_stretch(YamKinematics(), 0.4)))
    rig.tick(0.5)
    assert all(np.array_equal(asked, RAISED) for asked in _asked(rig)[sent:])
    assert 'out of reach' in caplog.text


@pytest.mark.parametrize(('stop_rad', 'releases'), [(0.006, True), (0.02, False)])
def test_an_arm_resting_on_a_stop_above_zero_releases_only_near_the_stow_pose(rig, caplog, stop_rad, releases):
    rig.raise_arm()
    rig.vendor.stops = np.array([0.0, stop_rad])
    if releases:
        rig.finish()
        np.testing.assert_allclose(rig.vendor.released_at[0][:6], [0.0, 0.0, stop_rad, 0.0, 0.0, 0.0], atol=1e-3)
        assert rig.vendor.closed
    else:
        rig.stop.stopped = True
        rig.tick(60)
        assert 'Parking failed; arm still powered' in caplog.text
        assert not rig.vendor.released_at


def test_parking_accepts_error_within_its_tolerance(rig):
    rig.raise_arm()
    rig.vendor.bias = np.array([0.0, 0.003, 0.0, 0.0, 0.0, 0.0])
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    np.testing.assert_array_equal(rig.vendor.targets[-1][:6], PARK)
    assert rig.vendor.closed


def test_parking_allows_more_time_than_an_ordinary_move(rig):
    rig.raise_arm()
    rig.vendor.speed = 0.01  # the chain still creeps toward the parking pose after the ramp ends
    rig.stop.stopped = True
    rig.tick(4)
    assert rig.states.emitted[-1][1].status == RobotStatus.BUSY
    rig.vendor.speed = 1.0
    rig.finish(within_s=3)
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)


def test_parking_finishes_after_measured_arrival_and_stopping(rig):
    rig.raise_arm()
    rig.finish(within_s=float(np.max(RAISED)) / DEFAULT_TUNING.max_speed_rad_s + 0.5)
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)


def test_a_move_that_cannot_reach_its_target_fails_within_its_bound(world, rig):
    rig.rest()
    rig.vendor.stuck = True
    answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
    tuning = yam.MOVE_SETTLE
    pass_s = float(np.max(RAISED)) / tuning.max_speed_rad_s + tuning.settle_timeout_s
    _until_answered(rig, answer, within_s=tuning.attempts * pass_s)
    with pytest.raises(DeviceFault, match='rests') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, TimeoutError)
    assert rig.states.emitted[-1][1].status == RobotStatus.ERROR


def test_a_running_chain_whose_readings_stop_changing_misses_its_move_and_is_not_lost(world, rig):
    rig.raise_arm()
    rig.vendor.stuck = True
    answer = _sync_caller(world, rig)(command.JointPosition(PARK))
    _until_answered(rig, answer, within_s=120)

    with pytest.raises(DeviceFault, match='rests') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, TimeoutError)
    assert rig.states.emitted[-1][1].status == RobotStatus.ERROR
    assert not rig.vendor.released_at and not rig.vendor.closed


def test_world_exit_parks_a_foreground_yam_before_closing():
    vendor = FakeYam()
    driver = yam.Robot(connect=lambda channel, sim, compensation: vendor)
    with pimm.World(virtual_time=True) as world:
        loop = world.start(driver)
        for _ in range(150):
            next(loop)
        vendor._pos[:6] = RAISED
    np.testing.assert_allclose(vendor.released_at[0][:6], PARK, atol=0.005)
    assert vendor.closed


def test_a_foreground_yam_that_faults_parks_before_the_world_reports_it(monkeypatch):
    vendor = FakeYam()
    driver = yam.Robot(connect=lambda channel, sim, compensation: vendor)
    fk = YamKinematics.fk
    armed = []

    def fk_once_failing(kinematics, q):
        if armed == [True]:
            armed.append(False)
            raise ValueError('forward kinematics failed')
        return fk(kinematics, q)

    monkeypatch.setattr(YamKinematics, 'fk', fk_once_failing)
    with pytest.raises(ValueError, match='forward kinematics failed'):
        with pimm.World(virtual_time=True) as world:
            loop = world.start(driver)
            for _ in range(1000):  # past the start move, into the command loop
                next(loop)
            vendor._pos[:6] = RAISED
            armed.append(True)
            for _ in range(3000):
                next(loop)
    assert armed == [True, False]
    np.testing.assert_allclose(vendor.released_at[0][:6], PARK, atol=0.005)
    assert vendor.closed


@pytest.mark.parametrize('distance', [0.1, 1.0, 3.0])
def test_parking_command_speed_is_bounded_for_different_distances(rig, monkeypatch, distance):
    rig.tick(3)
    start = distance * np.array([1.0, 1.0, 0.5, -1.0, 0.2, -0.3])
    rig.vendor._pos[:6] = start
    commands = []
    send = rig.vendor.command_joint_pos

    def record(joint_pos):
        commands.append((rig.clock.now(), joint_pos[:6].copy()))
        send(joint_pos)

    monkeypatch.setattr(rig.vendor, 'command_joint_pos', record)
    started = rig.clock.now()
    rig.finish()
    times = np.array([time for time, _ in commands])
    targets = np.array([target for _, target in commands])
    assert np.all(np.abs(np.diff(targets, axis=0)) <= DEFAULT_TUNING.max_speed_rad_s * np.diff(times)[:, None] + 1e-10)
    assert np.all(targets >= np.minimum(start, PARK) - 1e-10)
    assert np.all(targets <= np.maximum(start, PARK) + 1e-10)
    assert rig.clock.now() - started >= distance / DEFAULT_TUNING.max_speed_rad_s
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed


@pytest.mark.parametrize('wobble_rad', [0.003, float('nan')])
def test_parking_does_not_release_at_target_while_a_joint_moves_or_reads_invalid(rig, monkeypatch, caplog, wobble_rad):
    rig.tick(3)
    rig.vendor._pos[:6] = PARK
    rig.vendor.stuck = True
    NoisyReadings(rig, monkeypatch, wobble_rad=wobble_rad)
    rig.stop.stopped = True
    rig.tick(12)
    assert 'Parking failed; arm still powered' in caplog.text
    assert rig.states.emitted[-1][1].status == RobotStatus.ERROR
    assert not rig.vendor.released_at
    assert not rig.vendor.closed


def test_parking_requires_continuously_still_arrival_before_release(rig, monkeypatch):
    rig.tick(3)
    rig.vendor._pos[:6] = PARK
    rig.vendor.stuck = True
    noise = NoisyReadings(rig, monkeypatch, wobble_rad=0.003)
    rig.stop.stopped = True
    rig.tick(3)  # past the ramp; joint 1 wobbles, so the chain is not still
    assert not rig.vendor.released_at
    noise.wobble_rad = 0.0
    rig.vendor._pos[0] = 0.01
    rig.tick(0.1)
    rig.vendor._pos[:6] = PARK
    still_since = rig.clock.now()
    rig.tick(0.15)
    assert not rig.vendor.released_at
    rig.finish()
    assert rig.clock.now() - still_since >= 0.2
    assert rig.vendor.closed


def test_shutdown_read_failure_blocks_release_even_after_reading_recovers(rig, monkeypatch, caplog):
    rig.raise_arm()
    rig.stop.stopped = True
    read = rig.vendor.get_observations
    failed = False

    def read_with_one_failure():
        nonlocal failed
        if not failed:
            failed = True
            raise OSError('CAN read failed')
        return read()

    monkeypatch.setattr(rig.vendor, 'get_observations', read_with_one_failure)
    rig.tick(20)
    assert 'Could not verify parking' in caplog.text
    assert not rig.vendor.closed
    assert not rig.vendor.released_at
    np.testing.assert_allclose(rig.vendor.targets[-1][:6], RAISED, atol=0.005)


@pytest.fixture
def blocked_shutdown_rig(rig):
    rig.raise_arm()
    rig.vendor.stuck = True
    rig.stop.stopped = True
    rig.tick(12)
    return rig


def test_failed_read_does_not_end_blocked_shutdown(blocked_shutdown_rig, monkeypatch, caplog):
    def fail_read():
        raise OSError('CAN read failed')

    with monkeypatch.context() as patch:
        patch.setattr(blocked_shutdown_rig.vendor, 'get_observations', fail_read)
        blocked_shutdown_rig.tick(0.05)
    blocked_shutdown_rig.tick(1)
    assert 'Could not hold the arm; shutdown remains blocked' in caplog.text
    assert not blocked_shutdown_rig.vendor.closed
    assert not blocked_shutdown_rig.vendor.released_at


def test_failed_command_does_not_end_blocked_shutdown(blocked_shutdown_rig, monkeypatch, caplog):
    def fail_command(joint_pos):
        raise OSError('CAN write failed')

    with monkeypatch.context() as patch:
        patch.setattr(blocked_shutdown_rig.vendor, 'command_joint_pos', fail_command)
        blocked_shutdown_rig.tick(0.05)
    blocked_shutdown_rig.tick(1)
    assert 'Could not hold the arm; shutdown remains blocked' in caplog.text
    assert not blocked_shutdown_rig.vendor.closed
    assert not blocked_shutdown_rig.vendor.released_at


def test_a_blocked_shutdown_ends_when_the_control_loop_of_the_chain_stops(blocked_shutdown_rig, caplog):
    blocked_shutdown_rig.vendor.stop_loop()
    blocked_shutdown_rig.finish()
    assert 'its motors take no commands' in caplog.text
    assert blocked_shutdown_rig.vendor.closed


def test_interrupted_driver_does_not_explicitly_release_torque(rig, caplog):
    rig.raise_arm()
    rig.loop.close()
    assert 'before verified parking' in caplog.text
    assert not rig.vendor.closed
    assert not rig.vendor.released_at


class FakeMotorInterface:
    """Stands for i2rt's single-motor CAN interface."""

    def __init__(self, vendor, refuses, **opened_with):
        self.vendor = vendor
        self.refuses = refuses
        self.opened_with = opened_with
        self.off = []
        self.closed = False

    def motor_off(self, motor_id):
        assert self.vendor.closed, 'a motor was disabled before close() joined the control thread'
        if motor_id in self.refuses:
            raise OSError(f'motor {motor_id} did not answer')
        self.off.append(motor_id)

    def close(self):
        self.closed = True


class FakeCanLoop(FakeControlLoop):
    """A ``FakeControlLoop`` that names seven DM4310 motors on the CAN channel ``can_arm``."""

    def __init__(self):
        super().__init__()
        self.channel = 'can_arm'
        self.motor_list = [(motor_id, 'DM4310') for motor_id in range(1, 8)]
        self.motor_interface = types.SimpleNamespace(control_mode='mit')


@pytest.fixture
def motors(rig, monkeypatch):
    """Give the rig's chain seven CAN motors, and collect every interface the driver opens to disable them."""
    rig.vendor.motor_chain = FakeCanLoop()
    opened = []
    refuses = set()

    def open_interface(**kwargs):
        opened.append(FakeMotorInterface(rig.vendor, refuses, **kwargs))
        return opened[-1]

    monkeypatch.setattr('i2rt.motor_drivers.dm_driver.DMSingleMotorCanInterface', open_interface)
    return opened, refuses


def test_a_parked_shutdown_disables_the_motors_after_it_closes_the_chain(rig, motors):
    opened, _ = motors
    rig.raise_arm()
    rig.finish()
    assert [interface.off for interface in opened] == [[1, 2, 3, 4, 5, 6, 7]]
    assert opened[0].closed
    assert opened[0].opened_with == {'channel': 'can_arm', 'control_mode': 'mit', 'name': 'power-off'}


def test_a_motor_that_will_not_answer_leaves_the_others_disabled(rig, motors, caplog):
    opened, refuses = motors
    refuses.add(3)
    rig.raise_arm()
    rig.finish()
    assert opened[0].off == [1, 2, 4, 5, 6, 7]
    assert '[3]' in caplog.text
    assert opened[0].closed


def test_a_blocked_shutdown_leaves_the_motors_enabled(rig, motors):
    opened, _ = motors
    rig.raise_arm()
    rig.vendor.stuck = True
    rig.stop.stopped = True
    rig.tick(30)
    assert not opened


def test_the_motors_are_disabled_even_when_closing_the_chain_raises(rig, motors, monkeypatch):
    opened, _ = motors
    close = rig.vendor.close

    def close_then_fail():
        close()
        raise OSError('bus close failed')

    monkeypatch.setattr(rig.vendor, 'close', close_then_fail)
    rig.raise_arm()
    with pytest.raises(OSError, match='bus close failed'):
        rig.finish()
    assert [interface.off for interface in opened] == [[1, 2, 3, 4, 5, 6, 7]]


def test_a_chain_with_no_motors_opens_no_interface(rig, monkeypatch):
    opened = []
    monkeypatch.setattr(
        'i2rt.motor_drivers.dm_driver.DMSingleMotorCanInterface', lambda **kwargs: opened.append(kwargs)
    )
    rig.raise_arm()
    rig.finish()
    assert not opened
    assert rig.vendor.closed


@pytest.fixture
def parking_rig(rig):
    rig.raise_arm()
    rig.tick(0.8)
    assert rig.states.emitted[-1][1].status == RobotStatus.BUSY
    assert 0.1 < rig.vendor._pos[1] < RAISED[1]
    return rig


def test_arm_command_interrupts_idle_parking(parking_rig):
    target = np.array([0.0, 0.8, 0.8, 0.0, 0.0, 0.0])
    parking_rig.commands.push(command.JointPosition(target))
    parking_rig.tick(0.5)
    np.testing.assert_array_equal(parking_rig.vendor.targets[-1][:6], target)
    assert not parking_rig.vendor.released_at


def test_gripper_command_interrupts_idle_parking_and_holds_arm(parking_rig):
    position = parking_rig.vendor._pos[:6].copy()
    parking_rig.grip.push(0.7)
    parking_rig.tick(0.02)
    np.testing.assert_allclose(parking_rig.vendor.targets[-1][:6], position)
    assert parking_rig.vendor.targets[-1][6] == pytest.approx(0.3)
    assert not parking_rig.vendor.released_at


def test_sync_command_interrupts_idle_parking(world, parking_rig):
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](parking_rig.driver)
    wire_call(world, caller, parking_rig.driver.sync_move)
    target = np.array([0.0, 0.8, 0.8, 0.0, 0.0, 0.0])
    answer = caller(command.JointPosition(target))
    parking_rig.tick(2.5)
    assert answer.done()
    answer.result()
    np.testing.assert_array_equal(parking_rig.vendor.targets[-1][:6], target)
    assert not parking_rig.vendor.released_at


def test_commands_do_not_interrupt_shutdown_parking(world, rig):
    rig.raise_arm()
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](rig.driver)
    wire_call(world, caller, rig.driver.sync_move)
    rig.stop.stopped = True
    rig.tick(0.2)
    rig.commands.push(command.JointPosition(RAISED))
    rig.grip.push(0.7)
    caller(command.JointPosition(RAISED))
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed


def test_unstarted_foreground_yam_does_not_connect_on_world_exit():
    connections = []

    def connect(channel, sim, compensation):
        vendor = FakeYam()
        connections.append(vendor)
        return vendor

    with pimm.World(virtual_time=True) as world:
        world.start(yam.Robot(connect=connect))
    assert not connections


@pytest.mark.parametrize('failed_read', [1, 2])
def test_sync_call_is_answered_when_idle_parking_setup_read_fails(world, parking_rig, monkeypatch, failed_read):
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](parking_rig.driver)
    wire_call(world, caller, parking_rig.driver.sync_move)
    answer = caller(command.JointPosition(RAISED))
    read = parking_rig.vendor.get_observations
    reads = 0
    error = OSError('CAN read failed')

    def fail_during_setup():
        nonlocal reads
        reads += 1
        if reads == failed_read:
            raise error
        return read()

    monkeypatch.setattr(parking_rig.vendor, 'get_observations', fail_during_setup)
    parking_rig.tick()
    assert answer.done()
    with pytest.raises(DeviceFault, match='CAN read failed') as raised:
        answer.result()
    assert raised.value.kind is FaultKind.ARM
    assert isinstance(raised.value.__cause__, yam.ChainFault)
    assert raised.value.__cause__.__cause__ is error
    assert not parking_rig.vendor.released_at
    parking_rig.finish()
    np.testing.assert_allclose(parking_rig.vendor.released_at[0][:6], PARK, atol=0.005)


def test_sync_call_is_answered_when_interrupting_idle_parking_cannot_hold(world, parking_rig, monkeypatch):
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](parking_rig.driver)
    wire_call(world, caller, parking_rig.driver.sync_move)
    answer = caller(command.JointPosition(RAISED))
    error = OSError('CAN write failed')
    raised_once = []

    def fail_hold(joint_pos):
        # A fresh error per raise: raising one object again grows its traceback.
        if raised_once:
            raise OSError(*error.args)
        raised_once.append(True)
        raise error

    monkeypatch.setattr(parking_rig.vendor, 'command_joint_pos', fail_hold)
    parking_rig.tick()
    assert answer.done()
    with pytest.raises(DeviceFault, match='CAN write failed') as raised:
        answer.result()
    assert raised.value.kind is FaultKind.ARM
    assert isinstance(raised.value.__cause__, yam.ChainFault)
    assert raised.value.__cause__.__cause__ is error
    parking_rig.tick(30)
    assert not parking_rig.vendor.released_at
    assert not parking_rig.vendor.closed


def test_every_call_the_driver_makes_while_the_motors_are_on_is_a_site(world):
    """Closes the list below: a new collaborator call fails here until it gets a ``Site`` and its fault test."""
    watch = Watch()
    rig = Rig(watch=watch)
    rig.raise_arm()
    rig.grip.push(0.5)
    rig.tick(0.1)
    answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
    _until_answered(rig, answer)
    rig.tick(5)  # idle park
    rig.finish()
    assert watch.seen == {site.value for site in Site} | TEARDOWN_CALLS


CHAIN_SITES = [Site.CHAIN_READ, Site.CHAIN_COMMAND]
ONCE_PER_CHAIN_SITES = [Site.INFO_READ]  # read once, as the chain opens


@pytest.mark.parametrize('site', [site for site in Site if site not in CHAIN_SITES + ONCE_PER_CHAIN_SITES])
def test_a_fault_at_a_site_off_the_chain_parks_releases_and_is_raised_again(site):
    watch = Watch(site)
    rig = Rig(watch=watch)
    if site not in (Site.META_EMIT, Site.ARM_META_EMIT):  # the metadata goes out once, as the run starts
        rig.raise_arm()
    watch.armed = True
    rig.tick()  # the fault lands in the run, before anything asks the driver to stop
    assert watch.seen >= {site.value} and not watch.armed
    with pytest.raises(OSError, match='collaborator failed') as raised:
        rig.finish(within_s=30)
    assert raised.value is watch.error
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed


def _last(emitter: RecordingEmitter):
    return emitter.emitted[-1][1]


def _readier(world, rig: Rig) -> pimm.calls.Caller[None, None]:
    caller = pimm.calls.ControlSystemCaller[None, None](rig.driver)
    wire_call(world, caller, rig.driver.ready)
    return caller


def _lose_the_chain(rig: Rig) -> FakeYam:
    """Fail one chain read on a raised arm, and run past the park. Returns the chain the next open gets."""
    chain = rig.vendor
    read = chain.get_observations
    failures = [OSError('CAN read failed')]

    def read_once_failing():
        if failures:
            raise failures.pop()
        return read()

    rig.raise_arm()
    chain.get_observations = read_once_failing
    rig.tick(10)
    reopened = FakeYam()
    rig.driver._connect = lambda channel, sim, compensation: reopened
    return reopened


@pytest.mark.parametrize('site', CHAIN_SITES)
def test_a_chain_fault_parks_releases_and_puts_an_error_on_the_state_and_the_grip(site):
    watch = Watch(site)
    rig = Rig(watch=watch)
    rig.raise_arm()
    watch.armed = True
    rig.tick(10)

    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed
    for emitter in (rig.states, rig.grips):
        error = _last(emitter)
        assert isinstance(error, DeviceFault) and error.kind is FaultKind.ARM
        assert 'The YAM arm is lost: the chain failed: collaborator failed' in str(_last(emitter))
    rig.finish()


def test_a_chain_whose_robot_info_cannot_be_read_parks_releases_and_holds_the_arm_as_lost():
    watch = Watch(Site.INFO_READ)
    watch.armed = True
    rig = Rig(watch=watch)
    rig.tick(10)

    assert not watch.armed
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed
    for emitter in (rig.states, rig.grips):
        error = _last(emitter)
        assert isinstance(error, DeviceFault) and error.kind is FaultKind.ARM
        assert 'The YAM arm is lost: the chain failed: collaborator failed' in str(error)
    rig.finish()


def _fail_the_first_move(chain: FakeYam) -> None:
    """Fail the first command that moves the chain off the target it holds now, once."""
    send = chain.command_joint_pos
    held = chain.targets[-1] if chain.targets else None
    failures = [OSError('CAN write failed')]

    def command_once_failing(joint_pos):
        if failures and (held is None or not np.array_equal(joint_pos, held)):
            raise failures.pop()
        send(joint_pos)

    chain.command_joint_pos = command_once_failing


def _assert_held_as_a_lost_arm(rig: Rig, chain: FakeYam) -> None:
    assert chain.released_at and chain.closed
    for emitter in (rig.states, rig.grips):
        error = _last(emitter)
        assert isinstance(error, DeviceFault) and error.kind is FaultKind.ARM
        assert 'CAN write failed' in str(error)


def test_a_chain_fault_during_a_blocking_move_answers_the_move_and_holds_the_arm_as_lost(world, rig):
    rig.raise_arm()
    _fail_the_first_move(rig.vendor)

    answer = _sync_caller(world, rig)(command.JointPosition(PARK))
    _until_answered(rig, answer)
    rig.tick(10)

    with pytest.raises(DeviceFault, match='CAN write failed') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, yam.ChainFault)
    _assert_held_as_a_lost_arm(rig, rig.vendor)


def test_a_chain_fault_during_the_start_move_after_a_ready_call_answers_it_and_holds_the_arm_as_lost(world, rig):
    reopened = _lose_the_chain(rig)
    _fail_the_first_move(reopened)

    answer = _readier(world, rig)(None)
    rig.tick(10)

    with pytest.raises(DeviceFault, match='CAN write failed') as raised:
        answer.result()
    assert raised.value.kind is FaultKind.ARM
    _assert_held_as_a_lost_arm(rig, reopened)


def test_a_ready_call_on_a_lost_arm_is_answered_once_the_start_move_ends(world, rig):
    reopened = _lose_the_chain(rig)

    answer = _readier(world, rig)(None)
    rig.tick(0.1)
    assert not answer.done(), 'the ready call was answered before the arm reached the start pose'
    rig.ready()

    assert answer.result() is None
    np.testing.assert_allclose(reopened._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)


def test_a_chain_fault_during_an_idle_park_holds_the_arm_as_lost(rig):
    rig.raise_arm()
    _fail_the_first_move(rig.vendor)

    rig.tick(10)

    _assert_held_as_a_lost_arm(rig, rig.vendor)


def test_a_move_on_a_lost_arm_is_answered_with_its_error(world, rig):
    _lose_the_chain(rig)

    answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
    rig.tick()

    with pytest.raises(DeviceFault, match='The YAM arm is lost') as raised:
        answer.result()
    assert raised.value.kind is FaultKind.ARM


def test_a_ready_call_on_a_lost_arm_opens_the_chain_again_and_moves_it_to_the_start_pose(world, rig):
    reopened = _lose_the_chain(rig)

    answer = _readier(world, rig)(None)
    rig.tick(0.1)
    rig.ready()

    assert answer.result() is None
    np.testing.assert_allclose(reopened._pos[:6], RAISED, atol=0.005)
    rig.commands.push(command.JointPosition(PARK))
    rig.tick(1)
    np.testing.assert_allclose(reopened._pos[:6], PARK, atol=0.005)


def _assert_estop_on_the_state_and_the_grip(rig: Rig) -> None:
    for emitter in (rig.states, rig.grips):
        error = _last(emitter)
        assert isinstance(error, DeviceFault) and error.kind is FaultKind.E_STOP
        assert 'Release the e-stop' in str(error)


def test_an_estop_press_stays_on_the_state_and_the_grip_until_a_ready_call_opens_the_chain_again(world, rig):
    rig.raise_arm()
    rig.vendor.stop_loop()
    rig.tick(1)
    _assert_estop_on_the_state_and_the_grip(rig)
    emitted = len(rig.states.emitted), len(rig.grips.emitted)

    rig.tick(30)

    assert (len(rig.states.emitted), len(rig.grips.emitted)) == emitted
    _assert_estop_on_the_state_and_the_grip(rig)
    reopened = FakeYam()
    rig.driver._connect = lambda channel, sim, compensation: reopened
    answer = _readier(world, rig)(None)
    rig.tick(0.1)
    rig.ready()
    assert answer.result() is None
    np.testing.assert_allclose(reopened._pos[:6], RAISED, atol=0.005)
    for emitter in (rig.states, rig.grips):
        assert not isinstance(_last(emitter), pimm.SignalError)


def test_a_move_during_an_estop_press_is_answered_with_an_estop_fault(world, rig):
    rig.raise_arm()
    move = _sync_caller(world, rig)
    answer = move(command.JointPosition(PARK))
    rig.tick()
    rig.vendor.stop_loop()
    _until_answered(rig, answer)

    with pytest.raises(DeviceFault) as answered:
        answer.result()
    assert answered.value.kind is FaultKind.E_STOP
    later = move(command.JointPosition(RAISED))
    rig.tick()
    with pytest.raises(DeviceFault) as refused:
        later.result()
    assert refused.value.kind is FaultKind.E_STOP


# What i2rt's control loop raises when a motor reports an error of its own
MOTOR_ERROR = RuntimeError('Motor error detected: motor id: 3, error: over current')


@pytest.mark.parametrize('error', [MOTOR_ERROR, None], ids=['motor_error', 'joint_limit_halt'])
def test_a_control_loop_that_stops_while_its_motors_answer_holds_the_arm_as_lost_and_not_as_an_estop(rig, error):
    rig.raise_arm()
    rig.vendor.stop_loop(error)
    rig.tick(1)
    for emitter in (rig.states, rig.grips):
        fault = _last(emitter)
        assert isinstance(fault, DeviceFault) and fault.kind is FaultKind.ARM
        assert 'The YAM arm is lost: the control loop of the chain stopped' in str(fault)


def test_a_ready_call_whose_chain_does_not_open_answers_its_error_and_the_next_one_opens_it(world, rig):
    _lose_the_chain(rig)
    reopened = FakeYam()

    def refuse(channel, sim, compensation):
        raise OSError('CAN interface can0 is down')

    rig.driver._connect = refuse
    ready = _readier(world, rig)
    first = ready(None)
    rig.tick()

    with pytest.raises(DeviceFault, match='can0 is down') as answered:
        first.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, yam.ChainFault)
    assert isinstance(_last(rig.states), pimm.SignalError)

    rig.driver._connect = lambda channel, sim, compensation: reopened
    second = ready(None)
    rig.tick(5)
    assert second.result() is None


def test_a_ready_call_whose_reopened_arm_misses_its_start_pose_answers_the_miss(world, rig):
    _lose_the_chain(rig)
    reopened = FakeYam()
    reopened.stuck = True
    rig.driver._connect = lambda channel, sim, compensation: reopened
    answer = _readier(world, rig)(None)
    _until_answered(rig, answer, within_s=120)

    with pytest.raises(DeviceFault) as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, TimeoutError)


def test_a_chain_that_does_not_open_at_start_holds_an_error_until_a_ready_call_opens_it(world):
    rig = Rig()
    reopened = FakeYam()
    attempts = []

    def connect(channel, sim, compensation):
        attempts.append(channel)
        if len(attempts) == 1:
            raise OSError('CAN interface can0 is down')
        return reopened

    rig.driver._connect = connect
    rig.tick()

    assert 'can0 is down' in str(_last(rig.states))
    answer = _readier(world, rig)(None)
    rig.tick(0.1)
    rig.ready()
    assert answer.result() is None
    np.testing.assert_allclose(reopened._pos[:6], RAISED, atol=0.005)
    rig.loop.close()


def test_a_ready_call_on_an_open_chain_is_answered_at_once(world, rig):
    rig.ready()
    connected = len(rig.vendor.targets)

    answer = _readier(world, rig)(None)
    rig.tick()

    assert answer.result() is None
    assert not rig.vendor.released_at
    assert len(rig.vendor.targets) > connected, 'the arm stopped taking commands'


def _recoverer(world, rig: Rig) -> pimm.calls.Caller[None, RecoveryOutcome]:
    caller = pimm.calls.ControlSystemCaller[None, RecoveryOutcome](rig.driver)
    wire_call(world, caller, rig.driver.recover)
    return caller


def test_a_recover_call_on_a_lost_arm_opens_the_chain_again_and_answers_cleared_at_the_start_pose(world, rig):
    reopened = _lose_the_chain(rig)

    answer = _recoverer(world, rig)(None)
    rig.tick(0.1)
    assert not answer.done(), 'the recover call was answered before the arm reached the start pose'
    rig.ready()

    assert answer.result() is RecoveryOutcome.CLEARED
    np.testing.assert_allclose(reopened._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)
    assert _last(rig.states).status == RobotStatus.AVAILABLE


def test_a_recover_call_whose_chain_does_not_open_answers_its_error_and_the_arm_stays_lost(world, rig):
    _lose_the_chain(rig)

    def refuse(channel, sim, compensation):
        raise OSError('CAN interface can0 is down')

    rig.driver._connect = refuse
    answer = _recoverer(world, rig)(None)
    rig.tick()

    with pytest.raises(DeviceFault, match='can0 is down') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(_last(rig.states), pimm.SignalError)


def test_a_recover_call_on_an_arm_with_no_fault_answers_cleared_and_does_not_move_it(world, rig):
    rig.raise_arm()
    sent = len(rig.vendor.targets)

    answer = _recoverer(world, rig)(None)
    rig.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    held = _asked(rig)[sent:]
    np.testing.assert_allclose(held, np.tile(RAISED, (len(held), 1)), atol=0.005)
    assert not rig.vendor.released_at


def test_a_recover_call_that_the_driver_stops_before_the_start_pose_does_not_answer_cleared(world, rig):
    """The boundary of a move to the start pose: a stop ends it where the arm is, and the fault holds."""
    rig.raise_arm()
    _block_joints_2_and_3_at(rig, 0.3)
    rig.tick(20)
    _block_joints_2_and_3_at(rig, 0.0)

    answer = _recoverer(world, rig)(None)
    rig.tick(0.1)
    rig.finish()

    with pytest.raises(DeviceFault, match='stopped before the arm reached the start pose'):
        answer.result()


def test_a_recover_call_on_an_arm_whose_park_stopped_moves_it_to_the_start_pose_and_answers_cleared(world, rig):
    rig.raise_arm()
    _block_joints_2_and_3_at(rig, 0.3)
    rig.tick(20)
    assert _last(rig.states).status == RobotStatus.ERROR
    _block_joints_2_and_3_at(rig, 0.0)  # the operator takes the object away

    answer = _recoverer(world, rig)(None)
    _until_answered(rig, answer)

    assert answer.result() is RecoveryOutcome.CLEARED
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)
    assert _last(rig.states).status == RobotStatus.AVAILABLE


def test_a_recover_call_on_an_arm_that_reads_error_after_a_missed_blocking_move_moves_it_to_the_start_pose(world, rig):
    rig.rest()
    rig.vendor.stuck = True
    missed = _sync_caller(world, rig)(command.JointPosition(RAISED))
    _until_answered(rig, missed, within_s=120)
    assert _last(rig.states).status == RobotStatus.ERROR
    rig.vendor.stuck = False

    answer = _recoverer(world, rig)(None)
    _until_answered(rig, answer)

    assert answer.result() is RecoveryOutcome.CLEARED
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)
    assert _last(rig.states).status == RobotStatus.AVAILABLE


def test_a_recover_call_whose_start_move_misses_answers_the_miss(world, rig):
    rig.raise_arm()
    _block_joints_2_and_3_at(rig, 0.3)
    rig.tick(20)
    rig.vendor.stuck = True

    answer = _recoverer(world, rig)(None)
    _until_answered(rig, answer, within_s=120)

    with pytest.raises(DeviceFault) as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, TimeoutError)
    assert _last(rig.states).status == RobotStatus.ERROR


_START_MOVE_LOG = 'Moving the arm to the start pose'


def test_a_ready_call_after_a_missed_start_moves_the_arm_to_the_start_pose_again(world, rig, caplog):
    caplog.set_level(logging.INFO)
    rig.vendor.stuck = True
    rig.ready()
    ready = _readier(world, rig)

    missed = ready(None)
    _until_answered(rig, missed, within_s=120)
    with pytest.raises(DeviceFault) as answered:
        missed.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, TimeoutError)
    assert caplog.text.count(_START_MOVE_LOG) == 2

    rig.vendor.stuck = False
    reached = ready(None)
    _until_answered(rig, reached, within_s=120)
    assert reached.result() is None
    assert caplog.text.count(_START_MOVE_LOG) == 3
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)

    after = ready(None)
    rig.tick()
    assert after.result() is None
    assert caplog.text.count(_START_MOVE_LOG) == 3


def test_a_chain_fault_while_a_ready_call_retries_a_missed_start_answers_it_and_holds_the_arm_as_lost(world, rig):
    rig.vendor.stuck = True
    rig.ready()
    rig.vendor.stuck = False
    _fail_the_first_move(rig.vendor)

    answer = _readier(world, rig)(None)
    _until_answered(rig, answer)
    rig.tick(10)

    with pytest.raises(DeviceFault, match='CAN write failed') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    _assert_held_as_a_lost_arm(rig, rig.vendor)


def test_a_ready_call_after_a_reached_start_does_not_move_the_arm_to_the_start_pose(world, rig, caplog):
    caplog.set_level(logging.INFO)
    rig.ready()
    rig.commands.push(command.JointPosition(PARK))
    rig.tick(0.5)

    answer = _readier(world, rig)(None)
    rig.tick()

    assert answer.result() is None
    assert caplog.text.count(_START_MOVE_LOG) == 1
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)


def test_a_move_that_misses_its_target_puts_no_error_on_the_state(world, rig):
    """A miss is an arm that reads ERROR over a chain that answers, and the arm takes the next command."""
    rig.rest()
    rig.vendor.stuck = True
    answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
    _until_answered(rig, answer, within_s=120)

    with pytest.raises(DeviceFault) as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, TimeoutError)
    assert not any(isinstance(data, pimm.SignalError) for _, data in rig.states.emitted + rig.grips.emitted)


def test_a_blocking_move_with_a_malformed_command_answers_its_own_error_and_not_a_device_fault(world, rig):
    """A command the driver cannot turn into a target is the asker's error, and the arm never sees it."""
    rig.rest()
    far = geom.Transform3D(translation=np.array([10.0, 0.0, 0.0]), rotation=geom.Rotation.identity)
    answer = _sync_caller(world, rig)(command.CartesianPosition(pose=far))
    _until_answered(rig, answer, within_s=5)

    with pytest.raises(ValueError, match='out of reach'):
        answer.result()


@pytest.mark.parametrize('site', [Site.CHAIN_READ, Site.CHAIN_COMMAND])
def test_a_fault_that_prevents_a_verified_park_keeps_the_arm_powered(caplog, site):
    watch = Watch(site, persistent=True)
    rig = Rig(watch=watch)
    rig.raise_arm()
    watch.armed = True
    rig.tick(30)
    assert 'Shutdown blocked' in caplog.text
    assert not rig.vendor.released_at
    assert not rig.vendor.closed
    rig.loop.close()


def _gripper(world, rig: Rig) -> pimm.calls.Caller[float, None]:
    caller = pimm.calls.ControlSystemCaller[float, None](rig.driver)
    wire_call(world, caller, rig.driver.sync_grip)
    return caller


def test_a_chain_fault_during_a_grip_move_answers_it_with_an_arm_fault(world, rig):
    rig.raise_arm()
    answer = _gripper(world, rig)(0.8)
    rig.tick()
    assert not answer.done(), 'the grip move ended before the chain failed'
    read = rig.vendor.get_observations
    failures = [OSError('CAN read failed')]

    def read_once_failing():
        if failures:
            raise failures.pop()
        return read()

    rig.vendor.get_observations = read_once_failing
    _until_answered(rig, answer)

    with pytest.raises(DeviceFault, match='CAN read failed') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, yam.ChainFault)


def test_a_grip_move_with_no_fault_answers_once_the_fingers_arrive(world, rig):
    rig.raise_arm()
    answer = _gripper(world, rig)(0.8)
    _until_answered(rig, answer)

    assert answer.result() is None
    assert rig.vendor._pos[6] == pytest.approx(0.2, abs=0.05)


def _after_the_first_fault(emitter: RecordingEmitter) -> list:
    values = [data for _, data in emitter.emitted]
    first = next(i for i, data in enumerate(values) if isinstance(data, DeviceFault))
    return values[first:]


def test_a_chain_fault_is_published_once_and_the_park_after_it_publishes_no_readings(rig):
    _lose_the_chain(rig)

    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    for emitter in (rig.states, rig.grips):
        after = _after_the_first_fault(emitter)
        assert len(after) == 1, f'{len(after) - 1} values replaced the fault during or after the park'
        assert isinstance(after[0], DeviceFault) and after[0].kind is FaultKind.ARM


def test_a_shutdown_with_no_fault_publishes_the_parked_readings(rig):
    rig.raise_arm()
    published = len(rig.states.emitted)

    rig.finish()

    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert len(rig.states.emitted) > published
    parked = _last(rig.states)
    assert isinstance(parked, yam.YamState) and parked.status == RobotStatus.AVAILABLE
    np.testing.assert_allclose(parked.q, PARK, atol=0.005)
    assert not any(isinstance(data, pimm.SignalError) for _, data in rig.states.emitted + rig.grips.emitted)


@pytest.mark.parametrize('site', CHAIN_SITES)
def test_a_chain_outage_that_blocks_the_shutdown_leaves_the_error_on_the_state_and_the_grip(site):
    watch = Watch(site, persistent=True)
    rig = Rig(watch=watch)
    rig.raise_arm()
    watch.armed = True
    rig.tick(30)

    assert not rig.vendor.released_at
    for emitter in (rig.states, rig.grips):
        error = _last(emitter)
        assert isinstance(error, DeviceFault) and error.kind is FaultKind.ARM
    rig.loop.close()


class SettledStateFails(RecordingEmitter):
    """Refuses every state that reports the arm settled; the reports while the arm moves still go out."""

    def _emit(self, data, time: pimm.Time):
        if data.status is not RobotStatus.BUSY:
            raise OSError('state transport closed')
        super()._emit(data, time)


class FailsOnceStopped(RecordingEmitter):
    """Refuses every emit once the rig is asked to stop, standing for a transport that closed at shutdown."""

    def __init__(self, stop):
        super().__init__()
        self.stop = stop

    def _emit(self, data, time: pimm.Time):
        if self.stop.stopped:
            raise OSError('transport closed')
        super()._emit(data, time)


def test_a_shutdown_with_every_publish_failing_still_parks_and_releases(caplog):
    rig = Rig()
    rig.raise_arm()
    rig.driver.state._internal[:] = [FailsOnceStopped(rig.stop)]
    rig.driver.grip._internal[:] = [FailsOnceStopped(rig.stop)]
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed
    assert caplog.text.count('Publishing the arm state failed during shutdown') == 1


def test_a_verified_park_releases_even_when_its_report_fails(caplog):
    rig = Rig()
    rig.raise_arm()
    rig.driver.state._internal[:] = [SettledStateFails()]
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed
    assert 'Publishing the arm state failed during shutdown' in caplog.text


class I2rtChain(yam._FakeYam):
    """The friction part of the hardware chain of i2rt. Each ``update`` stores the friction torque that i2rt adds
    (i2rt motor_chain_robot.py:359): ``_coulomb_friction * sign(speed)`` at the speed of ``_joint_state``."""

    def __init__(self):
        super().__init__()
        self._joint_state = types.SimpleNamespace(vel=np.zeros(7))
        self.friction_torques: list[np.ndarray] = []

    def update(self) -> None:
        on = self.use_coulomb_friction
        self.friction_torques.append(self._coulomb_friction * np.sign(self._joint_state.vel) if on else np.zeros(7))


def _i2rt_chain(gravity_comp_factor, use_coulomb_friction) -> I2rtChain:
    """A fake chain that i2rt opens with these arguments. As i2rt does, it reports the gravity compensation that the
    driver passed, or i2rt's own if the driver passed none, and 1.0 for the gripper motor. It takes the friction flag
    with i2rt's own friction values."""
    chain = I2rtChain()
    arm = I2RT_GRAVITY_COMP if gravity_comp_factor is None else gravity_comp_factor
    chain.gravity_comp_factor = np.append(arm, 1.0)
    chain.use_coulomb_friction = use_coulomb_friction
    chain._coulomb_friction = np.append(I2RT_COULOMB_FRICTION, 0.0)
    return chain


@pytest.fixture
def chains(monkeypatch) -> dict[str, yam._FakeYam]:
    """The fake chain that i2rt opens for each driver, keyed by its CAN channel."""
    opened: dict[str, yam._FakeYam] = {}

    def get_yam_robot(channel, gravity_comp_factor, use_coulomb_friction, **_):
        opened[channel] = _i2rt_chain(gravity_comp_factor, use_coulomb_friction)
        return opened[channel]

    monkeypatch.setattr('i2rt.robots.get_robot.get_yam_robot', get_yam_robot)
    return opened


def _run_until(loop: Iterator[pimm.Command], done: Callable[[], bool], steps: int = 20_000) -> None:
    for _ in range(steps):
        if done():
            return
        next(loop)
    raise AssertionError('the world did not reach the state the test waits for')


def _grip(rx: pimm.SignalReceiver[float]) -> float | None:
    msg = rx.read()
    return None if msg is None else msg.data


def _a_trial_after_a_closed_trial(rig: Embodiment, prepare_args: dict, sides: list[str]) -> list[float | None]:
    """Close each gripper as a policy does at the end of a trial, then ready the next trial with
    ``prepare_args``. Returns the grip that each arm reads, in the order of ``sides``, once every prepare call
    has an answer.

    ``sides`` holds the suffix of each arm's ``grip`` and ``target_grip`` signals.
    """
    with pimm.World(virtual_time=True) as world:
        close = {s: world.pair(rig.commands[f'{keys.TARGET_GRIP}{s}'].dest) for s in sides}
        grips = {s: world.pair(rig.observations[f'{keys.GRIP}{s}'].source) for s in sides}
        prepare = {name: world.pair(handler) for name, handler in rig.prepare_handlers.items()}
        loop = world.start(list(rig.control_systems))

        for emitter in close.values():
            emitter.emit(CLOSED)
        _run_until(loop, lambda: all((g := _grip(rx)) is not None and g > CLOSED - _GRIP_TOL for rx in grips.values()))

        answers = [prepare[name](arg) for name, arg in prepare_args.items()]
        _run_until(loop, lambda: all(a.done() for a in answers))
        for answer in answers:
            answer.result()
        return [_grip(grips[s]) for s in sides]


def test_a_bimanual_trial_starts_with_both_grippers_open_after_a_trial_that_closed_them(chains):
    rig = yam_eval.bimanual.override(embodiment=embodiment_cfg.yam_bimanual.override(cameras={})).instantiate()
    (trial,) = rig.tasks()

    grips = _a_trial_after_a_closed_trial(rig.embodiment, trial.prepare_args, [f'.{s}' for s in keys.BIMANUAL_ARMS])

    assert all(g is not None and g < _GRIP_TOL for g in grips), grips
    assert len(chains) == 2
    for chain in chains.values():
        assert chain.last_command is not None and chain.last_command[6] == pytest.approx(1.0)  # the chain's 1 is open


def test_a_single_arm_trial_starts_with_the_gripper_open_after_a_trial_that_closed_it(chains):
    rig = embodiment_cfg.yam.instantiate()
    start = {eval_keys.ARM: command.JointPosition(np.asarray(roboarm_cfg.YAM_NOMINAL_JOINTS)), eval_keys.GRIPPER: OPEN}

    (grip,) = _a_trial_after_a_closed_trial(rig, start, [''])

    assert grip is not None and grip < _GRIP_TOL, grip
    (chain,) = chains.values()
    assert chain.last_command is not None and chain.last_command[6] == pytest.approx(1.0)


class _Idle(Policy):
    """Commands nothing, so an episode runs until the test ends it."""

    def __init__(self):
        self.observed = False

    def run(self, runtime) -> PolicyRun:
        yield
        while True:
            self.observed = True
            yield Step({}, runtime.time_ns + 100_000_000)


def _record_an_episode(rig: Embodiment, root: Path) -> dict[str, Any]:
    """Run one episode of ``_Idle`` on ``rig``, record it under ``root``, and return the statics it recorded."""
    harness, policy = Harness(rig), _Idle()
    with pimm.World(virtual_time=True) as world:
        wire.wire_embodiment(world, harness, rig)
        perform = world.pair(harness.perform_task)
        done = world.pair(harness.done)
        loop = world.start([harness, *rig.control_systems])
        answer = perform(Rollout(Task('idle', None), policy, LocalDatasetWriter(root)))
        _run_until(loop, lambda: policy.observed)
        done.emit({eval_keys.SUCCESS: True})
        _run_until(loop, answer.done)
        assert answer.result()[eval_keys.TERMINATED]
    return LocalDataset(root)[0].static


@pytest.mark.parametrize(
    'rig, signals, arm_meta',
    [
        (
            embodiment_cfg.yam_bimanual_yambox.override(cameras={}),
            [f'{keys.ROBOT_STATE}.{side}{keys.JOINTS_SUFFIX}' for side in keys.BIMANUAL_ARMS],
            {**STATION_ARM_META, roboarm_keys.COULOMB_FRICTION_FADE: STATION_FADE_META},
        ),
        (embodiment_cfg.yam, [keys.JOINTS], I2RT_ARM_META),
    ],
    ids=['yambox', 'one-arm'],
)
def test_an_episode_records_the_compensation_that_each_chain_runs(chains, tmp_path, rig, signals, arm_meta):
    static = _record_an_episode(rig.instantiate(), tmp_path)
    assert {key: static[key] for key in arm_meta} == {key: dict.fromkeys(signals, v) for key, v in arm_meta.items()}


def _all_at(chains: dict[str, yam._FakeYam], joints: np.ndarray) -> bool:
    return all(np.allclose(chain._pos[:6], joints, atol=0.005) for chain in chains.values())


def test_no_arm_idle_parks_from_the_ready_call_of_an_episode_until_the_harness_answers_it(chains):
    rig = embodiment_cfg.yam_bimanual.override(cameras={}, park_after_idle_s=1.0).instantiate()
    harness, policy = Harness(rig), _Idle()
    with pimm.World(virtual_time=True) as world:
        wire.wire_embodiment(world, harness, rig)
        perform = world.pair(harness.perform_task)
        done = world.pair(harness.done)
        loop = world.start([harness, *rig.control_systems])
        answer = perform(Rollout(Task('idle', None), policy, None))
        _run_until(loop, lambda: policy.observed)
        assert len(chains) == 2 and _all_at(chains, RAISED)
        idle_until = world.clock.now() + 3.0
        _run_until(loop, lambda: not _all_at(chains, RAISED) or world.clock.now() >= idle_until)
        assert _all_at(chains, RAISED), 'an arm moved to its park pose while it waited for a command of the policy'
        done.emit({eval_keys.SUCCESS: True})
        _run_until(loop, answer.done)
        assert answer.result()[eval_keys.TERMINATED]
        _run_until(loop, lambda: _all_at(chains, PARK))


def _opened_with(**kwargs) -> dict:
    """Start a ``Robot`` built with ``kwargs`` and return what it asked its vendor factory for."""
    seen = {}

    def connect(channel, sim, compensation):
        seen.update(channel=channel, sim=sim, compensation=compensation)
        return yam._FakeYam()

    robot = yam.Robot('can0', connect=connect, **kwargs)
    with pimm.World() as world:
        loop = world.start([robot])
        next(loop)  # the chain is opened before the driver yields for the first time
    return seen


def test_the_driver_hands_its_compensation_to_the_chain_factory():
    assert _opened_with(compensation=STATION_COMPENSATION)['compensation'] is STATION_COMPENSATION


def test_a_driver_given_no_compensation_asks_for_the_compensation_of_i2rt():
    assert _opened_with()['compensation'] is I2RT_COMPENSATION


def _connected(monkeypatch, compensation: Compensation) -> tuple[dict[str, Any], I2rtChain]:
    """Open a hardware chain through the factory of the driver. Return what it asked i2rt for, and the chain."""
    asked = {}

    def get_yam_robot(channel, **kwargs):
        asked.update(kwargs)
        return _i2rt_chain(kwargs['gravity_comp_factor'], kwargs['use_coulomb_friction'])

    monkeypatch.setattr('i2rt.robots.get_robot.get_yam_robot', get_yam_robot)
    chain = yam._connect('can0', False, compensation)
    yam._set_coulomb_friction(chain, compensation, sim=False)
    return asked, chain


def test_a_station_hands_its_gravity_model_to_i2rt(monkeypatch):
    """i2rt holds a joint against a gravity model of its own, and a joint that model reads short settles below
    where it is sent. The factors and the mass a station measured are no use to it unless the driver passes them."""
    asked, _ = _connected(monkeypatch, STATION_COMPENSATION)
    np.testing.assert_array_equal(asked['gravity_comp_factor'], STATION_GRAVITY_COMP)
    assert asked['ee_mass'] == STATION_EE_MASS


def test_a_compensation_that_names_nothing_leaves_i2rt_its_own(monkeypatch):
    """Every YAM shares i2rt's model until a station measures a better one; naming none has to mean that,
    rather than a vector of ones that would turn the compensation off."""
    asked, chain = _connected(monkeypatch, I2RT_COMPENSATION)
    assert asked['gravity_comp_factor'] is None and asked['ee_mass'] is None
    assert not chain.use_coulomb_friction
    np.testing.assert_array_equal(chain._coulomb_friction, [*I2RT_COULOMB_FRICTION, 0.0])


def test_a_station_runs_its_own_coulomb_friction_from_the_start(monkeypatch):
    """i2rt takes the friction flag but reads the values from its arm config. A chain that opened with the flag on
    would run those values until the driver set the station's."""
    asked, chain = _connected(monkeypatch, STATION_COMPENSATION)
    assert asked['use_coulomb_friction'] is False
    assert chain.use_coulomb_friction
    np.testing.assert_array_equal(chain._coulomb_friction, [*STATION_COULOMB_FRICTION, 0.0])


def test_coulomb_friction_with_no_values_runs_the_values_of_i2rt(monkeypatch):
    _, chain = _connected(monkeypatch, Compensation(use_coulomb_friction=True))
    assert chain.use_coulomb_friction
    np.testing.assert_array_equal(chain._coulomb_friction, [*I2RT_COULOMB_FRICTION, 0.0])


# A YAM joint at rest reads speeds of up to this
MAX_REST_SPEED_NOISE_RAD_S = 0.007
FADED_COMPENSATION = dataclasses.replace(STATION_COMPENSATION, coulomb_friction_fade=STATION_FADE)
STATION_FRICTION_TORQUE = np.array([*STATION_COULOMB_FRICTION, 0.0])
SPEEDS_AT_REST = [0.005, -0.005, MAX_REST_SPEED_NOISE_RAD_S, -MAX_REST_SPEED_NOISE_RAD_S]


def _friction_torque_at(chain: I2rtChain, speed: float) -> np.ndarray:
    """Run one ``update`` of ``chain`` with each motor at ``speed``. Return the friction torque that it sends."""
    chain._joint_state = types.SimpleNamespace(vel=np.full(7, speed))
    chain.update()
    return chain.friction_torques[-1]


@pytest.mark.parametrize('speed', [*SPEEDS_AT_REST, 0.015, -0.015, 0.1, -0.1])
def test_a_compensation_with_no_fade_adds_the_full_coulomb_friction_at_any_speed(monkeypatch, speed):
    _, chain = _connected(monkeypatch, STATION_COMPENSATION)
    np.testing.assert_array_equal(_friction_torque_at(chain, speed), np.sign(speed) * STATION_FRICTION_TORQUE)


@pytest.mark.parametrize('speed', SPEEDS_AT_REST)
def test_a_fade_adds_no_coulomb_friction_at_the_speed_noise_of_a_joint_at_rest(monkeypatch, speed):
    """A torque that changes direction with the noise of a speed reading makes an arm at rest rattle."""
    _, chain = _connected(monkeypatch, FADED_COMPENSATION)
    np.testing.assert_allclose(_friction_torque_at(chain, speed), 0.0, atol=1e-9)


@pytest.mark.parametrize('speed, share', [(0.015, 0.5), (-0.015, -0.5), (0.1, 1.0), (-0.1, -1.0)])
def test_a_fade_adds_the_coulomb_friction_in_the_direction_that_the_joint_moves(monkeypatch, speed, share):
    _, chain = _connected(monkeypatch, FADED_COMPENSATION)
    np.testing.assert_allclose(_friction_torque_at(chain, speed), share * STATION_FRICTION_TORQUE, atol=1e-12)


def test_an_update_that_started_before_the_fade_adds_no_coulomb_friction_at_rest(monkeypatch):
    """i2rt's control thread can be in an ``update`` that it looked up before the driver wrapped it, and read the
    friction flag after the driver turned it on."""

    def get_yam_robot(channel, gravity_comp_factor, use_coulomb_friction, **_):
        chain = _i2rt_chain(gravity_comp_factor, use_coulomb_friction)
        chain._joint_state = types.SimpleNamespace(vel=np.full(7, MAX_REST_SPEED_NOISE_RAD_S))
        return chain

    monkeypatch.setattr('i2rt.robots.get_robot.get_yam_robot', get_yam_robot)
    chain = yam._connect('can0', False, FADED_COMPENSATION)
    yam._set_coulomb_friction(chain, FADED_COMPENSATION, sim=False)
    I2rtChain.update(chain)
    np.testing.assert_allclose(chain.friction_torques[-1], 0.0, atol=1e-9)


def test_a_chain_that_fades_its_friction_reports_the_full_coulomb_friction(monkeypatch):
    _, chain = _connected(monkeypatch, FADED_COMPENSATION)
    _friction_torque_at(chain, 0.0)
    np.testing.assert_array_equal(chain.get_robot_info()[yam._COULOMB_FRICTION], STATION_FRICTION_TORQUE)


@pytest.mark.parametrize('speed', [0.005, 0.1, -0.1])
def test_a_fade_with_the_friction_off_adds_no_coulomb_friction(monkeypatch, speed):
    _, chain = _connected(monkeypatch, dataclasses.replace(FADED_COMPENSATION, use_coulomb_friction=False))
    np.testing.assert_array_equal(_friction_torque_at(chain, speed), np.zeros(7))


@pytest.mark.parametrize(
    'zero_below, full_from',
    [(0.02, 0.01), (0.01, 0.01), (-0.01, 0.02), (0.01, math.nan), (0.01, math.inf)],
    ids=['reversed', 'equal', 'negative', 'nan', 'infinite'],
)
def test_a_friction_fade_that_does_not_rise_from_a_non_negative_speed_is_refused(zero_below, full_from):
    with pytest.raises(ValueError, match='friction fade'):
        FrictionFade(zero_below_rad_s=zero_below, full_from_rad_s=full_from)


def _chain_without_a_speed_reading() -> I2rtChain:
    chain = I2rtChain()
    chain._joint_state = types.SimpleNamespace()
    return chain


@pytest.mark.parametrize('make_chain', [yam._FakeYam, _chain_without_a_speed_reading], ids=['no-update', 'no-speed'])
def test_a_fade_on_a_chain_that_lacks_what_it_reads_is_refused_with_the_friction_off(monkeypatch, make_chain):
    chain = make_chain()
    monkeypatch.setattr('i2rt.robots.get_robot.get_yam_robot', lambda channel, **_: chain)
    with pytest.raises((TypeError, AttributeError)):
        yam._set_coulomb_friction(yam._connect('can0', False, FADED_COMPENSATION), FADED_COMPENSATION, sim=False)
    assert not chain.use_coulomb_friction


def test_a_fade_that_the_chain_cannot_take_parks_and_releases_the_chain_before_it_raises(monkeypatch):
    rig = Rig(compensation=FADED_COMPENSATION)
    monkeypatch.setattr('i2rt.robots.get_robot.get_yam_robot', lambda channel, **_: rig.vendor)
    rig.driver._connect = yam._connect
    with pytest.raises(TypeError, match='_FrictionLoop'):
        rig.tick(30)
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed and not rig.vendor.use_coulomb_friction


class FakeMotorChain:
    """Seven motors for i2rt's ``MotorChainRobot``: they hold at ``pos``, report ``vel`` and ``eff``, and keep each
    torque sent."""

    running = True

    def __init__(self):
        self.pos = np.full(7, 0.5)
        self.vel = np.zeros(7)
        self.eff = np.zeros(7)
        self.torques: list[np.ndarray] = []

    def __len__(self) -> int:
        return 7

    def read_states(self) -> list[types.SimpleNamespace]:
        return [
            types.SimpleNamespace(pos=pos, vel=speed, eff=eff, temp_mos=0.0, temp_rotor=0.0, timestamp=0.0)
            for pos, speed, eff in zip(self.pos, self.vel, self.eff, strict=True)
        ]

    def set_commands(self, torques: np.ndarray, **_) -> list[types.SimpleNamespace]:
        self.torques.append(np.array(torques))
        return self.read_states()

    def _set_commands(self, commands: list[Any]) -> list[Any]:
        return []

    def close(self) -> None:
        pass


def test_the_friction_fade_runs_on_the_hardware_chain_of_i2rt(monkeypatch):
    """The fade reads and wraps private members of i2rt's chain, so an i2rt that moves them fails here."""
    motor_chain_robot = pytest.importorskip('i2rt.robots.motor_chain_robot')
    motors = FakeMotorChain()

    def get_yam_robot(channel, use_coulomb_friction, **_):
        return motor_chain_robot.MotorChainRobot(
            motor_chain=motors,
            use_gravity_comp=False,
            gripper_index=6,
            gripper_limits=np.array([0.0, 1.0]),
            joint_limits=np.array([[-3.0, 3.0]] * 6),
            kp=np.full(7, 10.0),
            kd=np.ones(7),
            coulomb_friction=np.zeros(7),
            use_coulomb_friction=use_coulomb_friction,
            zero_gravity_mode=False,
        )

    monkeypatch.setattr('i2rt.robots.get_robot.get_yam_robot', get_yam_robot)
    chain = yam._connect('can0', False, FADED_COMPENSATION)
    yam._set_coulomb_friction(chain, FADED_COMPENSATION, sim=False)
    chain.close()  # stops the control thread of i2rt, so the test runs each cycle below
    for speed, share in ((0.005, 0.0), (0.1, 1.0), (-0.1, -1.0)):
        motors.vel = np.full(7, speed)
        chain.update()  # i2rt reads the speed of the cycle before
        chain.update()
        np.testing.assert_allclose(motors.torques[-1], share * STATION_FRICTION_TORQUE, atol=1e-12)


def _i2rt_chain_of_one_motor(answer):
    """i2rt's CAN motor chain over one DM4310 on i2rt's own CAN interface, whose bus reads ``answer()``."""
    dm_driver = pytest.importorskip('i2rt.motor_drivers.dm_driver')
    utils = pytest.importorskip('i2rt.motor_drivers.utils')
    interface = object.__new__(dm_driver.DMSingleMotorCanInterface)
    interface.__dict__.update(
        control_mode=dm_driver.ControlMode.MIT,
        cmd_idoffset=dm_driver.ControlMode.get_id_offset(dm_driver.ControlMode.MIT),
        receive_mode=utils.ReceiveMode.p16,
        name='can_arm',
        bus=types.SimpleNamespace(send=lambda message: None, channel_info='can0'),
        _receive_message=lambda motor_id, timeout: answer(),
        try_receive_message=lambda motor_id: None,
    )
    chain = object.__new__(dm_driver.DMChainCanInterface)
    chain.__dict__.update(
        motor_list=[(1, 'DM4310')],
        channel='can0',
        motor_direction=[1],
        motor_offset=[0.0],
        motor_interface=interface,
        commands=[dm_driver.MotorCmd()],
        command_lock=threading.Lock(),
        state_lock=threading.Lock(),
        running=True,
        enable_auto_recovery=False,
        same_bus_device_driver=None,
        _report_interval=10.0,
        _rate_recorder=contextlib.nullcontext(),
    )
    return chain, utils.ReceiveMode.p16.get_receive_id(1)


def test_the_estop_report_sees_a_motor_of_i2rt_that_stops_answering(monkeypatch):
    """The e-stop report wraps a private member of i2rt's chain and matches an error text, so an i2rt that changes
    either fails here."""
    monkeypatch.setattr('time.sleep', lambda seconds: None)
    chain, _ = _i2rt_chain_of_one_motor(lambda: None)
    silent = yam._watch_for_silent_motors(chain)
    with pytest.raises(AssertionError):
        chain._set_torques_and_update_state()
    assert not chain.running
    assert silent.is_set()


def test_the_estop_report_does_not_take_a_motor_error_of_i2rt_for_a_silent_motor():
    can = pytest.importorskip('can')
    error_code = 0x8  # a DM error code other than 0x1, which reads as no error
    chain, answer_id = _i2rt_chain_of_one_motor(
        lambda: can.Message(arbitration_id=answer_id, data=[error_code << 4, 0, 0, 0, 0, 0, 0, 0])
    )
    silent = yam._watch_for_silent_motors(chain)
    with pytest.raises(RuntimeError, match='Motor error detected'):
        chain._set_torques_and_update_state()
    assert not chain.running
    assert not silent.is_set()


GRIPPER_OPEN_RAD = 6.57  # the motor turn over the stroke of i2rt's linear 4310 gripper, which closes at 0 rad
OBJECT_AT_RAD = 2.0  # where the fingers meet an object
STALL_EFFORT_NM = 0.5  # i2rt's limiter finds a stall when the mean gripper effort over its window passes this
STALL_WINDOW_S = 0.1  # the window of i2rt's limiter
SQUEEZE_CAP_N = 20.0  # its torque is past STALL_EFFORT_NM
GRIPPER_KP = 20.0  # i2rt's kp for the gripper motor
GRIPPER_KD = 0.5  # i2rt's kd for the gripper motor
ARM_TARGET = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6])
CHAIN_CLOSED, CHAIN_OPEN = 0.0, 1.0  # the grip as the chain takes it


def _gripper_torque_nm(force_n: float) -> float:
    """The torque of i2rt's limiter for ``force_n``: 0.096 m of stroke over 6.57 rad, and 0.3 Nm against friction."""
    return force_n * 0.096 / GRIPPER_OPEN_RAD + 0.3


class GripperMotors(FakeMotorChain):
    """A ``FakeMotorChain`` whose gripper motor runs the P-D law of a DM motor at its own state every ``LOOP_S``, for
    one ``STEP_S`` per command.

    The reply gives the position and speed at command arrival. Its effort is the torque at that state after the limit.
    A DM motor reply frame carries all three readings. The fake keeps each command and the torque that the P-D loop
    asks for at its arrival. The motor gives at most ``MAX_TORQUE_NM``, less near ``MAX_SPEED_RAD_S``, against
    ``FRICTION_NM``. The fingers stop at ``stop_at``.
    """

    STEP_S = 0.001
    # i2rt does not give the rate of the P-D loop in the DM firmware, so this rate is an unverified assumption. With a
    # loop of one STEP_S, kd * STEP_S / INERTIA is 1.25, and the capped close oscillates.
    LOOP_S = 0.0001
    INERTIA = 4e-4  # kg m^2
    FRICTION_NM = 0.3
    MAX_TORQUE_NM = 7.0
    MAX_SPEED_RAD_S = 20.0

    def __init__(self, stop_at: float, start_at: float):
        super().__init__()
        self.stop_at = stop_at
        self.pos[6] = start_at
        self.now = 0.0
        self.forget()

    def forget(self) -> None:
        """Forget the commands and the samples."""
        self.commands: list[np.ndarray] = []
        self.asked: list[float] = []
        self.efforts: list[float] = []
        self.at_object: list[bool] = []
        self.positions: list[float] = []
        self.velocities: list[float] = []

    def set_commands(self, torques: np.ndarray, **commands) -> list[types.SimpleNamespace]:
        pos, vel, kp, kd = commands['pos'], commands['vel'], commands['kp'], commands['kd']  # what i2rt passes
        self.commands.append(np.stack([torques, pos, vel, kp, kd]))
        gripper = (torques[6], pos[6], vel[6], kp[6], kd[6])
        self.asked.append(self._apply(*gripper))
        reply = self.read_states()
        self.efforts.append(float(self.eff[6]))
        self.at_object.append(self.pos[6] == self.stop_at)
        self.positions.append(self.pos[6])
        self.velocities.append(self.vel[6])
        for _ in range(round(self.STEP_S / self.LOOP_S)):
            self._apply(*gripper)
            self._move()
        self.now += self.STEP_S
        return reply

    def _apply(self, torque: float, pos: float, vel: float, kp: float, kd: float) -> float:
        """Set the gripper effort to the limited P-D torque at the state, and return the torque before the limit."""
        q, v = self.pos[6], self.vel[6]
        asked = torque + kp * (pos - q) + kd * (vel - v)
        limit = self.MAX_TORQUE_NM * (1 - min(abs(v) / self.MAX_SPEED_RAD_S, 1.0) if asked * v > 0 else 1.0)
        self.eff[6] = float(np.clip(asked, -limit, limit))
        return asked

    def _move(self) -> None:
        """Move the gripper by its effort for one ``LOOP_S``."""
        q, v, torque = self.pos[6], self.vel[6], self.eff[6]
        if v == 0 and abs(torque) <= self.FRICTION_NM:
            new_v = 0.0
        else:
            new_v = v + (torque - self.FRICTION_NM * np.sign(v or torque)) / self.INERTIA * self.LOOP_S
            new_v = 0.0 if v * new_v < 0 else new_v  # friction stops the motor and does not turn it back
        self.pos[6] = max(q + new_v * self.LOOP_S, self.stop_at)
        self.vel[6] = 0.0 if self.pos[6] == self.stop_at else new_v

    def closing_torques(self) -> np.ndarray:
        return -np.asarray(self.asked)

    def closing_speeds(self) -> np.ndarray:
        return -np.asarray(self.velocities)

    def first_stall_step(self) -> int | None:
        """The first step after the fingers stood at the object for a window of the limiter, with a mean effort past
        ``STALL_EFFORT_NM``. i2rt's limiter has found a stall by this step, and it can find one earlier. None if no step
        came after such a window."""
        window = round(STALL_WINDOW_S / self.STEP_S)
        for end in range(window, len(self.efforts)):
            if (
                all(self.at_object[end - window : end])
                and abs(np.mean(self.efforts[end - window : end])) > STALL_EFFORT_NM
            ):
                return end
        return None


def test_the_fake_gripper_reports_the_stop_in_one_reply():
    start_at = OBJECT_AT_RAD + 0.0005
    motors = GripperMotors(stop_at=OBJECT_AT_RAD, start_at=start_at)
    motors.vel[6] = -1.0
    zeros = np.zeros(7)
    command = {
        'pos': np.full(7, OBJECT_AT_RAD - 0.05),
        'vel': zeros,
        'kp': np.full(7, GRIPPER_KP),
        'kd': np.full(7, GRIPPER_KD),
    }

    moving = motors.set_commands(zeros, **command)[6]
    stopped = motors.set_commands(zeros, **command)[6]

    assert (moving.pos, moving.vel, moving.eff) == pytest.approx((start_at, -1.0, -0.51))
    assert (stopped.pos, stopped.vel, stopped.eff) == pytest.approx((OBJECT_AT_RAD, 0.0, -1.0))


I2RT_GRIPPER_FORCE_LIMIT_N = 50.0  # the gripper force limit that i2rt's get_yam_robot opens a chain with


def _gripper_chain(monkeypatch, stop_at: float = OBJECT_AT_RAD, start_at: float = GRIPPER_OPEN_RAD):
    """i2rt's hardware chain over ``GripperMotors``, with the gripper force limit of i2rt's ``get_yam_robot``. Its
    control thread is stopped, so each ``update`` runs one cycle."""
    motor_chain_robot = pytest.importorskip('i2rt.robots.motor_chain_robot')
    motors = GripperMotors(stop_at, start_at)
    monkeypatch.setattr('i2rt.robots.utils.time', types.SimpleNamespace(time=lambda: motors.now))
    monkeypatch.setattr(yam, '_limit_gripper', functools.partial(yam._limit_gripper, now=lambda: motors.now))
    chain = motor_chain_robot.MotorChainRobot(
        motor_chain=motors,
        use_gravity_comp=False,
        gripper_index=6,
        gripper_limits=np.array([0.0, GRIPPER_OPEN_RAD]),
        joint_limits=np.array([[-3.0, 3.0]] * 6),
        kp=np.array([10.0] * 6 + [GRIPPER_KP]),  # i2rt's kp and kd for the gripper motor
        kd=np.array([1.0] * 6 + [GRIPPER_KD]),
        limit_gripper_force=I2RT_GRIPPER_FORCE_LIMIT_N,
        zero_gravity_mode=False,
    )
    chain.close()
    # The control thread ran a number of updates that changes from run to run. A clock past their stamps keeps each
    # run the same. On a rig the chain runs at rest before the gripper closes, so one window of updates at rest fills
    # the effort window of the limiter.
    motors.now = 1e4
    for _ in range(round(STALL_WINDOW_S / motors.STEP_S)):
        chain.update()
    motors.forget()
    return chain, motors


def _opened_by_a_driver(chain, gripper_force_cap_n: float | None, grasp_tuning: GraspTuning | None = None) -> yam.Robot:
    """A driver with ``gripper_force_cap_n`` that opened ``chain`` and stopped before a park, which the arm of the
    stopped chain never ends. The driver caps the chain before it yields for the first time."""
    rig = Rig(gripper_force_cap_n=gripper_force_cap_n, grasp_tuning=grasp_tuning)
    rig.driver._connect = lambda channel, sim, compensation: chain
    next(rig.loop)
    rig.loop.close()
    return rig.driver


def _run(chain, motors: GripperMotors, grip: float, seconds: float) -> None:
    """Command ``ARM_TARGET`` and ``grip`` (0 closed, 1 open), and run ``seconds`` of updates."""
    chain.command_joint_pos(np.append(ARM_TARGET, grip))
    for _ in range(round(seconds / motors.STEP_S)):
        chain.update()


def _squeeze(
    monkeypatch, gripper_force_cap_n: float | None, grasp_tuning: GraspTuning | None = None
) -> tuple[Any, GripperMotors]:
    chain, motors = _gripper_chain(monkeypatch)
    _opened_by_a_driver(chain, gripper_force_cap_n, grasp_tuning)
    _run(chain, motors, CHAIN_CLOSED, seconds=1.0)
    return chain, motors


def _i2rt_alone(monkeypatch, grip: float, **gripper) -> GripperMotors:
    chain, motors = _gripper_chain(monkeypatch, **gripper)
    _run(chain, motors, grip, seconds=1.0)
    return motors


def test_i2rt_finds_no_stall_in_an_uncapped_close_before_the_fingers_meet_the_object(monkeypatch):
    """i2rt's limiter replaces the gripper target once it finds a stall."""
    motors = _i2rt_alone(monkeypatch, CHAIN_CLOSED)
    contact = motors.at_object.index(True)
    targets = np.stack(motors.commands)[:, 1, 6]
    assert np.all(targets[:contact] == 0.0)
    assert np.any(targets[contact:] != 0.0)


def test_the_gripper_force_cap_holds_away_from_contact_before_and_after_i2rt_finds_a_stall(monkeypatch):
    _, motors = _squeeze(monkeypatch, SQUEEZE_CAP_N)
    contact = motors.at_object.index(True)
    held = contact + 1  # The driver sees the contact reply when it computes this command.
    stall = motors.first_stall_step()
    assert stall is not None, 'the squeeze did not reach the stall of i2rt'
    assert held < stall
    closing = motors.closing_torques()
    assert np.max(closing[:contact]) <= _gripper_torque_nm(SQUEEZE_CAP_N) + 1e-9
    assert np.max(closing[held:]) <= _gripper_torque_nm(SQUEEZE_CAP_N) + 1e-9


def test_with_no_grasp_tuning_the_contact_command_passes_the_force_cap_by_at_most_the_damping_of_the_last_moving_reply(
    monkeypatch,
):
    """The driver caps the closing torque at the state of the last reply, where the damping opposes the moving motor.
    The motor stops at contact, and the contact command loses that damping. So its torque can pass the cap by that
    damping."""
    _, motors = _squeeze(monkeypatch, SQUEEZE_CAP_N)
    contact = motors.at_object.index(True)
    cap_nm = _gripper_torque_nm(SQUEEZE_CAP_N)
    closing = motors.closing_torques()
    assert closing[contact] <= cap_nm + GRIPPER_KD * -motors.velocities[contact - 1] + 1e-9
    assert closing[contact + 1] == pytest.approx(cap_nm)


def test_the_gripper_force_cap_leaves_the_commands_of_the_arm_motors_alone(monkeypatch):
    _, capped = _squeeze(monkeypatch, SQUEEZE_CAP_N)
    _, plain = _squeeze(monkeypatch, None)
    assert np.max(plain.closing_torques()) > _gripper_torque_nm(SQUEEZE_CAP_N)
    np.testing.assert_array_equal(np.stack(capped.commands)[:, :, :6], np.stack(plain.commands)[:, :, :6])


def test_a_gripper_force_cap_of_zero_sends_the_commands_of_i2rt(monkeypatch):
    _, zero = _squeeze(monkeypatch, 0.0)
    plain, motors = _gripper_chain(monkeypatch)
    _run(plain, motors, CHAIN_CLOSED, seconds=1.0)
    np.testing.assert_array_equal(np.stack(zero.commands), np.stack(motors.commands))


def test_the_gripper_force_cap_leaves_an_opening_gripper_alone(monkeypatch):
    commands = []
    for cap in (SQUEEZE_CAP_N, None):
        chain, motors = _gripper_chain(monkeypatch, stop_at=0.0, start_at=0.0)
        _opened_by_a_driver(chain, cap)
        _run(chain, motors, CHAIN_OPEN, seconds=0.5)
        assert np.max(-motors.closing_torques()) > _gripper_torque_nm(SQUEEZE_CAP_N)
        commands.append(np.stack(motors.commands))
    np.testing.assert_array_equal(*commands)


def _free_close_s(monkeypatch, gripper_force_cap_n: float | None, grasp_tuning: GraspTuning | None = None) -> float:
    """How long the gripper takes from open to 0.05 rad short of closed, with nothing between the fingers."""
    chain, motors = _gripper_chain(monkeypatch, stop_at=0.0)
    _opened_by_a_driver(chain, gripper_force_cap_n, grasp_tuning)
    return _close_s(chain, motors)


def _close_s(chain, motors: GripperMotors) -> float:
    chain.command_joint_pos(np.append(ARM_TARGET, CHAIN_CLOSED))
    for steps in range(10_000):
        if motors.pos[6] <= 0.05:
            return steps * motors.STEP_S
        chain.update()
    raise AssertionError('the gripper did not close')


def test_with_no_grasp_tuning_a_lower_gripper_force_cap_closes_on_nothing_slower_and_no_cap_closes_fastest(monkeypatch):
    """The driver caps the closing torque at the state of the last reply, and the motor runs ahead of that state. So
    the position torque falls as the close speeds up, and a lower cap stops the close at a lower speed."""
    close_s = [_free_close_s(monkeypatch, cap_n) for cap_n in (5.0, 10.0, SQUEEZE_CAP_N, None)]
    assert np.all(np.diff(close_s) < 0), close_s


@pytest.mark.xfail(
    strict=True,
    reason="i2rt's stall target at contact starts a new launch, so the grasp finds the touch late "
    '(Positronic-Robotics/positronic-next#109)',
)
def test_after_a_touch_the_hold_force_caps_the_closing_torque_before_and_after_i2rt_finds_a_stall(monkeypatch):
    """i2rt's limiter replaces the gripper target once it finds a stall, so a cap on the target sent to i2rt is lost."""
    _, motors = _squeeze(monkeypatch, SQUEEZE_CAP_N, DEFAULT_GRASP)
    contact = motors.at_object.index(True)
    held = contact + 1  # The driver sees the contact reply when it computes this command.
    stall = motors.first_stall_step()
    assert stall is not None, 'the squeeze did not reach the stall of i2rt'
    assert held < stall
    closing = motors.closing_torques()
    assert np.max(closing[held:stall]) <= _gripper_torque_nm(SQUEEZE_CAP_N) + 1e-9
    assert np.max(closing[stall:]) <= _gripper_torque_nm(SQUEEZE_CAP_N) + 1e-9


def test_the_default_grasp_rate_bounds_the_torque_that_a_close_asks_for_at_contact(monkeypatch):
    """At the close rate the position torque balances the damping and the friction of the moving motor. The motor
    stops at contact, and that position torque stays."""
    _, motors = _squeeze(monkeypatch, SQUEEZE_CAP_N, DEFAULT_GRASP)
    contact = motors.at_object.index(True)
    closing = motors.closing_torques()
    close_rad_s = DEFAULT_GRASP.close_rate_per_s * GRIPPER_OPEN_RAD
    assert closing[contact] <= 1.1 * (GRIPPER_KD * close_rad_s + GripperMotors.FRICTION_NM)
    # i2rt's limiter finds a stall in the contact reply, and its target asks for less than the hold cap.
    assert closing[contact + 1] <= _gripper_torque_nm(SQUEEZE_CAP_N) + 1e-9


LAUNCH_STEPS = round(DEFAULT_GRASP.launch_s / GripperMotors.STEP_S)
LOW_HOLD_CAP_N = 10.0
FREE_CLOSE_REL_TOL = 0.15


def _assert_launch_and_hold_torques(motors: GripperMotors, start: int = 0) -> None:
    contact = motors.at_object.index(True, start) - start
    assert 0 < contact < LAUNCH_STEPS
    closing = motors.closing_torques()[start:]
    hold_nm = _gripper_torque_nm(SQUEEZE_CAP_N)
    assert np.max(np.delete(closing[:LAUNCH_STEPS], contact)) <= hold_nm + 1e-9
    # When the launch ends, one step of the target can pass before the effort shows a touch.
    step_nm = GRIPPER_KP * DEFAULT_GRASP.close_rate_per_s * GRIPPER_OPEN_RAD * motors.STEP_S
    assert np.max(closing[LAUNCH_STEPS:]) <= hold_nm + step_nm + 1e-9
    assert closing[-1] == pytest.approx(hold_nm)


def test_a_close_again_after_a_hold_limits_the_launch_and_hold_torques(monkeypatch):
    chain, motors = _squeeze(monkeypatch, SQUEEZE_CAP_N, DEFAULT_GRASP)
    _run(chain, motors, (OBJECT_AT_RAD + 0.1) / GRIPPER_OPEN_RAD, seconds=0.1)
    again = len(motors.asked)
    _run(chain, motors, CHAIN_CLOSED, seconds=1.0)
    _assert_launch_and_hold_torques(motors, again)


@pytest.mark.parametrize('away_rad', [0.02, 0.2])
def test_a_first_close_near_an_object_limits_the_launch_and_hold_torques(monkeypatch, away_rad):
    chain, motors = _gripper_chain(monkeypatch, start_at=OBJECT_AT_RAD + away_rad)
    _opened_by_a_driver(chain, SQUEEZE_CAP_N, DEFAULT_GRASP)
    _run(chain, motors, CHAIN_CLOSED, seconds=1.0)
    _assert_launch_and_hold_torques(motors)


def test_the_grasp_leaves_the_commands_of_the_arm_motors_alone(monkeypatch):
    _, held = _squeeze(monkeypatch, SQUEEZE_CAP_N, DEFAULT_GRASP)
    plain = _i2rt_alone(monkeypatch, CHAIN_CLOSED)
    np.testing.assert_array_equal(np.stack(held.commands)[:, :, :6], np.stack(plain.commands)[:, :, :6])


@pytest.mark.parametrize('cap_n', [None, 0.0])
def test_with_no_gripper_force_cap_i2rt_holds_an_object_with_its_own_force_limit(monkeypatch, cap_n):
    _, motors = _squeeze(monkeypatch, cap_n, DEFAULT_GRASP)
    assert motors.first_stall_step() is not None, 'the squeeze did not reach the stall of i2rt'
    hold_nm = _gripper_torque_nm(I2RT_GRIPPER_FORCE_LIMIT_N)
    assert motors.closing_torques()[-1] == pytest.approx(hold_nm, rel=0.02)


def test_the_grasp_leaves_an_opening_gripper_alone(monkeypatch):
    chain, opened = _gripper_chain(monkeypatch, stop_at=0.0, start_at=0.0)
    _opened_by_a_driver(chain, SQUEEZE_CAP_N, DEFAULT_GRASP)
    _run(chain, opened, CHAIN_OPEN, seconds=1.0)
    assert np.max(-opened.closing_torques()) > _gripper_torque_nm(SQUEEZE_CAP_N)
    plain = _i2rt_alone(monkeypatch, CHAIN_OPEN, stop_at=0.0, start_at=0.0)
    np.testing.assert_array_equal(np.stack(opened.commands), np.stack(plain.commands))


def _free_close(monkeypatch, gripper_force_cap_n: float | None, grasp_tuning: GraspTuning) -> GripperMotors:
    chain, motors = _gripper_chain(monkeypatch, stop_at=0.0)
    _opened_by_a_driver(chain, gripper_force_cap_n, grasp_tuning)
    _run(chain, motors, CHAIN_CLOSED, seconds=1.5)
    return motors


@pytest.mark.parametrize('rate', [1.0, 2.0])
def test_a_gripper_closes_on_nothing_in_about_a_stroke_over_its_close_rate(monkeypatch, rate):
    tuning = GraspTuning(close_rate_per_s=rate)
    closed_s = _free_close_s(monkeypatch, SQUEEZE_CAP_N, tuning)
    assert (1 - FREE_CLOSE_REL_TOL) / rate <= closed_s <= (1 + FREE_CLOSE_REL_TOL) / rate + tuning.launch_s


@pytest.mark.parametrize('cap_n', [SQUEEZE_CAP_N, None])
def test_a_closing_gripper_motor_runs_not_much_faster_than_the_close_rate(monkeypatch, cap_n):
    tuning = GraspTuning(close_rate_per_s=2.0)
    rate_rad_s = tuning.close_rate_per_s * GRIPPER_OPEN_RAD
    assert np.max(_free_close(monkeypatch, cap_n, tuning).closing_speeds()) <= 1.05 * rate_rad_s
    assert np.max(_i2rt_alone(monkeypatch, CHAIN_CLOSED, stop_at=0.0).closing_speeds()) > 1.3 * rate_rad_s


def test_a_stalled_control_thread_moves_the_gripper_target_10_ms_of_the_close_rate_at_most_when_it_wakes(monkeypatch):
    chain, motors = _gripper_chain(monkeypatch, stop_at=0.0)
    _opened_by_a_driver(chain, SQUEEZE_CAP_N, DEFAULT_GRASP)
    _run(chain, motors, CHAIN_CLOSED, seconds=0.1)
    motors.now += 0.2
    chain.update()
    before, after = np.stack(motors.commands)[-2:, 1, 6]
    assert before - after <= DEFAULT_GRASP.close_rate_per_s * GRIPPER_OPEN_RAD * 0.01 + 1e-9


def _assert_free_close_with_the_default_grasp(chain, motors: GripperMotors) -> None:
    start = len(motors.efforts)
    limit_s = (1 + FREE_CLOSE_REL_TOL) / DEFAULT_GRASP.close_rate_per_s + DEFAULT_GRASP.launch_s
    assert _close_s(chain, motors) <= limit_s
    closing_efforts = -np.asarray(motors.efforts[start + LAUNCH_STEPS :])
    assert np.max(closing_efforts) < DEFAULT_GRASP.touch_effort_nm


def test_a_low_hold_force_leaves_a_free_close_near_the_default_close_rate(monkeypatch):
    chain, motors = _gripper_chain(monkeypatch, stop_at=0.0)
    _opened_by_a_driver(chain, LOW_HOLD_CAP_N, DEFAULT_GRASP)
    _assert_free_close_with_the_default_grasp(chain, motors)


HOLD_NM = DEFAULT_GRASP.touch_effort_nm / 2
TOUCHING_EFFORT_NM = -2 * DEFAULT_GRASP.touch_effort_nm  # past the touch effort; a closing effort is negative


def _asked_nm(grasp: Grasp, now: float, effort: float = 0.0, request: float = 0.0) -> float:
    """The closing torque that the P-D loop asks for at the target of ``grasp``, with the motor at the object."""
    target = grasp.target(now, OBJECT_AT_RAD, request, effort, GRIPPER_KP, 0.0, HOLD_NM)
    return -GRIPPER_KP * (target - OBJECT_AT_RAD)


def _held_grasp() -> tuple[Grasp, float]:
    """A grasp that holds the object after a touch, and the time of the touch."""
    grasp = Grasp(DEFAULT_GRASP, closing_sign=-1.0, stroke_rad=GRIPPER_OPEN_RAD)
    _asked_nm(grasp, 0.0)
    touched = (LAUNCH_STEPS + 1) * GripperMotors.STEP_S
    assert _asked_nm(grasp, touched, TOUCHING_EFFORT_NM) == pytest.approx(HOLD_NM)
    return grasp, touched


def _close_after(grasp: Grasp, now: float, request: float) -> list[float]:
    """Send ``request`` to ``grasp`` at ``now``. Then close for longer than a launch, with an effort below the touch
    effort, and return the closing torques of that close."""
    _asked_nm(grasp, now, request=request)
    steps = range(1, LAUNCH_STEPS + 5)
    return [_asked_nm(grasp, now + step * GripperMotors.STEP_S, effort=-HOLD_NM) for step in steps]


def test_a_grasp_keeps_its_hold_when_the_request_falls_a_little_behind_the_motor():
    grasp, touched = _held_grasp()
    closing = _close_after(grasp, touched + GripperMotors.STEP_S, OBJECT_AT_RAD + 0.001)
    assert max(closing) <= HOLD_NM + 1e-9


def test_a_request_well_behind_the_motor_ends_the_hold():
    grasp, touched = _held_grasp()
    closing = _close_after(grasp, touched + GripperMotors.STEP_S, OBJECT_AT_RAD + 0.1)
    assert closing[-1] > HOLD_NM + 1e-9


def test_a_closing_effort_in_the_launch_does_not_read_as_a_touch():
    grasp = Grasp(DEFAULT_GRASP, closing_sign=-1.0, stroke_rad=GRIPPER_OPEN_RAD)
    _asked_nm(grasp, 0.0)
    _asked_nm(grasp, DEFAULT_GRASP.launch_s / 2, TOUCHING_EFFORT_NM)
    after_launch = (LAUNCH_STEPS + 1) * GripperMotors.STEP_S
    assert _asked_nm(grasp, after_launch) > HOLD_NM + 1e-9
    assert _asked_nm(grasp, after_launch + GripperMotors.STEP_S, TOUCHING_EFFORT_NM) == pytest.approx(HOLD_NM)


def test_a_close_that_pauses_and_goes_on_reads_its_new_launch_as_no_touch():
    grasp, step = Grasp(DEFAULT_GRASP, closing_sign=-1.0, stroke_rad=GRIPPER_OPEN_RAD), GripperMotors.STEP_S
    q, now, paused_at = GRIPPER_OPEN_RAD, 0.0, GRIPPER_OPEN_RAD - 1.0
    while q > paused_at:
        q = grasp.target(now, q, paused_at, 0.0, GRIPPER_KP, 0.0, HOLD_NM)  # the fingers follow the target
        now += step
    for _ in range(round(1.0 / step)):
        grasp.target(now, q, paused_at, 0.0, GRIPPER_KP, 0.0, HOLD_NM)
        now += step
    target = q
    for i in range(LAUNCH_STEPS + 5):
        effort = TOUCHING_EFFORT_NM if i < LAUNCH_STEPS // 2 else 0.0  # the launch from rest, then a free close
        target = grasp.target(now, q, 0.0, effort, GRIPPER_KP, 0.0, HOLD_NM)
        now += step
    assert -GRIPPER_KP * (target - q) > HOLD_NM + 1e-9


def test_an_opened_gripper_closes_again_on_nothing_near_the_default_close_rate(monkeypatch):
    chain, motors = _squeeze(monkeypatch, LOW_HOLD_CAP_N, DEFAULT_GRASP)
    assert motors.closing_torques()[-1] == pytest.approx(_gripper_torque_nm(LOW_HOLD_CAP_N))
    _run(chain, motors, CHAIN_OPEN, seconds=1.0)
    assert motors.pos[6] == pytest.approx(GRIPPER_OPEN_RAD, abs=0.05)
    motors.stop_at = 0.0
    _assert_free_close_with_the_default_grasp(chain, motors)


@pytest.mark.parametrize('field', ['close_rate_per_s', 'touch_effort_nm', 'launch_s', 'open_margin_rad'])
@pytest.mark.parametrize('value', [-1.0, math.nan, math.inf])
def test_a_grasp_tuning_value_that_is_negative_or_not_finite_is_refused(field, value):
    with pytest.raises(ValueError, match=field):
        GraspTuning(**{field: value})


@pytest.mark.parametrize('field', ['close_rate_per_s', 'touch_effort_nm'])
def test_a_grasp_tuning_close_rate_or_touch_effort_of_zero_is_refused(field):
    with pytest.raises(ValueError, match=field):
        GraspTuning(**{field: 0.0})


def test_a_gripper_force_cap_from_its_input_is_in_force_before_the_next_command(monkeypatch):
    """The control thread of i2rt can take a command before the driver goes on, so the cap goes in force first."""
    chain, motors = _gripper_chain(monkeypatch, start_at=OBJECT_AT_RAD)
    rig = Rig(gripper_force_cap_n=None)
    rig.driver._connect = lambda channel, sim, compensation: chain
    next(rig.loop)
    _run(chain, motors, CHAIN_CLOSED, seconds=STALL_WINDOW_S + 2 * motors.STEP_S)
    assert motors.closing_torques()[-1] > _gripper_torque_nm(SQUEEZE_CAP_N)
    send = chain.command_joint_pos

    def send_closed_and_update(joint_pos):
        send(np.append(joint_pos[:6], CHAIN_CLOSED))
        chain.update()

    chain.command_joint_pos = send_closed_and_update
    rig.gripper_force_cap.push(SQUEEZE_CAP_N)
    next(rig.loop)
    assert motors.closing_torques()[-1] <= _gripper_torque_nm(SQUEEZE_CAP_N) + 1e-9
    rig.loop.close()


def test_the_arm_meta_carries_the_gripper_force_cap_that_the_chain_runs(monkeypatch):
    chain, _ = _gripper_chain(monkeypatch)
    rig = Rig(gripper_force_cap_n=SQUEEZE_CAP_N)
    rig.driver._connect = lambda channel, sim, compensation: chain
    rig.tick()
    assert _last(rig.arm_metas)[roboarm_keys.GRIPPER_FORCE_CAP] == SQUEEZE_CAP_N
    rig.ready()  # the arm of the stopped chain misses its start pose, and the driver serves it
    rig.gripper_force_cap.push(0.0)
    rig.tick()
    assert _last(rig.arm_metas)[roboarm_keys.GRIPPER_FORCE_CAP] is None
    rig.loop.close()


def test_the_arm_meta_names_the_stall_force_of_i2rts_gripper_limiter_with_no_cap(monkeypatch):
    """i2rt's limiter holds a stalled gripper with its own force whatever the cap, so a meta with no cap names it."""
    chain, _ = _gripper_chain(monkeypatch)
    rig = Rig(gripper_force_cap_n=None)
    rig.driver._connect = lambda channel, sim, compensation: chain
    rig.tick()
    meta = _last(rig.arm_metas)
    assert meta[roboarm_keys.GRIPPER_FORCE_CAP] is None
    assert meta[roboarm_keys.GRIPPER_STALL_FORCE_LIMIT] == I2RT_GRIPPER_FORCE_LIMIT_N
    rig.loop.close()


def test_the_arm_meta_names_a_gripper_force_cap_sent_during_a_blocking_move(world, monkeypatch):
    chain, _ = _gripper_chain(monkeypatch)
    rig = Rig(gripper_force_cap_n=SQUEEZE_CAP_N)
    rig.driver._connect = lambda channel, sim, compensation: chain
    rig.ready()
    answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
    rig.tick()
    rig.gripper_force_cap.push(0.0)
    rig.tick()
    assert not answer.done(), 'the move ended before the arm meta was read'
    assert _last(rig.arm_metas)[roboarm_keys.GRIPPER_FORCE_CAP] is None
    rig.loop.close()


@pytest.mark.parametrize('cap_n', [-1.0, math.nan, math.inf])
def test_a_gripper_force_cap_that_is_not_a_finite_force_is_refused(cap_n):
    with pytest.raises(ValueError, match='gripper_force_cap_n'):
        yam.Robot(gripper_force_cap_n=cap_n)


@pytest.mark.parametrize('cap_n', [-1.0, math.nan, math.inf])
def test_a_gripper_force_cap_input_that_is_not_a_finite_force_parks_releases_and_is_raised(cap_n):
    rig = Rig()
    rig.raise_arm()
    rig.gripper_force_cap.push(cap_n)
    rig.tick()  # the refusal lands in the run, before anything asks the driver to stop
    with pytest.raises(ValueError, match='gripper_force_cap_n'):
        rig.finish(within_s=30)
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed


def test_the_yam_configs_give_each_gripper_its_force_cap(monkeypatch):
    single = roboarm_cfg.yam.override(gripper_force_cap_n=15.0).instantiate()
    bimanual = embodiment_cfg.yam_bimanual.override(cameras={}, gripper_force_cap_n=15.0).instantiate()
    arms = [single, *(system for system in bimanual.control_systems if isinstance(system, yam.Robot))]
    assert len(arms) == 3
    for arm in arms:
        chain, _ = _gripper_chain(monkeypatch)
        rig = Rig(driver=arm)
        rig.driver._connect = lambda channel, sim, compensation, chain=chain: chain
        rig.tick()
        assert _last(rig.arm_metas)[roboarm_keys.GRIPPER_FORCE_CAP] == 15.0
        rig.loop.close()


def test_only_the_yambox_config_gives_each_gripper_a_rate_limited_close_and_a_force_cap(monkeypatch):
    bimanual = embodiment_cfg.yam_bimanual.override(cameras={}).instantiate()
    yambox = embodiment_cfg.yam_bimanual_yambox.override(cameras={}, **{'grasp_tuning.right.close_rate_per_s': 1.0})
    arms = [
        yam.Robot(),
        roboarm_cfg.yam.instantiate(),
        *(system for system in bimanual.control_systems if isinstance(system, yam.Robot)),
        *(system for system in yambox.instantiate().control_systems if isinstance(system, yam.Robot)),
    ]
    caps, tunings, close_s = [], [], []
    for arm in arms:
        chain, motors = _gripper_chain(monkeypatch, stop_at=0.0)
        rig = Rig(driver=arm)
        rig.driver._connect = lambda channel, sim, compensation, chain=chain: chain
        rig.tick()
        meta = _last(rig.arm_metas)
        caps.append(meta[roboarm_keys.GRIPPER_FORCE_CAP])
        tunings.append(meta[roboarm_keys.GRIPPER_GRASP_TUNING])
        rig.loop.close()
        close_s.append(_close_s(chain, motors))
    i2rt_s = _close_s(*_gripper_chain(monkeypatch, stop_at=0.0))
    assert caps == [None] * 4 + [20.0] * 2
    slow_right = dataclasses.replace(DEFAULT_GRASP, close_rate_per_s=1.0)
    assert tunings == [None] * 4 + [dataclasses.asdict(DEFAULT_GRASP), dataclasses.asdict(slow_right)]
    assert close_s[:4] == [i2rt_s] * 4
    for closed_s, tuning in zip(close_s[4:], (DEFAULT_GRASP, slow_right), strict=True):
        rate = tuning.close_rate_per_s
        assert (1 - FREE_CLOSE_REL_TOL) / rate <= closed_s <= (1 + FREE_CLOSE_REL_TOL) / rate + tuning.launch_s


@pytest.mark.parametrize(
    'friction',
    [
        [*STATION_COULOMB_FRICTION, 0.0],
        [[value] for value in STATION_COULOMB_FRICTION],
        [*STATION_COULOMB_FRICTION[:5], 'x'],
        [*STATION_COULOMB_FRICTION[:5], math.nan],
        [*STATION_COULOMB_FRICTION[:5], math.inf],
        [*STATION_COULOMB_FRICTION[:5], -0.05],
    ],
    ids=['gripper-motor', 'nested', 'not-a-number', 'nan', 'infinite', 'negative'],
)
def test_coulomb_friction_that_the_chain_cannot_take_is_refused_before_a_chain_opens(friction):
    with pytest.raises(ValueError):
        yam.Robot(compensation=Compensation(coulomb_friction=friction))


def test_a_list_that_the_caller_changes_after_the_driver_is_built_does_not_reach_the_chain(monkeypatch):
    gravity, friction = list(STATION_GRAVITY_COMP), list(STATION_COULOMB_FRICTION)
    compensation = Compensation(gravity_comp_factor=gravity, use_coulomb_friction=True, coulomb_friction=friction)
    yam.Robot(compensation=compensation)
    gravity[1], friction[1] = 9.0, -1.0
    asked, chain = _connected(monkeypatch, compensation)
    np.testing.assert_array_equal(asked['gravity_comp_factor'], STATION_GRAVITY_COMP)
    np.testing.assert_array_equal(chain._coulomb_friction, [*STATION_COULOMB_FRICTION, 0.0])


@pytest.mark.parametrize(
    'compensation',
    [I2RT_COMPENSATION, STATION_COMPENSATION, FADED_COMPENSATION],
    ids=['i2rt', 'station', 'station-with-fade'],
)
def test_the_sim_chain_opens_with_the_compensation_of_its_caller(monkeypatch, compensation):
    asked, sim_chain = {}, types.SimpleNamespace()

    def get_yam_robot(channel, **kwargs):
        asked.update(kwargs)
        return sim_chain

    monkeypatch.setattr('i2rt.robots.get_robot.get_yam_robot', get_yam_robot)
    assert yam._connect('can0', True, compensation) is sim_chain
    yam._set_coulomb_friction(sim_chain, compensation, sim=True)
    assert asked['sim'] is True


def test_the_arm_meta_carries_the_compensation_that_the_chain_reports_and_the_mass_it_was_given():
    rig = Rig(compensation=STATION_COMPENSATION)
    rig.vendor.gravity_comp_factor = np.array([*STATION_GRAVITY_COMP, 1.0])
    rig.ready()
    assert _last(rig.arm_metas) == STATION_ARM_META


def test_the_arm_meta_of_the_sim_chain_carries_no_friction(rig, monkeypatch):
    """i2rt's sim chain runs no friction, and its report names none."""
    reported = rig.vendor.get_robot_info()
    del reported[yam._USE_COULOMB_FRICTION], reported[yam._COULOMB_FRICTION]
    monkeypatch.setattr(rig.vendor, 'get_robot_info', lambda: reported)
    rig.ready()
    assert _last(rig.arm_metas) == {roboarm_keys.GRAVITY_COMP_FACTOR: [1.0] * 7, roboarm_keys.EE_MASS: None}


def _asked_by_channel(monkeypatch, rig) -> dict[str, dict[str, Any]]:
    """Start a bimanual ``rig`` and return what each CAN channel asked i2rt for."""
    asked = {}

    def get_yam_robot(channel, **kwargs):
        asked[channel] = kwargs
        return _i2rt_chain(kwargs['gravity_comp_factor'], kwargs['use_coulomb_friction'])

    monkeypatch.setattr('i2rt.robots.get_robot.get_yam_robot', get_yam_robot)
    with pimm.World() as world:
        loop = world.start(list(rig.override(cameras={}).instantiate().control_systems))
        _run_until(loop, lambda: len(asked) == 2)
    return asked


def test_the_yambox_station_hands_its_gravity_compensation_to_both_chains(monkeypatch):
    for asked in _asked_by_channel(monkeypatch, embodiment_cfg.yam_bimanual_yambox).values():
        np.testing.assert_array_equal(asked['gravity_comp_factor'], STATION_GRAVITY_COMP)


def test_each_bimanual_chain_gets_the_compensation_of_its_own_arm(monkeypatch):
    left_channel, right_channel = 'can-left', 'can-right'
    left, right = [1.0, 1.1, 1.4, 1.4, 1.0, 1.0], [1.0, 1.2, 1.3, 1.5, 1.0, 1.0]
    rig = embodiment_cfg.yam_bimanual_yambox.override(
        left_channel=left_channel,
        right_channel=right_channel,
        compensation={
            keys.LEFT_ARM: roboarm_cfg.yam_compensation.override(gravity_comp_factor=left, ee_mass=0.7),
            keys.RIGHT_ARM: roboarm_cfg.yam_compensation.override(gravity_comp_factor=right, ee_mass=0.9),
        },
    )
    asked = _asked_by_channel(monkeypatch, rig)
    np.testing.assert_array_equal(asked[left_channel]['gravity_comp_factor'], left)
    np.testing.assert_array_equal(asked[right_channel]['gravity_comp_factor'], right)
    assert (asked[left_channel]['ee_mass'], asked[right_channel]['ee_mass']) == (0.7, 0.9)


def test_the_yam_package_hands_out_the_driver():
    assert yam_package.Robot is yam.Robot


@pytest.mark.parametrize('module', ['kinematics', 'settle', 'grasp', 'compensation'])
def test_the_modules_beside_the_driver_import_without_it(module):
    loaded = subprocess.run(
        [sys.executable, '-c', f'import sys, positronic.drivers.roboarm.yam.{module}; print(sorted(sys.modules))'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert 'positronic.drivers.roboarm.yam.driver' not in loaded


def test_each_streamed_command_the_arm_takes_is_timed_and_one_it_cannot_take_is_not(rig, tmp_path):
    rig.ready()
    with telemetry.bind(tmp_path, 'arm', 'run'):
        rig.commands.push(command.JointPosition(np.full(6, np.nan)))
        rig.tick(0.1)
        rig.commands.push(command.JointPosition(RAISED))
        rig.tick(0.1)

    spans = [s for s in telemetry.read_spans(telemetry.spans_path(tmp_path, 'arm')) if s.name == SPAN_DRIVER_COMMAND]
    assert [s.attrs[ATTR_COMMAND_SYNC] for s in spans] == [False]


def _command_spans(tmp_path):
    return [s for s in telemetry.read_spans(telemetry.spans_path(tmp_path, 'arm')) if s.name == SPAN_DRIVER_COMMAND]


def _time_chain_writes(rig, monkeypatch):
    """Record the wall time of each command that reaches the chain, in epoch nanoseconds."""
    written_ns, send = [], rig.vendor.command_joint_pos

    def timed(joint_pos):
        send(joint_pos)
        written_ns.append(time.time_ns())

    monkeypatch.setattr(rig.vendor, 'command_joint_pos', timed)
    return written_ns


def test_a_blocking_move_is_timed_once_until_its_first_command_reaches_the_chain(world, rig, tmp_path, monkeypatch):
    rig.raise_arm()
    written_ns = _time_chain_writes(rig, monkeypatch)
    with telemetry.bind(tmp_path, 'arm', 'run'):
        answer = _sync_caller(world, rig)(command.JointPosition(PARK))
        _until_answered(rig, answer)
        answer.result()

    [span] = _command_spans(tmp_path)
    assert span.attrs[ATTR_COMMAND_SYNC] is True
    sent = [w for w in written_ns if w >= span.start_ns]
    assert len(sent) > 1  # the ramp sends many commands, and one span times the move
    assert span.end_ns >= sent[0]


def test_a_blocking_move_stopped_before_its_first_command_is_not_timed(world, rig, tmp_path, monkeypatch):
    rig.rest()
    to_joints = yam._Arm.to_joints

    def stop_while_solving(arm, cmd, q):
        rig.stop.stopped = True
        return to_joints(arm, cmd, q)

    monkeypatch.setattr(yam._Arm, 'to_joints', stop_while_solving)
    with telemetry.bind(tmp_path, 'arm', 'run'):
        answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
        rig.tick(0.05)
        rig.finish()
    with pytest.raises(yam.MoveAbandoned):
        answer.result()
    assert _command_spans(tmp_path) == []


def test_a_streamed_command_is_timed_until_its_command_reaches_the_chain(rig, tmp_path, monkeypatch):
    rig.ready()
    written_ns = _time_chain_writes(rig, monkeypatch)
    with telemetry.bind(tmp_path, 'arm', 'run'):
        rig.commands.push(command.JointPosition(RAISED))
        rig.tick(0.01)

    [span] = _command_spans(tmp_path)
    assert span.attrs[ATTR_COMMAND_SYNC] is False
    assert span.end_ns >= next(w for w in written_ns if w >= span.start_ns)
