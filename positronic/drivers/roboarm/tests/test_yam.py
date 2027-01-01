import contextlib
import dataclasses
import functools
import importlib.util
import json
import logging
import math
import pickle
import re
import struct
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Generator, Iterator
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import configuronic as cfn
import mujoco as mj
import numpy as np
import pytest
from scipy.spatial.distance import cdist

import pimm
import positronic.cfg.embodiment as embodiment_cfg
import positronic.cfg.hardware.roboarm as roboarm_cfg
from pimm.tests.testing import MockClock, wire_call
from pimm.time import EMITTED_WORLD
from positronic import geom, keys, telemetry, wire
from positronic.cfg.eval.real import yam as yam_eval
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.dataset.serializers import Serializers
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.gripper.grasp import Grasp, GraspTuning
from positronic.drivers.recording import HARNESS_WORLD
from positronic.drivers.roboarm import MotorTemperatures, RobotStatus, command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm import yam as yam_package
from positronic.drivers.roboarm.arm_state import SixJointState
from positronic.drivers.roboarm.arm_to_arm import SharedSpace
from positronic.drivers.roboarm.guard import Attachment
from positronic.drivers.roboarm.ik import ee_frames, run_to_end
from positronic.drivers.roboarm.mjcf_kinematics import FOLLOW_STEPS, IK_POS_TOL
from positronic.drivers.roboarm.models import (
    GRIPPER_SITE,
    YAM_BASE_IN_EARLIER_BASE,
    YAM_GRASP_SITE_FRAME,
    YAM_JOINT_NAMES,
    YAM_MJCF_PATH,
    bundled_yam_model,
)
from positronic.drivers.roboarm.motion import Motion
from positronic.drivers.roboarm.obstacles import NO_OBSTACLES, Box, Obstacles
from positronic.drivers.roboarm.servo import Servo, ServoOutput
from positronic.drivers.roboarm.tests import yam_obstacle_reference as ref
from positronic.drivers.roboarm.tests.earlier_yam_model import EARLIER_MODEL_POSES, SAME_POSE_M, SAME_POSE_RAD
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.drivers.roboarm.tests.yam_obstacle_reference import bounded_step, distances
from positronic.drivers.roboarm.yam import driver as yam
from positronic.drivers.roboarm.yam import heat as yam_heat
from positronic.drivers.roboarm.yam.compensation import I2RT_COMPENSATION, Compensation, FrictionFade, GravityModel
from positronic.drivers.roboarm.yam.grasp import DEFAULT_GRASP, MAX_GRASP_STEP_S
from positronic.drivers.roboarm.yam.kinematics import (
    CLEAR_BODIES,
    FINGER_JOINT_NAMES,
    FINGER_OPENINGS,
    FINGERTIP_BODIES,
    YamKinematics,
)
from positronic.drivers.roboarm.yam.speed_feed import SpeedFeed, checked_speed_share
from positronic.drivers.roboarm.yam.stream import DEFAULT_STREAM, StreamTuning
from positronic.drivers.utils import MoveStatus, RecoveryOutcome
from positronic.eval import Embodiment, Task, mount_pose
from positronic.eval import keys as eval_keys
from positronic.policy.base import At, Capabilities, Policy, PolicyGenerator, Step
from positronic.policy.harness import Harness, Rollout
from positronic.policy.keys import OBS
from positronic.simulator.amazon_abc import mapping as abc_mapping
from positronic.telemetry_keys import ATTR_COMMAND_SYNC, SPAN_DRIVER_COMMAND
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter
from positronic.utils import package_assets_path

if TYPE_CHECKING:
    from shared_kinematics import ObstacleCheck  # pyright: ignore[reportMissingImports]

PARK = np.zeros(6)
RAISED = np.array([0.0, 1.047, 1.047, 0.0, 0.0, 0.0])
DEFAULT_TUNING = yam.PARK_SETTLE
# The highest joint speed limit of the arm; it sets no acceleration limit by default
MAX_JOINT_SPEED = float(np.max(yam.DEFAULT_MOTION.speed))
# The joint motion limits with an acceleration limit on each joint, and that limit
CAPPED_MOTION = dataclasses.replace(yam.DEFAULT_MOTION, accel=np.full(6, 12.0))
MAX_JOINT_ACCEL = float(np.max(CAPPED_MOTION.accel))
MAX_STREAMED_STEP = MAX_JOINT_SPEED / yam._CONTROL_HZ
# The largest change of the joint speed of a streamed step in one tick under ``CAPPED_MOTION``
MAX_STREAMED_SPEED_CHANGE = MAX_JOINT_ACCEL / yam._CONTROL_HZ
# A world pose streams on the follow, or on the servo
STREAMS = pytest.mark.parametrize('servo_on', [False, True], ids=['follow', 'servo'])
OPEN, CLOSED = 0.0, 1.0
_GRIP_TOL = 0.05
# The yambox station keeps its arms clear of its obstacles with shared_kinematics.
NEEDS_SHARED_KINEMATICS = pytest.mark.skipif(
    importlib.util.find_spec('shared_kinematics') is None, reason='the yambox obstacle check needs shared_kinematics'
)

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
    roboarm_keys.ATTACHMENTS: [],
    roboarm_keys.GRAVITY_COMP_FACTOR: [*STATION_GRAVITY_COMP, 1.0],
    roboarm_keys.EE_MASS: STATION_EE_MASS,
    roboarm_keys.USE_COULOMB_FRICTION: True,
    roboarm_keys.COULOMB_FRICTION: [*STATION_COULOMB_FRICTION, 0.0],
    roboarm_keys.COULOMB_FRICTION_FADE: None,
    roboarm_keys.HEAT_LIMITS: dataclasses.asdict(yam_heat.DEFAULT_HEAT_LIMITS),
    roboarm_keys.CLIP_SELF_COLLISION: False,
    roboarm_keys.SLIDE_ALONG_SIDES: False,
    roboarm_keys.ARM_GAP: None,
    roboarm_keys.HAND_GAP: None,
    roboarm_keys.SLIDE_ALONG_OWN_LINKS: False,
}
I2RT_ARM_META = {
    roboarm_keys.ATTACHMENTS: [],
    roboarm_keys.GRAVITY_COMP_FACTOR: [*I2RT_GRAVITY_COMP, 1.0],
    roboarm_keys.EE_MASS: None,
    roboarm_keys.USE_COULOMB_FRICTION: False,
    roboarm_keys.COULOMB_FRICTION: [*I2RT_COULOMB_FRICTION, 0.0],
    roboarm_keys.COULOMB_FRICTION_FADE: None,
    roboarm_keys.HEAT_LIMITS: dataclasses.asdict(yam_heat.DEFAULT_HEAT_LIMITS),
    roboarm_keys.CLIP_SELF_COLLISION: False,
    roboarm_keys.SLIDE_ALONG_SIDES: False,
    roboarm_keys.ARM_GAP: None,
    roboarm_keys.HAND_GAP: None,
    roboarm_keys.SLIDE_ALONG_OWN_LINKS: False,
}


CONTACT_RAD = 1e-6
# What i2rt's control loop raises when a motor does not answer, as after a cut of the motor power (can_interface.py:71)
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
    ``stop_loop``. Each reading gives the motor temperatures ``temp_mos`` and ``temp_rotor`` in C, and the torque
    ``gripper_eff`` in Nm of the gripper motor, as a hardware chain does.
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
        self.temp_mos = np.full(7, 40.0)
        self.temp_rotor = np.full(7, 40.0)
        self.gripper_eff = 0.0

    def get_observations(self):
        temperatures = {yam._TEMP_MOS: self.temp_mos.copy(), yam._TEMP_ROTOR: self.temp_rotor.copy()}
        return {**super().get_observations(), **temperatures, yam._GRIPPER_EFF: np.array([self.gripper_eff])}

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
    SETPOINT_EMIT = ('setpoint', '_emit')
    SENT_SPEED_SHARE_EMIT = ('sent_speed_share', '_emit')
    COMMANDS_READ = ('commands', 'read')
    TARGET_GRIP_READ = ('target_grip', 'read')
    IDLE_PARK_READ = ('idle_park_on', 'read')
    POWER_OFF_READ = ('power_off', 'read')
    SERVO_ON_READ = ('servo_on', 'read')
    SERVO_SPEED_SHARE_READ = ('servo_speed_share', 'read')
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
        stream=DEFAULT_STREAM,
        motion: Motion = yam.DEFAULT_MOTION,
        obstacles=NO_OBSTACLES,
        base_pose=None,
        driver: yam.Robot | None = None,
        attachments: tuple[Attachment, ...] = (),
        joint1_range: tuple[float, float] | None = None,
    ):
        if obstacles.boxes:
            pytest.importorskip('shared_kinematics', reason='the YAM obstacle check needs shared_kinematics')
        self.vendor = FakeYam()
        self.commands = ManualCommandReceiver()
        self.grip = ManualCommandReceiver()
        self.idle_park_on = ManualCommandReceiver()
        self.power_off = ManualCommandReceiver()
        self.servo_on = ManualCommandReceiver()
        self.servo_speed_share = ManualCommandReceiver()
        self.gripper_force_cap = ManualCommandReceiver()
        self.states = RecordingEmitter()
        ports: dict[str, Any] = {
            'vendor': self.vendor,
            'commands': self.commands,
            'target_grip': self.grip,
            'idle_park_on': self.idle_park_on,
            'power_off': self.power_off,
            'servo_on': self.servo_on,
            'servo_speed_share': self.servo_speed_share,
            'gripper_force_cap_n': self.gripper_force_cap,
            'state': self.states,
        }
        self.grips = RecordingEmitter()
        self.arm_metas = RecordingEmitter()
        self.setpoints = RecordingEmitter()
        self.speed_shares = RecordingEmitter()
        ports |= {
            'grip': self.grips,
            'robot_meta': RecordingEmitter(),
            'arm_meta': self.arm_metas,
            'setpoint': self.setpoints,
            'sent_speed_share': self.speed_shares,
        }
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
            motion=motion,
            obstacles=obstacles,
            attachments=attachments,
            base_pose=base_pose,
            joint1_range=joint1_range,
        )
        self.clock = MockClock()
        self.driver.commands._bind(ports['commands'])
        self.driver.target_grip._bind(ports['target_grip'])
        self.driver.idle_park_on._bind(ports['idle_park_on'])
        self.driver.power_off._bind(ports['power_off'])
        self.driver.servo_on._bind(ports['servo_on'])
        self.driver.servo_speed_share._bind(ports['servo_speed_share'])
        self.driver.gripper_force_cap_n._bind(ports['gripper_force_cap_n'])
        self.driver.state._bind(ports['state'], clock=self.clock)
        self.driver.grip._bind(ports['grip'], clock=self.clock)
        self.driver.robot_meta._bind(ports['robot_meta'], clock=self.clock)
        self.driver.arm_meta._bind(ports['arm_meta'], clock=self.clock)
        self.driver.setpoint._bind(ports['setpoint'], clock=self.clock)
        self.driver.sent_speed_share._bind(ports['sent_speed_share'], clock=self.clock)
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


@pytest.fixture
def capped_rig():
    result = Rig(motion=CAPPED_MOTION)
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
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](rig.driver)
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


def test_an_arm_whose_idle_park_stopped_gets_no_idle_park_again_after_a_grip_command(rig):
    rig.raise_arm()
    _block_joints_2_and_3_at(rig, 0.3)
    rig.tick(20)
    stopped_at = rig.vendor._pos[:6].copy()
    _block_joints_2_and_3_at(rig, 0.0)  # the operator takes the object away
    rig.grip.push(0.7)
    rig.tick(5)  # past the idle time

    np.testing.assert_allclose(rig.vendor._pos[:6], stopped_at, atol=0.005)
    assert rig.states.emitted[-1][1].status == RobotStatus.ERROR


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


def test_the_yambox_obstacles_place_the_plate_the_table_the_walls_the_stands_and_the_floor_in_their_world_frame():
    plate, table, right, front, left, stand, floor, under = roboarm_cfg.yambox_obstacles.instantiate().boxes
    # The feet stand on a plate 3 mm thick and 760 mm wide in the middle of the table, whose top is at z 0.30
    assert plate.lower[2] == pytest.approx(0.30)
    assert plate.upper[2] == pytest.approx(0.303) and plate.upper[1] - plate.lower[1] == pytest.approx(0.76)
    # The base frame of each arm is 9.5 mm under the top of the plate, as on every YAM mount
    for mount in embodiment_cfg.yam_bimanual_yambox.kwargs['mounts'].values():
        assert plate.upper[2] - mount[2] == pytest.approx(0.0095)
    assert table.upper[2] == pytest.approx(plate.lower[2]), 'the table top is level with the bottom of the plate'
    assert plate.lower[1] - table.lower[1] == pytest.approx(0.22) and table.upper[1] - plate.upper[1] == pytest.approx(
        0.22
    )
    assert table.lower[1] - right.upper[1] == pytest.approx(0.22), 'the right wall is 22 cm from the table'
    assert left.lower[1] - table.upper[1] == pytest.approx(0.22), 'the left wall is 22 cm from the table'
    assert front.lower[0] == pytest.approx(table.upper[0]), 'the front wall stands at the front edge of the table'
    assert stand.upper[0] == pytest.approx(plate.lower[0]), 'the camera stand is behind the plate'
    assert floor.upper[2] == 0.0, 'the floor is at z 0'
    assert under.upper[0] == pytest.approx(plate.lower[0]), 'the stand under the plate starts at its back edge'
    assert under.upper[2] == pytest.approx(table.upper[2]), 'the stand under the plate reaches the table top'


def test_each_yam_config_streams_with_the_acceleration_cap_of_the_default_stream():
    for config in (roboarm_cfg.yam, embodiment_cfg.yam_bimanual, embodiment_cfg.yam_bimanual_yambox):
        assert config.kwargs['stream'].instantiate() == DEFAULT_STREAM


def test_the_yambox_station_keeps_its_arms_clear_of_its_obstacles_and_the_other_bimanual_yams_have_none():
    yambox = embodiment_cfg.yam_bimanual_yambox.kwargs['obstacles'].instantiate()
    assert yambox == roboarm_cfg.yambox_obstacles.instantiate()
    assert embodiment_cfg.yam_bimanual.kwargs['obstacles'].instantiate() == NO_OBSTACLES


# The height of the arm-base frame of each bimanual embodiment under the earlier model.
EARLIER_MOUNT_Z = [(embodiment_cfg.yam_bimanual, 0.311), (embodiment_cfg.yam_bimanual_yambox, 0.303)]
# The 7 µm between the two models moves an IK answer by less than this.
SAME_JOINTS_RAD = 3e-4


def _earlier_world_poses(embodiment, earlier_z):
    """``(mount, q, pose)`` per arm and per earlier pose: ``pose`` is the world pose the earlier model reported."""
    mounts = embodiment.override(cameras={}).instantiate().static_meta[eval_keys.MOUNTS]
    for mount in map(mount_pose, mounts.values()):
        earlier_mount = geom.Transform3D(np.array([*mount.translation[:2], earlier_z]))
        for q, translation, quat in EARLIER_MODEL_POSES:
            pose = earlier_mount * geom.Transform3D(np.array(translation), geom.Rotation.from_quat(quat))
            yield mount, np.array(q), pose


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
    recorded = mount_pose(embodiment.static_meta[eval_keys.MOUNTS][keys.JOINTS])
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
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](rig.driver)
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
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](rig.driver)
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
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](rig.driver)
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


class CreepingJoint:
    """Readings in which joint 6 rests ``gap_rad`` off its command and creeps on at 15 mrad/s, back by 4 mrad at each
    slip: no window of the still rule is still."""

    JOINT, RATE_RAD_S, SLIP_RAD = 5, 0.015, 0.004

    def __init__(self, rig: Rig, monkeypatch: pytest.MonkeyPatch, gap_rad: float):
        self.read, self.clock, self.gap_rad = rig.vendor.get_observations, rig.clock, gap_rad
        monkeypatch.setattr(rig.vendor, 'get_observations', self)

    def __call__(self) -> dict[str, np.ndarray]:
        obs = self.read()
        obs[yam._JOINT_POS][self.JOINT] += self.gap_rad + (self.RATE_RAD_S * self.clock.now()) % self.SLIP_RAD
        return obs


def test_a_blocking_move_on_its_target_that_is_not_still_by_the_timeout_arrives_and_names_the_joint(
    world: pimm.World, rig: Rig, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """Joint 6 rests 8 mrad off, inside the 20 mrad tolerance, and moves more than the 2 mrad per 0.2 s of a still
    arm."""
    rig.rest()
    CreepingJoint(rig, monkeypatch, gap_rad=0.008)
    answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
    _until_answered(rig, answer)
    assert answer.result() is MoveStatus.ARRIVED
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any(YAM_JOINT_NAMES[CreepingJoint.JOINT] in message for message in warnings), warnings


def test_a_blocking_move_off_its_target_that_is_not_still_by_the_timeout_faults_and_names_the_joint(
    world: pimm.World, rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    rig.rest()
    CreepingJoint(rig, monkeypatch, gap_rad=yam.MOVE_SETTLE.tolerance_rad + 0.005)
    answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
    _until_answered(rig, answer)
    with pytest.raises(DeviceFault) as answered:
        answer.result()
    assert isinstance(answered.value.__cause__, TimeoutError)
    assert YAM_JOINT_NAMES[CreepingJoint.JOINT] in str(answered.value.__cause__)
    assert rig.states.emitted[-1][1].status == RobotStatus.ERROR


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
    # Joint 2 rests 0.03 rad from its goal at best, past the tolerance of 0.02 rad
    rig.vendor.bias = np.array([0.0, 0.04, 0.0, 0.0, 0.0, 0.0])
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


def test_the_setpoint_is_the_joints_and_the_grip_that_the_chain_received_last(rig):
    rig.raise_arm()
    rig.commands.push(command.CartesianPosition(YamKinematics().fk(np.array([0.2, 1.2, 0.9, 0.1, 0.3, 0.0]))))
    rig.grip.push(0.6)
    for _ in range(50):
        rig.tick()
        sent, setpoint = rig.vendor.targets[-1], _last(rig.setpoints)
        np.testing.assert_array_equal(setpoint.q, sent[:6])
        assert setpoint.grip == pytest.approx(1.0 - sent[6])  # the chain's 1 is open
    assert not np.allclose(_last(rig.setpoints).q, RAISED, atol=0.05)
    assert _last(rig.setpoints).grip == pytest.approx(0.6)


def test_the_chain_receives_a_streamed_grip_in_proportion(rig: Rig):
    rig.raise_arm()
    levels = np.linspace(0.0, 1.0, 101)
    sweep = np.concatenate([levels, levels[::-1]])

    opened = []
    for grip in sweep:
        rig.commands.push(command.JointPosition(RAISED))
        rig.grip.push(float(grip))
        rig.tick()
        opened.append(rig.vendor.targets[-1][6])

    np.testing.assert_allclose(opened, 1.0 - sweep, rtol=0, atol=1e-6)  # the chain's 1 is open


def test_the_driver_sends_a_setpoint_with_each_state_it_publishes(rig):
    rig.raise_arm()
    rig.commands.push(command.JointPosition(RAISED + 0.3))
    rig.tick(3)  # the move, and the idle park after it
    assert len(rig.setpoints.emitted) == len(rig.states.emitted)
    assert [t[EMITTED_WORLD] for t, _ in rig.setpoints.emitted] == [t[EMITTED_WORLD] for t, _ in rig.states.emitted]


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
    assert np.all(steps <= MAX_JOINT_SPEED * np.diff(sent_at) + 1e-12)


def test_a_stalled_loop_moves_the_streamed_target_one_tick_at_most_when_it_wakes(rig):
    rig.rest()
    rig.commands.push(command.JointPosition(RAISED))
    rig.tick(0.05)
    sent = len(rig.vendor.targets)
    rig.clock.advance(0.2)  # the loop stalls for twenty ticks
    rig.tick()
    asked = _asked(rig)[sent - 1 :]
    assert np.max(np.abs(np.diff(asked, axis=0))) <= MAX_STREAMED_STEP * (1 + 1e-9)


# Joints 2 and 3, the shoulder and the elbow
SHOULDER_AND_ELBOW = [1, 2]
# The limits of a user who sets joints 2 and 3 to 2.0 rad/s, and keeps the default on the other joints
SLOW_SHOULDER_AND_ELBOW = dataclasses.replace(
    yam.DEFAULT_MOTION, speed=np.array([np.pi, 2.0, 2.0, np.pi, np.pi, np.pi])
)


# Far from RAISED on joints 1, 2 and 3: each path asks joints 2 and 3 for more than 2.0 rad/s
FAR = RAISED + np.array([1.0, 1.5, 1.2, 0.0, 0.0, 0.0])


def _shoulder_and_elbow_speeds(sent: list[tuple[float, np.ndarray]]) -> np.ndarray:
    """The speeds of joints 2 and 3 between the last commands of each tick in ``sent``."""
    last = dict(sent)
    times, joints = np.array(list(last)), np.array(list(last.values()))
    return np.abs(np.diff(joints, axis=0) / np.diff(times)[:, None])[:, SHOULDER_AND_ELBOW]


def _record_commands(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> list[tuple[float, np.ndarray]]:
    """From now on, the time on the rig clock and the joints of each command sent."""
    sent, send = [], rig.vendor.command_joint_pos

    def record(joint_pos: np.ndarray) -> None:
        sent.append((rig.clock.now(), np.array(joint_pos[:6])))
        send(joint_pos)

    monkeypatch.setattr(rig.vendor, 'command_joint_pos', record)
    return sent


@pytest.mark.parametrize('refused', [False, True], ids=['stream', 'after_refused'])
@pytest.mark.parametrize('motion', [yam.DEFAULT_MOTION, SLOW_SHOULDER_AND_ELBOW], ids=['default', 'slow'])
def test_a_streamed_joint_target_turns_joints_2_and_3_at_their_speed_limit_at_most(
    motion: Motion, refused: bool, monkeypatch: pytest.MonkeyPatch
):
    rig = Rig(park_after_idle_s=60.0, motion=motion)
    try:
        rig.raise_arm()
        if refused:
            _refuse_a_command(rig)
        sent = _record_commands(rig, monkeypatch)
        rig.commands.push(command.JointPosition(FAR))
        rig.tick(1.5)
        peak = np.max(_shoulder_and_elbow_speeds(sent))
        assert peak == pytest.approx(float(np.max(motion.speed[SHOULDER_AND_ELBOW])))
        np.testing.assert_array_equal(_asked(rig)[-1], FAR)
    finally:
        rig.loop.close()


@STREAMS
def test_a_streamed_cartesian_target_turns_joints_2_and_3_no_faster_than_their_speed_limit(
    servo_on: bool, monkeypatch: pytest.MonkeyPatch
):
    rig = Rig(park_after_idle_s=60.0, motion=SLOW_SHOULDER_AND_ELBOW)
    rig.servo_on.push(servo_on)
    try:
        rig.ready()
        sent = _record_commands(rig, monkeypatch)
        _stream_poses(rig, [YamKinematics().fk(FAR)] * 150)
        speeds = _shoulder_and_elbow_speeds(sent)
        assert np.max(speeds) <= 2.0 * (1 + 1e-6)
        assert np.max(speeds) > 0.9 * 2.0, 'the stream did not ask for the speed limit'
    finally:
        rig.loop.close()


# A streamed command that the driver refuses
NOT_FINITE = command.JointPosition(np.full(6, np.nan))
# A streamed command that pins a control mode, which the YAM driver refuses
PINNED_MODE = command.JointPosition(RAISED, mode=command.PositionControl())


def _refuse_a_command(rig, refused: command.CommandType = NOT_FINITE) -> int:
    """Refuse a streamed command, and return the count of the joints sent so far."""
    rig.commands.push(refused)
    rig.tick()
    return len(rig.vendor.targets)


def _streamed_speeds(asked: np.ndarray) -> np.ndarray:
    """The joint speeds of the steps between ``asked``, from rest and back to rest."""
    still = np.zeros((1, asked.shape[1]))
    return np.vstack([still, np.diff(asked, axis=0) * yam._CONTROL_HZ, still])


@pytest.mark.parametrize('refused', [NOT_FINITE, PINNED_MODE], ids=['not_finite', 'pinned_mode'])
def test_a_joint_jump_after_a_refused_command_brakes_to_stop_on_its_target_within_the_acceleration_cap(
    capped_rig: Rig, refused: command.CommandType
):
    rig = capped_rig
    rig.raise_arm()
    sent = _refuse_a_command(rig, refused)
    target = RAISED + np.array([0.0, 0.0, 0.0, 0.4, 0.0, -0.8])
    rig.commands.push(command.JointPosition(target))
    rig.tick(0.9)
    asked = _asked(rig)[sent - 1 :]
    assert np.all(np.diff(asked[:, 3]) >= 0) and np.all(np.diff(asked[:, 5]) <= 0)
    np.testing.assert_allclose((asked[:, 3] - RAISED[3]) * -2, asked[:, 5] - RAISED[5], atol=1e-12)
    assert np.all(np.abs(np.diff(_streamed_speeds(asked), axis=0)) <= MAX_STREAMED_SPEED_CHANGE * (1 + 1e-9))
    np.testing.assert_array_equal(asked[-1], target)


def test_a_stream_with_no_acceleration_limit_steps_at_the_speed_cap_from_rest_also_after_a_refused_command(rig: Rig):
    assert np.all(np.isinf(yam.DEFAULT_MOTION.accel)), 'a YAM arm sets an acceleration limit by default'
    rig.raise_arm()
    sent = _refuse_a_command(rig)
    rig.commands.push(command.JointPosition(RAISED + np.array([0.0, 0.0, 0.0, 0.4, 0.0, 0.0])))
    rig.tick()
    assert np.max(np.abs(_asked(rig)[sent] - _asked(rig)[sent - 1])) == pytest.approx(MAX_STREAMED_STEP)


def test_a_target_after_a_refused_command_that_turns_back_changes_the_joint_speed_within_the_acceleration_cap():
    rig = Rig(park_after_idle_s=10.0, motion=CAPPED_MOTION)
    rig.raise_arm()
    sent = _refuse_a_command(rig)
    rig.commands.push(command.JointPosition(RAISED + np.array([1.0, 0.0, 0.0, 0.0, 0.5, 0.0])))
    rig.tick(0.3)
    back = RAISED - np.array([0.0, 0.0, 0.0, 0.5, 0.0, 0.0])
    rig.commands.push(command.JointPosition(back))
    rig.tick(2.0)
    asked = _asked(rig)[sent - 1 :]
    np.testing.assert_array_equal(asked[-1], back)
    assert np.all(np.abs(np.diff(_streamed_speeds(asked), axis=0)) <= MAX_STREAMED_SPEED_CHANGE * (1 + 1e-9))
    rig.loop.close()


def test_a_capped_stream_that_reaches_a_near_target_at_speed_brakes_within_the_acceleration_cap(capped_rig: Rig):
    rig = capped_rig
    rig.raise_arm()
    sent = len(rig.vendor.targets)
    rig.commands.push(command.JointPosition(RAISED + np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])))
    rig.tick(0.1)  # the stream is at speed
    last, before = _asked(rig)[-1], _asked(rig)[-2]
    speed = (last - before) * yam._CONTROL_HZ
    # The next step of the stream lands on this target at a speed it cannot stop from in one tick
    near = last + (speed - MAX_STREAMED_SPEED_CHANGE * np.sign(speed)) / yam._CONTROL_HZ
    rig.commands.push(command.JointPosition(near))
    rig.tick(0.9)
    asked = _asked(rig)[sent - 1 :]
    assert np.all(np.abs(np.diff(_streamed_speeds(asked), axis=0)) <= MAX_STREAMED_SPEED_CHANGE * (1 + 1e-9))
    np.testing.assert_allclose(asked[-1], near, atol=1e-12)


def test_a_stream_after_a_refused_command_changes_the_joint_speed_within_the_acceleration_cap_after_late_ticks(
    monkeypatch,
):
    rig = Rig(park_after_idle_s=10.0, motion=CAPPED_MOTION)
    rig.raise_arm()
    sent = _refuse_a_command(rig)
    sent_at = []
    command_joint_pos = rig.vendor.command_joint_pos

    def timed(joint_pos):
        sent_at.append(rig.clock.now())
        command_joint_pos(joint_pos)

    monkeypatch.setattr(rig.vendor, 'command_joint_pos', timed)
    at_the_limit = RAISED.copy()
    at_the_limit[3] = I2RT_YAM_RANGES[3, 1]
    rig.commands.push(command.JointPosition(at_the_limit))
    for _ in range(150):
        rig.clock.advance(0.0095)  # the loop wakes 9.5 ms late, and its next tick comes 0.5 ms later
        rig.tick()
    asked, times = _asked(rig)[sent:], np.array(sent_at)
    np.testing.assert_array_equal(asked[-1], at_the_limit)
    counted = np.minimum(np.diff(times), STEP_S)  # a late step counts one tick
    speeds = np.diff(asked, axis=0) / counted[:, None]
    accel = np.max(np.abs(np.diff(speeds, axis=0)), axis=1) / counted[1:]
    assert np.max(accel) <= MAX_JOINT_ACCEL * (1 + 1e-6)
    rig.loop.close()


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


def test_a_followed_pose_on_a_chain_that_reports_no_joint_limits_sends_finite_joints():
    rig = Rig(park_after_idle_s=60.0)
    rig.vendor.joint_limits = np.array([[-np.inf, np.inf]] * 6)  # as the echo chain of a sim run reports
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        there = start.translation + np.array([0.0, 0.1, 0.0])
        asked = _stream_poses(rig, _line(start.translation, there, start.rotation, 0.5))
        assert np.all(np.isfinite(asked)), 'the follow sent joints that are not finite'
    finally:
        rig.loop.close()


def test_a_cartesian_target_that_needs_joint_4_below_minus_half_pi_reaches_the_chain():
    rig = Rig(park_after_idle_s=60.0)  # no idle park before the move ends
    try:
        rig.raise_arm()
        wrist_down = RAISED.copy()
        wrist_down[3] = -1.62  # past -pi/2, inside the -1.69297 of the i2rt arm model
        rig.commands.push(command.CartesianPosition(YamKinematics().fk(wrist_down)))
        rig.tick(1.5)
        np.testing.assert_allclose(_asked(rig)[-1], wrist_down, atol=1e-6)
    finally:
        rig.loop.close()


def _stream_poses(rig, poses, every: int = 1):
    """Tick once for each Cartesian target, push the target of every ``every``-th tick, and return the joints the chain
    was asked for meanwhile."""
    sent = len(rig.vendor.targets)
    for i, pose in enumerate(poses):
        if i % every == 0:
            rig.commands.push(command.CartesianPosition(pose))
        rig.tick()
    return _asked(rig)[sent:]


def _line(start: np.ndarray, end: np.ndarray, rotation: geom.Rotation, seconds: float) -> list[geom.Transform3D]:
    ticks = int(seconds * yam._CONTROL_HZ)
    return [geom.Transform3D(start + (end - start) * (i + 1) / ticks, rotation) for i in range(ticks)]


def _around_the_base(degrees: np.ndarray) -> list[geom.Transform3D]:
    """The raised tool carried around the base, 0.3 m out and 0.25 m up, turning with it."""
    start = YamKinematics().fk(RAISED)
    poses = _line(start.translation, np.array([0.3, 0.0, 0.25]), start.rotation, 2.0)
    for angle in degrees:
        turn = geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.radians(angle)]))
        poses.append(geom.Transform3D(turn(np.array([0.3, 0.0, 0.25])), turn * start.rotation))
    return poses


def test_a_turn_whose_goal_the_ik_cannot_find_again_part_way_reaches_a_still_target_and_rests(caplog):
    kinematics = YamKinematics()
    # From these joints the IK of the target finds no answer part way through the turn
    start = np.array([2.9638, 3.4505, 2.9299, 1.4164, 1.3462, 0.3428])
    target = kinematics.fk(np.array([2.0277, 0.15, 2.9832, 1.1356, 1.4208, 0.7733]))
    rig = Rig(park_after_idle_s=1e9)
    try:
        rig.ready()
        for _ in range(600):
            rig.commands.push(command.JointPosition(start))
            rig.tick()
        asked = _stream_poses(rig, [target] * 1000)
        pos, _ = kinematics.miss(target, asked[-1])
        assert pos < 0.002, 'the arm did not reach the target'
        assert caplog.text.count('turning the joints') == 1, 'the arm turned more than once'
    finally:
        rig.loop.close()


def test_a_cartesian_stream_past_the_end_of_joint_1_turns_the_arm_around_to_reach_the_target(rig, caplog):
    rig.ready()
    poses = _around_the_base(np.linspace(0.0, -230.0, 800)) + [_around_the_base(np.array([-230.0]))[-1]] * 500
    asked = _stream_poses(rig, poses)
    reached = YamKinematics().fk(asked[-1])
    assert np.linalg.norm(reached.translation - poses[-1].translation) < 0.002
    assert asked[-1][0] > np.radians(120), 'joint 1 did not turn around the other way'
    turn_step = StreamTuning().turn_speed_rad_s / yam._CONTROL_HZ
    assert np.max(np.diff(asked[:, 0])) <= turn_step * (1 + 1e-9), 'joint 1 turned faster than the turn speed'
    assert 'turning the joints' in caplog.text


def test_a_stream_that_outruns_a_search_of_the_postures_turns_the_arm_only_once_its_target_settles(caplog):
    rig = Rig(stream=StreamTuning(search_steps_per_tick=FOLLOW_STEPS))  # a computer so slow that a search spans seconds
    try:
        rig.ready()
        carry = _around_the_base(np.linspace(0.0, -230.0, 800))  # 29°/s, which carries the target away from each search
        _stream_poses(rig, carry)
        assert 'turning the joints' not in caplog.text, 'the arm turned to an answer for a target it had left'
        _stream_poses(rig, [carry[-1]] * 1200)
        assert 'turning the joints' in caplog.text, 'a target left still started no turn'
        reached = YamKinematics().fk(_asked(rig)[-1])
        assert np.linalg.norm(reached.translation - carry[-1].translation) < 0.002
    finally:
        rig.loop.close()


def test_a_turn_whose_target_moves_on_fast_takes_each_goal_found_and_reaches_the_target_when_it_stops(rig, caplog):
    rig.ready()
    carry = _around_the_base(np.linspace(0.0, -230.0, 800))
    _stream_poses(rig, carry)
    while 'turning the joints' not in caplog.text:
        _stream_poses(rig, [carry[-1]])
    back = _around_the_base(np.linspace(-230.0, -60.0, 200))[-200:]  # 85°/s, faster than each search of the goal
    _stream_poses(rig, back + [back[-1]] * 200)  # the turn moves to the goal of each search that ends
    reached = YamKinematics().fk(_asked(rig)[-1])
    assert np.linalg.norm(reached.translation - back[-1].translation) < 0.002, 'the turn kept a goal the target left'


def _start_a_turn(rig, caplog, degrees: float = -230.0) -> geom.Transform3D:
    """Carry the target ``degrees`` around the base, past the end of joint 1, until a turn starts, and return the
    target the turn is for."""
    poses = _around_the_base(np.linspace(0.0, degrees, 800)) + [_around_the_base(np.array([degrees]))[-1]] * 300
    for pose in poses:
        rig.commands.push(command.CartesianPosition(pose))
        rig.tick()
        if 'turning the joints' in caplog.text:
            return poses[-1]
    raise AssertionError('no turn started')


def test_a_turn_whose_target_moves_on_with_no_stop_takes_each_goal_found(rig, caplog):
    rig.ready()
    _start_a_turn(rig, caplog)
    on = _around_the_base(np.linspace(-230.0, -300.0, 140))[-140:]  # 50°/s, away from the posture that the turn left
    asked = _stream_poses(rig, on)
    still = np.max(np.abs(np.diff(asked, axis=0)), axis=1) < 1e-9
    waits = np.lib.stride_tricks.sliding_window_view(still, int(DEFAULT_STREAM.turn_after_s * yam._CONTROL_HZ))
    assert not waits.all(axis=1).any(), 'the turn stood still while its target moved'
    assert asked[-1][0] - asked[0][0] > np.radians(90), 'joint 1 did not turn on toward the other posture'


def test_a_turn_whose_target_does_not_stop_moves_the_arm_along_with_it(rig, caplog):
    rig.ready()
    _start_a_turn(rig, caplog)
    back = _around_the_base(np.linspace(-230.0, -60.0, 200))[-200:]  # 85°/s, faster than each search of the goal
    asked = _stream_poses(rig, back)
    still = np.max(np.abs(np.diff(asked, axis=0)), axis=1) < 1e-9
    waits = np.lib.stride_tricks.sliding_window_view(still, int(DEFAULT_STREAM.turn_after_s * yam._CONTROL_HZ))
    assert not waits.all(axis=1).any(), 'the arm stood still while its target moved'
    kinematics = YamKinematics()
    reached = np.array([kinematics.fk(q).translation for q in asked])
    gaps = np.linalg.norm(reached - np.array([pose.translation for pose in back]), axis=1)
    assert np.max(gaps) < 0.2, 'the arm fell far behind its target'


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


def _timed_stream(rig, poses) -> tuple[np.ndarray, np.ndarray]:
    """Push one Cartesian target a tick, and return the time on the rig clock and the joints of each command sent."""
    sent, send = [], rig.vendor.command_joint_pos

    def record(joint_pos: np.ndarray) -> None:
        sent.append((rig.clock.now(), np.array(joint_pos[:6])))
        send(joint_pos)

    rig.vendor.command_joint_pos = record
    try:
        _stream_poses(rig, poses)
    finally:
        rig.vendor.command_joint_pos = send
    return np.array([t for t, _ in sent]), np.array([q for _, q in sent])


def _speeds(times: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """The joint speed of each step between two commands."""
    return np.diff(joints, axis=0) / np.diff(times)[:, None]


def _accelerations(times: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """The change of the joint speed from one step to the next, per second of the later step."""
    return np.diff(_speeds(times, joints), axis=0) / np.diff(times)[1:, None]


def _accel_limited(accel: float) -> Motion:
    """The joint motion limits of the arm with the acceleration limit ``accel`` on each joint."""
    return dataclasses.replace(yam.DEFAULT_MOTION, accel=np.full(len(YAM_JOINT_NAMES), accel))


def test_a_capped_acceleration_starts_and_stops_a_followed_cartesian_move_within_the_cap():
    accel = 25.0
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(accel))
    rig.ready()
    start = YamKinematics().fk(RAISED)
    there = geom.Transform3D(start.translation + np.array([0.0, 0.30, -0.10]), start.rotation)  # a 32 cm jump
    times, asked = _timed_stream(rig, [start] * 5 + [there] * 150)
    assert np.max(np.abs(_accelerations(times, asked))) <= accel * (1 + 1e-6)
    assert np.linalg.norm(YamKinematics().fk(asked[-1]).translation - there.translation) < 0.002
    rig.loop.close()


def _stream_on_ticks(rig, pose: geom.Transform3D, gaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Push ``pose`` a tick, each wake ``gaps[i]`` s or more after the last, and return the times and the last joints
    sent of each tick that had time to move in."""
    sent, send = [], rig.vendor.command_joint_pos

    def record(joint_pos: np.ndarray) -> None:
        sent.append((rig.clock.now(), np.array(joint_pos[:6])))
        send(joint_pos)

    rig.vendor.command_joint_pos = record
    for gap in gaps:
        rig.commands.push(command.CartesianPosition(pose))
        wait = next(rig.loop)
        if isinstance(wait, pimm.Sleep):
            rig.clock.advance(max(wait.seconds, gap))
    last = dict(sent)
    return np.array(list(last)), np.array(list(last.values()))


# A tick longer than this counts as a hold: the chain kept the joints, so a stream starts again from rest
CATCH_UP_S = yam._Arm._MAX_CATCH_UP_S
# A streamed step counts this long at most: a late tick does not catch up
STEP_S = yam._Arm._MAX_STEP_S


def _capped_speed_changes(
    times: np.ndarray, joints: np.ndarray, longest: np.ndarray | float = STEP_S
) -> tuple[np.ndarray, np.ndarray]:
    """The change of each joint speed from each tick to the next, and the time of the later tick that the cap allows
    it in. A tick counts its time up to ``longest``; after one longer than ``CATCH_UP_S`` the joints start from rest."""
    intervals = np.diff(times)
    counted = np.minimum(intervals, longest)
    speeds = np.diff(joints, axis=0) / counted[:, None]
    before = np.where((intervals[1:] > CATCH_UP_S)[:, None], 0.0, speeds[:-1])
    return np.abs(speeds[1:] - before), counted[1:]


def _uneven_ticks(count: int) -> np.ndarray:
    """Ticks of 16 ms and 10 ms in turn, and about one tick in ten of 10 to 40 ms."""
    rng = np.random.default_rng(7)
    even = np.where(np.arange(count) % 2 == 0, 0.016, 0.010)
    return np.where(rng.random(count) < 0.1, rng.uniform(0.01, 0.04, count), even)


def _record_servo_steps(monkeypatch: pytest.MonkeyPatch) -> dict[float, float]:
    """The time that the servo steps sent at each time cover, filled as the servo steps."""
    covered, record_sent = {}, Servo.record_sent

    def record(servo: Servo, q: np.ndarray, out: ServoOutput, now: float) -> None:
        covered[now] = covered.get(now, 0.0) + out.elapsed
        record_sent(servo, q, out, now)

    monkeypatch.setattr(Servo, 'record_sent', record)
    return covered


# From 0.3 s on, at speed, each third tick is 16 ms
_THIRD_TICK_LATE = np.where((np.arange(200) >= 30) & (np.arange(200) % 3 == 0), 0.016, 0.01)


@pytest.mark.parametrize('ticks', [_THIRD_TICK_LATE, _uneven_ticks(200)], ids=['third-late', 'uneven'])
@STREAMS
def test_a_late_tick_does_not_let_a_capped_cartesian_move_change_its_speed_faster_than_the_cap(
    ticks: np.ndarray, servo_on: bool, monkeypatch: pytest.MonkeyPatch
):
    accel = 12.0
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(accel))
    rig.servo_on.push(servo_on)
    servo_steps = _record_servo_steps(monkeypatch)
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        there = geom.Transform3D(start.translation + np.array([0.0, 0.30, -0.10]), start.rotation)
        times, joints = _stream_on_ticks(rig, there, ticks)  # the move speeds up, slows down and stops
        longest = np.array([servo_steps[t] for t in times[1:]]) if servo_on else STEP_S
        changes, counted = _capped_speed_changes(times, joints, longest)
        assert np.all(changes <= accel * counted[:, None] * (1 + 1e-6))
        assert np.linalg.norm(YamKinematics().fk(joints[-1]).translation - there.translation) < 0.002
    finally:
        rig.loop.close()


@pytest.mark.parametrize('late_s', [0.03, 0.038])
def test_a_servo_step_after_a_late_tick_moves_each_joint_one_tick_at_most_within_the_caps(late_s: float):
    motion = dataclasses.replace(_accel_limited(30.0), speed=np.full(len(YAM_JOINT_NAMES), 2.0))
    rig = Rig(park_after_idle_s=60.0, motion=motion)
    rig.servo_on.push(True)
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        there = geom.Transform3D(start.translation + np.array([0.0, 0.30, -0.10]), start.rotation)
        ticks = np.where(np.arange(60) == 40, late_s, 0.01)  # one late tick at speed
        times, joints = _stream_on_ticks(rig, there, ticks)
        steps = np.diff(joints, axis=0)
        late = int(np.argmax(np.diff(times)))
        assert np.max(np.abs(steps[late - 1])) > 0.9 * np.max(motion.speed) * STEP_S, 'the move was not at speed'
        assert np.all(np.abs(steps[late]) <= motion.speed * STEP_S * (1 + 1e-6)), 'the step passed the speed cap'
        change = np.abs(steps[late] - steps[late - 1])
        assert np.all(change <= motion.accel * STEP_S**2 * (1 + 1e-6)), 'the step passed the acceleration cap'
    finally:
        rig.loop.close()


class MotorLoopYam(FakeYam):
    """A ``FakeYam`` whose arm joints run the P-D law of i2rt's motors each millisecond of ``clock``, on the target
    joints and the speeds that its ``_update_joint_state`` gets. It keeps those speeds."""

    KP = np.array([80.0, 80.0, 80.0, 10.0, 10.0, 10.0])
    KD = np.array([5.0, 5.0, 5.0, 1.5, 1.5, 1.5])
    INERTIA = np.array([0.2, 0.2, 0.2, 0.02, 0.02, 0.02])  # kg m^2, assumed
    CYCLE_S = 0.001

    def __init__(self, clock: MockClock):
        super().__init__()
        self._clock = clock
        self._ran_until = clock.now()
        self._target = self._pos.copy()
        self.speeds: list[np.ndarray] = []

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        self.targets.append(joint_pos.copy())
        self._target = joint_pos.copy()

    def _update_joint_state(self, motor_torques: np.ndarray, joint_commands: Any) -> None:
        self.speeds.append(joint_commands.vel.copy())
        q, v, dt = self._pos[:6], self._vel[:6], self.CYCLE_S
        # Implicit in the damping, so a light joint stays stable
        push = self.KP * (joint_commands.pos[:6] - q) + self.KD * joint_commands.vel[:6]
        v = (v + push * dt / self.INERTIA) / (1 + self.KD * dt / self.INERTIA)
        self._pos[:6], self._vel[:6] = q + v * dt, v
        self._pos[6] = joint_commands.pos[6]

    def get_observations(self) -> dict[str, np.ndarray]:
        while self._ran_until < self._clock.now() - self.CYCLE_S / 2:
            self._ran_until += self.CYCLE_S
            self._update_joint_state(np.zeros(7), types.SimpleNamespace(pos=self._target.copy(), vel=np.zeros(7)))
        return super().get_observations()


def _connect_motors(rig: Rig) -> MotorLoopYam:
    """Give ``rig`` a chain with motors that run i2rt's P-D law, before the driver opens one."""
    motors = MotorLoopYam(rig.clock)
    rig.vendor = motors
    rig.driver._connect = lambda channel, sim, compensation: motors
    return motors


def _stream_on_motors(share: float) -> tuple[Rig, MotorLoopYam, np.ndarray]:
    """Stream a servo move of 32 cm with ``share`` to motors that run i2rt's P-D law, and return the rig, the motors and
    the gap in rad between the joints sent and the joints of the arm in each tick."""
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(30.0))
    motors = _connect_motors(rig)
    rig.servo_on.push(True)
    rig.servo_speed_share.push(share)
    rig.ready()
    start = YamKinematics().fk(RAISED)
    there = geom.Transform3D(start.translation + np.array([0.0, 0.30, -0.10]), start.rotation)
    motors.speeds.clear()
    gaps = []
    for _ in range(150):
        _stream_on_ticks(rig, there, np.array([0.01]))
        gaps.append(np.abs(motors._target[:6] - motors._pos[:6]))
    return rig, motors, np.array(gaps)


def test_the_speed_of_the_servo_takes_most_of_the_trail_off_the_arm():
    trails = {}
    for share in (0.0, 1.0):
        rig, motors, gaps = _stream_on_motors(share)
        rig.loop.close()
        trails[share] = float(np.max(np.sum(gaps, axis=1)))
        assert np.max(gaps[-1]) < 0.01, 'the arm did not come to rest at its target'
        assert _last(rig.speed_shares) == share
    assert trails[1.0] < 0.5 * trails[0.0]


def test_the_motors_get_the_share_of_the_servo_speed_and_no_speed_from_another_command():
    rig, motors, _ = _stream_on_motors(0.5)
    try:
        speeds = np.array(motors.speeds)
        assert np.max(np.abs(speeds[:, :6])) > 0.25 * MAX_JOINT_SPEED
        assert np.max(np.abs(speeds[:, :6])) <= 0.5 * MAX_JOINT_SPEED * (1 + 1e-6)
        assert np.all(speeds[:, 6] == 0.0), 'the gripper motor got a speed'
        motors.speeds.clear()
        rig.commands.push(command.JointPosition(RAISED))
        rig.tick(0.5)
        assert motors.speeds and not np.any(motors.speeds)
        assert [share for _, share in rig.speed_shares.emitted] == [0.0, 0.5, 0.0], 'a share went out with no change'
    finally:
        rig.loop.close()


def test_a_stream_on_the_servo_takes_a_new_share_also_while_servo_on_is_off():
    rig, _, _ = _stream_on_motors(0.5)
    try:
        rig.servo_on.push(False)
        rig.servo_speed_share.push(1.0)
        _stream_on_ticks(rig, YamKinematics().fk(RAISED), np.full(5, 0.01))
        assert _last(rig.setpoints).from_servo
        assert _last(rig.speed_shares) == 1.0
    finally:
        rig.loop.close()


def test_the_servo_sends_no_speed_by_default():
    rig, motors, _ = _stream_on_motors(0.0)
    rig.loop.close()
    assert not np.any(motors.speeds)


def test_the_motors_go_back_to_the_speed_zero_when_the_driver_stalls():
    clock, sent = MockClock(), []
    chain = types.SimpleNamespace(_update_joint_state=lambda torques, commands: sent.append(commands.vel.copy()))
    feed = SpeedFeed(chain, hold_s=0.04, now=clock.now)

    def cycle() -> np.ndarray:
        chain._update_joint_state(np.zeros(7), types.SimpleNamespace(vel=np.zeros(7)))
        return sent[-1]

    speeds = np.arange(1.0, 7.0)
    feed.feed(speeds)
    np.testing.assert_array_equal(cycle(), np.append(speeds, 0.0))
    clock.advance(0.039)
    np.testing.assert_array_equal(cycle(), np.append(speeds, 0.0))
    clock.advance(0.002)
    assert not np.any(cycle())


def test_a_chain_with_no_motor_loop_records_no_speed_share(rig: Rig):
    rig.servo_on.push(True)
    rig.servo_speed_share.push(1.0)
    rig.ready()
    _stream_on_ticks(rig, YamKinematics().fk(RAISED), np.full(20, 0.01))
    assert _last(rig.setpoints).from_servo
    assert _last(rig.speed_shares) == 0.0


@pytest.mark.parametrize('share', [-0.1, 1.1, float('nan')])
def test_a_speed_share_outside_zero_to_one_is_refused(share: float):
    with pytest.raises(ValueError, match='from 0 to 1'):
        checked_speed_share(share)


def _servo_settle_s(tick_s: float) -> float:
    """The time of a servo move of 32 cm to within 1 cm of its target, in a loop that runs on ticks of ``tick_s``."""
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(30.0))
    rig.servo_on.push(True)
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        there = geom.Transform3D(start.translation + np.array([0.0, 0.30, -0.10]), start.rotation)
        _stream_on_ticks(rig, start, np.full(30, tick_s))
        times, joints = _stream_on_ticks(rig, there, np.full(round(2.0 / tick_s), tick_s))
        gaps = np.array([np.linalg.norm(YamKinematics().fk(q).translation - there.translation) for q in joints])
        assert gaps[0] > 0.01 > gaps[-1], 'the arm did not move to the target'
        return times[int(np.argmax(gaps < 0.01))] - times[0]
    finally:
        rig.loop.close()


def test_a_servo_move_takes_as_long_in_a_loop_of_slow_ticks_as_in_a_loop_on_time():
    assert _servo_settle_s(0.016) == pytest.approx(_servo_settle_s(0.01), rel=0.1)


@pytest.mark.parametrize('stall_s', [0.05, 0.1])
@STREAMS
def test_a_capped_cartesian_move_starts_again_from_rest_after_a_stall_longer_than_its_catch_up(servo_on, stall_s):
    accel = 12.0
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(accel))
    rig.servo_on.push(servo_on)
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        there = geom.Transform3D(start.translation + np.array([0.0, 0.30, -0.10]), start.rotation)
        sent = []
        command_joint_pos = rig.vendor.command_joint_pos

        def record(joint_pos: np.ndarray) -> None:
            sent.append((rig.clock.now(), np.array(joint_pos[:6])))
            command_joint_pos(joint_pos)

        rig.vendor.command_joint_pos = record
        for i in range(60):
            rig.commands.push(command.CartesianPosition(there))
            wait = next(rig.loop)
            if isinstance(wait, pimm.Sleep):
                rig.clock.advance(wait.seconds + (stall_s if i == 40 else 0.0))  # the loop stalls at speed
        times = np.array([t for t, _ in sent])
        joints = np.array([q for _, q in sent])
        moves = np.diff(times) > 0  # a loop that wakes late can run a tick again at once, with no time to move in
        times, joints = times[np.append(True, moves)], joints[np.append(True, moves)]
        stall = int(np.argmax(np.diff(times)))
        before = (joints[stall] - joints[stall - 1]) / (times[stall] - times[stall - 1])
        assert np.max(np.abs(before)) > 1.0, 'the move was not at speed when the loop stalled'
        # The chain held the joints over the stall, so the step after it starts from rest within the cap, for one tick
        after = (joints[stall + 1] - joints[stall]) / STEP_S
        assert np.max(np.abs(after)) <= accel * STEP_S * (1 + 1e-6), 'the step after the stall jumped'
    finally:
        rig.loop.close()


def test_a_capped_descent_that_stops_does_not_pass_below_its_stop_height():
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(12.0))
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        stop = start.translation + np.array([0.0, 0.0, -0.18])
        poses = _line(start.translation, stop, start.rotation, 0.18 / 0.3)
        asked = _stream_poses(rig, poses + [poses[-1]] * 250)
        lowest = min(YamKinematics().fk(q).translation[2] for q in asked)
        assert lowest > stop[2] - 0.0005, f'the tool went {1000 * (stop[2] - lowest):.1f} mm below its stop height'
    finally:
        rig.loop.close()


def test_a_short_capped_jump_keeps_the_tool_near_its_line_and_does_not_pass_the_target():
    """A capped move to a near target keeps the tool near its line to the target, and does not pass the target."""
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(12.0))
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        there = start.translation + np.array([0.03, 0.0, -0.04])
        asked = _stream_poses(rig, [geom.Transform3D(there, start.rotation)] * 200)
        way = (there - start.translation) / np.linalg.norm(there - start.translation)
        tool = np.array([YamKinematics().fk(q).translation for q in asked]) - start.translation
        along = tool @ way
        assert np.max(np.linalg.norm(tool - np.outer(along, way), axis=1)) < 0.003, 'the tool left its line'
        assert np.max(along) < np.linalg.norm(there - start.translation) + 1e-6, 'the tool passed the target'
    finally:
        rig.loop.close()


def test_a_capped_stream_keeps_the_cap_when_a_send_to_the_chain_blocks(monkeypatch):
    accel = 12.0
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(accel))
    try:
        rig.ready()
        sent, send = [], rig.vendor.command_joint_pos

        def slow(joint_pos: np.ndarray) -> None:
            sent.append((rig.clock.now(), np.array(joint_pos[:6])))
            send(joint_pos)
            if len(sent) % 2:
                rig.clock.advance(0.01)  # every other send blocks for a tick

        monkeypatch.setattr(rig.vendor, 'command_joint_pos', slow)
        start = YamKinematics().fk(RAISED)
        far = start.translation + np.array([0.0, 0.3, -0.1])
        _stream_poses(
            rig, _line(start.translation, far, start.rotation, 0.6) + [geom.Transform3D(far, start.rotation)] * 60
        )
        times, joints = np.array([t for t, _ in sent]), np.array([q for _, q in sent])
        speeds = np.diff(joints, axis=0) / np.diff(times)[:, None]
        assert np.max(np.abs(speeds)) > 1.0, 'the stream did not run up to speed'
        changes = np.abs(np.diff(speeds, axis=0))
        assert np.all(changes <= accel * np.diff(times)[1:, None] * (1 + 1e-6)), 'a step broke the cap'
    finally:
        rig.loop.close()


@pytest.mark.parametrize('way', [(0.3, 0.0, 0.0), (0.2, 0.2, -0.2)])
def test_a_capped_stream_that_turns_back_at_speed_keeps_the_tool_near_its_line(way):
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(12.0))
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        far = start.translation + np.array(way)
        poses = _line(start.translation, far, start.rotation, 0.6) + _line(far, start.translation, start.rotation, 0.6)
        asked = _stream_poses(rig, poses + [poses[-1]] * 200)
        line = np.array(way) / np.linalg.norm(way)
        tool = np.array([YamKinematics().fk(q).translation for q in asked]) - start.translation
        off = np.max(np.linalg.norm(tool - np.outer(tool @ line, line), axis=1))
        assert off < 0.02, f'the tool left its line by {1000 * off:.1f} mm'
        assert np.linalg.norm(tool[-1]) < 0.001, 'the tool did not come back to its start'
    finally:
        rig.loop.close()


@pytest.mark.parametrize('ticks', [np.full(300, 0.01), _uneven_ticks(300)], ids=['even', 'uneven'])
@pytest.mark.parametrize('turn', [3.0, -3.0])
def test_a_capped_followed_move_that_runs_into_a_joint_limit_stops_there_within_the_cap(turn, ticks):
    accel = 12.0
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(accel))
    try:
        rig.ready()
        past_the_limit = YamKinematics().fk(RAISED + np.array([0.0, 0.0, 0.0, 0.0, 0.0, turn]))  # the wrist rolls on
        times, joints = _stream_on_ticks(rig, past_the_limit, ticks)
        changes, counted = _capped_speed_changes(times, joints)
        assert np.all(changes <= accel * counted[:, None] * (1 + 1e-6)), 'the speed changed faster than the cap'
        assert np.all(joints >= I2RT_YAM_RANGES[:, 0]) and np.all(joints <= I2RT_YAM_RANGES[:, 1]), 'a joint passed'
        limit = I2RT_YAM_RANGES[5, 1 if turn > 0 else 0]
        # The arm holds a still target out of reach where a follow brings the tool almost no nearer, near the limit. A
        # tick longer than the catch-up holds the joints, so with uneven ticks the wrist comes slower and stops sooner
        assert joints[-1][5] == pytest.approx(limit, abs=0.02), 'the wrist did not stop at its limit'
    finally:
        rig.loop.close()


@pytest.mark.parametrize('ticks', [np.full(200, 0.01), _uneven_ticks(200)], ids=['even', 'uneven'])
def test_a_servo_stream_after_a_joint_stream_into_a_joint_limit_keeps_the_joint_in_its_range(ticks):
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(12.0))
    rig.servo_on.push(True)
    try:
        rig.ready()
        limit = I2RT_YAM_RANGES[5, 1]
        at_limit = RAISED + np.array([0.0, 0.0, 0.0, 0.0, 0.0, limit])
        start = len(rig.vendor.targets)
        # The wrist rolls into its limit at the streamed speed cap, and a pose stream starts in the next tick
        pose, arrived = YamKinematics().fk(at_limit), False
        for gap in ticks:
            arrived = arrived or rig.vendor.targets[-1][5] == limit
            rig.commands.push(command.CartesianPosition(pose) if arrived else command.JointPosition(at_limit))
            wait = next(rig.loop)
            if isinstance(wait, pimm.Sleep):
                rig.clock.advance(max(wait.seconds, gap))
        joints = _asked(rig)[start:]
        assert np.all(joints[:, 5] <= limit + 1e-9), 'the wrist passed its limit'
        assert joints[:, 5].max() == pytest.approx(limit), 'the wrist did not reach its limit'
    finally:
        rig.loop.close()


def test_each_step_of_a_streamed_joint_target_keeps_the_acceleration_limit_from_rest():
    accel = 1.0
    rig = Rig(motion=_accel_limited(accel))
    rig.rest()
    sent = len(rig.vendor.targets)
    rig.commands.push(command.JointPosition(RAISED))
    rig.tick(0.2)
    speeds = _streamed_speeds(_asked(rig)[sent - 1 :])[:-1]
    assert np.max(np.abs(speeds[1])) == pytest.approx(accel / yam._CONTROL_HZ, rel=1e-6)
    assert np.all(np.abs(np.diff(speeds, axis=0)) <= accel / yam._CONTROL_HZ * (1 + 1e-9))
    rig.loop.close()


def test_a_turn_to_another_posture_starts_and_stops_within_the_acceleration_cap_at_its_own_speed():
    accel, turn_speed = 12.0, 1.0
    rig = Rig(park_after_idle_s=60.0, stream=StreamTuning(turn_speed_rad_s=turn_speed), motion=_accel_limited(accel))
    rig.ready()
    poses = _around_the_base(np.linspace(0.0, -230.0, 800)) + [_around_the_base(np.array([-230.0]))[-1]] * 500
    times, asked = _timed_stream(rig, poses)
    assert asked[-1][0] > np.radians(120), 'joint 1 did not turn around the other way'
    speeds = _speeds(times, asked)
    assert np.max(speeds[:, 0]) <= turn_speed * (1 + 1e-6)
    turning = np.flatnonzero(speeds[:, 0] > 0)  # joint 1 turns up only in the turn
    changes = _accelerations(times, asked)[turning[0] - 1 : turning[-1] + 1]
    assert np.max(np.abs(changes)) <= accel * (1 + 1e-6)
    rig.loop.close()


# The table of the yambox station in the arm-base frame of its right arm, 23.5 mm below the feet, and a wall 28 cm to
# the right of the feet
TABLE = Box((-0.23, -0.28, -0.0635), (1.17, 0.92, -0.0235))
RIGHT_WALL = Box((-0.23, -0.33, -0.0635), (1.22, -0.28, 1.49))


@pytest.mark.parametrize('kept_clear', [False, True])
@STREAMS
def test_a_blocking_move_that_interrupts_a_capped_stream_brakes_it_within_the_cap_and_ramps_from_the_joints_sent(
    world, monkeypatch, kept_clear, servo_on
):
    """A stream at speed brakes to rest within the acceleration cap before the move, and the ramp starts at the joints
    sent, also under the obstacle bounds. A ramp from the joints read would send the arm back to where it reads, far
    faster than any cap allows."""
    accel = 12.0
    obstacles = (TABLE, RIGHT_WALL) if kept_clear else ()
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(accel), obstacles=Obstacles(obstacles))
    rig.servo_on.push(servo_on)
    try:
        rig.ready()
        rig.vendor.speed = 0.3  # the chain lags its commands, as a real one does
        sent, send = [], rig.vendor.command_joint_pos

        def record(joint_pos: np.ndarray) -> None:
            sent.append((rig.clock.now(), np.array(joint_pos[:6])))
            send(joint_pos)

        monkeypatch.setattr(rig.vendor, 'command_joint_pos', record)
        start = YamKinematics().fk(RAISED)
        there = geom.Transform3D(start.translation + np.array([0.0, 0.40, -0.10]), start.rotation)
        for _ in range(40):  # the stream runs up to its speed
            rig.commands.push(command.CartesianPosition(there))
            rig.tick()
        streamed = len(sent)
        answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
        _until_answered(rig, answer)
        answer.result()
        last = dict(sent)  # the last joints sent in each tick
        times, joints = np.array(list(last)), np.array(list(last.values()))
        streamed = len(dict(sent[:streamed]))
        cap = max(MAX_JOINT_SPEED, yam.MOVE_SETTLE.max_speed_rad_s)
        assert np.all(np.abs(np.diff(joints, axis=0)) <= cap * np.diff(times)[:, None] * (1 + 1e-6)), 'a step jumped'
        speeds = np.diff(joints, axis=0) / np.diff(times)[:, None]
        assert np.max(np.abs(speeds[streamed - 2])) > 1.0, 'the stream was not at speed when the move came'
        rest = streamed - 2 + int(np.argmax(np.all(speeds[streamed - 2 :] == 0.0, axis=1)))
        changes = np.abs(np.diff(speeds[streamed - 2 : rest + 1], axis=0))
        assert np.all(changes <= accel * np.diff(times)[streamed - 1 : rest + 1, None] * (1 + 1e-6)), 'no brake'
        # The tool stops off the line it moved along when the move came by less than a quarter of its travel: the
        # brake keeps the joints on one line, and the tool path bends more the farther it brakes
        tool = np.array([YamKinematics().fk(q).translation for q in joints[streamed - 2 : rest + 2]])
        line = (tool[1] - tool[0]) / np.linalg.norm(tool[1] - tool[0])
        off = tool - tool[0]
        bend = float(np.max(np.linalg.norm(off - np.outer(off @ line, line), axis=1)))
        travel = float(np.linalg.norm(off[-1]))
        assert bend < 0.25 * travel, f'the brake bent the tool path by {1000 * bend:.1f} mm in {1000 * travel:.0f} mm'
    finally:
        rig.loop.close()


def test_a_blocking_move_refused_during_a_capped_stream_at_speed_brakes_the_stream_within_the_cap(world, monkeypatch):
    accel = 12.0
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(accel))
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        there = geom.Transform3D(start.translation + np.array([0.0, 0.40, -0.10]), start.rotation)
        sent, send = [], rig.vendor.command_joint_pos

        def record(joint_pos: np.ndarray) -> None:
            sent.append((rig.clock.now(), np.array(joint_pos[:6])))
            send(joint_pos)

        monkeypatch.setattr(rig.vendor, 'command_joint_pos', record)
        _stream_poses(rig, [there] * 40)  # the stream runs up to its speed
        streamed = len(sent)
        refused = geom.Transform3D(np.array([1.0, 0.0, 0.3]), start.rotation)  # out of reach: no IK answer
        answer = _sync_caller(world, rig)(command.CartesianPosition(refused))
        _until_answered(rig, answer)
        with pytest.raises(ValueError):
            answer.result()
        rig.tick(1.0)
        last = dict(sent)
        times, joints = np.array(list(last)), np.array(list(last.values()))
        speeds = np.diff(joints, axis=0) / np.diff(times)[:, None]
        assert np.max(np.abs(speeds[len(dict(sent[:streamed])) - 2])) > 1.0, 'the stream was not at speed'
        changes = np.abs(np.diff(speeds, axis=0))
        assert np.all(changes <= accel * np.diff(times)[1:, None] * (1 + 1e-6)), 'the refusal stopped the arm at once'
    finally:
        rig.loop.close()


def test_a_blocking_move_after_a_joint_stream_at_speed_sends_no_joints_past_the_last_joints_streamed(world):
    """A joint stream with no acceleration limit can stop at its goal from full speed. The brake before a blocking move
    must not carry the arm on past the joints streamed."""
    rig = Rig(park_after_idle_s=60.0)
    try:
        rig.ready()
        start = _asked(rig)[-1]
        for _ in range(5):  # joint 1 runs at full speed toward a goal 1 rad away
            rig.commands.push(command.JointPosition(start + np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])))
            rig.tick()
        streamed = _asked(rig)
        assert streamed[-1][0] - streamed[-2][0] == pytest.approx(MAX_STREAMED_STEP, rel=1e-6)
        answer = _sync_caller(world, rig)(command.JointPosition(start))
        _until_answered(rig, answer)
        answer.result()
        assert np.max(_asked(rig)[len(streamed) :, 0]) <= streamed[-1][0] + 1e-9, 'the brake passed the joints streamed'
    finally:
        rig.loop.close()


def test_a_capped_turn_that_comes_to_rest_stays_at_rest():
    """A capped turn that comes to rest stays at rest at its goal."""
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(12.0))
    try:
        rig.ready()
        poses = _around_the_base(np.linspace(0.0, -230.0, 800)) + [_around_the_base(np.array([-230.0]))[-1]] * 600
        asked = _stream_poses(rig, poses)
        assert asked[-1][0] > np.radians(120), 'joint 1 did not turn around the other way'
        after = asked[np.flatnonzero(np.diff(asked[:, 0]) > 1e-6)[-1] + 1 :]  # from the last step of the turn on
        rest = int(np.argmax(np.max(np.abs(np.diff(after, axis=0)), axis=1) <= 1e-9))
        assert np.max(np.abs(after[rest:] - after[rest])) <= 1e-6, 'the turn stood still short of its goal'
    finally:
        rig.loop.close()


@pytest.mark.parametrize(
    'fields',
    [
        {'turn_speed_rad_s': True},
        {'turn_speed_rad_s': 0.0},
        {'turn_speed_rad_s': np.nan},
        {'turn_after_s': -1.0},
        {'travel_cost_m_per_rad': np.nan},
        {'search_steps_per_tick': 0},
        {'search_steps_per_tick': FOLLOW_STEPS - 1},
        {'search_steps_per_tick': np.nan},
        {'search_steps_per_tick': np.inf},
        {'search_steps_per_tick': 2.5},
        {'search_steps_per_tick': True},
        {'follow_iterations': 0},
        {'follow_iterations': np.nan},
        {'follow_iterations': 2.0},
    ],
)
def test_a_stream_tuning_out_of_the_range_of_its_field_is_refused(fields):
    with pytest.raises(ValueError):
        StreamTuning(**fields)


def test_the_driver_refuses_joint_motion_limits_of_another_count_of_joints():
    seven = Motion(speed=np.full(7, 1.0), accel=np.full(7, 1.0), jerk=np.full(7, 1.0))
    with pytest.raises(ValueError, match='one value per arm joint'):
        yam.Robot('can0', motion=seven)


def test_the_yam_motion_config_takes_a_limit_per_joint_in_place_of_the_default():
    motion = roboarm_cfg.yam_motion.override(accel=[6.0] * 6).instantiate()
    np.testing.assert_array_equal(motion.accel, np.full(6, 6.0))
    np.testing.assert_array_equal(motion.speed, yam.DEFAULT_MOTION.speed)


@pytest.mark.parametrize(
    'fields',
    [
        {'approach_rate_per_s': 0.0},
        {'link_clearance_m': -0.01},
        {'fingertip_clearance_m': np.inf},
        {'approach_rate_per_s': True},
        {'link_clearance_m': True},
        {'fingertip_clearance_m': False},
    ],
)
def test_obstacle_settings_that_are_not_finite_or_in_range_are_refused(fields):
    with pytest.raises(ValueError):
        Obstacles(**fields)


def test_a_box_whose_corners_are_not_ordered_is_refused():
    with pytest.raises(ValueError):
        Box(lower=(0.0, 0.0, 0.0), upper=(1.0, -1.0, 1.0))


def test_the_distance_to_a_box_is_signed_and_grows_along_its_direction():
    box = (Box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),)
    points = np.array([[0.5, 0.5, 1.2], [0.5, 0.5, 0.9], [1.3, 1.4, 0.5]])
    distance, direction = distances(points, box)
    np.testing.assert_allclose(distance[:, 0], [0.2, -0.1, 0.5])
    np.testing.assert_allclose(direction[:, 0], [[0, 0, 1], [0, 0, 1], [0.6, 0.8, 0]])


def test_a_bounded_step_keeps_each_bound_and_moves_freely_along_them():
    rows, bounds = np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]), np.array([-0.01])
    step = bounded_step(np.array([0.3, 0.0, -0.5, 0.0, 0.0, 0.0]), rows, bounds)
    np.testing.assert_allclose(step, [0.3, 0.0, -0.01, 0.0, 0.0, 0.0])
    rng = np.random.default_rng(0)
    for _ in range(200):
        rows, bounds = rng.normal(size=(5, 6)), -rng.uniform(0.0, 0.05, 5)
        assert np.all(rows @ bounded_step(rng.normal(size=6) * 0.05, rows, bounds) >= bounds - 1e-9)


def test_a_bounded_step_that_cannot_keep_a_positive_bound_is_zero():
    rng = np.random.default_rng(0)
    for _ in range(500):
        rows, bounds = rng.normal(size=(8, 6)), rng.uniform(-0.05, 0.05, 8)
        step = bounded_step(rng.normal(size=6) * 0.05, rows, bounds)
        assert np.all(step == 0.0) or np.all(rows @ step >= bounds - 1e-9)


CLEAR = Obstacles((TABLE, RIGHT_WALL))


def _gaps(joints: np.ndarray, boxes=(TABLE, RIGHT_WALL), base=geom.Transform3D.identity) -> tuple[np.ndarray, ...]:
    """The least gap of the mesh of the fingertips and of the rest of the arm to ``boxes``, at each of ``joints``: the
    gap of each point less how far the mesh vertices near it reach from it."""
    kinematics, tips, links = YamKinematics(), [], []
    matrix, shapes = base.as_matrix, kinematics.clear_shapes
    for q in joints:
        frames = ref.clear_bodies(kinematics, q)
        least = [
            (distances((s.points @ r.T + o) @ matrix[:3, :3].T + matrix[:3, 3], boxes)[0].min(axis=1) - s.cover_m).min()
            for s, r, o in zip(shapes, frames.rotations, frames.origins, strict=True)
        ]
        tips.append(min(g for g, s in zip(least, shapes, strict=True) if s.fingertip))
        links.append(min(g for g, s in zip(least, shapes, strict=True) if not s.fingertip))
    return np.array(tips), np.array(links)


def _pointing_down() -> geom.Rotation:
    return geom.Rotation.from_rotvec(np.array([0.0, np.pi / 2, 0.0])) * YamKinematics().fk(RAISED).rotation


@STREAMS
def test_a_cartesian_target_below_the_table_stops_the_fingertips_at_it(servo_on):
    rig = Rig(park_after_idle_s=60.0, obstacles=CLEAR)
    rig.servo_on.push(servo_on)
    rig.ready()
    start, below = YamKinematics().fk(RAISED).translation, np.array([0.35, -0.10, TABLE.upper[2] - 0.04])
    asked = _stream_poses(
        rig, _line(start, below, _pointing_down(), 2.0) + [geom.Transform3D(below, _pointing_down())] * 300
    )
    tips, links = _gaps(asked)
    assert tips.min() >= -0.001
    assert tips[-1] < 0.003, 'the fingertips stopped short of the table'
    assert links.min() >= CLEAR.link_clearance_m - 0.001
    rig.loop.close()


def test_an_arm_that_sags_below_its_commands_stops_its_measured_fingertips_at_the_table():
    rig = Rig(park_after_idle_s=60.0, obstacles=CLEAR)
    rig.ready()
    rig.vendor.bias[1] = np.radians(4.0)  # stretched forward and low, the arm rests 4° lower on joint 2 than sent
    start, below = YamKinematics().fk(RAISED).translation, np.array([0.35, -0.10, TABLE.upper[2] - 0.04])
    measured = []
    for pose in _line(start, below, _pointing_down(), 2.0) + [geom.Transform3D(below, _pointing_down())] * 300:
        rig.commands.push(command.CartesianPosition(pose))
        rig.tick()
        measured.append(rig.vendor._pos[:6].copy())
    tips, links = _gaps(np.array(measured))
    assert tips.min() >= -0.001
    assert tips[-1] < 0.003, 'the fingertips stopped short of the table'
    assert links.min() >= CLEAR.link_clearance_m - 0.001
    rig.loop.close()


def test_an_arm_that_sags_off_the_top_of_a_block_stops_its_measured_fingertips_at_the_side_of_the_block():
    # The sent fingertips come 1 cm over the top of a block, the measured ones 2.7 cm lower at its side. A move along
    # the top runs the measured fingertips into the side.
    over = np.array([0.35, -0.10, 0.05])
    block = Box((0.427, -0.25, -0.05), (0.60, 0.05, 0.029))
    rig = Rig(park_after_idle_s=60.0, obstacles=Obstacles((block,)))
    rig.ready()
    rig.vendor.bias[1] = np.radians(4.0)
    start = YamKinematics().fk(RAISED).translation
    poses = _line(start, over, _pointing_down(), 2.0) + [geom.Transform3D(over, _pointing_down())] * 100
    along = over + np.array([0.06, 0.0, 0.0])
    measured = []
    for pose in poses + _line(over, along, _pointing_down(), 1.5) + [geom.Transform3D(along, _pointing_down())] * 200:
        rig.commands.push(command.CartesianPosition(pose))
        rig.tick()
        measured.append(rig.vendor._pos[:6].copy())
    tips, _ = _gaps(np.array(measured), boxes=(block,))
    assert tips.min() >= -0.001
    assert tips[-1] < 0.003, 'the fingertips stopped short of the block'
    rig.loop.close()


def _stream_joints(rig, targets):
    sent = len(rig.vendor.targets)
    for target in targets:
        rig.commands.push(command.JointPosition(target))
        rig.tick()
    return _asked(rig)[sent:]


def test_a_joint_target_into_the_table_stops_the_arm_at_it():
    rig = Rig(park_after_idle_s=60.0, obstacles=CLEAR)
    rig.ready()
    into = np.radians([-82.0, 92.0, 18.0, -53.0, -46.0, -20.0])  # the open fingers 17 mm in the table
    asked = _stream_joints(rig, [into] * 400)
    tips, _ = _gaps(asked)
    assert tips.min() >= -0.001
    assert tips[-1] < 0.005, 'the fingertips stopped short of the table'
    rig.loop.close()


@STREAMS
def test_a_capped_stream_into_the_table_keeps_the_cap_while_the_table_holds_it_back(servo_on):
    accel = 12.0
    rig = Rig(park_after_idle_s=600.0, motion=_accel_limited(accel), obstacles=CLEAR)
    rig.servo_on.push(servo_on)
    rig.ready()
    start = YamKinematics().fk(RAISED)
    below = np.array([0.35, 0.0, -0.10])  # 77 mm under the table top
    poses = _line(start.translation, below, start.rotation, 0.5) + [geom.Transform3D(below, start.rotation)] * 100
    times, asked = _timed_stream(rig, poses)
    # The wrist runs to its joint limit while the table holds the tool back: it slows within the cap too
    assert np.all(np.abs(_accelerations(times, asked)) <= accel * (1 + 1e-6))
    tips, links = _gaps(asked)
    assert min(tips.min(), links.min() - CLEAR.link_clearance_m) >= -0.001
    rig.loop.close()


# The base of the right yambox arm in the world frame
YAMBOX_BASE = geom.Transform3D(np.array([0.30, -0.305, 0.2935]))


def _fast_moves_near_the_yambox_table(motion: Motion | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The time and the joints of each command of a capped stream of fast moves of the right yambox arm near its table:
    moves of 0.12 s to 0.35 s between points from 20 mm under the base frame to 50 mm over it. ``motion`` is the
    ``yam_motion`` config where it is None."""
    stream, obstacles = roboarm_cfg.yam_stream.instantiate(), roboarm_cfg.yambox_obstacles.instantiate()
    limits: Motion = roboarm_cfg.yam_motion.instantiate() if motion is None else motion
    rig = Rig(park_after_idle_s=600.0, stream=stream, motion=limits, obstacles=obstacles, base_pose=YAMBOX_BASE)
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        rng, here, poses = np.random.default_rng(17), start.translation, []
        for _ in range(12):
            there = np.array([rng.uniform(0.2, 0.5), rng.uniform(-0.3, 0.3), rng.uniform(-0.02, 0.05)])
            poses += _line(here, there, start.rotation, rng.uniform(0.12, 0.35))
            here = there
        return _timed_stream(rig, [YAMBOX_BASE * pose for pose in poses])
    finally:
        rig.loop.close()


def test_a_capped_stream_of_fast_moves_near_the_yambox_table_keeps_the_cap_and_the_clearance():
    obstacles = roboarm_cfg.yambox_obstacles.instantiate()
    accel = roboarm_cfg.yam_motion.instantiate().accel
    times, asked = _fast_moves_near_the_yambox_table()
    assert np.all(np.abs(_accelerations(times, asked)) <= accel * (1 + 1e-6))
    tips, links = _gaps(asked, boxes=obstacles.boxes, base=YAMBOX_BASE)
    assert min(tips.min() - obstacles.fingertip_clearance_m, links.min() - obstacles.link_clearance_m) >= -0.001


def test_a_stream_that_the_yambox_table_holds_back_turns_each_joint_no_faster_than_its_speed_limit():
    # Joints 2 and 3 at 1.5 rad/s: the slides along the table in these moves reach that speed
    speed = np.array([np.pi, 1.5, 1.5, np.pi, np.pi, np.pi])
    times, asked = _fast_moves_near_the_yambox_table(dataclasses.replace(yam.DEFAULT_MOTION, speed=speed))
    assert np.all(np.abs(_speeds(times, asked)) <= speed * (1 + 1e-6))


@pytest.mark.parametrize('late_s', [0.0095, 0.02], ids=['short-tick', 'late-tick'])
def test_a_joint_stream_that_the_table_holds_back_turns_each_joint_within_its_speed_limit_over_the_tick_it_counts(
    late_s: float, monkeypatch: pytest.MonkeyPatch
):
    # Joints 2 and 3 at 0.3 rad/s: the slides along the table in this turn of the wrist reach that speed
    speed = np.array([np.pi, 0.3, 0.3, np.pi, np.pi, np.pi])
    rig = Rig(park_after_idle_s=60.0, motion=dataclasses.replace(yam.DEFAULT_MOTION, speed=speed), obstacles=CLEAR)
    try:
        rig.ready()
        _stream_joints(rig, [np.radians([-82.0, 92.0, 18.0, -53.0, -46.0, -20.0])] * 500)  # the fingers on the table
        down = rig.vendor._pos[:6] + np.array([0.0, 0.0, 0.0, 0.6, 0.0, 0.0])  # the wrist turns the fingers down
        sent = _record_commands(rig, monkeypatch)
        for i in range(300):
            rig.commands.push(command.JointPosition(down))
            if i % 3 == 2:
                rig.clock.advance(late_s)  # the loop wakes late; at 9.5 ms its next tick comes 0.5 ms later
            rig.tick()
    finally:
        rig.loop.close()
    last = dict(sent)
    times, joints = np.array(list(last)), np.array(list(last.values()))
    # A streamed step counts one tick at most
    most = speed * np.minimum(np.diff(times), 1 / yam._CONTROL_HZ)[:, None]
    assert np.all(np.abs(np.diff(joints, axis=0)) <= most * (1 + 1e-6) + 1e-12)


# The compiled check and the numpy reference sum in another order, so a step differs by rounding alone
SAME_STEP_RAD = 1e-9


def test_the_compiled_obstacle_check_gives_the_steps_and_the_commands_of_the_numpy_reference(monkeypatch):
    sk = pytest.importorskip('shared_kinematics', reason='the YAM obstacle check needs shared_kinematics')
    _, asked = _fast_moves_near_the_yambox_table()
    compiled, gaps, cut = YamKinematics.obstacle_check, [], []

    def reference_check(
        kinematics: YamKinematics,
        obstacles: Obstacles,
        base: geom.Transform3D,
        attachments: tuple[Attachment, ...] = (),
    ):
        scene = ref.Scene(kinematics, obstacles, base)
        return ref.ReferenceCheck(compiled(kinematics, obstacles, base, attachments), scene, gaps, cut)

    def reference_stream(arm: yam._Arm):
        check = arm._obstacle_check
        assert check is not None
        stream = sk.JointStream(arm._stream_limits(None), rest_after=arm._MAX_CATCH_UP_S)
        return ref.ReferenceStream(stream, check, arm._obstacles.approach_rate_per_s)

    stream = functools.cached_property(reference_stream)
    stream.__set_name__(yam._Arm, '_guarded_stream')
    monkeypatch.setattr(YamKinematics, 'obstacle_check', reference_check)
    monkeypatch.setattr(yam._Arm, '_guarded_stream', stream)
    _, by_reference = _fast_moves_near_the_yambox_table()
    assert max(gaps) <= SAME_STEP_RAD
    assert sum(cut) >= 20 and len(cut) - sum(cut) >= 20  # the check cuts some steps and keeps others
    assert by_reference.shape == asked.shape
    assert np.max(np.abs(by_reference - asked)) <= SAME_STEP_RAD


class _HoldingCheck:
    """An obstacle check that holds each step at the joints sent while ``holding``, and keeps each step otherwise."""

    def __init__(self, compiled: 'ObstacleCheck'):
        self._compiled, self.holding = compiled, False

    def least_gap(self, q: np.ndarray) -> float:
        return self._compiled.least_gap(q)

    def clear_step(
        self,
        sent: np.ndarray,
        measured: np.ndarray,
        step: np.ndarray,
        rate: float,
        low: np.ndarray,
        high: np.ndarray,
        within_farthest: bool,
    ) -> np.ndarray:
        return np.zeros_like(step) if self.holding else step


def test_a_joint_stream_that_an_obstacle_held_speeds_up_again_within_the_acceleration_cap(
    monkeypatch: pytest.MonkeyPatch,
):
    sk = pytest.importorskip('shared_kinematics', reason='the YAM obstacle check needs shared_kinematics')
    compiled, checks = YamKinematics.obstacle_check, []

    def holding_check(
        kinematics: YamKinematics,
        obstacles: Obstacles,
        base: geom.Transform3D,
        attachments: tuple[Attachment, ...] = (),
    ):
        checks.append(_HoldingCheck(compiled(kinematics, obstacles, base, attachments)))
        return checks[-1]

    def reference_stream(arm: yam._Arm):
        check = arm._obstacle_check
        assert check is not None
        stream = sk.JointStream(arm._stream_limits(None), rest_after=arm._MAX_CATCH_UP_S)
        return ref.ReferenceStream(stream, check, arm._obstacles.approach_rate_per_s)

    stream = functools.cached_property(reference_stream)
    stream.__set_name__(yam._Arm, '_guarded_stream')
    monkeypatch.setattr(YamKinematics, 'obstacle_check', holding_check)
    monkeypatch.setattr(yam._Arm, '_guarded_stream', stream)
    rig = Rig(park_after_idle_s=60.0, motion=CAPPED_MOTION, obstacles=CLEAR)
    try:
        rig.ready()
        far = _asked(rig)[-1] + np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
        checks[-1].holding = True
        held = _stream_joints(rig, [far] * 5)
        checks[-1].holding = False
        away = _stream_joints(rig, [far] * 100)
    finally:
        rig.loop.close()
    assert np.ptp(held, axis=0).max() == 0.0, 'the obstacle did not hold the stream'
    speeds = np.diff(np.vstack([held[-1:], away]), axis=0) * yam._CONTROL_HZ
    assert np.max(np.abs(speeds)) > 1.0, 'the stream did not speed up'
    changes = np.abs(np.diff(np.vstack([np.zeros(6), speeds]), axis=0))
    assert np.all(changes <= MAX_STREAMED_SPEED_CHANGE * (1 + 1e-9))


def test_the_least_gap_of_the_compiled_obstacle_check_is_the_least_gap_of_each_point():
    pytest.importorskip('shared_kinematics', reason='the YAM obstacle check needs shared_kinematics')
    kinematics, rng = YamKinematics(), np.random.default_rng(3)
    obstacles = roboarm_cfg.yambox_obstacles.instantiate()
    check, scene = kinematics.obstacle_check(obstacles, YAMBOX_BASE), ref.Scene(kinematics, obstacles, YAMBOX_BASE)
    for q in rng.uniform(kinematics.lower, kinematics.upper, (50, 6)):
        assert check.least_gap(q) == pytest.approx(ref.least_gap(scene, q), abs=1e-12)


def test_a_blocking_move_to_a_target_in_an_obstacle_is_refused_at_once_for_the_obstacle(world):
    rig = Rig(park_after_idle_s=60.0, obstacles=CLEAR)
    rig.ready()
    into = np.radians([-82.0, 92.0, 18.0, -53.0, -46.0, -20.0])  # the open fingers 17 mm in the table
    sync = _sync_caller(world, rig)
    for asked in (command.CartesianPosition(YamKinematics().fk(into)), command.JointPosition(into)):
        answer = sync(asked)
        _until_answered(rig, answer, within_s=0.5)
        with pytest.raises(ValueError, match='puts the arm in an obstacle'):
            answer.result()
    tips, links = _gaps(_asked(rig))
    assert min(tips.min(), links.min() - CLEAR.link_clearance_m) >= -0.001
    rig.loop.close()


# At ``CAMERA_DOWN`` the wrist camera is the lowest part of the arm. It reaches into ``UNDER_THE_CAMERA``, and each
# other part keeps more than its clearance from it.
CAMERA_DOWN = np.array([0.0, 1.45, 0.48, -0.95, -1.47, 1.67])
UNDER_THE_CAMERA = Box((0.05, -0.4, -0.3), (0.7, 0.4, 0.0175))
WRIST_CAMERA = (roboarm_cfg.YAM_WRIST_CAMERA, roboarm_cfg.YAM_WRIST_CAMERA_BRACKET)


@pytest.mark.parametrize('attachments', [(), WRIST_CAMERA])
def test_a_blocking_move_that_puts_only_the_wrist_camera_in_an_obstacle_is_refused_for_the_camera(
    world: pimm.World, attachments: tuple[Attachment, ...]
):
    rig = Rig(park_after_idle_s=60.0, obstacles=Obstacles((UNDER_THE_CAMERA,)), attachments=attachments)
    rig.ready()
    answer = _sync_caller(world, rig)(command.JointPosition(CAMERA_DOWN))
    _until_answered(rig, answer)
    if attachments:
        with pytest.raises(ValueError, match='puts the arm in an obstacle'):
            answer.result()
    else:
        assert answer.result() is MoveStatus.ARRIVED
    rig.loop.close()


def test_a_gripper_led_into_a_wall_stops_at_it_and_slides_along_it():
    rig = Rig(park_after_idle_s=60.0, obstacles=CLEAR)
    rig.ready()
    rotation = YamKinematics().fk(RAISED).rotation
    start, ahead = np.array([0.30, 0.0, 0.25]), np.array([0.30, -0.25, 0.25])
    along = ahead + np.array([0.15, 0.0, -0.05])
    asked = _stream_poses(
        rig,
        _line(YamKinematics().fk(RAISED).translation, start, rotation, 1.5)
        + _line(start, ahead, rotation, 1.5)
        + [geom.Transform3D(ahead, rotation)] * 100
        + _line(ahead, along, rotation, 1.5)
        + [geom.Transform3D(along, rotation)] * 100,
    )
    tips, links = _gaps(asked, boxes=(RIGHT_WALL,))
    assert tips.min() >= -0.001
    assert links.min() >= CLEAR.link_clearance_m - 0.001
    there = YamKinematics().fk(asked[-1]).translation
    assert there[0] > along[0] - 0.03, 'the gripper did not slide along the wall'
    rig.loop.close()


@pytest.mark.parametrize('late_s', [0.0, 0.017], ids=['on-time', 'late'])
def test_a_fast_move_toward_the_table_slows_with_its_gap(monkeypatch, late_s):
    rig = Rig(park_after_idle_s=60.0, obstacles=CLEAR)
    rig.ready()
    above, below = np.array([0.35, -0.10, 0.15]), np.array([0.35, -0.10, -0.10])
    start = YamKinematics().fk(RAISED).translation
    _stream_poses(rig, _line(start, above, _pointing_down(), 2.0) + [geom.Transform3D(above, _pointing_down())] * 100)
    sent_at, send = [], rig.vendor.command_joint_pos

    def timed_send(joint_pos: np.ndarray) -> None:
        sent_at.append(rig.clock.now())
        send(joint_pos)
        rig.clock.advance(late_s)  # a tick that takes long, as on a busy computer

    monkeypatch.setattr(rig.vendor, 'command_joint_pos', timed_send)
    asked = _stream_poses(rig, [geom.Transform3D(below, _pointing_down())] * 250)
    tips, _ = _gaps(asked)
    approach = -np.diff(tips) / np.minimum(np.diff(sent_at), STEP_S)  # a late step counts one tick
    allowed = CLEAR.approach_rate_per_s * np.maximum(tips[:-1], 0.0)
    # Linearized per tick, the approach keeps to its rate within a rounding of the step
    assert np.all(approach <= allowed + 0.02)
    far = tips[:-1] > 0.02
    assert np.max(approach[far] / allowed[far]) > 0.8, 'the approach is slower than its rate'
    assert tips.min() >= -0.001
    assert tips[-1] < 0.003, 'the fingertips stopped short of the table'
    rig.loop.close()


def test_a_turn_of_the_base_that_carries_the_fingertips_along_an_obstacle_does_not_curve_them_into_it():
    reach = np.array([0.0, 1.6, 1.3, -0.3, 0.0, np.pi / 2])
    kinematics = YamKinematics()
    frames = ref.clear_bodies(kinematics, reach)
    shapes = kinematics.clear_shapes
    points = np.concatenate([
        s.points @ r.T + o for s, r, o in zip(shapes, frames.rotations, frames.origins, strict=True)
    ])
    cover = np.concatenate([np.broadcast_to(s.cover_m, len(s.points)) for s in shapes])
    tip = np.concatenate([np.full(len(s.points), s.fingertip) for s in shapes])
    low = points[tip, 2].min()
    beside = (points[:, 2] < low + 0.004) & (points[:, 0] > points[tip, 0].min() - 0.06)
    face = (points[beside, 0] - cover[beside]).min()
    # A slab on the base side of the fingertips, along the path of the base turn: the turn curves the fingertips into it
    slab = Box((face - 0.01, -0.15, low - 0.03), (face, 0.15, low + 0.002))
    rig = Rig(park_after_idle_s=60.0, obstacles=Obstacles((slab,), link_clearance_m=0.0))
    rig.ready()
    start = rig.vendor._pos[:6].copy()
    _stream_joints(rig, [start + (reach - start) * (i + 1) / 300 for i in range(300)] + [reach] * 300)
    at = rig.vendor._pos[:6].copy()
    asked = _stream_joints(rig, [at + np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])] * 60)
    tips, _ = _gaps(np.vstack([at, asked]), boxes=(slab,))
    assert tips[0] < 0.001, 'the fingertips did not start at the slab'
    assert tips.min() >= -1e-6
    assert asked[-1][0] - at[0] > 0.45, 'the arm did not turn along the slab'
    rig.loop.close()


def test_an_idle_park_from_low_over_the_table_keeps_the_arm_clear_of_it_and_parks():
    rig = Rig(park_after_idle_s=1.0, obstacles=CLEAR)
    rig.ready()
    low = np.radians([53.0, 100.0, 25.0, -66.0, 46.0, 107.0])  # a park ramp from here goes 14 mm into the table
    _stream_joints(rig, [low] * 90)
    sent = len(rig.vendor.targets)
    rig.tick(12.0)
    tips, links = _gaps(_asked(rig)[sent:])
    assert tips.min() >= -0.001
    assert links.min() >= CLEAR.link_clearance_m - 0.001
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)
    rig.loop.close()


# A box at the elbow of the posture that the follow takes, and a target that the IK reaches over the shoulder
ELBOW_BLOCK = Box((-0.041, -0.271, 0.363), (0.039, -0.191, 0.443))
OVER_THE_SHOULDER = geom.Transform3D(
    np.array([-0.04, -0.573, 0.564]), geom.Rotation.from_quat(np.array([0.7311, 0.1951, -0.4257, 0.4962]))
)


def _toward_over_the_shoulder(fraction: float) -> list[geom.Transform3D]:
    """300 targets from the raised tool to ``fraction`` of the way to ``OVER_THE_SHOULDER``, in its rotation."""
    start = YamKinematics().fk(RAISED).translation
    end = start + (OVER_THE_SHOULDER.translation - start) * fraction
    return [geom.Transform3D(start + (end - start) * s, OVER_THE_SHOULDER.rotation) for s in np.linspace(0.01, 1, 300)]


def test_an_arm_that_an_obstacle_stops_turns_to_another_posture_that_reaches_the_target():
    rig = Rig(park_after_idle_s=60.0, obstacles=Obstacles((ELBOW_BLOCK,)))
    rig.ready()
    asked = _stream_poses(rig, _toward_over_the_shoulder(1.0) + [OVER_THE_SHOULDER] * 800)
    assert YamKinematics().miss(OVER_THE_SHOULDER, asked[-1])[0] < 0.002
    tips, links = _gaps(asked, boxes=(ELBOW_BLOCK,))
    assert min(tips.min(), links.min()) >= 0.0
    rig.loop.close()


def test_an_arm_whose_folded_turn_stalls_goes_back_to_the_posture_it_reached_from(caplog):
    raised = np.array([0.0, 0.0, 0.02])  # the block 20 mm higher stops the turn over the shoulder as it unfolds
    block = Box(tuple(np.array(ELBOW_BLOCK.lower) + raised), tuple(np.array(ELBOW_BLOCK.upper) + raised))
    rig = Rig(park_after_idle_s=60.0, obstacles=Obstacles((block,)))
    rig.ready()
    approach = _toward_over_the_shoulder(0.9)
    _stream_poses(rig, approach)
    # The arm follows on after the approach ends, as the acceleration cap lets it, until the turn starts
    held = 0
    while 'turning the joints' not in caplog.text:
        assert held < 2500, 'the arm did not turn'
        _stream_poses(rig, approach[-1:])
        held += 1
    reached_from = _asked(rig)[-2]  # the joints sent before the tick that started the turn
    asked = _stream_poses(rig, [approach[-1]] * (2500 - held))
    assert np.abs(asked[:, 0] - reached_from[0]).max() > 1.0, 'joint 1 did not turn'
    assert np.abs(asked[-1] - reached_from).max() < 0.2, 'the arm did not go back to the posture it reached from'
    before = YamKinematics().miss(approach[-1], reached_from)[0]
    # The follow toward this target out of reach moves the arm up to 15 mm from where it rests, now and then
    assert YamKinematics().miss(approach[-1], asked[-1])[0] <= before + 0.02
    rig.loop.close()


def test_obstacles_stay_in_the_world_frame_under_a_shifted_and_turned_base():
    base = geom.Transform3D(np.array([0.3, -0.305, 0.3125]), geom.Rotation.from_rotvec(np.array([0.0, 0.0, 0.5])))
    # A wall 0.25 m to the side of the feet in the world frame, which is 29° off the side of the turned base
    world_wall = Box((-1.0, -0.605, 0.0), (2.0, -0.555, 2.0))
    rig = Rig(park_after_idle_s=60.0, obstacles=Obstacles((world_wall,)), base_pose=base)
    rig.ready()
    start = base * YamKinematics().fk(RAISED)
    into = geom.Transform3D(np.array([0.55, -0.70, 0.55]), start.rotation)
    asked = _stream_poses(rig, _line(start.translation, into.translation, start.rotation, 2.0) + [into] * 200)
    tips, links = _gaps(asked, boxes=(world_wall,), base=base)
    assert min(tips.min(), links.min() - NO_OBSTACLES.link_clearance_m) >= -0.001
    assert min(tips[-1], links[-1] - NO_OBSTACLES.link_clearance_m) < 0.003, 'the arm stopped short of the wall'
    rig.loop.close()


def test_a_turn_that_an_obstacle_holds_just_short_of_its_goal_ends_without_a_fold(caplog):
    rig = Rig(park_after_idle_s=600.0, motion=_accel_limited(12.0), obstacles=Obstacles((TABLE,)))
    try:
        rig.ready()
        down = _pointing_down()

        # The tool pointing down, 0.35 m out, with the fingertips 0.5 mm above the table at the end of the turn
        def at(degrees: float) -> geom.Transform3D:
            turn = geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.radians(degrees)]))
            return geom.Transform3D(turn(np.array([0.35, 0.0, -0.0133])), turn * down)

        start = YamKinematics().fk(RAISED)
        poses = _line(start.translation, at(0.0).translation, down, 2.0) + [at(0.0)] * 300
        poses += [at(a) for a in np.linspace(0.0, -250.0, 500)] + [at(-250.0)] * 1500
        asked = _stream_poses(rig, poses)
        assert 'turning the joints' in caplog.text, 'the arm did not turn'
        turned = len(poses) - 1500 - 500  # the tick where the carry around the base starts
        assert asked[turned:, 2].max() < 2.3, 'the arm folded its elbow'
        pos, _ = YamKinematics().miss(poses[-1], asked[-1])
        assert pos < 0.002
    finally:
        rig.loop.close()


def test_a_blocking_move_that_a_wall_holds_back_arrives_after_it_catches_up(world):
    stream = roboarm_cfg.yam_stream.instantiate()
    base = geom.Transform3D(np.array([0.30, -0.305, 0.2935]))
    rig = Rig(
        park_after_idle_s=600.0, stream=stream, obstacles=roboarm_cfg.yambox_obstacles.instantiate(), base_pose=base
    )
    try:
        rig.ready()
        start = np.array([2.84, 0.11, 3.12, 0.28, -1.34, -0.01])
        # Joint 1 turns first with the arm folded, so the arm comes to the start clear of the walls
        folded = np.array([1.4, 2.4, 0.0, 0.0, 0.0])
        for q in (np.concatenate([[0.0], folded]), np.concatenate([[start[0]], folded]), start):
            _stream_joints(rig, [q] * 300)
        answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
        _until_answered(rig, answer, within_s=60.0)
        answer.result()
    finally:
        rig.loop.close()


def _mesh_faces_covered(
    vertices: np.ndarray, faces: np.ndarray, points: np.ndarray, radius: np.ndarray, spacing: float
) -> bool:
    """Return True if every point on every triangle lies inside at least one cover sphere.

    A sphere is convex, so any triangle whose three vertices all fall inside one sphere is covered without sampling.
    Only triangles that straddle multiple spheres are recursively subdivided at edge midpoints down to ``spacing``.
    """
    radius_sq = radius**2
    inside = cdist(vertices, points, 'sqeuclidean') <= radius_sq[None, :]
    if not np.all(inside.any(axis=1)):
        return False
    covered = (inside[faces[:, 0]] & inside[faces[:, 1]] & inside[faces[:, 2]]).any(axis=1)
    rem = faces[~covered]
    v0, v1, v2 = vertices[rem[:, 0]], vertices[rem[:, 1]], vertices[rem[:, 2]]
    in0, in1, in2 = inside[rem[:, 0]], inside[rem[:, 1]], inside[rem[:, 2]]
    spacing_sq = spacing**2
    while len(v0):
        edges_sq = np.maximum(
            np.maximum(np.sum((v1 - v0) ** 2, axis=1), np.sum((v2 - v0) ** 2, axis=1)), np.sum((v2 - v1) ** 2, axis=1)
        )
        big = edges_sq > spacing_sq
        if not np.any(big):
            break
        a, b, c = v0[big], v1[big], v2[big]
        ia, ib, ic = in0[big], in1[big], in2[big]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        in_mids = cdist(np.vstack([ab, bc, ca]), points, 'sqeuclidean') <= radius_sq[None, :]
        if not np.all(in_mids.any(axis=1)):
            return False
        k = len(a)
        iab, ibc, ica = in_mids[:k], in_mids[k : 2 * k], in_mids[2 * k :]
        na = np.vstack([a, ab, ca, ab])
        nb = np.vstack([ab, b, bc, bc])
        nc = np.vstack([ca, bc, c, ca])
        ina = np.vstack([ia, iab, ica, iab])
        inb = np.vstack([iab, ib, ibc, ibc])
        inc = np.vstack([ica, ibc, ic, ica])
        sub_cov = (ina & inb & inc).any(axis=1)
        v0, v1, v2 = na[~sub_cov], nb[~sub_cov], nc[~sub_cov]
        in0, in1, in2 = ina[~sub_cov], inb[~sub_cov], inc[~sub_cov]
    return True


@pytest.mark.parametrize('opening', np.linspace(0.0, 1.0, FINGER_OPENINGS))
def test_the_clearance_points_cover_every_mesh_face_of_the_arm_at_each_sampled_opening_of_the_fingers(opening):
    kinematics = YamKinematics()
    q = np.array([0.3, 1.2, 0.9, 0.4, -0.5, 0.7])
    frames = ref.clear_bodies(kinematics, q)
    model = mj.MjModel.from_xml_path(package_assets_path(YAM_MJCF_PATH))
    data = mj.MjData(model)
    for name in YAM_JOINT_NAMES:
        data.qpos[model.joint(name).qposadr.item()] = q[YAM_JOINT_NAMES.index(name)]
    for name in FINGER_JOINT_NAMES:
        low, high = model.joint(name).range
        data.qpos[model.joint(name).qposadr.item()] = low + opening * (high - low)
    mj.mj_kinematics(model, data)
    for i, name in enumerate(CLEAR_BODIES):
        if opening > 0.0 and name not in FINGERTIP_BODIES:
            continue  # Non-finger links do not move with finger opening; opening == 0.0 checks them once.
        body = model.body(name).id
        meshes = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body and model.geom_dataid[g] >= 0]
        shape = kinematics.clear_shapes[i]
        points = shape.points @ frames.rotations[i].T + frames.origins[i]
        # A face reaches past the cover of its points only between them, where an edge of an obstacle can meet it
        allowed = 0.0025 if name in FINGERTIP_BODIES else 0.0045
        radius = shape.cover_m + allowed
        checked_mesh = False
        for g in meshes:
            if model.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
                continue
            checked_mesh = True
            mesh = model.geom_dataid[g]
            vertices = (
                model.mesh_vert[model.mesh_vertadr[mesh] :][: model.mesh_vertnum[mesh]]
                @ data.geom_xmat[g].reshape(3, 3).T
                + data.geom_xpos[g]
            )
            faces = model.mesh_face[model.mesh_faceadr[mesh] :][: model.mesh_facenum[mesh]]
            assert _mesh_faces_covered(vertices, faces, points, radius, 0.004), (
                f'a mesh face of {name} is out of the cover of its points'
            )
        assert checked_mesh, f'no mesh geom found for {name}'


def test_the_sphere_of_each_body_never_passes_a_point_nearer_to_an_obstacle_or_moving_toward_it_faster():
    """The `Gaps` bounds of the numpy reference never pass a point: a bound over a point lets a step hit."""
    kinematics, rng = YamKinematics(), np.random.default_rng(0)
    boxes = (TABLE, Box((0.1, -1.0, -1.0), (0.2, 1.0, 1.0)), Box((-0.3, 0.05, -1.0), (-0.25, 0.1, 1.0)))
    scene = ref.Scene(kinematics, Obstacles(boxes), geom.Transform3D.identity)
    for trial in range(100):
        q = rng.uniform(kinematics.lower, kinematics.upper)
        measured = q + rng.normal(0, 0.1, 6) if trial % 2 else None
        gaps = ref.Gaps(scene, q, measured)
        bodies, obstacles = gaps.least.shape
        pairs = gaps.pairs(np.array([(b, k) for b in range(bodies) for k in range(obstacles)]))
        assert np.all(gaps.least[pairs.body, pairs.box] <= pairs.gap + 1e-9)
        for x in rng.normal(0, 0.02, (5, 6)):
            assert np.all(gaps.least_approach(x)[pairs.body, pairs.box] <= gaps.approach(pairs, x) + 1e-9)
        # The approach of each pair is the change of its gap in a small step, at the pose that gave the gap
        x = rng.normal(0, 1e-6, 6)
        moved = ref.Gaps(scene, q + x, None if measured is None else measured + x)
        error = np.abs(moved.gaps_of(pairs) - pairs.gap - gaps.approach(pairs, x)) / np.linalg.norm(x)
        assert np.quantile(error, 0.99) < 1e-4, 'the approach of a pair is not the change of its gap'


def test_no_point_of_the_sphere_of_a_body_is_farther_than_the_reach_from_a_joint_axis():
    """The keep-clear check bounds how far a step moves a point by ``REACH_M`` times the turn of the joints."""
    kinematics, rng = YamKinematics(), np.random.default_rng(0)
    scene = ref.Scene(kinematics, Obstacles(), geom.Transform3D.identity)
    model = mj.MjModel.from_xml_path(package_assets_path(YAM_MJCF_PATH))
    data = mj.MjData(model)
    joints = [model.joint(name).id for name in YAM_JOINT_NAMES]
    farthest = 0.0
    for q in rng.uniform(kinematics.lower, kinematics.upper, (500, 6)):
        frames = ref.clear_bodies(kinematics, q)
        data.qpos[[model.jnt_qposadr[j] for j in joints]] = q
        mj.mj_kinematics(model, data)
        for center, radius, rotation, origin in zip(
            scene.centers, scene.radii, frames.rotations, frames.origins, strict=True
        ):
            off = rotation @ center + origin - data.xanchor[joints]
            across = off - np.sum(off * data.xaxis[joints], axis=1)[:, None] * data.xaxis[joints]
            farthest = max(farthest, float(np.max(np.linalg.norm(across, axis=1))) + radius)
    assert farthest <= ref.REACH_M


def test_a_step_that_the_spheres_keep_clear_has_no_pair_for_the_point_check():
    kinematics, rng = YamKinematics(), np.random.default_rng(1)
    boxes = (Box((-1.0, -1.0, -0.3), (1.0, 1.0, -0.1)), Box((0.8, -1.0, -1.0), (0.9, 1.0, 1.0)))
    scene = ref.Scene(kinematics, Obstacles(boxes), geom.Transform3D.identity)
    rate, reach, kept = 0.02, ref.REACH_M, 0
    for _ in range(600):
        q = rng.uniform(kinematics.lower, kinematics.upper)
        measured, step = q + rng.normal(0, 0.02, 6), rng.normal(0, 10 ** rng.uniform(-6, -2), 6)
        gaps = ref.Gaps(scene, q, measured)
        least_approach = gaps.least_approach(step)
        assert np.all(least_approach >= -reach * np.sum(np.abs(step)))
        if ref.spheres_keep_clear(gaps.least, rate, step):
            kept += 1
            # No body comes near enough for the bound of a pair, or to curve into a clearance
            assert np.all(least_approach >= ref.Gaps.ROUNDING_M - rate * np.maximum(gaps.least, 0.0))
            assert np.all(gaps.least + least_approach >= 0.5 * reach * np.sum(np.abs(step)) ** 2)
    assert kept > 100


def test_the_pairs_bound_a_step_at_the_joints_read_where_the_joints_sent_are_nearer_beside_another_face():
    # rules-allow: implementation-bound-tests — in each Rig run tried, the bound of one pose kept the arm clear too
    kinematics = YamKinematics()
    measured = RAISED + np.array([0.0, 0.03, 0.0, 0.0, 0.0, 0.0])  # the arm sags, so a fingertip is lower
    body = len(kinematics.clear_shapes) - 1
    shape = kinematics.clear_shapes[body]
    cover = shape.cover_m[0]
    sent_at, read_at = (
        shape.points[0] @ frames.rotations[body].T + frames.origins[body]
        for frames in (ref.clear_bodies(kinematics, RAISED), ref.clear_bodies(kinematics, measured))
    )
    # A slab between the two poses of the point: 0.2 mm above the pose read, 0.1 mm below the pose sent
    slab = Box((-1.0, -1.0, read_at[2] + cover + 0.0002), (1.0, 1.0, sent_at[2] - cover - 0.0001))
    scene = ref.Scene(kinematics, Obstacles((slab,)), geom.Transform3D.identity)
    gaps = ref.Gaps(scene, RAISED, measured)
    pairs = gaps.pairs(np.array([(body, 0)]))
    of_point = pairs.point == pairs.point[0]
    step = np.array([0.0, -0.001, 0.0, 0.0, 0.0, 0.0])  # lifts the point 0.3 mm
    after = ref.Gaps(scene, RAISED + step, measured + step)
    assert after.gaps_of(pairs)[of_point].min() < 0, 'the step must lift the point read into the slab'
    assert np.min(pairs.gap[of_point] + gaps.approach(pairs, step)[of_point]) < 0, 'no pair bounds the pose read'


def test_a_park_with_obstacles_corrects_a_servo_gap_past_the_joint_limits():
    rig = Rig(obstacles=CLEAR)
    rig.raise_arm()
    rig.vendor.bias = np.array([0.0, 0.01, 0.025, 0.025, 0.0, 0.0])
    rig.finish()
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)


def test_a_blocking_move_held_back_by_the_table_catches_up_at_the_speed_of_its_ramp(world):
    rig = Rig(park_after_idle_s=600.0, obstacles=CLEAR)
    rig.ready()
    # The joint line between these two clear poses dips into the table
    there, back = (
        np.array([-2.508, 3.021, 2.479, -0.591, -0.675, 1.487]),
        np.array([-0.471, 0.567, 2.047, 1.542, 0.37, -1.807]),
    )
    _stream_joints(rig, [there] * 400)
    sent = len(rig.vendor.targets)
    answer = _sync_caller(world, rig)(command.JointPosition(back))
    _until_answered(rig, answer)
    asked = _asked(rig)[sent - 1 :]
    # At the speed of the ramp over the few ticks between two commands
    assert np.max(np.abs(np.diff(asked, axis=0))) < 0.01
    tips, links = _gaps(asked)
    assert min(tips.min(), links.min() - CLEAR.link_clearance_m) >= -0.001
    rig.loop.close()


def test_a_blocking_move_that_wakes_late_catches_up_a_few_ticks_not_the_whole_stall(world):
    rig = Rig(park_after_idle_s=600.0, obstacles=CLEAR)
    rig.ready()
    answer = _sync_caller(world, rig)(command.JointPosition(RAISED + [0.6, 0.0, 0.0, 0.0, 0.0, 0.0]))
    rig.tick(0.1)
    sent = len(rig.vendor.targets)
    rig.clock.advance(0.3)  # the loop stalls for thirty ticks in the middle of the move
    rig.tick()
    asked = _asked(rig)[sent - 1 :]
    # The ramp speed over 50 ms: a few ticks, so that the clearance check sees a short step
    assert np.max(np.abs(np.diff(asked, axis=0))) <= yam.MOVE_SETTLE.max_speed_rad_s * 0.05
    _until_answered(rig, answer)
    rig.loop.close()


def test_a_turn_that_a_wall_stops_folds_the_arm_and_reaches_the_target_behind_it(caplog):
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(12.0), obstacles=CLEAR)
    rig.ready()
    radius, height = 0.35, 0.15

    def at(degrees):
        turn = geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.radians(degrees)]))
        return geom.Transform3D(turn(np.array([radius, 0.0, height])), turn * YamKinematics().fk(RAISED).rotation)

    start = YamKinematics().fk(RAISED)
    poses = _line(start.translation, at(0.0).translation, at(0.0).rotation, 2.0)
    poses += [at(a) for a in np.linspace(0.0, -250.0, 500)] + [at(-250.0)] * 1200
    asked = _stream_poses(rig, poses)
    assert YamKinematics().miss(poses[-1], asked[-1])[0] < 0.01
    tips, links = _gaps(asked)
    assert min(tips.min(), links.min() - CLEAR.link_clearance_m) >= -0.001
    assert 'turning the joints' in caplog.text
    rig.loop.close()


def test_a_turn_that_an_obstacle_stops_near_its_goal_does_not_swing_back_to_fold(caplog):
    stream = roboarm_cfg.yam_stream.instantiate()
    base = geom.Transform3D(np.array([0.30, -0.305, 0.2935]))
    rig = Rig(
        park_after_idle_s=60.0, stream=stream, obstacles=roboarm_cfg.yambox_obstacles.instantiate(), base_pose=base
    )
    rig.ready()
    raised = YamKinematics().fk(RAISED).rotation

    def at(degrees):
        turn = geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.radians(degrees)]))
        return base * geom.Transform3D(turn(np.array([0.4, 0.0, 0.15])), turn * raised)

    start = base * YamKinematics().fk(RAISED)
    poses = _line(start.translation, at(0.0).translation, at(0.0).rotation, 2.0)
    poses += [at(a) for a in np.linspace(0.0, -250.0, 500)] + [at(-250.0)] * 60
    turning = len(poses)
    # The target moves on past where the station stops the turn
    poses += [at(a) for a in np.linspace(-250.0, -240.0, 200)] + [at(-240.0)] * 1500
    asked = _stream_poses(rig, poses)
    rig.loop.close()
    assert 'turning the joints' in caplog.text
    joint1 = asked[turning:, 0]
    assert np.max(np.maximum.accumulate(joint1) - joint1) < 0.5, 'joint 1 swung back around the base to fold'


def test_a_target_held_where_a_turn_stalls_straight_and_folded_turns_the_arm_again_only_at_a_new_orientation(caplog):
    # A box between the start and the goal of the turn, 0.11 m from the axis of joint 1, which stops the folded arm too
    pillar = Box((0.08, 0.08, -0.0635), (0.5, 0.5, 1.49))
    rig = Rig(park_after_idle_s=60.0, obstacles=dataclasses.replace(CLEAR, boxes=(TABLE, pillar)))
    rig.ready()
    raised = YamKinematics().fk(RAISED).rotation

    def at(degrees):
        turn = geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.radians(degrees)]))
        return geom.Transform3D(turn(np.array([0.35, 0.0, 0.15])), turn * raised)

    start = YamKinematics().fk(RAISED)
    poses = _line(start.translation, at(0.0).translation, at(0.0).rotation, 2.0)
    poses += [at(a) for a in np.linspace(0.0, -250.0, 500)] + [at(-250.0)] * 1000
    asked = _stream_poses(rig, poses)
    assert caplog.text.count('turning the joints') == 1, 'the arm turned again toward the target of a stalled turn'
    assert caplog.text.count('stalls at') == 1, 'the turn did not stall on its straight path and its folded path'
    # The same position at an orientation 8° away, past the miss of a followed pose, is a new target to turn to
    held, tilt = at(-250.0), geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.radians(8.0)]))
    asked = np.vstack([asked, _stream_poses(rig, [geom.Transform3D(held.translation, held.rotation * tilt)] * 1000)])
    rig.loop.close()
    assert caplog.text.count('turning the joints') == 2, 'the arm did not turn toward a new orientation of the target'
    tips, links = _gaps(asked, boxes=(TABLE, pillar))
    assert min(tips.min(), links.min() - CLEAR.link_clearance_m) >= -0.001


def test_a_cartesian_target_out_of_reach_ahead_takes_the_arm_toward_it_and_warns_once(rig, caplog):
    rig.ready()
    start = YamKinematics().fk(RAISED)
    far = np.array([1.0, 0.0, 0.30])  # the arm reaches about 0.75 m
    asked = _stream_poses(
        rig, _line(start.translation, far, start.rotation, 1.0) + [geom.Transform3D(far, start.rotation)] * 200
    )
    reached = YamKinematics().fk(asked[-1]).translation
    assert np.linalg.norm(far - reached) < np.linalg.norm(far - start.translation) - 0.2
    assert caplog.text.count('is out of reach; the arm reaches toward it') == 1
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE


def test_a_turn_the_wrist_cannot_reach_slides_the_wrist_to_its_limit_and_keeps_the_posture(rig, caplog):
    rig.ready()
    start = YamKinematics().fk(RAISED)
    down = geom.Rotation.from_rotvec(np.array([0.0, np.radians(120.0), 0.0])) * start.rotation  # past the wrist
    up = start.translation + np.array([0.0, 0.0, 0.10])
    rel = (start.rotation.inv * down).as_rotvec
    turning = [
        geom.Transform3D(up, start.rotation * geom.Rotation.from_rotvec(rel * s)) for s in np.linspace(0, 1, 300)
    ]
    asked = _stream_poses(rig, _line(start.translation, up, start.rotation, 1.5) + turning + [turning[-1]] * 100)
    kinematics = YamKinematics()
    at_limit = np.isclose(asked[-1], kinematics.lower, atol=1e-6) | np.isclose(asked[-1], kinematics.upper, atol=1e-6)
    assert at_limit.any()
    assert 'turning the joints' not in caplog.text


def test_an_arm_left_at_a_target_out_of_reach_comes_to_rest(rig):
    rig.ready()
    start = YamKinematics().fk(RAISED)
    far = geom.Transform3D(np.array([1.0, 0.0, 0.30]), start.rotation)  # the arm reaches about 0.75 m
    _stream_poses(rig, _line(start.translation, far.translation, start.rotation, 1.0) + [far] * 200)
    sent = len(rig.vendor.targets)
    _stream_poses(rig, [far] * 500)
    held = _asked(rig)[sent:]
    assert np.max(np.abs(held - held[0])) < np.radians(0.1)


@pytest.mark.parametrize('noise_m', [0.0003, 0.001])
def test_an_arm_at_a_noisy_target_out_of_reach_comes_to_rest(rig, noise_m):
    rig.ready()
    start = YamKinematics().fk(RAISED)
    far = np.array([1.0, 0.0, 0.30])  # the arm reaches about 0.75 m
    _stream_poses(
        rig, _line(start.translation, far, start.rotation, 1.0) + [geom.Transform3D(far, start.rotation)] * 200
    )
    rng = np.random.default_rng(0)
    noisy = [geom.Transform3D(far + rng.normal(0.0, noise_m, 3), start.rotation) for _ in range(500)]
    held = _stream_poses(rig, noisy)
    assert np.max(np.abs(held - held[0])) < np.radians(0.1), 'the noise of the target moved the arm'


# A stream sends a new pose every this many control ticks
STREAM_EVERY_TICKS = [1, 2, 3, 5]


@pytest.mark.parametrize('every', STREAM_EVERY_TICKS)
def test_a_slow_target_out_of_reach_takes_the_arm_along_with_few_stops_and_no_buzz(rig, every):
    rig.ready()
    start = YamKinematics().fk(RAISED)
    far = np.array([1.0, -0.15, 0.30])  # out of reach, moved along y at 100 mm/s
    _stream_poses(
        rig, _line(start.translation, far, start.rotation, 1.0) + [geom.Transform3D(far, start.rotation)] * 200
    )
    moving = [geom.Transform3D(far + np.array([0.0, 0.001 * k, 0.0]), start.rotation) for k in range(1, 301)]
    steps = np.diff(_stream_poses(rig, moving, every), axis=0)
    largest = np.max(np.abs(steps), axis=1)
    starts = int(np.sum((largest[1:] > 1e-9) & (largest[:-1] <= 1e-9)))
    # Refused steps that undo the last step stop the arm, so it moves in bursts. A buzz starts it on every other tick
    assert starts <= len(moving) // 20, f'the arm started from rest {starts} times'
    # At full stretch a step can undo the last one, so joint 3 turns back and forth at the speed cap
    assert np.sum(np.abs(steps[:, 2])) < np.radians(90), 'joint 3 went back and forth'


@pytest.mark.parametrize('every', STREAM_EVERY_TICKS)
def test_a_target_out_of_reach_that_turns_in_place_does_not_make_the_arm_buzz(rig, every):
    rig.ready()
    start = YamKinematics().fk(RAISED)
    far = np.array([1.0, -0.15, 0.30])  # out of reach
    _stream_poses(
        rig, _line(start.translation, far, start.rotation, 1.0) + [geom.Transform3D(far, start.rotation)] * 200
    )
    turning = [
        geom.Transform3D(far, start.rotation * geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.radians(0.2 * k)])))
        for k in range(1, 301)
    ]
    steps = np.diff(_stream_poses(rig, turning, every), axis=0)
    assert np.sum(np.abs(steps[:, 2])) < np.radians(90), 'joint 3 went back and forth'


def test_a_target_out_of_reach_led_aside_and_back_brings_the_arm_back_to_where_it_reached_it_first(rig):
    rig.ready()
    start = YamKinematics().fk(RAISED)
    far = np.array([1.0, -0.15, 0.30])  # out of reach
    reached = _stream_poses(
        rig, _line(start.translation, far, start.rotation, 1.0) + [geom.Transform3D(far, start.rotation)] * 200
    )
    first = YamKinematics().fk(reached[-1]).translation
    aside = [geom.Transform3D(far + np.array([0.0, 0.001 * k, 0.0]), start.rotation) for k in range(1, 301)]
    back = _stream_poses(rig, aside + aside[::-1] + [geom.Transform3D(far, start.rotation)] * 200)
    assert np.linalg.norm(YamKinematics().fk(back[-1]).translation - first) < 0.002, 'the arm rests off to one side'


def test_a_stream_commands_the_arm_each_tick_while_a_slow_computer_searches_the_postures(monkeypatch, caplog):
    rig = Rig(park_after_idle_s=60.0)
    rig.ready()
    start = YamKinematics().fk(RAISED)
    far = np.array([1.0, 0.0, 0.30])  # out of reach, so the arm searches its postures every `turn_after_s`
    poses = _line(start.translation, far, start.rotation, 1.0) + [geom.Transform3D(far, start.rotation)] * 200

    spent = []

    def slow(steps: Callable[..., Generator[int, None, Any]]) -> Callable[..., Generator[int, None, Any]]:
        """``steps``, with each unit of work it yields taking 0.7 ms of the clock of the rig."""

        def run(*args: Any, **kwargs: Any) -> Generator[int, None, Any]:
            work = steps(*args, **kwargs)
            while True:
                try:
                    units = next(work)
                except StopIteration as done:
                    return done.value
                rig.clock.advance(7e-4 * units)
                spent.append(units)
                yield units

        return run

    monkeypatch.setattr(YamKinematics, 'reach_steps', slow(YamKinematics.reach_steps))
    monkeypatch.setattr(YamKinematics, 'ik_steps', slow(YamKinematics.ik_steps))
    sent_at, send = [], rig.vendor.command_joint_pos

    def timed_send(joint_pos: np.ndarray) -> None:
        sent_at.append(rig.clock.now())
        send(joint_pos)

    monkeypatch.setattr(rig.vendor, 'command_joint_pos', timed_send)
    _stream_poses(rig, poses)
    assert 'is out of reach; the arm reaches toward it' in caplog.text, 'no search of the postures ended'
    assert 7e-4 * sum(spent) > 0.3, 'the computer was not slow'
    assert np.max(np.diff(sent_at)) < 1.5 / yam._CONTROL_HZ, 'a tick of the stream came late'
    rig.loop.close()


def _streamed_from(rig, joints: np.ndarray, pose: geom.Transform3D, seconds: float) -> np.ndarray:
    """Bring the arm to ``joints``, stream the still ``pose`` for ``seconds``, and return the joints asked for."""
    rig.ready()
    for _ in range(600):
        rig.commands.push(command.JointPosition(joints))
        rig.tick()
    np.testing.assert_allclose(_asked(rig)[-1], joints)
    return _stream_poses(rig, [pose] * int(seconds * yam._CONTROL_HZ))


def test_a_still_target_in_reach_is_reached_where_the_follow_steps_are_slow(rig):
    # Near the end of joints 2 and 5 the follow brings the tool little nearer for each radian it turns the joints
    seed = np.array([2.8329, 0.5538, 1.7387, 0.535, 0.8995, 0.1769])
    there = YamKinematics().fk(np.array([2.8808, 0.0, 1.4963, 1.0536, 1.5708, -0.737]))
    asked = _streamed_from(rig, seed, there, 10.0)
    pos, rot = YamKinematics().miss(there, asked[-1])
    assert pos < 0.001
    assert rot < np.radians(0.5)


def test_a_target_that_the_posture_nearly_reaches_keeps_the_posture_though_another_one_reaches_it(rig, caplog):
    seed = np.array([-2.137, 0.421, 1.028, -0.211, 1.177, -1.697])
    # 28 mm and 7° from the nearest pose of the posture of `seed`; the IK reaches it with joint 1 turned 194°
    near = geom.Transform3D(
        np.array([-0.1487, 0.0233, 0.5051]), geom.Rotation.from_quat(np.array([0.048, -0.6108, 0.3018, 0.7304]))
    )
    asked = _streamed_from(rig, seed, near, 3.0)
    assert 'turning the joints' not in caplog.text
    assert 'reached only in a posture that costs more to turn to' in caplog.text
    assert np.max(np.abs(asked - seed)) < np.radians(30)


def test_a_joint_command_during_a_turn_ends_the_turn(rig, caplog):
    rig.ready()
    poses = _around_the_base(np.linspace(0.0, -230.0, 800)) + [_around_the_base(np.array([-230.0]))[-1]] * 300
    for pose in poses:
        rig.commands.push(command.CartesianPosition(pose))
        rig.tick()
        if 'turning the joints' in caplog.text:
            break
    assert 'turning the joints' in caplog.text
    for _ in range(300):
        rig.commands.push(command.JointPosition(RAISED))
        rig.tick()
    here = YamKinematics().fk(RAISED)
    asked = _stream_poses(rig, [here] * 30)
    assert np.max(np.abs(asked - RAISED)) < 0.05, 'the arm went on toward the goal of the turn it left'


def test_a_joint_command_that_holds_the_joints_sent_during_a_turn_ends_the_turn(rig, caplog):
    rig.ready()
    poses = _around_the_base(np.linspace(0.0, -230.0, 800)) + [_around_the_base(np.array([-230.0]))[-1]] * 300
    for pose in poses:
        rig.commands.push(command.CartesianPosition(pose))
        rig.tick()
        if 'turning the joints' in caplog.text:
            break
    assert 'turning the joints' in caplog.text
    rig.tick()  # the turn moves the arm one step
    held = _asked(rig)[-1]
    for _ in range(5):
        rig.commands.push(command.JointPosition(held))
        rig.tick()
    asked = _stream_poses(rig, [YamKinematics().fk(held)] * 30)
    assert np.max(np.abs(asked - held)) < 0.05, 'the arm went on toward the goal of the turn it left'


def test_a_target_that_jumps_back_during_a_turn_stops_the_turn_at_once(rig, caplog):
    rig.ready()
    poses = _around_the_base(np.linspace(0.0, -230.0, 800)) + [_around_the_base(np.array([-230.0]))[-1]] * 300
    for pose in poses:
        rig.commands.push(command.CartesianPosition(pose))
        rig.tick()
        if 'turning the joints' in caplog.text:
            break
    assert 'turning the joints' in caplog.text
    _stream_poses(rig, [poses[-1]] * 10)
    back = _around_the_base(np.array([-140.0]))[-1]  # in the posture that the turn leaves
    asked = _stream_poses(rig, [back] * 200)
    assert np.sum(np.abs(np.diff(asked[:, 0]))) < np.radians(30), 'joint 1 went on with the turn'
    assert np.linalg.norm(YamKinematics().fk(asked[-1]).translation - back.translation) < 0.002


def test_a_target_that_goes_back_over_a_second_during_a_turn_does_not_carry_the_turn_on(rig, caplog):
    rig.ready()
    _stream_poses(rig, [_start_a_turn(rig, caplog)] * 10)
    at = _asked(rig)[-1][0]
    back = _around_the_base(np.linspace(-230.0, -140.0, 100))[-100:]  # into the posture that the turn leaves, over 1 s
    asked = _stream_poses(rig, back + [back[-1]] * 300)
    travel = np.sum(np.abs(np.diff(np.concatenate([[at], asked[:, 0]]))))
    assert travel < np.radians(150), f'joint 1 travelled {np.degrees(travel):.0f}°'
    assert np.linalg.norm(YamKinematics().fk(asked[-1]).translation - back[-1].translation) < 0.002


def test_a_search_of_the_goal_that_runs_over_ticks_of_a_turn_does_not_turn_the_arm_back(caplog):
    # Each search of the goal runs while the arm turns far, and the posture that the turn leaves costs little more
    stream = StreamTuning(search_steps_per_tick=FOLLOW_STEPS, travel_cost_m_per_rad=0.01, turn_speed_rad_s=np.pi)
    rig = Rig(stream=stream)
    try:
        rig.ready()
        target = _start_a_turn(rig, caplog, -185.0)
        kinematics = YamKinematics()
        left = kinematics.fk(kinematics.reach(target, _asked(rig)[-1], kinematics.lower, kinematics.upper))
        # 9 mm and 4° toward the nearest pose of the posture that the turn leaves: the turn keeps the target
        shift = left.translation - target.translation
        turn = (target.rotation.inv * left.rotation).as_rotvec
        moved = geom.Transform3D(
            target.translation + 0.009 * shift / np.linalg.norm(shift),
            target.rotation * geom.Rotation.from_rotvec(np.radians(4.0) * turn / np.linalg.norm(turn)),
        )
        asked = _stream_poses(rig, [moved] * 300)
        assert np.min(np.diff(asked[:, 0])) >= -1e-9, 'joint 1 turned back toward the posture that the turn left'
        assert asked[-1][0] > np.radians(120), 'joint 1 did not turn around the other way'
    finally:
        rig.loop.close()


def test_a_servo_stream_that_stops_brings_the_arm_to_rest_on_its_last_target_within_the_caps(monkeypatch):
    rig = Rig(park_after_idle_s=60.0, motion=CAPPED_MOTION)
    rig.servo_on.push(True)
    try:
        rig.ready()
        sent, send = [], rig.vendor.command_joint_pos

        def record(joint_pos: np.ndarray) -> None:
            sent.append((rig.clock.now(), np.array(joint_pos[:6])))
            send(joint_pos)

        monkeypatch.setattr(rig.vendor, 'command_joint_pos', record)
        start = YamKinematics().fk(RAISED)
        there = start.translation + np.array([0.0, 0.25, -0.10])
        _stream_poses(rig, _line(start.translation, there, start.rotation, 0.3))
        rig.tick(2.0)
        times, joints = np.array([t for t, _ in sent]), np.array([q for _, q in sent])
        assert np.max(np.abs(_speeds(times, joints))) <= MAX_JOINT_SPEED * (1 + 1e-6)
        assert np.max(np.abs(_accelerations(times, joints))) <= MAX_JOINT_ACCEL * (1 + 1e-6)
        still = joints[times >= times[-1] - 0.5]
        assert np.ptp(still, axis=0).max() < 1e-9, 'the arm moved on with no command'
        assert np.linalg.norm(YamKinematics().fk(joints[-1]).translation - there) < 0.002
    finally:
        rig.loop.close()


def _jerks(times: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """The change of the joint acceleration from one step to the next, per second of the later step."""
    return np.diff(_accelerations(times, joints), axis=0) / np.diff(times)[2:, None]


def test_servo_on_acts_from_the_next_stream_of_world_poses_and_a_stream_keeps_the_path_it_started_on():
    jerk = 100.0
    motion = dataclasses.replace(yam.DEFAULT_MOTION, jerk=np.full(len(YAM_JOINT_NAMES), jerk))
    rig = Rig(park_after_idle_s=60.0, motion=motion)
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        there = geom.Transform3D(start.translation + np.array([0.0, 0.25, -0.10]), start.rotation)

        def stream(ticks: int) -> tuple[np.ndarray, np.ndarray, list[bool]]:
            """Stream ``there`` for ``ticks`` ticks, and return the time and the joints of each command sent, and
            ``from_servo`` of each setpoint sent meanwhile."""
            sent = len(rig.setpoints.emitted)
            times, joints = _timed_stream(rig, [there] * ticks)
            flags = [setpoint.from_servo for _, setpoint in rig.setpoints.emitted[sent + 1 :]]
            assert len(flags) >= ticks - 1
            return times, joints, flags

        def stop() -> None:
            rig.commands.push(command.JointPosition(RAISED))
            rig.tick(1.0)
            assert not _last(rig.setpoints).from_servo

        *_, before = stream(20)
        rig.servo_on.push(True)
        *_, after = stream(180)
        assert not any(before + after), 'the stream keeps the follow it started on'
        stop()
        started_t, started_q, started = stream(20)
        rig.servo_on.push(False)
        ended_t, ended_q, ended = stream(180)
        assert all(started + ended), 'the next stream runs on the servo, and keeps it after servo_on goes off'
        times, joints = np.concatenate([started_t, ended_t]), np.concatenate([started_q, ended_q])
        assert np.max(np.abs(_jerks(times, joints))) <= jerk * (1 + 1e-6), 'the servo stream broke the jerk cap'
        assert np.linalg.norm(YamKinematics().fk(joints[-1]).translation - there.translation) < 0.002
        stop()
        *_, last = stream(20)
        assert not any(last), 'the next stream runs on the follow again'
    finally:
        rig.loop.close()


def test_a_turn_holds_once_the_stream_stops(caplog):
    rig = Rig(park_after_idle_s=60.0, motion=CAPPED_MOTION)  # no idle park in the 3 s
    try:
        rig.ready()
        _start_a_turn(rig, caplog)
        sent = len(rig.vendor.targets)
        rig.tick(3.0)
        held = _asked(rig)[sent:]
        # The turn holds `turn_after_s` after the last command, then brakes from the turn speed within the acceleration
        # cap
        brake_s = DEFAULT_STREAM.turn_speed_rad_s / MAX_JOINT_ACCEL
        still = int(np.ceil((DEFAULT_STREAM.turn_after_s + brake_s) * yam._CONTROL_HZ)) + 1
        assert np.ptp(held[still:], axis=0).max() < 1e-9, 'the turn went on with no command'
    finally:
        rig.loop.close()


# Out of reach: behind the base, and ahead
@pytest.mark.parametrize('there', [np.array([-0.12, -0.10, 0.55]), np.array([1.0, 0.0, 0.30])], ids=['behind', 'ahead'])
def test_a_followed_pose_holds_once_the_stream_stops(there):
    rig = Rig(park_after_idle_s=60.0, motion=CAPPED_MOTION)  # no idle park in the 3 s
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        # The target jumps out of reach, and the stream stops far ahead of the arm
        _stream_poses(rig, _line(start.translation, there, start.rotation, 0.05))
        sent = len(rig.vendor.targets)
        rig.tick(3.0)
        held = _asked(rig)[sent:]
        # The arm misses the target from the first command, so a search finds it out of reach about `turn_after_s` after
        # the last command. The follow then holds, and brakes from the speed cap within the acceleration cap
        brake_s = MAX_JOINT_SPEED / MAX_JOINT_ACCEL
        still = int(np.ceil((DEFAULT_STREAM.turn_after_s + brake_s) * yam._CONTROL_HZ)) + 1
        assert np.ptp(held[still:], axis=0).max() < 1e-9, 'the arm moved on toward the last target with no command'
    finally:
        rig.loop.close()


def test_a_turn_that_a_search_finds_after_the_stream_stops_holds(caplog, monkeypatch):
    # rules-allow: implementation-bound-tests — the search of the driver runs no slower than one step a tick
    ik_steps = YamKinematics.ik_steps

    def slow_ik_steps(self, *args, **kwargs):  # each step of the search takes two ticks: it ends after the dwell
        steps = ik_steps(self, *args, **kwargs)
        while True:
            try:
                spent = next(steps)
            except StopIteration as done:
                return done.value
            yield spent
            yield spent

    monkeypatch.setattr(YamKinematics, 'ik_steps', slow_ik_steps)
    rig = Rig(park_after_idle_s=60.0, stream=StreamTuning(search_steps_per_tick=FOLLOW_STEPS))  # no idle park
    try:
        rig.ready()
        for pose in _around_the_base(np.linspace(0.0, -230.0, 800)):
            rig.commands.push(command.CartesianPosition(pose))
            rig.tick()
        assert 'turning the joints' not in caplog.text, 'the turn started while the stream ran'
        for _ in range(3000):
            rig.tick()
            if 'turning the joints' in caplog.text:
                break
        else:
            raise AssertionError('no turn started')
        started = len(rig.vendor.targets) - 1  # the joints sent in the tick that started the turn
        rig.tick(1.0)
        assert np.ptp(_asked(rig)[started - 1 :], axis=0).max() < 1e-9, 'the turn moved with no command'
    finally:
        rig.loop.close()


def test_a_target_that_comes_back_from_past_the_end_of_joint_1_brings_the_arm_back_to_it(rig):
    rig.ready()
    out_and_back = np.concatenate([np.linspace(0.0, -200.0, 400), np.full(50, -200.0), np.linspace(-200.0, 0.0, 400)])
    poses = _around_the_base(out_and_back)
    asked = _stream_poses(rig, poses + [poses[-1]] * 300)
    assert np.linalg.norm(YamKinematics().fk(asked[-1]).translation - poses[-1].translation) < 0.002
    assert abs(asked[-1][0]) < np.radians(5), 'joint 1 did not come back'


def test_an_arm_far_from_the_world_origin_follows_a_streamed_pose_in_reach(caplog):
    base = geom.Transform3D(translation=np.array([25.0, -12.0, 0.0]))
    rig = Rig(park_after_idle_s=60.0, base_pose=base)
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        there = base * geom.Transform3D(start.translation + np.array([0.0, 0.05, 0.0]), start.rotation)
        asked = _stream_poses(rig, [there] * 100)
        assert 'not a finite 3D pose' not in caplog.text
        reached = base * YamKinematics().fk(asked[-1])
        assert np.linalg.norm(reached.translation - there.translation) < 0.001
    finally:
        rig.loop.close()


def test_a_streamed_pose_that_its_sender_changes_after_sending_does_not_move_the_arm(rig):
    rig.ready()
    start = YamKinematics().fk(RAISED)
    there = geom.Transform3D(start.translation + np.array([0.0, 0.05, 0.0]), start.rotation)
    rig.commands.push(command.CartesianPosition(there))
    rig.tick()
    there.translation[:] = [1e307, 0.0, 0.0]  # a pose the driver refuses, had it come in a command
    rig.tick(1.0)
    reached = YamKinematics().fk(_asked(rig)[-1]).translation
    assert np.linalg.norm(reached - (start.translation + np.array([0.0, 0.05, 0.0]))) < 0.001


def test_a_streamed_pose_too_far_to_take_is_refused_and_the_arm_keeps_following(rig, caplog):
    rig.ready()
    start = YamKinematics().fk(RAISED)
    rig.commands.push(command.CartesianPosition(geom.Transform3D(np.array([1e307, 0.0, 0.0]), start.rotation)))
    rig.tick(0.1)
    assert 'is not a finite 3D pose' in caplog.text
    there = geom.Transform3D(start.translation + np.array([0.0, 0.05, 0.0]), start.rotation)
    asked = _stream_poses(rig, [there] * 100)
    assert np.linalg.norm(YamKinematics().fk(asked[-1]).translation - there.translation) < 0.001


def test_a_blocking_move_out_of_reach_is_refused_with_its_miss_and_the_arm_stays(world, rig):
    rig.rest()
    start = YamKinematics().fk(RAISED)
    far = geom.Transform3D(np.array([1.0, 0.0, 0.30]), start.rotation)
    answer = _sync_caller(world, rig)(command.CartesianPosition(far))
    _until_answered(rig, answer)
    with pytest.raises(ValueError, match='has no IK answer; the nearest pose of this posture is [0-9]+ mm'):
        answer.result()
    np.testing.assert_allclose(rig.vendor._pos[:6], PARK, atol=0.005)


def test_a_blocking_move_from_park_reaches_a_pose_that_the_ik_from_park_alone_misses(world, rig):
    rig.rest()
    there = YamKinematics().fk(np.array([1.17, 2.614, 0.458, -1.562, -0.788, -0.029]))
    answer = _sync_caller(world, rig)(command.CartesianPosition(there))
    _until_answered(rig, answer)
    answer.result()
    reached = YamKinematics().fk(rig.vendor._pos[:6])
    assert np.linalg.norm(reached.translation - there.translation) < 0.002
    assert (reached.rotation.inv * there.rotation).angle < 0.02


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
    assert answer.result() is MoveStatus.BOUNDED
    assert np.max(_asked(rig)[sent:, JOINT3]) <= I2RT_YAM_LIMITS[JOINT3, 1] - yam._Arm._CHAIN_LIMIT_MARGIN_RAD + 1e-12


def test_a_blocking_move_past_the_joint_range_answers_once_the_arm_rests_at_the_limit(world, rig):
    rig.raise_arm()
    folded = RAISED.copy()
    folded[JOINT3] = 3.6
    limit = I2RT_YAM_RANGES[JOINT3, 1]
    answer = _sync_caller(world, rig)(command.JointPosition(folded))
    at_limit = None  # when the joint first rests within tolerance of the limit
    deadline = rig.clock.now() + 60.0
    while not answer.done():
        assert rig.clock.now() < deadline, 'the move was never answered'
        rig.tick()
        if at_limit is None and abs(rig.vendor._pos[JOINT3] - limit) < yam.MOVE_SETTLE.tolerance_rad:
            at_limit = rig.clock.now()
    assert answer.result() is MoveStatus.BOUNDED
    assert at_limit is not None and rig.clock.now() - at_limit <= yam.MOVE_SETTLE.settle_timeout_s
    assert _asked(rig)[-1][JOINT3] == pytest.approx(limit)
    assert rig.states.emitted[-1][1].status == RobotStatus.AVAILABLE


JOINT1_LIMIT = 1.9
TURNED_IN = RAISED + np.array([2.4, 0.0, 0.0, 0.0, 0.0, 0.0])  # joint 1 past the limit, inside the range of the chain


@pytest.fixture
def limited() -> Generator[Rig, None, None]:
    """A rig whose joint 1 stops at ``JOINT1_LIMIT`` to one side and at the range of the chain to the other."""
    rig = Rig(park_after_idle_s=60.0, joint1_range=(-3.0, JOINT1_LIMIT))
    yield rig
    rig.loop.close()


@pytest.mark.parametrize('servo_on', [False, True], ids=['stream', 'servo'])
def test_a_streamed_target_past_the_joint1_range_stops_joint_1_at_its_limit(limited: Rig, servo_on: bool):
    limited.servo_on.push(servo_on)
    limited.raise_arm()
    sent = len(limited.vendor.targets)
    past = TURNED_IN + np.array([0.0, 0.0, 0.0, 0.3, 0.0, 0.0])
    limited.commands.push(command.JointPosition(past))
    limited.tick(6.0)

    asked = _asked(limited)[sent:]
    assert np.max(asked[:, 0]) <= JOINT1_LIMIT + 1e-9
    np.testing.assert_allclose(asked[-1], [JOINT1_LIMIT, *past[1:]], atol=1e-3)


def test_joint_1_reaches_the_range_of_the_chain_on_the_side_that_a_joint1_range_leaves_wide(limited: Rig):
    limited.raise_arm()
    limited.commands.push(command.JointPosition(RAISED - np.array([3.0, 0.0, 0.0, 0.0, 0.0, 0.0])))
    limited.tick(6.0)
    assert _asked(limited)[-1][0] == pytest.approx(I2RT_YAM_RANGES[0, 0])


def test_a_blocking_move_past_the_joint1_range_ends_bounded_at_the_limit(world: pimm.World, limited: Rig):
    limited.raise_arm()
    answer = _sync_caller(world, limited)(command.JointPosition(TURNED_IN))
    _until_answered(limited, answer)

    assert answer.result() is MoveStatus.BOUNDED
    assert _asked(limited)[-1][0] == pytest.approx(JOINT1_LIMIT)


@pytest.mark.parametrize('servo_on', [False, True], ids=['stream', 'servo'])
def test_an_arm_past_its_joint1_range_comes_back_with_no_jump(world: pimm.World, limited: Rig, servo_on: bool):
    limited.servo_on.push(servo_on)
    limited.vendor._pos[:6] = TURNED_IN
    limited.ready()
    limited.tick(1.0)
    np.testing.assert_allclose(_asked(limited)[-1], TURNED_IN, atol=0.005)  # the open holds it where it lies

    _until_answered(limited, _readier(world, limited)(None))

    asked = _asked(limited)[:, 0]
    assert np.max(np.abs(np.diff(asked))) <= MAX_JOINT_SPEED / yam._CONTROL_HZ * 1.05
    assert np.max(asked) <= TURNED_IN[0] + 0.005
    np.testing.assert_allclose(limited.vendor._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)


@pytest.mark.parametrize(
    'limits', [(0.1, 2.0), (-2.0, -0.1), (0.0, 2.0), (-2.0, 0.0), (2.0, -2.0), (float('nan'), 1.0)]
)
def test_a_joint1_range_that_leaves_out_the_start_or_the_parking_pose_is_rejected(limits: tuple[float, float]):
    with pytest.raises(ValueError, match='joint1_range'):
        yam.Robot(joint1_range=limits)


def test_the_arm_meta_carries_the_joint1_range_only_where_it_is_set(rig: Rig, limited: Rig):
    rig.ready()
    limited.ready()
    assert roboarm_keys.JOINT1_RANGE not in _last(rig.arm_metas)
    assert _last(limited.arm_metas)[roboarm_keys.JOINT1_RANGE] == [-3.0, JOINT1_LIMIT]


@pytest.mark.parametrize('bad', [np.inf, -np.inf, np.nan])
def test_a_blocking_move_to_a_joint_target_that_is_not_finite_is_refused_and_moves_nothing(world, rig, bad):
    rig.raise_arm()
    target = RAISED.copy()
    target[JOINT3] = bad
    sent = len(rig.vendor.targets)
    answer = _sync_caller(world, rig)(command.JointPosition(target))
    _until_answered(rig, answer)
    with pytest.raises(ValueError, match='not a finite position'):
        answer.result()
    np.testing.assert_allclose(_asked(rig)[sent:], np.tile(RAISED, (len(rig.vendor.targets) - sent, 1)), atol=0.005)


def test_a_blocking_move_inside_the_joint_range_answers_arrived(world, rig):
    rig.raise_arm()
    folded = RAISED.copy()
    folded[JOINT3] = 3.0
    answer = _sync_caller(world, rig)(command.JointPosition(folded))
    _until_answered(rig, answer)
    assert answer.result() is MoveStatus.ARRIVED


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


# Reaching forward and down. At this joint-3 angle, links 2 and 3 are on one line (MJCF joint-4 offset 0.245, 0.06).
STRETCHED = np.array([0.0, 2.9, np.pi - np.arctan2(0.06, 0.245), -0.6, 0.0, 0.0])


def past_full_stretch(kinematics, distance_m: float) -> geom.Transform3D:
    """The pose at ``STRETCHED``, ``distance_m`` farther from the arm base."""
    pose = kinematics.fk(STRETCHED)
    away = pose.translation / np.linalg.norm(pose.translation)
    return geom.Transform3D(pose.translation + distance_m * away, pose.rotation)


def test_the_posture_search_reaches_over_the_shoulder_only_once_an_answer_in_front_is_refused():
    kinematics = YamKinematics()
    lower, upper = kinematics.lower, kinematics.upper
    # Only a reach over the shoulder takes this target: with no answer refused, the search does not turn there
    behind_only = kinematics.fk(np.array([-1.63, 0.66, 1.9, -1.33, -1.51, 1.39]))
    assert run_to_end(kinematics.ik_steps(behind_only, RAISED, lower, upper)) is None
    # The arm takes this target in front and over the shoulder: an obstacle that refuses the front sends it over
    both = kinematics.fk(np.array([-2.42, 0.68, 2.12, 0.17, -1.07, 1.89]))
    azimuth = np.arctan2(both.translation[1], both.translation[0])

    def in_front(q: np.ndarray) -> bool:
        return abs((q[0] - azimuth + np.pi) % (2 * np.pi) - np.pi) < np.pi / 2

    front = run_to_end(kinematics.ik_steps(both, RAISED, lower, upper))
    assert front is not None and in_front(front)
    over = run_to_end(kinematics.ik_steps(both, RAISED, lower, upper, accept=lambda q: not in_front(q)))
    assert over is not None and not in_front(over)


def test_ik_accepts_a_target_past_full_stretch_inside_the_tolerance_from_every_nearly_equal_start():
    kinematics = YamKinematics()
    target = past_full_stretch(kinematics, 0.8 * IK_POS_TOL)
    for k in range(20):
        assert kinematics.ik(target, STRETCHED + k * 1e-12, kinematics.lower, kinematics.upper) is not None


def test_ik_refuses_a_target_farther_past_full_stretch_than_the_tolerance():
    kinematics = YamKinematics()
    target = past_full_stretch(kinematics, 5 * IK_POS_TOL)
    assert kinematics.ik(target, STRETCHED, kinematics.lower, kinematics.upper) is None


def test_ik_clips_an_answer_just_below_the_range_of_a_joint_to_its_lower_limit():
    kinematics = YamKinematics()
    asked = RAISED.copy()
    asked[3] = kinematics.lower[3] - 0.002
    held = asked.copy()
    held[3] = kinematics.lower[3]
    # The solver starts at ``asked`` and stays there, so the answer is ``asked`` brought into the range
    solution = kinematics.ik(kinematics.fk(asked), asked, kinematics.lower, kinematics.upper)
    assert solution is not None
    np.testing.assert_allclose(solution, held)


def test_ik_turns_an_answer_a_full_turn_below_the_range_of_a_joint_back_into_it():
    kinematics = YamKinematics()
    inside = RAISED.copy()
    inside[0] = 2.98  # a full turn below is past joint 1's lower limit, and the turn fits its range
    a_turn_below = inside.copy()
    a_turn_below[0] -= 2 * np.pi
    solution = kinematics.ik(kinematics.fk(inside), a_turn_below, kinematics.lower, kinematics.upper)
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


def _failed_holds(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, seconds: float
) -> list[logging.LogRecord]:
    """The records of the failed holds of a blocked shutdown whose chain read fails on each tick for ``seconds``."""

    def fail_read():
        raise OSError('CAN read failed')

    monkeypatch.setattr(rig.vendor, 'get_observations', fail_read)
    rig.tick(seconds)
    return [record for record in caplog.records if record.getMessage().startswith('Could not hold the arm')]


def test_a_hold_that_fails_on_each_tick_logs_its_traceback_once(
    blocked_shutdown_rig: Rig, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    records = _failed_holds(blocked_shutdown_rig, monkeypatch, caplog, 1.0)
    assert [bool(record.exc_info) for record in records] == [True]
    assert not blocked_shutdown_rig.vendor.closed
    assert not blocked_shutdown_rig.vendor.released_at


def test_a_hold_that_keeps_failing_logs_one_line_with_its_count_each_period(
    blocked_shutdown_rig: Rig, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    period = yam._Arm._LOG_EVERY_S
    records = _failed_holds(blocked_shutdown_rig, monkeypatch, caplog, 2.5 * period)
    lines = [record.getMessage() for record in records if not record.exc_info]
    assert len(lines) == 2
    assert all('CAN read failed' in line and '\n' not in line for line in lines)
    counts = [int(match[1]) for line in lines if (match := re.search(r'(\d+) holds failed', line))]
    assert len(counts) == 2
    assert counts[1] - counts[0] == pytest.approx(period * yam._CONTROL_HZ, abs=1)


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
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](parking_rig.driver)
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
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](rig.driver)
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
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](parking_rig.driver)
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
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](parking_rig.driver)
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


def _start_a_servo_stream(rig: Rig) -> None:
    rig.servo_on.push(True)
    rig.commands.push(command.CartesianPosition(YamKinematics().fk(RAISED)))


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
    _start_a_servo_stream(rig)
    rig.tick(0.1)
    rig.finish()
    assert watch.seen == {site.value for site in Site} | TEARDOWN_CALLS


CHAIN_SITES = [Site.CHAIN_READ, Site.CHAIN_COMMAND]
ONCE_PER_CHAIN_SITES = [Site.INFO_READ]  # read once, as the chain opens
# These go out as the run starts, and again only when their value changes
ON_CHANGE_SITES = [Site.META_EMIT, Site.ARM_META_EMIT]
# Called as the servo steps with a share above 0
SERVO_SHARE_SITES = [Site.SENT_SPEED_SHARE_EMIT, Site.SERVO_SPEED_SHARE_READ]


@pytest.mark.parametrize('site', [site for site in Site if site not in CHAIN_SITES + ONCE_PER_CHAIN_SITES])
def test_a_fault_at_a_site_off_the_chain_parks_releases_and_is_raised_again(site):
    watch = Watch(site)
    rig = Rig(watch=watch)
    if site in SERVO_SHARE_SITES:
        _connect_motors(rig)
        rig.servo_speed_share.push(1.0)
    if site not in ON_CHANGE_SITES:
        rig.raise_arm()
    if site in SERVO_SHARE_SITES:
        _start_a_servo_stream(rig)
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


def _assert_chain_stop_on_the_state_and_the_grip(rig: Rig) -> None:
    for emitter in (rig.states, rig.grips):
        error = _last(emitter)
        assert isinstance(error, DeviceFault) and error.kind is FaultKind.E_STOP
        assert str(error).startswith('The YAM arm stopped: the motors stopped answering')
        assert 'e-stop' not in str(error)  # a YAM arm has none


def test_a_chain_stop_stays_on_the_state_and_the_grip_until_a_ready_call_opens_the_chain_again(world, rig, monkeypatch):
    monkeypatch.setattr(yam.chain_log, 'read_link', lambda channel: None)
    rig.raise_arm()
    rig.vendor.stop_loop()
    rig.tick(1)
    _assert_chain_stop_on_the_state_and_the_grip(rig)
    emitted = len(rig.states.emitted), len(rig.grips.emitted)

    rig.tick(30)

    # The kind of the stop comes once, 3 s after it: a link that does not read gives UNEXPLAINED
    assert (len(rig.states.emitted), len(rig.grips.emitted)) == (emitted[0] + 1, emitted[1] + 1)
    _assert_chain_stop_on_the_state_and_the_grip(rig)
    assert 'Its CAN link tells no cause' in str(_last(rig.states))
    reopened = FakeYam()
    rig.driver._connect = lambda channel, sim, compensation: reopened
    ready = _readier(world, rig)
    opened = ready(None)
    _until_answered(rig, opened)
    with pytest.raises(DeviceFault, match='fell when its chain was lost'):
        opened.result()
    for emitter in (rig.states, rig.grips):
        assert not isinstance(_last(emitter), pimm.SignalError)
    answer = ready(None)
    _until_answered(rig, answer)
    assert answer.result() is None
    np.testing.assert_allclose(reopened._pos[:6], RAISED, atol=0.005)


def test_a_move_after_the_motors_stop_answering_is_answered_with_an_e_stop_fault(world, rig):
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


_RESUMES = 'a ready call reads the motors again after 60 s, and opens the arm once each motor reads below 60 C'
_REACH = np.array([0.3, 1.0, 1.2, 0.0, 0.2, 0.0])


def _assert_cools(rig: Rig, reason: str) -> None:
    """Assert that the state and the grip carry the heat fault with ``reason``."""
    for emitter in (rig.states, rig.grips):
        error = _last(emitter)
        assert isinstance(error, DeviceFault) and error.kind is FaultKind.OVERHEAT
        assert str(error) == f'The YAM arm parks and powers off to cool: {reason}; {_RESUMES}'


def test_the_state_gives_the_temperature_of_each_motor(rig):
    rig.vendor.temp_mos[:] = np.arange(30.0, 37.0)
    rig.vendor.temp_rotor[:] = np.arange(40.0, 47.0)
    rig.ready()

    temperatures = _last(rig.states).motor_temperatures
    np.testing.assert_array_equal(temperatures.mos, np.arange(30.0, 37.0))
    np.testing.assert_array_equal(temperatures.rotor, np.arange(40.0, 47.0))
    entries = Serializers.robot_state(_last(rig.states))
    np.testing.assert_array_equal(entries[keys.MOTOR_TEMP_MOS_SUFFIX], np.arange(30.0, 37.0))
    np.testing.assert_array_equal(entries[keys.MOTOR_TEMP_ROTOR_SUFFIX], np.arange(40.0, 47.0))


def test_the_state_of_a_chain_that_reads_no_temperatures_gives_none():
    rig = Rig(driver=yam.Robot(connect=lambda channel, sim, compensation: yam._FakeYam()))
    rig.ready()

    assert _last(rig.states).motor_temperatures is None
    assert keys.MOTOR_TEMP_MOS_SUFFIX not in Serializers.robot_state(_last(rig.states))
    rig.loop.close()


def test_the_state_gives_the_torque_of_the_gripper_motor_and_the_record_carries_it(rig: Rig):
    rig.ready()
    rig.vendor.gripper_eff = -0.86
    rig.tick(0.05)

    assert _last(rig.states).gripper_effort == pytest.approx(-0.86)
    assert Serializers.robot_state(_last(rig.states))[keys.GRIPPER_EFFORT_SUFFIX] == pytest.approx(-0.86)


def test_the_state_of_a_chain_that_reads_no_gripper_torque_gives_none():
    rig = Rig(driver=yam.Robot(connect=lambda channel, sim, compensation: yam._FakeYam()))
    rig.ready()

    assert _last(rig.states).gripper_effort is None
    assert keys.GRIPPER_EFFORT_SUFFIX not in Serializers.robot_state(_last(rig.states))
    rig.loop.close()


def test_motors_just_below_their_stop_levels_keep_the_arm_taking_commands(rig):
    rig.raise_arm()
    rig.vendor.temp_rotor[:] = 84.0
    rig.vendor.temp_mos[:] = 109.0
    rig.commands.push(command.JointPosition(_REACH))
    rig.tick(1)

    np.testing.assert_allclose(rig.vendor._pos[:6], _REACH, atol=0.005)
    assert not rig.vendor.closed
    assert not any(isinstance(state, pimm.SignalError) for _, state in rig.states.emitted)


@pytest.mark.parametrize(
    ('rotor', 'mos', 'reading'),
    [
        (85.0, 40.0, 'rotor 85 C, at or above its stop level 85 C'),
        (40.0, 110.0, 'MOS 110 C, at or above its stop level 110 C'),
    ],
    ids=['rotor', 'mos'],
)
def test_a_motor_at_its_stop_level_ends_the_commands_and_parks_and_powers_off_the_arm(rig, motors, rotor, mos, reading):
    opened, _ = motors
    rig.raise_arm()
    rig.vendor.temp_rotor[2], rig.vendor.temp_mos[2] = rotor, mos
    rig.tick(10)

    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed
    assert [interface.off for interface in opened] == [[1, 2, 3, 4, 5, 6, 7]]
    _assert_cools(rig, f'the joint3 motor reads {reading}')
    sent = len(rig.vendor.targets)
    rig.commands.push(command.JointPosition(_REACH))
    rig.tick(1)
    assert len(rig.vendor.targets) == sent


def test_a_blocking_move_whose_motor_reaches_its_stop_level_is_answered_with_the_heat_fault(world, rig):
    rig.raise_arm()
    answer = _sync_caller(world, rig)(command.JointPosition(_REACH))
    rig.tick(0.5)
    rig.vendor.temp_rotor[0] = 95.0
    _until_answered(rig, answer)

    with pytest.raises(
        DeviceFault, match='the joint1 motor reads rotor 95 C, at or above its stop level 85 C'
    ) as fault:
        answer.result()
    assert fault.value.kind is FaultKind.OVERHEAT
    rig.tick(10)
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)


def test_an_arm_does_not_open_while_a_motor_reads_the_resume_level_and_opens_once_its_motors_cool(world, rig):
    rig.vendor.temp_rotor[2] = 60.0
    rig.tick(10)

    assert rig.vendor.closed
    assert all(np.max(np.abs(target[:6] - PARK)) < 0.1 for target in rig.vendor.targets), 'the arm left its park'
    _assert_cools(rig, 'the joint3 motor reads rotor 60 C, at or above the resume level 60 C')

    still_hot = FakeYam()
    still_hot.temp_mos[0] = 75.0
    rig.driver._connect = lambda channel, sim, compensation: still_hot
    ready = _readier(world, rig)
    refused = ready(None)
    _until_answered(rig, refused, within_s=70.0)
    with pytest.raises(DeviceFault, match='the joint1 motor reads MOS 75 C, at or above the resume level 60 C'):
        refused.result()
    rig.tick(10)
    assert still_hot.closed

    cooled = FakeYam()
    cooled.temp_rotor[:] = cooled.temp_mos[:] = 59.0
    rig.driver._connect = lambda channel, sim, compensation: cooled
    opened = ready(None)
    _until_answered(rig, opened, within_s=70.0)
    rig.ready()
    assert opened.result() is None
    np.testing.assert_allclose(cooled._pos[:6], RAISED, atol=0.005)


def _refuse_hot(rig: Rig) -> list[float]:
    """Refuse the open of a chain with a hot motor and run past its park. Return the times at which the driver opens
    the next chain, a cool one, from then on."""
    rig.vendor.temp_rotor[2] = 60.0
    rig.tick(10)
    assert rig.vendor.closed
    opens: list[float] = []
    cooled = FakeYam()
    cooled.temp_rotor[:] = cooled.temp_mos[:] = 50.0

    def connect(channel, sim, compensation):
        opens.append(rig.clock.now())
        return cooled

    rig.driver._connect = connect
    return opens


@pytest.mark.parametrize('call', ['ready', 'recover'])
def test_a_call_after_an_overheat_waits_with_the_chain_closed_and_then_reads_the_motors(world, rig, caplog, call):
    caplog.set_level(logging.INFO, logger=yam.__name__)
    opens = _refuse_hot(rig)
    answer = (_readier(world, rig) if call == 'ready' else _recoverer(world, rig))(None)
    rig.tick(49)

    assert not answer.done()
    assert opens == []
    assert caplog.text.count('waits') == 1
    _until_answered(rig, answer, within_s=20.0)
    assert opens and opens[0] >= 60.0
    assert answer.result() is (None if call == 'ready' else RecoveryOutcome.CLEARED)
    assert not [record for record in caplog.records if record.exc_info], 'an overheat logged a traceback'


def test_a_call_that_waits_for_hot_motors_to_cool_gets_the_heat_fault_when_the_world_stops(world, rig):
    opens = _refuse_hot(rig)
    answer = _readier(world, rig)(None)
    rig.tick(5)
    rig.finish()

    with pytest.raises(DeviceFault, match='at or above the resume level 60 C') as fault:
        answer.result()
    assert fault.value.kind is FaultKind.OVERHEAT
    assert opens == []


@pytest.mark.parametrize('call', ['ready', 'recover'])
def test_a_ready_or_recover_call_on_an_open_arm_with_a_motor_at_the_resume_level_parks_and_powers_off_the_arm(
    world, rig, call
):
    rig.raise_arm()
    rig.vendor.temp_rotor[4] = 61.0
    caller = _readier(world, rig) if call == 'ready' else _recoverer(world, rig)
    answer = caller(None)
    _until_answered(rig, answer)

    with pytest.raises(
        DeviceFault, match='the joint5 motor reads rotor 61 C, at or above the resume level 60 C'
    ) as fault:
        answer.result()
    assert fault.value.kind is FaultKind.OVERHEAT
    rig.tick(10)
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed
    _assert_cools(rig, 'the joint5 motor reads rotor 61 C, at or above the resume level 60 C')


def test_a_ready_call_on_an_open_arm_whose_motors_read_below_the_resume_level_is_answered_at_once(world, rig):
    rig.raise_arm()
    rig.vendor.temp_rotor[:] = rig.vendor.temp_mos[:] = 59.0
    answer = _readier(world, rig)(None)
    rig.tick()

    assert answer.result() is None
    assert not rig.vendor.closed


def _power_off_a_raised_arm(rig: Rig) -> tuple[FakeYam, list[float]]:
    """Raise the arm with its idle park off, turn its power_off on and run past the park. Return the chain that the
    next open gets, and the times at which the driver opens it."""
    rig.idle_park_on.push(False)
    rig.raise_arm()
    rig.power_off.push(True)
    rig.tick(10)
    reopened, opens = FakeYam(), []

    def connect(channel, sim, compensation):
        opens.append(rig.clock.now())
        return reopened

    rig.driver._connect = connect
    return reopened, opens


def test_power_off_parks_the_arm_releases_its_torque_and_powers_off_its_motors(rig, motors):
    opened, _ = motors
    _power_off_a_raised_arm(rig)

    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed
    assert [interface.off for interface in opened] == [[1, 2, 3, 4, 5, 6, 7]]
    assert _last(rig.states).status == RobotStatus.AVAILABLE
    assert not any(isinstance(state, pimm.SignalError) for _, state in rig.states.emitted)


def test_power_off_during_the_travel_to_the_start_pose_turns_the_arm_back_to_park_and_powers_it_off(rig: Rig):
    rig.tick(0.2)  # the arm is on its way to the start pose
    reached = float(np.linalg.norm(rig.vendor._pos[:6]))
    assert 0.05 < reached < float(np.linalg.norm(RAISED)) - 0.2
    rig.power_off.push(True)
    farthest = reached
    for _ in range(1000):
        rig.tick()
        farthest = max(farthest, float(np.linalg.norm(rig.vendor._pos[:6])))

    assert farthest < reached + 0.05
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)
    assert rig.vendor.closed
    assert not any(isinstance(state, pimm.SignalError) for _, state in rig.states.emitted)


@pytest.mark.parametrize('call', ['ready', 'recover'])
def test_a_powered_off_arm_refuses_a_move_and_keeps_a_call_with_the_chain_closed_and_no_state(world, rig, call):
    _, opens = _power_off_a_raised_arm(rig)
    states = len(rig.states.emitted)
    move = _sync_caller(world, rig)(command.JointPosition(_REACH))
    answer = (_readier(world, rig) if call == 'ready' else _recoverer(world, rig))(None)
    _until_answered(rig, move)
    rig.tick(120)

    with pytest.raises(RuntimeError, match=yam._POWERED_OFF):
        move.result()
    assert not answer.done()
    assert opens == []
    assert len(rig.states.emitted) == states


def test_a_powered_off_arm_refuses_a_set_bounds_call(world, rig):
    _power_off_a_raised_arm(rig)
    caller = pimm.calls.ControlSystemCaller[Any, str | None](rig.driver)
    wire_call(world, caller, rig.driver.set_bounds)
    answer = caller(None)
    _until_answered(rig, answer)

    with pytest.raises(RuntimeError, match=yam._POWERED_OFF):
        answer.result()


@pytest.mark.parametrize('kept', [None, 'ready', 'recover'])
def test_a_powered_off_arm_opens_at_the_start_pose_once_its_power_off_turns_off(world, rig, kept):
    reopened, opens = _power_off_a_raised_arm(rig)
    answer = None if kept is None else (_readier(world, rig) if kept == 'ready' else _recoverer(world, rig))(None)
    rig.tick(5)
    rig.power_off.push(False)
    rig.tick(10)

    assert len(opens) == 1
    np.testing.assert_allclose(reopened._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)
    assert _last(rig.states).status == RobotStatus.AVAILABLE
    if answer is not None:
        assert answer.result() is (None if kept == 'ready' else RecoveryOutcome.CLEARED)


def test_a_power_off_that_stays_off_leaves_the_arm_powered_and_taking_commands(rig):
    rig.idle_park_on.push(False)
    rig.power_off.push(False)
    rig.raise_arm()
    rig.tick(30)
    rig.commands.push(command.JointPosition(_REACH))
    rig.tick(1)

    np.testing.assert_allclose(rig.vendor._pos[:6], _REACH, atol=0.005)
    assert not rig.vendor.released_at
    assert not rig.vendor.closed


def test_a_power_off_park_that_stops_against_an_object_keeps_the_arm_powered_there_and_reads_error(rig, caplog):
    caplog.set_level(logging.INFO, logger=yam.__name__)
    rig.idle_park_on.push(False)
    rig.raise_arm()
    _block_joints_2_and_3_at(rig, 0.3)
    rig.power_off.push(True)
    rig.tick(30)

    np.testing.assert_allclose(rig.vendor._pos[1:3], [0.3, 0.3], atol=0.005)
    assert _last(rig.states).status == RobotStatus.ERROR
    assert caplog.text.count('Moving the arm to the parking pose') == 1
    assert not rig.vendor.released_at
    assert not rig.vendor.closed


def test_a_call_kept_while_the_arm_is_powered_off_gets_the_refusal_when_the_world_stops(world, rig):
    _, opens = _power_off_a_raised_arm(rig)
    answer = _readier(world, rig)(None)
    rig.tick(5)
    rig.finish()

    with pytest.raises(RuntimeError, match=yam._POWERED_OFF):
        answer.result()
    assert opens == []


def test_an_arm_whose_motors_cooled_stays_closed_while_its_power_off_is_on(world, rig):
    opens = _refuse_hot(rig)
    rig.power_off.push(True)
    answer = _readier(world, rig)(None)
    rig.tick(120)

    assert not answer.done()
    assert opens == []
    rig.power_off.push(False)
    _until_answered(rig, answer)
    assert answer.result() is None
    assert len(opens) == 1


@pytest.mark.parametrize('limits', [{'resume_c': 95.0}, {'rotor_stop_c': 50.0}, {'mos_stop_c': float('nan')}], ids=str)
def test_heat_limits_out_of_order_are_refused(limits):
    with pytest.raises(ValueError, match='needs finite levels, with resume_c at or below each stop level'):
        yam_heat.HeatLimits(**limits)


@pytest.mark.parametrize('recheck_s', [-1.0, float('inf'), float('nan')])
def test_a_heat_recheck_wait_that_is_negative_or_not_finite_is_refused(recheck_s):
    with pytest.raises(ValueError, match='needs a finite recheck_s of zero or more'):
        yam_heat.HeatLimits(recheck_s=recheck_s)


_LIMITS = yam_heat.HeatLimits(rotor_stop_c=85.0, mos_stop_c=110.0, resume_c=60.0)


def _readings(rotor: dict[str, float], mos: dict[str, float]) -> list[yam_heat.MotorReading]:
    """The readings of ``_LIMITS`` where each motor reads 20 C, except the readings that ``rotor`` and ``mos`` give."""
    temperatures = MotorTemperatures(
        mos=np.array([mos.get(motor, 20.0) for motor in yam_heat.MOTORS]),
        rotor=np.array([rotor.get(motor, 20.0) for motor in yam_heat.MOTORS]),
    )
    return list(_LIMITS.readings(temperatures))


def test_heat_limits_read_each_motor_by_name_with_the_rotor_before_the_mos():
    readings = _readings({'joint1': 40.0}, {'gripper': 36.0})

    assert yam_heat.MOTORS == (*YAM_JOINT_NAMES, 'gripper')
    assert [(one.motor, one.sensor) for one in readings] == [
        (motor, sensor) for motor in yam_heat.MOTORS for sensor in (yam_heat.Sensor.ROTOR, yam_heat.Sensor.MOS)
    ]
    assert readings[0] == yam_heat.MotorReading('joint1', yam_heat.Sensor.ROTOR, 40.0, 85.0, yam_heat.Heat.COOL)
    assert readings[-1] == yam_heat.MotorReading('gripper', yam_heat.Sensor.MOS, 36.0, 110.0, yam_heat.Heat.COOL)


@pytest.mark.parametrize(
    ('sensor', 'celsius', 'heat'),
    [
        (yam_heat.Sensor.ROTOR, 59.0, yam_heat.Heat.COOL),
        (yam_heat.Sensor.ROTOR, 60.0, yam_heat.Heat.WARM),
        (yam_heat.Sensor.ROTOR, 84.0, yam_heat.Heat.WARM),
        (yam_heat.Sensor.ROTOR, 85.0, yam_heat.Heat.HOT),
        (yam_heat.Sensor.MOS, 85.0, yam_heat.Heat.WARM),
        (yam_heat.Sensor.MOS, 110.0, yam_heat.Heat.HOT),
    ],
    ids=lambda value: value.name if isinstance(value, Enum) else f'{value:g}',
)
def test_a_reading_is_hot_at_the_stop_level_of_its_sensor_and_warm_at_the_resume_level(sensor, celsius, heat):
    rotor, mos = ({'joint4': celsius}, {}) if sensor is yam_heat.Sensor.ROTOR else ({}, {'joint4': celsius})
    readings = _readings(rotor, mos)

    (reading,) = (one for one in readings if one.motor == 'joint4' and one.sensor is sensor)
    assert (reading.celsius, reading.heat) == (celsius, heat)


def test_a_warm_reading_outranks_a_cool_one_nearer_the_stop_level_of_its_sensor():
    readings = _readings({'joint3': 59.0}, {'joint6': 61.0})

    hottest = max(readings, key=lambda one: (one.heat, one.celsius - one.stop_c))

    assert (hottest.motor, hottest.sensor, hottest.heat) == ('joint6', yam_heat.Sensor.MOS, yam_heat.Heat.WARM)


def test_a_sensor_names_itself_in_the_heat_messages():
    assert (yam_heat.Sensor.ROTOR.label, yam_heat.Sensor.MOS.label) == ('rotor', 'MOS')
    with pytest.raises(ValueError):
        _ = yam_heat.Sensor.INVALID.label


def test_heat_limits_refuse_the_readings_of_another_count_of_motors():
    with pytest.raises(ValueError):
        list(_LIMITS.readings(MotorTemperatures(mos=np.zeros(6), rotor=np.zeros(6))))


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


# An arm that fell onto the table: joints 2 and 3 rest above their stops, and joint 1 is turned.
FALLEN = np.array([0.4, 0.5, 0.3, 0.0, 0.2, 0.0])


def test_an_arm_that_lies_away_from_its_parking_pose_at_the_open_holds_where_it_lies_and_reads_error(rig):
    rig.vendor._pos[:6] = FALLEN
    rig.ready()
    rig.tick(5)  # past the idle time

    assert _last(rig.states).status == RobotStatus.ERROR
    np.testing.assert_allclose(rig.vendor._pos[:6], FALLEN, atol=0.005)
    np.testing.assert_allclose(_asked(rig), np.tile(FALLEN, (len(rig.vendor.targets), 1)), atol=0.005)


def test_the_shutdown_releases_an_arm_that_the_open_holds_where_it_lies_with_no_park(rig):
    rig.vendor._pos[:6] = FALLEN
    rig.ready()
    rig.finish()

    np.testing.assert_allclose(rig.vendor.released_at[0][:6], FALLEN, atol=0.005)


def test_an_open_that_a_hot_motor_refuses_holds_an_arm_that_lies_away_from_its_parking_pose(rig):
    rig.vendor._pos[:6] = FALLEN
    rig.vendor.temp_rotor[2] = 60.0
    rig.tick(10)

    assert rig.vendor.closed
    np.testing.assert_allclose(rig.vendor.released_at[0][:6], FALLEN, atol=0.005)


def test_the_shutdown_parks_an_arm_that_a_call_moved_from_where_the_open_held_it(world, rig):
    rig.vendor._pos[:6] = FALLEN
    rig.ready()
    answer = _recoverer(world, rig)(None)
    _until_answered(rig, answer)
    answer.result()
    rig.finish()

    np.testing.assert_allclose(rig.vendor.released_at[0][:6], PARK, atol=0.005)


@pytest.mark.parametrize('event', ['stops short', 'world stop', 'lost chain'])
def test_a_lift_that_ends_short_of_the_start_pose_holds_the_arm_and_the_shutdown_releases_it_there(world, rig, event):
    rig.vendor._pos[:6] = FALLEN
    rig.ready()
    _recoverer(world, rig)(None)
    rig.tick(1)
    lifted_to = rig.vendor._pos[:6].copy()
    assert np.max(np.abs(lifted_to - FALLEN)) > 0.1 and np.max(np.abs(lifted_to - RAISED)) > 0.1
    if event == 'stops short':
        rig.vendor.stuck = True
        rig.tick(10)
        assert _last(rig.states).status == RobotStatus.ERROR
    elif event == 'lost chain':
        rig.vendor.stop_loop()
        rig.tick(1)
    rig.finish()

    np.testing.assert_allclose(rig.vendor.released_at[0][:6], lifted_to, atol=0.02)


# The calls that lift an arm that holds where it fell: a person asks for each, and the console guards it with a press
LIFT_CALLS = {'ready', 'recover'}


def _hold_inputs(world, rig: Rig) -> dict[str, Callable[[], Any]]:
    """A message or a call on each other input of the driver, which must move no arm that holds where it fell."""
    mover = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](rig.driver)
    wire_call(world, mover, rig.driver.sync_move)
    bounds = pimm.calls.ControlSystemCaller[Any, str | None](rig.driver)
    wire_call(world, bounds, rig.driver.set_bounds)
    gripper = _gripper(world, rig)
    return {
        'commands': lambda: rig.commands.push(command.JointPosition(RAISED)),
        'sync_move': lambda: mover(command.JointPosition(RAISED)),
        'servo_on': lambda: (rig.servo_on.push(True), rig.commands.push(command.JointPosition(RAISED))),
        'servo_speed_share': lambda: rig.servo_speed_share.push(1.0),
        'target_grip': lambda: rig.grip.push(0.7),
        'sync_grip': lambda: gripper(0.3),
        'idle_park_on': lambda: (rig.idle_park_on.push(False), rig.idle_park_on.push(True)),
        'power_off': lambda: rig.power_off.push(True),
        'gripper_force_cap_n': lambda: rig.gripper_force_cap.push(5.0),
        'set_bounds': lambda: bounds(None),
        'other_pose': lambda: None,  # read only by the guard between two arms, which this arm has not
    }


def test_no_input_but_a_lift_call_moves_an_arm_that_holds_where_it_fell(world, rig):
    inputs = _hold_inputs(world, rig)
    ports = {
        name
        for name, port in vars(rig.driver).items()
        if isinstance(port, pimm.ControlSystemReceiver | pimm.calls.ControlSystemHandler)
    }
    assert ports == inputs.keys() | LIFT_CALLS, 'say in _hold_inputs how a new input of the driver respects the hold'
    rig.vendor._pos[:6] = FALLEN
    rig.ready()

    for name, send in inputs.items():
        answer = send()
        rig.tick(3)  # past the idle time
        assert _last(rig.states).status == RobotStatus.ERROR, name
        np.testing.assert_allclose(rig.vendor._pos[:6], FALLEN, atol=0.005, err_msg=f'{name} moved the held arm')
        if name == 'sync_move':
            with pytest.raises(DeviceFault, match='holds where it fell'):
                answer.result()


def test_an_arm_that_lies_near_its_parking_pose_at_the_open_moves_to_the_start_pose(rig):
    rig.vendor._pos[:6] = np.full(6, 0.09)
    rig.ready()

    assert _last(rig.states).status == RobotStatus.AVAILABLE
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)


def test_an_open_moves_an_arm_within_a_wider_parked_within_rad_to_the_start_pose():
    vendor = FakeYam()
    vendor._pos[:6] = FALLEN
    rig = Rig(driver=yam.Robot(connect=lambda channel, sim, compensation: vendor, parked_within_rad=0.6))
    rig.ready()

    assert _last(rig.states).status == RobotStatus.AVAILABLE
    np.testing.assert_allclose(vendor._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)
    rig.loop.close()


@pytest.mark.parametrize('within_rad', [0, -0.1, float('nan')])
def test_an_invalid_parked_within_rad_is_rejected(within_rad):
    with pytest.raises(ValueError, match='parked_within_rad'):
        yam.Robot(parked_within_rad=within_rad)


@pytest.mark.parametrize('call', ['ready', 'recover'])
def test_a_call_moves_an_arm_that_the_open_holds_where_it_lies_to_the_start_pose(world, rig, call):
    rig.vendor._pos[:6] = FALLEN
    rig.ready()

    answer = (_readier(world, rig) if call == 'ready' else _recoverer(world, rig))(None)
    _until_answered(rig, answer)

    answer.result()
    np.testing.assert_allclose(rig.vendor._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)
    assert _last(rig.states).status == RobotStatus.AVAILABLE


@pytest.mark.parametrize('error', [SILENT_MOTOR, None], ids=['motors-silent', 'loop-stopped'])
@pytest.mark.parametrize('held', [False, True], ids=['raised', 'held'])
@pytest.mark.parametrize('lies_at', [FALLEN, PARK], ids=['away-from-park', 'at-park'])
def test_a_call_that_opens_the_chain_again_after_a_fall_holds_the_arm_where_it_lies_and_says_why(
    world, rig, lies_at, held, error
):
    if held:
        rig.vendor._pos[:6] = FALLEN
        rig.ready()
    else:
        rig.raise_arm()
    rig.vendor.stop_loop(error)
    rig.tick(1)
    fallen = FakeYam()
    fallen._pos[:6] = lies_at
    rig.driver._connect = lambda channel, sim, compensation: fallen

    recover = _recoverer(world, rig)
    answer = recover(None)
    _until_answered(rig, answer)

    with pytest.raises(DeviceFault, match='fell when its chain was lost') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    np.testing.assert_allclose(fallen._pos[:6], lies_at, atol=0.005)
    assert _last(rig.states).status == RobotStatus.ERROR

    lift = recover(None)
    _until_answered(rig, lift)
    lift.result()
    np.testing.assert_allclose(fallen._pos[:6], RAISED, atol=yam.MOVE_SETTLE.tolerance_rad)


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
    nowhere = geom.Transform3D(translation=np.array([np.nan, 0.0, 0.0]), rotation=geom.Rotation.identity)
    answer = _sync_caller(world, rig)(command.CartesianPosition(pose=nowhere))
    _until_answered(rig, answer, within_s=5)

    with pytest.raises(ValueError, match='not a finite 3D pose'):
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


def _gripper(world, rig: Rig) -> pimm.calls.Caller[float, MoveStatus]:
    caller = pimm.calls.ControlSystemCaller[float, MoveStatus](rig.driver)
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

    assert answer.result() is MoveStatus.ARRIVED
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
    assert isinstance(parked, SixJointState) and parked.status == RobotStatus.AVAILABLE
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

    def run(self, runtime, capabilities: Capabilities) -> PolicyGenerator:
        obs = yield
        while True:
            self.observed = True
            obs = yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))


def _record_episodes(rig: Embodiment, root: Path, count: int) -> LocalDataset:
    """Run ``count`` episodes of ``_Idle`` on ``rig`` in one run, and record them under ``root``."""
    harness = Harness(rig)
    with pimm.World(virtual_time=True) as world:
        wire.wire_embodiment(world, harness, rig)
        perform = world.pair(harness.perform_task)
        done = world.pair(harness.done)
        loop = world.start([harness, *rig.control_systems])
        for _ in range(count):
            policy = _Idle()
            answer = perform(Rollout(Task('idle', None), policy, LocalDatasetWriter(root)))
            _run_until(loop, lambda policy=policy: policy.observed)
            done.emit({eval_keys.SUCCESS: True})
            _run_until(loop, answer.done)
            assert answer.result()[eval_keys.TERMINATED]
    return LocalDataset(root)


def _record_an_episode(rig: Embodiment, root: Path) -> dict[str, Any]:
    """Run one episode of ``_Idle`` on ``rig``, record it under ``root``, and return the statics it recorded."""
    return _record_episodes(rig, root, 1)[0].static


@pytest.mark.parametrize(
    'rig, signals, arm_meta',
    [
        pytest.param(
            embodiment_cfg.yam_bimanual_yambox.override(cameras={}),
            [f'{keys.ROBOT_STATE}.{side}{keys.JOINTS_SUFFIX}' for side in keys.BIMANUAL_ARMS],
            {
                **STATION_ARM_META,
                roboarm_keys.COULOMB_FRICTION_FADE: STATION_FADE_META,
                roboarm_keys.ATTACHMENTS: json.loads(json.dumps([dataclasses.asdict(part) for part in WRIST_CAMERA])),
            },
            marks=NEEDS_SHARED_KINEMATICS,
        ),
        (embodiment_cfg.yam, [keys.JOINTS], I2RT_ARM_META),
    ],
    ids=['yambox', 'one-arm'],
)
def test_an_episode_records_the_compensation_that_each_chain_runs(chains, tmp_path, rig, signals, arm_meta):
    static = _record_an_episode(rig.instantiate(), tmp_path)
    assert {key: static[key] for key in arm_meta} == {key: dict.fromkeys(signals, v) for key, v in arm_meta.items()}


@pytest.mark.parametrize(
    'rig, sides',
    [
        pytest.param(
            embodiment_cfg.yam_bimanual_yambox.override(cameras={}), keys.BIMANUAL_ARMS, marks=NEEDS_SHARED_KINEMATICS
        ),
        (embodiment_cfg.yam, keys.ONE_ARM),
    ],
    ids=['yambox', 'one-arm'],
)
def test_an_episode_records_the_setpoint_of_each_arm_at_the_rate_of_its_state(chains, tmp_path, rig, sides):
    _record_an_episode(rig.instantiate(), tmp_path)
    episode = LocalDataset(tmp_path)[0]
    for side in sides:
        joints = episode[keys.arm_channel(keys.ROBOT_SETPOINT, side) + keys.JOINTS_SUFFIX]
        grip = episode[keys.arm_channel(keys.ROBOT_SETPOINT, side) + keys.GRIP_SUFFIX]
        from_servo = episode[keys.arm_channel(keys.ROBOT_SETPOINT, side) + keys.FROM_SERVO_SUFFIX]
        measured = episode[keys.arm_channel(keys.ROBOT_STATE, side) + keys.JOINTS_SUFFIX]
        assert len(joints) == len(grip) == len(from_servo) == len(measured) > 1
        np.testing.assert_allclose(joints[-1][0], RAISED)  # an idle episode holds the start pose
        assert grip[-1][0] == OPEN
        assert not from_servo[-1][0]  # an idle episode streams no world pose


@pytest.mark.parametrize(
    'rig, sides',
    [
        pytest.param(
            embodiment_cfg.yam_bimanual_yambox.override(cameras={}), keys.BIMANUAL_ARMS, marks=NEEDS_SHARED_KINEMATICS
        ),
        (embodiment_cfg.yam, keys.ONE_ARM),
    ],
    ids=['yambox', 'one-arm'],
)
def test_each_episode_records_a_speed_share_that_does_not_change_once_at_its_start(
    chains: dict[str, yam._FakeYam], tmp_path: Path, rig: cfn.Config, sides: tuple[str | None, ...]
):
    for episode in _record_episodes(rig.instantiate(), tmp_path, 2):
        for side in sides:
            speed_share = episode[keys.arm_signal(keys.SENT_SPEED_SHARE, side)]
            joints = episode[keys.arm_channel(keys.ROBOT_SETPOINT, side) + keys.JOINTS_SUFFIX]
            assert [share for share, _ in speed_share] == [0.0]
            assert speed_share[0][1][HARNESS_WORLD] == joints[0][1][HARNESS_WORLD]


@NEEDS_SHARED_KINEMATICS
def test_an_episode_records_the_count_of_the_other_arm_at_the_rate_of_the_state_of_each_arm(
    chains: dict[str, yam._FakeYam], tmp_path: Path
):
    mounts = {keys.LEFT_ARM: mount_pose([0.30, 0.305, 0.2935]), keys.RIGHT_ARM: mount_pose([0.30, -0.305, 0.2935])}
    # A tick of the virtual clock is 0.1 s, longer than the default ``silent_s``
    arms = [
        yam.Robot(side, base_pose=mount, shared_space=SharedSpace(goes_back=side == keys.RIGHT_ARM, silent_s=1.0))
        for side, mount in mounts.items()
    ]

    rig = embodiment_cfg.bimanual('yam_bimanual', dict(zip(mounts, arms, strict=True)), cameras={})
    _record_an_episode(rig, tmp_path)
    episode = LocalDataset(tmp_path)[0]
    for side in mounts:
        counts = episode[f'robot_state.{side}.guard.other_arm_bindings']
        assert len(counts) == len(episode[keys.arm_signal(keys.JOINTS, side)]) > 1
        assert counts[-1][0] == 0  # nothing holds an arm of an idle episode


def test_an_episode_of_two_arms_with_no_shared_space_records_no_count_of_the_other_arm(
    chains: dict[str, yam._FakeYam], tmp_path: Path
):
    _record_an_episode(embodiment_cfg.yam_bimanual.override(cameras={}).instantiate(), tmp_path)
    assert not [name for name in LocalDataset(tmp_path)[0].signals if 'other_arm' in name]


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
    """Seven motors for i2rt's ``MotorChainRobot``: they hold at ``pos``, report ``vel``, ``eff``, ``temp_mos`` and
    ``temp_rotor``, and keep each torque sent."""

    running = True

    def __init__(self):
        self.pos = np.full(7, 0.5)
        self.vel = np.zeros(7)
        self.eff = np.zeros(7)
        self.temp_mos = np.zeros(7)
        self.temp_rotor = np.zeros(7)
        self.torques: list[np.ndarray] = []

    def __len__(self) -> int:
        return 7

    def read_states(self) -> list[types.SimpleNamespace]:
        return [
            types.SimpleNamespace(pos=pos, vel=speed, eff=eff, temp_mos=mos, temp_rotor=rotor, timestamp=0.0)
            for pos, speed, eff, mos, rotor in zip(
                self.pos, self.vel, self.eff, self.temp_mos, self.temp_rotor, strict=True
            )
        ]

    def set_commands(self, torques: np.ndarray, **_) -> list[types.SimpleNamespace]:
        self.torques.append(np.array(torques))
        return self.read_states()

    def _set_commands(self, commands: list[Any]) -> list[Any]:
        return []

    def close(self) -> None:
        pass


def _open_on_motors(monkeypatch, motors: FakeMotorChain, compensation: Compensation) -> Any:
    """Open i2rt's hardware chain, ``MotorChainRobot``, on ``motors`` through the factory of the driver."""
    from i2rt.robots import motor_chain_robot  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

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
    return yam._connect('can0', False, compensation)


@pytest.mark.extra('yam')
def test_each_reading_of_the_hardware_chain_of_i2rt_gives_the_temperatures_of_its_motors(monkeypatch):
    """The heat guard reads a flag of i2rt's chain that ``get_yam_robot`` does not take."""
    motors = FakeMotorChain()
    motors.temp_mos[:], motors.temp_rotor[:] = 41.0, 43.0
    chain = _open_on_motors(monkeypatch, motors, I2RT_COMPENSATION)
    chain.close()
    reading = chain.get_observations()
    np.testing.assert_array_equal(reading[yam._TEMP_MOS], np.full(7, 41.0))
    np.testing.assert_array_equal(reading[yam._TEMP_ROTOR], np.full(7, 43.0))


@pytest.mark.extra('yam')
@pytest.mark.parametrize('ee_mass', [None, STATION_EE_MASS])
def test_the_gravity_model_gives_the_torque_that_i2rt_computes(ee_mass: float | None):
    from i2rt.robots import get_robot  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    from i2rt.robots.utils import ArmType, GripperType  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    from i2rt.utils.mujoco_utils import MuJoCoKDL  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    path = get_robot.combine_arm_and_gripper_xml(ArmType.YAM, GripperType.LINEAR_4310, ee_mass=ee_mass)
    i2rt = MuJoCoKDL(path)
    q = np.array([0.3, 1.9, 1.2, -0.7, 0.2, 0.5])
    torque = i2rt.compute_inverse_dynamics(q, np.zeros(6), np.zeros(6))
    assert np.max(np.abs(torque)) > 5.0
    np.testing.assert_allclose(GravityModel(ee_mass).torque(q), torque, atol=1e-6)


@pytest.mark.extra('yam')
def test_the_friction_fade_runs_on_the_hardware_chain_of_i2rt(monkeypatch):
    """The fade reads and wraps private members of i2rt's chain, so an i2rt that moves them fails here."""
    motors = FakeMotorChain()
    chain = _open_on_motors(monkeypatch, motors, FADED_COMPENSATION)
    yam._set_coulomb_friction(chain, FADED_COMPENSATION, sim=False)
    chain.close()  # stops the control thread of i2rt, so the test runs each cycle below
    for speed, share in ((0.005, 0.0), (0.1, 1.0), (-0.1, -1.0)):
        motors.vel = np.full(7, speed)
        chain.update()  # i2rt reads the speed of the cycle before
        chain.update()
        np.testing.assert_allclose(motors.torques[-1], share * STATION_FRICTION_TORQUE, atol=1e-12)


@pytest.mark.extra('yam')
def test_the_speed_feed_runs_on_the_hardware_chain_of_i2rt(monkeypatch: pytest.MonkeyPatch):
    """The feed wraps a private member of i2rt's chain, so an i2rt that moves it fails here."""
    motors, got = FakeMotorChain(), []
    chain = _open_on_motors(monkeypatch, motors, I2RT_COMPENSATION)
    chain.close()  # stops the control thread of i2rt, so the test runs each cycle below
    monkeypatch.setattr(motors, 'set_commands', lambda torques, **sent: got.append(sent) or motors.read_states())
    clock = MockClock()
    feed = SpeedFeed(chain, hold_s=0.04, now=clock.now)
    assert feed.attached
    chain.command_joint_pos(np.full(7, 0.5))
    speeds = np.arange(1.0, 7.0)
    feed.feed(speeds)
    chain.update()
    np.testing.assert_array_equal(got[-1]['vel'], np.append(speeds, 0.0))
    feed.stop()
    chain.update()
    np.testing.assert_array_equal(got[-1]['vel'], np.zeros(7))


def _i2rt_chain_of_one_motor(answer):
    """i2rt's CAN motor chain over one DM4310 on i2rt's own CAN interface, whose bus reads ``answer()``."""
    from i2rt.motor_drivers import dm_driver, utils  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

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


@pytest.mark.extra('yam')
def test_the_silent_motor_watch_sees_a_motor_of_i2rt_that_stops_answering(monkeypatch):
    """The silent motor watch wraps a private member of i2rt's chain and matches an error text, so an i2rt that changes
    either fails here."""
    monkeypatch.setattr('time.sleep', lambda seconds: None)
    chain, _ = _i2rt_chain_of_one_motor(lambda: None)
    silent = yam._watch_for_silent_motors(chain)
    with pytest.raises(AssertionError):
        chain._set_torques_and_update_state()
    assert not chain.running
    assert silent.is_set()


@pytest.mark.extra('yam')
def test_the_silent_motor_watch_does_not_take_a_motor_error_of_i2rt_for_a_silent_motor():
    import can  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    error_code = 0x8  # a DM error code other than 0x1, which reads as no error
    chain, answer_id = _i2rt_chain_of_one_motor(
        lambda: can.Message(arbitration_id=answer_id, data=[error_code << 4, 0, 0, 0, 0, 0, 0, 0])
    )
    silent = yam._watch_for_silent_motors(chain)
    with pytest.raises(RuntimeError, match='Motor error detected'):
        chain._set_torques_and_update_state()
    assert not chain.running
    assert not silent.is_set()


chain_log = yam_package.chain_log
DM_ENABLE = [0xFF] * 7 + [0xFC]
DM_CLEAR_ERROR = [0xFF] * 7 + [0xFB]
NO_ACK_FRAME = (0x004 | 0x020 | 0x200, [0x00, 0x20, 0, 0, 0, 0, 128, 0])  # error class, data: a TX passive controller
NO_ACK_LINE = (
    'CAN error frame on can_arm: CONTROLLER|NO_ACK|ERROR_COUNTERS; controller TX_PASSIVE; TX errors 128, RX errors 0; '
    'data 00 20 00 00 00 00 80 00'
)


def _dm_frame(motor_id: int, status: int):
    """The reply of DM motor ``motor_id`` with ``status``, as i2rt's CAN interface receives it."""
    return types.SimpleNamespace(
        arbitration_id=motor_id + 16, is_error_frame=False, data=bytes([status << 4 | motor_id, 0, 0, 0, 0, 0, 35, 37])
    )


def _error_frame(classes: int, data: list[int]):
    return types.SimpleNamespace(arbitration_id=classes, is_error_frame=True, data=bytes(data))


def _chain_log_lines(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == chain_log.__name__]


class FakeReporter:
    """Stands for the log thread of ``chain_log``: it keeps each call, and ``run`` makes them in the order of their
    times, with no wait."""

    def __init__(self):
        self.calls = []

    def submit(self, call, at=None):
        self.calls.append((time.monotonic() if at is None else at, len(self.calls), call))

    def run(self):
        for _, _, call in sorted(self.calls, key=lambda timed: timed[:2]):
            call()
        self.calls.clear()

    def drain(self, timeout):
        self.run()
        return chain_log.DrainOutcome.WRITTEN


@pytest.fixture
def reporter(monkeypatch, tmp_path, caplog):
    """Collect the lines of ``chain_log``, and read the TX packet counts from ``tmp_path``."""
    caplog.set_level(logging.INFO)
    lines = FakeReporter()
    monkeypatch.setattr(chain_log, '_reporter', lambda: lines)
    monkeypatch.setattr(chain_log, '_NET_DEVICES', tmp_path)
    monkeypatch.setattr(chain_log, '_TX_RECHECK_S', 0.0)
    return lines


def test_a_parked_shutdown_writes_the_chain_log_lines_that_wait_for_their_time(rig, motors, reporter, caplog):
    """The process can exit after the power-off, and the log thread is a daemon, so a line due later is lost."""
    reporter.submit(functools.partial(chain_log.logger.warning, 'a line due in 1 s'), at=time.monotonic() + 1.0)
    rig.raise_arm()
    rig.finish()
    assert 'a line due in 1 s' in _chain_log_lines(caplog)


class FakeEnablingChain:
    """Stands for i2rt's ``DMChainCanInterface`` at its open: ``_motor_on`` sets the root logger to ERROR and enables
    each motor until it answers NORMAL, as i2rt's ``motor_on`` does. ``answers`` gives per motor id the status of
    each answer, None for a motor that does not answer."""

    def __init__(self, answers: dict[int, list[int | None]]):
        self.channel = 'can_arm'
        self.motor_list = [(motor_id, 'DM4310') for motor_id in answers]
        self.answers = answers
        self.motor_interface = types.SimpleNamespace(_send_message_get_response=self._answer)

    def _answer(self, frame_id, motor_id, data):
        status = self.answers[motor_id].pop(0)
        if status is None:
            raise AssertionError(f'fail to communicate with the motor {motor_id}')
        return _dm_frame(motor_id, status)

    def _motor_on(self):
        root = logging.getLogger()
        for motor_id, _ in self.motor_list:
            level = root.getEffectiveLevel()
            root.setLevel(logging.ERROR)
            while self.motor_interface._send_message_get_response(motor_id, motor_id, DM_ENABLE).data[0] >> 4 != 0x1:
                pass
            root.setLevel(level)


def _fake_enabling_chain_type() -> type[FakeEnablingChain]:
    """A class of its own for each test, because the open log wraps the ``_motor_on`` of the class."""
    return type('FakeEnablingChain', (FakeEnablingChain,), {})


def test_an_open_logs_the_enable_answers_of_each_motor_while_i2rt_mutes_the_root_logger(caplog):
    caplog.set_level(logging.INFO)
    chain_type = _fake_enabling_chain_type()
    chain_log.log_status_at_open(chain_type)
    chain_log.log_status_at_open(chain_type)  # each connect installs it
    chain_type({1: [0x1], 2: [0xD, 0xD, 0x1]})._motor_on()
    assert _chain_log_lines(caplog) == [
        'Motor 2 of CAN chain can_arm answers its enable with 0xd LOST_COMMUNICATION; i2rt clears the error and '
        'enables it again until it answers 0x1 NORMAL',
        'CAN chain can_arm opened. Each motor answered its enable with: 1 0x1 NORMAL; '
        '2 0xd LOST_COMMUNICATION x2, 0x1 NORMAL',
    ]
    assert logging.getLogger().level == logging.INFO


def test_an_open_that_fails_names_the_motor_that_did_not_answer_and_unmutes_the_root_logger(caplog):
    caplog.set_level(logging.INFO)
    chain_type = _fake_enabling_chain_type()
    chain_log.log_status_at_open(chain_type)
    with pytest.raises(AssertionError, match='motor 2'):
        chain_type({1: [0x1], 2: [None]})._motor_on()
    assert logging.getLogger().level == logging.INFO
    assert _chain_log_lines(caplog) == [
        'CAN chain can_arm did not open. Each motor answered its enable with: 1 0x1 NORMAL; 2 no answer'
    ]


class FakeChainInterface:
    """Stands for i2rt's CAN interface of a chain: ``_receive_message`` gives the ``frames`` in order, then None."""

    def __init__(self):
        self.receive_mode = types.SimpleNamespace(get_receive_id=lambda motor_id: motor_id + 16)
        self.frames = []

    def _receive_message(self, motor_id, timeout, supress_warning=False):
        return self.frames.pop(0) if self.frames else None


class FakeChainLoop:
    """Stands for i2rt's ``DMChainCanInterface`` of two motors in its control loop: ``_set_commands`` receives the
    reply of each motor through the interface. It raises i2rt's error for a motor in ``silent``, and for a motor whose
    reply carries an error status of ``statuses``."""

    def __init__(self):
        self.channel = 'can_arm'
        self.running = True
        self.motor_list = [(1, 'DM4340'), (2, 'DM4310')]
        self.motor_offset = np.array([0.5, 0.0])
        self.motor_direction = np.array([-1.0, 1.0])
        self.motor_interface = FakeChainInterface()
        self.silent = set()
        self.statuses: dict[int, int] = {}  # per motor id, the status of its reply where it is not 0x1 NORMAL
        self.replies = [
            types.SimpleNamespace(
                position=0.2 * motor_id, velocity=0.01, torque=-0.5, temperature_mos=35.0, temperature_rotor=37.0
            )
            for motor_id, _ in self.motor_list
        ]

    def _set_commands(self, commands):
        for motor_id, _ in self.motor_list:
            status = self.statuses.get(motor_id, 0x1)
            if motor_id not in self.silent:
                self.motor_interface.frames.append(_dm_frame(motor_id, status))
            if self.motor_interface._receive_message(motor_id, timeout=0.01) is None:
                raise AssertionError(f'fail to communicate with the motor {motor_id}')
            if status != 0x1:
                raise RuntimeError(f'Motor error detected: motor id: {motor_id}, error: {status:#x}')
        return self.replies


def _motor_commands(pos: float) -> list[types.SimpleNamespace]:
    return [types.SimpleNamespace(pos=pos, vel=0.0, torque=0.2, kp=20.0, kd=1.0) for _ in range(2)]


def test_a_chain_logs_a_snapshot_at_its_first_motor_timeout_and_at_its_fault(reporter, caplog, tmp_path, monkeypatch):
    """A snapshot gives the last ticks in the joint frame. The TX packet count at the event and after it tells an
    adapter that stopped sending from motors that stopped answering."""
    tx_packets = tmp_path / 'can_arm' / 'statistics' / 'tx_packets'
    tx_packets.parent.mkdir(parents=True)
    tx_packets.write_text('1000\n')
    loop = FakeChainLoop()
    chain_log.record_faults(loop)
    with monkeypatch.context() as patched:
        patched.setattr('time.monotonic', lambda: 100.0)
        for _ in range(30):
            assert loop._set_commands(_motor_commands(0.1)) is loop.replies
        loop.silent.add(2)
        with pytest.raises(AssertionError, match='motor 2'):
            loop._set_commands(_motor_commands(0.1))
        tx_packets.write_text('1012\n')
        reporter.run()

    timeout, timeout_tx, fault, fault_tx = _chain_log_lines(caplog)
    header, motor_1, motor_2, columns, *rows = timeout.splitlines()
    assert header == (
        'CAN chain can_arm, snapshot at the first motor timeout (motor 2): tx_packets 1000, 0 error frames since the '
        'open, 21 logged ticks of the last 2 s'
    )
    assert motor_1.startswith('  motor 1 DM4340: last reply ')
    assert motor_1.split(' ms ago, ')[1] == (
        'status 0x1 NORMAL; newest tick: MOS 35 C, rotor 37 C, kp 20, kd 1, dq_cmd +0.000'
    )
    assert motor_2.startswith('  motor 2 DM4310: last reply ')
    assert columns == '  t_ms | per motor: q q_cmd dq tau tau_cmd, in rad, rad/s and Nm, in the joint frame'
    assert len(rows) == 21
    assert rows[-1].split(' | ', 1)[1] == '+0.300 +0.100 -0.010 +0.500 +0.200 | +0.400 +0.100 +0.010 -0.500 +0.200'
    assert (
        timeout_tx == 'CAN chain can_arm: tx_packets 1000 at the first motor timeout (motor 2), 1012 0 ms later (+12)'
    )
    assert fault.splitlines()[0].startswith('CAN chain can_arm, snapshot at the chain fault: tx_packets 1000, ')
    assert fault.splitlines()[-1] == '  no tick since the snapshot before'
    assert fault_tx == 'CAN chain can_arm: tx_packets 1000 at the chain fault, 1012 0 ms later (+12)'


def test_a_late_second_tx_read_gives_the_time_after_the_event_at_which_it_ran(reporter, caplog, tmp_path, monkeypatch):
    """A long snapshot line before it can delay the read, and the change of the count then covers that longer time."""
    tx_packets = tmp_path / 'can_arm' / 'statistics' / 'tx_packets'
    tx_packets.parent.mkdir(parents=True)
    tx_packets.write_text('1000\n')
    loop = FakeChainLoop()
    chain_log.record_faults(loop)
    clock = [100.0]
    with monkeypatch.context() as patched:
        patched.setattr('time.monotonic', lambda: clock[0])
        loop._set_commands(_motor_commands(0.1))
        loop.silent.add(2)
        with pytest.raises(AssertionError, match='motor 2'):
            loop._set_commands(_motor_commands(0.1))
        tx_packets.write_text('1012\n')
        clock[0] = 100.4
        reporter.run()
    _, timeout_tx, *_ = _chain_log_lines(caplog)
    assert timeout_tx == (
        'CAN chain can_arm: tx_packets 1000 at the first motor timeout (motor 2), 1012 400 ms later (+12)'
    )


def test_a_close_of_the_chain_takes_no_snapshot(reporter):
    loop = FakeChainLoop()
    chain_log.record_faults(loop)
    loop._set_commands(_motor_commands(0.1))
    loop.running = False
    loop.silent.add(1)
    with pytest.raises(AssertionError, match='motor 1'):
        loop._set_commands(_motor_commands(0.1))
    assert reporter.calls == []


def test_a_chain_logs_the_error_frames_that_it_receives(reporter, caplog):
    loop = FakeChainLoop()
    chain_log.record_faults(loop)
    frame = _error_frame(*NO_ACK_FRAME)
    loop.motor_interface.frames.append(frame)
    assert loop.motor_interface._receive_message(None, 0.009, True) is frame
    loop.silent.add(1)
    with pytest.raises(AssertionError, match='motor 1'):
        loop._set_commands(_motor_commands(0.1))
    reporter.run()
    error_line, snapshot, *_ = _chain_log_lines(caplog)
    assert error_line == NO_ACK_LINE
    assert '1 error frames since the open' in snapshot.splitlines()[0]


def test_a_chain_logs_the_temperatures_of_its_motors_and_their_peaks_every_10_s(reporter, caplog, monkeypatch):
    loop = FakeChainLoop()
    chain_log.record_faults(loop)
    clock = [0.0]
    with monkeypatch.context() as patched:
        patched.setattr('time.monotonic', lambda: clock[0])
        for at, rotor in ((100.0, 37.0), (105.0, 52.0), (109.9, 48.0), (110.0, 47.0), (115.0, 47.0), (120.0, 46.0)):
            clock[0] = at
            loop.replies[1].temperature_rotor = rotor
            loop._set_commands(_motor_commands(0.1))
    reporter.run()
    header = 'CAN chain can_arm, motor temperatures in C at the newest tick (peak since the line before): '
    assert _chain_log_lines(caplog) == [
        header + 'motor 1 MOS 35 (35), rotor 37 (37); motor 2 MOS 35 (35), rotor 47 (52)',
        header + 'motor 1 MOS 35 (35), rotor 37 (37); motor 2 MOS 35 (35), rotor 46 (47)',
    ]


def test_the_driver_logs_the_rate_and_the_longest_tick_of_its_commands_every_10_s(
    reporter: FakeReporter, caplog: pytest.LogCaptureFixture
):
    rig = Rig(park_after_idle_s=60.0)
    try:
        rig.ready()
        begun = rig.clock.now()
        # Ticks of 20 ms with one of 70 ms, over two periods of the line
        for i in range(1100):
            rig.commands.push(command.JointPosition(RAISED))
            next(rig.loop)
            rig.clock.advance(0.07 if i == 700 else 0.02)
        assert rig.clock.now() - begun > 20.0
    finally:
        rig.loop.close()
    reporter.run()
    lines = [line for line in _chain_log_lines(caplog) if 'commands/s' in line]
    assert len(lines) == 2
    assert lines[1] == 'CAN chain can0: the driver sent 49.8 commands/s in the last 10.0 s, longest tick 70 ms'


@pytest.mark.parametrize(
    'status',
    [
        chain_log.MotorStatus.MOS_OVER_TEMPERATURE,
        chain_log.MotorStatus.ROTOR_OVER_TEMPERATURE,
        chain_log.MotorStatus.OVERLOAD,
    ],
    ids=lambda status: status.name,
)
def test_a_heat_or_load_fault_of_a_motor_logs_its_name_and_the_last_reading_before_it(reporter, caplog, status):
    loop = FakeChainLoop()
    chain_log.record_faults(loop)
    loop.replies[1].temperature_rotor = 99.0
    loop._set_commands(_motor_commands(0.1))
    loop.statuses[2] = status
    with pytest.raises(RuntimeError, match='Motor error detected: motor id: 2'):
        loop._set_commands(_motor_commands(0.1))
    reporter.run()

    fault, snapshot, _ = _chain_log_lines(caplog)
    named = f'{status:#x} {status.name}'
    before = 'last reading before the fault: MOS 35 C, rotor 99 C'
    assert fault == f'CAN chain can_arm: motor 2 DM4310 replies {named}; {before}'
    assert snapshot.splitlines()[0].startswith('CAN chain can_arm, snapshot at the chain fault: ')
    assert (
        snapshot.splitlines()[2].split(' ms ago, ')[1].startswith(f'status {named}; newest tick: MOS 35 C, rotor 99 C')
    )


def test_error_frames_log_one_line_per_period_and_count_the_frames_between(reporter, caplog, monkeypatch):
    interface = FakeChainInterface()
    chain_log.log_error_frames(interface, 'can_arm')
    no_ack, bus_off = _error_frame(*NO_ACK_FRAME), _error_frame(0x040, [0] * 8)
    clock = [0.0]
    with monkeypatch.context() as patched:
        patched.setattr('time.monotonic', lambda: clock[0])
        for at, frame in ((0.0, no_ack), (0.4, no_ack), (0.8, bus_off), (1.2, no_ack)):
            clock[0] = at
            interface.frames.append(frame)
            assert interface._receive_message(None, 0.009, True) is frame
    reporter.run()
    assert _chain_log_lines(caplog) == [
        NO_ACK_LINE,
        'CAN error frames on can_arm: 2 more since the line before: CONTROLLER|NO_ACK|BUS_OFF|ERROR_COUNTERS',
        NO_ACK_LINE,
    ]


def test_an_error_frame_in_the_quiet_period_is_logged_when_no_frame_comes_after_it(reporter, caplog, monkeypatch):
    """A bus that stops after its last error frame sends no frame that could carry the count of the held ones."""
    interface = FakeChainInterface()
    chain_log.log_error_frames(interface, 'can_arm')
    clock = [0.0]
    with monkeypatch.context() as patched:
        patched.setattr('time.monotonic', lambda: clock[0])
        for at, frame in ((0.0, _error_frame(*NO_ACK_FRAME)), (0.3, _error_frame(0x040, [0] * 8))):
            clock[0] = at
            interface.frames.append(frame)
            interface._receive_message(None, 0.009, True)
    reporter.run()
    assert _chain_log_lines(caplog) == [
        NO_ACK_LINE,
        'CAN error frames on can_arm: 1 more since the line before: BUS_OFF',
    ]


def test_the_power_off_interface_logs_the_error_frames_that_it_receives(reporter, caplog):
    interface = FakeChainInterface()
    chain_log.log_error_frames(interface, 'can_arm')
    error, reply = _error_frame(*NO_ACK_FRAME), _dm_frame(1, 0x0)
    interface.frames += [error, reply]
    assert interface._receive_message(1, 0.01) is error
    assert interface._receive_message(1, 0.01) is reply
    reporter.run()
    assert _chain_log_lines(caplog) == [NO_ACK_LINE]


def test_a_log_that_fails_leaves_the_control_loop_of_the_chain_as_it_is(reporter, caplog):
    loop = FakeChainLoop()
    chain_log.record_faults(loop)
    commands = [types.SimpleNamespace(pos=0.1)] * 2  # lacks the gains that the ring keeps
    assert loop._set_commands(commands) is loop.replies
    assert loop._set_commands(commands) is loop.replies
    loop.silent.add(2)
    with pytest.raises(AssertionError, match='motor 2'):
        loop._set_commands(commands)
    assert _chain_log_lines(caplog) == ['The log of CAN chain can_arm failed, and it records nothing more']
    assert reporter.calls == []


def test_a_chain_of_another_shape_logs_a_warning_and_keeps_its_methods(reporter, caplog):
    loop = types.SimpleNamespace(channel='can_arm', running=True, _set_commands=lambda commands: [])
    set_commands = loop._set_commands
    chain_log.log_status_at_open(object)
    chain_log.record_faults(loop)
    chain_log.log_error_frames(object(), 'can_arm')
    assert loop._set_commands is set_commands
    assert _chain_log_lines(caplog) == [
        'object has no _motor_on, so an open of its chain logs no motor status',
        'SimpleNamespace lacks a member of _CanLoop, so its faults log no snapshot',
        'object lacks a member of _CanInterface, so can_arm logs no error frame',
    ]


def test_the_log_thread_runs_a_call_at_its_time_with_no_call_after_it():
    reporter = chain_log._Reporter()
    ran_at = []
    ran = threading.Event()

    def call():
        ran_at.append(time.monotonic())
        ran.set()

    at = time.monotonic() + 0.05
    reporter.submit(call, at=at)
    assert ran.wait(5.0)
    assert ran_at[0] >= at


def test_a_drain_waits_until_a_call_that_waits_for_its_time_has_run():
    reporter = chain_log._Reporter()
    ran = threading.Event()
    reporter.submit(ran.set, at=time.monotonic() + 0.2)
    assert reporter.drain(5.0) is chain_log.DrainOutcome.WRITTEN
    assert ran.is_set()


def test_a_drain_that_ends_before_a_waiting_call_has_run_says_it_timed_out():
    reporter = chain_log._Reporter()
    reporter.submit(lambda: None, at=time.monotonic() + 5.0)
    assert reporter.drain(0.1) is chain_log.DrainOutcome.TIMED_OUT


def test_a_drain_with_no_waiting_call_returns_at_once():
    reporter = chain_log._Reporter()
    reporter.submit(lambda: None, at=time.monotonic() - 1.0)
    start = time.monotonic()
    assert reporter.drain(5.0) is chain_log.DrainOutcome.WRITTEN
    assert time.monotonic() - start < 0.5


def test_a_call_submitted_while_a_slow_line_runs_runs_before_a_later_call_that_waited():
    """A long snapshot line can hold the log thread past the times of the calls after it. They still run in the order
    of their times."""
    reporter = chain_log._Reporter()
    ran = []
    blocked, release = threading.Event(), threading.Event()
    start = time.monotonic()
    reporter.submit(lambda: ran.append('later'), at=start + 0.2)

    def slow_line():
        blocked.set()
        release.wait(5.0)

    reporter.submit(slow_line)
    assert blocked.wait(5.0)
    reporter.submit(lambda: ran.append('earlier'), at=start + 0.1)
    threading.Event().wait(0.3)  # both calls are due when the slow line ends
    release.set()
    assert reporter.drain(5.0) is chain_log.DrainOutcome.WRITTEN
    assert ran == ['earlier', 'later']


def test_the_log_thread_writes_the_lines_after_a_line_that_fails(caplog):
    reporter = chain_log._Reporter()
    written = threading.Event()
    reporter.submit(lambda: 1 / 0)
    reporter.submit(written.set)
    assert written.wait(5.0)
    assert _chain_log_lines(caplog) == ['A line of the YAM CAN chain log failed']


CanState, ChainStopKind = chain_log.CanState, chain_log.ChainStopKind
# The rtnetlink dumps of the links and the root queues of a rig with two YAM arms, read beside
# `ip -d -s -j link show` and `tc -s -j qdisc show`
CAN_LINK_DUMPS = json.loads((Path(__file__).parent / 'can_link_dumps.json').read_text())


def test_each_can_link_of_a_rig_parses_to_what_ip_reads():
    links = [bytes.fromhex(payload) for payload in CAN_LINK_DUMPS['links']]
    queues = [bytes.fromhex(payload) for payload in CAN_LINK_DUMPS['qdiscs']]
    for shown in CAN_LINK_DUMPS['ip']:
        reading = chain_log.parse_link(links, queues, shown['ifname'])
        assert reading is not None
        assert reading.state is CanState[shown['state'].replace('-', '_')]
        assert 0 <= shown['tx_packets'] - reading.tx_packets < 1000  # ip read the counters some ms after the dump
        assert reading.queued == shown['qlen']
    assert chain_log.parse_link(links, queues, 'lo') is None


def _netlink_attribute(kind: int, data: bytes) -> bytes:
    return struct.pack('=HH', 4 + len(data), kind) + data + bytes(-len(data) % 4)


@pytest.mark.parametrize(
    ('number', 'state'), [(0, CanState.ERROR_ACTIVE), (2, CanState.ERROR_PASSIVE), (99, CanState.INVALID)]
)
def test_a_state_number_of_the_kernel_parses_to_its_can_state_and_an_unknown_one_to_invalid(number, state):
    # if_link.h: IFLA_IFNAME 3, IFLA_LINKINFO 18 > IFLA_INFO_DATA 2 > IFLA_CAN_STATE 4, IFLA_STATS64 23; ARPHRD_CAN 280
    link = (
        struct.pack('=BxHiII', 0, 280, 7, 0, 0)
        + _netlink_attribute(3, b'can_arm\0')
        + _netlink_attribute(18, _netlink_attribute(2, _netlink_attribute(4, struct.pack('=I', number))))
        + _netlink_attribute(23, struct.pack('=8Q', 0, 1000, 0, 0, 0, 0, 0, 0))
    )
    assert chain_log.parse_link([link], [], 'can_arm') == chain_log.LinkReading(state, 1000, 0, has_device=False)


@pytest.mark.skipif(sys.platform != 'linux', reason='rtnetlink is a Linux interface')
def test_a_read_of_a_link_that_is_not_can_gives_no_reading_and_logs_nothing(caplog):
    assert chain_log.read_link('lo') is None
    assert _chain_log_lines(caplog) == []


def _link(state: CanState, tx_packets: int, queued: int = 0, has_device: bool = True) -> chain_log.LinkReading:
    return chain_log.LinkReading(state, tx_packets, queued, has_device)


# Recorded stops: the link at the stop, and the last line of a 1 Hz link sampler at or before 2 s and 3 s after it
RECORDED_STOPS = [
    pytest.param(
        _link(CanState.ERROR_PASSIVE, 1000442),
        _link(CanState.ERROR_ACTIVE, 1000543),
        _link(CanState.ERROR_ACTIVE, 1000543),
        ChainStopKind.NO_ACK,
        id='2026-12-05T00:10:35-left',
    ),
    pytest.param(
        _link(CanState.ERROR_ACTIVE, 7527999),
        _link(CanState.ERROR_PASSIVE, 7527999, 11),
        _link(CanState.ERROR_PASSIVE, 7527999, 11),
        ChainStopKind.SILENT_BOARD,
        id='2026-12-08T14:37:15-right',
    ),
    pytest.param(
        _link(CanState.ERROR_PASSIVE, 126256958),
        _link(CanState.ERROR_PASSIVE, 126256958, 11),
        _link(CanState.ERROR_PASSIVE, 126256958, 11),
        ChainStopKind.SILENT_BOARD,
        id='2026-12-10T05:51:05-left',
    ),
    pytest.param(
        _link(CanState.ERROR_ACTIVE, 22413449),
        _link(CanState.ERROR_ACTIVE, 22413508),
        _link(CanState.ERROR_ACTIVE, 22413532),
        ChainStopKind.NO_ACK,
        id='2026-12-10T12:25:43-left',
    ),
    pytest.param(
        _link(CanState.ERROR_ACTIVE, 271613988),
        _link(CanState.ERROR_ACTIVE, 271614082),
        _link(CanState.ERROR_ACTIVE, 271614086),
        ChainStopKind.NO_ACK,
        id='2026-12-14T01:48:30-left',
    ),
    # The power of both arms went off: a board with no motor to answer it reads as a board that hangs
    pytest.param(
        _link(CanState.ERROR_ACTIVE, 81556797),
        _link(CanState.ERROR_PASSIVE, 81556797, 11),
        _link(CanState.ERROR_PASSIVE, 81556797, 11),
        ChainStopKind.SILENT_BOARD,
        id='2026-12-06T12:10:53-right-power-off',
    ),
    pytest.param(
        _link(CanState.ERROR_ACTIVE, 81398137),
        _link(CanState.ERROR_PASSIVE, 81398137, 11),
        _link(CanState.ERROR_PASSIVE, 81398137, 11),
        ChainStopKind.SILENT_BOARD,
        id='2026-12-06T12:10:54-left-power-off',
    ),
]


@pytest.mark.parametrize(('at_stop', 'before', 'last', 'kind'), RECORDED_STOPS)
def test_each_recorded_stop_gets_its_kind_from_its_link(at_stop, before, last, kind):
    assert chain_log.classify(at_stop, before, last) is kind


@pytest.mark.parametrize(
    ('before', 'last'),
    [
        pytest.param(None, None, id='no reading'),
        pytest.param(_link(CanState.ERROR_ACTIVE, 1000), _link(CanState.ERROR_ACTIVE, 1000), id='no frame sent'),
        pytest.param(_link(CanState.ERROR_WARNING, 1040), _link(CanState.ERROR_WARNING, 1050), id='error-warning'),
        pytest.param(_link(CanState.ERROR_PASSIVE, 1000, 11), _link(CanState.ERROR_PASSIVE, 1001, 11), id='tx moves'),
        pytest.param(_link(CanState.ERROR_PASSIVE, 1000), _link(CanState.ERROR_PASSIVE, 1000), id='empty queue'),
        pytest.param(
            _link(CanState.ERROR_PASSIVE, 1000, 11, has_device=False),
            _link(CanState.ERROR_PASSIVE, 1000, 11, has_device=False),
            id='no device',
        ),
        pytest.param(_link(CanState.BUS_OFF, 1000, 11), _link(CanState.BUS_OFF, 1000, 11), id='bus-off'),
        pytest.param(
            _link(CanState.INVALID, 1040), _link(CanState.INVALID, 1050), id='a state the kernel does not define'
        ),
    ],
)
def test_a_link_that_reads_as_neither_kind_gives_the_stop_the_kind_unexplained(before, last):
    assert chain_log.classify(_link(CanState.ERROR_ACTIVE, 1000), before, last) is ChainStopKind.UNEXPLAINED


class FakeLinkReads:
    """Stands for ``read_link``: each read gives the next of ``readings``, and keeps the time ``now`` that the test
    sets."""

    def __init__(self, *readings: chain_log.LinkReading | None):
        self.readings = list(readings)
        self.now = 0.0
        self.read_at: list[float] = []

    def read(self, channel: str) -> chain_log.LinkReading | None:
        assert channel == 'can_arm'
        self.read_at.append(self.now)
        return self.readings.pop(0)


SILENT_BOARD_READS = (
    _link(CanState.ERROR_ACTIVE, 1000),
    _link(CanState.ERROR_PASSIVE, 1003, 11),
    _link(CanState.ERROR_PASSIVE, 1003, 11),
)


@pytest.mark.parametrize(
    ('calls', 'reads'), [([1.0, 2.0, 2.5, 3.0], [0.0, 2.0, 3.0]), ([5.0, 5.5, 6.0], [0.0, 5.0, 6.0])], ids=str
)
def test_a_stop_diagnosis_reads_the_link_at_the_stop_and_1_s_before_and_at_3_s_after_it_or_later(
    monkeypatch, caplog, calls, reads
):
    """A first poll later than 3 s after the stop, as after a long power-off, still reads 1 s apart. A poll after the
    kind reads nothing and gives the same kind."""
    caplog.set_level(logging.INFO)
    link = FakeLinkReads(*SILENT_BOARD_READS)
    monkeypatch.setattr(chain_log, 'read_link', link.read)
    diagnosis = chain_log.StopDiagnosis.begin('can_arm', 0.0)
    kinds = []
    for now in [*calls, 9.0]:
        link.now = now
        kinds.append(diagnosis.poll(now))

    assert kinds == [None] * (len(calls) - 1) + [ChainStopKind.SILENT_BOARD] * 2
    assert link.read_at == reads
    assert _chain_log_lines(caplog) == [
        f'CAN chain can_arm stopped: SILENT_BOARD, {reads[-1]:.1f} s after the stop. The link at the stop: '
        'ERROR_ACTIVE, tx_packets 1000, 0 queued; 1.0 s before: ERROR_PASSIVE, tx_packets 1003, 11 queued; now: '
        'ERROR_PASSIVE, tx_packets 1003, 11 queued'
    ]


def test_a_stopped_chain_puts_the_kind_of_the_stop_on_the_state_and_the_grip_3_s_after_it(world, rig, monkeypatch):
    """The console runs the driver in another process, so the kind crosses it in the cause of the fault."""
    link = FakeLinkReads(*SILENT_BOARD_READS)
    monkeypatch.setattr(chain_log, 'read_link', link.read)
    rig.driver._channel = 'can_arm'
    rig.raise_arm()
    rig.vendor.stop_loop()
    rig.tick(2.9)
    _assert_chain_stop_on_the_state_and_the_grip(rig)
    assert _last(rig.states).__cause__.kind is None
    emitted = len(rig.states.emitted), len(rig.grips.emitted)

    rig.tick(0.2)

    assert (len(rig.states.emitted), len(rig.grips.emitted)) == (emitted[0] + 1, emitted[1] + 1)
    for emitter in (rig.states, rig.grips):
        error = pickle.loads(pickle.dumps(_last(emitter)))
        assert isinstance(error, DeviceFault) and error.kind is FaultKind.E_STOP
        assert 'Its CAN board sends nothing and holds frames' in str(error)
        assert isinstance(error.__cause__, yam.ChainStopped)
        assert error.__cause__.kind is ChainStopKind.SILENT_BOARD
    move = _sync_caller(world, rig)(command.JointPosition(PARK))
    rig.tick()
    with pytest.raises(DeviceFault, match='Its CAN board sends nothing'):
        move.result()
    rig.tick(30)
    assert (len(rig.states.emitted), len(rig.grips.emitted)) == (emitted[0] + 1, emitted[1] + 1)


def test_each_fault_of_a_stopped_chain_names_the_can_link_of_the_chain(world, rig, monkeypatch):
    """A reset of the CAN board of the arm takes the link. The fault crosses to another process."""
    monkeypatch.setattr(chain_log, 'read_link', FakeLinkReads(*SILENT_BOARD_READS).read)
    rig.driver._channel = 'can_arm'
    rig.raise_arm()
    rig.vendor.stop_loop()
    rig.tick(2.9)
    at_the_stop = pickle.loads(pickle.dumps(_last(rig.states)))
    rig.tick(0.2)
    diagnosed = pickle.loads(pickle.dumps(_last(rig.states)))

    stops = [fault.__cause__ for fault in (at_the_stop, diagnosed)]
    assert [(stop.link, stop.kind) for stop in stops] == [('can_arm', None), ('can_arm', ChainStopKind.SILENT_BOARD)]
    assert [str(stop) for stop in stops] == [yam._MOTORS_SILENT] * 2


class FakeDmBus:
    """A CAN bus under i2rt's own CAN interface. Each DM motor answers a frame to it with ``status`` and fixed readings,
    a clear of its error sets its status to DISABLED, and an enable turns DISABLED to NORMAL. A motor in ``silent``
    answers nothing. ``error_frames`` follow the next answer."""

    def __init__(self, can, statuses: dict[int, int]):
        self.can = can
        self.statuses = statuses
        self.silent = set()
        self.error_frames = []
        self.frames = []
        self.channel_info = 'can_arm'
        self.control_frames = 0

    def send(self, message, timeout=None):
        motor_id = message.arbitration_id
        if motor_id in self.silent:
            return
        if list(message.data) == DM_CLEAR_ERROR:
            self.statuses[motor_id] = 0x0
            return
        if list(message.data) == DM_ENABLE:
            self.statuses[motor_id] = self.statuses[motor_id] or 0x1
        else:
            self.control_frames += 1
        # position, speed and torque at the middle of their ranges, which reads about 0 for each
        data = [self.statuses[motor_id] << 4 | motor_id, 0x80, 0x00, 0x80, 0x08, 0x00, 35, 37]
        self.frames.append(self.can.Message(arbitration_id=motor_id + 16, data=data, is_extended_id=False))
        for classes, error in self.error_frames:
            self.frames.append(self.can.Message(arbitration_id=classes, data=error, is_error_frame=True))
        self.error_frames.clear()

    def recv(self, timeout=None):
        return self.frames.pop(0) if self.frames else None


class FakeRateRecorder(contextlib.nullcontext):
    """Stands for i2rt's rate recorder of the control loop."""

    def track(self):
        pass


def _i2rt_chain_on_bus(bus):
    """i2rt's CAN motor chain over a DM4340 and a DM4310, with i2rt's own CAN interface over ``bus``."""
    from i2rt.motor_drivers import dm_driver, utils  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    interface = object.__new__(dm_driver.DMSingleMotorCanInterface)
    interface.__dict__.update(
        control_mode=dm_driver.ControlMode.MIT,
        cmd_idoffset=dm_driver.ControlMode.get_id_offset(dm_driver.ControlMode.MIT),
        receive_mode=utils.ReceiveMode.p16,
        name='can_arm',
        bus=bus,
        use_buffered_reader=False,
    )
    chain = object.__new__(dm_driver.DMChainCanInterface)
    chain.__dict__.update(
        motor_list=[[1, 'DM4340'], [2, 'DM4310']],
        channel='can_arm',
        motor_direction=np.array([-1.0, 1.0]),
        motor_offset=np.array([0.5, 0.0]),
        motor_interface=interface,
        commands=[dm_driver.MotorCmd(pos=0.1, kp=20.0, kd=1.0, torque=0.2) for _ in range(2)],
        command_lock=threading.Lock(),
        state_lock=threading.Lock(),
        enable_auto_recovery=False,
        same_bus_device_driver=None,
        absolute_positions=None,
        _report_interval=10.0,
        _rate_recorder=FakeRateRecorder(),
    )
    return chain


@pytest.mark.extra('yam')
def test_the_open_log_reads_the_enable_answers_of_i2rt(monkeypatch, caplog):
    """The open log wraps private members of i2rt's chain and reads the replies of i2rt's ``motor_on``, so an i2rt
    that changes either fails here."""
    import can  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    from i2rt.motor_drivers import dm_driver  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    monkeypatch.setattr(dm_driver.DMChainCanInterface, '_motor_on', dm_driver.DMChainCanInterface._motor_on)
    monkeypatch.setattr('time.sleep', lambda seconds: None)
    caplog.set_level(logging.INFO)
    chain_log.log_status_at_open(dm_driver.DMChainCanInterface)
    _i2rt_chain_on_bus(FakeDmBus(can, {1: 0x1, 2: 0xD}))._motor_on()
    assert _chain_log_lines(caplog) == [
        'Motor 2 of CAN chain can_arm answers its enable with 0xd LOST_COMMUNICATION; i2rt clears the error and '
        'enables it again until it answers 0x1 NORMAL',
        'CAN chain can_arm opened. Each motor answered its enable with: 1 0x1 NORMAL; '
        '2 0xd LOST_COMMUNICATION, 0x1 NORMAL',
    ]
    assert logging.getLogger().level == logging.INFO


@pytest.mark.extra('yam')
def test_the_snapshots_read_the_control_loop_of_i2rt(monkeypatch, reporter, caplog):
    """The snapshots wrap private members of i2rt's chain and its CAN interface, so an i2rt that changes either fails
    here. The silent motor watch still sees the motor that stops answering."""
    import can  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    monkeypatch.setattr('time.sleep', lambda seconds: None)
    bus = FakeDmBus(can, {1: 0x1, 2: 0x1})
    chain = _i2rt_chain_on_bus(bus)
    chain.running = True
    chain_log.record_faults(chain)
    silent = yam._watch_for_silent_motors(chain)
    send = bus.send

    def send_then_go_silent(message, timeout=None):
        send(message, timeout)
        if bus.control_frames == 20:
            bus.error_frames.append(NO_ACK_FRAME)
        if bus.control_frames == 60:
            bus.silent.add(2)

    bus.send = send_then_go_silent
    with pytest.raises(AssertionError, match='motor 2'):
        chain._set_torques_and_update_state()
    assert silent.is_set()
    reporter.run()

    error_line, timeout, _, fault, _ = _chain_log_lines(caplog)
    assert error_line == NO_ACK_LINE
    header, motor_1, motor_2, _, *rows = timeout.splitlines()
    assert header.startswith(
        'CAN chain can_arm, snapshot at the first motor timeout (motor 2): tx_packets None, 1 error frames since the '
        'open, '
    )
    for motor, line in (('1 DM4340', motor_1), ('2 DM4310', motor_2)):
        assert line.startswith(f'  motor {motor}: last reply ')
        assert line.split(' ms ago, ')[1].startswith('status 0x1 NORMAL; newest tick: MOS 35 C, rotor 37 C, kp 20, ')
    newest = [float(value) for motor in rows[-1].split(' | ')[1:] for value in motor.split()]
    # q q_cmd dq tau tau_cmd of each motor in the joint frame, to the resolution of the DM reply
    np.testing.assert_allclose(newest, [0.5, 0.1, 0.0, 0.0, 0.2, 0.0, 0.1, 0.0, 0.0, 0.2], atol=0.02)
    assert fault.splitlines()[0].startswith('CAN chain can_arm, snapshot at the chain fault: ')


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
    from i2rt.robots import motor_chain_robot  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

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


@pytest.mark.extra('yam')
def test_i2rt_finds_no_stall_in_an_uncapped_close_before_the_fingers_meet_the_object(monkeypatch):
    """i2rt's limiter replaces the gripper target once it finds a stall."""
    motors = _i2rt_alone(monkeypatch, CHAIN_CLOSED)
    contact = motors.at_object.index(True)
    targets = np.stack(motors.commands)[:, 1, 6]
    assert np.all(targets[:contact] == 0.0)
    assert np.any(targets[contact:] != 0.0)


@pytest.mark.extra('yam')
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


@pytest.mark.extra('yam')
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


@pytest.mark.extra('yam')
def test_the_gripper_force_cap_leaves_the_commands_of_the_arm_motors_alone(monkeypatch):
    _, capped = _squeeze(monkeypatch, SQUEEZE_CAP_N)
    _, plain = _squeeze(monkeypatch, None)
    assert np.max(plain.closing_torques()) > _gripper_torque_nm(SQUEEZE_CAP_N)
    np.testing.assert_array_equal(np.stack(capped.commands)[:, :, :6], np.stack(plain.commands)[:, :, :6])


@pytest.mark.extra('yam')
def test_a_gripper_force_cap_of_zero_sends_the_commands_of_i2rt(monkeypatch):
    _, zero = _squeeze(monkeypatch, 0.0)
    plain, motors = _gripper_chain(monkeypatch)
    _run(plain, motors, CHAIN_CLOSED, seconds=1.0)
    np.testing.assert_array_equal(np.stack(zero.commands), np.stack(motors.commands))


@pytest.mark.extra('yam')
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


@pytest.mark.extra('yam')
def test_with_no_grasp_tuning_a_lower_gripper_force_cap_closes_on_nothing_slower_and_no_cap_closes_fastest(monkeypatch):
    """The driver caps the closing torque at the state of the last reply, and the motor runs ahead of that state. So
    the position torque falls as the close speeds up, and a lower cap stops the close at a lower speed."""
    close_s = [_free_close_s(monkeypatch, cap_n) for cap_n in (5.0, 10.0, SQUEEZE_CAP_N, None)]
    assert np.all(np.diff(close_s) < 0), close_s


@pytest.mark.extra('yam')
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


@pytest.mark.extra('yam')
@pytest.mark.parametrize('past_rad', [0.03, 0.1, 0.25])
def test_after_a_touch_the_hold_force_caps_a_close_to_a_request_a_little_past_the_object(monkeypatch, past_rad):
    """The target reaches the request before the fingers meet the object. At 0.03 rad past the object, the fingers meet
    it with less than the touch effort."""
    chain, motors = _gripper_chain(monkeypatch)
    _opened_by_a_driver(chain, SQUEEZE_CAP_N, DEFAULT_GRASP)
    _run(chain, motors, (OBJECT_AT_RAD - past_rad) / GRIPPER_OPEN_RAD, seconds=1.0)
    contact = motors.at_object.index(True)
    assert np.max(motors.closing_torques()[contact + 1 :]) <= _gripper_torque_nm(SQUEEZE_CAP_N) + 1e-9


@pytest.mark.extra('yam')
@pytest.mark.parametrize('stroke_s', [8.0, 32.0])
def test_after_a_touch_the_hold_force_caps_a_slow_close(monkeypatch, stroke_s):
    """The fingers meet the object with less than the touch effort, and the motor stands. Then i2rt's limiter finds a
    stall, and its target falls behind the target that the grasp sent and moves on."""
    start_at = OBJECT_AT_RAD + 0.1
    chain, motors = _gripper_chain(monkeypatch, start_at=start_at)
    _opened_by_a_driver(chain, SQUEEZE_CAP_N, DEFAULT_GRASP)
    grip = start_at / GRIPPER_OPEN_RAD
    for _ in range(round(1.5 / motors.STEP_S)):
        grip = max(CHAIN_CLOSED, grip - motors.STEP_S / stroke_s)
        chain.command_joint_pos(np.append(ARM_TARGET, grip))
        chain.update()
    contact, stall = motors.at_object.index(True), motors.first_stall_step()
    assert stall is not None, 'the close did not reach the stall of i2rt'
    assert np.max(motors.closing_torques()[contact + 1 :]) <= _gripper_torque_nm(SQUEEZE_CAP_N) + 1e-9


@pytest.mark.extra('yam')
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
    assert np.max(np.delete(closing, contact)) <= hold_nm + 1e-9
    assert closing[-1] == pytest.approx(hold_nm)


@pytest.mark.extra('yam')
def test_a_close_again_after_a_hold_limits_the_launch_and_hold_torques(monkeypatch):
    chain, motors = _squeeze(monkeypatch, SQUEEZE_CAP_N, DEFAULT_GRASP)
    _run(chain, motors, (OBJECT_AT_RAD + 0.1) / GRIPPER_OPEN_RAD, seconds=0.1)
    again = len(motors.asked)
    _run(chain, motors, CHAIN_CLOSED, seconds=1.0)
    _assert_launch_and_hold_torques(motors, again)


@pytest.mark.extra('yam')
@pytest.mark.parametrize('away_rad', [0.005, 0.02, 0.2])
def test_a_first_close_near_an_object_limits_the_launch_and_hold_torques(monkeypatch, away_rad):
    chain, motors = _gripper_chain(monkeypatch, start_at=OBJECT_AT_RAD + away_rad)
    _opened_by_a_driver(chain, SQUEEZE_CAP_N, DEFAULT_GRASP)
    _run(chain, motors, CHAIN_CLOSED, seconds=1.0)
    _assert_launch_and_hold_torques(motors)


@pytest.mark.extra('yam')
def test_the_grasp_leaves_the_commands_of_the_arm_motors_alone(monkeypatch):
    _, held = _squeeze(monkeypatch, SQUEEZE_CAP_N, DEFAULT_GRASP)
    plain = _i2rt_alone(monkeypatch, CHAIN_CLOSED)
    np.testing.assert_array_equal(np.stack(held.commands)[:, :, :6], np.stack(plain.commands)[:, :, :6])


@pytest.mark.extra('yam')
@pytest.mark.parametrize('cap_n', [None, 0.0])
def test_with_no_gripper_force_cap_i2rt_holds_an_object_with_its_own_force_limit(monkeypatch, cap_n):
    _, motors = _squeeze(monkeypatch, cap_n, DEFAULT_GRASP)
    assert motors.first_stall_step() is not None, 'the squeeze did not reach the stall of i2rt'
    hold_nm = _gripper_torque_nm(I2RT_GRIPPER_FORCE_LIMIT_N)
    assert motors.closing_torques()[-1] == pytest.approx(hold_nm, rel=0.02)


@pytest.mark.extra('yam')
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


# i2rt's control loop runs at 125 to 180 Hz on a rig. At these periods a step of the target ramp makes the motor
# report more than the touch effort.
RIG_STEP_S = [0.0057, 0.008]
PEN_AT_RAD = 0.4  # where the fingers meet a pen


@pytest.mark.extra('yam')
@pytest.mark.parametrize('step_s', [GripperMotors.STEP_S, *RIG_STEP_S])
@pytest.mark.parametrize('rate', [1.0, 2.0])
def test_a_gripper_closes_on_nothing_in_about_a_stroke_over_its_close_rate(monkeypatch, rate, step_s):
    monkeypatch.setattr(GripperMotors, 'STEP_S', step_s)
    tuning = dataclasses.replace(DEFAULT_GRASP, close_rate_per_s=rate)
    closed_s = _free_close_s(monkeypatch, SQUEEZE_CAP_N, tuning)
    assert (1 - FREE_CLOSE_REL_TOL) / rate <= closed_s <= (1 + FREE_CLOSE_REL_TOL) / rate + tuning.launch_s


@pytest.mark.extra('yam')
@pytest.mark.parametrize('step_s', RIG_STEP_S)
@pytest.mark.parametrize('object_at', [PEN_AT_RAD, OBJECT_AT_RAD])
def test_at_the_update_period_of_a_rig_a_gripper_closes_on_an_object_and_holds_it_with_the_hold_force(
    monkeypatch, object_at, step_s
):
    monkeypatch.setattr(GripperMotors, 'STEP_S', step_s)
    chain, motors = _gripper_chain(monkeypatch, stop_at=object_at)
    _opened_by_a_driver(chain, SQUEEZE_CAP_N, DEFAULT_GRASP)
    _run(chain, motors, CHAIN_CLOSED, seconds=2.0)
    assert any(motors.at_object), 'the fingers did not meet the object'
    contact = motors.at_object.index(True)
    stroke_s = (GRIPPER_OPEN_RAD - object_at) / (DEFAULT_GRASP.close_rate_per_s * GRIPPER_OPEN_RAD)
    assert contact * step_s <= (1 + FREE_CLOSE_REL_TOL) * stroke_s + DEFAULT_GRASP.launch_s
    closing = motors.closing_torques()
    assert np.min(closing) >= 0.0, 'the gripper motor was asked to open'
    np.testing.assert_allclose(closing[contact + 1 :], _gripper_torque_nm(SQUEEZE_CAP_N))


@pytest.mark.extra('yam')
@pytest.mark.parametrize('step_s', [GripperMotors.STEP_S, *RIG_STEP_S])
def test_a_target_of_the_i2rt_limiter_behind_the_fingers_does_not_end_a_hold(monkeypatch, step_s):
    """i2rt's limiter takes the size of the motor effort as a closing effort. After a reading of an opening effort, its
    target can fall behind the fingers while the commanded grip stays closed."""
    monkeypatch.setattr(GripperMotors, 'STEP_S', step_s)
    chain, motors = _gripper_chain(monkeypatch, start_at=OBJECT_AT_RAD + 0.05)
    _opened_by_a_driver(chain, SQUEEZE_CAP_N, DEFAULT_GRASP)
    _run(chain, motors, CHAIN_CLOSED, seconds=0.5)
    behind_rad = 4 * DEFAULT_GRASP.open_margin_rad
    monkeypatch.setattr(chain._gripper_force_limiter, 'update', lambda state: state['current_qpos'] + behind_rad)
    motors.forget()
    _run(chain, motors, CHAIN_CLOSED, seconds=0.5)
    np.testing.assert_allclose(motors.closing_torques(), _gripper_torque_nm(SQUEEZE_CAP_N))


@pytest.mark.extra('yam')
@pytest.mark.parametrize('cap_n', [SQUEEZE_CAP_N, None])
def test_a_closing_gripper_motor_runs_not_much_faster_than_the_close_rate(monkeypatch, cap_n):
    tuning = dataclasses.replace(DEFAULT_GRASP, close_rate_per_s=2.0)
    rate_rad_s = tuning.close_rate_per_s * GRIPPER_OPEN_RAD
    assert np.max(_free_close(monkeypatch, cap_n, tuning).closing_speeds()) <= 1.05 * rate_rad_s
    assert np.max(_i2rt_alone(monkeypatch, CHAIN_CLOSED, stop_at=0.0).closing_speeds()) > 1.3 * rate_rad_s


@pytest.mark.extra('yam')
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


@pytest.mark.extra('yam')
@pytest.mark.parametrize('friction_nm, cap_n', [(0.3, LOW_HOLD_CAP_N), (0.3, 1.0), (0.4, 5.0), (0.4, LOW_HOLD_CAP_N)])
def test_a_low_hold_force_leaves_a_free_close_near_the_default_close_rate(monkeypatch, friction_nm, cap_n):
    """At 1 N, and at 5 N against 0.4 Nm of friction, the hold is near or below the friction. The launch then leaves
    the motor slow or at rest."""
    monkeypatch.setattr(GripperMotors, 'FRICTION_NM', friction_nm)
    chain, motors = _gripper_chain(monkeypatch, stop_at=0.0)
    _opened_by_a_driver(chain, cap_n, DEFAULT_GRASP)
    _assert_free_close_with_the_default_grasp(chain, motors)


@pytest.mark.extra('yam')
def test_under_a_hold_below_the_friction_a_close_that_pauses_reads_a_touch_and_stops(monkeypatch):
    """The rest cap stops the free motor short of the request where it pauses. That stop reads as a stop at an
    object, and the touch holds the motor until the request opens."""
    monkeypatch.setattr(GripperMotors, 'FRICTION_NM', 0.4)
    chain, motors = _gripper_chain(monkeypatch, stop_at=0.0)
    _opened_by_a_driver(chain, 5.0, DEFAULT_GRASP)
    _run(chain, motors, 0.5, seconds=1.0)
    paused_at = motors.pos[6]
    _run(chain, motors, CHAIN_CLOSED, seconds=1.0)
    assert motors.pos[6] == pytest.approx(paused_at)


HOLD_NM = DEFAULT_GRASP.touch_effort_nm / 2
# The torque that the longest step of the target ramp adds to the next reading
LONGEST_STEP_NM = GRIPPER_KP * DEFAULT_GRASP.close_rate_per_s * GRIPPER_OPEN_RAD * MAX_GRASP_STEP_S
# past the touch effort and the torque of a target step; a closing effort is negative
TOUCHING_EFFORT_NM = -2 * DEFAULT_GRASP.touch_effort_nm - LONGEST_STEP_NM
BELOW_TOUCH_EFFORT_NM = -0.9 * DEFAULT_GRASP.touch_effort_nm
# a close at the close rate; a closing speed is negative
CLOSING_DQ = -DEFAULT_GRASP.close_rate_per_s * GRIPPER_OPEN_RAD


def _grasp(tuning: GraspTuning = DEFAULT_GRASP) -> Grasp:
    return Grasp(tuning, closing_sign=-1.0, stroke_rad=GRIPPER_OPEN_RAD, max_step_s=MAX_GRASP_STEP_S)


def _target(
    grasp: Grasp, now: float, q: float, dq: float, request: float, effort: float, damping: float = 0.0
) -> float:
    """The target of ``grasp`` for a request that closes the gripper."""
    target = grasp.target(now, q, dq, request, effort, GRIPPER_KP, damping, HOLD_NM)
    assert target is not None, 'the request does not close the gripper'
    return target


def _asked_nm(grasp: Grasp, now: float, effort: float = 0.0, request: float = 0.0, dq: float = 0.0) -> float:
    """The closing torque that the P-D loop asks for at the target of ``grasp``, with the motor at the object."""
    return -GRIPPER_KP * (_target(grasp, now, OBJECT_AT_RAD, dq, request, effort) - OBJECT_AT_RAD)


def _touch(grasp: Grasp, now: float, request: float = 0.0) -> float:
    """Give ``grasp`` two new readings of a touch, at ``now`` and one ``STEP_S`` later. Return the closing torque that
    it asks for after the second."""
    _asked_nm(grasp, now, TOUCHING_EFFORT_NM, request)
    return _asked_nm(grasp, now + GripperMotors.STEP_S, 1.1 * TOUCHING_EFFORT_NM, request)


def _held_grasp() -> tuple[Grasp, float]:
    """A grasp that holds the object after a touch, and the time of the touch."""
    grasp = _grasp()
    _asked_nm(grasp, 0.0)
    touched = (LAUNCH_STEPS + 1) * GripperMotors.STEP_S
    assert _touch(grasp, touched) == pytest.approx(HOLD_NM)
    return grasp, touched + GripperMotors.STEP_S


def _close_after(grasp: Grasp, now: float, request: float) -> list[float]:
    """Send ``request`` to ``grasp`` at ``now``. Then close for longer than a launch at the close rate, with an effort
    below the touch effort, and return the closing torques of that close."""
    grasp.target(now, OBJECT_AT_RAD, 0.0, request, 0.0, GRIPPER_KP, 0.0, HOLD_NM)
    steps = range(1, LAUNCH_STEPS + 5)
    return [_asked_nm(grasp, now + step * GripperMotors.STEP_S, -HOLD_NM, dq=CLOSING_DQ) for step in steps]


def test_a_grasp_keeps_its_hold_when_the_request_falls_a_little_behind_the_motor():
    grasp, touched = _held_grasp()
    closing = _close_after(grasp, touched + GripperMotors.STEP_S, OBJECT_AT_RAD + 0.001)
    assert max(closing) <= HOLD_NM + 1e-9


def test_a_request_well_behind_the_motor_ends_the_hold():
    grasp, touched = _held_grasp()
    closing = _close_after(grasp, touched + GripperMotors.STEP_S, OBJECT_AT_RAD + 0.1)
    assert closing[-1] > HOLD_NM + 1e-9


def test_a_closing_effort_in_the_launch_does_not_read_as_a_touch():
    grasp = _grasp()
    _asked_nm(grasp, 0.0)
    _asked_nm(grasp, DEFAULT_GRASP.launch_s / 2, TOUCHING_EFFORT_NM)
    after_launch = (LAUNCH_STEPS + 1) * GripperMotors.STEP_S
    assert _asked_nm(grasp, after_launch, 1.1 * TOUCHING_EFFORT_NM) > HOLD_NM + 1e-9
    assert _touch(grasp, after_launch + GripperMotors.STEP_S) == pytest.approx(HOLD_NM)


def test_a_hold_lets_a_motor_close_on_at_speed_and_caps_it_at_the_reading_that_shows_it_stopped():
    """An object that slips out lets the fingers close on until they meet the next object."""
    grasp, now = _held_grasp()
    closing = []
    for dq in [CLOSING_DQ] * 100 + [0.0] * 100:
        now += GripperMotors.STEP_S
        target = _target(grasp, now, OBJECT_AT_RAD, dq, 0.0, -HOLD_NM, damping=-GRIPPER_KD * dq)
        closing.append(-GRIPPER_KP * (target - OBJECT_AT_RAD))
    assert closing[99] == pytest.approx(HOLD_NM - GRIPPER_KD * CLOSING_DQ, rel=0.02)
    assert max(closing[100:]) <= HOLD_NM + 1e-9


def _closing_in_a_hold(positions: np.ndarray, effort: float, requests: np.ndarray | None = None) -> np.ndarray:
    """The closing torques of a grasp that holds the object, while the motor goes through ``positions`` at ``effort``,
    one per ``STEP_S``. The requests are one per position; None requests the closed gripper."""
    grasp, touched = _held_grasp()
    requests = np.zeros(len(positions)) if requests is None else requests
    speeds = np.diff(positions, prepend=positions[0]) / GripperMotors.STEP_S
    times = touched + GripperMotors.STEP_S * np.arange(1, len(positions) + 1)
    targets = [_target(grasp, *reading, effort) for reading in zip(times, positions, speeds, requests, strict=True)]
    return -GRIPPER_KP * (np.array(targets) - positions)


FREE_CLOSE_STEPS = round(DEFAULT_GRASP.free_close_s / GripperMotors.STEP_S)
# The way of a motor in two free closes, at 1 rad/s: a free motor closes about as fast under the hold cap
CLOSE_ON_RAD = GripperMotors.STEP_S * np.arange(2 * FREE_CLOSE_STEPS)
LOW_EFFORT_NM = -0.25 * HOLD_NM


def test_a_motor_that_closes_on_in_a_hold_with_a_low_effort_passes_the_hold_again():
    assert max(_closing_in_a_hold(OBJECT_AT_RAD - CLOSE_ON_RAD, LOW_EFFORT_NM)) > HOLD_NM + 1e-9


def test_a_motor_that_closes_on_in_a_hold_with_more_than_a_low_effort_stays_under_the_hold():
    """The object gives way under a load."""
    effort = -(DEFAULT_GRASP.free_effort_share + 0.1) * HOLD_NM
    assert max(_closing_in_a_hold(OBJECT_AT_RAD - CLOSE_ON_RAD, effort)) <= HOLD_NM + 1e-9


def test_a_motor_that_closes_again_to_where_an_object_pushed_it_back_stays_under_the_hold():
    assert max(_closing_in_a_hold(OBJECT_AT_RAD + CLOSE_ON_RAD[::-1], LOW_EFFORT_NM)) <= HOLD_NM + 1e-9


def test_a_request_that_asks_for_less_than_the_hold_and_then_closes_further_stays_under_the_hold():
    """The low effort comes from the request, so it does not show that the object is away."""
    positions = OBJECT_AT_RAD - CLOSE_ON_RAD
    requests = positions - 0.5 * HOLD_NM / GRIPPER_KP
    requests[-FREE_CLOSE_STEPS + 1 :] = 0.0
    assert max(_closing_in_a_hold(positions, LOW_EFFORT_NM, requests)) <= HOLD_NM + 1e-9


def _after_a_launch() -> tuple[Grasp, float]:
    """A grasp that closed for one launch with the motor at rest at the object, and the time of its first update after
    the launch."""
    grasp = _grasp()
    for i in range(LAUNCH_STEPS + 1):
        _asked_nm(grasp, i * GripperMotors.STEP_S)
    return grasp, (LAUNCH_STEPS + 1) * GripperMotors.STEP_S


def test_one_reading_of_a_touch_reads_no_touch():
    """One reading can catch the motor in the jolt of a target step."""
    grasp, now = _after_a_launch()
    step = GripperMotors.STEP_S
    assert _asked_nm(grasp, now, TOUCHING_EFFORT_NM) > HOLD_NM + 1e-9
    assert _asked_nm(grasp, now + step, BELOW_TOUCH_EFFORT_NM) > HOLD_NM + 1e-9
    assert _asked_nm(grasp, now + 2 * step, 1.1 * TOUCHING_EFFORT_NM) > HOLD_NM + 1e-9
    assert _asked_nm(grasp, now + 3 * step, TOUCHING_EFFORT_NM) == pytest.approx(HOLD_NM)


def test_a_reply_read_again_is_one_reading():
    """i2rt's control loop can update faster than its CAN loop replies, and then reads the last reply again."""
    grasp, now = _after_a_launch()
    step = GripperMotors.STEP_S
    assert _asked_nm(grasp, now, TOUCHING_EFFORT_NM) > HOLD_NM + 1e-9
    assert _asked_nm(grasp, now + step, TOUCHING_EFFORT_NM) > HOLD_NM + 1e-9
    assert _asked_nm(grasp, now + 2 * step, 1.1 * TOUCHING_EFFORT_NM) == pytest.approx(HOLD_NM)


def test_a_reading_that_repeats_for_more_updates_than_a_reread_reads_a_touch():
    """A motor that stands against a rigid object can give the same reading in each new reply."""
    grasp, now = _after_a_launch()
    closing = [_asked_nm(grasp, now + i * GripperMotors.STEP_S, TOUCHING_EFFORT_NM) for i in range(4)]
    assert closing[-1] == pytest.approx(HOLD_NM)


@pytest.mark.parametrize('step_s', RIG_STEP_S)
def test_the_effort_that_a_step_of_the_target_adds_reads_no_touch(step_s):
    """A free motor reports its friction and the torque of the last target step, which passes the touch effort at the
    update period of a rig."""
    grasp = _grasp()
    asked, efforts = 0.0, [0.0]
    # The target stays short of the request, so it does not rest
    for i in range(round((DEFAULT_GRASP.launch_s + 0.1) / step_s)):
        last, asked = asked, _asked_nm(grasp, i * step_s, efforts[-1], dq=CLOSING_DQ)
        efforts.append(-(GripperMotors.FRICTION_NM + asked - last))
    assert asked > HOLD_NM + 1e-9
    assert -efforts[-1] > DEFAULT_GRASP.touch_effort_nm


def test_a_close_that_pauses_and_goes_on_reads_its_new_launch_as_no_touch():
    grasp, step = _grasp(), GripperMotors.STEP_S
    q, now, paused_at = GRIPPER_OPEN_RAD, 0.0, GRIPPER_OPEN_RAD - 1.0
    while q > paused_at:
        q = _target(grasp, now, q, CLOSING_DQ, paused_at, 0.0)  # the fingers follow the target
        now += step
    for _ in range(round(1.0 / step)):
        grasp.target(now, q, 0.0, paused_at, 0.0, GRIPPER_KP, 0.0, HOLD_NM)
        now += step
    asked = 0.0
    for i in range(LAUNCH_STEPS + 5):
        # the effort peak of a launch from rest in two new readings, then a free close slower than the target
        effort, dq = ((1 + 0.1 * i) * TOUCHING_EFFORT_NM, 0.0) if i < 2 else (0.0, CLOSING_DQ / 2)
        q += dq * step
        asked = -GRIPPER_KP * (_target(grasp, now, q, dq, 0.0, effort) - q)
        now += step
    assert asked > HOLD_NM + 1e-9


def test_the_grasp_reads_a_touch_while_the_target_rests():
    """The target can reach a request a little past the object before the fingers meet the object. The request can
    then fall a little behind the fingers."""
    grasp, step = _grasp(), GripperMotors.STEP_S
    past_object = OBJECT_AT_RAD - 0.01
    for i in range(LAUNCH_STEPS + 5):
        _asked_nm(grasp, i * step, request=past_object)
    touched = (LAUNCH_STEPS + 5) * step
    assert _touch(grasp, touched, request=OBJECT_AT_RAD + 0.001) <= HOLD_NM + 1e-9
    closing = _close_after(grasp, touched + 2 * step, request=0.0)
    assert max(closing) <= HOLD_NM + 1e-9


def test_a_target_that_rests_before_a_touch_asks_for_the_hold_or_less_at_any_motor_speed():
    """The speed in a reply can show the motor still moving after it stopped."""
    grasp, now = _grasp(), 0.0
    past_object = OBJECT_AT_RAD - 2 * HOLD_NM / GRIPPER_KP  # the P-D loop asks for twice the hold at this target
    while grasp.target(now, OBJECT_AT_RAD, CLOSING_DQ, past_object, 0.0, GRIPPER_KP, 0.0, HOLD_NM) != past_object:
        now += GripperMotors.STEP_S
        assert now < 1.0, 'the target did not reach the request'
    steps = range(1, 3 * LAUNCH_STEPS)
    closing = [_asked_nm(grasp, now + i * GripperMotors.STEP_S, request=past_object, dq=CLOSING_DQ) for i in steps]
    assert max(closing) <= HOLD_NM + 1e-9


REQUEST_STEP_S = 0.066  # a policy gives a new request about 15 times per second


@pytest.mark.parametrize('step_s', RIG_STEP_S)
def test_a_request_that_closes_in_steps_passes_the_hold_no_more_after_a_launch_that_pressed_the_object(step_s: float):
    """The target reaches each request before the grasp reads a touch, so the next request starts a launch. The fingers
    swing on the object: no reading shows a motor that stands, and no two readings in a row pass the touch effort."""
    grasp = _grasp()
    q, now, request = OBJECT_AT_RAD + 0.5, 0.0, OBJECT_AT_RAD - 0.1
    while q > OBJECT_AT_RAD:
        q = max(OBJECT_AT_RAD, _target(grasp, now, q, CLOSING_DQ, request, 0.0))  # the fingers follow the target
        now += step_s
    closing = []
    for i in range(round(1.0 / step_s)):
        swing = 1.0 if i % 2 else -1.0
        q, effort = OBJECT_AT_RAD + 0.01 * swing, -HOLD_NM * (1 + swing)  # the mean effort is the hold
        target = _target(grasp, now, q, 2.0 * swing, request - 0.03 * (i * step_s // REQUEST_STEP_S), effort)
        closing.append(-GRIPPER_KP * (target - q))
        now += step_s
    pressed = round((REQUEST_STEP_S + DEFAULT_GRASP.launch_s) / step_s) + 1
    assert max(closing[pressed:]) <= HOLD_NM + 1e-9


class LateGrip(NamedTuple):
    """The position and the closing torque of a gripper motor at each command."""

    q: np.ndarray
    closing_nm: np.ndarray


def _grip_of_a_late_motor(requests: list[float], step_s: float, object_nm_per_rad: float = 10.0) -> LateGrip:
    """The grip of a motor that gets one command per ``step_s`` and per request. The motor starts near an object that
    pushes back with ``object_nm_per_rad``, and follows the default grasp under ``SQUEEZE_CAP_N``."""
    # Fitted to a real gripper: the torque comes 8 ms late and the speed in a reply 4 ms, each as a first-order lag. A
    # command uses the reply before the last one.
    torque_lag_s, speed_lag_s, inertia, friction_nm = 0.008, 0.004, 1.7e-3, 0.07
    loop_s, cap_nm = GripperMotors.LOOP_S, _gripper_torque_nm(SQUEEZE_CAP_N)
    grasp = _grasp()
    q, dq, reported_dq, torque = OBJECT_AT_RAD + 0.3, 0.0, 0.0, 0.0
    replies, positions, closing = [(q, dq, torque)] * 2, [], []
    for i, request in enumerate(requests):
        seen_q, seen_dq, effort = replies[-2]
        target = grasp.target(i * step_s, seen_q, seen_dq, request, effort, GRIPPER_KP, -GRIPPER_KD * seen_dq, cap_nm)
        assert target is not None, 'the request does not close the gripper'
        replies.append((q, reported_dq, torque))
        positions.append(q)
        closing.append(-torque)
        for _ in range(round(step_s / loop_s)):
            torque += (GRIPPER_KP * (target - q) - GRIPPER_KD * dq - torque) * loop_s / torque_lag_s
            push = torque + object_nm_per_rad * max(0.0, OBJECT_AT_RAD - q)
            stopping = push + dq * inertia / loop_s  # the friction that stops the motor in this step
            dq += (push - np.clip(stopping, -friction_nm, friction_nm)) * loop_s / inertia
            reported_dq += (dq - reported_dq) * loop_s / speed_lag_s
            q += dq * loop_s
    return LateGrip(np.array(positions), np.array(closing))


@pytest.mark.parametrize('step_s', [1 / 140, *RIG_STEP_S])
def test_a_hold_settles_at_the_hold_force_on_a_motor_whose_torque_comes_late(step_s: float):
    grip = _grip_of_a_late_motor([0.0] * round(2.0 / step_s), step_s).closing_nm
    settled = grip[-round(0.5 / step_s) :]
    np.testing.assert_allclose(settled, _gripper_torque_nm(SQUEEZE_CAP_N), rtol=0.02)


def test_a_request_that_closes_further_in_a_hold_brings_the_hold_force_back_in_a_few_commands():
    commands, hold_nm = 200, _gripper_torque_nm(SQUEEZE_CAP_N)
    eased = OBJECT_AT_RAD - 0.06  # the soft object then takes about 60 % of the hold force
    requests = [0.0] * commands + [eased] * commands + [0.0] * commands
    held, less, again = np.split(_grip_of_a_late_motor(requests, step_s=0.005).closing_nm, 3)
    assert held[-1] == pytest.approx(hold_nm, rel=0.02)
    assert less[-1] < 0.7 * hold_nm
    assert np.min(again[3:]) > 0.8 * hold_nm
    assert again[-1] == pytest.approx(hold_nm, rel=0.02)


@pytest.mark.parametrize('object_nm_per_rad', [0.0, 0.1, 0.2])
@pytest.mark.parametrize('first_rad', [0.1, 0.2, 0.3])
def test_a_close_that_pauses_ends_after_one_false_touch_at_most(first_rad: float, object_nm_per_rad: float):
    """After the pause, a request that closes in two steps stops the free motor for one reading, which reads as a touch.
    A soft object never gets to the hold force, so it must not start a launch again and again."""
    step_s, paused_at = 1 / 140, OBJECT_AT_RAD - 0.1
    requests = [paused_at] * round(0.4 / step_s) + [paused_at - first_rad] * round(REQUEST_STEP_S / step_s)
    grip = _grip_of_a_late_motor(requests + [0.0] * round(1.0 / step_s), step_s, object_nm_per_rad)
    false_touch_s = DEFAULT_GRASP.free_close_s + DEFAULT_GRASP.launch_s
    free_close_s = DEFAULT_GRASP.launch_s + paused_at / GRIPPER_OPEN_RAD / DEFAULT_GRASP.close_rate_per_s
    closed = len(requests) + round((false_touch_s + (1 + FREE_CLOSE_REL_TOL) * free_close_s) / step_s)
    assert np.max(grip.q[closed:]) < 0.02 * GRIPPER_OPEN_RAD


@pytest.mark.parametrize('stand_speed_rad_s', [DEFAULT_GRASP.stand_speed_rad_s, 0.0])
def test_a_launch_against_the_friction_of_a_motor_that_never_moved_reads_no_touch(stand_speed_rad_s: float):
    """A first request too small to move the motor gives a rest, so the full close after it starts a new launch."""
    tuning = dataclasses.replace(DEFAULT_GRASP, stand_speed_rad_s=stand_speed_rad_s)
    grasp = _grasp(tuning)
    closing = [0.0]
    for i in range(3 * LAUNCH_STEPS):
        request = GRIPPER_OPEN_RAD - 0.01 if i < LAUNCH_STEPS else 0.0
        target = _target(grasp, i * GripperMotors.STEP_S, GRIPPER_OPEN_RAD, 0.0, request, -closing[-1])
        closing.append(-GRIPPER_KP * (target - GRIPPER_OPEN_RAD))
    assert max(closing) > HOLD_NM + 1e-9


def _closing_after_a_stop(launch_dq: float, tuning: GraspTuning = DEFAULT_GRASP) -> list[float]:
    """The closing torques of a close to closed that runs three launches long, with the motor at the object and an
    effort below the touch effort. The motor speed is ``launch_dq`` in the launch, and 0 after it."""
    grasp = _grasp(tuning)
    speeds = [launch_dq if i <= LAUNCH_STEPS else 0.0 for i in range(3 * LAUNCH_STEPS)]
    return [_asked_nm(grasp, i * GripperMotors.STEP_S, BELOW_TOUCH_EFFORT_NM, dq=dq) for i, dq in enumerate(speeds)]


def test_a_motor_that_stands_after_it_moved_reads_a_touch_when_it_would_pass_the_hold():
    """A slow motor meets an object with less than the touch effort."""
    assert max(_closing_after_a_stop(CLOSING_DQ)) <= HOLD_NM + 1e-9


def test_a_motor_that_never_moved_in_its_close_reads_no_touch_after_the_launch():
    """Its friction can hold it, and it then needs more than the hold to move."""
    assert _closing_after_a_stop(0.0)[-1] > HOLD_NM + 1e-9


def test_a_stand_speed_of_zero_reads_no_touch_when_the_motor_stands():
    tuning = dataclasses.replace(DEFAULT_GRASP, stand_speed_rad_s=0.0)
    assert _closing_after_a_stop(CLOSING_DQ, tuning)[-1] > HOLD_NM + 1e-9


@pytest.mark.extra('yam')
def test_an_opened_gripper_closes_again_on_nothing_near_the_default_close_rate(monkeypatch):
    chain, motors = _squeeze(monkeypatch, LOW_HOLD_CAP_N, DEFAULT_GRASP)
    assert motors.closing_torques()[-1] == pytest.approx(_gripper_torque_nm(LOW_HOLD_CAP_N))
    _run(chain, motors, CHAIN_OPEN, seconds=1.0)
    assert motors.pos[6] == pytest.approx(GRIPPER_OPEN_RAD, abs=0.05)
    motors.stop_at = 0.0
    _assert_free_close_with_the_default_grasp(chain, motors)


@pytest.mark.parametrize(
    'field',
    [
        'close_rate_per_s',
        'touch_effort_nm',
        'launch_s',
        'open_margin_rad',
        'stand_speed_rad_s',
        'pressing_share',
        'damping_lag_s',
        'free_close_s',
        'free_effort_share',
    ],
)
@pytest.mark.parametrize('value', [-1.0, math.nan, math.inf])
def test_a_grasp_tuning_value_that_is_negative_or_not_finite_is_refused(field, value):
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(DEFAULT_GRASP, **{field: value})


@pytest.mark.parametrize(
    'field',
    ['close_rate_per_s', 'touch_effort_nm', 'pressing_share', 'damping_lag_s', 'free_close_s', 'free_effort_share'],
)
def test_a_grasp_tuning_value_that_must_be_positive_is_refused_at_zero(field: str):
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(DEFAULT_GRASP, **{field: 0.0})


@pytest.mark.extra('yam')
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


@pytest.mark.extra('yam')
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


@pytest.mark.extra('yam')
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


@pytest.mark.extra('yam')
def test_the_arm_meta_names_a_gripper_force_cap_sent_during_a_blocking_move(world, monkeypatch):
    chain, motors = _gripper_chain(monkeypatch)
    motors.pos[:6] = 0.0  # at the parking pose: the open holds an arm away from it, and a held arm takes no move
    chain.update()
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


@pytest.mark.extra('yam')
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


@pytest.mark.extra('yam')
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
    assert _last(rig.arm_metas) == {
        roboarm_keys.GRAVITY_COMP_FACTOR: [1.0] * 7,
        roboarm_keys.EE_MASS: None,
        roboarm_keys.ATTACHMENTS: [],
        roboarm_keys.HEAT_LIMITS: dataclasses.asdict(yam_heat.DEFAULT_HEAT_LIMITS),
        roboarm_keys.CLIP_SELF_COLLISION: False,
        roboarm_keys.SLIDE_ALONG_SIDES: False,
        roboarm_keys.ARM_GAP: None,
        roboarm_keys.HAND_GAP: None,
        roboarm_keys.SLIDE_ALONG_OWN_LINKS: False,
    }


def test_the_arm_meta_carries_the_heat_limits_of_the_config_that_the_arm_runs_with():
    limits = []
    for config in (roboarm_cfg.yam, roboarm_cfg.yam.override(**{'heat_limits.rotor_stop_c': 80.0})):
        rig = Rig(driver=config.instantiate())
        rig.driver._connect = lambda channel, sim, compensation, vendor=rig.vendor: vendor
        rig.ready()
        limits.append(_last(rig.arm_metas)[roboarm_keys.HEAT_LIMITS])
        rig.loop.close()
    assert limits == [
        dataclasses.asdict(yam_heat.HeatLimits(rotor_stop_c=85.0, mos_stop_c=110.0, resume_c=60.0, recheck_s=60.0)),
        dataclasses.asdict(yam_heat.HeatLimits(rotor_stop_c=80.0, mos_stop_c=110.0, resume_c=60.0, recheck_s=60.0)),
    ]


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


@NEEDS_SHARED_KINEMATICS
def test_the_yambox_station_hands_its_gravity_compensation_to_both_chains(monkeypatch):
    for asked in _asked_by_channel(monkeypatch, embodiment_cfg.yam_bimanual_yambox).values():
        np.testing.assert_array_equal(asked['gravity_comp_factor'], STATION_GRAVITY_COMP)


@NEEDS_SHARED_KINEMATICS
def test_a_yambox_with_d405_cameras_gives_each_chain_the_station_fit_with_the_mass_of_a_d405_wrist_camera(
    monkeypatch: pytest.MonkeyPatch,
):
    asked = _asked_by_channel(monkeypatch, embodiment_cfg.yam_bimanual_yambox_d405)
    assert len(asked) == 2
    for chain in asked.values():
        # The yambox fit less a ZED X One GS (0.055 kg) plus a D405 (0.058 kg); the two brackets count as equal.
        assert chain['ee_mass'] == pytest.approx(STATION_EE_MASS - 0.055 + 0.058)
        np.testing.assert_array_equal(chain['gravity_comp_factor'], STATION_GRAVITY_COMP)


@NEEDS_SHARED_KINEMATICS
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


def test_a_blocking_move_that_brakes_a_capped_stream_is_timed_until_its_first_brake_command(
    world, tmp_path, monkeypatch
):
    rig = Rig(park_after_idle_s=60.0, motion=_accel_limited(12.0))
    try:
        rig.ready()
        start = YamKinematics().fk(RAISED)
        there = geom.Transform3D(start.translation + np.array([0.0, 0.40, -0.10]), start.rotation)
        _stream_poses(rig, [there] * 40)  # the stream runs up to its speed
        written_ns = _time_chain_writes(rig, monkeypatch)
        with telemetry.bind(tmp_path, 'arm', 'run'):
            answer = _sync_caller(world, rig)(command.JointPosition(RAISED))
            _until_answered(rig, answer)
            answer.result()
        [span] = _command_spans(tmp_path)
        sent = [w for w in written_ns if w >= span.start_ns]
        assert sent[0] <= span.end_ns < sent[1], 'the span did not end at the first command of the brake'
    finally:
        rig.loop.close()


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
