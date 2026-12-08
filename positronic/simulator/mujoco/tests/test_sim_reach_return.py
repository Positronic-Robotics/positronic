"""The arm of the MuJoCo panda sim back in reach after targets that it cannot reach: it moves no joint past the joint
speed limit in a tick, ramps the joint speed, and keeps its posture. A target can come as joints or as a pose."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco as mj
import numpy as np
import pytest

import pimm
from positronic import geom
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.models import bundled_panda_model
from positronic.drivers.roboarm.tests import reach_return
from positronic.simulator.mujoco.sim import MujocoSim
from positronic.tests.testing_coutils import drive_scheduler

MODEL = 'positronic/assets/mujoco/franka_table.xml'
TIMING = reach_return.Timing()
# The grip point at rest, turned about the base axis by these angles, with the grip as at rest. The base sits at the
# world origin.
HOLD_TURN_RAD, RETURN_TURN_RAD = -0.4, 0.4
FAR_XYZ = (1.2, 0.0, 0.3)
PAST_RANGE_RAD = 0.3
SAME_JOINT_RAD = 1e-6
SAME_POINT_M = 0.005
NO_SPEED_CAP = 'The panda sim moves a joint past v_max·dt in a tick'
NO_ACCELERATION_CAP = 'The panda sim has no acceleration cap'


def _speed_limits_rad_s() -> np.ndarray:
    """The joint speed limits of the panda model."""
    model = bundled_panda_model()
    urdf = ET.fromstring(model[roboarm_keys.URDF])
    speeds = {
        joint.attrib['name']: float(limit.attrib['velocity'])
        for joint in urdf.iter('joint')
        if (limit := joint.find('limit')) is not None
    }
    return np.array([speeds[name] for name in model[roboarm_keys.JOINT_NAMES]])


def _turned(rest: geom.Transform3D, turn_rad: float) -> geom.Transform3D:
    turned = geom.Rotation.from_euler([0.0, 0.0, turn_rad]).as_rotation_matrix @ rest.translation
    return geom.Transform3D(turned, rest.rotation)


class _Run:
    """The sim in ``world``, with the arm at rest."""

    def __init__(self, world: pimm.World):
        self.sim = MujocoSim(MODEL, loaders=())
        self.commands = world.pair(self.sim.commands)
        state = world.pair(self.sim.state)
        self.scheduler = world.start([self.sim])
        drive_scheduler(self.scheduler, steps=int(0.1 / self.sim.model.opt.timestep) + 10)
        self.rest = state.value.ee_pose

    def _sent(self) -> np.ndarray:
        return np.array([self.sim.data.actuator(name).ctrl.item() for name in self.sim._actuator_names])

    def stream(self, held, far, back) -> reach_return.Ticks:
        """The joints of each physics tick, from the first far target to the case end."""
        stream, start, times, sent = TIMING.stream(held, far, back), self.sim.data.time, [], []
        while self.sim.data.time - start < TIMING.duration_s:
            while stream and stream[0].at_s <= self.sim.data.time - start:
                self.commands.emit(stream.pop(0).target)
            next(self.scheduler)
            times.append(self.sim.data.time - start)
            sent.append(self._sent())
        times, sent = np.array(times), np.array(sent)
        inside = times >= TIMING.hold_s
        return reach_return.Ticks(times[inside], sent[inside])

    def grip_poses(self, q: np.ndarray) -> list[geom.Transform3D]:
        """The pose of the grip at each joints of ``q``."""
        model, data = self.sim.model, mj.MjData(self.sim.model)
        site = data.site(self.sim._gripper_site)
        poses = []
        for joints in q:
            data.qpos[self.sim._joint_qpos_ids] = joints
            mj.mj_kinematics(model, data)
            rotation = geom.Rotation.from_rotation_matrix(site.xmat.reshape(3, 3).copy())
            poses.append(geom.Transform3D(site.xpos.copy(), rotation))
        return poses


@dataclass(frozen=True)
class JointReturn:
    ticks: reach_return.Ticks
    back: np.ndarray  # the joint target back in reach


@dataclass(frozen=True)
class PoseReturn:
    ticks: reach_return.Ticks
    grips: list[geom.Transform3D]  # the grip pose at each tick
    back: geom.Transform3D  # the pose target back in reach


@pytest.fixture(scope='module')
def joint_return() -> JointReturn:
    with pimm.World(virtual_time=True) as world:
        run = _Run(world)
        held, back = run.sim._ik(_turned(run.rest, HOLD_TURN_RAD)), run.sim._ik(_turned(run.rest, RETURN_TURN_RAD))
        far = held.copy()
        far[0] = run.sim.model.joint(run.sim._joint_names[0]).range[1] + PAST_RANGE_RAD
        ticks = run.stream(*(command.JointPosition(q) for q in (held, far, back)))
    return JointReturn(ticks, back)


@pytest.fixture(scope='module')
def pose_return() -> PoseReturn:
    with pimm.World(virtual_time=True) as world:
        run = _Run(world)
        held, back = _turned(run.rest, HOLD_TURN_RAD), _turned(run.rest, RETURN_TURN_RAD)
        far = geom.Transform3D(np.array(FAR_XYZ), run.rest.rotation)
        ticks = run.stream(*(command.CartesianPosition(pose) for pose in (held, far, back)))
        grips = run.grip_poses(ticks.sent)
    return PoseReturn(ticks, grips, back)


def test_a_joint_target_return_ends_at_the_joints_back_in_reach(joint_return):
    np.testing.assert_allclose(joint_return.ticks.sent[-1], joint_return.back, atol=SAME_JOINT_RAD)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=NO_SPEED_CAP)
def test_a_joint_target_return_moves_no_joint_past_the_speed_limit_in_a_tick(joint_return):
    speeds = joint_return.ticks.speeds()
    assert np.all(np.abs(speeds) <= _speed_limits_rad_s() * (1 + reach_return.CAP_ROUNDING))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=NO_ACCELERATION_CAP)
def test_a_joint_target_return_ramps_the_joint_speed(joint_return):
    accelerations = joint_return.ticks.accelerations()
    bound = _speed_limits_rad_s() / reach_return.RAMP_S
    assert np.all(np.abs(accelerations) <= bound * (1 + reach_return.CAP_ROUNDING))


def test_the_return_into_reach_ends_at_the_pose_back_in_reach(pose_return):
    np.testing.assert_allclose(pose_return.grips[-1].translation, pose_return.back.translation, atol=SAME_POINT_M)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=NO_SPEED_CAP)
def test_the_return_into_reach_moves_no_joint_past_the_speed_limit_in_a_tick(pose_return):
    speeds = pose_return.ticks.speeds()
    assert np.all(np.abs(speeds) <= _speed_limits_rad_s() * (1 + reach_return.CAP_ROUNDING))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=NO_ACCELERATION_CAP)
def test_the_return_into_reach_ramps_the_joint_speed(pose_return):
    accelerations = pose_return.ticks.accelerations()
    bound = _speed_limits_rad_s() / reach_return.RAMP_S
    assert np.all(np.abs(accelerations) <= bound * (1 + reach_return.CAP_ROUNDING))


def test_the_return_into_reach_turns_the_grip_less_than_30_degrees(pose_return):
    turn = reach_return.largest_turn_rad([grip.rotation for grip in pose_return.grips])
    assert turn < reach_return.MAX_GRIP_TURN_RAD
