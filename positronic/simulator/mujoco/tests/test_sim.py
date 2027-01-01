"""The sim's arm under a synchronous move: it travels through the physics, and answers once it is there."""

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco as mj
import numpy as np
import pytest

import pimm
from positronic import geom
from positronic.drivers.roboarm import RobotStatus
from positronic.drivers.roboarm import command as roboarm_command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.ik import _prepare_spec
from positronic.drivers.roboarm.models import GRIPPER_SITE, bundled_panda_model
from positronic.drivers.roboarm.tests import reach_return
from positronic.drivers.utils import MoveStatus
from positronic.geom import Transform3D
from positronic.simulator.mujoco.sim import SCENE_XML, MujocoSim
from positronic.simulator.mujoco.transforms import MujocoSceneTransform
from positronic.tests.testing_coutils import ManualDriver, drive_scheduler

MODEL = 'positronic/assets/mujoco/franka_table.xml'


def _turns(sim: MujocoSim, seconds: float) -> int:
    """How many run-loop turns cover ``seconds`` of sim time; a turn is one physics step."""
    return int(seconds / sim.model.opt.timestep) + 10


def _at_rest(scheduler, state, sim: MujocoSim) -> np.ndarray:
    """Pump the world until the arm reports itself, and hand back the joints it rests at."""
    drive_scheduler(scheduler, steps=_turns(sim, 0.1))
    return state.value.q


def _answered(scheduler, answer, turns: int):
    """Pump the world until ``answer`` comes back, and hand it over."""
    for _ in range(turns):
        if answer.done():
            return answer
        next(scheduler)
    raise AssertionError('the move never answered')


def test_a_sync_move_travels_the_arm_to_the_joints_it_asks_for():
    sim = MujocoSim(MODEL, loaders=())

    with pimm.World(virtual_time=True) as world:
        move = world.pair(sim.sync_move)
        state = world.pair(sim.state)
        scheduler = world.start([sim])
        target = _at_rest(scheduler, state, sim) + 0.2

        answer = move(roboarm_command.JointPosition(target))

        assert _answered(scheduler, answer, _turns(sim, 5.0)).result() is MoveStatus.ARRIVED
        np.testing.assert_allclose(state.value.q, target, atol=sim._MOVE_TOL)


def test_a_sync_move_takes_the_arm_over_from_the_command_stream():
    """Between moves the stream owns the arm, so a move has to retarget what the stream last set."""
    sim = MujocoSim(MODEL, loaders=())

    with pimm.World(virtual_time=True) as world:
        move = world.pair(sim.sync_move)
        commands = world.pair(sim.commands)
        state = world.pair(sim.state)
        scheduler = world.start([sim])
        home = _at_rest(scheduler, state, sim)

        commands.emit(roboarm_command.JointPosition(home + 0.3))
        drive_scheduler(scheduler, steps=_turns(sim, 2.0))
        assert np.max(np.abs(state.value.q - home)) > sim._MOVE_TOL, 'the streamed command never moved the arm'

        _answered(scheduler, move(roboarm_command.JointPosition(home)), _turns(sim, 5.0)).result()
        np.testing.assert_allclose(state.value.q, home, atol=sim._MOVE_TOL)


def test_a_streamed_command_leaves_the_arm_alone_while_a_move_is_in_flight():
    """A setpoint applied mid-travel fights the move, and its asker is owed the arrival it was promised."""
    sim = MujocoSim(MODEL, loaders=())

    with pimm.World(virtual_time=True) as world:
        move = world.pair(sim.sync_move)
        commands = world.pair(sim.commands)
        state = world.pair(sim.state)
        scheduler = world.start([sim])
        home = _at_rest(scheduler, state, sim)

        answer = move(roboarm_command.JointPosition(home + 0.2))
        drive_scheduler(scheduler, steps=2)
        commands.emit(roboarm_command.JointPosition(home - 0.5))

        _answered(scheduler, answer, _turns(sim, 5.0)).result()
        np.testing.assert_allclose(state.value.q, home + 0.2, atol=sim._MOVE_TOL)


def test_a_move_that_ends_publishes_the_arm_before_it_answers():
    """The state stream can run slower than the physics, and its asker still reads where the arm got to."""
    sim = MujocoSim(MODEL, loaders=(), state_fps=1.0)

    with pimm.World(virtual_time=True) as world:
        move = world.pair(sim.sync_move)
        state = world.pair(sim.state)
        scheduler = world.start([sim])
        target = _at_rest(scheduler, state, sim) + 0.2

        answer = move(roboarm_command.JointPosition(target))

        _answered(scheduler, answer, _turns(sim, 5.0)).result()
        np.testing.assert_allclose(state.value.q, target, atol=sim._MOVE_TOL)


def test_a_move_that_is_already_there_publishes_before_it_answers():
    """The immediate answer owes its asker a state as much as one that travelled does."""
    sim = MujocoSim(MODEL, loaders=(), state_fps=1.0)

    with pimm.World(virtual_time=True) as world:
        move = world.pair(sim.sync_move)
        state = world.pair(sim.state)
        scheduler = world.start([sim])
        home = _at_rest(scheduler, state, sim)
        pimm.value_updated(state)  # drained, so what is read below is what the move published

        answer = move(roboarm_command.JointPosition(home))

        _answered(scheduler, answer, _turns(sim, 0.05)).result()
        assert pimm.value_updated(state) is not None


def test_a_move_naming_the_wrong_joints_leaves_the_arm_alone():
    """The vector is paired with the actuators before any is written, so a refused move retargets none."""
    sim = MujocoSim(MODEL, loaders=())

    with pimm.World(virtual_time=True) as world:
        move = world.pair(sim.sync_move)
        state = world.pair(sim.state)
        scheduler = world.start([sim])
        home = _at_rest(scheduler, state, sim)

        answer = move(roboarm_command.JointPosition(np.full(6, 1.0)))

        with pytest.raises(ValueError):
            _answered(scheduler, answer, _turns(sim, 1.0)).result()
        drive_scheduler(scheduler, steps=_turns(sim, 1.0))
        np.testing.assert_allclose(state.value.q, home, atol=sim._MOVE_TOL)


def test_a_move_to_joints_that_are_no_target_is_refused_rather_than_applied():
    """NaN controls step the sim to NaN, and no comparison against NaN ever reports the arm arrived."""
    sim = MujocoSim(MODEL, loaders=())

    with pimm.World(virtual_time=True) as world:
        move = world.pair(sim.sync_move)
        state = world.pair(sim.state)
        scheduler = world.start([sim])
        home = _at_rest(scheduler, state, sim)

        answer = move(roboarm_command.JointPosition(np.full(7, float('nan'))))

        with pytest.raises(ValueError, match='not a finite position of 7 joints'):
            _answered(scheduler, answer, _turns(sim, 1.0)).result()
        drive_scheduler(scheduler, steps=_turns(sim, 0.5))
        np.testing.assert_allclose(state.value.q, home, atol=sim._MOVE_TOL)


def test_a_move_by_a_delta_that_names_fewer_joints_is_refused():
    """NumPy broadcasts a one-element delta across every joint, so arity alone would accept it."""
    sim = MujocoSim(MODEL, loaders=())

    with pimm.World(virtual_time=True) as world:
        move = world.pair(sim.sync_move)
        state = world.pair(sim.state)
        scheduler = world.start([sim])
        home = _at_rest(scheduler, state, sim)

        answer = move(roboarm_command.JointDelta(np.full(1, 0.3)))

        with pytest.raises(ValueError, match='does not name every joint'):
            _answered(scheduler, answer, _turns(sim, 1.0)).result()
        drive_scheduler(scheduler, steps=_turns(sim, 0.5))
        np.testing.assert_allclose(state.value.q, home, atol=sim._MOVE_TOL)


def test_a_move_the_arm_never_finishes_hands_its_asker_the_timeout():
    """The joints stop at their limits, so a target beyond them is one the arm can be held short of forever."""
    sim = MujocoSim(MODEL, loaders=())

    with pimm.World(virtual_time=True) as world:
        move = world.pair(sim.sync_move)
        state = world.pair(sim.state)
        scheduler = world.start([sim])

        answer = move(roboarm_command.JointPosition(np.full(7, 10.0)))

        with pytest.raises(TimeoutError):
            _answered(scheduler, answer, _turns(sim, sim._MOVE_TIMEOUT_S + 1.0)).result()
        assert state.value.status is RobotStatus.ERROR


def test_the_arm_reads_busy_while_a_move_owns_it():
    """BUSY is what an unread command stream looks like, and a move in flight is why it goes unread."""
    sim = MujocoSim(MODEL, loaders=())

    with pimm.World(virtual_time=True) as world:
        move = world.pair(sim.sync_move)
        state = world.pair(sim.state)
        scheduler = world.start([sim])
        target = _at_rest(scheduler, state, sim) + 0.3

        answer = move(roboarm_command.JointPosition(target))
        drive_scheduler(scheduler, steps=5)

        assert state.value.status is RobotStatus.BUSY
        _answered(scheduler, answer, _turns(sim, 5.0)).result()
        assert state.value.status is RobotStatus.AVAILABLE


def test_a_move_that_gives_up_leaves_the_arm_where_it_stopped():
    """The actuators keep driving at the last target they were given, so a move that fails hands them back."""
    sim = MujocoSim(MODEL, loaders=())
    sim._MOVE_TIMEOUT_S = 0.05  # the arm is still travelling when the move gives up

    with pimm.World(virtual_time=True) as world:
        move = world.pair(sim.sync_move)
        state = world.pair(sim.state)
        scheduler = world.start([sim])
        target = _at_rest(scheduler, state, sim) + 0.5

        answer = move(roboarm_command.JointPosition(target))

        with pytest.raises(TimeoutError):
            _answered(scheduler, answer, _turns(sim, 1.0)).result()
        stopped = state.value.q
        drive_scheduler(scheduler, steps=_turns(sim, 1.0))
        np.testing.assert_allclose(state.value.q, stopped, atol=sim._MOVE_TOL)


def test_a_move_to_a_pose_the_arm_cannot_reach_hands_its_asker_the_reason():
    sim = MujocoSim(MODEL, loaders=())

    with pimm.World(virtual_time=True) as world:
        move = world.pair(sim.sync_move)
        scheduler = world.start([sim])

        answer = move(roboarm_command.CartesianPosition(Transform3D([10.0, 10.0, 10.0])))

        with pytest.raises(ValueError, match='out of reach'):
            _answered(scheduler, answer, _turns(sim, 1.0)).result()


def test_a_redraw_publishes_the_scene_before_it_answers():
    """A trial opening on the redraw's answer finds the scene it drew already on the channels."""
    sim = MujocoSim(MODEL, loaders=())

    with pimm.World(virtual_time=True) as world:
        draw = world.pair(sim.env_reset)
        state = world.pair(sim.state)
        meta = world.pair(sim.robot_meta)
        scheduler = world.start([sim])
        _at_rest(scheduler, state, sim)
        meta.read()  # the run start emits it too; the redraw's is the next one

        drawn = draw({})

        for _ in range(_turns(sim, 5.0)):
            next(scheduler)
            if drawn.done():
                assert pimm.value_updated(meta) is not None, 'the redraw answered before it published the scene'
                return
        pytest.fail('the redraw never answered')


JOINT_SETS = [
    np.array([0.0, -0.31, 0.0, -1.65, 0.0, 1.522, 0.0]),
    np.array([0.5, 0.3, -0.4, -1.2, 0.8, 1.0, -0.3]),
    np.array([-0.8, -1.0, 0.6, -2.5, -0.3, 2.5, 0.9]),
]


class _MoveTheArmBase(MujocoSceneTransform):
    def apply(self, spec):
        base = spec.body('world_ph')
        base.pos = np.array([0.3, -0.2, 0.1])
        base.quat = np.array([np.cos(0.35), 0.0, 0.0, np.sin(0.35)])
        return spec


def _model_pose(urdf: str, q: np.ndarray, frame: str) -> geom.Transform3D:
    """The pose of ``frame`` at joints ``q`` in a URDF, in the arm base."""
    model = _prepare_spec(urdf, frame).compile()
    data = mj.MjData(model)
    data.qpos[[model.joint(f'joint{i}').qposadr.item() for i in range(1, 8)]] = q
    mj.mj_forward(model, data)
    site = data.site(frame)
    return geom.Transform3D(site.xpos.copy(), geom.Rotation.from_rotation_matrix(site.xmat.reshape(3, 3)))


def _assert_reports_the_gripper_site_of_the_recorded_model(sim: MujocoSim) -> None:
    urdf = bundled_panda_model()[roboarm_keys.URDF]
    for q in JOINT_SETS:
        sim.data.qpos[[sim.model.joint(f'joint{i}_ph').qposadr.item() for i in range(1, 8)]] = q
        mj.mj_forward(sim.model, sim.data)
        base = sim.data.body('link0_ph')
        base_pose = geom.Transform3D(base.xpos.copy(), geom.Rotation.from_rotation_matrix(base.xmat.reshape(3, 3)))
        got = base_pose.inv * sim._ee_pose
        want = _model_pose(urdf, q, GRIPPER_SITE)
        np.testing.assert_allclose(got.translation, want.translation, atol=1e-6)
        assert (want.rotation.inv * got.rotation).angle < 1e-6


@pytest.mark.parametrize('loaders', [(), (_MoveTheArmBase(),)], ids=['scene-base', 'moved-base'])
def test_the_reported_pose_is_the_gripper_site_of_the_recorded_model(loaders):
    _assert_reports_the_gripper_site_of_the_recorded_model(MujocoSim(MODEL, loaders=loaders))


def test_a_recorded_scene_with_no_gripper_site_reports_at_the_gripper_site():
    sim = MujocoSim(MODEL, loaders=())
    unnamed = re.sub(f'<site name="{GRIPPER_SITE}_ph"[^>]*/>', '', sim.scene_xml)
    assert unnamed != sim.scene_xml, 'the scene carries no gripper site to delete'
    sim.load_state({**sim.save_state(), SCENE_XML: unnamed})
    _assert_reports_the_gripper_site_of_the_recorded_model(sim)


@pytest.mark.parametrize(
    'mode',
    [
        roboarm_command.Impedance(kq=(40.0,) * 7, kqd=(4.0,) * 7, kx=(750.0,) * 6, kxd=(37.0,) * 6),
        roboarm_command.PositionControl(),
    ],
    ids=['impedance', 'position_control'],
)
def test_mujoco_runs_a_command_that_pins_a_control_mode(mode):
    """The actuators run their own law, so what a command pins makes no difference to what it does."""
    sim = MujocoSim('positronic/assets/mujoco/franka_table.xml', loaders=())
    target = np.asarray(sim.initial_ctrl[:7], dtype=np.float64).copy()
    target[0] += 0.1
    cmd = roboarm_command.JointPosition(positions=target, mode=mode)

    with pimm.World(virtual_time=True) as world:
        commands = world.pair(sim.commands)
        driver = ManualDriver([(lambda: commands.emit(cmd), 0.1)])
        scheduler = world.start([sim, driver])
        drive_scheduler(scheduler, steps=50)

    np.testing.assert_allclose(sim.data.ctrl[:7], target)


def test_mujoco_grip_one_is_closed():
    sim = MujocoSim('positronic/assets/mujoco/franka_table.xml', loaders=())

    def finger_qpos() -> float:
        """Physical finger travel: 0 = fingers together (closed), 0.04 m = fully apart (open)."""
        return sim.data.joint('finger_joint1_ph').qpos.item()

    # The pose the scene is built in leaves the gripper open.
    assert finger_qpos() > 0.03

    snapshots = {}
    with pimm.World(virtual_time=True) as world:
        target_grip = world.pair(sim.target_grip)
        grip = world.pair(sim.grip)

        def grip_value() -> float:
            message = grip.read()
            assert message is not None
            return message.data

        driver = ManualDriver([
            (lambda: target_grip.emit(1.0), 0.5),
            (lambda: snapshots.update(closed=finger_qpos(), closed_grip=grip_value()), 0.0),
            (lambda: target_grip.emit(0.0), 0.5),
            (lambda: snapshots.update(opened=finger_qpos(), opened_grip=grip_value()), 0.0),
        ])

        scheduler = world.start([sim, driver])
        drive_scheduler(scheduler, steps=2000)

    assert snapshots['closed'] < 0.005
    assert snapshots['closed_grip'] > 0.9
    assert snapshots['opened'] > 0.035
    assert snapshots['opened_grip'] < 0.1


def test_the_gripper_actuator_follows_a_streamed_grip_in_proportion():
    sim = MujocoSim(MODEL, loaders=())
    actuator = sim._gripper_actuator
    closed, opened = sim.model.actuator(actuator).ctrlrange
    levels = np.linspace(0.0, 1.0, 101)
    sweep = np.concatenate([levels, levels[::-1]])
    commanded = []

    with pimm.World(virtual_time=True) as world:
        target_grip = world.pair(sim.target_grip)
        scheduler = world.start([sim])
        for grip in sweep:
            target_grip.emit(float(grip))
            drive_scheduler(scheduler, steps=5)
            commanded.append(sim.data.actuator(actuator).ctrl.item())

    np.testing.assert_allclose(commanded, closed + (1.0 - sweep) * (opened - closed), rtol=0, atol=1e-6)


@pytest.mark.parametrize('grip', [float('nan'), float('inf'), float('-inf')])
def test_the_gripper_actuator_keeps_its_last_grip_on_a_grip_that_is_not_finite(grip: float):
    sim = MujocoSim(MODEL, loaders=())
    actuator = sim._gripper_actuator
    closed, opened = sim.model.actuator(actuator).ctrlrange

    with pimm.World(virtual_time=True) as world:
        target_grip = world.pair(sim.target_grip)
        scheduler = world.start([sim])
        commanded = []
        for sent in (0.25, grip, 0.75):
            target_grip.emit(sent)
            drive_scheduler(scheduler, steps=5)
            commanded.append(sim.data.actuator(actuator).ctrl.item())

    openings = np.array([0.75, 0.75, 0.25])
    np.testing.assert_allclose(commanded, closed + openings * (opened - closed), rtol=0, atol=1e-6)


# The return into reach after targets out of reach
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


@dataclass(frozen=True)
class JointReturn:
    ticks: reach_return.Ticks
    back: np.ndarray  # the joint target back in reach


@dataclass(frozen=True)
class PoseReturn:
    ticks: reach_return.Ticks
    grips: list[geom.Transform3D]  # the grip pose at each tick
    back: geom.Transform3D  # the pose target back in reach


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


def _turned(rest: geom.Transform3D, turn_rad: float) -> geom.Transform3D:
    turned = geom.Rotation.from_euler([0.0, 0.0, turn_rad]).as_rotation_matrix @ rest.translation
    return geom.Transform3D(turned, rest.rotation)


@pytest.fixture(scope='module')
def joint_return() -> JointReturn:
    with pimm.World(virtual_time=True) as world:
        run = _Run(world)
        held, back = run.sim._ik(_turned(run.rest, HOLD_TURN_RAD)), run.sim._ik(_turned(run.rest, RETURN_TURN_RAD))
        far = held.copy()
        far[0] = run.sim.model.joint(run.sim._joint_names[0]).range[1] + PAST_RANGE_RAD
        ticks = run.stream(*(roboarm_command.JointPosition(q) for q in (held, far, back)))
    return JointReturn(ticks, back)


@pytest.fixture(scope='module')
def pose_return() -> PoseReturn:
    with pimm.World(virtual_time=True) as world:
        run = _Run(world)
        held, back = _turned(run.rest, HOLD_TURN_RAD), _turned(run.rest, RETURN_TURN_RAD)
        far = geom.Transform3D(np.array(FAR_XYZ), run.rest.rotation)
        ticks = run.stream(*(roboarm_command.CartesianPosition(pose) for pose in (held, far, back)))
        grips = run.grip_poses(ticks.sent)
    return PoseReturn(ticks, grips, back)


def test_a_joint_target_return_ends_at_the_joints_back_in_reach(joint_return):
    np.testing.assert_allclose(joint_return.ticks.sent[-1], joint_return.back, atol=SAME_JOINT_RAD)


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
