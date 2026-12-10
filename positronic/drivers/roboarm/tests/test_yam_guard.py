"""The YAM guard through the YAM driver: random commands and chain faults with the guard on and off, judged by the
independent Menagerie YAM model. The guard needs ``shared_kinematics``; the ``yam-harness`` CI job installs it.
"""

from collections.abc import Generator

import numpy as np
import pytest

import pimm
from positronic import keys
from positronic.cfg import embodiment as embodiment_cfg
from positronic.cfg.hardware import roboarm as roboarm_cfg
from positronic.drivers.roboarm import BoxSide, RobotStatus, command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.guard import Side, bounds_hash
from positronic.drivers.roboarm.tests import yam_harness as harness
from positronic.drivers.roboarm.tests.menagerie_judge import MenagerieYam, Source
from positronic.drivers.roboarm.tests.test_yam_harness import CASES
from positronic.drivers.roboarm.yam import driver as yam
from positronic.drivers.roboarm.yam.compensation import Compensation
from positronic.drivers.roboarm.yam.guard import PAD_MARGIN_M, RIGID_MARGIN_M, YamGuard
from positronic.drivers.roboarm.yam.kinematics import YamKinematics
from positronic.drivers.roboarm.yam.settle import PARK_SETTLE
from positronic.drivers.utils import MoveStatus

pytest.importorskip('shared_kinematics')

BOX = harness.guard_box()  # the mid plane between the two arms, and the desk top
ACROSS = command.JointPosition(np.array([1.2, 1.2, 1.0, 0.0, 0.0, 0.0]))  # joint 1 turns toward the other arm


@pytest.fixture(scope='module')
def judge_model():
    return MenagerieYam(harness.RIGHT_MOUNT)


STREAMS = pytest.mark.parametrize('stream_tracker', [False, True], ids=['driver_stream', 'tracker'])


def _one_step(cmd: command.CommandType, kind: harness.Kind) -> harness.Case:
    return harness.Case(0, (harness.Step(0.0, kind, cmd),), harness.Faults(), duration_s=3.0)


@STREAMS
def test_a_streamed_target_across_the_mid_plane_stops_the_arm_short_of_it(judge_model, stream_tracker):
    case = _one_step(ACROSS, harness.Kind.JOINTS)
    off = harness.judge_trace(harness.run_case(case, base_pose=harness.RIGHT_MOUNT), judge_model)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX, stream_tracker=stream_tracker)
    on = harness.judge_trace(trace, judge_model)
    assert off.nearest[harness.MID_PLANE.name].distance < -0.1
    assert on.nearest[harness.MID_PLANE.name].distance >= 0.0
    assert not on.contacts


def test_a_blocking_move_across_the_mid_plane_answers_bounded_where_the_guard_cut_it(judge_model):
    case = _one_step(ACROSS, harness.Kind.BLOCKING)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert trace.answers == [MoveStatus.BOUNDED]
    assert not harness.judge_trace(trace, judge_model).contacts


def test_a_blocking_move_that_the_guard_does_not_cut_answers_arrived():
    inside = command.JointPosition(np.array([-0.3, 1.2, 1.0, 0.0, 0.0, 0.0]))  # joint 1 turns away from the other arm
    trace = harness.run_case(_one_step(inside, harness.Kind.BLOCKING), base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert trace.answers == [MoveStatus.ARRIVED]


@STREAMS
def test_the_state_reports_a_streamed_target_that_the_guard_cut_at_its_side(stream_tracker):
    case = _one_step(ACROSS, harness.Kind.JOINTS)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX, stream_tracker=stream_tracker)
    assert trace.guard is not None
    assert trace.guard.bindings == {**dict.fromkeys(BoxSide, 0), BoxSide.LEFT: 1}
    assert trace.guard.self_bindings == 0
    assert trace.guard.committed_target is not None
    assert 0.0 < trace.guard.committed_target[0] < ACROSS.positions[0]


def test_the_state_reports_a_blocking_move_that_the_guard_cut_at_its_side():
    trace = harness.run_case(_one_step(ACROSS, harness.Kind.BLOCKING), base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert trace.guard is not None
    assert trace.guard.bindings[BoxSide.LEFT] == 1


def test_the_state_reports_the_deepest_pass_of_the_arm_past_a_side_where_it_reads():
    """The arm sits at zero and reads at the joints of ``ACROSS``, past the mid plane."""
    faults = harness.Faults(encoder_offset_rad=tuple(ACROSS.positions.tolist()))
    trace = harness.run_case(harness.Case(0, (), faults, duration_s=1.0), base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert trace.guard is not None
    assert trace.guard.deepest[BoxSide.LEFT] > 0.05
    assert trace.guard.deepest[BoxSide.DESK] == 0.0


@STREAMS
def test_an_arm_with_no_box_reports_no_guard(stream_tracker):
    case = _one_step(ACROSS, harness.Kind.JOINTS)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, stream_tracker=stream_tracker)
    assert trace.guard is None
    assert trace.arm_meta is not None
    assert roboarm_keys.WORKSPACE_BOUNDS not in trace.arm_meta


def test_the_arm_meta_carries_the_box_of_the_guard_with_its_sides_in_the_order_of_their_names():
    trace = harness.run_case(_one_step(ACROSS, harness.Kind.JOINTS), base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert trace.arm_meta is not None
    box = trace.arm_meta[roboarm_keys.WORKSPACE_BOUNDS]
    base_pose = harness.RIGHT_MOUNT.as_matrix
    assert box == {
        roboarm_keys.BOUNDS_HASH: bounds_hash(BOX.planes(), base_pose),
        roboarm_keys.BOUNDS_BASE_POSE: base_pose.tolist(),
        roboarm_keys.BOUNDS_SIDES: [
            {
                roboarm_keys.SIDE_NAME: 'desk',
                roboarm_keys.SIDE_KIND: 'surface',
                roboarm_keys.SIDE_NORMAL: [0.0, 0.0, 1.0],
                roboarm_keys.SIDE_OFFSET: -harness.DESK_Z,
                roboarm_keys.SIDE_PAD_ALLOWANCE: -PAD_MARGIN_M,
                roboarm_keys.SIDE_RIGID_ALLOWANCE: -RIGID_MARGIN_M,
            },
            {
                roboarm_keys.SIDE_NAME: 'left',
                roboarm_keys.SIDE_KIND: 'virtual',
                roboarm_keys.SIDE_NORMAL: [0.0, -1.0, 0.0],
                roboarm_keys.SIDE_OFFSET: 0.0,
                roboarm_keys.SIDE_PAD_ALLOWANCE: -PAD_MARGIN_M,
                roboarm_keys.SIDE_RIGID_ALLOWANCE: -RIGID_MARGIN_M,
            },
        ],
    }


def test_a_guard_with_no_side_gives_no_box_for_the_arm_meta():
    assert YamGuard(yam.yam_box([]), harness.RIGHT_MOUNT).bounds_meta is None


def test_the_box_hash_is_the_hash_of_the_franka_bounds_for_the_same_box():
    """The sides and the hash of a known box in the tests of ``positronic-franka``."""
    import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    desk = sk.Plane('desk', sk.SideKind.SURFACE, np.array([0.0, 0.0, 1.0]), 0.02, 0.006, -0.005)
    front = sk.Plane('front', sk.SideKind.SURFACE, np.array([-1.0, 0.0, 0.0]), 0.8, 0.0, -0.005)
    assert bounds_hash([desk, front], np.eye(4)) == 'b18324065e351f39'
    assert bounds_hash([front, desk], np.eye(4)) == 'b18324065e351f39'


@STREAMS
@pytest.mark.parametrize('seed', range(CASES))
def test_with_the_guard_no_random_case_sends_the_arm_past_a_side(seed, judge_model, stream_tracker):
    """The judge checks the joints that the driver sent."""
    case = harness.random_case(seed)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX, stream_tracker=stream_tracker)
    verdict = harness.judge_trace(trace, judge_model)
    sent = [c for c in verdict.contacts if c.source is Source.SENT]
    assert not sent, sent[0]


# A real YAM park rests 22-27 mrad short of the parking pose on joints 2-4, so it corrects past the stops
PARK_GAP_RAD = 0.027


def test_with_the_guard_a_park_that_rests_above_the_stops_presses_onto_them():
    case = harness.Case(0, (), harness.Faults(sag_rad=PARK_GAP_RAD), duration_s=1.0)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert np.min(trace.sent[:, harness.SAG_JOINT]) < -PARK_GAP_RAD + PARK_SETTLE.tolerance_rad
    np.testing.assert_allclose(trace.where[-1][:6], np.zeros(6), atol=PARK_SETTLE.tolerance_rad)


def test_a_park_press_past_the_range_waits_until_the_guard_passes_the_move(monkeypatch):
    """A guard that holds joint 2 above its stop holds the press below the stop too."""
    floor = 0.02  # where the guard holds joint 2, within a park correction of the stop
    step = YamGuard.step

    def held_above_the_stop(guard, sent, read, target, dt):
        joints = step(guard, sent, read, target, dt).copy()
        joints[harness.SAG_JOINT] = max(joints[harness.SAG_JOINT], floor)
        return joints

    monkeypatch.setattr(YamGuard, 'step', held_above_the_stop)
    case = harness.Case(0, (), harness.Faults(sag_rad=PARK_GAP_RAD), duration_s=1.0)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert np.min(trace.sent[1:, harness.SAG_JOINT]) >= floor  # the first command, at the boot pose, has no step


def test_a_streamed_target_that_the_guard_cut_brakes_within_the_acceleration_cap():
    case = harness.Case(0, (harness.Step(0.1, harness.Kind.JOINTS, ACROSS),), harness.Faults(), duration_s=3.0)
    motion = harness.commanded_motion(harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX), 0.0)
    assert np.max(motion.speed_rad_s) > 1.0
    assert np.max(motion.accel_rad_s2) <= yam._Arm._MAX_STREAMED_JOINT_ACCEL_RAD_S2 * (1 + 1e-6)


def test_a_stream_that_the_guard_held_speeds_up_again_from_the_joints_sent_within_the_acceleration_cap(monkeypatch):
    held_from, held_steps = -0.2, 10  # the guard holds the arm for 10 ticks once joint 1 passes held_from
    step, held = YamGuard.step, []

    def held_for_a_while(guard, sent, read, target, dt):
        if sent[0] < held_from and len(held) < held_steps:
            held.append(sent)
            return sent.copy()
        return step(guard, sent, read, target, dt)

    monkeypatch.setattr(YamGuard, 'step', held_for_a_while)
    away = command.JointPosition(np.array([-1.0, 1.2, 1.0, 0.0, 0.0, 0.0]))  # joint 1 turns away from the other arm
    motion = harness.commanded_motion(
        harness.run_case(_one_step(away, harness.Kind.JOINTS), base_pose=harness.RIGHT_MOUNT, box=BOX), 0.0
    )
    assert len(held) == held_steps
    stopped = np.flatnonzero(motion.speed_rad_s == 0.0)
    hold = stopped[stopped > np.argmax(motion.speed_rad_s > 0)][0]  # the guard stops the arm at once
    assert np.max(motion.accel_rad_s2[hold + 1 :]) <= yam._Arm._MAX_STREAMED_JOINT_ACCEL_RAD_S2 * (1 + 1e-6)
    assert np.max(motion.speed_rad_s[hold:]) > 1.0


@pytest.mark.parametrize('box', [None, BOX], ids=['no_box', 'box'])
def test_a_tracked_stream_after_a_blocking_move_starts_from_rest_within_the_acceleration_cap(box):
    """With no ramp, the first streamed step after a blocking move goes from rest to the speed cap in one tick."""
    held, back = harness.return_joints()
    streamed_from_s = 6.0  # the blocking move has ended
    steps = (
        harness.Step(0.0, harness.Kind.BLOCKING, command.JointPosition(held)),
        harness.Step(streamed_from_s, harness.Kind.JOINTS, command.JointPosition(back)),
    )
    case = harness.Case(0, steps, harness.Faults(), duration_s=streamed_from_s + 3.0)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=box, stream_tracker=True)
    assert trace.answers == [MoveStatus.ARRIVED]
    motion = harness.commanded_motion(trace, streamed_from_s - 0.1)
    assert np.max(motion.speed_rad_s) > 1.0
    assert np.max(motion.accel_rad_s2) <= yam._Arm._MAX_STREAMED_JOINT_ACCEL_RAD_S2 * (1 + 1e-6)


def test_a_tracked_pose_target_in_reach_puts_the_grip_on_it():
    target = harness.RIGHT_MOUNT * harness.grip_down(harness.RETURN_XYZ)
    case = harness.Case(
        0, (harness.Step(0.0, harness.Kind.POSE, command.CartesianPosition(target)),), harness.Faults(), 3.0
    )
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, stream_tracker=True)
    moved = trace.times - trace.start_s < case.duration_s
    reached = harness.RIGHT_MOUNT * YamKinematics().fk(trace.sent[moved][-1, :6])
    np.testing.assert_allclose(reached.translation, target.translation, atol=1e-4)
    assert (reached.rotation.inv * target.rotation).angle < 1e-3


@STREAMS
def test_the_arm_meta_names_the_stream_that_drives_the_arm(stream_tracker):
    case = harness.Case(0, (), harness.Faults(), duration_s=0.1)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, stream_tracker=stream_tracker)
    assert trace.arm_meta is not None
    assert trace.arm_meta[roboarm_keys.STREAM_TRACKER] is stream_tracker


class _Operator(pimm.ControlSystem):
    """Waits for the arm to come up, streams ``ACROSS``, and keeps the last joints and grip the arm reports."""

    UP_TIMEOUT_S = 60.0  # a spawned process imports the whole driver before the arm moves
    HOLD_S = 5.0

    def __init__(self):
        self.state = pimm.ControlSystemReceiver[yam.YamState](self)
        self.grip = pimm.ControlSystemReceiver[float](self)
        self.commands = pimm.ControlSystemEmitter[command.CommandType](self)
        self.came_up = False
        self.q: np.ndarray | None = None
        self.opening = 1.0

    def _available(self) -> bool:
        message = self.state.read()
        return message is not None and message.data.status == RobotStatus.AVAILABLE

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Generator[pimm.Command, None, None]:
        deadline = clock.now() + self.UP_TIMEOUT_S
        while not self._available() and not should_stop.value and clock.now() < deadline:
            yield pimm.Sleep(0.05)
        if not self._available():
            return
        self.came_up = True
        self.commands.emit(ACROSS)
        until = clock.now() + self.HOLD_S
        while not should_stop.value and clock.now() < until:
            yield pimm.Sleep(0.05)
        self.q = self.state.value.q.copy()
        if (grip := self.grip.read()) is not None:
            self.opening = 1.0 - grip.data


def _fake_chain(channel: str, sim: bool, compensation: Compensation) -> yam._FakeYam:
    """A chain factory that a background process can unpickle."""
    return yam._FakeYam()


def test_a_driver_with_a_box_runs_in_a_background_process_and_keeps_its_guard(judge_model):
    """A real run spawns the arm in a background process, so the World pickles the driver with its box."""
    robot = yam.Robot('can0', base_pose=harness.RIGHT_MOUNT, box=BOX, park_after_idle_s=None, connect=_fake_chain)
    operator = _Operator()
    with pimm.World() as world:
        world.connect(robot.state, operator.state)
        world.connect(robot.grip, operator.grip)
        world.connect(operator.commands, robot.commands)
        world.run([operator], [robot])
    assert operator.came_up, 'the arm in the background process never reported AVAILABLE'
    assert operator.q is not None
    assert operator.q[0] > 0.1  # the arm turned toward the other arm
    mid_plane = judge_model.side_distances(operator.q, operator.opening, (harness.MID_PLANE,))
    assert np.min(mid_plane) >= 0.0


def test_a_box_that_the_guard_refuses_raises_when_the_driver_is_built():
    """The parent process raises, before the World spawns the arm."""
    import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    flat = yam.yam_box([sk.Side(name='desk', kind='surface', n=(0.0, 0.0, 0.0), d=0.0)])
    with pytest.raises(ValueError, match='finite direction'):
        yam.Robot('can0', box=flat, connect=_fake_chain)


def test_a_box_with_a_side_that_is_no_box_side_raises_when_the_driver_is_built():
    import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    shelf = yam.yam_box([sk.Side(name='shelf', kind='surface', n=(0.0, 0.0, 1.0), d=0.0)])
    with pytest.raises(ValueError, match='shelf'):
        yam.Robot('can0', box=shelf, connect=_fake_chain)


# The sides of ``BOX`` as a config names them
CONFIG_SIDES = {
    harness.MID_PLANE.name: Side('virtual', harness.MID_PLANE.normal, harness.MID_PLANE.offset),
    harness.DESK_TOP.name: Side('surface', harness.DESK_TOP.normal, harness.DESK_TOP.offset),
}


def _given(monkeypatch, name: str = 'box') -> dict:
    """The argument ``name`` of each ``yam.Robot`` that the test builds after this call, by the channel of the arm."""
    boxes, build = {}, yam.Robot

    def recording(channel, **kwargs):
        boxes[channel] = kwargs[name]
        return build(channel, **kwargs)

    monkeypatch.setattr(yam, 'Robot', recording)
    return boxes


def _bimanual(rig, name: str, **overrides):
    """``rig`` with no camera, its arms on the channels ``{name}-left`` and ``{name}-right``."""
    return rig.override(cameras={}, left_channel=f'{name}-left', right_channel=f'{name}-right', **overrides)


def test_the_yam_configs_give_each_arm_the_box_that_they_name(monkeypatch):
    box = roboarm_cfg.yam_box.override(sides=CONFIG_SIDES)
    boxes = _given(monkeypatch)
    roboarm_cfg.yam.override(channel='single', base_pose=harness.RIGHT_MOUNT, box=box).instantiate()
    _bimanual(embodiment_cfg.yam_bimanual, 'pair', **{f'box.{keys.RIGHT_ARM}': box}).instantiate()
    assert boxes == {'single': BOX, 'pair-left': None, 'pair-right': BOX}
    assert box.override(rigid_margin_m=0.02).instantiate().margin == 0.02


def test_the_yam_configs_give_no_arm_a_box_by_default(monkeypatch):
    boxes = _given(monkeypatch)
    roboarm_cfg.yam.override(channel='single').instantiate()
    _bimanual(embodiment_cfg.yam_bimanual, 'pair').instantiate()
    _bimanual(embodiment_cfg.yam_bimanual_yambox, 'yambox').instantiate()
    assert boxes == dict.fromkeys(['single', 'pair-left', 'pair-right', 'yambox-left', 'yambox-right'])


def test_the_yam_configs_run_the_stream_of_the_driver_by_default_and_the_tracker_when_they_name_it(monkeypatch):
    trackers = _given(monkeypatch, 'stream_tracker')
    roboarm_cfg.yam.override(channel='single').instantiate()
    roboarm_cfg.yam.override(channel='tracked', stream_tracker=True).instantiate()
    _bimanual(embodiment_cfg.yam_bimanual, 'pair').instantiate()
    _bimanual(embodiment_cfg.yam_bimanual_yambox, 'yambox', stream_tracker=True).instantiate()
    assert trackers == {
        'single': False,
        'tracked': True,
        'pair-left': False,
        'pair-right': False,
        'yambox-left': True,
        'yambox-right': True,
    }


def test_a_yam_box_config_with_a_side_that_is_no_box_side_raises():
    with pytest.raises(ValueError, match='shelf'):
        roboarm_cfg.yam_box.override(sides={'shelf': CONFIG_SIDES[harness.DESK_TOP.name]}).instantiate()
