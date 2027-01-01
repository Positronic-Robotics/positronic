"""The YAM guard through the YAM driver: random commands and chain faults with the guard on and off, judged by the
independent Menagerie YAM model. The guard needs ``shared_kinematics``; the ``yam-harness`` CI job installs it.

``YAM_HARNESS_CASES`` sets the count of random cases of each test (default 2), and of the sags of a sagging arm, up to
5. The CI job of the YAM driver runs more.
"""

import dataclasses
import functools
import itertools
import os
from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
import pytest

import pimm
from pimm.tests.testing import wire_call
from positronic import geom, keys
from positronic.cfg import embodiment as embodiment_cfg
from positronic.cfg.hardware import roboarm as roboarm_cfg
from positronic.drivers.faults import DeviceFault
from positronic.drivers.roboarm import BoxSide, RobotStatus, command, obstacles
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.arm_state import SixJointState
from positronic.drivers.roboarm.guard import BOUNDS_AT_REST_S, Attachment, SetpointRest, Side, bounds_hash
from positronic.drivers.roboarm.models import YAM_JOINT_NAMES, YAM_MJCF_PATH, YAM_WRIST_LINK
from positronic.drivers.roboarm.tests import yam_harness as harness
from positronic.drivers.roboarm.tests.desk_press import rest_on_the_desk
from positronic.drivers.roboarm.tests.menagerie_judge import MENAGERIE_BASE_IN_BASE, HalfSpace, MenagerieYam
from positronic.drivers.roboarm.yam import driver as yam
from positronic.drivers.roboarm.yam.compensation import Compensation, GravityModel
from positronic.drivers.roboarm.yam.guard import PAD_MARGIN_M, RIGID_MARGIN_M, YamGuard, yam_box
from positronic.drivers.roboarm.yam.kinematics import YamKinematics
from positronic.drivers.roboarm.yam.settle import PARK_SETTLE
from positronic.drivers.utils import MoveStatus
from positronic.utils import package_assets_path

if TYPE_CHECKING:
    from shared_kinematics import Box

sk = pytest.importorskip('shared_kinematics')

CASES = int(os.environ.get('YAM_HARNESS_CASES', '2'))
BOX = harness.guard_box()  # the mid plane between the two arms, and the desk top
PRESS_BOX = sk.Box(
    sides=[sk.Side(name=BoxSide.DESK, kind='surface', n=(0.0, 0.0, 1.0), d=-harness.DESK_Z)],
    finger_bend_travel=0.06,
    press_cap=10.0,
)
ACROSS = command.JointPosition(np.array([1.2, 1.2, 1.0, 0.0, 0.0, 0.0]))  # joint 1 turns toward the other arm


@pytest.fixture(scope='module')
def judge_model():
    return MenagerieYam(harness.RIGHT_MOUNT)


def _one_step(cmd: command.CommandType, kind: harness.Kind) -> harness.Case:
    return harness.Case(0, (harness.Step(0.0, kind, cmd),), harness.Faults(), duration_s=3.0)


@pytest.fixture(scope='module')
def free_across() -> harness.Trace:
    """The streamed target ``ACROSS`` through an arm with no guard."""
    return harness.run_case(_one_step(ACROSS, harness.Kind.JOINTS), base_pose=harness.RIGHT_MOUNT)


@pytest.fixture(scope='module')
def guarded_across() -> harness.Trace:
    """The streamed target ``ACROSS`` through an arm with the box ``BOX``."""
    return harness.run_case(_one_step(ACROSS, harness.Kind.JOINTS), base_pose=harness.RIGHT_MOUNT, box=BOX)


def test_a_streamed_target_across_the_mid_plane_stops_the_arm_short_of_it(
    judge_model: MenagerieYam, free_across: harness.Trace, guarded_across: harness.Trace
):
    off = harness.judge_trace(free_across, judge_model)
    on = harness.judge_trace(guarded_across, judge_model)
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


# The grip point 0.1 m under the desk top, the grip down and tilted 0.3 rad about x
TILTED_BELOW_DESK = command.CartesianPosition(
    geom.Transform3D(np.array([0.65, -0.30, harness.DESK_Z - 0.1]), geom.Rotation.from_euler([np.pi - 0.3, 0.0, 0.0]))
)


class CountedReads(harness.FaultyChain):
    """A chain that adds the time of each command, and the reads of its state since the command before, to ``reads``."""

    def __init__(self, *args: Any, reads: list[tuple[float, int]]):
        super().__init__(*args)
        self._reads, self._since_command = reads, 0

    def get_observations(self) -> dict[str, np.ndarray]:
        self._since_command += 1
        return super().get_observations()

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        super().command_joint_pos(joint_pos)
        self._reads.append((self._clock.now(), self._since_command))
        self._since_command = 0


# For a test that checks only the case: the parking move takes about as long to simulate as a case of 3 s
_run_with_no_park = functools.partial(harness.run_case, park=False)


@pytest.mark.parametrize(
    ('cmd', 'kind'), [(TILTED_BELOW_DESK, harness.Kind.POSE), (ACROSS, harness.Kind.JOINTS)], ids=['pose', 'joints']
)
def test_the_guard_adds_no_read_of_the_chain_to_a_streamed_tick(cmd: command.CommandType, kind: harness.Kind):
    case = _one_step(cmd, kind)

    def most_reads_per_tick(box: 'Box | None') -> int:
        reads: list[tuple[float, int]] = []
        make_chain = functools.partial(CountedReads, reads=reads)
        trace = _run_with_no_park(case, make_chain=make_chain, base_pose=harness.RIGHT_MOUNT, box=box)
        streamed = trace.start_s + 0.1, trace.start_s + case.duration_s
        return max(count for at, count in reads if streamed[0] < at < streamed[1])

    assert most_reads_per_tick(BOX) == most_reads_per_tick(None)


class ChainOnTheDesk(harness.FaultyChain):
    """A chain with joints as soft as its gains, times ``gain``, over a desk that carries its pads. Its joint 2 rests at
    its target at a gravity factor of 1 plus ``lack``. Each command adds the press of the pads to ``presses``, in N."""

    def __init__(self, *args: Any, gain: float, lack: float, presses: list[float]):
        super().__init__(*args)
        self.kp = gain * self.kp
        self._lack = lack * np.eye(6)[harness.SAG_JOINT]
        self._gravity = GravityModel(ee_mass=None)
        self._servo, self._presses = self.arm.copy(), presses
        over_the_desk = YamGuard(PRESS_BOX, harness.RIGHT_MOUNT)
        over_the_desk.let_pads_press(True)
        self._over_the_desk = over_the_desk._guard

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        at, self.arm = self.arm, self._servo
        super().command_joint_pos(joint_pos)
        self._servo, stiffness = self.arm.copy(), self.kp[:6]
        hanging = self._servo[:6] - self._lack * self._gravity.torque(at[:6]) / stiffness
        rest, press = rest_on_the_desk(self._over_the_desk, hanging, stiffness, opening=self._servo[6])
        self.arm = np.append(rest, self._servo[6])
        self._presses.append(press)


def _pressed(gain: float, lack: float, compensation: Compensation) -> tuple[float, float]:
    """The most press on the desk under a streamed target below it with the gripper closed, and the press at the end."""
    case = harness.Case(0, (harness.Step(0.0, harness.Kind.POSE, TILTED_BELOW_DESK, grip=1.0),), harness.Faults(), 4.0)
    presses: list[float] = []
    trace = _run_with_no_park(
        case,
        make_chain=functools.partial(ChainOnTheDesk, gain=gain, lack=lack, presses=presses),
        base_pose=harness.RIGHT_MOUNT,
        box=PRESS_BOX,
        compensation=compensation,
    )
    end = int(np.searchsorted(trace.times, trace.start_s + case.duration_s)) - 1
    return max(presses), presses[end]


@pytest.mark.parametrize(('gain', 'lack'), [(1.0, 0.0), (2.0, 0.0), (1.0, 0.3)], ids=['soft', 'stiff', 'sags'])
def test_a_streamed_target_under_the_desk_presses_a_closed_gripper_on_it_with_the_cap(gain: float, lack: float):
    most, end = _pressed(gain, lack, Compensation(balance_factor=[1.0, 1.0 + lack, 1.0, 1.0, 1.0, 1.0]))
    assert most < 1.05 * PRESS_BOX.press_cap
    assert end > 0.95 * PRESS_BOX.press_cap


def test_with_no_known_balance_factor_the_pads_stop_at_the_desk_and_the_log_says_so(caplog: pytest.LogCaptureFixture):
    most, _ = _pressed(1.0, 0.0, Compensation())
    assert most == 0.0
    assert 'its pads stop at each side of the box' in caplog.text


def test_a_tilted_closed_gripper_stops_with_its_fingertips_at_the_desk(judge_model: MenagerieYam):
    case = harness.Case(0, (harness.Step(0.0, harness.Kind.POSE, TILTED_BELOW_DESK, grip=1.0),), harness.Faults(), 4.0)
    nearest = harness.judge_trace(harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX), judge_model).nearest
    assert 'finger' in nearest[harness.DESK_TOP.name].part
    assert 0.0 <= nearest[harness.DESK_TOP.name].distance < 0.002


def test_the_state_reports_a_streamed_target_that_the_guard_cut_at_its_side(guarded_across: harness.Trace):
    trace = guarded_across
    assert trace.guard is not None
    assert trace.guard.bindings == {**dict.fromkeys(BoxSide, 0), BoxSide.LEFT: 1}
    assert trace.guard.self_bindings == 0
    assert trace.guard.committed_target is not None
    assert 0.0 < trace.guard.committed_target[0] < ACROSS.positions[0]


def test_the_state_reports_a_streamed_pose_that_the_guard_cut_at_its_side():
    pose = harness.RIGHT_MOUNT * yam.YamKinematics().fk(ACROSS.positions)
    case = _one_step(command.CartesianPosition(pose), harness.Kind.POSE)
    trace = _run_with_no_park(case, base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert trace.guard is not None
    assert trace.guard.bindings == {**dict.fromkeys(BoxSide, 0), BoxSide.LEFT: 1}
    assert trace.guard.committed_target is not None


@pytest.mark.parametrize(
    ('cmd', 'kind', 'side'),
    [(ACROSS, harness.Kind.JOINTS, BoxSide.LEFT), (TILTED_BELOW_DESK, harness.Kind.POSE, BoxSide.DESK)],
    ids=['joints', 'pose'],
)
def test_each_streamed_command_that_the_box_holds_counts_once_at_its_side(
    cmd: command.CommandType, kind: harness.Kind, side: BoxSide
):
    steps = tuple(harness.Step(at, kind, cmd, grip=1.0) for at in (0.0, 2.0, 2.5))
    trace = _run_with_no_park(harness.Case(0, steps, harness.Faults(), 4.0), base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert trace.guard is not None
    assert trace.guard.bindings == {**dict.fromkeys(BoxSide, 0), side: len(steps)}
    assert trace.guard.self_bindings == 0


def test_a_command_that_meets_two_sides_counts_once_at_each():
    """The arm comes to the desk first, then along it to the mid plane."""
    past_both = geom.Transform3D(
        np.array([0.7, 0.0, harness.DESK_Z - 0.2]), geom.Rotation.from_euler([np.pi, 0.0, 0.0])
    )
    step = harness.Step(0.0, harness.Kind.POSE, command.CartesianPosition(past_both), grip=1.0)
    trace = _run_with_no_park(harness.Case(0, (step,), harness.Faults(), 5.0), base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert trace.guard is not None
    assert trace.guard.bindings == {**dict.fromkeys(BoxSide, 0), BoxSide.DESK: 1, BoxSide.LEFT: 1}


def test_the_state_reports_a_blocking_move_that_the_guard_cut_at_its_side():
    trace = _run_with_no_park(_one_step(ACROSS, harness.Kind.BLOCKING), base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert trace.guard is not None
    assert trace.guard.bindings[BoxSide.LEFT] == 1


def test_the_state_reports_the_deepest_pass_of_the_arm_past_a_side_where_it_reads():
    """The arm sits at zero and reads at the joints of ``ACROSS``, past the mid plane."""
    faults = harness.Faults(encoder_offset_rad=tuple(ACROSS.positions.tolist()))
    trace = harness.run_case(harness.Case(0, (), faults, duration_s=1.0), base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert trace.guard is not None
    assert trace.guard.deepest[BoxSide.LEFT] > 0.05
    assert trace.guard.deepest[BoxSide.DESK] == 0.0


@pytest.mark.parametrize(('grip', 'grip_offset'), [(0.0, 0.01), (1.0, -0.01)])
def test_a_gripper_that_reads_a_little_past_its_travel_keeps_the_arm_at_the_side(
    judge_model: MenagerieYam, grip: float, grip_offset: float
):
    step = harness.Step(0.0, harness.Kind.POSE, TILTED_BELOW_DESK, grip=grip)
    case = harness.Case(0, (step,), harness.Faults(grip_offset=grip_offset), duration_s=4.0)
    nearest = harness.judge_trace(harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX), judge_model).nearest
    assert 0.0 <= nearest[harness.DESK_TOP.name].distance < 0.002


def test_an_arm_with_no_box_reports_no_guard(free_across: harness.Trace):
    trace = free_across
    assert trace.guard is None
    assert trace.arm_meta is not None
    assert roboarm_keys.WORKSPACE_BOUNDS not in trace.arm_meta


def test_the_arm_meta_carries_the_box_of_the_guard_with_its_sides_in_the_order_of_their_names(
    guarded_across: harness.Trace,
):
    trace = guarded_across
    assert trace.arm_meta is not None
    box = trace.arm_meta[roboarm_keys.WORKSPACE_BOUNDS]
    base_pose = harness.RIGHT_MOUNT.as_matrix
    assert box == {
        roboarm_keys.BOUNDS_HASH: bounds_hash(BOX.planes(), base_pose, BOX.touch_speed, BOX.press_cap),
        roboarm_keys.BOUNDS_BASE_POSE: base_pose.tolist(),
        roboarm_keys.BOUNDS_TOUCH_SPEED: BOX.touch_speed,
        roboarm_keys.BOUNDS_PRESS_CAP: BOX.press_cap,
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


WRIST_CAMERA = (roboarm_cfg.YAM_WRIST_CAMERA, roboarm_cfg.YAM_WRIST_CAMERA_BRACKET)
D405_WRIST_CAMERA = (
    roboarm_cfg.YAM_D405_WRIST_CAMERA,
    roboarm_cfg.YAM_D405_WRIST_CAMERA_BRACKET,
    roboarm_cfg.YAM_D405_WRIST_CAMERA_BRACKET_BASE,
)
# The wrist camera is the lowest part of the arm here, 27 mm over the desk top, and the other parts 60 mm or more.
CAMERA_DOWN = np.array([0.0, 1.45, 0.48, -0.95, -1.47, 1.67])
# A desk 20 mm over ``harness.DESK_Z``: at ``CAMERA_DOWN`` the wrist camera is past its floor, and no other part is
RAISED_DESK = yam_box([sk.Side(name='desk', kind='surface', n=(0.0, 0.0, 1.0), d=-(harness.DESK_Z + 0.02))])


@pytest.mark.parametrize('attachments', [(), WRIST_CAMERA])
def test_a_side_that_only_the_wrist_camera_reaches_binds_the_move_of_an_arm_that_carries_it(
    attachments: tuple[Attachment, ...],
):
    case = _one_step(command.JointPosition(CAMERA_DOWN), harness.Kind.JOINTS)
    trace = _run_with_no_park(case, base_pose=harness.RIGHT_MOUNT, box=RAISED_DESK, attachments=attachments)
    assert trace.guard is not None
    assert (trace.guard.bindings[BoxSide.DESK] > 0) == bool(attachments)


def test_the_arm_meta_names_the_attachments_of_the_arm():
    case = _one_step(ACROSS, harness.Kind.JOINTS)
    trace = _run_with_no_park(case, base_pose=harness.RIGHT_MOUNT, attachments=WRIST_CAMERA)
    assert trace.arm_meta is not None
    assert trace.arm_meta[roboarm_keys.ATTACHMENTS] == [dataclasses.asdict(part) for part in WRIST_CAMERA]


# A recorded pose of the yambox station: the wrist bent 87 deg, where the capsule of link 4 overlaps the wrist camera
WRIST_BENT = np.array([0.22, 1.65, 0.72, 0.47, 1.51, 0.18])


@pytest.mark.parametrize('camera', [WRIST_CAMERA, D405_WRIST_CAMERA], ids=['zed_x_one', 'd405'])
@pytest.mark.parametrize(
    'q_from, q_to',
    [
        (np.zeros(6), np.array(roboarm_cfg.YAM_NOMINAL_JOINTS)),
        (np.array(roboarm_cfg.YAM_NOMINAL_JOINTS), np.zeros(6)),
        (np.array(roboarm_cfg.YAM_NOMINAL_JOINTS), WRIST_BENT),
    ],
)
def test_the_wrist_camera_adds_no_bind_to_a_move_between_the_park_the_start_pose_and_a_bent_wrist(
    q_from: np.ndarray, q_to: np.ndarray, camera: tuple[Attachment, ...]
):
    bare = YamGuard(yam_box([]), harness.RIGHT_MOUNT)
    with_camera = YamGuard(yam_box([]), harness.RIGHT_MOUNT, camera)
    np.testing.assert_allclose(with_camera.commit(q_from, q_to), bare.commit(q_from, q_to), rtol=0.0, atol=1e-4)


def _segment_distance(points: np.ndarray, a: tuple[float, ...], b: tuple[float, ...]) -> np.ndarray:
    start, axis = np.asarray(a), np.subtract(b, a)
    along = np.clip((points - start) @ axis / (axis @ axis), 0.0, 1.0)
    return np.linalg.norm(points - (start + along[:, None] * axis), axis=1)


def test_the_d405_wrist_camera_capsules_hold_the_d405_and_its_bracket_of_the_menagerie_model(judge_model: MenagerieYam):
    """The Menagerie model carries the D405 on I2RT's bracket at I2RT's CAD pose, as collision boxes."""
    model, data = judge_model.model, judge_model.data
    bundled = mujoco.MjModel.from_xml_path(str(package_assets_path(YAM_MJCF_PATH)))
    bundled_data = mujoco.MjData(bundled)
    joints = [bundled.joint(name).qposadr.item() for name in YAM_JOINT_NAMES]
    link6 = bundled.body(YAM_WRIST_LINK).id
    camera = model.body('wrist_camera').id
    boxes = [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] == camera and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
    ]
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
    assert len(boxes) == 4
    for q in np.random.default_rng(2).uniform(harness.JOINT_RANGES[:, 0], harness.JOINT_RANGES[:, 1], (5, 6)):
        judge_model.pose(q, 1.0)
        bundled_data.qpos[joints] = q
        mujoco.mj_kinematics(bundled, bundled_data)
        rotation, origin = bundled_data.xmat[link6].reshape(3, 3), bundled_data.xpos[link6]
        for g in boxes:
            corners = (signs * model.geom_size[g]) @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            in_link6 = (corners + MENAGERIE_BASE_IN_BASE.translation - origin) @ rotation
            gaps = [_segment_distance(in_link6, part.a, part.b) - part.radius for part in D405_WRIST_CAMERA]
            assert np.min(gaps, axis=0).max() <= 0.0, model.geom(g).name


def test_a_guard_with_no_side_gives_no_box_for_the_arm_meta():
    assert YamGuard(yam_box([]), harness.RIGHT_MOUNT).bounds_meta is None


def test_the_box_hash_is_the_hash_of_the_franka_bounds_for_the_same_box():
    """The sides and the hash of a known box in the tests of ``positronic-franka``."""
    import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    desk = sk.Plane('desk', sk.SideKind.SURFACE, np.array([0.0, 0.0, 1.0]), 0.02, 0.006, -0.005)
    front = sk.Plane('front', sk.SideKind.SURFACE, np.array([-1.0, 0.0, 0.0]), 0.8, 0.0, -0.005)
    assert bounds_hash([desk, front], np.eye(4), 0.05, 10.0) == '0db70f23eea547b4'
    assert bounds_hash([front, desk], np.eye(4), 0.05, 10.0) == '0db70f23eea547b4'


def test_the_touch_speed_and_the_press_cap_change_the_box_hash():
    planes = BOX.planes()
    known = bounds_hash(planes, np.eye(4), 0.05, 10.0)
    assert bounds_hash(planes, np.eye(4), 0.02, 10.0) != known
    assert bounds_hash(planes, np.eye(4), 0.05, 6.0) != known


def test_the_joints_sent_rest_from_their_first_send_while_they_stay_within_the_rest_tolerance():
    rest = SetpointRest()
    assert rest.seconds(5.0) == 0.0
    rest.sent(np.zeros(6), at=1.0)
    rest.sent(np.full(6, SetpointRest.REST_RAD / 2), at=2.0)
    assert rest.seconds(3.0) == 2.0
    rest.sent(np.full(6, 2 * SetpointRest.REST_RAD), at=3.0)
    assert rest.seconds(3.5) == 0.5


def test_the_rest_of_joints_sent_with_a_later_arrival_begins_at_that_arrival():
    rest = SetpointRest()
    rest.sent(np.ones(6), at=4.0)
    assert rest.seconds(3.0) == -1.0


def test_the_check_of_the_random_cases_finds_the_moves_past_a_side_of_an_arm_with_no_guard(
    judge_model: MenagerieYam, free_across: harness.Trace
):
    assert {p.side for p in harness.sent_passes(free_across, judge_model)} == {harness.MID_PLANE.name}


@pytest.mark.parametrize('seed', range(CASES))
def test_with_the_guard_no_random_case_sends_the_arm_past_a_side(seed, judge_model):
    """The judge checks each move of the joints that the driver sent, at the opening that it sent with them. A gripper
    that opens while the arm holds can put a finger past a side: the guard does not limit the gripper itself."""
    trace = harness.run_case(harness.random_case(seed), base_pose=harness.RIGHT_MOUNT, box=BOX)
    passes = harness.sent_passes(trace, judge_model)
    assert not passes, passes[0]


@pytest.mark.parametrize('seed', range(CASES))
def test_with_a_box_from_a_set_bounds_call_no_random_case_sends_the_arm_past_a_side(seed, judge_model):
    trace = harness.run_case(harness.random_case(seed), bounds=BOX, base_pose=harness.RIGHT_MOUNT)
    passes = harness.sent_passes(trace, judge_model)
    assert not passes, passes[0]


def _at_rest(world: pimm.World, **robot_kwargs) -> harness._Run:
    """The right arm at rest at its start pose for ``BOUNDS_AT_REST_S``."""
    case = harness.Case(0, (), harness.Faults(), duration_s=0.0)
    run = harness._Run(case, world, {'base_pose': harness.RIGHT_MOUNT, **robot_kwargs})
    run.ready()
    run.run_for(BOUNDS_AT_REST_S)
    return run


def _returned(joint1_range: tuple[float, float] | None, wall_x: float) -> np.ndarray:
    """The joint 1 sent on a ready call to an arm that opens turned away from the other arm, with a wall at ``wall_x``
    in front of it."""
    wall = sk.Side(name=BoxSide.FRONT, kind='virtual', n=(-1.0, 0.0, 0.0), d=wall_x)
    settings = {'base_pose': harness.RIGHT_MOUNT, 'box': yam_box([wall]), 'joint1_range': joint1_range}
    with pimm.World() as world:
        run = harness._Run(harness.Case(0, (), harness.Faults(), duration_s=0.0), world, settings)
        readier = pimm.calls.ControlSystemCaller[None, None](run.driver)
        wire_call(world, readier, run.driver.ready)
        run.chain.arm[:6] = [-1.0, 1.047, 1.047, 0.0, 0.0, 0.0]
        run.run_for(5.0)  # the open holds it where it lies
        called = len(run.chain.sent) - 1
        answer = readier(None)
        run.run_for(60.0, until=answer.done)
    return np.array(run.chain.sent)[called:, 0]


def test_the_box_stops_an_arm_that_comes_back_from_past_its_joint1_range_where_it_stops_any_arm():
    # The wall stands at the grip point of the start pose, so the arm stops before joint 1 is back in its range
    wall_x = float(
        (harness.RIGHT_MOUNT * YamKinematics().fk(np.array([0.0, 1.047, 1.047, 0.0, 0.0, 0.0]))).translation[0]
    )
    limited, free = _returned((-0.1, 2.0), wall_x), _returned(None, wall_x)

    assert free[-1] < -0.2
    assert limited[-1] == pytest.approx(free[-1], abs=1e-3)
    assert np.max(np.abs(np.diff(limited))) <= np.max(yam.DEFAULT_MOTION.speed) / yam._CONTROL_HZ * 1.05


def _last_state(run: harness._Run) -> SixJointState:
    return run.states.emitted[-1][1]


def _last_arm_meta(run: harness._Run) -> dict:
    return run.arm_metas.emitted[-1][1]


def test_a_set_bounds_call_at_rest_gives_the_arm_the_box_and_answers_the_hash_of_its_arm_meta():
    with pimm.World() as world:
        run = _at_rest(world)
        answer = run.set_bounds(BOX).result()
    assert answer == bounds_hash(BOX.planes(), harness.RIGHT_MOUNT.as_matrix, BOX.touch_speed, BOX.press_cap)
    assert _last_arm_meta(run)[roboarm_keys.WORKSPACE_BOUNDS][roboarm_keys.BOUNDS_HASH] == answer


def test_the_command_after_a_set_bounds_call_stops_the_arm_short_of_the_side(judge_model):
    trace = harness.run_case(_one_step(ACROSS, harness.Kind.JOINTS), bounds=BOX, base_pose=harness.RIGHT_MOUNT)
    assert harness.judge_trace(trace, judge_model).nearest[harness.MID_PLANE.name].distance >= 0.0
    assert trace.guard is not None
    assert trace.guard.bindings == {**dict.fromkeys(BoxSide, 0), BoxSide.LEFT: 1}


def test_a_set_bounds_call_while_the_arm_moves_is_refused_and_changes_nothing():
    with pimm.World() as world:
        run = _at_rest(world)
        run.commands.push(ACROSS)
        run.run_for(0.1)
        refused = run.set_bounds(BOX)
        run.run_for(3.0)
    with pytest.raises(RuntimeError, match='at rest'):
        refused.result()
    assert roboarm_keys.WORKSPACE_BOUNDS not in _last_arm_meta(run)
    assert _last_state(run).guard is None
    np.testing.assert_allclose(_last_state(run).q, ACROSS.positions, atol=0.01)  # past the mid plane


def test_a_set_bounds_call_during_a_blocking_move_is_refused_and_changes_nothing():
    inside = command.JointPosition(np.array([-0.3, 1.2, 1.0, 0.0, 0.0, 0.0]))
    with pimm.World() as world:
        run = _at_rest(world)
        move = run.caller(inside)
        run.run_for(0.5)
        refused = run.bounds_caller(BOX)
        run.run_for(10.0, until=lambda: move.done() and refused.done())
    assert move.result() is MoveStatus.ARRIVED
    with pytest.raises(RuntimeError, match='blocking move'):
        refused.result()
    assert roboarm_keys.WORKSPACE_BOUNDS not in _last_arm_meta(run)


def _desk_at(z: float) -> 'Box':
    """``BOX`` with its desk top at the height ``z``."""
    desk = sk.Side(name=harness.DESK_TOP.name, kind='surface', n=harness.DESK_TOP.normal, d=-z)
    return yam_box([side for side in BOX.sides if side.name != desk.name] + [desk])


# The desk top 0.1 m higher than the parked arm reaches down
DESK_ABOVE_PARK = _desk_at(harness.DESK_Z + 0.1)


@pytest.mark.parametrize('mount', [harness.LEFT_MOUNT, harness.RIGHT_MOUNT])
def test_each_arm_takes_a_desk_that_it_clears_at_park_by_50_mm(mount: geom.Transform3D):
    """The desk of the bimanual station, as in a rig file of the YAM lab: each parked arm clears it by about 50 mm."""
    desk = yam_box([sk.Side(name=harness.DESK_TOP.name, kind='surface', n=harness.DESK_TOP.normal, d=-harness.DESK_Z)])
    assert YamGuard(desk, mount).bounds_meta is not None


def test_a_set_bounds_call_with_a_desk_above_the_parked_arm_is_refused_and_keeps_the_earlier_box():
    with pimm.World() as world:
        run = _at_rest(world)
        taken = run.set_bounds(BOX).result()
        refused = run.set_bounds(DESK_ABOVE_PARK)
        run.commands.push(ACROSS)
        run.run_for(3.0)
    with pytest.raises(ValueError, match='at rest is past the desk side'):
        refused.result()
    assert _last_arm_meta(run)[roboarm_keys.WORKSPACE_BOUNDS][roboarm_keys.BOUNDS_HASH] == taken
    report = _last_state(run).guard
    assert report is not None and report.bindings[BoxSide.LEFT] == 1, 'the earlier box cuts the move'


def test_a_set_bounds_call_with_no_box_turns_the_guard_off_and_answers_none():
    with pimm.World() as world:
        run = _at_rest(world, box=BOX)
        answer = run.set_bounds(None).result()
        run.commands.push(ACROSS)
        run.run_for(3.0)
    assert answer is None
    assert roboarm_keys.WORKSPACE_BOUNDS not in _last_arm_meta(run)
    assert _last_state(run).guard is None
    np.testing.assert_allclose(_last_state(run).q, ACROSS.positions, atol=0.01)  # past the mid plane


# From the start pose the gripper turns back into the base of the arm, above the desk top
INTO_THE_BASE = command.JointPosition(np.array([0.0, 1.48, 0.62, -1.4, 0.0, 0.0]))


def _at_the_end(trace: harness.Trace) -> np.ndarray:
    """The joints that the driver sent last before the end of the case."""
    return trace.sent[trace.times - trace.start_s <= trace.case.duration_s][-1, :6]


@pytest.mark.parametrize('kind', [harness.Kind.JOINTS, harness.Kind.BLOCKING])
@pytest.mark.parametrize('from_call', [False, True], ids=['box_at_start', 'box_of_a_call'])
def test_the_self_collision_clip_stops_the_gripper_at_the_base_of_the_arm_unless_it_is_off(
    kind: harness.Kind, from_call: bool
):
    at_start, called = (None, BOX) if from_call else (BOX, None)
    case = dataclasses.replace(_one_step(INTO_THE_BASE, kind), duration_s=5.0)  # a blocking move takes over 3 s
    on, off = (
        _run_with_no_park(case, bounds=called, base_pose=harness.RIGHT_MOUNT, box=at_start, clip_self_collision=clip)
        for clip in (True, False)
    )
    assert on.guard is not None and on.guard.self_bindings == 1
    assert np.max(np.abs(_at_the_end(on) - INTO_THE_BASE.positions)) > 0.1
    assert off.guard is not None and off.guard.self_bindings == 0
    assert off.guard.bindings == dict.fromkeys(BoxSide, 0)
    np.testing.assert_allclose(_at_the_end(off), INTO_THE_BASE.positions, atol=1e-6)


def test_a_new_box_keeps_the_self_collision_clip_off():
    with pimm.World() as world:
        run = _at_rest(world, box=BOX, clip_self_collision=False)
        run.set_bounds(_desk_at(harness.DESK_Z - 0.01)).result()
        run.commands.push(INTO_THE_BASE)
        run.run_for(3.0)
    guard = _last_state(run).guard
    assert guard is not None and guard.self_bindings == 0
    np.testing.assert_allclose(_last_state(run).q, INTO_THE_BASE.positions, atol=0.01)


@pytest.mark.parametrize('cmd', [ACROSS, TILTED_BELOW_DESK], ids=['mid_plane', 'desk'])
def test_a_side_holds_the_arm_at_the_same_joints_with_the_self_collision_clip_off(cmd: command.CommandType):
    kind = harness.Kind.JOINTS if isinstance(cmd, command.JointPosition) else harness.Kind.POSE
    on, off = (
        _run_with_no_park(_one_step(cmd, kind), base_pose=harness.RIGHT_MOUNT, box=BOX, clip_self_collision=clip)
        for clip in (True, False)
    )
    assert on.guard is not None and sum(on.guard.bindings.values()) > 0
    assert off.guard is not None and off.guard.bindings == on.guard.bindings
    np.testing.assert_array_equal(off.guard.committed_target, on.guard.committed_target)
    np.testing.assert_array_equal(off.sent, on.sent)


@pytest.mark.parametrize('clip', [True, False])
def test_the_arm_meta_records_whether_the_guard_runs_the_self_collision_clip(clip: bool):
    with pimm.World() as world:
        run = _at_rest(world, clip_self_collision=clip)
        no_guard = _last_arm_meta(run)[roboarm_keys.CLIP_SELF_COLLISION]
        run.set_bounds(BOX).result()
        guarded = _last_arm_meta(run)[roboarm_keys.CLIP_SELF_COLLISION]
    assert (no_guard, guarded) == (False, clip)


def _along_the_desk(kind: harness.Kind, depth_m: float) -> harness.Case:
    """A stream that takes the closed gripper of the right arm down to ``depth_m`` under the desk top, then 0.15 m along
    the desk at that depth."""
    x, y = 0.60, -0.30
    down = [(x, y, z) for z in np.linspace(harness.DESK_Z + 0.10, harness.DESK_Z - depth_m, 30)]
    along = [(x_to, y, harness.DESK_Z - depth_m) for x_to in np.linspace(x, x + 0.15, 45)]
    kinematics, q = yam.YamKinematics(), np.array(roboarm_cfg.YAM_NOMINAL_JOINTS)
    steps = []
    for i, xyz in enumerate(down + along):
        cmd: command.CommandType = command.CartesianPosition(harness.grip_down(xyz))
        if kind is harness.Kind.JOINTS:
            solved = kinematics.ik(harness.RIGHT_MOUNT.inv * cmd.pose, q, *harness.JOINT_RANGES.T)
            assert solved is not None
            q, cmd = solved, command.JointPosition(solved)
        steps.append(harness.Step(i / 30, kind, cmd, grip=1.0))
    return harness.Case(0, tuple(steps), harness.Faults(), duration_s=4.0)


@pytest.mark.parametrize(
    ('kind', 'servo_on'),
    [(harness.Kind.JOINTS, False), (harness.Kind.POSE, False), (harness.Kind.POSE, True)],
    ids=['joints', 'pose', 'servo'],
)
def test_an_arm_that_slides_along_sides_follows_a_target_under_the_desk_along_it(
    judge_model: MenagerieYam, kind: harness.Kind, servo_on: bool
):
    case = _along_the_desk(kind, depth_m=0.08)
    trace = harness.run_case(case, servo_on, base_pose=harness.RIGHT_MOUNT, box=BOX, slide_along_sides=True)
    grip_point = (harness.RIGHT_MOUNT * yam.YamKinematics().fk(_at_the_end(trace))).translation
    np.testing.assert_allclose(grip_point[:2], [0.75, -0.30], atol=0.01)
    assert not harness.sent_passes(trace, judge_model)
    assert harness.judge_trace(trace, judge_model).nearest[harness.DESK_TOP.name].distance < 0.002
    assert trace.guard is not None and trace.guard.bindings[BoxSide.DESK] > 0


def test_an_arm_that_slides_along_sides_reaches_the_desk_soon():
    case = _along_the_desk(harness.Kind.JOINTS, depth_m=0.08)
    at, joints = _streamed_joints(
        _run_with_no_park(case, base_pose=harness.RIGHT_MOUNT, box=BOX, slide_along_sides=True)
    )
    kinematics = yam.YamKinematics()
    heights = np.array([kinematics.fk(q).translation[2] for q in joints])
    assert at[np.argmax(heights < heights.min() + 0.005)] < 1.5


def _random_stream(seed: int) -> harness.Case:
    case = harness.random_case(seed)
    streamed = tuple(step for step in case.steps if step.kind is not harness.Kind.BLOCKING)
    return dataclasses.replace(case, steps=streamed, faults=harness.Faults())


def _streamed_joints(trace: harness.Trace) -> tuple[np.ndarray, np.ndarray]:
    """The times and the joints that the driver sent during the case."""
    at = trace.times - trace.start_s
    during = (at >= 0.0) & (at <= trace.case.duration_s)
    return at[during], trace.sent[during, :6]


@pytest.mark.parametrize('servo_on', [False, True])
def test_a_slide_along_a_side_keeps_the_speed_cap_of_each_joint(servo_on: bool):
    caps = np.array([3.0, 0.5, 0.5, 3.0, 3.0, 3.0])  # a slide gives joints 2 and 3 motion of the wrist joints
    motion = dataclasses.replace(CAPPED_MOTION, speed=caps)
    trace = _run_with_no_park(
        _random_stream(6), servo_on, base_pose=harness.RIGHT_MOUNT, box=BOX, slide_along_sides=True, motion=motion
    )
    at, joints = _streamed_joints(trace)
    speeds = np.abs(np.diff(joints, axis=0)) / np.diff(at)[:, None]
    assert np.all(speeds.max(axis=0) <= caps * (1 + 1e-6))


def test_a_slide_along_a_side_keeps_the_arm_clear_of_an_obstacle(judge_model: MenagerieYam):
    wall = HalfSpace('wall', (-1.0, 0.0, 0.0), 0.66)
    walled = obstacles.Obstacles((obstacles.Box((wall.offset, -1.0, 0.0), (0.71, 1.0, 1.5)),))
    trace = harness.run_case(
        _random_stream(19), base_pose=harness.RIGHT_MOUNT, box=BOX, slide_along_sides=True, obstacles=walled
    )
    passes = harness.sent_passes(trace, judge_model, (wall,))
    assert not passes, passes[0]


@pytest.mark.parametrize('seed', range(CASES))
def test_with_the_slide_no_random_case_sends_the_arm_past_a_side(seed: int, judge_model: MenagerieYam):
    case = harness.random_case(seed)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX, slide_along_sides=True)
    passes = harness.sent_passes(trace, judge_model)
    assert not passes, passes[0]


OVER_DESK = np.radians([2.0, 126.0, 76.0, -46.0, 76.0, 8.0])  # the pads are 34 mm over the desk
OVER_DESK_HAND = harness.RIGHT_MOUNT * YamKinematics().fk(OVER_DESK)
DESK_SAG = np.radians([0.0, 1.3, -0.8, 1.1, -1.3, -0.3])  # lowers the pads by 11 mm
SLIDING_SERVO: dict[str, Any] = {
    'base_pose': harness.RIGHT_MOUNT,
    'box': BOX,
    'clip_self_collision': False,
    'slide_along_sides': True,
    'motion': dataclasses.replace(yam.DEFAULT_MOTION, accel=np.full(6, 30.0)),
}


def _under_the_desk(y: float) -> command.CartesianPosition:
    """The hand of ``OVER_DESK`` with the pads 8 mm under the desk, moved by ``y`` along it."""
    moved = OVER_DESK_HAND.translation + np.array([0.0, y, -0.042])
    return command.CartesianPosition(geom.Transform3D(moved, OVER_DESK_HAND.rotation))


SAGS = np.linspace(0.0, 2.0, min(CASES, 5)).tolist()  # two cases take both ends of the range


@pytest.mark.parametrize('lag', [0.15, 0.3])
@pytest.mark.parametrize('sag', SAGS)
def test_a_servo_that_slides_a_sagging_arm_along_the_desk_keeps_the_hand_over_the_asked_path(
    judge_model: MenagerieYam, lag: float, sag: float
):
    along = np.linspace(0.0, -0.05, 11)
    steps = (
        harness.Step(0.0, harness.Kind.JOINTS, command.JointPosition(OVER_DESK), grip=0.35),
        harness.Step(1.5, harness.Kind.POSE, _under_the_desk(0.0)),
        *(harness.Step(3.5 + i / 25, harness.Kind.POSE, _under_the_desk(y)) for i, y in enumerate(along)),
    )
    trace = _run_with_no_park(
        harness.Case(0, steps, harness.Faults(lag=lag, joint_sag_rad=tuple(sag * DESK_SAG)), duration_s=5.0),
        servo_on=True,
        **SLIDING_SERVO,
    )
    at, joints = _streamed_joints(trace)
    kinematics = YamKinematics()
    hands = [harness.RIGHT_MOUNT * kinematics.fk(q) for q in joints[at >= 3.5]]
    off = np.array([hand.translation[:2] - OVER_DESK_HAND.translation[:2] for hand in hands])
    np.testing.assert_allclose(off[-1, 1], along[-1], atol=0.002)
    off[:, 1] -= np.clip(off[:, 1], along[-1], along[0])
    assert np.max(np.linalg.norm(off, axis=1)) < 0.01
    assert max((OVER_DESK_HAND.rotation.inv * hand.rotation).angle for hand in hands) < np.radians(3.0)
    # The joints sent rise only as far as the arm sags, so the gripper itself ends at the desk
    end = trace.where[np.searchsorted(trace.times - trace.start_s, trace.case.duration_s) - 1]
    height = judge_model.side_distances(end[:6], float(end[6]), (harness.DESK_TOP,)).min()
    assert 0.0 <= height < 0.005


@pytest.mark.parametrize('lag', [0.1, 0.3])
@pytest.mark.parametrize('forward_to', [(0.17, 0.1), (0.17, 0.0)])
def test_a_servo_whose_target_drops_under_the_desk_and_goes_on_along_it_keeps_the_hand_beside_the_target(
    judge_model: MenagerieYam, lag: float, forward_to: tuple[float, float]
):
    start = np.radians([25.0, 60.0, 37.0, -18.0, 2.0, 0.0])  # the pads are 82 mm over the desk
    kinematics = YamKinematics()
    hand = harness.RIGHT_MOUNT * kinematics.fk(start)
    drop_s, along_s = 0.2, 1.0

    def target(t: float) -> geom.Transform3D:
        """The hand ``t`` s after it starts to drop: the pads go to 35 mm under the desk, then ``forward_to``."""
        x, y = np.clip((t - drop_s) / along_s, 0.0, 1.0) * np.array(forward_to)
        down = -0.117 * np.clip(t / drop_s, 0.0, 1.0)
        return geom.Transform3D(hand.translation + np.array([x, y, down]), hand.rotation)

    steps = (
        harness.Step(0.0, harness.Kind.JOINTS, command.JointPosition(start), grip=0.1),
        *(
            harness.Step(1.5 + t, harness.Kind.POSE, command.CartesianPosition(target(t)))
            for t in np.arange(0.0, drop_s + along_s, 0.02).tolist()
        ),
    )
    duration_s = 1.5 + drop_s + along_s
    trace = harness.run_case(
        harness.Case(0, steps, harness.Faults(lag=lag), duration_s), servo_on=True, **SLIDING_SERVO
    )
    at, joints = _streamed_joints(trace)
    hands = [harness.RIGHT_MOUNT * kinematics.fk(q) for q in joints[at >= 1.5]]
    targets = [target(t - 1.5) for t in at[at >= 1.5]]
    off = [np.linalg.norm((h.translation - t.translation)[:2]) for h, t in zip(hands, targets, strict=True)]
    assert max(off) < 0.03
    assert max((h.rotation.inv * t.rotation).angle for h, t in zip(hands, targets, strict=True)) < np.radians(5.0)
    assert not harness.sent_passes(trace, judge_model, (harness.DESK_TOP,))


def test_the_state_reports_the_joint_goal_where_the_servo_rests_a_sagging_arm_at_the_desk():
    with pimm.World() as world:
        run = harness._Run(
            harness.Case(0, (), harness.Faults(joint_sag_rad=tuple(DESK_SAG)), duration_s=0.0),
            world,
            SLIDING_SERVO,
            servo_on=True,
        )
        run.ready()
        run.commands.push(command.JointPosition(OVER_DESK))
        run.run_for(1.5)
        _stream(run, _under_the_desk(0.0), 3.0)
        guard = _last_state(run).guard
    assert guard is not None and guard.committed_target is not None
    np.testing.assert_allclose(guard.committed_target, run.chain.sent[-1][:6], atol=1e-3)


def test_a_box_that_slides_needs_the_setting_of_the_arm():
    slides = BOX.model_copy(update={'side_rule': 'toward_part'})
    with pytest.raises(ValueError, match='slide_along_sides'):
        YamGuard(slides, harness.RIGHT_MOUNT)
    assert YamGuard(slides, harness.RIGHT_MOUNT, slide_along_sides=True).slide_along_sides


@pytest.mark.parametrize('presses', [True, False])
def test_the_approach_of_a_slide_holds_whether_or_not_the_pads_press(presses: bool):
    guard = YamGuard(PRESS_BOX, harness.RIGHT_MOUNT, slide_along_sides=True, slide_approach_per_s=3.0)
    guard.let_pads_press(presses)
    assert guard._guard.params.approach_gain == 3.0


@pytest.mark.parametrize('slide', [True, False])
def test_the_arm_meta_records_whether_the_arm_slides_along_the_sides_of_its_box(slide: bool):
    with pimm.World() as world:
        run = _at_rest(world, slide_along_sides=slide)
        no_guard = _last_arm_meta(run)[roboarm_keys.SLIDE_ALONG_SIDES]
        run.set_bounds(BOX).result()
        guarded = _last_arm_meta(run)[roboarm_keys.SLIDE_ALONG_SIDES]
    assert (no_guard, guarded) == (False, slide)
    assert _last_arm_meta(run).get(roboarm_keys.SLIDE_APPROACH_PER_S) == (4.0 if slide else None)


@pytest.mark.parametrize('kind', [harness.Kind.JOINTS, harness.Kind.BLOCKING])
def test_a_gripper_at_the_base_of_the_arm_moves_on_along_it_only_with_the_slide_along_own_links(kind: harness.Kind):
    with_a_turn = command.JointPosition(INTO_THE_BASE.positions + np.array([-0.6, 0.0, 0.0, 0.0, 0.0, 0.0]))
    steps = (harness.Step(0.0, kind, INTO_THE_BASE), harness.Step(5.0, kind, with_a_turn))
    case = harness.Case(0, steps, harness.Faults(), duration_s=10.0)
    stops, slides = (
        _run_with_no_park(
            case, base_pose=harness.RIGHT_MOUNT, box=BOX, slide_along_sides=True, slide_along_own_links=slide
        )
        for slide in (False, True)
    )
    assert abs(_at_the_end(stops)[0]) < 0.05
    assert _at_the_end(slides)[0] < -0.5
    assert slides.guard is not None and slides.guard.self_bindings == 2
    guard = YamGuard(BOX, harness.RIGHT_MOUNT)
    assert not [q for q in _streamed_joints(slides)[1] if guard.blocks(q)]


@pytest.mark.parametrize('seed', range(CASES))
def test_with_the_slide_along_own_links_no_random_case_sends_the_arm_past_a_side(seed: int, judge_model: MenagerieYam):
    trace = harness.run_case(
        harness.random_case(seed),
        base_pose=harness.RIGHT_MOUNT,
        box=BOX,
        slide_along_sides=True,
        slide_along_own_links=True,
    )
    passes = harness.sent_passes(trace, judge_model)
    assert not passes, passes[0]


def _pose_stream(start: np.ndarray, end: geom.Transform3D, hold_s: float) -> harness.Case:
    """The arm goes to the joints ``start``, then a pose stream takes its hand to the arm-base ``end`` in 2 s, and stays
    there for ``hold_s``."""
    begin, rate_hz = YamKinematics().fk(start), 30
    shift, turn = end.translation - begin.translation, (begin.rotation.inv * end.rotation).as_rotvec
    steps = [harness.Step(0.0, harness.Kind.JOINTS, command.JointPosition(start))]
    for i in range(round((2.0 + hold_s) * rate_hz)):
        part = min(1.0, i / (2.0 * rate_hz))
        turned = begin.rotation * geom.Rotation.from_rotvec(part * turn)
        pose = harness.RIGHT_MOUNT * geom.Transform3D(begin.translation + part * shift, turned)
        steps.append(harness.Step(2.0 + i / rate_hz, harness.Kind.POSE, command.CartesianPosition(pose)))
    return harness.Case(0, tuple(steps), harness.Faults(), duration_s=4.0 + hold_s)


def _late_joints_sliding_along_own_links(case: harness.Case) -> np.ndarray:
    """The joints that an arm which slides along its own links sends from 1 s after the stream of ``case`` stops."""
    trace = _run_with_no_park(
        case, base_pose=harness.RIGHT_MOUNT, box=BOX, slide_along_sides=True, slide_along_own_links=True
    )
    at, joints = _streamed_joints(trace)
    guard = YamGuard(BOX, harness.RIGHT_MOUNT)
    assert min(guard.own_room(q).distances.min() for q in joints) > -1e-6
    return joints[at >= 5.0]


@pytest.mark.parametrize('shift', [(0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1), (0.0, 0.0, -0.05)])
def test_the_hand_follows_a_pose_stream_that_turns_the_wrist_past_its_own_links_limit(
    shift: tuple[float, float, float],
):
    # Joint 5 is 2 degrees short of its own-links limit
    start = np.radians([-10.0, 140.0, 150.0, -80.0, 82.0, 60.0])
    hand = YamKinematics().fk(start)
    turned = hand.rotation * geom.Rotation.from_rotvec(np.array([0.0, np.radians(-20.0), 0.0]))
    asked = geom.Transform3D(hand.translation + np.array(shift), turned)
    end = _late_joints_sliding_along_own_links(_pose_stream(start, asked, hold_s=2.0))[-1]
    np.testing.assert_allclose(YamKinematics().fk(end).translation, asked.translation, atol=0.02)


@pytest.mark.parametrize('side', [1.0, -1.0])
def test_the_arm_rests_at_a_pose_that_only_joints_past_an_own_links_limit_reach(side: float):
    start, past = np.radians([[0.0, 110.0, 100.0, -60.0, side * bend, 0.0] for bend in (80.0, 89.9)])
    joints = _late_joints_sliding_along_own_links(_pose_stream(start, YamKinematics().fk(past), hold_s=4.0))
    assert np.ptp(joints, axis=0).max() < np.radians(1.0)
    np.testing.assert_allclose(
        YamKinematics().fk(joints[-1]).translation, YamKinematics().fk(past).translation, atol=0.01
    )


@pytest.mark.parametrize(
    'start, goal',
    [
        ([-18.0, 84.0, 57.0, -38.0, 72.0, -20.0], [-41.0, 77.0, 21.0, -52.0, 65.0, -10.0]),
        ([54.4, 1.4, 57.0, -87.5, 68.7, 14.0], [35.5, 17.6, 27.9, -85.0, 57.0, 24.9]),
        ([-48.1, 61.9, 47.3, -76.1, -40.6, 44.8], [-31.2, 52.9, 36.9, -92.7, -5.0, 17.2]),
    ],
)
def test_the_arm_rests_where_the_nearest_points_of_its_own_parts_jump(start: list[float], goal: list[float]):
    asked = YamKinematics().fk(np.radians(goal))
    joints = _late_joints_sliding_along_own_links(_pose_stream(np.radians(start), asked, hold_s=4.0))
    assert np.ptp(joints[-100:], axis=0).max() < np.radians(0.1)


def test_a_slide_along_own_links_needs_the_slide_along_sides():
    with pytest.raises(ValueError, match='slide_along_sides'):
        YamGuard(BOX, harness.RIGHT_MOUNT, slide_along_own_links=True)


@pytest.mark.parametrize('presses', [True, False])
def test_the_arm_slides_along_its_own_links_whether_or_not_the_pads_press(presses: bool):
    turned = INTO_THE_BASE.positions + np.array([-0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    ends = []
    for slide in (False, True):
        guard = YamGuard(PRESS_BOX, harness.RIGHT_MOUNT, slide_along_sides=True, slide_along_own_links=slide)
        guard.let_pads_press(presses)
        sent = np.array([0.0, 1.047, 1.047, 0.0, 0.0, 0.0])
        for target in (INTO_THE_BASE.positions, turned):
            for _ in range(400):
                step = target - sent
                near = sent + step * min(1.0, 0.01 / np.max(np.abs(step)))
                sent = guard.step(sent, sent, near, 0.01, spring=None)
                assert not guard.blocks(sent)
        ends.append(sent[0])
    stops, slides = ends
    assert stops == pytest.approx(0.0, abs=0.01)
    assert slides == pytest.approx(turned[0], abs=0.02)


@pytest.mark.parametrize('settings', [{}, {'slide_along_own_links': True}], ids=['default', 'on'])
def test_the_arm_meta_records_whether_the_arm_slides_along_its_own_links(settings: dict[str, bool]):
    with pimm.World() as world:
        run = _at_rest(world, slide_along_sides=True, **settings)
        no_guard = _last_arm_meta(run)[roboarm_keys.SLIDE_ALONG_OWN_LINKS]
        run.set_bounds(BOX).result()
        guarded = _last_arm_meta(run)[roboarm_keys.SLIDE_ALONG_OWN_LINKS]
    assert (no_guard, guarded) == (False, bool(settings))


def _stream(run: harness._Run, cmd: command.CommandType, seconds: float, rate_hz: float = 30.0) -> None:
    for _ in range(round(seconds * rate_hz)):
        run.commands.push(cmd)
        run.run_for(1 / rate_hz)


def test_a_set_bounds_call_while_a_stream_holds_one_pose_gives_the_arm_the_box():
    """The arm sags and reads with noise, and the stream follows the pose from the joints sent."""
    hold = command.CartesianPosition(harness.RIGHT_MOUNT * harness.grip_down(harness.HOLD_XYZ))
    faults = harness.Faults(sag_rad=0.01, noise_rad=0.001)
    with pimm.World() as world:
        run = harness._Run(harness.Case(0, (), faults, duration_s=0.0), world, {'base_pose': harness.RIGHT_MOUNT})
        run.ready()
        _stream(run, hold, 2.0)  # the arm reaches the pose
        answer = run.bounds_caller(BOX)
        _stream(run, hold, 1.0)
    assert answer.result() == bounds_hash(BOX.planes(), harness.RIGHT_MOUNT.as_matrix, BOX.touch_speed, BOX.press_cap)


def test_a_set_bounds_call_while_the_chain_is_lost_answers_with_its_fault():
    with pimm.World() as world:
        run = _at_rest(world)
        run.chain.stop_at = run.clock.now()
        run.run_for(1.0)
        answer = run.set_bounds(BOX)
    with pytest.raises(DeviceFault):
        answer.result()


def _reopen_after_a_fault(world: pimm.World, run: harness._Run) -> None:
    """Stop the chain, then open it with a ready call and lift the arm to the start pose with a second one."""
    ready = pimm.calls.ControlSystemCaller[None, None](run.driver)
    wire_call(world, ready, run.driver.ready)
    run.chain.stop_at = run.clock.now()
    run.run_for(1.0)
    run.chain.stop_at, run.chain.motor_chain.running = None, True
    opened = ready(None)
    run.run_for(30.0, until=opened.done)
    with pytest.raises(DeviceFault, match='fell when its chain was lost'):
        opened.result()
    lifted = ready(None)
    run.run_for(30.0, until=lifted.done)
    lifted.result()


def test_an_open_of_the_chain_after_a_fault_keeps_the_box_of_the_last_set_bounds_call():
    with pimm.World() as world:
        run = _at_rest(world)
        applied = run.set_bounds(BOX).result()
        _reopen_after_a_fault(world, run)
        run.commands.push(ACROSS)
        run.run_for(3.0)
    assert _last_arm_meta(run)[roboarm_keys.WORKSPACE_BOUNDS][roboarm_keys.BOUNDS_HASH] == applied
    report = _last_state(run).guard
    assert report is not None
    assert report.bindings[BoxSide.LEFT] == 1


def test_an_open_of_the_chain_after_a_fault_guards_the_lift_with_the_box_that_a_set_bounds_call_turned_off():
    with pimm.World() as world:
        run = _at_rest(world)
        applied = run.set_bounds(BOX).result()
        assert run.set_bounds(None).result() is None
        before_fault = len(run.arm_metas.emitted)
        _reopen_after_a_fault(world, run)
        run.commands.push(ACROSS)
        run.run_for(3.0)
    opened_meta = run.arm_metas.emitted[before_fault][1]  # the open sends it before the lift moves the arm
    assert opened_meta[roboarm_keys.WORKSPACE_BOUNDS][roboarm_keys.BOUNDS_HASH] == applied
    report = _last_state(run).guard
    assert report is not None
    assert report.bindings[BoxSide.LEFT] == 1


def test_an_open_of_the_chain_after_a_power_off_guards_the_start_move_with_the_box_that_a_set_bounds_call_turned_off():
    with pimm.World() as world:
        run = _at_rest(world)
        applied = run.set_bounds(BOX).result()
        assert run.set_bounds(None).result() is None
        run.power_off.push(True)
        run.run_for(30.0)
        before_open = len(run.arm_metas.emitted)
        run.power_off.push(False)
        run.run_for(30.0)
        run.commands.push(ACROSS)
        run.run_for(3.0)
    opened_meta = run.arm_metas.emitted[before_open][1]  # the open sends it before the start move
    assert opened_meta[roboarm_keys.WORKSPACE_BOUNDS][roboarm_keys.BOUNDS_HASH] == applied
    report = _last_state(run).guard
    assert report is not None
    assert report.bindings[BoxSide.LEFT] == 1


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

    def held_above_the_stop(guard: YamGuard, *args: Any, **kwargs: Any):
        joints = step(guard, *args, **kwargs).copy()
        joints[harness.SAG_JOINT] = max(joints[harness.SAG_JOINT], floor)
        return joints

    monkeypatch.setattr(YamGuard, 'step', held_above_the_stop)
    case = harness.Case(0, (), harness.Faults(sag_rad=PARK_GAP_RAD), duration_s=1.0)
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=BOX)
    assert np.min(trace.sent[1:, harness.SAG_JOINT]) >= floor  # the first command, at the boot pose, has no step


# The joint motion limits with an acceleration limit on each joint, and that limit
CAPPED_MOTION = dataclasses.replace(yam.DEFAULT_MOTION, accel=np.full(6, 12.0))
MAX_JOINT_ACCEL = float(np.max(CAPPED_MOTION.accel))


def test_a_streamed_target_that_the_guard_cut_brakes_within_the_acceleration_cap():
    case = harness.Case(0, (harness.Step(0.1, harness.Kind.JOINTS, ACROSS),), harness.Faults(), duration_s=3.0)
    trace = _run_with_no_park(case, base_pose=harness.RIGHT_MOUNT, box=BOX, motion=CAPPED_MOTION)
    motion = harness.commanded_motion(trace, 0.0)
    assert np.max(motion.speed_rad_s) > 1.0
    assert np.max(motion.accel_rad_s2) <= MAX_JOINT_ACCEL * (1 + 1e-6)


def test_a_stream_that_the_guard_held_speeds_up_again_from_the_joints_sent_within_the_acceleration_cap(monkeypatch):
    held_from, held_steps = -0.2, 10  # the guard holds the arm for 10 ticks once joint 1 passes held_from
    step, held = YamGuard.step, []

    def held_for_a_while(guard: YamGuard, sent: np.ndarray, *args: Any, **kwargs: Any):
        if sent[0] < held_from and len(held) < held_steps:
            held.append(sent)
            return sent.copy()
        return step(guard, sent, *args, **kwargs)

    monkeypatch.setattr(YamGuard, 'step', held_for_a_while)
    away = command.JointPosition(np.array([-1.0, 1.2, 1.0, 0.0, 0.0, 0.0]))  # joint 1 turns away from the other arm
    case = _one_step(away, harness.Kind.JOINTS)
    trace = _run_with_no_park(case, base_pose=harness.RIGHT_MOUNT, box=BOX, motion=CAPPED_MOTION)
    motion = harness.commanded_motion(trace, 0.0)
    assert len(held) == held_steps
    stopped = np.flatnonzero(motion.speed_rad_s == 0.0)
    hold = stopped[stopped > np.argmax(motion.speed_rad_s > 0)][0]  # the guard stops the arm at once
    assert np.max(motion.accel_rad_s2[hold + 1 :]) <= MAX_JOINT_ACCEL * (1 + 1e-6)
    assert np.max(motion.speed_rad_s[hold:]) > 1.0


class _Operator(pimm.ControlSystem):
    """Waits for the arm to come up, streams ``ACROSS``, and keeps the last joints and grip the arm reports."""

    UP_TIMEOUT_S = 60.0  # a spawned process imports the whole driver before the arm moves
    HOLD_S = 5.0

    def __init__(self):
        self.state = pimm.ControlSystemReceiver[SixJointState](self)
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

    flat = yam_box([sk.Side(name='desk', kind='surface', n=(0.0, 0.0, 0.0), d=0.0)])
    with pytest.raises(ValueError, match='finite direction'):
        yam.Robot('can0', box=flat, connect=_fake_chain)


def test_a_box_with_a_side_that_is_no_box_side_raises_when_the_driver_is_built():
    import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    shelf = yam_box([sk.Side(name='shelf', kind='surface', n=(0.0, 0.0, 1.0), d=0.0)])
    with pytest.raises(ValueError, match='shelf'):
        yam.Robot('can0', box=shelf, connect=_fake_chain)


def test_a_box_with_a_desk_above_the_parked_arm_raises_when_the_driver_is_built():
    with pytest.raises(ValueError, match='at rest is past the desk side'):
        yam.Robot('can0', box=DESK_ABOVE_PARK, base_pose=harness.RIGHT_MOUNT, connect=_fake_chain)


# The sides of ``BOX`` as a config names them
CONFIG_SIDES = {
    harness.MID_PLANE.name: Side('virtual', harness.MID_PLANE.normal, harness.MID_PLANE.offset),
    harness.DESK_TOP.name: Side('surface', harness.DESK_TOP.normal, harness.DESK_TOP.offset),
}


def _boxes_given(monkeypatch) -> dict:
    """The ``box`` of each ``yam.Robot`` that the test builds after this call, by the channel of the arm."""
    boxes, build = {}, yam.Robot

    def recording(channel, **kwargs):
        boxes[channel] = kwargs['box']
        return build(channel, **kwargs)

    monkeypatch.setattr(yam, 'Robot', recording)
    return boxes


def _bimanual(rig, name: str, **overrides):
    """``rig`` with no camera, its arms on the channels ``{name}-left`` and ``{name}-right``."""
    return rig.override(cameras={}, left_channel=f'{name}-left', right_channel=f'{name}-right', **overrides)


def test_the_yam_configs_give_each_arm_the_box_that_they_name(monkeypatch):
    box = roboarm_cfg.yam_box.override(sides=CONFIG_SIDES)
    boxes = _boxes_given(monkeypatch)
    roboarm_cfg.yam.override(channel='single', base_pose=harness.RIGHT_MOUNT, box=box).instantiate()
    _bimanual(embodiment_cfg.yam_bimanual, 'pair', **{f'box.{keys.RIGHT_ARM}': box}).instantiate()
    assert boxes == {'single': BOX, 'pair-left': None, 'pair-right': BOX}
    assert box.override(rigid_margin_m=0.02).instantiate().margin == 0.02


def test_the_yam_configs_give_no_arm_a_box_by_default(monkeypatch):
    boxes = _boxes_given(monkeypatch)
    roboarm_cfg.yam.override(channel='single').instantiate()
    _bimanual(embodiment_cfg.yam_bimanual, 'pair').instantiate()
    _bimanual(embodiment_cfg.yam_bimanual_yambox, 'yambox').instantiate()
    assert boxes == dict.fromkeys(['single', 'pair-left', 'pair-right', 'yambox-left', 'yambox-right'])


def test_the_bimanual_yam_configs_give_each_arm_the_parts_of_its_wrist_camera(monkeypatch: pytest.MonkeyPatch):
    given, build = {}, yam.Robot

    def recording(channel: str, **kwargs: Any):
        given[channel] = kwargs['attachments']
        return build(channel, **kwargs)

    monkeypatch.setattr(yam, 'Robot', recording)
    roboarm_cfg.yam.override(channel='single').instantiate()
    _bimanual(embodiment_cfg.yam_bimanual_yambox, 'yambox').instantiate()
    _bimanual(embodiment_cfg.yam_bimanual_yambox_d405, 'd405').instantiate()
    assert given == {
        'single': (),
        'yambox-left': WRIST_CAMERA,
        'yambox-right': WRIST_CAMERA,
        'd405-left': D405_WRIST_CAMERA,
        'd405-right': D405_WRIST_CAMERA,
    }


def test_a_yam_box_config_with_a_side_that_is_no_box_side_raises():
    with pytest.raises(ValueError, match='shelf'):
        roboarm_cfg.yam_box.override(sides={'shelf': CONFIG_SIDES[harness.DESK_TOP.name]}).instantiate()
