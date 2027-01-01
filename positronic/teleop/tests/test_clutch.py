import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from positronic import geom
from positronic.drivers.roboarm.models import GRIPPER_SITE, TROSSEN_MJCF_PATH, TROSSEN_WRIST_LINK
from positronic.teleop.clutch import CONTROLLER_AXES, TOOL_AXES, HandFilter, LeadCap, OperatorPosition, Tracker
from positronic.utils import package_assets_path


def test_an_operator_position_pickles_by_its_name():
    assert pickle.loads(pickle.dumps(OperatorPosition.BACK)) is OperatorPosition.BACK


def test_control_starts_at_the_robot_pose_from_the_hand_pose_at_turn_on():
    robot = geom.Transform3D([0.4, 0.1, 0.3], geom.Rotation.from_euler([0.1, 0.2, 0.3]))
    hand = geom.Transform3D([1.0, -2.0, 0.5], geom.Rotation.from_euler([-0.4, 0.5, 1.2]))
    tracker = Tracker(OperatorPosition.BACK.value)
    tracker.turn_on(robot, hand)
    np.testing.assert_allclose(tracker.update(hand).as_matrix, robot.as_matrix, atol=1e-9)


def _moved(tracker: Tracker, hand: geom.Transform3D, move: geom.Transform3D) -> geom.Transform3D:
    """The robot pose after the hand makes ``move`` in its own axes from ``hand``, with control on at the origin."""
    tracker.turn_on(geom.Transform3D(), hand)
    return tracker.update(hand * move)


def test_with_controller_axes_a_move_along_the_controller_is_the_same_whichever_way_the_operator_faces():
    move = geom.Transform3D([0.1, -0.05, 0.2], geom.Rotation.from_euler([0.2, 0.1, -0.3]))
    facing_ahead = geom.Transform3D([0.3, 1.2, -0.4], geom.Rotation.from_euler([0.1, -0.2, 0.4]))
    # The operator turns round a vertical axis of the headset: the controller turns with the operator
    turned = geom.Transform3D(rotation=geom.Rotation.from_rotvec(np.array([0.0, np.pi / 2, 0.0]))) * facing_ahead
    ahead = _moved(Tracker(OperatorPosition.FRONT.value), facing_ahead, move)
    aside = _moved(Tracker(OperatorPosition.FRONT.value), turned, move)
    np.testing.assert_allclose(aside.as_matrix, ahead.as_matrix, atol=1e-9)


def test_with_controller_axes_the_operator_in_front_moves_the_robot_as_the_controller_axes_point():
    """In front of the robot, x of the robot points to the operator: red (x) right, green (y) to the operator, blue (z)
    down, as an operator checked on the CRON stand."""
    tracker = Tracker(OperatorPosition.FRONT.value)
    hand = geom.Transform3D([0.2, 1.0, -0.3], CONTROLLER_AXES)
    for along, robot in (([0.1, 0, 0], [0, 0.1, 0]), ([0, 0.1, 0], [0.1, 0, 0]), ([0, 0, 0.1], [0, 0, -0.1])):
        moved = _moved(tracker, hand, geom.Transform3D(np.array(along, dtype=float)))
        np.testing.assert_allclose(moved.translation, robot, atol=1e-9)


def test_with_controller_axes_a_tilt_of_the_controller_does_not_change_up():
    up = geom.Transform3D([0.0, 0.1, 0.0])  # y is up in the headset
    robots = []
    for tilt in ([0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.0, -0.6]):
        hand = geom.Transform3D([0.2, 1.0, -0.3], geom.Rotation.from_rotvec(np.array(tilt)) * CONTROLLER_AXES)
        tracker = Tracker(OperatorPosition.FRONT.value)
        tracker.turn_on(geom.Transform3D(), hand)
        robots.append(tracker.update(up * hand).translation)
    np.testing.assert_allclose(robots, [[0.0, 0.0, 0.1]] * 3, atol=1e-9)


def test_the_controller_axes_are_the_headset_axes_turned_a_quarter_turn_about_x():
    np.testing.assert_allclose(CONTROLLER_AXES([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(CONTROLLER_AXES([0.0, 0.0, 1.0]), [0.0, -1.0, 0.0], atol=1e-12)


def test_with_the_headset_axes_a_move_in_the_room_moves_the_robot_whichever_way_the_controller_points():
    shift = geom.Transform3D([0.1, 0.0, -0.2])
    straight = geom.Transform3D([0.3, 1.2, -0.4])
    tilted = geom.Transform3D(straight.translation, geom.Rotation.from_euler([0.7, -0.4, 1.1]))
    robots = []
    for hand in (straight, tilted):
        tracker = Tracker(OperatorPosition.BACK.value, controller_axes=None)
        tracker.turn_on(geom.Transform3D(), hand)
        robots.append(tracker.update(shift * hand).translation)
    np.testing.assert_allclose(robots[0], robots[1], atol=1e-9)


def test_control_does_not_follow_a_start_pose_that_its_owner_writes_again():
    """A driver can hand out views of the state that it writes again at each tick."""
    robot = geom.Transform3D(np.array([0.4, 0.1, 0.3]))
    hand = geom.Transform3D(np.array([1.0, -2.0, 0.5]))
    tracker = Tracker(OperatorPosition.FRONT.value)
    tracker.turn_on(robot, hand)
    np.asarray(robot.translation)[:] = 0.0
    np.asarray(hand.translation)[:] = 9.0
    unmoved = tracker.update(geom.Transform3D(np.array([1.0, -2.0, 0.5])))
    np.testing.assert_allclose(unmoved.translation, [0.4, 0.1, 0.3])


def test_a_station_sets_its_own_axes_of_the_controller():
    """Another controller or grip. With the identity, a controller in the axes of the headset moves the robot as the
    axes of the headset do."""
    tracker = Tracker(OperatorPosition.FRONT.value, controller_axes=geom.Rotation.identity)
    hand = geom.Transform3D(np.array([0.2, 1.0, -0.3]))
    moved = _moved(tracker, hand, geom.Transform3D(np.array([0.1, 0.05, -0.2])))
    np.testing.assert_allclose(moved.translation, OperatorPosition.FRONT.value.rotation([0.1, 0.05, -0.2]), atol=1e-9)


LEAD_CAP = LeadCap(shift_m=0.04, turn_rad=np.radians(15.0))
ROBOT = geom.Transform3D(np.array([0.4, 0.1, 0.3]), geom.Rotation.from_euler([0.1, 0.2, 0.3]))


def test_a_lead_cap_leaves_a_target_within_the_cap_as_it_is():
    near = geom.Transform3D(
        ROBOT.translation + [0.0, 0.03, 0.0], geom.Rotation.from_rotvec(np.array([0.0, 0.0, 0.2])) * ROBOT.rotation
    )
    held = LEAD_CAP.hold(near, ROBOT)
    np.testing.assert_array_equal(held.as_matrix, near.as_matrix)


def test_a_lead_cap_holds_a_far_target_at_the_cap_on_the_way_from_the_robot_pose():
    turn = np.array([0.0, 0.6, 0.8])  # 1 rad about an axis in the world frame
    far = geom.Transform3D(ROBOT.translation + [0.0, 0.3, -0.4], geom.Rotation.from_rotvec(turn) * ROBOT.rotation)

    held = LEAD_CAP.hold(far, ROBOT)

    np.testing.assert_allclose(held.translation - ROBOT.translation, [0.0, 0.024, -0.032], atol=1e-12)
    lead = held.rotation * ROBOT.rotation.inv
    np.testing.assert_allclose(lead.as_rotvec, turn * np.radians(15.0), atol=1e-9)


def test_a_lead_cap_holds_only_the_part_of_the_lead_that_is_past_the_cap():
    shifted = geom.Transform3D(
        ROBOT.translation + [0.5, 0.0, 0.0], geom.Rotation.from_rotvec(np.array([0.1, 0.0, 0.0])) * ROBOT.rotation
    )

    held = LEAD_CAP.hold(shifted, ROBOT)

    np.testing.assert_allclose(held.translation - ROBOT.translation, [0.04, 0.0, 0.0], atol=1e-12)
    np.testing.assert_array_equal(held.rotation.as_quat, shifted.rotation.as_quat)


def test_a_lead_cap_with_no_cap_on_a_part_leaves_that_part_as_it_is():
    far = geom.Transform3D(
        ROBOT.translation + [0.5, 0.0, 0.0], geom.Rotation.from_rotvec(np.array([1.0, 0.0, 0.0])) * ROBOT.rotation
    )

    shift_held = LeadCap(shift_m=0.04).hold(far, ROBOT)
    turn_held = LeadCap(turn_rad=np.radians(15.0)).hold(far, ROBOT)

    np.testing.assert_allclose(shift_held.translation - ROBOT.translation, [0.04, 0.0, 0.0], atol=1e-12)
    np.testing.assert_array_equal(shift_held.rotation.as_quat, far.rotation.as_quat)
    np.testing.assert_array_equal(turn_held.translation, far.translation)
    np.testing.assert_allclose((turn_held.rotation * ROBOT.rotation.inv).as_rotvec, [np.radians(15.0), 0, 0], atol=1e-9)
    np.testing.assert_array_equal(LeadCap().hold(far, ROBOT).as_matrix, far.as_matrix)


@pytest.mark.parametrize(
    'cap', [{'shift_m': 0.0}, {'turn_rad': -1.0}, {'shift_m': float('inf')}, {'turn_rad': float('nan')}]
)
def test_a_lead_cap_refuses_a_cap_that_is_not_finite_and_positive(cap: dict[str, float]):
    with pytest.raises(ValueError, match='must be finite and positive'):
        LeadCap(**{'shift_m': 0.04, 'turn_rad': 0.2, **cap})


# The controller axes, forward and up, as `CONTROLLER_AXES` holds them
FORWARD, UP = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])
# A gripper that points across the table, along -y, with its fingers closing along x
ACROSS = geom.Rotation.from_rotation_matrix(np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]))


def _rolled(hand: geom.Transform3D, angle: float) -> geom.Transform3D:
    """``hand`` after a roll by ``angle`` about its own forward axis."""
    return geom.Transform3D(hand.translation, hand.rotation * geom.Rotation.from_rotvec(angle * FORWARD))


def test_with_tool_rotation_a_hand_roll_rolls_a_gripper_that_points_across_the_table():
    robot = geom.Transform3D(np.array([0.3, 0.3, 0.2]), ACROSS)
    hand = geom.Transform3D(np.array([0.2, 1.0, -0.3]), CONTROLLER_AXES)
    approach = {}
    for tool in (False, True):
        tracker = Tracker(OperatorPosition.BACK.value)
        tracker.turn_on(robot, hand, tool_rotation=tool)
        moved = tracker.update(_rolled(hand, 0.5))
        approach[tool] = moved.rotation([0.0, 0.0, 1.0])
        if tool:
            turn = robot.rotation.inv * moved.rotation
            np.testing.assert_allclose(turn.as_rotvec, [0.0, 0.0, 0.5], atol=1e-9)
            np.testing.assert_allclose(moved.translation, robot.translation, atol=1e-9)
    np.testing.assert_allclose(approach[True], [0.0, -1.0, 0.0], atol=1e-9)
    assert abs(approach[False][2]) > 0.4, 'the world mapping pitches the gripper'


def test_tool_rotation_keeps_the_shift_of_the_hand_in_the_axes_of_the_rig():
    robot = geom.Transform3D(np.array([0.3, 0.3, 0.2]), ACROSS)
    hand = geom.Transform3D(np.array([0.2, 1.0, -0.3]), CONTROLLER_AXES)
    move = geom.Transform3D(np.array([0.1, -0.05, 0.2]), geom.Rotation.from_euler([0.2, 0.1, -0.3]))
    shifts = []
    for tool in (False, True):
        tracker = Tracker(OperatorPosition.BACK.value)
        tracker.turn_on(robot, hand, tool_rotation=tool)
        shifts.append(tracker.update(hand * move).translation)
    np.testing.assert_allclose(shifts[1], shifts[0], atol=1e-12)


def _frame(body: ET.Element, tag: str, name: str) -> geom.Rotation:
    """The rotation of the MJCF element ``tag`` named ``name`` in ``body``."""
    element = body.find(f"{tag}[@name='{name}']")
    assert element is not None
    return geom.Rotation.from_quat(np.fromstring(element.attrib['quat'], sep=' '))


def test_the_tool_axes_put_the_controller_axes_on_the_wrist_camera_of_the_trossen_model():
    """Right is the image right of the camera, and forward is the approach axis, 20 degrees from the camera axis."""
    wrist = ET.parse(Path(package_assets_path(TROSSEN_MJCF_PATH))).find(f".//body[@name='{TROSSEN_WRIST_LINK}']")
    assert wrist is not None
    site, camera = (_frame(wrist, tag, name) for tag, name in (('site', GRIPPER_SITE), ('camera', 'cam')))
    in_site = site.inv * camera  # MuJoCo: image right x, image up y, view along -z
    np.testing.assert_allclose(TOOL_AXES([1.0, 0.0, 0.0]), in_site([1.0, 0.0, 0.0]), atol=1e-3)
    np.testing.assert_allclose(TOOL_AXES(FORWARD), [0.0, 0.0, 1.0], atol=1e-12)
    for controller, image in ((FORWARD, [0.0, 0.0, -1.0]), (UP, [0.0, 1.0, 0.0])):
        assert np.degrees(np.arccos(np.dot(TOOL_AXES(controller), in_site(image)))) == pytest.approx(20.0, abs=0.1)


MS = 1_000_000  # nanoseconds


def test_a_hand_filter_follows_a_step_of_the_hand_as_a_first_order_lag():
    hand_filter = HandFilter(cutoff_hz=5.0)
    time_constant_ns = round(1e9 / (2 * np.pi * 5.0))
    steady = hand_filter.step(geom.Transform3D(), 0)
    moved = geom.Transform3D(np.array([0.1, 0.0, 0.0]), geom.Rotation.from_rotvec(np.array([0.0, 0.0, 0.4])))

    for at_ns in range(MS // 10, time_constant_ns + 1, MS // 10):
        steady = hand_filter.step(moved, at_ns)

    assert steady is not None
    np.testing.assert_allclose(steady.translation, [0.1 * (1 - np.exp(-1)), 0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(steady.rotation.as_rotvec, [0.0, 0.0, 0.4 * (1 - np.exp(-1))], atol=1e-3)


def test_a_hand_filter_turns_the_short_way_for_a_quaternion_of_either_sign():
    hand_filter = HandFilter(cutoff_hz=5.0)
    hand_filter.step(geom.Transform3D(), 0)
    half = np.radians(5.0)
    negated = geom.Rotation.from_quat([-np.cos(half), 0.0, 0.0, -np.sin(half)])  # 10 deg about z

    steady = hand_filter.step(geom.Transform3D(rotation=negated), 10 * MS)

    assert steady is not None
    turn = steady.rotation.as_rotvec
    assert 0.0 < turn[2] < np.radians(10.0)
    np.testing.assert_allclose(turn[:2], 0.0, atol=1e-12)


def test_a_hand_filter_skips_a_pose_that_is_not_finite():
    hand_filter = HandFilter(cutoff_hz=5.0)
    start = geom.Transform3D(np.array([0.1, 0.2, 0.3]))
    assert hand_filter.step(geom.Transform3D(np.array([np.nan, 0.0, 0.0])), 0) is None
    hand_filter.step(start, 10 * MS)

    held = hand_filter.step(geom.Transform3D(np.array([np.nan, 0.0, 0.0])), 20 * MS)
    after = hand_filter.step(start, 30 * MS)

    assert held is not None and after is not None
    np.testing.assert_allclose(held.translation, start.translation)
    np.testing.assert_allclose(after.translation, start.translation)


def test_a_hand_filter_starts_again_at_the_first_pose_after_a_reset():
    hand_filter = HandFilter(cutoff_hz=5.0)
    hand_filter.step(geom.Transform3D(), 0)
    hand_filter.reset()
    far = geom.Transform3D(np.array([1.0, 2.0, 3.0]))

    steady = hand_filter.step(far, 10 * MS)

    assert steady is not None
    np.testing.assert_allclose(steady.translation, far.translation)


@pytest.mark.parametrize('cutoff_hz', [0.0, -5.0, float('inf'), float('nan')])
def test_a_hand_filter_refuses_a_cutoff_that_is_not_finite_and_positive(cutoff_hz):
    with pytest.raises(ValueError, match='cutoff_hz must be finite and positive'):
        HandFilter(cutoff_hz)
