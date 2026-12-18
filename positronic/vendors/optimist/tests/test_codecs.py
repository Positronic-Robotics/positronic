import mujoco as mj
import numpy as np
import pytest

from positronic import geom, keys
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.models import GRIPPER_SITE, YAM_JOINT_NAMES, YAM_MJCF_PATH, YAM_WRIST_LINK, EEFrame
from positronic.policy import keys as policy_keys
from positronic.utils import package_assets_path
from positronic.vendors import optimist
from positronic.vendors.optimist import codecs
from positronic.vendors.optimist.codecs import Camera, Grasp, OnDone, PromptMode, Rig
from positronic.vendors.optimist.tests.optimist_stand_in import chunk_of

TASK = 'put the plastic bottles in the bin'
_QUAT = geom.Rotation.Representation.QUAT
LEFT_POSE = geom.Transform3D(np.array([0.3, 0.2, 0.1]), geom.Rotation.from_euler([0.1, -0.4, 0.7]))
RIGHT_POSE = geom.Transform3D(np.array([0.35, -0.25, 0.15]), geom.Rotation.from_euler([-0.6, 0.2, 1.9]))


def _view(red: int, height: int = 600, width: int = 960) -> np.ndarray:
    """A view of one colour, with green and blue fixed, so a swap of channels or of cameras shows."""
    view = np.empty((height, width, 3), dtype=np.uint8)
    view[...] = (red, 100, 200)
    return view


def _obs(**changes) -> dict:
    obs = {
        keys.arm_signal(keys.EE_POSE, keys.LEFT_ARM): LEFT_POSE.as_vector(_QUAT),
        keys.arm_signal(keys.EE_POSE, keys.RIGHT_ARM): RIGHT_POSE.as_vector(_QUAT),
        keys.arm_channel(keys.GRIP, keys.LEFT_ARM): 0.25,
        keys.arm_channel(keys.GRIP, keys.RIGHT_ARM): 1.0,
        keys.EXTERIOR_IMAGE: _view(10),
        keys.WRIST_LEFT_IMAGE: _view(20),
        keys.WRIST_RIGHT_IMAGE: _view(30),
        keys.TASK: TASK,
        policy_keys.OBS_TIME_NS: 5_000_000_000,
        policy_keys.CALL_ID: 7,
        policy_keys.CALL_TIMINGS: [{policy_keys.CALL_ID: 5, policy_keys.ELAPSED_SEC: 0.5}],
    }
    return {**obs, **changes}


def _codec(mode: PromptMode = PromptMode.INSTRUCTION, rig: Rig = Rig.ABC_SIM, grasp: Grasp = Grasp.MODEL):
    return codecs.yam_bimanual.override(mode=mode, rig=rig, grasp=grasp, top_crop=codecs.TOP_CROPS[rig]).instantiate()


def test_each_view_cuts_the_mean_window_of_optimists_training_crops():
    # The windows that Optimist's `crop_window_pixels` gives in a 640x360 frame for 192x256 tiles.
    # The top window of Optimist's own client: 65 %, at the centre.
    assert codecs.CameraCrop(scale=0.65).window((360, 640)) == (63, 164, 234, 312)
    assert codecs.WRIST_CROP.window((360, 640)) == (14, 92, 342, 456)


def test_on_the_abc_sim_the_top_window_keeps_95_percent_at_the_bottom_right():
    # The top camera of the ABC sim (416x260) shows the table and both arms low and right of its centre.
    assert codecs.TOP_CROPS[Rig.ABC_SIM].instantiate().window((360, 576)) == (18, 96, 342, 456)


def test_on_the_yam_the_top_window_keeps_95_percent_at_the_bottom_a_little_right():
    # The top camera of the YAM rig (960x600) shows the table and both arms low and a little right of its centre.
    assert codecs.TOP_CROPS[Rig.YAM].instantiate().window((360, 576)) == (18, 84, 342, 456)


def test_the_composite_tiles_the_top_and_the_wrist_views_in_a_row():
    composite = _codec().encode(_obs())[optimist.COMPOSITE]

    assert composite.shape == (192, 768, 3) and composite.dtype == np.uint8
    for index, red in enumerate((10, 20, 30)):
        np.testing.assert_array_equal(composite[:, 256 * index : 256 * (index + 1)], _view(red, 192, 256))


def _gradient(height: int, width: int) -> np.ndarray:
    """A frame whose red level grows from 0 to 255 over its columns, and whose green level grows over its rows."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[..., 0] = np.round(np.linspace(0, 255, width))[None, :]
    frame[..., 1] = np.round(np.linspace(0, 255, height))[:, None]
    return frame


def _edges(picture: np.ndarray, height: int, width: int) -> np.ndarray:
    """The column of the first and the last column of `picture`, and the row of its first and last row, that the
    levels of `_gradient(height, width)` give."""
    columns = np.array([picture[:, 0, 0].mean(), picture[:, -1, 0].mean()]) * (width - 1) / 255
    rows = np.array([picture[0, :, 1].mean(), picture[-1, :, 1].mean()]) * (height - 1) / 255
    return np.concatenate([columns, rows])


def _windows(rig: Rig, height: int, width: int) -> dict[Camera, tuple[float, float, float, float]]:
    """The window (top, left, height, width) of each camera of `rig` in a frame of `height` and `width`, which the codec
    cuts in a frame of 360 rows with the same aspect."""
    source = (360, round(360 * width / height))
    crops = {Camera.TOP: codecs.TOP_CROPS[rig].instantiate()} | dict.fromkeys(
        (Camera.LEFT_WRIST, Camera.RIGHT_WRIST), codecs.WRIST_CROP
    )
    windows = {}
    for camera, crop in crops.items():
        top, left, rows, columns = crop.window(source)
        windows[camera] = (
            top * height / 360,
            left * width / source[1],
            rows * height / 360,
            columns * width / source[1],
        )
    return windows


FRAME_SHAPES = [(360, 640), (260, 416), (480, 640)]


@pytest.mark.parametrize('rig', list(Rig))
@pytest.mark.parametrize(('height', 'width'), FRAME_SHAPES)
def test_a_tile_spans_a_window_of_the_tiles_aspect_in_a_frame_of_any_aspect(rig, height, width):
    frames = dict.fromkeys(
        (keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE), _gradient(height, width)
    )

    composite = _codec(rig=rig).encode(_obs(**frames))[optimist.COMPOSITE]

    for index, camera in enumerate(Camera):
        left, right, top, bottom = _edges(composite[:, 256 * index : 256 * (index + 1)], height, width)
        assert (right - left + 1) / (bottom - top + 1) == pytest.approx(256 / 192, abs=0.02)
        top_w, left_w, rows, columns = _windows(rig, height, width)[camera]
        np.testing.assert_allclose(
            [left, right, top, bottom], [left_w, left_w + columns - 1, top_w, top_w + rows - 1], atol=2.5
        )


@pytest.mark.parametrize('rig', list(Rig))
@pytest.mark.parametrize(('height', 'width'), FRAME_SHAPES)
def test_the_checker_sees_the_window_of_the_tile_at_the_frames_own_resolution(rig, height, width):
    frames = dict.fromkeys(
        (keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE), _gradient(height, width)
    )

    pictures = _codec(rig=rig).encode(_obs(**frames))[optimist.FRAMES]

    for camera, picture in pictures.items():
        top, left, rows, columns = _windows(rig, height, width)[camera]
        np.testing.assert_allclose(picture.shape[:2], [rows, columns], atol=1)
        assert picture.shape[1] / picture.shape[0] == pytest.approx(256 / 192, abs=0.02)
        np.testing.assert_allclose(
            _edges(picture, height, width), [left, left + columns - 1, top, top + rows - 1], atol=1.5
        )


def test_the_poses_are_per_arm_the_grasp_point_the_xyzw_quaternion_of_optimists_axes_and_the_opening():
    poses = _codec().encode(_obs())[optimist.POSES]

    assert poses.shape == (16,) and poses.dtype == np.float32
    offset = codecs.GRIPPER_FRAMES[Rig.ABC_SIM].offset
    for row, pose, opening in ((poses[:8], LEFT_POSE, 0.75), (poses[8:], RIGHT_POSE, 0.0)):
        np.testing.assert_allclose(row[:3], pose.translation, atol=1e-6)
        expected = (pose * offset).rotation
        assert abs(np.dot(row[3:7], expected.as_quat_xyzw)) == pytest.approx(1.0, abs=1e-6)
        assert row[7] == pytest.approx(opening)


# Optimist's grasp point of each rig's gripper in the YAM flange, and its gripper axes there (columns: approach, jaw,
# up), as Optimist's `yam_kinematics.YAM_GRASP_POINT_IN_FLANGE` and `_YAM_GRIPPER_AXES_IN_FLANGE` state them.
OPTIMIST_GRASP_POINTS = {Rig.ABC_SIM: np.array([0.0, -0.0408, 0.1380]), Rig.YAM: np.array([0.0, 0.0, 0.1347])}
OPTIMIST_AXES_IN_FLANGE = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
# Joints inside the YAM's joint range: home, and two that bend every joint.
YAM_JOINTS = [np.zeros(6), np.array([0.5, 1.2, 1.0, -0.6, 0.4, 1.5]), np.array([-1.8, 2.5, 2.9, 1.2, -1.1, -0.7])]


@pytest.mark.parametrize('rig', list(Rig))
@pytest.mark.parametrize('joints', YAM_JOINTS)
def test_each_rig_states_its_poses_at_optimists_grasp_point_of_its_gripper_on_optimists_axes(rig, joints):
    model = mj.MjModel.from_xml_path(package_assets_path(YAM_MJCF_PATH))
    data = mj.MjData(model)
    data.qpos[[model.joint(name).qposadr.item() for name in YAM_JOINT_NAMES]] = joints
    mj.mj_kinematics(model, data)
    site = model.site(GRIPPER_SITE).id
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, data.site_xmat[site])
    pose = geom.Transform3D(data.site_xpos[site], geom.Rotation.from_quat(quat)) * codecs.GRIPPER_FRAMES[rig].offset

    from_flange = pose.rotation.inv(pose.translation - data.xpos[model.body(YAM_WRIST_LINK).id])

    # Optimist's YAM model puts its flange 0.3 mm from the flange of the bundled model.
    expected = OPTIMIST_AXES_IN_FLANGE.T @ OPTIMIST_GRASP_POINTS[rig]
    np.testing.assert_allclose(from_flange, expected, atol=0.5e-3)


def test_a_chunk_of_the_observed_poses_decodes_to_the_observed_poses_and_grips():
    codec = _codec()
    poses = codec.encode(_obs())[optimist.POSES]

    first, *_ = codec.decode(codecs.commands(chunk_of(poses)[:1], Grasp.MODEL))

    left, right = (first[keys.arm_channel(keys.ROBOT_COMMAND, arm)] for arm in keys.BIMANUAL_ARMS)
    assert isinstance(left, command.CartesianPosition) and isinstance(right, command.CartesianPosition)
    np.testing.assert_allclose(left.pose.translation, LEFT_POSE.translation + [0, 0, 0.001], atol=1e-6)
    np.testing.assert_allclose(right.pose.translation, RIGHT_POSE.translation, atol=1e-6)
    for decoded, pose in ((left.pose, LEFT_POSE), (right.pose, RIGHT_POSE)):
        np.testing.assert_allclose(decoded.rotation.as_rotation_matrix, pose.rotation.as_rotation_matrix, atol=1e-6)
    assert first[keys.arm_channel(keys.TARGET_GRIP, keys.LEFT_ARM)] == pytest.approx(0.25)
    assert first[keys.arm_channel(keys.TARGET_GRIP, keys.RIGHT_ARM)] == pytest.approx(1.0)


def test_the_codec_states_the_frame_of_each_pose_at_the_gripper_site():
    frames = _codec().meta[roboarm_keys.EE_FRAMES]

    assert set(frames) == set(codecs.POSE_KEYS)
    assert {EEFrame.model_validate(frame).site for frame in frames.values()} == {GRIPPER_SITE}


def test_the_sample_carries_the_timing_of_the_client_stack_and_the_settings_of_the_session():
    encoded = _codec(PromptMode.TASK_GRAPH, Rig.YAM, Grasp.FULL_CLOSE).encode(_obs(**{policy_keys.REPLAN_NOW: True}))

    assert encoded[optimist.TIME_NS] == 5_000_000_000
    assert encoded[optimist.CALL_ID] == 7
    assert encoded[optimist.FINISHED_CALLS] == {5: 0.5}
    assert encoded[optimist.REPLAN] is True
    assert encoded[optimist.MODE] is PromptMode.TASK_GRAPH
    assert encoded[optimist.ON_DONE] is OnDone.INSTRUCTION
    assert encoded[optimist.GRASP] is Grasp.FULL_CLOSE
    assert encoded[optimist.TASK] == TASK
    assert list(encoded[optimist.FRAMES]) == list(Camera)
