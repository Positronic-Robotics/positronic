import numpy as np

from positronic import keys
from positronic.drivers.roboarm import command
from positronic.policy import keys as policy_keys
from positronic.policy.codecs import ACTION
from positronic.policy.needs import stated_needs
from positronic.vendors import dream
from positronic.vendors.dream import codecs

TASK = 'put the plastic bottles in the bin'


def _view(red: int, height: int = 260, width: int = 416) -> np.ndarray:
    """A view of one colour, with green and blue fixed, so a swap of channels or of cameras shows."""
    view = np.empty((height, width, 3), dtype=np.uint8)
    view[...] = (red, 100, 200)
    return view


def _obs(**changes) -> dict:
    obs = {
        keys.arm_channel(keys.ROBOT_STATE, keys.LEFT_ARM) + keys.JOINTS_SUFFIX: np.arange(6, dtype=np.float64),
        keys.arm_channel(keys.ROBOT_STATE, keys.RIGHT_ARM) + keys.JOINTS_SUFFIX: np.arange(6, 12, dtype=np.float64),
        keys.arm_channel(keys.GRIP, keys.LEFT_ARM): 0.0,
        keys.arm_channel(keys.GRIP, keys.RIGHT_ARM): 0.75,
        dream.HEAD_VIEW: _view(10),
        keys.WRIST_LEFT_IMAGE: _view(20),
        keys.WRIST_RIGHT_IMAGE: _view(30),
        keys.TASK: TASK,
        policy_keys.SAMPLE_INDEX: 0,
    }
    return {**obs, **changes}


def _encode(obs: dict, **overrides) -> dict:
    return codecs.yam_bimanual.override(**overrides).instantiate().encode(obs)


def test_each_arm_goes_to_its_station_slot_with_the_gripper_opening():
    observation = _encode(_obs())[dream.OBSERVATION]

    assert observation['state.arm_l.joint_pos'] == [0, 1, 2, 3, 4, 5]
    assert observation['state.arm_l.gripper_pos'] == [1.0]
    assert observation['state.arm_r.joint_pos'] == [6, 7, 8, 9, 10, 11]
    assert observation['state.arm_r.gripper_pos'] == [0.25]


def test_the_observation_carries_the_task_and_the_station_robot():
    observation = _encode(_obs())[dream.OBSERVATION]

    assert observation[dream.PROMPT] == TASK
    assert {name: observation[name] for name in dream.STATION_ROBOT} == dream.STATION_ROBOT


def test_a_replan_of_the_client_passes_through():
    assert _encode(_obs(**{policy_keys.REPLAN_NOW: True}))[policy_keys.REPLAN_NOW] is True
    assert _encode(_obs())[policy_keys.REPLAN_NOW] is False


def test_the_prediction_request_carries_the_remaining_rows():
    assert _encode(_obs(**{dream.ROWS_AHEAD: 12, dream.START_PREDICTION: True}))[dream.ROWS_AHEAD] == 12
    assert _encode(_obs())[dream.ROWS_AHEAD] == 0


def test_each_camera_reaches_its_station_view_with_the_sample_index():
    obs = _obs(**{dream.HEAD_VIEW: b'top', keys.WRIST_LEFT_IMAGE: b'left', keys.WRIST_RIGHT_IMAGE: b'right'})
    obs[policy_keys.SAMPLE_INDEX] = 12
    encoded = _encode(obs)
    assert encoded[policy_keys.SAMPLE_INDEX] == 12
    assert encoded[dream.FRAMES] == {
        'image_window.top': b'top',
        'image_window.left': b'left',
        'image_window.right': b'right',
    }


def test_a_frame_is_cut_to_dreams_aspect_ratio_before_it_is_scaled():
    view = _view(10)
    view[:15] = 0  # 416x260 cuts to 416x229: 15 rows go above and 16 below
    view[-16:] = 0

    cut = codecs.prepare_frame(view, crop_to_aspect=True, size=dream.FRAME_SIZE)
    stretched = codecs.prepare_frame(view, crop_to_aspect=False, size=dream.FRAME_SIZE)

    assert cut.all()
    assert not stretched[:8].any()


def test_a_row_decodes_to_a_joint_command_and_a_closed_fraction_per_arm():
    row = np.array([0, 1, 2, 3, 4, 5, 0.25, 6, 7, 8, 9, 10, 11, 1.0])

    decoded = codecs.yam_bimanual.instantiate().decode([
        {keys.arm_channel(ACTION, keys.LEFT_ARM): row[:7], keys.arm_channel(ACTION, keys.RIGHT_ARM): row[7:]}
    ])[0]

    left = decoded[keys.arm_channel(keys.ROBOT_COMMAND, keys.LEFT_ARM)]
    right = decoded[keys.arm_channel(keys.ROBOT_COMMAND, keys.RIGHT_ARM)]
    assert isinstance(left, command.JointPosition) and isinstance(right, command.JointPosition)
    np.testing.assert_array_equal(left.positions, np.arange(6))
    np.testing.assert_array_equal(right.positions, np.arange(6, 12))
    assert decoded[keys.arm_channel(keys.TARGET_GRIP, keys.LEFT_ARM)] == 0.75
    assert decoded[keys.arm_channel(keys.TARGET_GRIP, keys.RIGHT_ARM)] == 0.0


def test_the_codec_states_the_cameras_that_it_reads_from_the_robot_as_needs():
    codec = codecs.yam_bimanual.instantiate()

    assert stated_needs(codec.meta()).observations == (keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE)
