import numpy as np
import pytest

from positronic import keys
from positronic.drivers.roboarm import command
from positronic.policy import keys as policy_keys
from positronic.policy.codecs import ACTION
from positronic.vendors import ora
from positronic.vendors.ora import codecs

TASK = 'put the plastic bottles in the bin'


def _view(red: int, height: int = 480, width: int = 640) -> np.ndarray:
    """A view of one colour, with green and blue fixed, so a swap of channels or of cameras shows."""
    view = np.empty((height, width, 3), dtype=np.uint8)
    view[...] = (red, 100, 200)
    return view


def _obs(**changes) -> dict:
    obs = {
        keys.arm_signal(keys.JOINTS, keys.LEFT_ARM): np.arange(6, dtype=np.float64),
        keys.arm_signal(keys.JOINTS, keys.RIGHT_ARM): np.arange(6, 12, dtype=np.float64),
        keys.arm_channel(keys.GRIP, keys.LEFT_ARM): 0.0,
        keys.arm_channel(keys.GRIP, keys.RIGHT_ARM): 0.75,
        keys.EXTERIOR_IMAGE: _view(10),
        keys.WRIST_LEFT_IMAGE: _view(20),
        keys.WRIST_RIGHT_IMAGE: _view(30),
        keys.TASK: TASK,
    }
    return {**obs, **changes}


def _encode(obs: dict, rig: codecs.RigName = codecs.RigName.ABC_SIM) -> dict:
    return codecs.yam_bimanual.override(rig=rig).instantiate().encode(obs)


def test_the_joints_are_six_per_arm_then_the_grip_left_arm_first_with_closed_grips_at_one():
    joints = _encode(_obs())[ora.JOINTS]

    assert joints.shape == (14,)
    np.testing.assert_array_equal(joints[:7], [0, 1, 2, 3, 4, 5, 0.0])
    np.testing.assert_array_equal(joints[7:], [6, 7, 8, 9, 10, 11, 0.75])


@pytest.mark.parametrize(
    ('rig', 'shapes'),
    [
        (codecs.RigName.ABC_SIM, [(450, 600), (450, 600), (450, 600)]),
        (codecs.RigName.YAM, [(320, 512), (200, 320), (200, 320)]),
        (codecs.RigName.YAM_BOX, [(540, 960), (360, 640), (360, 640)]),
    ],
)
def test_each_rig_sends_oras_model_frames_top_view_first(rig, shapes):
    # A 16:10 frame, as the ZED cameras of the yambox send it, and the frame size of no rig.
    obs = _obs(**{
        keys.EXTERIOR_IMAGE: _view(10, 600, 960),
        keys.WRIST_LEFT_IMAGE: _view(20, 600, 960),
        keys.WRIST_RIGHT_IMAGE: _view(30, 600, 960),
    })

    images = _encode(obs, rig)[ora.IMAGES]

    assert [image.shape for image in images] == [(*shape, 3) for shape in shapes]
    assert all(image.dtype == np.uint8 for image in images)
    assert [tuple(image[0, 0]) for image in images] == [(10, 100, 200), (20, 100, 200), (30, 100, 200)]


def _banded(height: int, width: int, rows: slice, columns: slice = slice(None)) -> np.ndarray:
    """A black frame with a white box, so that a model frame that shows any black missed the box."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[rows, columns] = 255
    return frame


def test_the_yam_top_view_keeps_the_top_rows_and_each_wrist_view_the_middle_rows():
    obs = _obs(**{
        keys.EXTERIOR_IMAGE: _banded(480, 640, slice(0, 400)),
        keys.WRIST_LEFT_IMAGE: _banded(480, 640, slice(40, 440)),
        keys.WRIST_RIGHT_IMAGE: _banded(480, 640, slice(40, 440)),
    })

    for image in _encode(obs, codecs.RigName.YAM)[ora.IMAGES]:
        assert image.min() == 255


def test_the_yam_box_top_view_is_its_box_of_the_whole_frame():
    obs = _obs(**{keys.EXTERIOR_IMAGE: _banded(720, 1280, slice(180, 720), slice(160, 1120))})

    top = _encode(obs, codecs.RigName.YAM_BOX)[ora.IMAGES][0]

    assert top.min() == 255


@pytest.mark.parametrize(
    ('instruction', 'prompt'),
    [
        ('turn mug right side up', 'turn the mug right side up'),
        ('load plates into tabletop dish rack', 'load the plates into the dish rack'),
        ('hang mug on mug rack', 'hang the mug on the mug rack'),
        (TASK, TASK),
        ('fold the towel', 'fold the towel'),
    ],
)
def test_the_prompt_is_the_one_of_oras_suite_or_else_the_instruction(instruction, prompt):
    assert _encode(_obs(**{keys.TASK: instruction}))[ora.PROMPT] == prompt


def test_the_request_names_the_rig_and_a_dropped_plan():
    request = _encode(_obs(**{policy_keys.REPLAN_NOW: True}), codecs.RigName.YAM)

    assert request[ora.RIG] == codecs.RIGS[codecs.RigName.YAM]
    assert request[ora.REPLAN] is True
    assert _encode(_obs())[ora.REPLAN] is False


def test_the_request_carries_its_call_id_and_the_round_trip_of_each_call_that_ended():
    timings = [
        {policy_keys.CALL_ID: 3, policy_keys.ELAPSED_SEC: 0.25},
        {policy_keys.CALL_ID: 4, policy_keys.ELAPSED_SEC: 0.2},
    ]

    request = _encode(_obs(**{policy_keys.CALL_ID: 5, policy_keys.CALL_TIMINGS: timings}))

    assert request[ora.CALL] == 5
    assert request[ora.ELAPSED] == {3: 0.25, 4: 0.2}
    direct = _encode(_obs())
    assert direct[ora.CALL] is None
    assert direct[ora.ELAPSED] == {}


def test_the_metadata_names_the_rig_and_the_prompt_map():
    meta = codecs.yam_bimanual.override(rig=codecs.RigName.YAM_BOX).instantiate().meta()

    assert meta[codecs.RIG_META] == codecs.RigName.YAM_BOX
    assert meta[codecs.PROMPTS_META] == codecs.ORA_PROMPTS


def test_a_row_decodes_left_arm_first_into_joint_commands_and_grips():
    row = np.concatenate([np.arange(6), [1.0], np.arange(6, 12), [0.25]])

    decoded = codecs.yam_bimanual.instantiate().decode({
        keys.arm_channel(ACTION, keys.LEFT_ARM): row[:7],
        keys.arm_channel(ACTION, keys.RIGHT_ARM): row[7:],
    })

    left = decoded[keys.arm_channel(keys.ROBOT_COMMAND, keys.LEFT_ARM)]
    right = decoded[keys.arm_channel(keys.ROBOT_COMMAND, keys.RIGHT_ARM)]
    assert isinstance(left, command.JointPosition) and isinstance(right, command.JointPosition)
    np.testing.assert_array_equal(left.positions, np.arange(6))
    np.testing.assert_array_equal(right.positions, np.arange(6, 12))
    assert decoded[keys.arm_channel(keys.TARGET_GRIP, keys.LEFT_ARM)] == pytest.approx(1.0)
    assert decoded[keys.arm_channel(keys.TARGET_GRIP, keys.RIGHT_ARM)] == pytest.approx(0.25)


def test_the_row_that_ends_the_run_decodes_to_the_end_command_alone():
    decoded = codecs.yam_bimanual.instantiate().decode({policy_keys.END: 'complete'})

    assert decoded == {policy_keys.END: 'complete'}
