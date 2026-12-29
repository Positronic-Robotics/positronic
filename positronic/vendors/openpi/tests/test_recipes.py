import numpy as np
import pytest

from pimm.time import EMITTED_WORLD, RECEIVED_WORLD
from positronic import keys
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.dataset.time import Time, covering_grid
from positronic.dataset.transforms import TransformedDataset
from positronic.drivers.recording import HARNESS_WORLD
from positronic.drivers.roboarm.models import YAM_JOINTS
from positronic.policy.codecs import ACTION, LEROBOT_FEATURES
from positronic.policy.keys import ACTION_FPS
from positronic.vendors.openpi import recipes

FPS = 10
STEP_NS = 1_000_000_000 // FPS
SETPOINT_JOINTS = f'{keys.ROBOT_SETPOINT}{keys.JOINTS_SUFFIX}'
SETPOINT_GRIP = f'{keys.ROBOT_SETPOINT}{keys.GRIP_SUFFIX}'
CAMERAS = {
    recipes.TOP_IMAGE: (keys.EXTERIOR_IMAGE, 50),
    recipes.LEFT_WRIST_IMAGE: (keys.WRIST_LEFT_IMAGE, 100),
    recipes.RIGHT_WRIST_IMAGE: (keys.WRIST_RIGHT_IMAGE, 150),
}


def _export(path, setpoints):
    """Record a frame per setpoint, and return the dataset and its rows at `FPS`.

    The left arm holds 100 plus the setpoint and the right arm 200 plus it. The measured joints lag by 0.5.
    """
    with LocalDatasetWriter(path) as dataset, dataset.new_episode() as writer:
        writer.set_static(keys.TASK, 'put the clip in the box')
        for i, setpoint in enumerate(setpoints):
            ns = (i + 1) * STEP_NS
            time = Time(**{EMITTED_WORLD: ns, RECEIVED_WORLD: ns, HARNESS_WORLD: ns})
            for arm, base in zip(keys.BIMANUAL_ARMS, (100, 200), strict=True):
                writer.append(keys.arm_signal(keys.JOINTS, arm), np.full(YAM_JOINTS, base + setpoint - 0.5), time)
                writer.append(keys.arm_signal(keys.GRIP, arm), 0.25, time)
                writer.append(keys.arm_signal(SETPOINT_JOINTS, arm), np.full(YAM_JOINTS, float(base + setpoint)), time)
                writer.append(keys.arm_signal(SETPOINT_GRIP, arm), setpoint / 10, time)
            for source, value in CAMERAS.values():
                writer.append(source, np.full((48, 64, 3), value, dtype=np.uint8), time)
    recipe = recipes.yam_abc.override(fps=FPS, image_size=(32, 32)).instantiate()
    dataset = TransformedDataset(LocalDataset(path), recipe)
    episode = dataset[0]
    return dataset, episode.time[covering_grid(*episode.bounds((HARNESS_WORLD,)), Time(**{HARNESS_WORLD: STEP_NS}))]


def test_yam_abc_action_is_the_setpoint_one_frame_later(tmp_path):
    _, rows = _export(tmp_path, [0, 1, 2, 3])
    action = np.asarray(rows[ACTION])
    np.testing.assert_allclose(action[:, 0], [101, 102, 103])
    np.testing.assert_allclose(action[:, YAM_JOINTS + 1], [201, 202, 203])
    np.testing.assert_allclose(action[:, YAM_JOINTS], [0.9, 0.8, 0.7], atol=1e-6)


def test_yam_abc_state_is_the_measured_joints_and_the_open_width_per_arm(tmp_path):
    _, rows = _export(tmp_path, [0, 1, 2, 3])
    left, right = np.split(np.asarray(rows[recipes.STATE]), 2, axis=1)
    for arm, base in ((left, 100), (right, 200)):
        np.testing.assert_allclose(arm[:, :YAM_JOINTS], np.arange(3)[:, None] + np.full(YAM_JOINTS, base - 0.5))
        np.testing.assert_allclose(arm[:, YAM_JOINTS], 0.75)


def test_yam_abc_cuts_the_still_ends_and_keeps_a_pause_between_motions(tmp_path):
    _, rows = _export(tmp_path, [0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    np.testing.assert_allclose(np.asarray(rows[ACTION])[:, 0], [100, 101, 101, 101, 102])
    assert {len(rows[name]) for name in (recipes.STATE, *CAMERAS)} == {5}


def test_yam_abc_keeps_a_motion_that_settles_within_the_tolerance_of_every_setpoint(tmp_path):
    _, rows = _export(tmp_path, [0, 0, 0.015, 0.009, 0.009])
    np.testing.assert_allclose(np.asarray(rows[ACTION])[:, 0], [100, 100.015], atol=1e-4)


def test_yam_abc_refuses_a_recording_in_which_no_arm_moves(tmp_path):
    with pytest.raises(ValueError, match='never moves'):
        _export(tmp_path, [1, 1, 1])


def test_yam_abc_rows_match_the_features_and_keep_each_camera_and_the_task(tmp_path):
    dataset, rows = _export(tmp_path, [0, 1, 2, 3])
    features = dataset.meta[LEROBOT_FEATURES]
    assert dataset.meta[ACTION_FPS] == FPS
    assert set(features) | {keys.TASK} == set(rows)
    for name, feature in features.items():
        assert np.asarray(rows[name][0]).shape == feature['shape']
    for name, (_, value) in CAMERAS.items():
        frame = np.asarray(rows[name][0])
        assert abs(int(frame[16, 16, 0]) - value) <= 3  # the recorded video is lossy
        assert not frame[0].any()  # a 4:3 view is padded to the square
    assert rows[keys.TASK] == 'put the clip in the box'
