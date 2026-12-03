import json
import os
import pickle

import numpy as np
import pytest

from pimm.time import EMITTED_WORLD, RECEIVED_WORLD
from positronic import keys
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.dataset.time import Time, TimeBounds
from positronic.dataset.transforms import Elementwise, TransformedDataset, lazy_sequence
from positronic.dataset.transforms.episode import Derive
from positronic.dataset.vector import RECORDED_TIME
from positronic.drivers.recording import HARNESS_WORLD
from positronic.policy.codecs import ACTION, LEROBOT_FEATURES, AbsoluteJointsAction, StateObservationCodec

lerobot = pytest.importorskip('lerobot')
if not hasattr(lerobot, '__version__') or lerobot.__version__ < '0.4':
    pytest.skip('Requires lerobot >= 0.4', allow_module_level=True)

os.environ['HF_HUB_OFFLINE'] = '1'

import torch  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from positronic.vendors.lerobot.to_lerobot import EpisodeDictDataset, append_data_to_dataset  # noqa: E402


@pytest.mark.parametrize('timeline', [HARNESS_WORLD, RECEIVED_WORLD, RECORDED_TIME])
def test_export_keeps_actions_and_observations_aligned_on_the_recording_clock(tmp_path, timeline):
    source = tmp_path / 'source'
    with LocalDatasetWriter(source) as dataset, dataset.new_episode() as writer:
        for i in range(1, 4):
            received = i * 100_000_000
            emitted = received + 10_000_000
            state_time = {timeline: received}
            command_time = {timeline: emitted}
            if timeline != RECORDED_TIME:
                state_time.update({EMITTED_WORLD: received - 10_000_000, RECEIVED_WORLD: received})
                command_time[EMITTED_WORLD] = emitted
            writer.append(keys.JOINTS, np.array([i]), Time(**state_time))
            time = Time(**command_time)
            writer.append(keys.TARGET_JOINTS, np.array([i * 10]), time)
            writer.append(keys.TARGET_GRIP, i / 10, time)
    codec = StateObservationCodec(state={'state': {keys.JOINTS: 1}}) & AbsoluteJointsAction(
        keys.TARGET_JOINTS, keys.TARGET_GRIP, num_joints=1
    )
    encoder = codec.training_encoder
    dataset = TransformedDataset(LocalDataset(source), encoder)
    rows = EpisodeDictDataset(dataset, fps=20)[0]
    np.testing.assert_array_equal(rows['state'], [[1], [1], [2], [2], [3]])
    np.testing.assert_allclose(rows[ACTION], [[10, 0.1], [10, 0.1], [20, 0.2], [20, 0.2], [30, 0.3]])

    output = tmp_path / 'lerobot'
    target = LeRobotDataset.create(
        repo_id='local', fps=20, root=output, use_videos=False, features=encoder.meta[LEROBOT_FEATURES]
    )
    append_data_to_dataset(target, dataset, fps=20, task='test task', num_workers=0)
    loaded = LeRobotDataset(repo_id='local', root=output)
    assert len(loaded) == 5
    for index in range(5):
        np.testing.assert_allclose(loaded[index][ACTION].numpy(), rows[ACTION][index])
        np.testing.assert_array_equal(loaded[index]['state'].numpy(), rows['state'][index])


@pytest.mark.parametrize(
    ('preferred', 'other'),
    [(HARNESS_WORLD, RECEIVED_WORLD), (HARNESS_WORLD, RECORDED_TIME), (RECEIVED_WORLD, RECORDED_TIME)],
)
def test_export_uses_the_preferred_clock(tmp_path, preferred, other):
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as writer:
        for i in range(3):
            writer.append('value', i, Time(**{preferred: i * 100_000_000, other: i * 1_000_000_000}))
    rows = EpisodeDictDataset(LocalDataset(tmp_path), fps=20)[0]
    np.testing.assert_array_equal(rows['value'], [0, 0, 1, 1, 2])


def test_export_gives_one_row_for_an_episode_of_one_step(tmp_path):
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as writer:
        writer.append('value', 7, Time(**{HARNESS_WORLD: 100_000_000}))
    rows = EpisodeDictDataset(LocalDataset(tmp_path), fps=20)[0]
    np.testing.assert_array_equal(rows['value'], [7])


def test_export_has_a_frame_for_each_step_at_the_export_rate(tmp_path):
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as writer:
        for i in range(3):
            writer.append('value', i, Time(**{HARNESS_WORLD: i * 100_000_000}))
    rows = EpisodeDictDataset(LocalDataset(tmp_path), fps=10)[0]
    np.testing.assert_array_equal(rows['value'], [0, 1, 2])


def test_export_has_a_frame_for_each_step_of_the_harness_period(tmp_path):
    period = round(1e9 / 15)
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as writer:
        for i in range(5):
            writer.append('value', i, Time(**{HARNESS_WORLD: i * period}))
    rows = EpisodeDictDataset(LocalDataset(tmp_path), fps=15)[0]
    np.testing.assert_array_equal(rows['value'], [0, 1, 2, 3, 4])


def test_export_keeps_the_last_step_that_is_between_two_frames(tmp_path):
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as writer:
        for i, ts in enumerate((0, 100_000_000, 150_000_000)):
            writer.append('value', i, Time(**{HARNESS_WORLD: ts}))
    rows = EpisodeDictDataset(LocalDataset(tmp_path), fps=10)[0]
    np.testing.assert_array_equal(rows['value'], [0, 1, 2])


class _MockTimeIndex:
    def __init__(self, data):
        self._data = data

    def __getitem__(self, timestamps):
        num_frames = len(timestamps)
        result = {}
        for key, val in self._data.items():
            if isinstance(val, np.ndarray) and val.shape[0] >= num_frames:
                result[key] = val[:num_frames]
            else:
                result[key] = val
        return result


class _MockEpisode:
    timelines = (RECORDED_TIME,)

    def __init__(self, num_frames, fps):
        self._bounds = (Time(**{RECORDED_TIME: 0}), Time(**{RECORDED_TIME: (num_frames - 1) * round(1e9 / fps)}))
        data = {
            'observation.state': np.random.randn(num_frames, 8).astype(np.float32),
            'action': np.random.randn(num_frames, 8).astype(np.float32),
        }
        self.signals = data
        self.time = _MockTimeIndex(data)

    def bounds(self, timelines):
        return TimeBounds(self._bounds[0][timelines], self._bounds[1][timelines])


class _MockDataset(torch.utils.data.Dataset):
    def __init__(self, num_episodes=2, num_frames=5, fps=15):
        self.episodes = [_MockEpisode(num_frames, fps) for _ in range(num_episodes)]
        self.meta = {
            'action_fps': fps,
            'lerobot_features': {
                'observation.state': {'shape': (8,), 'dtype': 'float32'},
                'action': {'shape': (8,), 'dtype': 'float32'},
            },
        }
        self.fps = fps

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        return self.episodes[idx]


def test_export_rows_survive_the_pickle_of_a_dataloader_worker(tmp_path):
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as writer:
        for i in range(3):
            writer.append('value', i, Time(**{HARNESS_WORLD: i * 100_000_000}))
    offset = 10
    shifted = Derive(value=lambda episode: Elementwise(episode['value'], lazy_sequence(lambda value: value + offset)))
    rows = EpisodeDictDataset(TransformedDataset(LocalDataset(tmp_path), shifted), fps=20)[0]
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(rows))['value'], [10, 10, 11, 11, 12])


def test_export_rows_of_a_video_survive_the_pickle_of_a_dataloader_worker(tmp_path):
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as writer:
        for i in range(3):
            image = np.full((16, 16, 3), 40 * i, dtype=np.uint8)
            writer.append('image', image, Time(**{HARNESS_WORLD: i * 100_000_000}))
    rows = EpisodeDictDataset(LocalDataset(tmp_path), fps=20)[0]
    assert isinstance(rows['image'], list)
    frames = pickle.loads(pickle.dumps(rows))['image']
    np.testing.assert_allclose([np.median(frame) for frame in frames], [0, 0, 40, 40, 80], atol=5)


def test_export_raises_the_error_of_a_frame_that_does_not_decode(tmp_path):
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as writer:
        for i in range(3):
            writer.append('value', i, Time(**{HARNESS_WORLD: i * 100_000_000}))

    def decode(value):
        if value == 1:
            raise IndexError('Could not decode frame 1')
        return value

    broken = Derive(value=lambda episode: Elementwise(episode['value'], lazy_sequence(decode)))
    with pytest.raises(IndexError, match='Could not decode frame 1'):
        EpisodeDictDataset(TransformedDataset(LocalDataset(tmp_path), broken), fps=20)[0]


def test_convert_to_lerobot_e2e(tmp_path):
    """E2e: mock positronic dataset -> convert to v3.0 -> verify structure."""
    num_episodes = 2
    num_frames = 5
    fps = 15
    output_dir = tmp_path / 'lerobot_output'

    mock_dataset = _MockDataset(num_episodes=num_episodes, num_frames=num_frames, fps=fps)

    lr_dataset = LeRobotDataset.create(
        repo_id='local', fps=fps, root=output_dir, use_videos=False, features=mock_dataset.meta['lerobot_features']
    )

    append_data_to_dataset(lr_dataset, mock_dataset, fps=fps, task='test task', num_workers=0)

    # Verify meta/info.json
    info_path = output_dir / 'meta' / 'info.json'
    assert info_path.exists(), f'meta/info.json not found at {info_path}'

    with info_path.open() as f:
        info = json.load(f)

    assert info['codebase_version'].startswith('v'), f'Unexpected codebase_version: {info["codebase_version"]}'
    assert info['fps'] == fps
    assert info['total_episodes'] == num_episodes

    # Verify data parquet files exist
    data_dir = output_dir / 'data'
    assert data_dir.exists(), f'data/ directory not found at {data_dir}'
    parquet_files = list(data_dir.rglob('*.parquet'))
    assert len(parquet_files) > 0, 'No parquet files found'

    # Verify by loading with LeRobotDataset
    loaded = LeRobotDataset(repo_id='local', root=output_dir)
    assert loaded.num_episodes == num_episodes
    assert len(loaded) == num_episodes * num_frames
