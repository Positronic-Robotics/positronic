"""
Convert Positronic datasets to LeRobot 0.3.3 format.

Examples:
- Convert to a new LeRobot dataset
  uv run --extra lerobot_0_3_3 python -m positronic.vendors.lerobot_0_3_3.to_lerobot convert \
    --dataset.path=/path/to/local_dataset \
    --output_dir=/path/to/lerobot_ds

- Append to an existing LeRobot dataset
  uv run --extra lerobot_0_3_3 python -m positronic.vendors.lerobot_0_3_3.to_lerobot append \
    --output_dir=/path/to/lerobot_ds \
    --dataset.path=/path/to/local_dataset
"""

import json
import logging
import resource  # This will fail on Windows, as this library is Unix only, but we don't support Windows anyway
from collections.abc import Sequence as AbcSequence

import configuronic as cfn
import numpy as np
import pos3
import torch
import tqdm
from eval_vocabulary.timeline import recording_timeline
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from pimm.logging import init_logging
from positronic import keys, utils
from positronic.cfg.ds import apply_codec
from positronic.dataset import Dataset
from positronic.dataset.time import Time
from positronic.policy.codecs import ACTION, GR00T_MODALITY, GR00T_MODALITY_PATH, LEROBOT_FEATURES
from positronic.policy.codecs.metadata import MODEL_SETTINGS, MODEL_SETTINGS_PATH
from positronic.policy.keys import ACTION_FPS


def _raise_fd_limit(min_soft_limit: int = 4096) -> None:
    """Increase soft RLIMIT_NOFILE to avoid LeRobot hitting macOS defaults."""
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(hard_limit, max(soft_limit, min_soft_limit))

    if soft_limit < target:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard_limit))
        except (ValueError, OSError):
            pass


def seconds_to_str(seconds: float) -> str:
    if seconds < 60:
        return f'{seconds:.2f}s'
    elif seconds < 3600:
        return f'{seconds / 60:.2f}m'
    else:
        return f'{seconds / 3600:.2f}h'


class EpisodeDictDataset(torch.utils.data.Dataset):
    """
    This dataset is used to load the episode data from the file and encode it into a dictionary.
    """

    def __init__(self, dataset: Dataset, fps: int):
        self.dataset = dataset
        self.fps = fps

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        episode = self.dataset[idx]
        timeline = recording_timeline(episode.timelines)
        start, finish = episode.bounds(timeline)
        # `Harness` rounds its recording period the same way, so each step it records at this rate falls on a frame.
        # The last frame is at or after `finish`, so it holds the last step.
        period = round(1e9 / self.fps)
        frames = (finish - start + period - 1) // period + 1
        timestamps = [Time(**{timeline: start + i * period}) for i in range(frames)]
        sampled = episode.time[timestamps]
        # A DataLoader worker pickles its result, and the lazy values of a signal can hold a local function. Indexing up
        # to `len` lets a decode error of a frame reach the caller.
        signals = episode.signals
        return {
            name: [value[i] for i in range(len(value))]
            if name in signals and not isinstance(value, np.ndarray)
            else value
            for name, value in sampled.items()
        }


# This function needs to be serialisable for PyTorch DataLoader
def _collate_fn(x):
    return x[0]


def append_data_to_dataset(
    lr_dataset: LeRobotDataset, p_dataset: Dataset, fps, task=None, num_workers=16, share=1.0, seed=42
):
    _raise_fd_limit()
    lr_dataset.start_image_writer(num_processes=num_workers)
    total_length_sec = 0

    episode_dataset = EpisodeDictDataset(p_dataset, fps=fps)
    if share < 1.0:
        n = len(episode_dataset)
        k = max(1, round(n * share))
        indices = sorted(np.random.default_rng(seed).choice(n, size=k, replace=False))
        episode_dataset = torch.utils.data.Subset(episode_dataset, indices)
        logging.info(f'Sampling {k}/{n} episodes (share={share}, seed={seed})')
    dataloader = torch.utils.data.DataLoader(
        episode_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_fn,
        # Each worker holds the decoded frames of a whole episode.
        prefetch_factor=1 if num_workers else None,
    )

    for episode_idx, ep_dict in enumerate(tqdm.tqdm(dataloader, desc='Processing episodes')):
        num_frames = len(ep_dict[ACTION])
        total_length_sec += num_frames * 1 / lr_dataset.fps

        for i in range(num_frames):
            frame = {}
            for key, value in ep_dict.items():
                frame[key] = ep_dict[key]
                if isinstance(value, AbcSequence | np.ndarray) and len(value) == num_frames:
                    frame[key] = frame[key][i]

            ep_task = task
            if task is None:
                ep_task = frame.get(keys.TASK, '')

            frame.pop(keys.TASK, None)
            lr_dataset.add_frame(frame, task=ep_task or '')

        lr_dataset.save_episode()
        lr_dataset.encode_episode_videos(episode_idx)
    logging.info(f'Total length of the dataset: {seconds_to_str(total_length_sec)}')


def _export_fps(dataset: Dataset, fps: int | None) -> int:
    if fps is None:
        assert ACTION_FPS in dataset.meta, '--fps not provided and dataset has no action_fps metadata'
        fps = int(dataset.meta[ACTION_FPS])
    if MODEL_SETTINGS in dataset.meta and fps != dataset.meta[ACTION_FPS]:
        raise ValueError('Export fps must match the training recipe action_fps; change the recipe settings')
    return fps


@cfn.config(video=True, dataset=apply_codec, fps=None, share=1.0, seed=42, num_workers=16)
def convert_to_lerobot_dataset(
    output_dir: str, fps: int | None, video: bool, dataset: Dataset, task=None, share=1.0, seed=42, num_workers=16
):
    fps = _export_fps(dataset, fps)
    output_dir = pos3.sync(output_dir, interval=None, sync_on_error=False)
    assert dataset.meta[LEROBOT_FEATURES] is not None, f'dataset.meta[{LEROBOT_FEATURES!r}] is required'

    lr_dataset = LeRobotDataset.create(
        repo_id='local',
        fps=fps,
        root=output_dir,
        use_videos=video,
        features=dataset.meta[LEROBOT_FEATURES],
        image_writer_threads=32,
    )
    # Adding this file after the LR dataset is created,
    # otherwise the former will complain about the directory not being empty.
    utils.save_run_metadata(output_dir, patterns=['*.py', '*.toml'])

    if MODEL_SETTINGS in dataset.meta:
        settings_path = output_dir / MODEL_SETTINGS_PATH
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps(dataset.meta[MODEL_SETTINGS], indent=2, allow_nan=False))

    if GR00T_MODALITY in dataset.meta:
        modality = dataset.meta.get(GR00T_MODALITY)
        if modality is not None:
            modality_path = output_dir / GR00T_MODALITY_PATH
            with modality_path.open('w', encoding='utf-8') as f:
                json.dump(modality, f, indent=2)

    append_data_to_dataset(
        lr_dataset=lr_dataset, p_dataset=dataset, task=task, fps=fps, share=share, seed=seed, num_workers=num_workers
    )
    logging.info(f'Dataset converted and saved to {output_dir}')


@cfn.config(dataset=apply_codec, fps=None, share=1.0, seed=42, num_workers=16)
def append_data_to_lerobot_dataset(
    output_dir: str, dataset: Dataset, fps: int | None, task=None, share=1.0, seed=42, num_workers=16
):
    fps = _export_fps(dataset, fps)
    output_dir = pos3.sync(output_dir, interval=None, sync_on_error=False)
    lr_dataset = LeRobotDataset(repo_id='local', root=output_dir)
    if MODEL_SETTINGS in dataset.meta and lr_dataset.fps != fps:
        raise ValueError('Existing LeRobot dataset and appended data have different frame rates')

    utils.save_run_metadata(output_dir, patterns=['*.py', '*.toml'], prefix='append_metadata')

    lr_modality_path = output_dir / GR00T_MODALITY_PATH
    ds_modality = dataset.meta.get(GR00T_MODALITY, None)
    settings_path = output_dir / MODEL_SETTINGS_PATH
    existing_settings = json.loads(settings_path.read_text()) if settings_path.exists() else None
    if existing_settings != dataset.meta.get(MODEL_SETTINGS):
        raise ValueError('Existing LeRobot dataset and appended data have different model settings')
    if lr_modality_path.exists():
        with lr_modality_path.open(encoding='utf-8') as f:
            lr_modality = json.load(f)
        if ds_modality is None or lr_modality != ds_modality:
            raise ValueError(
                "Mismatch in 'gr00t_modality':"
                " Existing LeRobot dataset modality and dataset.meta['gr00t_modality']"
                ' must both exist and be equal, or be absent from both.'
            )
    elif ds_modality is not None:
        raise ValueError("'gr00t_modality' exists in dataset.meta but not in the destination LeRobot dataset.")

    append_data_to_dataset(
        lr_dataset=lr_dataset, p_dataset=dataset, task=task, fps=fps, share=share, seed=seed, num_workers=num_workers
    )
    logging.info(f'Dataset extended and saved to {output_dir}')


@pos3.with_mirror()
def _internal_main():
    init_logging()
    cfn.cli({'convert': convert_to_lerobot_dataset, 'append': append_data_to_lerobot_dataset})


if __name__ == '__main__':
    _internal_main()
