"""What one export writes, where, and what it keeps off a page."""

import gc
import json
import os
import re
import shutil
import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, fields
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import cast
from urllib.request import urlopen

import numpy as np
import pytest
import rerun as rr
from av.container import InputContainer
from eval_vocabulary.outcome import SUCCESSFUL_ITEMS, TOTAL_ITEMS
from fastapi.testclient import TestClient

from positronic import keys
from positronic.cfg import analysis, dataset_viewer
from positronic.dataset import Dataset, Time
from positronic.dataset.dataset import FilterDataset
from positronic.dataset.episode import META_PATH, Episode, EpisodeContainer
from positronic.dataset.local_dataset import LocalDatasetWriter, load_all_datasets
from positronic.dataset.tests.test_episode import write_empty_scalar_file
from positronic.dataset.transforms import TransformedDataset
from positronic.dataset.transforms.episode import Derive, EpisodeTransform, Group, Identity
from positronic.dataset.vector import RECORDED_TIME
from positronic.dataset_viewer import static_export, web_app
from positronic.dataset_viewer.rerun_replay import (
    DEFAULT_MAX_HZ,
    DURATION_COLUMN,
    INDEX_COLUMN,
    ReplayLayout,
    get_dataset_root,
)
from positronic.dataset_viewer.static_export import (
    GROUP_INDEX_FILE,
    MAX_FILTER_KEYS_PER_GROUP,
    UNFILTERED_FILE,
    ExportedFile,
    FileKind,
    FilterSets,
    _fetch,
    _Output,
    asset_content_type,
    asset_files,
    export_static,
    validated_build_id,
    with_links_moved,
)
from positronic.dataset_viewer.web_app import (
    DOWNLOAD_LINK,
    MAX_COMPONENT_BYTES,
    VIEWER_DIR,
    Attribution,
    ColumnConfig,
    GroupTableConfig,
    TableConfig,
    app,
    app_state,
    download_link,
)
from positronic.drivers.recording import REQUESTED_JOINTS

OUTCOME = 'eval.outcome'
OBJECT = 'eval.object'
ATTEMPT = 'attempt'
HIDDEN_KEY = 'checkpoint_path'
HIDDEN_VALUE = 's3://internal/checkpoints/step_1000'
OBJECTS = ('Plastic banana', 'Wooden block')

TABLE = {
    INDEX_COLUMN: ColumnConfig(label='#', format='%d'),
    OUTCOME: ColumnConfig(label='Outcome', filter=True),
    OBJECT: ColumnConfig(label='Object', filter=True),
    ATTEMPT: ColumnConfig(label='Attempt'),
}
GROUPS = {
    'outcomes': GroupTableConfig(
        group_keys=OUTCOME,
        group_fn=lambda episodes: {'count': len(episodes)},
        format_table={OUTCOME: ColumnConfig(label='Outcome'), 'count': ColumnConfig(label='Episodes', format='%d')},
        group_filter_keys={OBJECT: 'Object'},
    ),
    'attempts': GroupTableConfig(
        group_keys=OUTCOME,
        group_fn=lambda episodes: {'count': len(episodes)},
        format_table={OUTCOME: ColumnConfig(label='Outcome'), 'count': ColumnConfig(label='Episodes', format='%d')},
        group_filter_keys={ATTEMPT: 'Attempt'},
    ),
    'pairs': GroupTableConfig(
        group_keys=OUTCOME,
        group_fn=lambda episodes: {'count': len(episodes)},
        format_table={OUTCOME: ColumnConfig(label='Outcome'), 'count': ColumnConfig(label='Episodes', format='%d')},
        group_filter_keys={OBJECT: 'Object', ATTEMPT: 'Attempt'},
    ),
}


class _KeepStatic(EpisodeTransform):
    def __init__(self, kept: tuple[str, ...]):
        self._kept = frozenset(kept)

    def __call__(self, episode: Episode) -> Episode:
        static = {name: value for name, value in episode.static.items() if name in self._kept}
        return EpisodeContainer({**episode.signals, **static}, meta=episode.meta)


def a_dataset(root: Path, *statics: dict) -> Dataset:
    """One episode per static-value dict, each four joint samples long."""
    with LocalDatasetWriter(root) as writer:
        for static in statics:
            with writer.new_episode() as episode:
                for name, value in static.items():
                    episode.set_static(name, value)
                for step in range(4):
                    episode.append(
                        keys.JOINTS, np.zeros(7, dtype=np.float32), Time(**{RECORDED_TIME: 10_000 + step * 1_000})
                    )
    return load_all_datasets(root)


@pytest.fixture
def dataset(tmp_path):
    """Two episodes; one static value is long enough to become a download, one is hidden."""
    return a_dataset(
        tmp_path / 'dataset',
        *(
            {
                keys.TASK: 'Put the banana on the plate',
                OUTCOME: 'Success' if index == 0 else 'Failure',
                OBJECT: object_name,
                ATTEMPT: index + 1,
                'notes': 'n' * 2000,
                'artifacts': [b'first blob', 'short'],
                HIDDEN_KEY: HIDDEN_VALUE,
            }
            for index, object_name in enumerate(OBJECTS)
        ),
    )


def shown(dataset):
    return TransformedDataset(dataset, _KeepStatic((keys.TASK, OUTCOME, OBJECT, ATTEMPT, 'notes', 'artifacts')))


def export_all(dataset, out, **settings) -> list[ExportedFile]:
    """Every file an export of `dataset` writes, its steps run to the end."""
    return [file for step in export_static(dataset, out, **settings) for file in step.files]


def an_export(dataset, out, **overrides):
    settings = {'ep_table_cfg': TABLE, 'max_resolution': 64, 'assets': False, 'full_dataset': dataset}
    return export_all(shown(dataset), out, **{**settings, **overrides})


def paths_of(files) -> set[str]:
    return {str(file.path) for file in files}


def test_a_page_is_a_directory_with_an_index_file_and_an_api_response_is_json(dataset, tmp_path):
    written = paths_of(an_export(dataset, tmp_path / 'out'))

    assert {'index.html', 'episodes/index.html', 'episode/0/index.html', 'episode/1/index.html'} <= written
    assert {'api/episodes.json', 'api/dataset_info.json', 'api/dataset_status.json'} <= written


def test_every_file_named_is_on_disk_and_nothing_else_is(dataset, tmp_path):
    out = tmp_path / 'out'
    written = an_export(dataset, out)

    on_disk = {str(PurePosixPath(path.relative_to(out))) for path in out.rglob('*') if path.is_file()}
    assert on_disk == paths_of(written)
    assert all(file.size == (out / file.path).stat().st_size for file in written)


def test_a_group_table_gets_one_file_per_filter_set_and_an_index_naming_them(dataset, tmp_path):
    out = tmp_path / 'out'
    an_export(dataset, out, group_tables=GROUPS)

    index = json.loads((out / 'api/groups/outcomes' / GROUP_INDEX_FILE).read_text())
    assert index[0] == {'params': {}, 'file': UNFILTERED_FILE}
    assert [entry['params'] for entry in index[1:]] == [{OBJECT: OBJECTS[0]}, {OBJECT: OBJECTS[1]}]
    for entry in index:
        assert (out / 'api/groups/outcomes' / entry['file']).is_file()


def test_a_filtered_group_file_holds_only_that_filter_s_episodes(dataset, tmp_path):
    out = tmp_path / 'out'
    an_export(dataset, out, group_tables=GROUPS)

    index = json.loads((out / 'api/groups/outcomes' / GROUP_INDEX_FILE).read_text())
    block = next(entry for entry in index if entry['params'] == {OBJECT: 'Wooden block'})
    table = json.loads((out / 'api/groups/outcomes' / block['file']).read_text())
    outcome = [column['key'] for column in table['columns']].index(OUTCOME)
    assert [row[1][outcome] for row in table['episodes']] == ['Failure']


def test_a_build_id_moves_the_recordings_and_the_downloads_under_it(dataset, tmp_path):
    out = tmp_path / 'out'
    written = paths_of(an_export(dataset, out, build_id='bld'))

    page = (out / 'episode/0/index.html').read_text()
    assert '"build/bld/api/episode_rrd/0"' in page
    assert '"build/bld/api/episode/0/static/notes"' in page
    assert 'build/bld/api/episode_rrd/0' in written
    assert 'build/bld/api/episode/0/static/notes' in written
    assert (out / 'build/bld/api/episode/0/static/notes').read_bytes() == b'n' * 2000


def test_without_a_build_id_the_large_files_sit_at_their_routes(dataset, tmp_path):
    out = tmp_path / 'out'
    written = paths_of(an_export(dataset, out))

    page = (out / 'episode/0/index.html').read_text()
    assert '"api/episode_rrd/0"' in page and 'build/' not in page
    assert {'api/episode_rrd/0', 'api/episode_rrd/1', 'api/episode/0/static/notes'} <= written


@pytest.mark.parametrize('build_id', ['', 'bld'])
def test_a_named_recording_sits_at_its_name_in_every_build_and_the_page_links_it(
    dataset: Dataset, tmp_path: Path, build_id: str
):
    out = tmp_path / 'out'
    files = paths_of(an_export(dataset, out, build_id=build_id, recording_names=['first', '0']))

    assert {path for path in files if 'episode_rrd' in path} == {'api/episode_rrd/first', 'api/episode_rrd/0'}
    assert 'appUrl("api/episode_rrd/first")' in (out / 'episode/0/index.html').read_text()
    assert 'appUrl("api/episode_rrd/0")' in (out / 'episode/1/index.html').read_text()


@pytest.mark.parametrize(
    ('names', 'refusal'),
    [
        (['one'], '1 names'),
        (['one', 'one'], 'two episodes'),
        (['one', 'ONE'], 'two episodes'),
        (['one', ''], "got ''"),
        (['one', '..'], 'got'),
        (['one', 'a/b'], 'got'),
        (['one', 'a%2Fb'], 'got'),
        (['one', 'n' * (MAX_COMPONENT_BYTES + 1)], 'got'),
    ],
)
def test_recording_names_that_are_not_one_path_segment_per_episode_are_refused_before_a_write(
    dataset: Dataset, tmp_path: Path, names: list[str], refusal: str
):
    with pytest.raises(ValueError, match=refusal):
        an_export(dataset, tmp_path / 'out', recording_names=names)
    assert not (tmp_path / 'out').exists()


def test_held_recordings_with_no_names_are_refused(dataset: Dataset, tmp_path: Path):
    with pytest.raises(ValueError, match='recording_names'):
        an_export(dataset, tmp_path / 'out', held_recordings={'one'})


def test_a_recording_is_moved_from_the_file_built_under_the_scratch_dir_and_not_read_through_the_client(
    dataset, tmp_path, monkeypatch
):
    def fetch_no_recording(client, path, params=None):
        assert 'episode_rrd' not in path, path
        return _fetch(client, path, params)

    moved: dict[Path, Path] = {}
    move = shutil.move

    def move_recording(source, target):
        moved[Path(target)] = Path(source)
        return move(source, target)

    monkeypatch.setattr('positronic.dataset_viewer.static_export._fetch', fetch_no_recording)
    monkeypatch.setattr(shutil, 'move', move_recording)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()

    files = an_export(dataset, tmp_path / 'out', scratch_dir=scratch)

    recordings = [tmp_path / 'out' / path for path in paths_of(files) if 'episode_rrd' in path]
    assert len(recordings) == 2
    assert all(moved[target].is_relative_to(scratch) and moved[target].suffix == '.rrd' for target in recordings)
    assert all(target.stat().st_size > 0 for target in recordings)
    assert not any(scratch.iterdir())


class _Watched(Dataset):
    """`dataset`, with a weak reference to each episode it hands out."""

    def __init__(self, dataset: Dataset):
        self._dataset = dataset
        self._handed: list[tuple[int, weakref.ref[Episode]]] = []

    def __len__(self) -> int:
        return len(self._dataset)

    def _get_episode(self, index: int) -> Episode:
        episode = cast(Episode, self._dataset[index])
        self._handed.append((index, weakref.ref(episode)))
        return episode

    def indexes_still_held(self) -> set[int]:
        """The index of each episode handed out that something still holds, after a collection."""
        gc.collect()
        return {index for index, handed in self._handed if handed() is not None}


def test_the_export_holds_no_episode_between_two_reads(dataset, tmp_path, monkeypatch):
    full_dataset, shown_dataset = _Watched(dataset), _Watched(shown(dataset))
    held_at_each_read: list[set[int]] = []

    def watch() -> None:
        held_at_each_read.append(full_dataset.indexes_still_held() | shown_dataset.indexes_still_held())

    def fetch_and_watch(client, path, params=None):
        watch()
        return _fetch(client, path, params)

    stream = web_app.stream_episode_rrd

    def stream_and_watch(ds, episode_id, **kwargs):
        watch()
        yield from stream(ds, episode_id, **kwargs)

    monkeypatch.setattr('positronic.dataset_viewer.static_export._fetch', fetch_and_watch)
    monkeypatch.setattr(web_app, 'stream_episode_rrd', stream_and_watch)

    export_all(
        shown_dataset,
        tmp_path / 'out',
        ep_table_cfg=TABLE,
        group_tables=GROUPS,
        max_resolution=64,
        assets=False,
        full_dataset=full_dataset,
        workers=1,
    )

    assert len(held_at_each_read) > len(dataset)
    assert all(held == set() for held in held_at_each_read)


CAMERAS = (keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE)


def a_camera_dataset(root: Path, episodes: int, first_joint_step: int = 0) -> Dataset:
    """`episodes` episodes, each with four frames of each camera, and one joint sample per frame from
    `first_joint_step` on."""
    with LocalDatasetWriter(root) as writer:
        for _ in range(episodes):
            with writer.new_episode() as episode:
                for step in range(4):
                    at = Time(**{RECORDED_TIME: 10_000 + step * 1_000})
                    for camera in CAMERAS:
                        episode.append(camera, np.zeros((16, 16, 3), dtype=np.uint8), at)
                    if step >= first_joint_step:
                        episode.append(keys.JOINTS, np.zeros(7, dtype=np.float32), at)
    return load_all_datasets(root)


def test_the_videos_of_a_built_recording_are_closed_before_the_next_recording_is_built(tmp_path, monkeypatch):
    dataset = a_camera_dataset(tmp_path / 'dataset', 3)
    stream = web_app.stream_episode_rrd
    open_video_counts: list[int] = []

    def stream_and_count(ds, episode_id, **kwargs):
        open_video_counts.append(sum(isinstance(o, InputContainer) for o in gc.get_objects()))
        yield from stream(ds, episode_id, **kwargs)

    monkeypatch.setattr(web_app, 'stream_episode_rrd', stream_and_count)
    gc.collect()
    # Off, so only the export's own collection can close a video.
    gc.disable()
    try:
        export_all(dataset, tmp_path / 'out', max_resolution=64, assets=False, workers=1)
    finally:
        gc.enable()

    # The video of the last frame decoded stays open in the frame cache, whatever the count of episodes.
    assert len(open_video_counts) == 3
    assert max(open_video_counts) <= 1


def _recording_builder_threads(monkeypatch) -> list[int]:
    """Wrap the recording builder so each call records the thread it runs on."""
    stream = web_app.stream_episode_rrd
    threads: list[int] = []

    def stream_and_record(ds, episode_id, **kwargs):
        threads.append(threading.get_ident())
        yield from stream(ds, episode_id, **kwargs)

    monkeypatch.setattr(web_app, 'stream_episode_rrd', stream_and_record)
    return threads


def test_each_recording_is_built_with_the_layout_the_export_is_given(dataset, tmp_path, monkeypatch):
    layout = ReplayLayout(split_shares=(3, 1), view_shares=(1, 3), charts={}, show_unnamed_signals=False)
    stream = web_app.stream_episode_rrd
    layouts: list[ReplayLayout | None] = []

    def stream_and_record(ds, episode_id, **kwargs):
        layouts.append(kwargs['layout'])
        yield from stream(ds, episode_id, **kwargs)

    monkeypatch.setattr(web_app, 'stream_episode_rrd', stream_and_record)

    an_export(dataset, tmp_path / 'out', layout=layout, workers=1)

    assert layouts == [layout, layout]


def test_the_recordings_are_built_on_worker_threads_and_the_export_moves_them(dataset, tmp_path, monkeypatch):
    threads = _recording_builder_threads(monkeypatch)

    files = paths_of(an_export(dataset, tmp_path / 'out', workers=2))

    assert len(threads) == 2
    assert threading.get_ident() not in threads
    assert len([path for path in files if 'episode_rrd' in path]) == 2


def test_one_worker_builds_each_recording_on_the_export_s_own_thread(dataset, tmp_path, monkeypatch):
    threads = _recording_builder_threads(monkeypatch)

    an_export(dataset, tmp_path / 'out', workers=1)

    assert threads == [threading.get_ident()] * 2


def test_fewer_than_one_worker_is_refused(dataset, tmp_path):
    with pytest.raises(ValueError):
        an_export(dataset, tmp_path / 'out', workers=0)


def test_two_views_of_one_dataset_through_one_scratch_dir_each_get_their_own_recording(dataset, tmp_path):
    """A transformed view keeps the dataset's root and its uids, so nothing but the export tells the two apart."""
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    whole = paths_of(an_export(dataset, tmp_path / 'whole', scratch_dir=scratch))
    without_joints = TransformedDataset(dataset, Identity(remove=[keys.JOINTS]))
    thinned = paths_of(an_export(dataset, tmp_path / 'thinned', scratch_dir=scratch, full_dataset=without_joints))

    recording = next(path for path in whole if 'episode_rrd/0' in path)
    assert recording in thinned
    assert (tmp_path / 'whole' / recording).stat().st_size > (tmp_path / 'thinned' / recording).stat().st_size


# The key `staged` derives.
STAGE = 'stage'
STAGED_TABLE = {
    **TABLE,
    DURATION_COLUMN: ColumnConfig(label='Duration', format='%.3f sec'),
    STAGE: ColumnConfig(label='Stage', filter=True),
    # A column whose value is a download in the `dataset` fixture.
    'notes': ColumnConfig(label='Notes'),
}


def _seconds(episode: Episode) -> float:
    first, last = episode.bounds(RECORDED_TIME)
    return (last - first) / 1e9


STAGED_GROUPS = {
    'outcomes': GroupTableConfig(
        group_keys=OUTCOME,
        group_fn=lambda episodes: {
            'count': len(episodes),
            'seconds': sum(_seconds(episode) for episode in episodes),
            'first': min(episode.bounds((RECORDED_TIME,)).start[RECORDED_TIME] for episode in episodes),
            STAGE: max(episode[STAGE] for episode in episodes),
        },
        format_table={
            OUTCOME: ColumnConfig(label='Outcome'),
            'count': ColumnConfig(label='Episodes', format='%d'),
            'seconds': ColumnConfig(label='Seconds', format='%.3f'),
            'first': ColumnConfig(label='First', format='%d'),
            STAGE: ColumnConfig(label='Stage'),
        },
        group_filter_keys={OBJECT: 'Object', STAGE: 'Stage'},
    )
}


def _joint_samples(episode: Episode) -> int:
    return len(episode[keys.JOINTS])


def staged(dataset: Dataset) -> Dataset:
    """`dataset` with a static value derived from a recorded signal, as a view of rollouts derives its stage."""
    return TransformedDataset(dataset, Group(Identity(), Derive(stage=_joint_samples)))


def test_the_tables_an_export_writes_are_what_the_app_serves_reading_every_episode_whole(dataset, tmp_path):
    view, out = staged(dataset), tmp_path / 'out'
    export_all(view, out, ep_table_cfg=STAGED_TABLE, group_tables=STAGED_GROUPS, max_resolution=64, assets=False)

    with web_app.app_state_restored():
        web_app.configure_tables(
            root=get_dataset_root(view) or 'unknown_dataset',
            cache_dir=tmp_path / 'cache',
            ep_table_cfg=STAGED_TABLE,
            group_tables=STAGED_GROUPS,
            home_page=None,
            max_resolution=64,
            max_hz=DEFAULT_MAX_HZ,
            layout=None,
        )
        web_app.configure_pages(show_paths=False, static_export=True)
        web_app.install_dataset(view)
        client = TestClient(app)
        for route in ('api/episodes', 'api/dataset_info'):
            assert (out / f'{route}.json').read_bytes() == _fetch(client, f'/{route}')[0]
        index = json.loads((out / 'api/groups/outcomes' / GROUP_INDEX_FILE).read_text())
        assert len(index) > 2
        for entry in index:
            served = _fetch(client, '/api/groups/outcomes', entry['params'])[0]
            assert (out / 'api/groups/outcomes' / entry['file']).read_bytes() == served


def test_an_export_writes_the_count_of_each_value_of_the_summary_column(dataset, tmp_path):
    out = tmp_path / 'out'
    an_export(dataset, out, summary_column=OUTCOME)

    summary = json.loads((out / 'api/dataset_info.json').read_text())[web_app.DATASET_SUMMARY]
    counts = [asdict(web_app.ValueCount(value, 1)) for value in ('Failure', 'Success')]
    assert summary[fields(web_app.ColumnSummary)[1].name] == counts


def test_a_summary_value_the_header_cannot_count_stops_the_export_before_its_episode_is_written(tmp_path):
    dataset = a_dataset(
        tmp_path / 'dataset',
        {keys.TASK: 'Put the banana on the plate', OUTCOME: 'Success'},
        {keys.TASK: 'Put the banana on the plate', OUTCOME: ['Success', 'Failure']},
    )
    out = tmp_path / 'out'

    with pytest.raises(ValueError, match='holds a list in episode 1'):
        export_all(dataset, out, ep_table_cfg=TABLE, summary_column=OUTCOME, max_resolution=64, assets=False, workers=1)
    assert (out / 'episode/0/index.html').exists()
    assert not (out / 'episode/1').exists()


def test_an_exported_duration_runs_from_the_first_sample_when_a_command_stream_starts_late(tmp_path):
    with LocalDatasetWriter(tmp_path / 'dataset') as writer, writer.new_episode() as episode:
        for second in range(1, 12):
            episode.append(keys.JOINTS, np.zeros(7, dtype=np.float32), Time(**{RECORDED_TIME: second * 1_000_000_000}))
        for second in (4, 10):
            episode.append(keys.TARGET_GRIP, 0.5, Time(**{RECORDED_TIME: second * 1_000_000_000}))
    out = tmp_path / 'out'
    duration = {DURATION_COLUMN: ColumnConfig(label='Duration')}
    export_all(load_all_datasets(tmp_path / 'dataset'), out, ep_table_cfg=duration, max_resolution=64, assets=False)

    assert json.loads((out / 'api/episodes.json').read_text())['episodes'] == [[0, [10.0]]]


@pytest.mark.parametrize('signal', [None, REQUESTED_JOINTS, keys.arm_signal(REQUESTED_JOINTS, 'left')])
@pytest.mark.parametrize(
    ('group', 'rate'), [(analysis.checkpoint_table(), 'UPH'), (dataset_viewer.finetune_group_by_task(), 'uph')]
)
def test_exported_rates_use_the_recording_span_without_joint_requests(
    tmp_path: Path, group: GroupTableConfig, rate: str, signal: str | None
) -> None:
    with LocalDatasetWriter(tmp_path / 'dataset') as writer, writer.new_episode() as episode:
        episode.set_static(keys.TASK, 'pick')
        episode.set_static('units', 2)
        episode.set_static('model', 'test')
        episode.set_static('checkpoint', 'test')
        episode.set_static(SUCCESSFUL_ITEMS, 2)
        episode.set_static(TOTAL_ITEMS, 3)
        for second in (1, 12):
            episode.append(keys.JOINTS, np.zeros(7, dtype=np.float32), Time(**{RECORDED_TIME: second * 1_000_000_000}))
        for second in (2, 11):
            episode.append(keys.GRIP, 0.5, Time(**{RECORDED_TIME: second * 1_000_000_000}))
        if signal is not None:
            episode.append(signal, np.zeros(7, dtype=np.float32), Time(**{RECORDED_TIME: 13_000_000_000}))
    out = tmp_path / 'out'
    columns = {**analysis.episodes_table(), **dataset_viewer.finetune_episodes_table()}
    raw = GroupTableConfig(
        group_keys=keys.TASK,
        group_fn=lambda episodes: {'start': episodes[0].bounds(RECORDED_TIME).start},
        format_table={keys.TASK: columns[keys.TASK], 'start': ColumnConfig(label='Start')},
    )
    groups = {'rates': group, 'raw': raw}
    export_all(load_all_datasets(tmp_path / 'dataset'), out, ep_table_cfg=columns, group_tables=groups, assets=False)
    table = json.loads((out / 'api/groups/rates' / UNFILTERED_FILE).read_text())
    column = [c['key'] for c in table['columns']].index(rate)
    assert table['episodes'][0][1][column][0] == pytest.approx(720)
    unfiltered = json.loads((out / 'api/groups/raw' / UNFILTERED_FILE).read_text())
    assert unfiltered['episodes'][0][1] == ['pick', 13_000_000_000 if signal is not None else 2_000_000_000]


def test_an_episode_with_a_signal_of_no_rows_is_exported(tmp_path):
    with LocalDatasetWriter(tmp_path / 'dataset') as writer, writer.new_episode() as episode:
        for second in range(1, 4):
            episode.append(keys.JOINTS, np.zeros(7, dtype=np.float32), Time(**{RECORDED_TIME: second * 1_000_000_000}))
    [episode_dir] = [path.parent for path in (tmp_path / 'dataset').rglob('meta.json')]
    write_empty_scalar_file(episode_dir, 'marks')
    out = tmp_path / 'out'
    duration = {DURATION_COLUMN: ColumnConfig(label='Duration')}
    export_all(load_all_datasets(tmp_path / 'dataset'), out, ep_table_cfg=duration, max_resolution=64, assets=False)

    assert json.loads((out / 'api/episodes.json').read_text())['episodes'] == [[0, [2.0]]]


def test_a_table_holds_no_download_of_an_episode(dataset, tmp_path):
    keys_seen: list[set[str]] = []

    def count_and_record(episodes: list[Episode]) -> dict:
        keys_seen.extend(set(episode) for episode in episodes)
        return {'count': len(episodes)}

    group = GroupTableConfig(
        group_keys=OUTCOME, group_fn=count_and_record, format_table=GROUPS['outcomes'].format_table
    )
    an_export(dataset, tmp_path / 'out', group_tables={'outcomes': group})

    assert keys_seen and all(OUTCOME in seen and not {'notes', 'artifacts'} & seen for seen in keys_seen)


@pytest.mark.parametrize(
    ('read', 'refusal'),
    [
        (lambda episode: episode.signals, 'keeps no signal'),
        (lambda episode: episode['notes'], 'keeps no download'),
        (lambda episode: episode.get('notes'), 'keeps no download'),
        (lambda episode: 'notes' in episode, 'keeps no download'),
    ],
    ids=['signal', 'download', 'download-by-get', 'download-by-in'],
)
def test_a_group_function_that_reads_a_signal_or_a_download_stops_the_export(dataset, tmp_path, read, refusal):
    group = GroupTableConfig(
        group_keys=OUTCOME,
        group_fn=lambda episodes: {'count': len([read(episode) for episode in episodes])},
        format_table=GROUPS['outcomes'].format_table,
    )
    with pytest.raises(TypeError, match=refusal):
        an_export(dataset, tmp_path / 'out', group_tables={'outcomes': group})


def _episode_paths(index: int) -> re.Pattern[str]:
    return re.compile(rf'(episode/{index}/index\.html|api/episode_rrd/{index}|api/episode/{index}/static/.+)')


def test_each_episode_is_a_step_of_its_own_files_and_the_last_step_holds_the_rest(dataset, tmp_path):
    settings = {'ep_table_cfg': TABLE, 'group_tables': GROUPS, 'max_resolution': 64, 'full_dataset': dataset}
    steps = list(export_static(shown(dataset), tmp_path / 'out', assets=False, **settings))

    assert [step.episode_index for step in steps] == [0, 1, None]
    for index, step in enumerate(steps[:-1]):
        assert all(_episode_paths(index).fullmatch(str(file.path)) for file in step.files)
    assert not any(_episode_paths(index).fullmatch(str(file.path)) for index in (0, 1) for file in steps[-1].files)
    assert {'index.html', 'api/episodes.json', 'api/groups/outcomes/index.json'} <= paths_of(steps[-1].files)


@pytest.mark.parametrize('workers', [1, 2])
def test_a_caller_that_deletes_each_episode_and_its_files_at_its_step_publishes_what_an_export_writes(
    tmp_path, workers
):
    """Each step is copied to a host directory, then the episode and the step's files are deleted."""
    dataset = a_camera_dataset(tmp_path / 'dataset', 3)
    directories = [Path(cast(Episode, episode).meta[META_PATH]) for episode in dataset]
    settings = {'ep_table_cfg': STAGED_TABLE, 'group_tables': STAGED_GROUPS, 'max_resolution': 64, 'assets': False}
    kept = tmp_path / 'kept'
    export_all(staged(dataset), kept, **settings)

    out, host = tmp_path / 'out', tmp_path / 'host'
    for step in export_static(staged(dataset), out, workers=workers, **settings):
        for file in step.files:
            (host / file.path).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(out / file.path, host / file.path)
        if step.episode_index is not None:
            shutil.rmtree(directories[step.episode_index])

    published = {str(PurePosixPath(path.relative_to(host))) for path in host.rglob('*') if path.is_file()}
    assert published == {str(PurePosixPath(path.relative_to(kept))) for path in kept.rglob('*') if path.is_file()}
    for path in published:
        if 'episode_rrd' not in path:
            assert (host / path).read_bytes() == (kept / path).read_bytes(), path
    assert not any(directory.exists() for directory in directories)


@pytest.mark.parametrize('workers', [1, 2])
def test_an_episode_whose_recording_is_held_is_written_without_it_from_video_files_that_hold_no_video(
    tmp_path: Path, workers: int
):
    # Only the cameras cover the first two steps, so the replay start and the duration come from their times.
    dataset = a_camera_dataset(tmp_path / 'dataset', 3, first_joint_step=2)
    settings = {'ep_table_cfg': STAGED_TABLE, 'group_tables': STAGED_GROUPS, 'max_resolution': 64, 'assets': False}
    settings |= {'recording_names': ['a', 'b', 'c'], 'workers': workers}
    whole, out = tmp_path / 'whole', tmp_path / 'out'
    whole_files = paths_of(export_all(staged(dataset), whole, **settings))
    for index in (0, 2):
        videos = list(Path(cast(Episode, dataset[index]).meta[META_PATH]).glob('*.mp4'))
        assert len(videos) == len(CAMERAS)
        for video in videos:
            video.write_bytes(bytes(video.stat().st_size))

    held = {'a', 'c', 'of-no-episode'}
    steps = list(export_static(staged(load_all_datasets(tmp_path / 'dataset')), out, held_recordings=held, **settings))

    assert [step.episode_index for step in steps] == [0, 1, 2, None]
    written = {path for step in steps for path in paths_of(step.files)}
    assert whole_files - written == {'api/episode_rrd/a', 'api/episode_rrd/c'} and written < whole_files
    for path in written - {'api/episode_rrd/b'}:
        assert (out / path).read_bytes() == (whole / path).read_bytes(), path


def test_a_recording_is_built_from_the_full_dataset(dataset, tmp_path):
    """The recording builder reads an episode's robot model out of its static values."""
    out = tmp_path / 'out'
    files = {str(file.path): file for file in an_export(dataset, out)}

    assert files['api/episode_rrd/0'].size > 0
    assert files['api/episode_rrd/0'].content_type == 'application/octet-stream'


def test_a_hidden_static_value_reaches_no_page_and_no_file(dataset, tmp_path):
    out = tmp_path / 'out'
    an_export(dataset, out, group_tables=GROUPS)

    for path in out.rglob('*'):
        if path.is_file() and not str(path).endswith('episode_rrd/0') and not str(path).endswith('episode_rrd/1'):
            assert HIDDEN_VALUE.encode() not in path.read_bytes(), path
            assert b'/dataset/' not in path.read_bytes(), path


def test_a_prefix_and_a_title_reach_every_page(dataset, tmp_path):
    out = tmp_path / 'out'
    an_export(dataset, out, base_href='/v/tok/', title='A run')

    for page in ('index.html', 'episodes/index.html', 'episode/1/index.html'):
        body = (out / page).read_text()
        assert '<base href="/v/tok/" />' in body
        assert 'A run' in body
        assert 'window.STATIC_EXPORT = true;' in body


def test_an_attribution_reaches_every_page(dataset, tmp_path):
    out = tmp_path / 'out'
    publisher = Attribution(label='Positronic Robotics', url='https://positronic.ro/')
    an_export(dataset, out, attribution=publisher)

    for page in ('index.html', 'episodes/index.html', 'episode/1/index.html'):
        body = (out / page).read_text()
        assert 'by <a href="https://positronic.ro/" target="_blank" rel="noopener">Positronic Robotics</a>' in body


def test_an_export_with_no_attribution_names_nobody(dataset, tmp_path):
    out = tmp_path / 'out'
    an_export(dataset, out)

    for page in ('index.html', 'episodes/index.html', 'episode/1/index.html'):
        assert 'attribution' not in (out / page).read_text()


def test_the_assets_are_written_only_when_asked(dataset, tmp_path):
    without = paths_of(an_export(dataset, tmp_path / 'bare'))
    with_assets = paths_of(an_export(dataset, tmp_path / 'whole', assets=True))

    assert not [path for path in without if path.startswith('static/')]
    assert 'static/app.js' in with_assets and 'static/styles.css' in with_assets
    assert any(path.startswith('static/rerun/') and path.endswith('.wasm') for path in with_assets)


def test_the_kind_of_a_written_file_separates_the_pages_the_api_the_build_and_the_assets(dataset, tmp_path):
    written = an_export(dataset, tmp_path / 'out', build_id='bld', assets=True)

    by_kind = {kind: sorted(str(file.path) for file in written if file.kind is kind) for kind in FileKind}

    assert 'index.html' in by_kind[FileKind.PAGE]
    assert not [path for path in by_kind[FileKind.PAGE] if path.startswith(('api/', 'build/', 'static/'))]
    assert by_kind[FileKind.API] and all(path.startswith('api/') for path in by_kind[FileKind.API])
    assert by_kind[FileKind.BUILD] and all(path.startswith('build/bld/') for path in by_kind[FileKind.BUILD])
    assert by_kind[FileKind.ASSET] and all(path.startswith('static/') for path in by_kind[FileKind.ASSET])


def test_the_asset_list_holds_the_viewer_of_the_release_the_pages_load():
    viewer = PurePosixPath('static', VIEWER_DIR, rr.__version__)
    listed = [(path, file) for path, file in asset_files() if path.is_relative_to(viewer)]

    assert listed
    assert all(file.is_file() for _, file in listed)


def test_the_assets_of_an_export_that_names_no_directory_sit_at_the_asset_route(dataset, tmp_path):
    out = tmp_path / 'out'
    written = an_export(dataset, out, assets=True)

    assert sorted(str(file.path) for file in written if file.kind is FileKind.ASSET) == sorted(
        str(path) for path, _ in asset_files()
    )
    assert 'href="/static/styles.css"' in (out / 'index.html').read_text()
    assert f'/static/{VIEWER_DIR}/{rr.__version__}/index.html' in (out / 'episode/0/index.html').read_text()


def test_an_export_writes_its_assets_under_the_directory_it_is_given_and_its_pages_read_them_there(dataset, tmp_path):
    out, directory = tmp_path / 'out', PurePosixPath('static/a1b2c3d4e5f6a7b8')
    written = an_export(dataset, out, assets=True, asset_dir=directory)

    at_directory = sorted(str(file.path) for file in written if file.kind is FileKind.ASSET)
    assert at_directory == sorted(str(path) for path, _ in asset_files(directory))
    assert all(path.startswith(f'{directory}/') for path in at_directory)
    assert f'{directory}/{VIEWER_DIR}/{rr.__version__}/index.html' in at_directory
    assert f'href="/{directory}/styles.css"' in (out / 'index.html').read_text()
    assert f'/{directory}/{VIEWER_DIR}/{rr.__version__}/index.html' in (out / 'episode/0/index.html').read_text()


@pytest.mark.parametrize('directory', ['assets', '/static/rooted', 'static/../etc', 'static/a b'])
def test_an_asset_directory_outside_the_asset_route_or_past_one_segment_each_is_refused(directory, dataset, tmp_path):
    with pytest.raises(ValueError, match='asset directory'):
        an_export(dataset, tmp_path / 'out', asset_dir=PurePosixPath(directory))


def test_every_non_empty_filter_set_an_episode_satisfies_is_listed_once_and_the_shortest_first():
    sets = FilterSets(most=10)
    for values in ({'a': 'x', 'b': '1'}, {'b': '2'}, {'a': 'x', 'b': '1'}):
        sets.add(values)

    assert sets.shortest_first() == [{'a': 'x'}, {'b': '1'}, {'b': '2'}, {'a': 'x', 'b': '1'}]


def test_filter_sets_past_the_bound_are_refused_at_the_episode_that_passes_the_count():
    sets = FilterSets(most=5)
    for n in range(5):
        sets.add({'k': str(n)})

    with pytest.raises(ValueError, match='more than 5 filter sets'):
        sets.add({'k': '5'})


def test_a_filter_set_no_episode_satisfies_gets_no_file(dataset, tmp_path):
    out = tmp_path / 'out'
    an_export(dataset, out, group_tables=GROUPS)

    index = json.loads((out / 'api/groups/pairs' / GROUP_INDEX_FILE).read_text())
    assert index[0]['params'] == {}
    assert sorted(json.dumps(entry['params'], sort_keys=True) for entry in index[1:]) == sorted(
        json.dumps(params, sort_keys=True)
        for params in (
            {OBJECT: OBJECTS[0]},
            {OBJECT: OBJECTS[1]},
            {ATTEMPT: '1'},
            {ATTEMPT: '2'},
            {OBJECT: OBJECTS[0], ATTEMPT: '1'},
            {OBJECT: OBJECTS[1], ATTEMPT: '2'},
        )
    )


def test_a_link_is_moved_in_the_nodes_a_page_carries_it_and_an_equal_value_is_not():
    recording, scene = 'api/episode_rrd/3', 'api/episode/3/static/scene'
    download = {DOWNLOAD_LINK: 'api/episode/3/static/scene', 'size': 6}
    values = {'twin': 'api/episode_rrd/3', 'note': 'api/episode/3/static/note'}
    page = f'appUrl("api/episode_rrd/3") {json.dumps(download)} {json.dumps(values)} href="episodes"'

    moved = with_links_moved(page, {link: PurePosixPath('build/bld', link) for link in (recording, scene)})

    assert 'appUrl("build/bld/api/episode_rrd/3")' in moved
    assert json.dumps({**download, DOWNLOAD_LINK: 'build/bld/api/episode/3/static/scene'}) in moved
    assert json.dumps(values) in moved and 'href="episodes"' in moved
    assert with_links_moved(page, {link: PurePosixPath(link) for link in (recording, scene)}) == page


def test_a_link_with_an_encoded_segment_is_carried_as_a_static_host_resolves_it_to_the_file():
    link = 'api/episode/3/static/a%2Fb'
    page = json.dumps({DOWNLOAD_LINK: link})

    unmoved = with_links_moved(page, {link: PurePosixPath(link)})
    moved = with_links_moved(page, {link: PurePosixPath('build/bld', link)})

    assert unmoved == json.dumps({DOWNLOAD_LINK: 'api/episode/3/static/a%252Fb'})
    assert moved == json.dumps({DOWNLOAD_LINK: 'build/bld/api/episode/3/static/a%252Fb'})


@contextmanager
def a_static_host(directory: Path) -> Iterator[str]:
    """A local static host over `directory`, which percent-decodes a request path once, as any static host does."""
    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_address[1]}'
    finally:
        server.shutdown()
        thread.join(5)


def test_a_static_host_serves_every_download_at_the_link_the_page_carries(tmp_path):
    dataset = a_dataset(
        tmp_path / 'dataset',
        {keys.TASK: 'Put the banana on the plate', 'a/b': b'slashed', 'a': {'b': b'nested'}, ESCAPED_KEY: 'n' * 2000},
    )
    out = tmp_path / 'out'
    export_all(dataset, out, ep_table_cfg=TABLE, max_resolution=64, assets=False, build_id='bld')
    page = (out / 'episode/0/index.html').read_text()
    carried = re.findall(r'"__download__": "([^"]+)"', page)

    with a_static_host(out) as host:
        served = {link: urlopen(f'{host}/{link}').read() for link in carried}

    assert len(carried) == 3
    assert set(served.values()) == {b'slashed', b'nested', b'n' * 2000}


def test_a_static_value_equal_to_a_link_stays_as_it_is(tmp_path):
    dataset = a_dataset(tmp_path / 'dataset', {keys.TASK: 'Put the banana on the plate', 'twin': 'api/episode_rrd/0'})
    out = tmp_path / 'out'

    export_all(dataset, out, ep_table_cfg=TABLE, max_resolution=64, assets=False, build_id='bld')

    page = (out / 'episode/0/index.html').read_text()
    assert 'appUrl("build/bld/api/episode_rrd/0")' in page
    assert json.dumps({'twin': 'api/episode_rrd/0'})[1:-1] in page


def test_a_path_with_a_parent_segment_or_a_backslash_is_refused_before_a_write(tmp_path):
    out = _Output(tmp_path / 'out')

    for path in ('../index.html', '..\\..\\index.html', '/index.html'):
        with pytest.raises(ValueError, match='outside'):
            out.plan([PurePosixPath(path)])
    assert not (tmp_path / 'out').exists()


def test_a_write_the_plan_does_not_name_is_refused(tmp_path):
    out = _Output(tmp_path / 'out')
    out.plan([PurePosixPath('index.html')])

    with pytest.raises(ValueError, match='plan'):
        out.write(PurePosixPath('episodes/index.html'), b'', 'text/html')
    assert not (tmp_path / 'out').exists()


def test_the_path_limit_is_measured_with_the_working_directory_in_front_of_a_relative_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    page = tmp_path / 'out' / 'index.html'
    monkeypatch.setattr(static_export, '_path_max', lambda directory: static_export._path_length(page))

    with pytest.raises(ValueError, match='path limit'):
        _Output(Path('out')).plan([PurePosixPath('index.html')])
    assert not (tmp_path / 'out').exists()


def test_a_static_value_whose_key_a_browser_rewrites_stops_the_export_before_it_writes(tmp_path):
    dataset = a_dataset(tmp_path / 'dataset', {keys.TASK: 'Put the banana on the plate', 'a': {'..': b'a step'}})

    with pytest.raises(ValueError, match='no link'):
        export_all(dataset, tmp_path / 'out', ep_table_cfg=TABLE, max_resolution=64, assets=False)
    assert not (tmp_path / 'out').exists()


def test_a_static_value_named_with_a_backslash_is_linked_encoded_and_written(tmp_path):
    dataset = a_dataset(tmp_path / 'dataset', {keys.TASK: 'Put the banana on the plate', 'models\\scene': b'a mesh'})
    out = tmp_path / 'out'

    written = paths_of(export_all(dataset, out, ep_table_cfg=TABLE, max_resolution=64, assets=False))

    assert '"api/episode/0/static/models%255Cscene"' in (out / 'episode/0/index.html').read_text()
    assert 'api/episode/0/static/models%5Cscene' in written
    assert (out / 'api/episode/0/static/models%5Cscene').read_bytes() == b'a mesh'


def test_a_dotted_top_level_key_and_a_nested_value_that_spell_alike_are_written_apart(tmp_path):
    dataset = a_dataset(
        tmp_path / 'dataset',
        {keys.TASK: 'Put the banana on the plate', 'scene.mesh': b'top', 'scene': {'mesh': b'nested'}},
    )
    out = tmp_path / 'out'

    written = paths_of(export_all(dataset, out, ep_table_cfg=TABLE, max_resolution=64, assets=False))

    assert {'api/episode/0/static/scene.mesh', 'api/episode/0/static/scene/mesh'} <= written
    assert (out / 'api/episode/0/static/scene.mesh').read_bytes() == b'top'
    assert (out / 'api/episode/0/static/scene/mesh').read_bytes() == b'nested'


def test_a_short_key_and_a_slashed_key_that_share_a_prefix_are_written_apart(tmp_path):
    dataset = a_dataset(tmp_path / 'dataset', {keys.TASK: 'Put the banana on the plate', 'a': b'1', 'a/b': b'2'})
    out = tmp_path / 'out'

    written = paths_of(export_all(dataset, out, ep_table_cfg=TABLE, max_resolution=64, assets=False))

    assert {'api/episode/0/static/a', 'api/episode/0/static/a%2Fb'} <= written
    assert (out / 'api/episode/0/static/a').read_bytes() == b'1'
    assert (out / 'api/episode/0/static/a%2Fb').read_bytes() == b'2'


def test_a_scratch_dir_inside_the_output_is_refused_and_one_holding_the_output_stands(dataset, tmp_path):
    out = tmp_path / 'out'

    for scratch in (out, out / 'scratch'):
        with pytest.raises(ValueError, match='inside'):
            an_export(dataset, out, scratch_dir=scratch)
    assert not out.exists()

    assert an_export(dataset, out, scratch_dir=tmp_path)
    assert set(tmp_path.iterdir()) >= {out, tmp_path / 'dataset'} and len(list(tmp_path.iterdir())) == 2


def test_the_assets_go_with_the_root_base_href_only(dataset, tmp_path):
    with pytest.raises(ValueError, match='assets'):
        an_export(dataset, tmp_path / 'out', base_href='/v/tok/', assets=True)
    assert not (tmp_path / 'out').exists()


def test_a_build_id_outside_the_token_alphabet_is_refused(dataset, tmp_path):
    for value in ('../../shared', 'k"3', 'k3/n9', 'k3 n9'):
        with pytest.raises(ValueError, match='build_id'):
            an_export(dataset, tmp_path / 'out', build_id=value)
    assert validated_build_id('k3n9_-A') == 'k3n9_-A'


def test_an_export_refuses_a_directory_that_holds_something(dataset, tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'episode').mkdir()
    (out / 'episode' / 'stale').write_text('an older export')

    with pytest.raises(ValueError, match='not empty'):
        an_export(dataset, out)
    assert (out / 'episode' / 'stale').read_text() == 'an older export'


def test_an_empty_directory_is_exported_into(dataset, tmp_path):
    out = tmp_path / 'out'
    out.mkdir()

    assert an_export(dataset, out)


def test_a_second_export_into_the_directory_of_a_running_one_is_refused(dataset, tmp_path):
    out = tmp_path / 'out'
    refusals: list[ValueError] = []

    def second():
        try:
            an_export(dataset, out)
        except ValueError as error:
            refusals.append(error)

    with web_app.app_state_restored():  # the first export, holding the state
        thread = threading.Thread(target=second)
        thread.start()
        thread.join(0.2)
        out.mkdir()
        (out / 'index.html').write_text('the first export')
    thread.join()

    assert [str(error).partition(';')[0] for error in refusals] == [f'{out} is not empty']
    assert [path.name for path in out.iterdir()] == ['index.html']
    assert (out / 'index.html').read_text() == 'the first export'


def test_a_download_inside_a_list_is_linked_by_its_index_and_served(dataset, tmp_path):
    out = tmp_path / 'out'
    written = paths_of(an_export(dataset, out))

    assert '"api/episode/0/static/artifacts/0"' in (out / 'episode/0/index.html').read_text()
    assert 'api/episode/0/static/artifacts/0' in written
    assert (out / 'api/episode/0/static/artifacts/0').read_bytes() == b'first blob'
    assert 'api/episode/0/static/artifacts/1' not in written


def test_a_filter_on_a_number_reaches_the_episodes_that_carry_it(dataset, tmp_path):
    out = tmp_path / 'out'
    an_export(dataset, out, group_tables=GROUPS)

    index = json.loads((out / 'api/groups/attempts' / GROUP_INDEX_FILE).read_text())
    second = next(entry for entry in index if entry['params'] == {ATTEMPT: '2'})
    table = json.loads((out / 'api/groups/attempts' / second['file']).read_text())
    outcome = [column['key'] for column in table['columns']].index(OUTCOME)
    assert [row[1][outcome] for row in table['episodes']] == ['Failure']


def test_an_export_leaves_the_app_state_as_it_found_it(dataset, tmp_path):
    before = dict(app_state)
    an_export(dataset, tmp_path / 'out', base_href='/v/tok/', title='A run')

    assert app_state == before


class _Reversed(Dataset):
    def __init__(self, dataset: Dataset):
        self._dataset = dataset

    def __len__(self) -> int:
        return len(self._dataset)

    def _get_episode(self, index: int) -> Episode:
        return cast(Episode, self._dataset[len(self._dataset) - 1 - index])


def test_a_full_dataset_without_a_download_the_shown_dataset_links_is_refused_before_a_write(dataset, tmp_path):
    without_notes = TransformedDataset(dataset, _KeepStatic((keys.TASK, OUTCOME, OBJECT, ATTEMPT, 'artifacts')))

    with pytest.raises(ValueError, match="no download at 'notes'"):
        an_export(dataset, tmp_path / 'out', full_dataset=without_notes)
    assert not (tmp_path / 'out').exists()


class _WithStatic(EpisodeTransform):
    def __init__(self, **static):
        self._static = static

    def __call__(self, episode: Episode) -> Episode:
        return EpisodeContainer({**episode.signals, **episode.static, **self._static}, meta=episode.meta)


@pytest.mark.parametrize('shown_notes', ['n' * 2000, b'n' * 1500], ids=['type', 'size'])
def test_a_full_dataset_whose_download_differs_from_the_shown_one_in_type_or_size_is_refused_before_a_write(
    tmp_path, shown_notes
):
    """The page reports the shown value's type and size beside a link the full value answers."""
    full = a_dataset(tmp_path / 'dataset', {keys.TASK: 'Put it down', 'notes': b'n' * 2000})
    shown_only = TransformedDataset(full, _WithStatic(notes=shown_notes))

    with pytest.raises(ValueError, match="at 'notes'"):
        export_all(shown_only, tmp_path / 'out', ep_table_cfg=TABLE, max_resolution=64, assets=False, full_dataset=full)
    assert not (tmp_path / 'out').exists()


def test_a_full_dataset_whose_download_matches_the_shown_one_in_type_and_size_answers_the_link(tmp_path):
    full = a_dataset(tmp_path / 'dataset', {keys.TASK: 'Put it down', 'notes': 'm' * 2000})
    shown_only = TransformedDataset(full, _WithStatic(notes='n' * 2000))
    out = tmp_path / 'out'

    export_all(shown_only, out, ep_table_cfg=TABLE, max_resolution=64, assets=False, full_dataset=full)

    assert (out / 'api/episode/0/static/notes').read_bytes() == b'm' * 2000


def test_a_hidden_download_of_the_full_dataset_under_a_key_no_link_carries_is_left_alone(tmp_path):
    """The export links the shown dataset's downloads; the full dataset only has to hold those."""
    full = a_dataset(tmp_path / 'dataset', {keys.TASK: 'Put it down', 'notes': 'n' * 2000, '': 'h' * 2000})
    shown_only = TransformedDataset(full, _KeepStatic((keys.TASK, 'notes')))

    files = paths_of(
        export_all(shown_only, tmp_path / 'out', ep_table_cfg=TABLE, max_resolution=64, assets=False, full_dataset=full)
    )

    assert 'api/episode/0/static/notes' in files
    assert not any(path.endswith('/static/') or path.endswith('/static') for path in files)


def test_a_download_whose_key_is_past_a_file_name_s_limit_stops_the_export_before_it_writes(tmp_path):
    long_key = 'k' * (MAX_COMPONENT_BYTES + 1)
    dataset = a_dataset(tmp_path / 'dataset', {keys.TASK: 'Put the banana on the plate', long_key: b'a mesh'})

    with pytest.raises(ValueError, match='no link'):
        export_all(dataset, tmp_path / 'out', ep_table_cfg=TABLE, max_resolution=64, assets=False)
    assert not (tmp_path / 'out').exists()


def _with_filter_keys(count: int) -> tuple[TableConfig, dict[str, GroupTableConfig]]:
    """A group table filtering on `count` keys no episode carries, and an episode table holding them as columns."""
    filter_keys = {f'k{i}': f'K{i}' for i in range(count)}
    table = {**TABLE, **{key: ColumnConfig(label=label) for key, label in filter_keys.items()}}
    group = GroupTableConfig(
        group_keys=OUTCOME,
        group_fn=lambda episodes: {'count': len(episodes)},
        format_table={OUTCOME: ColumnConfig(label='Outcome'), 'count': ColumnConfig(label='Episodes', format='%d')},
        group_filter_keys=filter_keys,
    )
    return table, {'wide': group}


def test_a_group_table_past_the_filter_key_bound_is_refused_before_a_write(dataset, tmp_path):
    table, groups = _with_filter_keys(MAX_FILTER_KEYS_PER_GROUP + 1)

    with pytest.raises(ValueError, match='filter keys'):
        an_export(dataset, tmp_path / 'out', ep_table_cfg=table, group_tables=groups)
    assert not (tmp_path / 'out').exists()


def test_a_group_table_at_the_filter_key_bound_is_written(dataset, tmp_path):
    table, groups = _with_filter_keys(MAX_FILTER_KEYS_PER_GROUP)
    out = tmp_path / 'out'

    an_export(dataset, out, ep_table_cfg=table, group_tables=groups)

    assert json.loads((out / 'api/groups/wide' / GROUP_INDEX_FILE).read_text()) == [
        {'params': {}, 'file': UNFILTERED_FILE}
    ]


def test_a_full_dataset_holding_other_episodes_at_the_shown_indexes_is_refused(dataset, tmp_path):
    with pytest.raises(ValueError, match='uid'):
        an_export(dataset, tmp_path / 'reversed', full_dataset=_Reversed(dataset))
    with pytest.raises(ValueError, match='holds 1 episodes'):
        an_export(
            dataset, tmp_path / 'shorter', full_dataset=FilterDataset(dataset, lambda ep: ep.static[ATTEMPT] == 1)
        )
    assert not (tmp_path / 'reversed').exists() and not (tmp_path / 'shorter').exists()


ESCAPED_KEY = 'notes & é?'


def test_a_download_whose_field_name_a_url_cannot_carry_as_it_is_is_linked_encoded_and_written(tmp_path):
    dataset = a_dataset(tmp_path / 'dataset', {keys.TASK: 'Put the banana on the plate', ESCAPED_KEY: 'n' * 2000})
    out = tmp_path / 'out'

    written = paths_of(export_all(dataset, out, ep_table_cfg=TABLE, max_resolution=64, assets=False, build_id='bld'))

    encoded = 'notes%20%26%20%C3%A9%3F'
    asked = 'notes%2520%2526%2520%25C3%25A9%253F'
    assert f'"build/bld/api/episode/0/static/{asked}"' in (out / 'episode/0/index.html').read_text()
    assert f'build/bld/api/episode/0/static/{encoded}' in written
    assert (out / 'build/bld/api/episode/0/static' / encoded).read_bytes() == b'n' * 2000


def test_a_group_name_that_is_not_one_url_path_segment_is_refused(dataset, tmp_path):
    for name in ('', 'a?b', 'a#b', 'a b', 'a/b', '.', '../..'):
        with pytest.raises(ValueError, match='group name'):
            an_export(dataset, tmp_path / 'out', group_tables={name: GROUPS['outcomes']})
    assert not (tmp_path / 'out').exists()


def test_two_group_names_that_are_one_name_on_a_filesystem_folding_case_are_refused_before_a_write(dataset, tmp_path):
    tables = {'Results': GROUPS['outcomes'], 'results': GROUPS['attempts']}
    with pytest.raises(ValueError, match='folds case'):
        an_export(dataset, tmp_path / 'out', group_tables=tables)
    assert not (tmp_path / 'out').exists()


def test_two_group_names_that_differ_past_their_case_are_both_written(dataset, tmp_path):
    tables = {'results': GROUPS['outcomes'], 'result': GROUPS['attempts']}
    files = paths_of(an_export(dataset, tmp_path / 'out', group_tables=tables))
    assert {'groups/results/index.html', 'groups/result/index.html'} <= files


def test_two_downloads_of_one_episode_that_are_one_file_on_a_filesystem_folding_case_stop_the_export(tmp_path):
    dataset = a_dataset(tmp_path / 'dataset', {'Notes': 'n' * 2000, 'notes': 'm' * 2000})
    with pytest.raises(ValueError, match='folds case'):
        export_all(dataset, tmp_path / 'out', ep_table_cfg=TABLE, max_resolution=64, assets=False)
    assert not (tmp_path / 'out').exists()


def test_a_download_and_the_directory_of_another_that_fold_to_one_name_stop_the_export(tmp_path):
    dataset = a_dataset(tmp_path / 'dataset', {'Scene': {'mesh': 'n' * 2000}, 'scene': 'm' * 2000})
    with pytest.raises(ValueError, match='folds case'):
        export_all(dataset, tmp_path / 'out', ep_table_cfg=TABLE, max_resolution=64, assets=False)
    assert not (tmp_path / 'out').exists()


def test_downloads_of_two_episodes_that_differ_in_case_alone_are_written_apart(tmp_path):
    dataset = a_dataset(tmp_path / 'dataset', {'Notes': 'n' * 2000}, {'notes': 'm' * 2000})
    files = paths_of(export_all(dataset, tmp_path / 'out', ep_table_cfg=TABLE, max_resolution=64, assets=False))
    assert {'api/episode/0/static/Notes', 'api/episode/1/static/notes'} <= files


def test_a_group_named_as_a_windows_device_is_refused_before_a_write(dataset, tmp_path):
    with pytest.raises(ValueError, match='Windows'):
        an_export(dataset, tmp_path / 'out', group_tables={'CON': GROUPS['outcomes']})
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('key', ['CON', 'nul.txt', 'report.'])
def test_a_download_named_as_a_windows_device_or_with_a_trailing_dot_stops_the_export_before_it_writes(tmp_path, key):
    dataset = a_dataset(tmp_path / 'dataset', {key: 'n' * 2000})
    with pytest.raises(ValueError, match='Windows'):
        export_all(dataset, tmp_path / 'out', ep_table_cfg=TABLE, max_resolution=64, assets=False)
    assert not (tmp_path / 'out').exists()


def test_a_download_named_past_a_windows_device_name_is_written(tmp_path):
    dataset = a_dataset(tmp_path / 'dataset', {'console': 'n' * 2000, 'aux2': 'm' * 2000, 'lpt': 'o' * 2000})
    files = paths_of(export_all(dataset, tmp_path / 'out', ep_table_cfg=TABLE, max_resolution=64, assets=False))
    assert {'api/episode/0/static/console', 'api/episode/0/static/aux2', 'api/episode/0/static/lpt'} <= files


def _download_at(total_bytes: int, build_id: str) -> tuple[dict, tuple[str, ...]]:
    """A static dict with one download whose path on disk is `total_bytes` long, and that download's key path."""
    stem = len(str(static_export._large_file_path(download_link(0, ('k',)), build_id))) - 1
    length = total_bytes - stem
    count = -(-(length + 1) // (MAX_COMPONENT_BYTES + 1))
    letters = length - (count - 1)
    sizes = [letters // count + (1 if index < letters % count else 0) for index in range(count)]
    keys = tuple(chr(ord('a') + index) * size for index, size in enumerate(sizes))
    value: object = 'n' * 2000
    for key in reversed(keys):
        value = {key: value}
    return cast(dict, value), keys


def test_a_download_whose_path_on_disk_is_past_a_host_s_key_limit_stops_the_export_before_it_writes(tmp_path):
    build_id = 'b' * MAX_COMPONENT_BYTES
    static, keys = _download_at(static_export.MAX_KEY_BYTES + 1, build_id)
    assert len(str(static_export._large_file_path(download_link(0, keys), build_id))) == static_export.MAX_KEY_BYTES + 1
    dataset = a_dataset(tmp_path / 'dataset', static)

    with pytest.raises(ValueError, match='key limit'):
        export_all(dataset, tmp_path / 'out', ep_table_cfg=TABLE, max_resolution=64, assets=False, build_id=build_id)
    assert not (tmp_path / 'out').exists()


def test_a_path_at_a_host_s_key_limit_is_held_and_one_past_it_is_refused(monkeypatch):
    """The local limit is lifted: on macOS it equals the key limit, so no directory in front leaves room."""
    monkeypatch.setattr(static_export, '_path_max', lambda directory: 1 << 16)
    out = _Output(Path('out'))
    stem = '/'.join(['a' * MAX_COMPONENT_BYTES] * 4) + '/'
    out.plan([PurePosixPath(stem + 'b' * (static_export.MAX_KEY_BYTES - len(stem)))])

    with pytest.raises(ValueError, match='key limit'):
        out.plan([PurePosixPath(stem + 'c' * (static_export.MAX_KEY_BYTES + 1 - len(stem)))])


def test_a_group_table_past_the_filter_set_bound_is_refused_before_the_episode_that_passes_it_is_written(
    dataset, tmp_path, monkeypatch
):
    monkeypatch.setattr(static_export, 'MAX_FILTER_SETS_PER_GROUP', 6)
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='filter sets'):
        an_export(dataset, out, group_tables={'pairs': GROUPS['pairs']}, workers=1)
    assert (out / 'episode/0/index.html').is_file()
    assert not (out / 'episode/1').exists()


def test_a_group_table_at_the_filter_set_bound_is_written(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(static_export, 'MAX_FILTER_SETS_PER_GROUP', 7)
    out = tmp_path / 'out'

    an_export(dataset, out, group_tables={'pairs': GROUPS['pairs']})

    assert len(json.loads((out / 'api/groups/pairs' / GROUP_INDEX_FILE).read_text())) == 7


def test_a_local_path_at_the_filesystem_s_limit_is_refused_before_a_write_and_one_under_it_is_written(
    dataset, tmp_path, monkeypatch
):
    out = tmp_path / 'out'
    probe = paths_of(an_export(dataset, tmp_path / 'probe'))
    longest = max(static_export._path_length(out.joinpath(*PurePosixPath(path).parts)) for path in probe)

    monkeypatch.setattr(static_export, '_path_max', lambda directory: longest)
    with pytest.raises(ValueError, match='path limit'):
        an_export(dataset, out)
    assert not out.exists()

    monkeypatch.setattr(static_export, '_path_max', lambda directory: longest + 1)
    assert paths_of(an_export(dataset, out)) == probe


def test_where_the_platform_reports_no_path_limit_windows_s_holds_and_a_path_is_measured_in_utf_16_units(monkeypatch):
    monkeypatch.setattr(static_export, '_REPORTS_PATH_MAX', False)

    assert static_export._path_max(Path('out')) == static_export._WINDOWS_PATH_MAX
    assert static_export._path_length(Path('\u00e9' * 10)) == 10 and static_export._path_length(Path('\U0001d11e')) == 2


def test_where_the_platform_reports_a_path_limit_a_path_is_measured_in_bytes():
    assert static_export._path_length(Path('\u00e9' * 10)) == len(os.fsencode('\u00e9' * 10))


def test_a_page_or_an_api_file_past_the_filesystem_s_limit_stops_the_export_before_it_writes(tmp_path, monkeypatch):
    """Every path is planned before a write, the large files alone are not: here the recording fits and the
    longest path does not."""
    dataset = a_dataset(tmp_path / 'dataset', {keys.TASK: 'Put it down'})
    out = tmp_path / 'out'
    probe = paths_of(export_all(dataset, tmp_path / 'probe', ep_table_cfg=TABLE, max_resolution=64, assets=False))
    local = {path: static_export._path_length(out.joinpath(*PurePosixPath(path).parts)) for path in probe}
    longest = max(local.values())
    assert local['api/episode_rrd/0'] < longest

    monkeypatch.setattr(static_export, '_path_max', lambda directory: longest)
    with pytest.raises(ValueError, match='path limit'):
        export_all(dataset, out, ep_table_cfg=TABLE, max_resolution=64, assets=False)
    assert not out.exists()


def test_a_base_href_that_leaves_no_room_for_a_key_stops_the_export_before_it_writes(dataset, tmp_path):
    with pytest.raises(ValueError, match='key limit'):
        an_export(dataset, tmp_path / 'out', base_href='/' + 'p' * (static_export.MAX_KEY_BYTES - 10) + '/')
    assert not (tmp_path / 'out').exists()


def test_a_home_page_that_names_no_group_table_is_refused(dataset, tmp_path):
    with pytest.raises(ValueError, match='home_page'):
        an_export(dataset, tmp_path / 'out', group_tables=GROUPS, home_page='nope')
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('viewer_bg.wasm', 'application/wasm'),
        ('episode_0.rrd', 'application/octet-stream'),
        ('app.js', 'text/javascript'),
        ('styles.css', 'text/css'),
    ],
)
def test_an_asset_is_served_under_the_type_a_browser_needs(name, expected):
    assert asset_content_type(Path(name)) == expected


def test_a_build_id_past_a_file_name_s_limit_is_refused_and_one_within_it_stands():
    assert validated_build_id('b' * MAX_COMPONENT_BYTES) == 'b' * MAX_COMPONENT_BYTES
    with pytest.raises(ValueError, match='build_id'):
        validated_build_id('b' * (MAX_COMPONENT_BYTES + 1))
