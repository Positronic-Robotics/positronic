import json
import threading
import uuid
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from av.error import FFmpegError
from eval_vocabulary.episode import LEGACY_FRAMES_TIME_COLUMN, LEGACY_TIME_COLUMN, TIMESTAMP_COLUMN_PREFIX

from pimm.time import RECEIVED_WALL
from positronic import keys
from positronic.dataset import Episode, image16
from positronic.dataset.episode import META_WRITER_VIDEO_ENCODER
from positronic.dataset.image16 import PNG16, VALUE_ENCODING_KEY, Image16Signal, Image16SignalWriter
from positronic.dataset.local_dataset import UNFINISHED_MARKER, DiskEpisode, DiskEpisodeWriter, _cached_env_writer_info
from positronic.dataset.tests.test_video import FakeEncoder, assert_frames_equal, create_frame
from positronic.dataset.tests.utils import NEEDS_FILE_LEASES, file_that_stands_still, hold_parquet_writes
from positronic.dataset.time import Time
from positronic.dataset.transforms.episode import Derive, FromValue, Get, Group, Identity
from positronic.dataset.vector import (
    DEFAULT_CHUNK_SIZE,
    RECORDED_TIME,
    SIGNAL_VERSION,
    SIGNAL_VERSION_KEY,
    VALUE_COLUMN,
)
from positronic.dataset.video import DEFAULT_VIDEO_ENCODER, FrameSize, LibavEncoder
from positronic.drivers.recording import HARNESS_WORLD
from positronic.utils.tests.test_git import WHEEL_COMMIT, git_repo, install_as, vcs_wheel


def test_episode_writer_and_reader_basic(tmp_path):
    ep_dir = tmp_path / 'ep1'
    with DiskEpisodeWriter(ep_dir) as w:
        w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
        w.append('a', 2, Time(**{RECORDED_TIME: 2000}))
        w.append('b', 10, Time(**{RECORDED_TIME: 1500}))
        w.append('b', 20, Time(**{RECORDED_TIME: 2500}))

    # Files written
    assert (ep_dir / 'a.parquet').exists()
    assert (ep_dir / 'b.parquet').exists()

    ep = DiskEpisode(ep_dir)
    # Keys present
    assert set(ep.keys()) == {'a', 'b'}

    # Access signals and basic data
    a = ep['a']
    b = ep['b']
    assert len(a) == 2
    assert len(b) == 2
    assert a[0] == (1, Time(**{RECORDED_TIME: 1000}))
    assert b[1] == (20, Time(**{RECORDED_TIME: 2500}))


def test_episode_bounds(tmp_path):
    ep_dir = tmp_path / 'ep2'
    with DiskEpisodeWriter(ep_dir) as w:
        # a: starts 1000, last 2000
        w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
        w.append('a', 2, Time(**{RECORDED_TIME: 2000}))
        # b: starts 1500, last 2500
        w.append('b', 10, Time(**{RECORDED_TIME: 1500}))
        w.append('b', 20, Time(**{RECORDED_TIME: 2500}))

    ep = DiskEpisode(ep_dir)
    assert ep.bounds(RECORDED_TIME).start == 1500
    assert ep.bounds(RECORDED_TIME).finish == 2500


def write_empty_scalar_file(ep_dir, name):
    """A signal file with its columns and no rows, as a tool writes when it removes the last mark."""
    table = pa.table({LEGACY_TIME_COLUMN: pa.array([], pa.int64()), VALUE_COLUMN: pa.array([], pa.string())})
    pq.write_table(table, ep_dir / f'{name}.parquet')


def test_a_signal_with_no_rows_does_not_bound_the_episode(tmp_path):
    ep_dir = tmp_path / 'ep'
    with DiskEpisodeWriter(ep_dir) as w:
        w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
        w.append('a', 2, Time(**{RECORDED_TIME: 2000}))
        write_empty_scalar_file(ep_dir, 'marks')

    ep = DiskEpisode(ep_dir)
    assert len(ep.signals['marks']) == 0
    assert ep.bounds(RECORDED_TIME) == (1000, 2000)


def test_an_episode_whose_only_signal_has_no_rows_has_no_bounds(tmp_path):
    ep_dir = tmp_path / 'ep'
    with DiskEpisodeWriter(ep_dir):
        write_empty_scalar_file(ep_dir, 'marks')

    with pytest.raises(ValueError, match='no signals'):
        DiskEpisode(ep_dir).bounds(RECORDED_TIME)


def test_episode_getitem_returns_signal(tmp_path):
    ep_dir = tmp_path / 'ep3'
    with DiskEpisodeWriter(ep_dir) as w:
        w.append('x', np.array([1, 2]), Time(**{RECORDED_TIME: 1000}))
        w.append('x', np.array([3, 4]), Time(**{RECORDED_TIME: 2000}))

    ep = DiskEpisode(ep_dir)
    x = ep['x']
    assert len(x) == 2
    v0, t0 = x[0]
    v1, t1 = x[1]
    assert t0 == Time(**{RECORDED_TIME: 1000}) and t1 == Time(**{RECORDED_TIME: 2000})
    # vector contents preserved
    assert list(v0) == [1, 2]
    assert list(v1) == [3, 4]


def test_joint_targets_and_grips_of_two_float_types_record_in_the_type_of_the_first(tmp_path):
    ep_dir = tmp_path / 'ep_mixed_floats'
    with DiskEpisodeWriter(ep_dir) as w:
        for i, (dtype, grip) in enumerate([(np.float32, np.float32(0.5)), (np.float64, 0.5)] * 2):
            w.append(keys.TARGET_JOINTS, np.full(7, 0.25, dtype=dtype), Time(**{RECORDED_TIME: 1000 * (i + 1)}))
            w.append(keys.TARGET_GRIP, grip, Time(**{RECORDED_TIME: 1000 * (i + 1)}))

    ep = DiskEpisode(ep_dir)
    joints = [value for value, _ in ep[keys.TARGET_JOINTS]]
    assert [value.dtype for value in joints] == [np.float32] * 4
    np.testing.assert_array_equal(np.stack(joints), np.full((4, 7), 0.25, dtype=np.float32))
    assert [value for value, _ in ep[keys.TARGET_GRIP]] == [0.5] * 4


def test_episode_static_items_json(tmp_path):
    ep_dir = tmp_path / 'ep_static'
    with DiskEpisodeWriter(ep_dir) as w:
        # write static metadata (single file static.json)
        w.set_static('task', 'pick_place')
        w.set_static('version', 1)
        w.set_static('params', {'speed': 0.5})
        w.set_static('tags', ['demo', 'test'])
        # also write a dynamic signal
        w.append('a', 42, Time(**{RECORDED_TIME: 1000}))
        w.append('a', 43, Time(**{RECORDED_TIME: 2000}))

    # Files written
    assert (ep_dir / 'static.json').exists()
    assert (ep_dir / 'a.parquet').exists()

    ep = DiskEpisode(ep_dir)
    # keys include both static and dynamic names
    assert set(ep.keys()) == {'task', 'version', 'params', 'tags', 'a'}

    # static access returns the value directly
    assert ep['task'] == 'pick_place'
    assert ep['version'] == 1
    assert ep['params'] == {'speed': 0.5}
    assert ep['tags'] == ['demo', 'test']

    # dynamic access still returns a Signal
    a = ep['a']
    assert len(a) == 2
    assert a[0] == (42, Time(**{RECORDED_TIME: 1000}))


def test_episode_meta_written_and_exposed(tmp_path):
    ep_dir = tmp_path / 'ep_meta'
    with DiskEpisodeWriter(ep_dir) as w:
        # also write a dynamic signal and static
        w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
        w.set_static('user_key', 'value')

    # Files present
    assert (ep_dir / 'static.json').exists()
    assert (ep_dir / 'meta.json').exists()

    ep = DiskEpisode(ep_dir)
    m = ep.meta
    assert isinstance(m, dict)
    assert 'schema_version' in m and m['schema_version'] == 1
    assert 'created_ts_ns' in m and isinstance(m['created_ts_ns'], int)
    assert 'writer' in m and isinstance(m['writer'], dict)
    assert m['writer'].get('name') == 'positronic.dataset.local_dataset.DiskEpisodeWriter'
    assert m['writer'][META_WRITER_VIDEO_ENCODER] == repr(DEFAULT_VIDEO_ENCODER)
    expected_path = str(ep_dir.expanduser().absolute())
    assert m.get('path') == expected_path
    assert 'size_mb' in m and isinstance(m['size_mb'], float)
    assert m['size_mb'] > 0
    formatted_size = f'{m["size_mb"]:.2f}'
    assert isinstance(formatted_size, str)
    assert formatted_size.replace('.', '', 1).isdigit()
    # git info present when positronic is installed from a checkout or a VCS wheel
    if 'git' in m['writer']:
        git = m['writer']['git']
        assert isinstance(git, dict)
        assert {'commit', 'dirty'}.issubset(git.keys())


def test_each_episode_records_its_own_video_encoder(tmp_path):
    encoders = [LibavEncoder(), LibavEncoder(options=(('preset', 'ultrafast'),))]
    writers = [DiskEpisodeWriter(tmp_path / str(i), video_encoder=e) for i, e in enumerate(encoders)]
    for w in writers:
        with w:
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))

    recorded = [DiskEpisode(w.path).meta['writer'][META_WRITER_VIDEO_ENCODER] for w in writers]
    assert recorded == [repr(e) for e in encoders]


def test_episode_written_by_an_installed_wheel_records_that_wheel_revision(tmp_path, monkeypatch):
    cwd_head = git_repo(tmp_path / 'cwd')
    monkeypatch.chdir(tmp_path / 'cwd')
    install_as(monkeypatch, vcs_wheel())
    _cached_env_writer_info.cache_clear()
    try:
        with DiskEpisodeWriter(tmp_path / 'ep') as w:
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
    finally:
        _cached_env_writer_info.cache_clear()

    git = DiskEpisode(tmp_path / 'ep').meta['writer']['git']
    assert git['commit'] == WHEEL_COMMIT
    assert git['commit'] != cwd_head
    assert git['dirty'] is False


def test_episode_writer_marks_unfinished_and_clears_on_close(tmp_path):
    ep_dir = tmp_path / 'ep_unfinished'
    with DiskEpisodeWriter(ep_dir) as w:
        marker = ep_dir / UNFINISHED_MARKER
        assert marker.exists()
        w.set_static('id', 1)

    assert not (ep_dir / UNFINISHED_MARKER).exists()


def test_an_episode_finishes_only_after_the_chunk_written_at_the_chunk_boundary(tmp_path, monkeypatch):
    started, release = hold_parquet_writes(monkeypatch)
    ep_dir = tmp_path / 'ep'
    writer = DiskEpisodeWriter(ep_dir)
    for i in range(DEFAULT_CHUNK_SIZE):
        writer.append('q', np.array([i, -i], dtype=np.float32), Time(**{RECORDED_TIME: i + 1}))
    assert started.wait(timeout=5)

    closer = threading.Thread(target=writer.__exit__, args=(None, None, None))
    closer.start()
    closer.join(timeout=0.2)
    assert closer.is_alive()
    assert (ep_dir / UNFINISHED_MARKER).exists()
    release.set()
    closer.join(timeout=5)
    assert not closer.is_alive()
    assert not (ep_dir / UNFINISHED_MARKER).exists()
    q = DiskEpisode(ep_dir)['q']
    assert len(q) == DEFAULT_CHUNK_SIZE
    np.testing.assert_array_equal(q[-1][0], [DEFAULT_CHUNK_SIZE - 1, 1 - DEFAULT_CHUNK_SIZE])


@pytest.fixture
def threads_before() -> set[threading.Thread]:
    return set(threading.enumerate())


def _disk_full(*args, **kwargs) -> None:
    raise OSError('disk full')


def _append_rows(writer: DiskEpisodeWriter, rows: int = DEFAULT_CHUNK_SIZE) -> None:
    for i in range(rows):
        writer.append('q', i, Time(**{RECORDED_TIME: i + 1}))


def test_a_closed_episode_ends_its_chunk_thread(tmp_path, threads_before):
    with DiskEpisodeWriter(tmp_path / 'ep') as writer:
        _append_rows(writer)

    assert set(threading.enumerate()) <= threads_before
    assert len(DiskEpisode(tmp_path / 'ep')['q']) == DEFAULT_CHUNK_SIZE


def test_an_aborted_episode_ends_its_chunk_thread(tmp_path, threads_before):
    writer = DiskEpisodeWriter(tmp_path / 'ep')
    _append_rows(writer)
    writer.abort()

    assert set(threading.enumerate()) <= threads_before
    assert not (tmp_path / 'ep').exists()


def test_an_episode_whose_abort_failed_ends_its_chunk_thread_and_can_be_aborted_again(
    tmp_path, monkeypatch, threads_before
):
    writer = DiskEpisodeWriter(tmp_path / 'ep')
    _append_rows(writer)
    with monkeypatch.context() as patch:
        patch.setattr(pq.ParquetWriter, 'close', _disk_full)
        with pytest.raises(OSError, match='disk full'):
            writer.abort()

    assert set(threading.enumerate()) <= threads_before
    writer.abort()
    assert not (tmp_path / 'ep').exists()


def test_an_episode_whose_close_failed_ends_its_chunk_thread_and_can_be_aborted(tmp_path, monkeypatch, threads_before):
    monkeypatch.setattr(pq.ParquetWriter, 'write_table', _disk_full)
    writer = DiskEpisodeWriter(tmp_path / 'ep')
    _append_rows(writer)
    with pytest.raises(OSError, match='disk full'):
        writer.__exit__(None, None, None)

    assert set(threading.enumerate()) <= threads_before
    writer.abort()
    assert not (tmp_path / 'ep').exists()


def test_a_failed_chunk_write_raises_on_append_and_the_episode_is_removed(tmp_path, monkeypatch, threads_before):
    monkeypatch.setattr(pq.ParquetWriter, 'write_table', _disk_full)
    with pytest.raises(OSError, match='disk full'), DiskEpisodeWriter(tmp_path / 'ep') as writer:
        _append_rows(writer, rows=2 * DEFAULT_CHUNK_SIZE)

    assert set(threading.enumerate()) <= threads_before
    assert not (tmp_path / 'ep').exists()


def test_an_exception_in_the_caller_reaches_it_when_the_abort_fails(tmp_path, monkeypatch, threads_before):
    with monkeypatch.context() as patch:
        patch.setattr(pq.ParquetWriter, 'close', _disk_full)
        with pytest.raises(ValueError, match='caller'), DiskEpisodeWriter(tmp_path / 'ep') as writer:
            _append_rows(writer)
            raise ValueError('caller')

    assert set(threading.enumerate()) <= threads_before
    assert (tmp_path / 'ep' / UNFINISHED_MARKER).exists()


def test_episode_reader_rejects_unfinished(tmp_path):
    ep_dir = tmp_path / 'ep_incomplete'
    ep_dir.mkdir()
    (ep_dir / UNFINISHED_MARKER).write_text('unfinished', encoding='utf-8')
    with pytest.raises(ValueError, match='unfinished episode'):
        DiskEpisode(ep_dir)


def test_episode_static_numpy_arrays_rejected(tmp_path):
    ep_dir = tmp_path / 'ep_static_np'
    with DiskEpisodeWriter(ep_dir) as w:
        arr_i32 = np.array([[1, 2], [3, 4]], dtype=np.int32)
        arr_f32 = np.array([1.5, 2.5, 3.5], dtype=np.float32)
        nested = {'cam': {'K': arr_f32.reshape(3, 1), 'shape': [480, 640]}, 'list': [arr_i32]}
        with np.testing.assert_raises_regex(ValueError, 'JSON-serializable'):
            w.set_static('arr_i32', arr_i32)
        with np.testing.assert_raises_regex(ValueError, 'JSON-serializable'):
            w.set_static('arr_f32', arr_f32)
        with np.testing.assert_raises_regex(ValueError, 'JSON-serializable'):
            w.set_static('nested', nested)


def test_episode_static_accepts_valid_json_structures(tmp_path):
    ep_dir = tmp_path / 'ep_static_json_ok'
    payload = {
        'task': 'stack',
        'ok': True,
        'version': 2,
        'params': {'k': 1, 'names': ['a', 'b'], 'thresholds': [0.1, 0.2]},
        'nested': [{'v': 1}, {'v': 2, 'flag': False}],
    }
    with DiskEpisodeWriter(ep_dir) as w:
        for k, v in payload.items():
            w.set_static(k, v)

    ep = DiskEpisode(ep_dir)
    for k, v in payload.items():
        assert ep[k] == v


def test_episode_static_rejects_non_string_keys(tmp_path):
    ep_dir = tmp_path / 'ep_static_bad_key'
    with DiskEpisodeWriter(ep_dir) as w:
        with np.testing.assert_raises_regex(ValueError, 'JSON-serializable'):
            w.set_static('bad', {1: 'a'})


def test_episode_static_accepts_tuple_but_rejects_set(tmp_path):
    ep_dir = tmp_path / 'ep_static_bad_types'
    with DiskEpisodeWriter(ep_dir) as w:
        w.set_static('coords', (1, 2))
        with np.testing.assert_raises_regex(ValueError, 'JSON-serializable'):
            w.set_static('labels', {'a', 'b'})

    ep = DiskEpisode(ep_dir)
    assert ep['coords'] == [1, 2]


def test_episode_static_round_trips_none(tmp_path):
    ep_dir = tmp_path / 'ep_static_none'
    payload = {
        'maybe': None,
        'server': {'base_frame_prefix': None, 'serve_mode': 'chunked'},
        'mixed': [None, 1, 'a', {'k': None}],
    }
    with DiskEpisodeWriter(ep_dir) as w:
        for k, v in payload.items():
            w.set_static(k, v)

    static = DiskEpisode(ep_dir).static
    assert static == payload
    assert static['maybe'] is None
    assert static['server']['base_frame_prefix'] is None
    assert static['mixed'][0] is None


def test_episode_writer_abort_cleans_up_and_blocks_further_use(tmp_path):
    ep_dir = tmp_path / 'ep_abort'
    with DiskEpisodeWriter(ep_dir) as w:
        # Append some data to create resources
        w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
        w.set_static('k', 1)
        assert ep_dir.exists()

        # Abort should remove the directory and prevent further actions
        w.abort()
        assert not ep_dir.exists()

        with pytest.raises(RuntimeError):
            w.append('a', 2, Time(**{RECORDED_TIME: 2000}))
        with pytest.raises(RuntimeError):
            w.set_static('z', 2)


def test_episode_writer_context_aborts_on_exception(tmp_path):
    ep_dir = tmp_path / 'ep_context_abort'
    with pytest.raises(RuntimeError, match='boom'):
        with DiskEpisodeWriter(ep_dir) as w:
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
            raise RuntimeError('boom')
    assert not ep_dir.exists()


def test_episode_writer_set_static_twice_raises(tmp_path):
    ep_dir = tmp_path / 'ep_static_dup'
    with DiskEpisodeWriter(ep_dir) as w:
        w.set_static('info', {'ok': True})
        with np.testing.assert_raises_regex(ValueError, 'already set'):
            w.set_static('info', {'ok': False})


def test_episode_writer_prevents_signal_name_conflicting_with_static(tmp_path):
    ep_dir = tmp_path / 'ep_conflict_static_then_signal'
    with DiskEpisodeWriter(ep_dir) as w:
        # Set a static item first
        w.set_static('conflict_key', {'foo': 1})
        # Appending a signal with the same name should raise
        with np.testing.assert_raises_regex(ValueError, "Static item 'conflict_key' already set"):
            w.append('conflict_key', 123, Time(**{RECORDED_TIME: 1000}))


def test_episode_writer_prevents_static_name_conflicting_with_signal(tmp_path):
    ep_dir = tmp_path / 'ep_conflict_signal_then_static'
    with DiskEpisodeWriter(ep_dir) as w:
        # Write a signal first
        w.append('conflict_key', 1, Time(**{RECORDED_TIME: 1000}))
        # Setting a static item with the same name should raise
        with np.testing.assert_raises_regex(ValueError, "Signal 'conflict_key' already exists"):
            w.set_static('conflict_key', {'foo': 2})


class TestEpisodeVideoIntegration:
    def test_episode_writer_routes_images_to_video(self, tmp_path):
        ep_dir = tmp_path / 'ep_video'
        with DiskEpisodeWriter(ep_dir) as w:
            # Append a few frames under the same signal name
            frames = [create_frame(30), create_frame(120), create_frame(200)]
            ts = [1000, 2000, 4000]
            for f, t in zip(frames, ts, strict=False):
                w.append('cam', f, Time(**{RECORDED_TIME: t}))

        # Files created for a video signal
        assert (ep_dir / 'cam.mp4').exists()
        assert (ep_dir / 'cam.frames.parquet').exists()

        # Reader exposes the signal under the same key
        ep = DiskEpisode(ep_dir)
        cam = ep['cam']
        assert len(cam) == 3

        # Retrieve frames back and compare approximately (accounting for compression)
        for i in range(3):
            frame, t = cam[i]
            assert t == Time(**{RECORDED_TIME: ts[i]})
            assert_frames_equal(frame, frames[i], tolerance=25)

    def test_episode_mixed_vector_and_video(self, tmp_path):
        ep_dir = tmp_path / 'ep_mixed'
        with DiskEpisodeWriter(ep_dir) as w:
            # Vector signal
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
            w.append('a', 2, Time(**{RECORDED_TIME: 2000}))
            # Video signal
            w.append('cam', create_frame(10), Time(**{RECORDED_TIME: 1500}))
            w.append('cam', create_frame(20), Time(**{RECORDED_TIME: 2500}))

        ep = DiskEpisode(ep_dir)
        # Keys include both signals
        assert set(ep.keys()) == {'a', 'cam'}

        # Time snapshot merges both; dynamic values only
        snap = ep.time[Time(**{RECORDED_TIME: 2000})]
        assert snap['a'] == 2
        cam_frame = snap['cam']
        assert_frames_equal(cam_frame, create_frame(10), tolerance=25)

    def test_an_encoder_opened_for_a_frame_size_takes_the_frames_of_that_size(self, tmp_path):
        encoder = FakeEncoder()
        sizes = {'cam': FrameSize(6, 8)}
        with DiskEpisodeWriter(tmp_path / 'ep', video_encoder=encoder, video_frame_sizes=sizes) as w:
            assert encoder.opened == [(8, 6, 100, 30)]
            for i in range(3):
                w.append('cam', create_frame(i, (6, 8, 3)), Time(**{RECORDED_TIME: 1000 * (i + 1)}))

        assert encoder.opened == [(8, 6, 100, 30)]
        assert encoder.sessions[0].writes == [(0, 0), (1, 1), (2, 2)]
        assert encoder.sessions[0].ended == 'finish'
        assert w.video_frame_sizes == sizes

    @pytest.mark.parametrize('first', [create_frame(0, (4, 4, 3)), 7], ids=['another size', 'not a frame'])
    def test_a_first_value_that_does_not_fit_the_open_encoder_closes_it(self, tmp_path, first):
        encoder = FakeEncoder()
        with DiskEpisodeWriter(tmp_path / 'ep', video_encoder=encoder, video_frame_sizes={'cam': FrameSize(6, 8)}) as w:
            w.append('cam', first, Time(**{RECORDED_TIME: 1000}))

        assert encoder.sessions[0].ended == 'abort'
        if isinstance(first, np.ndarray):
            assert encoder.opened == [(8, 6, 100, 30), (4, 4, 100, 30)]
            assert w.video_frame_sizes == {'cam': FrameSize(4, 4)}
        else:
            assert DiskEpisode(w.path)['cam'][0] == (7, Time(**{RECORDED_TIME: 1000}))

    @pytest.mark.parametrize('end', ['close', 'abort'])
    def test_an_encoder_opened_for_a_signal_that_gets_no_frame_leaves_no_file(self, tmp_path, end):
        encoder = FakeEncoder()
        path = tmp_path / 'ep'
        with DiskEpisodeWriter(path, video_encoder=encoder, video_frame_sizes={'cam': FrameSize(6, 8)}) as w:
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
            if end == 'abort':
                w.abort()

        assert encoder.sessions[0].ended == 'abort'
        if end == 'close':
            assert set(DiskEpisode(path).signals) == {'a'}
            assert not list(path.glob('cam.*'))

    def test_an_encoder_that_fails_to_open_leaves_no_episode(self, tmp_path):
        encoder = LibavEncoder(options=(('preset', 'no-such-preset'),))
        with pytest.raises(FFmpegError):
            DiskEpisodeWriter(tmp_path / 'ep', video_encoder=encoder, video_frame_sizes={'cam': FrameSize(64, 64)})
        assert not (tmp_path / 'ep').exists()


class TestEpisodeImage16Integration:
    def test_episode_writer_routes_a_uint16_image_to_a_png_signal_and_reads_it_back_unchanged(self, tmp_path):
        ep_dir = tmp_path / 'ep'
        images = [np.arange(12, dtype=np.uint16).reshape(3, 4) * 5957 + i for i in range(3)]
        with DiskEpisodeWriter(ep_dir) as w:
            for i, image in enumerate(images):
                w.append('depth', image, Time(**{RECORDED_TIME: 1000 * (i + 1)}))

        assert pq.read_schema(ep_dir / 'depth.parquet').metadata[VALUE_ENCODING_KEY] == PNG16
        signal = DiskEpisode(ep_dir)['depth']
        assert isinstance(signal, Image16Signal)
        assert signal.meta.dtype == np.uint16 and signal.meta.shape == (3, 4)
        for i, (value, time) in enumerate(signal):
            np.testing.assert_array_equal(value, images[i])
            assert time == Time(**{RECORDED_TIME: 1000 * (i + 1)})

    def test_a_png_signal_writes_a_row_group_for_each_chunk_and_reads_every_image(self, tmp_path):
        path = tmp_path / 'depth.parquet'
        with Image16SignalWriter(path, chunk_size=2) as w:
            for i in range(5):
                w.append(np.full((2, 3), i, np.uint16), Time(**{RECORDED_TIME: i}))

        assert pq.ParquetFile(path).metadata.num_row_groups == 3
        signal = Image16Signal(path)
        assert [int(value[0, 0]) for value in signal.values()] == [0, 1, 2, 3, 4]
        np.testing.assert_array_equal(signal.time[Time(**{RECORDED_TIME: 3})][0], np.full((2, 3), 3, np.uint16))

    def test_a_png_signal_takes_timestamps_that_list_the_timelines_in_another_order(self, tmp_path):
        path = tmp_path / 'depth.parquet'
        with Image16SignalWriter(path, chunk_size=1) as w:
            w.append(np.full((2, 3), 1, np.uint16), Time(world=1, wall=10))
            w.append(np.full((2, 3), 2, np.uint16), Time(wall=20, world=2))

        signal = Image16Signal(path)
        assert [int(value[0, 0]) for value in signal.values()] == [1, 2]
        assert [time for _, time in signal] == [Time(world=1, wall=10), Time(world=2, wall=20)]

    def test_each_image_encodes_off_the_caller_thread_and_the_caller_can_reuse_its_buffer(self, tmp_path, monkeypatch):
        threads = []
        encode = image16.cv2.imencode

        def record_thread(*args):
            threads.append(threading.current_thread())
            return encode(*args)

        monkeypatch.setattr(image16.cv2, 'imencode', record_thread)
        buffer = np.zeros((2, 3), np.uint16)
        with DiskEpisodeWriter(tmp_path / 'ep') as w:
            for i in range(3):
                buffer[:] = i
                w.append('depth', buffer, Time(**{RECORDED_TIME: i}))

        assert len(threads) == 3
        assert threading.current_thread() not in threads
        assert [int(value[0, 0]) for value in DiskEpisode(tmp_path / 'ep')['depth'].values()] == [0, 1, 2]

    @NEEDS_FILE_LEASES
    def test_append_returns_while_the_png_file_stands_still_and_every_image_is_kept(self, tmp_path: Path):
        path = tmp_path / 'depth.parquet'
        with Image16SignalWriter(path, chunk_size=2) as w:
            with file_that_stands_still(path):
                for i in range(60):
                    w.append(np.full((2, 3), i, np.uint16), Time(**{RECORDED_TIME: 1000 * i}))
                assert path.stat().st_size == 0

        signal = Image16Signal(path)
        assert [(int(value[0, 0]), time[RECORDED_TIME]) for value, time in signal] == [(i, 1000 * i) for i in range(60)]

    def test_a_failed_write_of_the_png_file_surfaces_and_the_writer_can_abort(self, tmp_path: Path):
        w = Image16SignalWriter(tmp_path / 'absent' / 'depth.parquet', chunk_size=2)
        with pytest.raises(RuntimeError, match='Writing .*depth.parquet failed') as raised:
            for i in range(1000):
                w.append(np.zeros((2, 3), np.uint16), Time(**{RECORDED_TIME: i}))
        assert isinstance(raised.value.__cause__, FileNotFoundError)
        w.abort()

    def test_an_image_of_another_shape_is_refused(self, tmp_path):
        with DiskEpisodeWriter(tmp_path / 'ep') as w:
            w.append('depth', np.zeros((2, 3), np.uint16), Time(**{RECORDED_TIME: 1}))
            with pytest.raises(ValueError, match="doesn't match expected"):
                w.append('depth', np.zeros((3, 2), np.uint16), Time(**{RECORDED_TIME: 2}))

        assert len(DiskEpisode(tmp_path / 'ep')['depth']) == 1

    def test_a_failed_encode_raises_when_the_episode_closes(self, tmp_path, monkeypatch):
        monkeypatch.setattr(image16.cv2, 'imencode', lambda *_: (False, None))
        with pytest.raises(RuntimeError, match='Writing .*depth.parquet failed'):
            with DiskEpisodeWriter(tmp_path / 'ep') as w:
                w.append('depth', np.zeros((2, 3), np.uint16), Time(**{RECORDED_TIME: 1}))

    @pytest.mark.timeout(10)
    def test_a_failed_final_write_raises_when_the_episode_closes(self, tmp_path, monkeypatch):
        def full_disk(*_, **__):
            raise OSError(28, 'No space left on device')

        monkeypatch.setattr(image16.pq, 'ParquetWriter', full_disk)
        with pytest.raises(RuntimeError, match='Writing .*depth.parquet failed') as raised:
            with DiskEpisodeWriter(tmp_path / 'ep') as w:
                w.append('depth', np.zeros((2, 3), np.uint16), Time(**{RECORDED_TIME: 1}))

        assert isinstance(raised.value.__cause__, OSError)

    @pytest.mark.parametrize('cell', [None, b'not a png'], ids=['null', 'not_a_png'])
    def test_a_cell_that_holds_no_png_raises_when_its_image_is_read(self, tmp_path, cell):
        path = tmp_path / 'depth.parquet'
        with Image16SignalWriter(path) as w:
            w.append(np.zeros((2, 3), np.uint16), Time(**{RECORDED_TIME: 1}))
        table = pq.read_table(path)
        index = table.schema.get_field_index(VALUE_COLUMN)
        pq.write_table(table.set_column(index, VALUE_COLUMN, pa.array([cell], pa.binary())), path)

        with pytest.raises(ValueError, match='holds no 16-bit PNG'):
            Image16Signal(path).values()[0]

    def test_an_aborted_episode_leaves_no_png_signal(self, tmp_path):
        w = DiskEpisodeWriter(tmp_path / 'ep')
        w.append('depth', np.zeros((2, 3), np.uint16), Time(**{RECORDED_TIME: 1}))
        w.abort()

        assert not (tmp_path / 'ep').exists()


class TestCoreEpisodeTime:
    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        ep_dir = tmp_path / 'ep_time_fixture'
        with DiskEpisodeWriter(ep_dir) as w:
            # Static items
            w.set_static('task', 'stack')
            w.set_static('version', 2)
            w.set_static('params', {'k': 1})
            # Dynamic signals
            # a: 1000->1, 2000->2, 3000->3
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
            w.append('a', 2, Time(**{RECORDED_TIME: 2000}))
            w.append('a', 3, Time(**{RECORDED_TIME: 3000}))
            # b: 1500->5, 2500->7, 3500->9
            w.append('b', 5, Time(**{RECORDED_TIME: 1500}))
            w.append('b', 7, Time(**{RECORDED_TIME: 2500}))
            w.append('b', 9, Time(**{RECORDED_TIME: 3500}))
        self.ep = DiskEpisode(ep_dir)

    def test_int_includes_static(self):
        snap = self.ep.time[Time(**{RECORDED_TIME: 2000})]
        expected = {'task': 'stack', 'version': 2, 'params': {'k': 1}, 'a': 2, 'b': 5}
        assert snap == expected

    def test_array_preserves_static_and_samples(self):
        ts = [1500, 2500, 3000]
        sub = self.ep.time[[Time(**{RECORDED_TIME: t}) for t in ts]]
        expected = {'task': 'stack', 'version': 2, 'params': {'k': 1}, 'a': [1, 2, 3], 'b': [5, 7, 7]}
        sub_norm = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in sub.items()}
        assert sub_norm == expected

    def test_no_step_slice_raises_keyerror(self):
        with pytest.raises(KeyError):
            _ = self.ep.time[Time(**{RECORDED_TIME: 1500}) : Time(**{RECORDED_TIME: 3000})]

    def test_stepped_slice_without_end_defaults_to_episode_last_ts(self):
        start = self.ep.bounds(RECORDED_TIME).start
        step = 500
        sub = self.ep.time[Time(**{RECORDED_TIME: start}) :: Time(**{RECORDED_TIME: step})]
        a_vals = sub['a']
        b_vals = sub['b']
        expected_len = len(np.arange(start, self.ep.bounds(RECORDED_TIME).finish + 1, step))
        assert len(a_vals) == len(b_vals) == expected_len


def test_disk_episode_implements_abc(tmp_path):
    ep_dir = tmp_path / 'ep_abc'
    with DiskEpisodeWriter(ep_dir) as w:
        w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
        w.append('a', 2, Time(**{RECORDED_TIME: 2000}))
        w.set_static('task', 'stack')

    ep = DiskEpisode(ep_dir)

    assert isinstance(ep, Episode)

    view = ep.time[Time(**{RECORDED_TIME: 1000}) : Time(**{RECORDED_TIME: 3000}) : Time(**{RECORDED_TIME: 1000})]
    assert isinstance(view, dict)


def test_episode_writer_with_extra_timelines(tmp_path):
    """Test that EpisodeWriter passes extra timelines to signal writers."""

    ep_dir = tmp_path / 'ep_extra_timelines'
    with DiskEpisodeWriter(ep_dir) as w:
        w.append('state', np.array([1.0, 2.0]), Time(**{RECORDED_TIME: 1000}, producer=900, consumer=1100))
        w.append('state', np.array([3.0, 4.0]), Time(**{RECORDED_TIME: 2000}, producer=1900, consumer=2100))
        w.append('image', create_frame(50), Time(**{RECORDED_TIME: 1500}, producer=1400, consumer=1600))
        w.append('image', create_frame(100), Time(**{RECORDED_TIME: 2500}, producer=2400, consumer=2600))

    # Verify vector signal has extra timelines
    state_table = pq.read_table(ep_dir / 'state.parquet')
    assert {f'ts.{RECORDED_TIME}', 'ts.producer', 'ts.consumer'} <= set(state_table.column_names)
    assert state_table['ts.producer'].to_pylist() == [900, 1900]
    assert state_table['ts.consumer'].to_pylist() == [1100, 2100]

    # Verify video signal has extra timelines
    frames_table = pq.read_table(ep_dir / 'image.frames.parquet')
    assert {f'ts.{RECORDED_TIME}', 'ts.producer', 'ts.consumer'} == set(frames_table.column_names)
    assert frames_table['ts.producer'].to_pylist() == [1400, 2400]
    assert frames_table['ts.consumer'].to_pylist() == [1600, 2600]


class TestLazyMetaProperties:
    """Tests for lazy computation of expensive meta properties."""

    def test_duration_is_derived_from_named_bounds(self, tmp_path):
        """Bounds describe the selected timelines without an unnamed cached duration."""

        ep_dir = tmp_path / 'ep_duration'
        with DiskEpisodeWriter(ep_dir) as w:
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
            w.append('a', 2, Time(**{RECORDED_TIME: 2000}))
            w.append('b', 10, Time(**{RECORDED_TIME: 1500}))
            w.append('b', 20, Time(**{RECORDED_TIME: 5000}))  # last timestamp

        # Timeline spans are derived from signal bounds.
        with (ep_dir / 'meta.json').open('r') as f:
            stored_meta = json.load(f)
        assert 'duration_ns' not in stored_meta

    def test_span_is_not_episode_metadata(self, tmp_path):
        ep_dir = tmp_path / 'ep_duration_read'
        with DiskEpisodeWriter(ep_dir) as w:
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
            w.append('a', 2, Time(**{RECORDED_TIME: 3000}))

        ep = DiskEpisode(ep_dir)
        assert (ep.bounds(RECORDED_TIME).finish - ep.bounds(RECORDED_TIME).start) == 2000
        assert 'duration_ns' not in ep.meta

    def test_bounds_ignore_legacy_duration_cache(self, tmp_path):

        ep_dir = tmp_path / 'ep_old'
        with DiskEpisodeWriter(ep_dir) as w:
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
            w.append('a', 2, Time(**{RECORDED_TIME: 4000}))

        # An unnamed legacy duration cache cannot describe bounds on named timelines.
        meta_path = ep_dir / 'meta.json'
        with meta_path.open('r') as f:
            meta = json.load(f)
        meta['duration_ns'] = 999999
        with meta_path.open('w') as f:
            json.dump(meta, f)

        # Read episode - should compute duration from signals
        ep = DiskEpisode(ep_dir)
        assert (ep.bounds(RECORDED_TIME).finish - ep.bounds(RECORDED_TIME).start) == 3000  # 4000 - 1000

    def test_size_mb_computed_lazily(self, tmp_path):
        """Test that size_mb is only computed when accessed."""
        ep_dir = tmp_path / 'ep_lazy_size'
        with DiskEpisodeWriter(ep_dir) as w:
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
            w.append('a', 2, Time(**{RECORDED_TIME: 2000}))

        ep = DiskEpisode(ep_dir)

        # Access meta - should not compute size_mb yet
        meta = ep.meta
        # size_mb should be available (in keys) but lazy
        assert 'size_mb' in meta

        # Explicitly access size_mb
        size = meta['size_mb']
        assert isinstance(size, float)
        assert size > 0

    def test_meta_copy_preserves_laziness(self, tmp_path):
        """Test that meta.copy() preserves lazy evaluation."""

        ep_dir = tmp_path / 'ep_lazy_copy'
        with DiskEpisodeWriter(ep_dir) as w:
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
            w.append('a', 2, Time(**{RECORDED_TIME: 2000}))

        ep = DiskEpisode(ep_dir)
        # Get a copy of meta
        meta_copy = ep.meta

        # size_mb should be available (lazy) but duration_ns should NOT be in meta
        assert 'size_mb' in meta_copy
        assert 'duration_ns' not in meta_copy

        # Accessing size_mb should work
        assert meta_copy['size_mb'] > 0
        assert (ep.bounds(RECORDED_TIME).finish - ep.bounds(RECORDED_TIME).start) == 1000  # 2000 - 1000

    def test_multiple_meta_accesses_cache_lazy_values(self, tmp_path):
        """Test that lazy values are cached after first computation."""
        ep_dir = tmp_path / 'ep_cache'
        with DiskEpisodeWriter(ep_dir) as w:
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
            w.append('a', 2, Time(**{RECORDED_TIME: 2000}))

        ep = DiskEpisode(ep_dir)

        # First access
        meta1 = ep.meta
        size1 = meta1['size_mb']

        # Second access - should use cached internal meta
        meta2 = ep.meta
        size2 = meta2['size_mb']

        assert size1 == size2

    def test_created_ts_ns_preserved(self, tmp_path):
        """Test that created_ts_ns parameter is preserved in meta.json."""
        ep_dir = tmp_path / 'ep_created'
        original_ts = 1234567890123456789

        with DiskEpisodeWriter(ep_dir, created_ts_ns=original_ts) as w:
            w.append('a', 1, Time(**{RECORDED_TIME: 1000}))

        ep = DiskEpisode(ep_dir)
        assert ep.meta['created_ts_ns'] == original_ts

    def test_bounds_from_legacy_scalar_file(self, tmp_path):
        ep_dir = tmp_path / 'ep_scan'

        with DiskEpisodeWriter(ep_dir):
            # Write a parquet file directly (simulating migration's raw write)
            timestamps = [1000, 2000, 5000]
            table = pa.table({LEGACY_TIME_COLUMN: timestamps, VALUE_COLUMN: [1, 2, 3]})
            pq.write_table(table, ep_dir / 'signal.parquet')

        ep = DiskEpisode(ep_dir)
        assert (ep.bounds(RECORDED_TIME).finish - ep.bounds(RECORDED_TIME).start) == 4000  # 5000 - 1000

    def test_bounds_from_legacy_frame_index(self, tmp_path):
        ep_dir = tmp_path / 'ep_video_scan'

        with DiskEpisodeWriter(ep_dir):
            # Write a frames parquet file directly (simulating video migration)
            timestamps = [2000, 3000, 8000]
            table = pa.table({LEGACY_FRAMES_TIME_COLUMN: timestamps})
            pq.write_table(table, ep_dir / 'cam.frames.parquet')
            # Also need to create dummy video file for completeness
            (ep_dir / 'cam.mp4').write_bytes(b'dummy')

        ep = DiskEpisode(ep_dir)
        assert (ep.bounds(RECORDED_TIME).finish - ep.bounds(RECORDED_TIME).start) == 6000  # 8000 - 2000


def test_get_returns_value_or_default(tmp_path):
    ep_dir = tmp_path / 'ep'
    with DiskEpisodeWriter(ep_dir) as w:
        w.append('a', 1, Time(**{RECORDED_TIME: 1000}))
        w.set_static('task', 'pick up cube')

    ep = DiskEpisode(ep_dir)
    assert Get('task', '')(ep) == 'pick up cube'
    assert Get('missing', 'fallback')(ep) == 'fallback'
    assert Get('missing', '')(ep) == ''


def test_group_first_transform_takes_precedence(tmp_path):
    """Group gives precedence to the first transform for overlapping keys.

    This is used to set defaults: Group(Identity(), Derive(x=FromValue('default')))
    keeps the episode's own value for 'x' if present, fills in the default otherwise.
    """

    ep_dir = tmp_path / 'ep'
    with DiskEpisodeWriter(ep_dir) as w:
        w.append('sig', 1, Time(**{RECORDED_TIME: 1000}))
        w.set_static('existing', 'original')

    ep = DiskEpisode(ep_dir)

    # Identity first → existing values win, Derive only fills missing
    result = Group(Identity(), Derive(existing=FromValue('overwritten'), missing=FromValue('filled')))(ep)
    assert result['existing'] == 'original'
    assert result['missing'] == 'filled'

    # Derive first → Derive values win over existing
    result = Group(Derive(existing=FromValue('overwritten'), missing=FromValue('filled')), Identity())(ep)
    assert result['existing'] == 'overwritten'
    assert result['missing'] == 'filled'


# A value of each kind of signal that the episode writer chooses: a scalar, a video frame and a 16-bit image.
_VALUES = [42, np.zeros((32, 32, 3), dtype=np.uint8), np.zeros((32, 32), dtype=np.uint16)]
_VALUE_IDS = ['scalar', 'image', 'image16']


@pytest.mark.parametrize('data', _VALUES, ids=_VALUE_IDS)
@pytest.mark.parametrize('timestamps, error', [({'world': 10}, TypeError), (Time(world=2**63), OverflowError)])
def test_writer_rejects_invalid_timestamps_without_recording(tmp_path, data, timestamps, error):
    path = tmp_path / 'episode'
    with DiskEpisodeWriter(path) as writer:
        with pytest.raises(error):
            writer.append('signal', data, timestamps)
        writer.append('signal', data, Time(world=10, wall=20))
    signal = DiskEpisode(path)['signal']
    assert len(signal) == 1
    assert [time['world'] for time in signal.timestamps(('world',))] == [10]


@pytest.mark.parametrize('data', _VALUES, ids=_VALUE_IDS)
def test_failed_first_append_leaves_no_signal(tmp_path, data):
    path = tmp_path / 'episode'
    with DiskEpisodeWriter(path) as writer:
        with pytest.raises(OverflowError):
            writer.append('rejected', data, Time(world=2**63))
        writer.append('valid', 1, Time(world=20))
    episode = DiskEpisode(path)
    assert set(episode.signals) == {'valid'}
    assert episode.bounds(('world',))[0]['world'] == 20
    assert episode.bounds(('world',))[1]['world'] == 20
    assert not list(path.glob('rejected.*'))


@pytest.mark.parametrize('data', _VALUES, ids=_VALUE_IDS)
def test_failed_first_append_does_not_reserve_name(tmp_path, data):
    path = tmp_path / 'episode'
    with DiskEpisodeWriter(path) as writer:
        with pytest.raises(OverflowError):
            writer.append('rejected', data, Time(world=2**63))
        writer.set_static('rejected', 'no samples')
    episode = DiskEpisode(path)
    assert episode['rejected'] == 'no samples'
    assert not episode.signals


@pytest.mark.parametrize('data', _VALUES, ids=_VALUE_IDS)
def test_writer_records_immutable_timestamps(tmp_path, data):
    path = tmp_path / 'episode'
    coordinates = {'world': 10, 'wall': 20}
    timestamps = Time(**coordinates)
    with DiskEpisodeWriter(path) as writer:
        writer.append('signal', data, timestamps)
        coordinates.update(world=30, wall=40)
        assert timestamps == {'world': 10, 'wall': 20}
        writer.append('signal', data + 1, Time(**coordinates))
    signal = DiskEpisode(path)['signal']
    assert [time['world'] for time in signal.timestamps(('world',))] == [10, 30]
    index = 'signal.frames.parquet' if isinstance(data, np.ndarray) and data.ndim == 3 else 'signal.parquet'
    table = pq.read_table(path / index)
    assert table['ts.wall'].to_pylist() == [20, 40]
    assert table.schema.metadata[SIGNAL_VERSION_KEY] == SIGNAL_VERSION


@pytest.mark.parametrize('data', _VALUES, ids=_VALUE_IDS)
@pytest.mark.parametrize('rename', [False, True], ids=['known-names', 'arbitrary-names'])
def test_storage_and_queries_are_independent_of_timeline_names(tmp_path, data, rename):
    first, second = (uuid.uuid4().hex, uuid.uuid4().hex) if rename else (HARNESS_WORLD, RECEIVED_WALL)
    path = tmp_path / 'episode'
    with DiskEpisodeWriter(path) as writer:
        writer.append('signal', data, Time(**{first: 10, second: 200}))
        writer.append('signal', data + 1, Time(**{second: 300, first: 30}))
    episode = DiskEpisode(path)
    signal = episode['signal']
    assert signal.timelines == (first, second)
    assert list(signal.timestamps(first)) == [10, 30]
    assert episode.bounds(second) == (200, 300)
    query = Time(**{first: 20})
    value, timestamp = signal.time[query]
    assert timestamp == Time(**{first: 10, second: 200})
    np.testing.assert_array_equal(value, data)
    np.testing.assert_array_equal(episode.time[query]['signal'], data)
    sample = signal.time[[query]][0]
    assert sample[1] == Time(**{first: 20, second: 200})
    np.testing.assert_array_equal(sample[0], data)
    video = isinstance(data, np.ndarray) and data.ndim == 3
    table = pq.read_table(path / ('signal.frames.parquet' if video else 'signal.parquet'))
    first_column, second_column = TIMESTAMP_COLUMN_PREFIX + first, TIMESTAMP_COLUMN_PREFIX + second
    assert set(table.column_names) == {first_column, second_column} | (set() if video else {'value'})
    assert table[first_column].to_pylist() == [10, 30]
    assert table[second_column].to_pylist() == [200, 300]
    assert table.schema.metadata[SIGNAL_VERSION_KEY] == SIGNAL_VERSION


def test_a_signal_name_that_is_no_file_name_raises_at_its_append(tmp_path):
    with DiskEpisodeWriter(tmp_path / 'ep') as writer:
        with pytest.raises(ValueError, match='file name'):
            writer.append('inference/latency', 1, Time(**{RECORDED_TIME: 1000}))
        writer.append('latency', 1, Time(**{RECORDED_TIME: 1000}))
    assert list(DiskEpisode(tmp_path / 'ep').signals) == ['latency']
