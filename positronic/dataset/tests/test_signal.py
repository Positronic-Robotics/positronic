import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from eval_vocabulary.episode import LEGACY_TIME_COLUMN, TIMELINE_METADATA_KEY

from positronic.dataset.episode import EpisodeContainer
from positronic.dataset.local_dataset import DiskEpisode, DiskEpisodeWriter
from positronic.dataset.signal import BackgroundFile, Kind
from positronic.dataset.time import Time, TimeBounds, covering_grid
from positronic.dataset.transforms.signals import Join, diff, norm
from positronic.dataset.vector import (
    RECORDED_TIME,
    SIGNAL_VERSION,
    SIGNAL_VERSION_KEY,
    VALUE_COLUMN,
    SimpleSignal,
    SimpleSignalWriter,
)
from positronic.utils.lazy import LazySequence

from .utils import DummySignal, hold_parquet_writes, references_a_collector_follows


def create_signal(tmp_path, data_timestamps, name='test.parquet'):
    """Helper to create a Signal with data and timestamps."""
    filepath = tmp_path / name
    with SimpleSignalWriter(filepath) as writer:
        for data, ts in data_timestamps:
            writer.append(data, Time(**{RECORDED_TIME: ts}))
    return SimpleSignal(filepath)


def write_data(tmp_path, data_timestamps, name='test.parquet'):
    """Helper to write data and return filepath."""
    filepath = tmp_path / name
    with SimpleSignalWriter(filepath) as writer:
        for data, ts in data_timestamps:
            writer.append(data, Time(**{RECORDED_TIME: ts}))
    return filepath


class TestVectorMeta:
    def test_vector_start_last_ts_basic(self, tmp_path):
        fp = tmp_path / 'sig.parquet'
        with SimpleSignalWriter(fp) as w:
            w.append(1, Time(**{RECORDED_TIME: 1000}))
            w.append(2, Time(**{RECORDED_TIME: 2000}))
            w.append(3, Time(**{RECORDED_TIME: 3000}))
        s = SimpleSignal(fp)
        assert s.bounds(RECORDED_TIME).start == 1000
        assert s.bounds(RECORDED_TIME).finish == 3000

    def test_vector_start_last_ts_empty_raises(self, tmp_path):
        fp = tmp_path / 'empty.parquet'
        with SimpleSignalWriter(fp):
            pass
        s = SimpleSignal(fp)
        with pytest.raises(ValueError):
            _ = s.bounds(RECORDED_TIME).start
        with pytest.raises(ValueError):
            _ = s.bounds(RECORDED_TIME).finish


class TestSignalWriterAppend:
    def test_append_increasing_timestamps(self, tmp_path):
        signal = create_signal(tmp_path, [(42, 1000), (42, 2000), (43, 3000)])
        assert len(signal) == 3
        assert signal[0] == (42, Time(**{RECORDED_TIME: 1000}))
        assert signal[1] == (42, Time(**{RECORDED_TIME: 2000}))
        assert signal[2] == (43, Time(**{RECORDED_TIME: 3000}))

    def test_append_non_increasing_timestamp_raises(self, tmp_path):
        writer = SimpleSignalWriter(tmp_path / 'test.parquet')
        with writer:
            writer.append(42, Time(**{RECORDED_TIME: 1000}))
            with pytest.raises(ValueError, match='is not increasing'):
                writer.append(43, Time(**{RECORDED_TIME: 1000}))
            with pytest.raises(ValueError, match='is not increasing'):
                writer.append(43, Time(**{RECORDED_TIME: 999}))


class TestSignalWriterContext:
    def test_context_empty_writer(self, tmp_path):
        filepath = write_data(tmp_path, [])
        assert filepath.exists()
        signal = SimpleSignal(filepath)
        assert len(signal) == 0

    def test_context_writes_data(self, tmp_path):
        filepath = tmp_path / 'test.parquet'
        with SimpleSignalWriter(filepath) as writer:
            writer.append(42, Time(**{RECORDED_TIME: 1000}))
        signal = SimpleSignal(filepath)
        assert signal.time[Time(**{RECORDED_TIME: 1000})] == (42, Time(**{RECORDED_TIME: 1000}))

    def test_context_creates_file(self, tmp_path):
        filepath = tmp_path / 'test.parquet'
        with SimpleSignalWriter(filepath) as writer:
            writer.append(42, Time(**{RECORDED_TIME: 1000}))
            assert not filepath.exists()
        assert filepath.exists()

    def test_context_preserves_data_scalar(self, tmp_path):
        signal = create_signal(tmp_path, [(42, 1000), (43, 2000), (44, 3000)])
        assert signal[0] == (42, Time(**{RECORDED_TIME: 1000}))
        assert signal[1] == (43, Time(**{RECORDED_TIME: 2000}))
        assert signal[2] == (44, Time(**{RECORDED_TIME: 3000}))

    def test_context_preserves_data_vector(self, tmp_path):
        signal = create_signal(tmp_path, [(np.array([1.5, 2.5]), 1000), (np.array([3.5, 4.5]), 2000)])
        value0, ts0 = signal[0]
        value1, ts1 = signal[1]
        np.testing.assert_array_equal(value0, [1.5, 2.5])
        np.testing.assert_array_equal(value1, [3.5, 4.5])
        assert ts0 == Time(**{RECORDED_TIME: 1000})
        assert ts1 == Time(**{RECORDED_TIME: 2000})

    def test_simple_writer_abort_removes_file_and_blocks_usage(self, tmp_path):
        fp = tmp_path / 'abort.parquet'
        with SimpleSignalWriter(fp) as w:
            w.append(1, Time(**{RECORDED_TIME: 1000}))
            w.abort()
            assert not fp.exists()
        with pytest.raises(RuntimeError):
            w.append(2, Time(**{RECORDED_TIME: 2000}))


class TestSignalWriterNumberTypes:
    @pytest.mark.parametrize(
        ('first', 'later', 'recorded_type'),
        [
            (np.full(3, 0.25, dtype=np.float32), np.full(3, 0.5), pa.list_(pa.float32())),
            (np.full(3, 0.25), np.full(3, 0.5, dtype=np.float32), pa.list_(pa.float64())),
            (np.arange(3, dtype=np.int64), np.arange(3, dtype=np.int32), pa.list_(pa.int64())),
            (np.float32(0.25), 0.5, pa.float32()),
            (0.25, np.float32(0.5), pa.float64()),
            (np.int8(1), 2, pa.int8()),
        ],
        ids=[
            'float64_after_float32',
            'float32_after_float64',
            'int32_after_int64',
            'float_after_np_float32',
            'np_float32_after_float',
            'int_after_np_int8',
        ],
    )
    def test_a_later_value_of_the_same_kind_records_in_the_type_of_the_first(
        self, tmp_path, first, later, recorded_type
    ):
        path = write_data(tmp_path, [(first, 1000), (later, 2000)])

        column = pq.read_table(path).column(VALUE_COLUMN)
        assert column.type == recorded_type
        assert column.to_pylist() == [np.asarray(first).tolist(), np.asarray(later).tolist()]

    @pytest.mark.parametrize(
        ('first', 'later'),
        [
            (1, 0.5),
            (np.arange(3), np.full(3, 0.5)),
            (np.full(3, 0.5), np.arange(3)),
            (np.arange(3, dtype=np.int8), np.array([1, 2, 300])),
            (np.int8(1), 300),
            (np.arange(3), np.arange(3, dtype=np.uint8)),
            (True, 1),
            (0.5, 'a'),
            (np.full(3, 0.5), 0.5),
            (0.5, np.full(3, 0.5)),
        ],
        ids=[
            'float_after_int',
            'float_array_after_int_array',
            'int_array_after_float_array',
            'int_out_of_range_of_int8',
            'int_out_of_range_of_np_int8',
            'unsigned_after_signed',
            'int_after_bool',
            'str_after_float',
            'scalar_after_array',
            'array_after_scalar',
        ],
    )
    def test_a_later_value_of_another_kind_raises(self, tmp_path, first, later):
        with SimpleSignalWriter(tmp_path / 'sig.parquet') as writer:
            writer.append(first, Time(**{RECORDED_TIME: 1000}))
            with pytest.raises(ValueError, match='expected'):
                writer.append(later, Time(**{RECORDED_TIME: 2000}))


@pytest.fixture
def chunk_writer():
    with ThreadPoolExecutor(max_workers=1) as executor:
        yield executor


def _changeable_values(row: int) -> dict[str, tuple[object, Callable[[], object]]]:
    """A value of each mutable type that `pa.array` converts, with a function that changes it in place."""
    array, inner, buffer, members = np.array([row, -row], dtype=np.float32), {'a': [row]}, bytearray([row]), {row}
    return {
        'ndarray': (array, lambda: array.fill(0)),
        'object_ndarray': (np.array([inner], dtype=object), lambda: inner['a'].append(0)),
        'list': ([inner], lambda: inner['a'].append(0)),
        'tuple': ((inner,), lambda: inner['a'].append(0)),
        'arrow_array': (pa.array(array), lambda: array.fill(0)),
        'bytearray': (buffer, lambda: buffer.__setitem__(0, 255)),
        'memoryview': (memoryview(buffer), lambda: buffer.__setitem__(0, 255)),
        'dict': (inner, lambda: inner['a'].append(0)),
        'set': (members, lambda: members.add(0)),
    }


class TestSignalWriterChunking:
    def test_large_dataset_chunked_writing(self, tmp_path):
        filepath = tmp_path / 'large_test.parquet'
        chunk_size, num_records = 1000, 10000

        with SimpleSignalWriter(filepath, chunk_size=chunk_size) as writer:
            for i in range(num_records):
                data = np.array([i, i * 2, i * 3], dtype=np.float32)
                timestamp = i * 10**6  # nanoseconds
                writer.append(data, Time(**{RECORDED_TIME: timestamp}))

        assert filepath.exists()

        reader = SimpleSignal(filepath)

        value, ts = reader.time[Time(**{RECORDED_TIME: 5_000_000})]
        np.testing.assert_array_equal(value, np.array([5, 10, 15], dtype=np.float32))
        assert ts == Time(**{RECORDED_TIME: 5_000_000})

        view = reader.time[
            Time(**{RECORDED_TIME: 0}) : Time(**{RECORDED_TIME: 9_000_001}) : Time(**{RECORDED_TIME: 1_000_000})
        ]
        assert len(view) == 10

        for i in range(10):
            value, ts = view[i]
            np.testing.assert_array_equal(value, np.array([i, i * 2, i * 3], dtype=np.float32))
            assert ts == Time(**{RECORDED_TIME: i * 1_000_000})

        assert filepath.stat().st_size > 0

    @pytest.mark.parametrize('count', [2, 3, 4, 6, 7])
    def test_rows_on_both_sides_of_a_chunk_boundary_keep_their_values_and_times(self, tmp_path, chunk_writer, count):
        def write(path, executor):
            with SimpleSignalWriter(path, chunk_size=3, chunk_writer=executor) as writer:
                for i in range(count):
                    writer.append(np.array([i, -i], dtype=np.float32), Time(world=10 * i, wall=1000 + i))
            return path

        written = write(tmp_path / 'thread.parquet', chunk_writer)
        assert pq.read_table(written).equals(pq.read_table(write(tmp_path / 'append.parquet', None)))
        signal = SimpleSignal(written)
        assert len(signal) == count
        for i, (value, ts) in enumerate(signal):
            np.testing.assert_array_equal(value, np.array([i, -i], dtype=np.float32))
            assert ts == Time(world=10 * i, wall=1000 + i)

    def test_a_pending_row_adds_one_reference_for_a_collector_pass_to_follow(self, tmp_path: Path):
        rows = 1000
        with SimpleSignalWriter(tmp_path / 'signal.parquet') as writer:
            for i in range(rows):
                writer.append(np.array([i, -i], dtype=np.float32), Time(world=10 * i, wall=1000 + i, step=i))
            # The value of each row stays; its times add nothing that a pass follows.
            assert references_a_collector_follows(vars(writer)) < 2 * rows


def _fail_parquet_writes(monkeypatch):
    def fail(writer, *args, **kwargs):
        raise OSError('disk full')

    monkeypatch.setattr(pq.ParquetWriter, 'write_table', fail)


class TestSignalWriterChunkWrite:
    def test_append_returns_while_the_chunk_is_written(self, tmp_path, monkeypatch, chunk_writer):
        started, release = hold_parquet_writes(monkeypatch)
        path = tmp_path / 'signal.parquet'
        with SimpleSignalWriter(path, chunk_size=2, chunk_writer=chunk_writer) as writer:
            for t in (1, 2, 3):
                writer.append(np.array([t, -t], dtype=np.float32), Time(**{RECORDED_TIME: t}))
            assert started.wait(timeout=5)
            release.set()

        signal = SimpleSignal(path)
        assert [ts[RECORDED_TIME] for _, ts in signal] == [1, 2, 3]
        np.testing.assert_array_equal(np.stack([value for value, _ in signal]), [[1, -1], [2, -2], [3, -3]])

    @pytest.mark.parametrize('kind', list(_changeable_values(0)))
    def test_a_value_changed_after_append_is_recorded_as_appended(self, tmp_path, chunk_writer, kind):
        another_signal_written = threading.Event()
        chunk_writer.submit(another_signal_written.wait, 5)
        path, expected = tmp_path / 'signal.parquet', tmp_path / 'expected.parquet'
        with SimpleSignalWriter(path, chunk_size=3, chunk_writer=chunk_writer) as writer:
            changes = []
            for t in (1, 2, 3, 4):
                value, change = _changeable_values(t)[kind]
                writer.append(value, Time(**{RECORDED_TIME: t}))
                changes.append(change)
            for change in changes:
                change()
            another_signal_written.set()
        with SimpleSignalWriter(expected) as writer:
            for t in (1, 2, 3, 4):
                writer.append(_changeable_values(t)[kind][0], Time(**{RECORDED_TIME: t}))

        assert pq.read_table(path)[VALUE_COLUMN].to_pylist() == pq.read_table(expected)[VALUE_COLUMN].to_pylist()

    def test_close_waits_for_the_chunk_in_flight(self, tmp_path, monkeypatch, chunk_writer):
        started, release = hold_parquet_writes(monkeypatch)
        path = tmp_path / 'signal.parquet'
        writer = SimpleSignalWriter(path, chunk_size=2, chunk_writer=chunk_writer)
        for t in (1, 2):
            writer.append(t, Time(**{RECORDED_TIME: t}))
        assert started.wait(timeout=5)

        closer = threading.Thread(target=writer.__exit__, args=(None, None, None))
        closer.start()
        closer.join(timeout=0.2)
        assert closer.is_alive()
        release.set()
        closer.join(timeout=5)
        assert not closer.is_alive()
        assert [value for value, _ in SimpleSignal(path)] == [1, 2]

    def test_a_failed_chunk_write_surfaces_on_close(self, tmp_path, monkeypatch, chunk_writer):
        _fail_parquet_writes(monkeypatch)
        writer = SimpleSignalWriter(tmp_path / 'signal.parquet', chunk_size=2, chunk_writer=chunk_writer)
        for t in (1, 2):
            writer.append(t, Time(**{RECORDED_TIME: t}))
        with pytest.raises(OSError, match='disk full'):
            writer.__exit__(None, None, None)

    def test_a_writer_whose_close_failed_can_be_aborted(self, tmp_path, monkeypatch, chunk_writer):
        _fail_parquet_writes(monkeypatch)
        path = tmp_path / 'signal.parquet'
        writer = SimpleSignalWriter(path, chunk_size=2, chunk_writer=chunk_writer)
        for t in (1, 2):
            writer.append(t, Time(**{RECORDED_TIME: t}))
        with pytest.raises(OSError, match='disk full'):
            writer.__exit__(None, None, None)
        writer.abort()
        assert not path.exists()

    def test_a_failed_chunk_write_surfaces_on_append_by_the_next_chunk(self, tmp_path, monkeypatch, chunk_writer):
        _fail_parquet_writes(monkeypatch)
        path = tmp_path / 'signal.parquet'
        writer = SimpleSignalWriter(path, chunk_size=2, chunk_writer=chunk_writer)
        for t in (1, 2):
            writer.append(t, Time(**{RECORDED_TIME: t}))
        with pytest.raises(OSError, match='disk full'):
            for t in (3, 4):
                writer.append(t, Time(**{RECORDED_TIME: t}))
        writer.abort()
        assert not path.exists()

    def test_abort_with_a_chunk_in_flight_removes_the_file(self, tmp_path, monkeypatch, chunk_writer):
        started, release = hold_parquet_writes(monkeypatch)
        path = tmp_path / 'signal.parquet'
        writer = SimpleSignalWriter(path, chunk_size=2, chunk_writer=chunk_writer)
        for t in (1, 2):
            writer.append(t, Time(**{RECORDED_TIME: t}))
        assert started.wait(timeout=5)
        release.set()
        writer.abort()
        assert not path.exists()
        with pytest.raises(RuntimeError, match='aborted'):
            writer.append(3, Time(**{RECORDED_TIME: 3}))


class TestBackgroundFile:
    BLOCKS = [bytes([i]) * 100_000 for i in range(20)]

    @pytest.fixture
    def pipe(self, tmp_path: Path) -> Iterator[tuple[Path, BinaryIO]]:
        """A path whose writes stand still until the test reads or closes the other end."""
        path = tmp_path / 'pipe'
        os.mkfifo(path)
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), 'rb') as reader:
            os.set_blocking(reader.fileno(), True)
            yield path, reader

    def test_write_returns_while_the_disk_stands_still_and_close_waits_for_every_byte(
        self, pipe: tuple[Path, BinaryIO], chunk_writer: ThreadPoolExecutor
    ):
        path, reader = pipe
        file = BackgroundFile(path)
        for block in self.BLOCKS:
            assert file.write(block) == len(block)
        closing = chunk_writer.submit(file.close)
        with pytest.raises(TimeoutError):
            closing.result(timeout=0.2)

        assert reader.read() == b''.join(self.BLOCKS)
        closing.result(timeout=5)
        file.raise_error()

    def test_write_waits_while_the_limit_of_bytes_waits_for_the_disk(
        self, pipe: tuple[Path, BinaryIO], chunk_writer: ThreadPoolExecutor
    ):
        path, reader = pipe
        file = BackgroundFile(path, max_waiting_bytes=4 * len(self.BLOCKS[0]))
        accepted = []

        def write_all():
            for block in self.BLOCKS:
                file.write(block)
                accepted.append(block)
            file.close()

        writing = chunk_writer.submit(write_all)
        with pytest.raises(TimeoutError):
            writing.result(timeout=0.5)
        assert len(accepted) <= 4

        assert reader.read() == b''.join(self.BLOCKS)
        writing.result(timeout=5)

    def test_a_write_after_a_seek_replaces_the_bytes_there(self, tmp_path: Path):
        with BackgroundFile(tmp_path / 'file') as file:
            file.write(b'size mdat')
            file.seek(0)
            file.write(b'1234')
            assert file.tell() == 4
            file.seek(9)
            file.write(b' end')
        assert (tmp_path / 'file').read_bytes() == b'1234 mdat end'

    def test_a_file_with_no_write_leaves_no_file(self, tmp_path: Path):
        BackgroundFile(tmp_path / 'file').close()
        assert not (tmp_path / 'file').exists()

    def test_a_failed_write_frees_a_write_that_waits_and_keeps_its_error(
        self, pipe: tuple[Path, BinaryIO], chunk_writer: ThreadPoolExecutor
    ):
        path, reader = pipe
        file = BackgroundFile(path, max_waiting_bytes=1)
        file.write(self.BLOCKS[0])
        waiting = chunk_writer.submit(file.write, self.BLOCKS[1])
        with pytest.raises(TimeoutError):
            waiting.result(timeout=0.2)

        reader.close()
        waiting.result(timeout=5)
        file.close()
        with pytest.raises(BrokenPipeError):
            file.raise_error()


class TestVectorInterface:
    def test_len_and_search_ts_empty(self, tmp_path):
        s = create_signal(tmp_path, [], 'empty.parquet')
        assert len(s) == 0
        empty = s._search_ts([Time(**{RECORDED_TIME: t}) for t in np.array([], dtype=np.int64)])
        assert isinstance(empty, np.ndarray)
        assert empty.size == 0

    def test_search_ts_numeric_and_invalid_dtype(self, tmp_path):
        s = create_signal(tmp_path, [(1, 1000), (2, 2000), (3, 3000)])
        idx = s._search_ts([Time(**{RECORDED_TIME: t}) for t in np.array([500, 1500, 2500, 3500], dtype=np.int64)])
        assert np.array_equal(idx, np.array([-1, 0, 1, 2]))
        assert s._search_ts([Time(**{RECORDED_TIME: t}) for t in [1999]])[0] == 0
        with pytest.raises(TypeError):
            _ = s._search_ts([Time(**{RECORDED_TIME: t}) for t in np.array(['1000'], dtype=object)])

    def test_values_and_ts_at(self, tmp_path):
        s = create_signal(tmp_path, [(np.array([1, 2]), 1000), (np.array([3, 4]), 2000)])
        assert s._ts_at([1], (RECORDED_TIME,))[0] == Time(**{RECORDED_TIME: 2000})
        ts_arr = s._ts_at(np.array([0, 1], dtype=np.int64), (RECORDED_TIME,))
        assert list(ts_arr) == [Time(**{RECORDED_TIME: t}) for t in [1000, 2000]]
        v0 = s._values_at([0])[0]
        np.testing.assert_array_equal(v0, [1, 2])
        varr = s._values_at(np.array([0, 1], dtype=np.int64))
        assert len(varr) == 2
        np.testing.assert_array_equal(varr[0], [1, 2])
        np.testing.assert_array_equal(varr[1], [3, 4])


@pytest.fixture
def sig_simple():
    ts = np.array([1000, 2000, 3000, 4000, 5000], dtype=np.int64)
    vals = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    return DummySignal(ts, vals)


class TestCoreSignalBasics:
    def test_start_last_ts_basic(self, sig_simple):
        assert sig_simple.bounds(RECORDED_TIME).start == 1000
        assert sig_simple.bounds(RECORDED_TIME).finish == 5000

    def test_index_scalar_and_negative(self, sig_simple):
        assert sig_simple[0] == (10, Time(**{RECORDED_TIME: 1000}))
        assert sig_simple[2] == (30, Time(**{RECORDED_TIME: 3000}))
        assert sig_simple[-1] == (50, Time(**{RECORDED_TIME: 5000}))
        assert sig_simple[-5] == (10, Time(**{RECORDED_TIME: 1000}))
        with pytest.raises(IndexError):
            _ = sig_simple[5]
        with pytest.raises(IndexError):
            _ = sig_simple[-6]

    def test_index_slice(self, sig_simple):
        view = sig_simple[1:4]
        assert len(view) == 3
        assert view[0] == (20, Time(**{RECORDED_TIME: 2000}))
        assert view[2] == (40, Time(**{RECORDED_TIME: 4000}))
        step_view = sig_simple[0:5:2]
        assert len(step_view) == 3
        assert step_view[0] == (10, Time(**{RECORDED_TIME: 1000}))
        assert step_view[1] == (30, Time(**{RECORDED_TIME: 3000}))
        assert step_view[2] == (50, Time(**{RECORDED_TIME: 5000}))
        with pytest.raises(ValueError):
            _ = sig_simple[::0]
        with pytest.raises(ValueError):
            _ = sig_simple[::-1]

    def test_index_array(self, sig_simple):
        view = sig_simple[[0, 2, 4]]
        assert list(view) == [
            (10, Time(**{RECORDED_TIME: 1000})),
            (30, Time(**{RECORDED_TIME: 3000})),
            (50, Time(**{RECORDED_TIME: 5000})),
        ]

        with pytest.raises(ValueError):
            sig_simple[np.array([0, -1, 1, -2], dtype=np.int64)]
        with pytest.raises(IndexError):
            _ = sig_simple[np.array([0, 5], dtype=np.int64)]
        with pytest.raises(TypeError):
            _ = sig_simple[np.array([True, False, True, False, True], dtype=np.bool_)]
        with pytest.raises(TypeError):
            _ = sig_simple[np.array([0.0, 1.0], dtype=np.float64)]
        empty = sig_simple[[]]
        assert len(empty) == 0

    def test_index_numpy_integer_scalars(self, sig_simple):
        assert sig_simple[np.int64(2)] == (30, Time(**{RECORDED_TIME: 3000}))
        assert sig_simple[np.int32(0)] == (10, Time(**{RECORDED_TIME: 1000}))
        assert sig_simple[np.int64(-1)] == (50, Time(**{RECORDED_TIME: 5000}))


class TestCoreSignalTime:
    def test_time_scalar_cases(self, sig_simple):
        with pytest.raises(KeyError):
            _ = sig_simple.time[Time(**{RECORDED_TIME: 999})]
        assert sig_simple.time[Time(**{RECORDED_TIME: 1000})] == (10, Time(**{RECORDED_TIME: 1000}))
        assert sig_simple.time[Time(**{RECORDED_TIME: 2500})] == (20, Time(**{RECORDED_TIME: 2000}))
        with pytest.raises(TypeError):
            sig_simple.time[2500]
        assert sig_simple.time[Time(**{RECORDED_TIME: 9999})] == (50, Time(**{RECORDED_TIME: 5000}))

    def test_time_window_basic(self, sig_simple):
        view = sig_simple.time[Time(**{RECORDED_TIME: 1500}) : Time(**{RECORDED_TIME: 4500})]
        assert list(view) == [
            (10, Time(**{RECORDED_TIME: 1500})),
            (20, Time(**{RECORDED_TIME: 2000})),
            (30, Time(**{RECORDED_TIME: 3000})),
            (40, Time(**{RECORDED_TIME: 4000})),
        ]
        v2 = sig_simple.time[: Time(**{RECORDED_TIME: 3000})]
        assert len(v2) == 2
        v3 = sig_simple.time[Time(**{RECORDED_TIME: 3000}) :]
        assert len(v3) == 3
        with pytest.raises(ValueError):
            sig_simple.time[:]
        assert len(sig_simple.time[: Time(**{RECORDED_TIME: 900})]) == 0
        assert list(sig_simple.time[Time(**{RECORDED_TIME: 6000}) :]) == [(50, Time(**{RECORDED_TIME: 6000}))]

    def test_time_window_injects_start(self, sig_simple):
        v = sig_simple.time[Time(**{RECORDED_TIME: 1500}) : Time(**{RECORDED_TIME: 3500})]
        assert len(v) == 3
        assert v[0] == (10, Time(**{RECORDED_TIME: 1500}))
        assert v[1] == (20, Time(**{RECORDED_TIME: 2000}))
        assert v[2] == (30, Time(**{RECORDED_TIME: 3000}))

    def test_time_stepped_empty_signal(self):
        ts = np.array([], dtype=np.int64)
        vals = np.array([], dtype=np.int64)
        sig = DummySignal(ts, vals)
        sampled = sig.time[
            Time(**{RECORDED_TIME: 1000}) : Time(**{RECORDED_TIME: 5000}) : Time(**{RECORDED_TIME: 1000})
        ]
        assert len(sampled) == 0

    def test_time_window_no_inject_when_exact(self, sig_simple):
        v = sig_simple.time[Time(**{RECORDED_TIME: 2000}) : Time(**{RECORDED_TIME: 3500})]
        assert len(v) == 2
        assert v[0] == (20, Time(**{RECORDED_TIME: 2000}))
        assert v[1] == (30, Time(**{RECORDED_TIME: 3000}))

    def test_time_window_start_before_first_no_inject(self, sig_simple):
        assert list(sig_simple.time[Time(**{RECORDED_TIME: 500}) : Time(**{RECORDED_TIME: 2500})]) == [
            (10, Time(**{RECORDED_TIME: 1000})),
            (20, Time(**{RECORDED_TIME: 2000})),
        ]

    def test_time_window_start_before_first_injects_start(self, sig_simple):
        assert list(sig_simple.time[Time(**{RECORDED_TIME: 100}) : Time(**{RECORDED_TIME: 900})]) == []

    def test_time_stepped(self, sig_simple):
        sampled = sig_simple.time[
            Time(**{RECORDED_TIME: 1000}) : Time(**{RECORDED_TIME: 6000}) : Time(**{RECORDED_TIME: 2000})
        ]
        assert list(sampled) == [
            (10, Time(**{RECORDED_TIME: 1000})),
            (30, Time(**{RECORDED_TIME: 3000})),
            (50, Time(**{RECORDED_TIME: 5000})),
        ]
        with pytest.raises(ValueError):
            _ = sig_simple.time[: Time(**{RECORDED_TIME: 5000}) : Time(**{RECORDED_TIME: 1000})]
        with pytest.raises(ValueError):
            _ = sig_simple.time[
                Time(**{RECORDED_TIME: 1000}) : Time(**{RECORDED_TIME: 3000}) : Time(**{RECORDED_TIME: 0})
            ]
        with pytest.raises(ValueError):
            _ = sig_simple.time[
                Time(**{RECORDED_TIME: 1000}) : Time(**{RECORDED_TIME: 3000}) : Time(**{RECORDED_TIME: -1000})
            ]
        with pytest.raises(KeyError):
            _ = sig_simple.time[
                Time(**{RECORDED_TIME: 500}) : Time(**{RECORDED_TIME: 3000}) : Time(**{RECORDED_TIME: 1000})
            ]
        full = sig_simple.time[Time(**{RECORDED_TIME: 1000}) :: Time(**{RECORDED_TIME: 1000})]
        assert list(full) == [
            (10, Time(**{RECORDED_TIME: 1000})),
            (20, Time(**{RECORDED_TIME: 2000})),
            (30, Time(**{RECORDED_TIME: 3000})),
            (40, Time(**{RECORDED_TIME: 4000})),
            (50, Time(**{RECORDED_TIME: 5000})),
        ]

    def test_time_array_sampling(self, sig_simple):
        req = [1000, 1500, 3000]
        view = sig_simple.time[[Time(**{RECORDED_TIME: t}) for t in req]]
        assert list(view) == [
            (10, Time(**{RECORDED_TIME: 1000})),
            (10, Time(**{RECORDED_TIME: 1500})),
            (30, Time(**{RECORDED_TIME: 3000})),
        ]
        with pytest.raises(ValueError):
            sig_simple.time[[Time(**{RECORDED_TIME: t}) for t in [3000, 1000, 3000]]]

    def test_a_covering_grid_keeps_the_last_record_that_is_between_two_times_of_the_grid(self, sig_simple):
        grid = covering_grid(
            Time(**{RECORDED_TIME: 1000}), Time(**{RECORDED_TIME: 5000}), Time(**{RECORDED_TIME: 1500})
        )
        assert list(sig_simple.time[grid]) == [
            (10, Time(**{RECORDED_TIME: 1000})),
            (20, Time(**{RECORDED_TIME: 2500})),
            (40, Time(**{RECORDED_TIME: 4000})),
            (50, Time(**{RECORDED_TIME: 5500})),
        ]

    def test_a_covering_grid_reaches_the_finish_on_each_timeline(self):
        grid = covering_grid(Time(a=0, b=0), Time(a=10, b=100), Time(a=10, b=10))
        assert len(grid) == 11 and grid[10] == Time(a=100, b=100)

    def test_a_covering_grid_refuses_a_step_of_0_on_a_timeline_that_must_move(self):
        with pytest.raises(ValueError, match='A step of 0'):
            covering_grid(Time(a=0, b=0), Time(a=10, b=100), Time(a=10, b=0))

    def test_a_covering_grid_refuses_a_finish_or_a_step_on_other_timelines(self):
        with pytest.raises(ValueError, match='same timeline names'):
            covering_grid(Time(a=0), Time(a=10, b=100), Time(a=10))
        with pytest.raises(ValueError, match='same timeline names'):
            covering_grid(Time(a=0), Time(a=10), Time(a=10, b=10))

    def test_a_covering_grid_ends_at_the_finish_when_the_finish_is_on_the_grid(self, sig_simple):
        grid = covering_grid(
            Time(**{RECORDED_TIME: 1000}), Time(**{RECORDED_TIME: 5000}), Time(**{RECORDED_TIME: 1000})
        )
        assert [time[RECORDED_TIME] for time in grid] == [1000, 2000, 3000, 4000, 5000]


class TestCoreSignalViews:
    def test_index_then_index(self, sig_simple):
        v1 = sig_simple[1:4]
        v2 = v1[::2]
        assert len(v2) == 2
        assert v2[0] == (20, Time(**{RECORDED_TIME: 2000}))
        assert v2[1] == (40, Time(**{RECORDED_TIME: 4000}))

    def test_time_slice_then_index(self, sig_simple):
        v = sig_simple.time[Time(**{RECORDED_TIME: 1500}) : Time(**{RECORDED_TIME: 4500})]
        assert v[0] == (10, Time(**{RECORDED_TIME: 1500}))
        assert v[-1] == (40, Time(**{RECORDED_TIME: 4000}))
        vv = v[1:]
        assert len(vv) == 3
        assert vv[0] == (20, Time(**{RECORDED_TIME: 2000}))
        assert vv[1] == (30, Time(**{RECORDED_TIME: 3000}))
        assert vv[2] == (40, Time(**{RECORDED_TIME: 4000}))

    def test_time_sample_then_time_slice(self, sig_simple):
        sampled = sig_simple.time[[Time(**{RECORDED_TIME: t}) for t in [1500, 2500, 3500, 4500]]]
        sub = sampled.time[Time(**{RECORDED_TIME: 2500}) : Time(**{RECORDED_TIME: 4500})]
        assert list(sub) == [(20, Time(**{RECORDED_TIME: 2500})), (30, Time(**{RECORDED_TIME: 3500}))]

    def test_iteration_over_views(self, sig_simple):
        v = sig_simple.time[Time(**{RECORDED_TIME: 2000}) : Time(**{RECORDED_TIME: 5000})]
        items = list(v)
        assert items == [
            (20, Time(**{RECORDED_TIME: 2000})),
            (30, Time(**{RECORDED_TIME: 3000})),
            (40, Time(**{RECORDED_TIME: 4000})),
        ]

    def test_array_on_slice_indexing(self, sig_simple):
        v = sig_simple[1:5]
        sub = v[[0, 2]]
        assert list(sub) == [(20, Time(**{RECORDED_TIME: 2000})), (40, Time(**{RECORDED_TIME: 4000}))]

    def test_time_slice_of_time_slice(self, sig_simple):
        first = sig_simple.time[Time(**{RECORDED_TIME: 1500}) : Time(**{RECORDED_TIME: 4500})]
        second = first.time[Time(**{RECORDED_TIME: 2000}) : Time(**{RECORDED_TIME: 3500})]
        assert list(second) == [(20, Time(**{RECORDED_TIME: 2000})), (30, Time(**{RECORDED_TIME: 3000}))]

    def test_iter_over_stepped_sampling(self, sig_simple):
        sampled = sig_simple.time[
            Time(**{RECORDED_TIME: 1500}) : Time(**{RECORDED_TIME: 3500}) : Time(**{RECORDED_TIME: 1000})
        ]
        assert list(sampled) == [(10, Time(**{RECORDED_TIME: 1500})), (20, Time(**{RECORDED_TIME: 2500}))]

    def test_time_array_mixed_before_first(self, sig_simple):
        with pytest.raises(KeyError):
            _ = sig_simple.time[[Time(**{RECORDED_TIME: t}) for t in [500, 1000]]]

    def test_time_array_empty(self, sig_simple):
        view = sig_simple.time[[Time(**{RECORDED_TIME: t}) for t in []]]
        assert len(view) == 0


class TestSignalDtypeShape:
    def test_empty_signal_dtype_shape_raises(self, tmp_path):
        fp = tmp_path / 'empty.parquet'
        with SimpleSignalWriter(fp):
            pass
        s = SimpleSignal(fp)
        with pytest.raises(ValueError):
            _ = s.dtype
        with pytest.raises(ValueError):
            _ = s.shape

    def test_scalar_signal_dtype_shape(self, tmp_path):
        s = create_signal(tmp_path, [(42, 1000), (43, 2000)])
        # Python ints may be materialized as numpy integer scalars
        assert s.dtype in (int, np.int64, np.int32)
        assert s.shape == ()

    def test_signal_view_meta_inherits_and_empty_view_raises(self, tmp_path):
        s = create_signal(tmp_path, [(1, 1000), (2, 2000), (3, 3000)])
        view = s[1:3]
        assert view.kind == Kind.NUMERIC
        empty = s[0:0]
        with pytest.raises(ValueError):
            _ = empty.dtype
        with pytest.raises(ValueError):
            _ = empty.shape

    def test_array_signal_dtype_shape(self, tmp_path):
        arr1 = np.array([1.0, 2.0], dtype=np.float32)
        arr2 = np.array([3.0, 4.0], dtype=np.float32)
        s = create_signal(tmp_path, [(arr1, 1000), (arr2, 2000)], name='arr.parquet')
        # dtype eq handles dtype('float32') vs np.float32
        assert s.dtype == np.float32
        assert s.shape == (2,)

    def test_tuple_signal_dtype_shape(self):
        ts = np.array([1000, 2000], dtype=np.int64)
        obj_vals = np.empty(2, dtype=object)
        obj_vals[0] = (np.array([1, 2, 3], dtype=np.int32), 5.0)
        obj_vals[1] = (np.array([4, 5, 6], dtype=np.int32), 6.0)
        sig = DummySignal(ts, obj_vals)
        assert sig.dtype == (np.int32, float)
        assert sig.shape == ((3,), ())

    def test_other_object_dtype_shape(self):
        ts = np.array([1000, 2000], dtype=np.int64)
        obj_vals = np.empty(2, dtype=object)
        obj_vals[0] = [1, 2, 3]
        obj_vals[1] = [4, 5, 6]
        sig = DummySignal(ts, obj_vals)
        assert sig.dtype is list
        assert sig.shape is None


class TestExtraTimelines:
    def test_simple_signal_writer_with_extra_timelines(self, tmp_path):
        """Test that SimpleSignalWriter stores extra timelines in separate columns."""
        fp = tmp_path / 'extra_timelines.parquet'
        with SimpleSignalWriter(fp) as w:
            w.append(10, Time(**{RECORDED_TIME: 1000}, producer=900, consumer=1100))
            w.append(20, Time(**{RECORDED_TIME: 2000}, producer=1900, consumer=2100))
            w.append(30, Time(**{RECORDED_TIME: 3000}, producer=2900, consumer=3100))

        table = pq.read_table(fp)
        assert {f'ts.{RECORDED_TIME}', 'value', 'ts.consumer', 'ts.producer'} == set(table.column_names)

        assert table[f'ts.{RECORDED_TIME}'].to_pylist() == [1000, 2000, 3000]
        assert table['value'].to_pylist() == [10, 20, 30]
        assert table['ts.producer'].to_pylist() == [900, 1900, 2900]
        assert table['ts.consumer'].to_pylist() == [1100, 2100, 3100]

    def test_simple_signal_empty_with_extra_timelines(self, tmp_path):
        """Test that empty signal writer with no appends doesn't create extra timeline columns."""
        fp = tmp_path / 'empty_extra.parquet'
        with SimpleSignalWriter(fp):
            pass

        table = pq.read_table(fp)
        assert {'value'} == set(table.column_names)
        assert len(table) == 0

    def test_inconsistent_timestamp_keys_raises(self, tmp_path):
        """Test that inconsistent timestamp keys across appends raises ValueError."""
        fp = tmp_path / 'inconsistent.parquet'
        with pytest.raises(ValueError, match='Timeline names must be consistent'):
            with SimpleSignalWriter(fp) as w:
                w.append(10, Time(**{RECORDED_TIME: 1000}, producer=900))
                w.append(20, Time(**{RECORDED_TIME: 2000}, producer=1900, consumer=2100))

    def test_missing_timestamp_after_first_raises(self, tmp_path):
        """Test that omitting timestamp after providing it first raises ValueError."""
        fp = tmp_path / 'missing.parquet'
        with pytest.raises(ValueError, match='Timeline names must be consistent'):
            with SimpleSignalWriter(fp) as w:
                w.append(10, Time(**{RECORDED_TIME: 1000}, producer=900))
                w.append(20, Time(**{RECORDED_TIME: 2000}))

    def test_adding_timestamp_after_none_raises(self, tmp_path):
        """Test that adding timestamp after first append without it raises ValueError."""
        fp = tmp_path / 'late_extra.parquet'
        with pytest.raises(ValueError, match='Timeline names must be consistent'):
            with SimpleSignalWriter(fp) as w:
                w.append(10, Time(**{RECORDED_TIME: 1000}))
                w.append(20, Time(**{RECORDED_TIME: 2000}, producer=1900))

    @pytest.mark.parametrize('chunk_size', [1, 2])
    @pytest.mark.parametrize('invalid', [{'world': 30}, {'world': 30, 'wall': 40, 'message': 50}])
    def test_timeline_names_remain_fixed_across_chunks(self, tmp_path, chunk_size, invalid):
        path = tmp_path / 'signal.parquet'
        with SimpleSignalWriter(path, chunk_size=chunk_size) as writer:
            writer.append(1, Time(world=10, wall=20))
            writer.append(2, Time(world=20, wall=30))
            with pytest.raises(ValueError, match='Timeline names must be consistent'):
                writer.append(3, Time(**invalid))
            writer.append(3, Time(world=30, wall=40))
        table = pq.read_table(path)
        assert table['ts.world'].to_pylist() == [10, 20, 30]
        assert table['ts.wall'].to_pylist() == [20, 30, 40]

    def test_invalid_timestamps_are_rejected_for_duplicate_values(self, tmp_path):
        with SimpleSignalWriter(tmp_path / 'signal.parquet') as writer:
            writer.append(1, Time(world=10, wall=20))
            with pytest.raises(ValueError, match='Timeline names must be consistent'):
                writer.append(1, Time(world=20))


def _make_signal(ts_sec, vals):
    """Create a DummySignal from timestamps in seconds and a 2D value array."""
    ts = (np.asarray(ts_sec, dtype=np.float64) * 1e9).astype(np.int64)
    return DummySignal(ts, np.asarray(vals, dtype=np.float64))


class TestDiff:
    def test_velocity_of_linear_is_constant(self):
        # f(t) = [t, 2t] → velocity = [1, 2]
        sig = _make_signal([0, 1, 2, 3, 4], [[0, 0], [1, 2], [2, 4], [3, 6], [4, 8]])
        vel = diff(sig, dt_sec=1.0, timelines=(RECORDED_TIME,))
        # Centered diff trims 1 from start; last point clamps so skip it
        vals = np.array(vel._values_at(np.arange(len(vel) - 1)))
        np.testing.assert_allclose(vals, [[1.0, 2.0]] * len(vals))

    def test_acceleration_of_quadratic_is_constant(self):
        # f(t) = [t²] → acceleration = [2]
        t = np.arange(7, dtype=np.float64)
        sig = _make_signal(t, (t**2).reshape(-1, 1))
        accel = diff(sig, dt_sec=1.0, order=2, timelines=(RECORDED_TIME,))
        # Trims 1 from start; last point clamps so skip it
        vals = np.array(accel._values_at(np.arange(len(accel) - 1)))
        np.testing.assert_allclose(vals, [[2.0]] * len(vals))

    def test_invalid_order_raises(self):
        sig = _make_signal([0, 1], [[0], [1]])
        with pytest.raises(ValueError, match='order'):
            diff(sig, dt_sec=1.0, order=3, timelines=(RECORDED_TIME,))


class TestNorm:
    def test_norm_2d(self):
        sig = _make_signal([0, 1, 2], [[3, 4], [6, 8], [0, 0]])
        n = norm(sig)
        vals = np.array(n._values_at(np.arange(3)))
        np.testing.assert_allclose(vals, [5.0, 10.0, 0.0])

    def test_norm_1d_is_abs(self):
        sig = _make_signal([0, 1, 2], [[-3], [0], [5]])
        n = norm(sig)
        vals = np.array(n._values_at(np.arange(3)))
        np.testing.assert_allclose(vals, [3.0, 0.0, 5.0])


@pytest.mark.parametrize('count', [0, 3])
def test_named_columns_and_empty_signal(tmp_path, count):
    path = tmp_path / 'named.parquet'
    with SimpleSignalWriter(path, chunk_size=1) as writer:
        for i in range(count):
            writer.append(i, Time(world=100 + i * 10, wall=1000 + i * 10))
    assert pq.read_schema(path).metadata[SIGNAL_VERSION_KEY] == SIGNAL_VERSION
    signal = SimpleSignal(path)
    assert signal.timelines == (('world', 'wall') if count else ())
    assert len(signal) == count
    if count:
        assert signal.time[Time(world=115)] == (1, Time(world=110, wall=1010))


def _column_codings(path) -> dict[str, tuple[str, tuple[str, ...]]]:
    row_group = pq.ParquetFile(path).metadata.row_group(0)
    columns = (row_group.column(i) for i in range(row_group.num_columns))
    return {c.path_in_schema: (c.compression, tuple(e for e in c.encodings if e != 'RLE')) for c in columns}


def test_a_signal_file_is_zstd_with_delta_times_and_split_float_values(tmp_path):
    path = tmp_path / 'vector.parquet'
    with SimpleSignalWriter(path) as writer:
        for i in range(5):
            writer.append(np.array([0.5 * i, -1.0 * i]), Time(world=100 + i, wall=1000 + i))
    assert _column_codings(path) == {
        'ts.world': ('ZSTD', ('DELTA_BINARY_PACKED',)),
        'ts.wall': ('ZSTD', ('DELTA_BINARY_PACKED',)),
        f'{VALUE_COLUMN}.list.element': ('ZSTD', ('BYTE_STREAM_SPLIT',)),
    }
    np.testing.assert_array_equal(SimpleSignal(path)[4][0], [2.0, -4.0])


@pytest.mark.parametrize(
    ('vector', 'encoding'), [([1, 2], 'DELTA_BINARY_PACKED'), ([True, False], 'PLAIN')], ids=['int', 'bool']
)
def test_a_vector_signal_encodes_its_leaf_by_the_leaf_type(tmp_path, vector, encoding):
    path = tmp_path / 'vector.parquet'
    with SimpleSignalWriter(path) as writer:
        writer.append(np.array(vector), Time(world=100))
    assert _column_codings(path)[f'{VALUE_COLUMN}.list.element'] == ('ZSTD', (encoding,))
    np.testing.assert_array_equal(SimpleSignal(path)[0][0], vector)


def test_a_text_signal_keeps_plain_values_under_zstd(tmp_path):
    path = tmp_path / 'text.parquet'
    with SimpleSignalWriter(path) as writer:
        for i, word in enumerate(['pick', 'place', 'pick']):
            writer.append(word, Time(world=100 + i))
    assert _column_codings(path)[VALUE_COLUMN] == ('ZSTD', ('PLAIN',))
    assert [value for value, _ in SimpleSignal(path)] == ['pick', 'place', 'pick']


def test_unnamed_legacy_file_queries(tmp_path):
    path = tmp_path / 'legacy.parquet'
    pq.write_table(pa.table({LEGACY_TIME_COLUMN: [100, 200], VALUE_COLUMN: [1, 2]}), path)
    signal = SimpleSignal(path)
    assert signal.timelines == (RECORDED_TIME,)
    assert signal.time[Time(**{RECORDED_TIME: 150})] == (1, Time(**{RECORDED_TIME: 100}))
    assert signal.bounds(RECORDED_TIME) == TimeBounds(100, 200)


class TestNamedTimelines:
    @pytest.fixture
    def signal(self):
        return DummySignal([[100, 900], [140, 950], [220, 1100]], [1, 2, 3], timelines=('A', 'B'))

    def test_point_lookup_and_name_order(self, signal):
        assert signal.time[Time(A=150)] == (2, Time(A=140, B=950))
        assert signal.time[Time(A=250, B=960)] == signal.time[Time(B=960, A=250)]
        assert signal.time[Time(A=250, B=960)] == (2, Time(A=140, B=950))
        with pytest.raises(KeyError):
            signal.time[Time(A=99)]
        with pytest.raises(KeyError):
            signal.time[Time(missing=100)]

    @pytest.mark.parametrize(
        'query',
        [
            {},
            {'A': 150},
            [{'A': 150}],
            [Time(A=100), {'A': 150}],
            slice({'A': 100}, Time(A=220), Time(A=50)),
            slice(Time(A=100), {'A': 220}, Time(A=50)),
            slice(Time(A=100), Time(A=220), {'A': 50}),
        ],
    )
    def test_queries_reject_dict_coordinates(self, signal, query):
        episode = EpisodeContainer({'signal': signal})
        for source in (signal, episode):
            with pytest.raises(TypeError, match='Time'):
                source.time[query]

    @pytest.mark.parametrize('query', [slice({'A': 100}, None), slice(None, {'A': 220})])
    def test_windows_reject_dict_coordinates(self, signal, query):
        with pytest.raises(TypeError, match='Time'):
            signal.time[query]

    def test_repeated_subset_selects_last_record(self):
        signal = DummySignal([[100, 1000], [200, 1000], [300, 1000]], [1, 2, 3], timelines=('A', 'B'))
        assert signal.time[Time(B=1000)] == (3, Time(A=300, B=1000))
        assert list(signal.timestamps(('B',))) == [Time(B=1000)] * 3

    def test_sampling_retains_unqueried_coordinates(self, signal):
        sampled = signal.time[Time(A=100) : Time(A=251) : Time(A=50)]
        assert list(sampled) == [
            (1, Time(A=100, B=900)),
            (2, Time(A=150, B=950)),
            (2, Time(A=200, B=950)),
            (3, Time(A=250, B=1100)),
        ]
        assert sampled.time[Time(B=950)] == (2, Time(A=200, B=950))
        assert signal.time[Time(A=150)] == (2, Time(A=140, B=950))

    @pytest.mark.parametrize(
        'queries',
        [
            [Time(A=150), Time(A=100)],
            [Time(A=150), Time(A=150)],
            [Time(A=150, B=950), Time(A=200, B=940)],
            [Time(A=150), Time(B=950)],
        ],
    )
    def test_invalid_sampling_grid(self, signal, queries):
        with pytest.raises(ValueError):
            signal.time[queries]

    def test_empty_selections(self, signal):
        assert len(signal.time[[]]) == 0
        for names in [(), ('A', 'A')]:
            with pytest.raises(ValueError):
                signal.timestamps(names)
            with pytest.raises(ValueError):
                signal.bounds(names)
        with pytest.raises(ValueError):
            signal.time[:]
        assert list(signal[:]) == list(signal)

    def test_window_projection_and_order(self, signal):
        assert list(signal.time[Time(A=150) : Time(A=230)]) == [(2, Time(A=150, B=950)), (3, Time(A=220, B=1100))]
        with pytest.raises(ValueError):
            signal.time[Time(A=150, B=1200) :]

    @pytest.mark.parametrize('timelines', [('A', 'B'), ('B', 'A')])
    @pytest.mark.parametrize(
        'start, stop, expected',
        [
            (Time(A=10, B=0), Time(A=25, B=25), [(2, Time(A=20, B=20))]),
            (Time(A=10, B=0), None, [(2, Time(A=20, B=20))]),
            (Time(A=10, B=0), Time(A=15, B=25), []),
            (Time(A=30, B=0), None, []),
        ],
    )
    def test_window_without_carry_respects_every_lower_bound(self, timelines, start, stop, expected):
        signal = DummySignal([[0, 10], [20, 20]], [1, 2], timelines=('A', 'B'))
        assert list(signal.time[start[timelines] : stop[timelines] if stop is not None else None]) == expected

    @pytest.mark.parametrize(
        'start, stop',
        [
            (Time(A=100, B=200), Time(A=200, B=100)),
            (Time(B=200, A=100), Time(B=100, A=200)),
            (Time(A=200, B=100), Time(A=100, B=200)),
            (Time(A=140, B=140), Time(A=100, B=100)),
            (Time(A=100, B=100), Time(A=100, B=100)),
            (Time(A=150, B=150), Time(A=150, B=150)),
            (Time(A=140), Time(A=100)),
        ],
    )
    @pytest.mark.parametrize('stepped', [False, True])
    def test_empty_time_intervals(self, start, stop, stepped):
        signal = DummySignal([[50, 50], [150, 150], [250, 250]], [1, 2, 3], timelines=('A', 'B'))
        step = Time(**dict.fromkeys(start, 10)) if stepped else None
        assert list(signal.time[start:stop:step]) == []

    def test_stepping_zero_coordinates_and_inclusive_end(self):
        signal = DummySignal([[100, 1000], [200, 1000]], [1, 2], timelines=('A', 'B'))
        assert list(
            signal.time[Time(A=100, B=1000) : Time(A=200, B=1000) : Time(A=50, B=0)].timestamps(('A', 'B'))
        ) == [Time(A=100, B=1000), Time(A=150, B=1000)]
        assert len(signal.time[Time(A=100, B=1000) :: Time(A=50, B=0)]) == 3
        for step in [Time(A=0), Time(A=-1)]:
            with pytest.raises(ValueError):
                signal.time[Time(A=100) :: step]

    def test_projection_bounds_and_readonly_rows(self, signal):
        bounds = signal.bounds(('B', 'A'))
        assert bounds.start == Time(B=900, A=100)
        assert bounds.finish == Time(B=1100, A=220)
        assert bounds.start.timelines == bounds.finish.timelines == ('B', 'A')
        times = signal.timestamps(('B', 'A'))
        assert times[0].timelines == ('B', 'A')
        with pytest.raises(TypeError):
            times[0]['A'] = 123
        assert signal[0][1] == Time(A=100, B=900)

    @pytest.mark.parametrize('image', [False, True])
    def test_single_name_bounds_and_timestamps(self, tmp_path, image):
        path = tmp_path / 'episode'
        value = np.zeros((16, 16, 3), dtype=np.uint8) if image else 1
        with DiskEpisodeWriter(path) as writer:
            writer.append('value', value, Time(world=100, wall=900))
            writer.append('value', value, Time(world=200, wall=950))
            writer.append('unrelated', 2, Time(tick=1))
        episode = DiskEpisode(path)
        signal = episode['value']
        expected = TimeBounds(Time(world=100), Time(world=200))
        for source in (signal, signal[:]):
            bounds = source.bounds('world')
            assert bounds.start == 100
            assert bounds.finish == 200
            assert tuple(bounds) == (100, 200)
            assert source.bounds(('world',)) == expected
            assert source.bounds(('world',)).start == expected.start
            assert source.bounds(('world',)).finish == expected.finish
            times = source.timestamps('world')
            assert list(times) == [100, 200]
            assert type(times[0]) is int
            assert times[-1] == 200
            assert list(times[:1]) == [100]
            assert list(source.timestamps(('world',))) == list(expected)
            assert list(source[:0].timestamps('world')) == []
            with pytest.raises(ValueError, match='empty'):
                source[:0].bounds('world')
            with pytest.raises(KeyError):
                source.bounds('missing')
            with pytest.raises(KeyError):
                source.timestamps('missing')
            for invalid in ('', '   '):
                with pytest.raises(ValueError):
                    source.bounds(invalid)
                with pytest.raises(ValueError):
                    source.timestamps(invalid)
        assert episode.bounds('world').start == 100
        assert episode.bounds('world').finish == 200
        assert episode.bounds(('world',)) == expected
        with pytest.raises(ValueError):
            episode.bounds('')

    def test_join_subset_and_conflicting_order(self, signal):

        other = DummySignal([[100, 1], [170, 2]], [4, 5], timelines=('A', 'C'))
        joined = Join(signal, other, timelines=('A',))
        assert joined.timelines == ('A',)
        assert list(joined) == [
            ((1, 4), Time(A=100)),
            ((2, 4), Time(A=140)),
            ((2, 5), Time(A=170)),
            ((3, 5), Time(A=220)),
        ]
        crossing = DummySignal([[100, 900], [180, 940]], [4, 5], timelines=('A', 'B'))
        for names in [('A', 'B'), ('B', 'A')]:
            with pytest.raises(ValueError):
                list(Join(signal, crossing, timelines=names))

    def test_episode_filters_and_common_grid(self, signal):

        other = DummySignal([[100, 1], [170, 2]], [4, 5], timelines=('A', 'C'))
        disjoint = DummySignal([[1]], [6], timelines=('D',))
        episode = EpisodeContainer({'left': signal, 'right': other, 'unrelated': disjoint, 'task': 'test'})
        assert episode.time[Time(A=150)] == {'left': 2, 'right': 4, 'task': 'test'}
        assert episode.time[Time(B=950)] == {'left': 2, 'task': 'test'}
        assert episode.time[Time(B=950, C=1)] == {'task': 'test'}
        assert episode.bounds(('A',)) == (Time(A=100), Time(A=220))
        samples = episode.time[Time(A=100) :: Time(A=50)]
        assert list(samples['left']) == [1, 2, 2]
        assert list(samples['right']) == [4, 4, 5]
        with pytest.raises(KeyError):
            episode.time[Time(A=99)]
        with pytest.raises(ValueError):
            episode.bounds(('missing',))

    @pytest.mark.parametrize('image', [False, True])
    def test_storage_roundtrip_and_order(self, tmp_path, image):

        path = tmp_path / 'episode'
        value = np.zeros((16, 16, 3), dtype=np.uint8) if image else 1
        with DiskEpisodeWriter(path) as writer:
            writer.append('value', value, Time(A=100, B=1000))
            writer.append('value', value, Time(B=1000, A=200))
            for invalid in [Time(A=200, B=1000), Time(A=300, B=999), Time(A=300), Time(A=300, B=1001, C=1)]:
                with pytest.raises(ValueError):
                    writer.append('value', value, invalid)
            writer.append('value', value, Time(A=200, B=1001))
        signal = DiskEpisode(path)['value']
        assert signal.timelines == ('A', 'B')
        assert list(signal.timestamps(signal.timelines)) == [
            Time(A=100, B=1000),
            Time(A=200, B=1000),
            Time(A=200, B=1001),
        ]
        assert signal.time[Time(A=200)][1] == Time(A=200, B=1001)
        schema = pq.read_schema(path / ('value.frames.parquet' if image else 'value.parquet'))
        assert schema.metadata[SIGNAL_VERSION_KEY] == SIGNAL_VERSION
        for name in ('ts.A', 'ts.B'):
            assert not schema.field(name).nullable

    def test_equal_values_still_enforce_coordinate_order(self, tmp_path):
        path = tmp_path / 'signal.parquet'
        with SimpleSignalWriter(path) as writer:
            writer.append(1, Time(A=100, B=1000))
            writer.append(1, Time(A=200, B=1000))
            with pytest.raises(ValueError):
                writer.append(2, Time(A=150, B=1001))
            writer.append(2, Time(A=200, B=1001))
        assert len(SimpleSignal(path)) == 3

    @pytest.mark.parametrize('chunk_size', [1, 2, 100])
    def test_equal_values_retain_every_timeline_coordinate(self, tmp_path, chunk_size):
        path = tmp_path / 'coordinates.parquet'
        times = [Time(A=100, B=1000), Time(A=200, B=1100), Time(A=300, B=1200)]
        with SimpleSignalWriter(path, chunk_size=chunk_size) as writer:
            for value, time in zip([1, 1, 2], times, strict=True):
                writer.append(value, time)
        signal = SimpleSignal(path)
        assert list(signal.timestamps(('A', 'B'))) == times
        assert signal.time[Time(A=250)] == (1, Time(A=200, B=1100))
        assert signal.time[Time(B=1150)] == (1, Time(A=200, B=1100))
        assert list(signal.time[[Time(A=150), Time(A=250)]].timestamps(('A', 'B'))) == [
            Time(A=150, B=1000),
            Time(A=250, B=1100),
        ]

    def test_legacy_columns_and_unknown_version(self, tmp_path):

        path = tmp_path / 'old.parquet'
        table = pa.table({LEGACY_TIME_COLUMN: [100, 200], VALUE_COLUMN: [1, 2], 'ts_ns.server': [50, 10]})
        pq.write_table(table.replace_schema_metadata({TIMELINE_METADATA_KEY: b'world'}), path)
        signal = SimpleSignal(path)
        assert signal.timelines == ('world',)
        assert signal.time[Time(world=150)] == (1, Time(world=100))
        pq.write_table(table.replace_schema_metadata({SIGNAL_VERSION_KEY: b'999'}), path)
        with pytest.raises(ValueError, match='Unsupported signal format'):
            _ = SimpleSignal(path).timelines


def test_scalar_timestamps_are_lazy(monkeypatch):
    signal = DummySignal([[100, 1], [100, 2], [200, 3]], [1, 2, 3], timelines=('world', 'tick'))
    reads = []

    def read_time(i):
        reads.append(i)
        return Time(world=[100, 100, 200][i])

    monkeypatch.setattr(signal, '_ts_at', lambda indices, timelines: LazySequence(range(3), read_time))
    times = signal.timestamps('world')
    tail = times[1:]
    assert len(times) == 3
    assert len(tail) == 2
    assert reads == []
    assert tail[0] == 100
    assert reads == [1]
    assert list(times) == [100, 100, 200]


def test_window_without_start_keeps_repeated_projected_coordinates():
    signal = DummySignal([[100, 1000], [200, 1000], [300, 1100]], [1, 2, 3], timelines=('A', 'B'))
    assert list(signal.time[: Time(B=1100)]) == [(1, Time(A=100, B=1000)), (2, Time(A=200, B=1000))]


def test_native_literal_names_and_integer_query_limits(tmp_path):
    names = ('server.wall', 'server/wall')
    times = [Time(**dict.fromkeys(names, value)) for value in [-(2**63), 2**63 - 2, 2**63 - 1]]
    path = tmp_path / 'limits.parquet'
    with SimpleSignalWriter(path, chunk_size=1) as writer:
        for value, ts in enumerate(times):
            writer.append(value, ts)
    signal = SimpleSignal(path)
    assert signal.timelines == names
    assert signal.bounds(names) == (times[0], times[-1])
    assert signal.time[times[1]] == (1, times[1])
    assert signal.time[Time(**dict.fromkeys(names, 2**100))] == (2, times[-1])
    with pytest.raises(KeyError):
        signal.time[Time(**dict.fromkeys(names, -(2**100)))]
