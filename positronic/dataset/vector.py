import copy
from array import array
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from functools import cached_property
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from eval_vocabulary.episode import LEGACY_TIME_COLUMN, TIMELINE_METADATA_KEY, TIMESTAMP_COLUMN_PREFIX, VALUE_COLUMN
from eval_vocabulary.timeline import RECORDED_TIME as RECORDED_TIME

from .signal import IndicesLike, Signal, SignalWriter
from .time import Time, TimeArray, TimeBounds, search_timestamps, validate_timeline

T = TypeVar('T')


SIGNAL_VERSION_KEY = b'positronic.signal_version'
SIGNAL_VERSION = b'2'
DEFAULT_CHUNK_SIZE = 10_000


def stamp_columns(timelines: Iterable[str]) -> dict[str, array]:
    """An empty column of int64 times for each of ``timelines``, for a writer to append its pending rows to."""
    # An array holds no object for each row, so a collector pass and the table build do not visit the rows.
    return {name: array('q') for name in timelines}


def timestamp_table(columns: Mapping[str, Sequence[int]]) -> pa.Table:
    fields = [pa.field(TIMESTAMP_COLUMN_PREFIX + name, pa.int64(), nullable=False) for name in columns]
    schema = pa.schema(fields, metadata={SIGNAL_VERSION_KEY: SIGNAL_VERSION})
    arrays = {TIMESTAMP_COLUMN_PREFIX + name: np.asarray(values, dtype=np.int64) for name, values in columns.items()}
    return pa.table(arrays, schema=schema)


def parquet_write_options(schema: pa.Schema) -> dict[str, Any]:
    """zstd-3, delta-coded integer columns and byte-split float columns: what each signal file is written with.

    A reader needs Parquet's DELTA_BINARY_PACKED and BYTE_STREAM_SPLIT encodings and the zstd codec.
    """
    encodings = {}
    for field in schema:
        # pyarrow applies an encoding to the leaf column only, and ignores it on a list.
        column, leaf = field.name, field.type
        while pa.types.is_list(leaf):
            column, leaf = f'{column}.list.element', leaf.value_type
        if pa.types.is_integer(leaf):
            encodings[column] = 'DELTA_BINARY_PACKED'
        elif pa.types.is_floating(leaf):
            encodings[column] = 'BYTE_STREAM_SPLIT'
    return {'compression': 'zstd', 'compression_level': 3, 'use_dictionary': False, 'column_encoding': encodings}


class ParquetTimeIndex:
    """Named timestamp columns and footer bounds for native and legacy signal files."""

    def __init__(self, path: Path, legacy_column: str):
        self._path = path
        self._legacy_column = legacy_column
        self._loaded: dict[str, np.ndarray] = {}

    @cached_property
    def _file(self) -> pq.ParquetFile:
        return pq.ParquetFile(self._path)

    def __getstate__(self) -> dict:
        # An open `ParquetFile` does not pickle. The copy opens its own on first use.
        return {name: value for name, value in self.__dict__.items() if name != '_file'}

    @cached_property
    def _columns(self) -> dict[str, str]:
        schema = self._file.schema_arrow
        metadata = schema.metadata or {}
        version = metadata.get(SIGNAL_VERSION_KEY)
        if version is None:
            name = metadata.get(TIMELINE_METADATA_KEY, RECORDED_TIME.encode()).decode()
            validate_timeline(name)
            if self._legacy_column not in schema.names:
                raise ValueError(f'Missing legacy timestamp column {self._legacy_column!r}')
            return {name: self._legacy_column}
        if version != SIGNAL_VERSION:
            raise ValueError(f'Unsupported signal format version: {version!r}')
        columns = {}
        for field in schema:
            if field.name.startswith(TIMESTAMP_COLUMN_PREFIX):
                name = field.name[len(TIMESTAMP_COLUMN_PREFIX) :]
                validate_timeline(name)
                if field.type != pa.int64() or field.nullable:
                    raise ValueError('Timeline columns must be non-null int64')
                if name in columns:
                    raise ValueError(f'Duplicate timeline: {name!r}')
                columns[name] = field.name
        if not columns and len(self):
            raise ValueError('A nonempty signal must declare timelines')
        return columns

    @property
    def timelines(self) -> tuple[str, ...]:
        return tuple(self._columns)

    def __len__(self) -> int:
        return self._file.metadata.num_rows

    def _load(self, timelines: tuple[str, ...]) -> None:
        names = [self._columns[name] for name in timelines if name not in self._loaded]
        if names:
            table = self._file.read(columns=names)
            for name in timelines:
                if name not in self._loaded:
                    column = table[self._columns[name]]
                    if column.null_count:
                        raise ValueError(f'Null coordinate on timeline {name!r}')
                    values = column.to_numpy()
                    if np.any(values[1:] < values[:-1]):
                        raise ValueError(f'Timeline {name!r} is not non-decreasing')
                    self._loaded[name] = values

    def read(self, indices: IndicesLike, timelines: tuple[str, ...]) -> TimeArray:
        self._load(timelines)
        if not isinstance(indices, slice):
            indices = np.asarray(indices, dtype=np.int64)
        values = np.column_stack([self._loaded[name][indices] for name in timelines])
        return TimeArray(timelines, values)

    def search(self, queries: Sequence[Time]) -> np.ndarray:
        if not len(queries):
            return np.empty(0, dtype=np.int64)
        self._load(queries[0].timelines)
        return search_timestamps(self._loaded, queries)

    def bounds(self, timelines: tuple[str, ...]) -> TimeBounds[Time]:
        if not len(self):
            raise ValueError('Signal is empty')
        metadata = self._file.metadata
        groups = [metadata.row_group(i) for i in range(metadata.num_row_groups) if metadata.row_group(i).num_rows]
        first, last = {}, {}
        for name in timelines:
            column_name = self._columns[name]
            column_index = next(
                i for i in range(groups[0].num_columns) if groups[0].column(i).path_in_schema == column_name
            )
            low = groups[0].column(column_index).statistics
            high = groups[-1].column(column_index).statistics
            if low is not None and high is not None and low.has_min_max and high.has_min_max:
                first[name], last[name] = int(low.min), int(high.max)
            else:
                # Parquet statistics are optional; read only this coordinate when absent.
                ends = self.read([0, len(self) - 1], (name,))
                first[name], last[name] = ends[0][name], ends[1][name]
        return TimeBounds(Time(**first), Time(**last))


class SimpleSignal(Signal[T]):
    """Scalar/vector Parquet signal with independent lazy timestamp and value reads."""

    def __init__(self, filepath: Path):
        self.filepath = filepath
        self._time_index = ParquetTimeIndex(filepath, LEGACY_TIME_COLUMN)
        self._values: np.ndarray | None = None

    @property
    def timelines(self) -> tuple[str, ...]:
        return self._time_index.timelines

    def __len__(self) -> int:
        return len(self._time_index)

    def _bounds(self, timelines: tuple[str, ...]) -> TimeBounds[Time]:
        return self._time_index.bounds(timelines)

    def _ts_at(self, indices: IndicesLike, timelines: tuple[str, ...]) -> Sequence[Time]:
        return self._time_index.read(indices, timelines)

    def _values_at(self, indices: IndicesLike) -> Sequence[T]:
        if self._values is None:
            values = pq.read_table(self.filepath, columns=[VALUE_COLUMN])[VALUE_COLUMN].to_numpy()
            if values.dtype == object and len(values) and isinstance(values[0], np.ndarray):
                values = np.stack(values)
            self._values = values
        return cast(Sequence[T], self._values[indices])

    def _search_ts(self, queries: Sequence[Time]) -> Sequence[int] | np.ndarray:
        return self._time_index.search(queries)


class SimpleSignalWriter(SignalWriter[T]):
    """Parquet-based writer for scalar and vector Signals.

    Writes data in chunks to parquet file for memory efficiency.
    Enforces a consistent shape and strictly increasing timestamps. A later value takes the dtype of the first value
    when both are numbers of one kind (``_cast_within_kind``); any other change of type raises.
    Supports scalars and fixed-size vectors/arrays.
    """

    _FLOAT_AND_INTEGER_KINDS = 'fiu'

    def __init__(
        self, filepath: Path, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_writer: ThreadPoolExecutor | None = None
    ):
        """Initialize Signal writer to save data to a parquet file.

        Args:
            filepath: Path to the output parquet file
            chunk_size: Number of records to accumulate before writing a chunk
            chunk_writer: Writes each full chunk, so ``append`` does not wait for the disk. A failed write raises
                on a later ``append`` or on close. None writes the chunk in ``append``.
        """
        super().__init__()
        self.filepath = filepath
        self.chunk_size = chunk_size
        self._writer: pq.ParquetWriter | None = None
        self._timestamps: dict[str, array] = {}
        self._values: list[object] = []
        self._finished = False
        self._aborted = False
        self._expected_shape = None
        self._expected_dtype = None
        self._chunk_writer = chunk_writer
        self._chunk_in_flight: Future[None] | None = None

    def _flush_chunk(self) -> None:
        if not self._values:
            return
        self._wait_for_chunk()
        timestamps, values = self._timestamps, self._values
        if self._chunk_writer is None:
            self._write_chunk(timestamps, values)
        else:
            self._chunk_in_flight = self._chunk_writer.submit(self._write_chunk, timestamps, values)
        self._timestamps, self._values = stamp_columns(timestamps), []

    def _write_chunk(self, timestamps: Mapping[str, Sequence[int]], values: Sequence[object]) -> None:
        table = timestamp_table(timestamps).append_column(VALUE_COLUMN, pa.array(values))
        if self._writer is None:
            self._writer = pq.ParquetWriter(self.filepath, table.schema, **parquet_write_options(table.schema))
        self._writer.write_table(table)

    def _wait_for_chunk(self) -> None:
        if self._chunk_in_flight is not None:
            self._chunk_in_flight.result()

    @classmethod
    def _cast_within_kind(cls, value: Any, target: np.dtype) -> np.ndarray:
        """``value`` as an array of ``target``, the dtype that the first value of a signal fixed.

        A float casts to a float, and an integer to an integer of the same signedness. So a source that sends float32
        and float64 in turn records one dtype. Any other pair raises ``ValueError``, as does an integer outside
        ``target``.
        """
        given = np.asarray(value)
        if target.kind not in cls._FLOAT_AND_INTEGER_KINDS or given.dtype.kind != target.kind:
            found = value.dtype if isinstance(value, np.ndarray) else type(value)
            raise ValueError(f"Data type {found} doesn't match expected type {target}")
        cast_value = given.astype(target)
        if target.kind != 'f' and not np.array_equal(cast_value, given):
            raise ValueError(f'Data {value} is outside expected type {target}')
        return cast_value

    @classmethod
    def _cast_scalar_within_kind(cls, value: Any, expected: type) -> Any:
        """``value`` as an ``expected``, the type that the first scalar of a signal fixed.

        The cast follows the rule of ``_cast_within_kind``."""
        if not issubclass(expected, int | float | np.number):
            raise ValueError(f"Data type {type(value)} doesn't match expected type {expected}")
        return expected(cls._cast_within_kind(value, np.dtype(expected)).item())

    def _normalize_value(self, data: T) -> object:
        value: Any = data
        if isinstance(value, pa.Array):
            value = value.to_numpy()
        elif isinstance(value, list | tuple):
            value = np.array(value)
        elif isinstance(value, memoryview):
            value = bytes(value)
        # The chunk converts after `append` returns, so keep a copy the caller cannot change.
        value = copy.deepcopy(value)

        if isinstance(value, np.ndarray):
            if self._expected_shape is None:
                if self._expected_dtype is not None:
                    raise ValueError(f"Data shape {value.shape} doesn't match expected scalar {self._expected_dtype}")
                self._expected_shape = value.shape
                self._expected_dtype = value.dtype
            else:
                if value.shape != self._expected_shape:
                    raise ValueError(f"Data shape {value.shape} doesn't match expected shape {self._expected_shape}")
                if value.dtype != self._expected_dtype:
                    value = self._cast_within_kind(value, np.dtype(self._expected_dtype))
        else:
            if self._expected_dtype is None:
                self._expected_dtype = type(value)
            elif self._expected_shape is not None:
                raise ValueError(f"Data type {type(value)} doesn't match expected dtype {self._expected_dtype}")
            elif type(value) is not self._expected_dtype:
                value = self._cast_scalar_within_kind(value, self._expected_dtype)
        return value

    def append(self, data: T, timestamps: Time) -> None:
        if self._finished:
            raise RuntimeError('Cannot append to a finished writer')
        if self._aborted:
            raise RuntimeError('Cannot append to an aborted writer')
        if self._chunk_in_flight is not None and self._chunk_in_flight.done():
            self._wait_for_chunk()

        self._validate_timestamps(timestamps)
        value = self._normalize_value(data)

        self._last_time = timestamps
        if not self._timestamps:
            self._timestamps = stamp_columns(timestamps)

        self._values.append(value)
        for name, coordinate in timestamps.items():
            self._timestamps[name].append(coordinate)

        if len(self._values) >= self.chunk_size:
            self._flush_chunk()

    def __exit__(self, exc_type, exc, tb) -> None:
        """Finalize the file on context exit (even on exceptions)."""
        if self._finished or self._aborted:
            return
        try:
            self._flush_chunk()
            self._wait_for_chunk()
        finally:
            if self._writer:
                self._writer.close()
            else:
                table = timestamp_table(self._timestamps).append_column(VALUE_COLUMN, pa.array([], type=pa.int64()))
                pq.write_table(table, self.filepath, **parquet_write_options(table.schema))
        self._finished = True

    def abort(self) -> None:
        """Abort writing and remove any partial output file."""
        if self._aborted:
            return
        if self._finished:
            raise RuntimeError('Cannot abort a finished writer')

        if self._chunk_in_flight is not None:
            # The file goes, so a failed write does not stop the abort.
            wait((self._chunk_in_flight,))
        if self._writer is not None:
            self._writer.close()
        self._writer = None

        if self.filepath.exists():
            self.filepath.unlink()

        self._aborted = True
