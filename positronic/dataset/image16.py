"""16-bit image signals: one-channel uint16 images, such as depth, kept as 16-bit PNGs in a Parquet signal file.

The file has the layout of a ``SimpleSignal`` file, with a binary value column that holds one PNG for each record. Its
schema metadata has ``VALUE_ENCODING_KEY`` set to ``PNG16``, so a reader knows to decode the values.
"""

from array import array
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from eval_vocabulary.episode import LEGACY_TIME_COLUMN, VALUE_COLUMN

from positronic.utils.lazy import LazySequence

from .signal import BackgroundFile, EncodeThread, IndicesLike, Signal, SignalWriter
from .time import Time, TimeBounds
from .vector import ParquetTimeIndex, parquet_write_options, stamp_columns, timestamp_table

VALUE_ENCODING_KEY = b'positronic.value_encoding'
PNG16 = b'png16'


def is_image16(data: object) -> bool:
    """True when ``data`` is a one-channel uint16 image."""
    return isinstance(data, np.ndarray) and data.dtype == np.uint16 and data.ndim == 2


def is_image16_file(path: Path) -> bool:
    """True when the Parquet signal file at ``path`` holds 16-bit images."""
    return (pq.read_schema(path).metadata or {}).get(VALUE_ENCODING_KEY) == PNG16


class Image16SignalWriter(SignalWriter[np.ndarray]):
    """Writer for a 16-bit image signal. A thread of the writer encodes each image and writes the file."""

    def __init__(self, filepath: Path, chunk_size: int = 64):
        """``chunk_size`` is the number of PNGs that the thread keeps before it writes them as one row group."""
        super().__init__()
        self.filepath = filepath
        self.chunk_size = chunk_size
        self._shape: tuple[int, ...] | None = None
        self._finished = False
        self._aborted = False
        self._thread: EncodeThread[tuple[np.ndarray, Time]] | None = None
        self._pngs: list[bytes] = []
        self._timestamps: dict[str, array] = {}
        self._file = BackgroundFile(filepath)
        self._writer: pq.ParquetWriter | None = None

    def append(self, data: np.ndarray, timestamps: Time) -> None:
        if self._finished:
            raise RuntimeError('Cannot append to a finished writer')
        if self._aborted:
            raise RuntimeError('Cannot append to an aborted writer')
        self._validate_timestamps(timestamps)
        if not is_image16(data):
            raise ValueError('Expected a 2-D uint16 array')
        if self._shape is None:
            self._shape = data.shape
        elif data.shape != self._shape:
            raise ValueError(f"Image shape {data.shape} doesn't match expected {self._shape}")
        if self._thread is not None and self._thread.error is not None:
            raise RuntimeError(f'Writing {self.filepath} failed') from self._thread.error

        if self._thread is None:
            self._thread = EncodeThread(f'encode:{self.filepath.name}', self._encode, self._finish)
        # The caller can reuse its buffer after ``append`` returns.
        self._thread.put((data.copy(), timestamps))
        self._last_time = timestamps

    def _encode(self, item: tuple[np.ndarray, Time]) -> None:
        image, timestamps = item
        encoded, png = cv2.imencode('.png', image)
        if not encoded:
            raise ValueError(f'OpenCV cannot encode a uint16 image of shape {image.shape} as a PNG')
        self._pngs.append(png.tobytes())
        if not self._timestamps:
            self._timestamps = stamp_columns(timestamps)
        for name, coordinate in timestamps.items():
            self._timestamps[name].append(coordinate)
        if len(self._pngs) >= self.chunk_size:
            self._write_pending()

    @staticmethod
    def _table(timestamps: Mapping[str, Sequence[int]], pngs: Sequence[bytes]) -> pa.Table:
        table = timestamp_table(timestamps).append_column(VALUE_COLUMN, pa.array(pngs, pa.binary()))
        return table.replace_schema_metadata({**table.schema.metadata, VALUE_ENCODING_KEY: PNG16})

    def _write_pending(self) -> None:
        pngs, timestamps = self._pngs, self._timestamps
        if not pngs:
            return
        self._pngs, self._timestamps = [], stamp_columns(timestamps)
        table = self._table(timestamps, pngs)
        if self._writer is None:
            self._writer = pq.ParquetWriter(self._file, table.schema, **parquet_write_options(table.schema))
        self._writer.write_table(table)
        self._file.raise_error()

    def _finish(self) -> None:
        self._write_pending()
        self._close_file()
        self._file.raise_error()

    def _close_file(self) -> None:
        if self._writer is not None:
            self._writer.close()
        self._file.close()

    def _stop(self) -> Exception | None:
        if self._thread is None:
            return None
        thread, self._thread = self._thread, None
        thread.stop()
        return thread.error

    def __exit__(self, exc_type, exc, tb) -> None:
        """Finalize the file on context exit (even on exceptions)."""
        if self._finished or self._aborted:
            return
        self._finished = True
        error = self._stop()
        if error is not None:
            self._close_file()
            raise RuntimeError(f'Writing {self.filepath} failed') from error
        if self._writer is None:
            table = self._table(self._timestamps, [])
            pq.write_table(table, self.filepath, **parquet_write_options(table.schema))

    def abort(self) -> None:
        """Abort writing and remove any partial output file."""
        if self._aborted:
            return
        if self._finished:
            raise RuntimeError('Cannot abort a finished writer')
        self._stop()
        self._close_file()
        self._writer = None
        self.filepath.unlink(missing_ok=True)
        self._aborted = True


class Image16Signal(Signal[np.ndarray]):
    """Reader for a 16-bit image signal. It decodes each image when it is read."""

    def __init__(self, filepath: Path):
        self.filepath = filepath
        self._time_index = ParquetTimeIndex(filepath, LEGACY_TIME_COLUMN)
        self._pngs: pa.ChunkedArray | None = None

    @property
    def timelines(self) -> tuple[str, ...]:
        return self._time_index.timelines

    def __len__(self) -> int:
        return len(self._time_index)

    def _bounds(self, timelines: tuple[str, ...]) -> TimeBounds[Time]:
        return self._time_index.bounds(timelines)

    def _ts_at(self, indices: IndicesLike, timelines: tuple[str, ...]) -> Sequence[Time]:
        return self._time_index.read(indices, timelines)

    def _search_ts(self, queries: Sequence[Time]) -> Sequence[int] | np.ndarray:
        return self._time_index.search(queries)

    def _decode(self, row: int) -> np.ndarray:
        pngs = self._pngs
        if pngs is None:
            pngs = self._pngs = pq.read_table(self.filepath, columns=[VALUE_COLUMN])[VALUE_COLUMN]
        png = pngs[row].as_py()
        image = None if png is None else cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f'Row {row} of {self.filepath} holds no 16-bit PNG')
        return image

    def _values_at(self, indices: IndicesLike) -> Sequence[np.ndarray]:
        rows = range(*indices.indices(len(self))) if isinstance(indices, slice) else [int(i) for i in indices]
        return LazySequence(rows, self._decode)
