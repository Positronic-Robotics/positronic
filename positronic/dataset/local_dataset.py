from __future__ import annotations

import fcntl
import json
import os
import platform
import shutil
import sys
import time
import uuid
import weakref
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from functools import lru_cache, partial
from importlib import metadata as importlib_metadata
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pos3
from eval_vocabulary.episode import META_FILE, SIGNAL_FILE_SUFFIX, STATIC_FILE

from positronic.keys import FRAMES_INDEX_SUFFIX
from positronic.utils.git import get_package_git_state
from positronic.utils.lazy import LazyDict

from .dataset import ConcatDataset, Dataset, DatasetWriter
from .edits import EDITS_FILE, EditedDataset
from .episode import (
    EPISODE_SCHEMA_VERSION,
    META_CREATED_TS_NS,
    META_PATH,
    META_UID,
    META_WRITER_VIDEO_ENCODER,
    SIGNAL_FACTORY_T,
    Episode,
    EpisodeWriter,
    _is_valid_static_value,
    _static_decode_hook,
    _StaticEncoder,
)
from .image16 import Image16Signal, Image16SignalWriter, is_image16, is_image16_file
from .signal import Signal
from .time import Time
from .vector import SimpleSignal, SimpleSignalWriter
from .video import DEFAULT_VIDEO_ENCODER, FrameSize, VideoEncoder, VideoSignal, VideoSignalWriter

UNFINISHED_MARKER = '.unfinished'


def sync_recording_dir(output_dir: str) -> Path:
    """Mirror the directory a run records into, and return its local path."""
    # The remote side can hold keys this run never downloaded: another writer's episodes, or edits appended since.
    # So the mirror deletes no remote key. With no remote delete, an uploaded `.unfinished` outlives the local one
    # and hides the finished episode, and a stale `edits.jsonl` overwrites the newer remote one, so neither uploads.
    return pos3.sync(
        output_dir, sync_on_error=True, delete_remote=False, upload_exclude=[UNFINISHED_MARKER, EDITS_FILE]
    )


def _is_numeric_dir(p: Path) -> bool:
    """Return True if path is a directory named as zero-padded 12-digit number."""
    name = p.name
    return p.is_dir() and name.isdigit() and len(name) == 12


def _ensure_block_dir(root: Path, episode_id: int) -> Path:
    block_start = (episode_id // 1000) * 1000
    block_dir = root / f'{block_start:012d}'
    block_dir.mkdir(parents=True, exist_ok=True)
    return block_dir


def _mark_unfinished(path: Path) -> None:
    marker = path / UNFINISHED_MARKER
    marker.write_text('unfinished', encoding='utf-8')


def _clear_unfinished(path: Path) -> None:
    marker = path / UNFINISHED_MARKER
    with suppress(FileNotFoundError):
        marker.unlink()


@lru_cache(maxsize=1)
def _cached_env_writer_info() -> dict:
    info = {'python': sys.version.split(' ')[0], 'platform': platform.platform()}
    try:
        info['version'] = importlib_metadata.version('positronic')
    except Exception:
        info['version'] = ''
    git_state = get_package_git_state('positronic')
    if git_state is not None:
        info['git'] = git_state
    return info


class DiskEpisodeWriter(EpisodeWriter):
    """Writer for recording episode data containing multiple signals."""

    def __init__(
        self,
        directory: Path,
        *,
        on_close: Callable[[DiskEpisodeWriter], None] | None = None,
        created_ts_ns: int | None = None,
        uid: str | None = None,
        video_encoder: VideoEncoder = DEFAULT_VIDEO_ENCODER,
        video_frame_sizes: Mapping[str, FrameSize] = MappingProxyType({}),
    ) -> None:
        """Initialize episode writer.

        Args:
            directory: Directory to write episode data to (must not exist)
            on_close: Optional callback invoked after successful episode close
            created_ts_ns: Optional creation timestamp (defaults to current time).
                Use this to preserve original creation time during migration.
            uid: Optional episode identity (defaults to a fresh uuid4 hex).
                Use this to preserve identity when copying an existing recording.
            video_encoder: The encoder for video signals.
            video_frame_sizes: The frame size of each video signal whose encoder opens here, before its first frame.
                A signal whose first frame has another size opens a new encoder.
        """
        self._path = directory
        assert not self._path.exists(), f'Writing to existing directory {self._path}'
        # Create the episode directory for output files
        self._path.mkdir(parents=True, exist_ok=False)
        _mark_unfinished(self._path)

        self._writers: dict[str, SimpleSignalWriter | VideoSignalWriter | Image16SignalWriter] = {}
        self._chunk_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'chunks:{directory.name}')
        # Video writers with an open encoder, until the first frame of their signal
        self._waiting: dict[str, VideoSignalWriter] = {}
        # Accumulated static items to be stored in a single static.json
        self._static_items: dict[str, Any] = {}
        self._finished = False
        self._aborted = False
        self._on_close = on_close
        self._video_encoder = video_encoder

        # Write system metadata immediately
        # NB: falsy created_ts_ns (including 0) defaults to current time — epoch 0 is not a valid episode timestamp
        self._meta = {
            'schema_version': EPISODE_SCHEMA_VERSION,
            META_UID: uid or uuid.uuid4().hex,
            META_CREATED_TS_NS: created_ts_ns or time.time_ns(),
        }
        self._meta['writer'] = {
            **_cached_env_writer_info(),
            'name': f'{self.__class__.__module__}.{self.__class__.__qualname__}',
            META_WRITER_VIDEO_ENCODER: repr(video_encoder),
        }
        self._meta[META_PATH] = str(self._path.resolve(strict=True))

        try:
            for name, frame_size in video_frame_sizes.items():
                writer = self._waiting[name] = self._video_writer(name)
                writer.open_encoder(frame_size)
        except Exception:
            self.abort()
            raise

    @property
    def path(self) -> Path:
        return self._path

    @property
    def video_frame_sizes(self) -> dict[str, FrameSize]:
        """The frame size of each video signal that got a frame."""
        return {
            name: frame_size
            for name, writer in self._writers.items()
            if isinstance(writer, VideoSignalWriter) and (frame_size := writer.frame_size) is not None
        }

    @staticmethod
    def _is_video_frame(data: Any) -> bool:
        return isinstance(data, np.ndarray) and data.dtype == np.uint8 and data.ndim == 3 and data.shape[2] == 3

    def _video_writer(self, signal_name: str) -> VideoSignalWriter:
        video_path = self._path / f'{signal_name}.mp4'
        frames_index = self._path / f'{signal_name}{FRAMES_INDEX_SUFFIX}{SIGNAL_FILE_SUFFIX}'
        return VideoSignalWriter(video_path, frames_index, self._video_encoder)

    def append(self, signal_name: str, data: Any, timestamps: Time) -> None:
        """Append data to a named signal.

        Args:
            signal_name: Name of the signal to append to
            data: Data to append
            timestamps: All of this signal's named integer coordinates.
        """
        if self._finished:
            raise RuntimeError(f'Cannot append to a finished writer {self._path}')
        if self._aborted:
            raise RuntimeError(f'Cannot append to an aborted writer {self._path}')
        if signal_name in self._static_items:
            raise ValueError(f"Static item '{signal_name}' already set for this episode {self._path}")

        if signal_name in self._writers:
            self._writers[signal_name].append(data, timestamps)
            return
        # Each signal is a file of the episode directory.
        if Path(signal_name).name != signal_name:
            raise ValueError(f"Signal name '{signal_name}' is not a file name")

        writer = self._waiting.pop(signal_name, None)
        if writer is not None and not (self._is_video_frame(data) and data.shape[:2] == writer.frame_size):
            writer.abort()
            writer = None
        if writer is None:
            if self._is_video_frame(data):
                writer = self._video_writer(signal_name)
            elif is_image16(data):
                writer = Image16SignalWriter(self._path / f'{signal_name}{SIGNAL_FILE_SUFFIX}')
            else:
                writer = SimpleSignalWriter(
                    self._path / f'{signal_name}{SIGNAL_FILE_SUFFIX}', chunk_writer=self._chunk_writer
                )

        try:
            writer.append(data, timestamps)
        except Exception:
            writer.abort()
            raise
        self._writers[signal_name] = writer

    def set_static(self, name: str, data: Any) -> None:
        """Set a static (non-time-varying) item by key for this episode.

        All static items are persisted together into a single 'static.json'.

        Args:
            name: The key name for the static item
            data: JSON-serializable value to store

        Raises:
            ValueError: If the key has already been set or value not serializable
        """
        if self._finished:
            raise RuntimeError('Cannot set static on a finished writer')
        if self._aborted:
            raise RuntimeError('Cannot set static on an aborted writer')
        if name in self._writers:
            raise ValueError(f"Signal '{name}' already exists for this episode")

        if name in self._static_items:
            raise ValueError(f"Static item '{name}' already set for this episode")

        # Validate restricted JSON structure
        if not _is_valid_static_value(data):
            raise ValueError(
                f'Static item must be JSON-serializable: null, or dict/list over numbers and strings, '
                f'but got {name}\n{data=!r}'
            )
        self._static_items[name] = data

    def __exit__(self, exc_type, exc, tb) -> None:
        """Finalize all signal writers and persist static items on context exit."""
        if exc_type is not None and not self._aborted:
            with suppress(Exception):
                self.abort()
            return

        with self._chunk_writer:
            self._abort_waiting()
            for writer in self._writers.values():
                try:
                    writer.__exit__(exc_type, exc, tb)
                except Exception:
                    if exc is None:
                        raise

        if self._aborted:
            return
        self._finished = True

        # Write all static items into a single static.json
        episode_json = self._path / STATIC_FILE
        if self._static_items or not episode_json.exists():
            with episode_json.open('w', encoding='utf-8') as f:
                json.dump(self._static_items, f, indent=2, cls=_StaticEncoder)

        with (self._path / META_FILE).open('w', encoding='utf-8') as f:
            json.dump(self._meta, f, indent=2)

        _clear_unfinished(self._path)

        if exc_type is None and self._on_close is not None:
            self._on_close(self)

    def abort(self) -> None:
        """Abort writing: close resources and remove episode directory."""
        if self._aborted:
            return
        if self._finished:
            raise RuntimeError('Cannot abort a finished writer')

        with self._chunk_writer:
            self._abort_waiting()
            for w in list(self._writers.values()):
                w.abort()

        shutil.rmtree(self._path, ignore_errors=True)
        self._aborted = True

    def _abort_waiting(self) -> None:
        """Close each open encoder whose signal got no frame. Such a signal leaves no file."""
        for writer in self._waiting.values():
            writer.abort()
        self._waiting.clear()

    @property
    def meta(self) -> dict:
        """Metadata for the episode, known at the time of request."""
        return self._meta.copy()


def _parquet_signal(path: Path) -> Signal[Any]:
    return Image16Signal(path) if is_image16_file(path) else SimpleSignal(path)


class DiskEpisode(Episode):
    """Reader for episode data containing multiple signals.

    An Episode represents a collection of signals recorded together,
    typically during a single robotic episode or data collection session.
    Each signal declares its own set of timelines.
    """

    def __init__(self, directory: Path) -> None:
        """Initialize episode reader from a directory (lazy).

        - Defers loading of signal data, static items, and meta until accessed.
        - Prepares lightweight factories for signals discovered on disk.
        """
        if (directory / UNFINISHED_MARKER).exists():
            raise ValueError(f'Cannot read unfinished episode at {directory}')
        self._dir = directory
        # WeakValueDictionary: signals are recreated from factories on demand, so caching
        # them strongly would leak resources (e.g. VideoSignal holds an open av.Container).
        # With weak refs, signals stay alive while callers hold them and get GC'd otherwise.
        self._signals: weakref.WeakValueDictionary[str, Signal[Any]] = weakref.WeakValueDictionary()
        self._signal_factories: dict[str, SIGNAL_FACTORY_T] = {}
        self._static: dict[str, Any] | None = None
        self._meta: dict[str, Any] | None = None

        # Discover available signal files but do not instantiate readers yet
        used_names: set[str] = set()
        for video_file in self._dir.glob('*.mp4'):
            name = video_file.stem
            frames_idx = self._dir / f'{name}{FRAMES_INDEX_SUFFIX}{SIGNAL_FILE_SUFFIX}'
            if not frames_idx.exists():
                raise ValueError(f'Video file {video_file} has no frames index {frames_idx}')
            self._signal_factories[name] = partial(VideoSignal, video_file, frames_idx)
            used_names.add(name)

        for file in self._dir.glob(f'*{SIGNAL_FILE_SUFFIX}'):
            fname = file.name
            if fname.endswith(f'{FRAMES_INDEX_SUFFIX}{SIGNAL_FILE_SUFFIX}'):
                continue
            key = fname[: -len(SIGNAL_FILE_SUFFIX)]
            if key in used_names:
                continue
            self._signal_factories[key] = partial(_parquet_signal, file)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(path={str(self._dir)!r})'

    # ---- lazy loaders ----
    def _ensure_signal(self, name: str) -> Signal[Any]:
        if name in self._signals:
            return self._signals[name]
        if name not in self._signal_factories:
            raise KeyError(name)
        factory = self._signal_factories[name]
        sig = factory()
        self._signals[name] = sig
        return sig

    def _iter_signals(self):
        for name in self._signal_factories.keys():
            yield name, self._ensure_signal(name)

    @property
    def _static_data(self) -> dict[str, Any]:
        if self._static is None:
            self._static = {}
            ep_json = self._dir / STATIC_FILE
            if ep_json.exists():
                with ep_json.open('r', encoding='utf-8') as f:
                    data = json.load(f, object_hook=_static_decode_hook)
                if isinstance(data, dict):
                    self._static.update(data)
                else:
                    raise ValueError('static.json must contain a JSON object (mapping)')
        return self._static

    def __iter__(self) -> Iterator[str]:
        yield from self._signal_factories.keys()
        yield from self._static_data.keys()

    def __len__(self) -> int:
        return len(self._signal_factories) + len(self._static_data)

    def __getitem__(self, name: str) -> Signal[Any] | Any:
        """Get an item (dynamic Signal or static value) by name.

        Args:
            name: Name of the item to retrieve

        Returns:
            - Signal[Any]: if the name corresponds to a dynamic signal
            - Any: the static value itself if the name corresponds to a static item

        Raises:
            KeyError: If name is not found in the episode
        """
        if name in self._signal_factories:
            return self._ensure_signal(name)
        if name in self._static_data:
            return self._static_data[name]
        available = list(self._signal_factories.keys()) + list(self._static_data.keys())
        raise KeyError(f"'{name}' not found in episode {self._dir}. Available keys: {', '.join(available)}")

    def _compute_size_mb(self) -> float:
        """Compute total size of episode directory in MB."""
        size_bytes = 0
        with suppress(OSError):
            for entry in self._dir.rglob('*'):
                if entry.is_file():
                    size_bytes += entry.stat().st_size
        return size_bytes / (1024 * 1024)

    @property
    def meta(self) -> dict:
        if self._meta is None:
            meta: dict[str, Any] = {}
            meta_json = self._dir / META_FILE
            if meta_json.exists():
                with meta_json.open('r', encoding='utf-8') as f:
                    try:
                        meta_data = json.load(f)
                        if isinstance(meta_data, dict):
                            meta.update(meta_data)
                    except Exception:
                        pass

            # Legacy files may carry an unnamed duration cache; bounds come from named signal coordinates.
            meta.pop('duration_ns', None)

            # Episodes without a stamped uid derive a stable identity from the recording timestamp,
            # which is immutable and travels with the episode across copies
            if META_UID not in meta and META_CREATED_TS_NS in meta:
                meta[META_UID] = f'ts-{meta[META_CREATED_TS_NS]}'

            meta[META_PATH] = str(self._dir.expanduser().resolve(strict=False))

            lazy_getters: dict[str, Any] = {}
            if 'size_mb' not in meta:
                lazy_getters['size_mb'] = self._compute_size_mb

            self._meta = LazyDict(meta, lazy_getters)
        return self._meta.copy()

    @property
    def signals(self) -> dict[str, Signal[Any]]:
        out: dict[str, Signal[Any]] = {}
        for name in self._signal_factories.keys():
            out[name] = self._ensure_signal(name)
        return out

    @property
    def static(self) -> dict[str, Any]:
        return dict(self._static_data)


class LocalDataset(Dataset):
    """Filesystem-backed dataset of Episodes.

    Layout:
      root/
        000000000000/      # block for episodes [0..999]
          000000000000/    # episode 0 (full 12-digit id)
          000000000001/    # episode 1
          ...
        000000001000/      # block for episodes [1000..1999]
          000000001000/    # episode 1000

    Each episode directory is readable by DiskEpisode.
    """

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser()
        if not self.root.exists():
            raise FileNotFoundError(
                f'Dataset directory {self.root} does not exist. Check that the path is correct and accessible.'
            )
        self._episodes: list[tuple[int, Path]] = []
        self._build_episode_list()

    def _build_episode_list(self) -> None:
        self._episodes.clear()
        if not self.root.exists():
            return
        for block_dir in sorted([p for p in self.root.iterdir() if _is_numeric_dir(p)], key=lambda p: p.name):
            for ep_dir in sorted([p for p in block_dir.iterdir() if _is_numeric_dir(p)], key=lambda p: p.name):
                if (ep_dir / UNFINISHED_MARKER).exists():
                    continue
                # An S3 mirror writes a bucket's folder marker as an empty directory, which carries no identity.
                if not (ep_dir / META_FILE).exists():
                    continue
                ep_id = int(ep_dir.name)
                self._episodes.append((ep_id, ep_dir))

        # Ensure episodes are sorted by id
        self._episodes.sort(key=lambda x: x[0])

    def __len__(self) -> int:
        return len(self._episodes)

    def _get_episode(self, index: int) -> DiskEpisode:
        if not (0 <= index < len(self)):
            raise IndexError(f'Index {index} out of range for {self.root} dataset with {len(self)} episodes')
        return DiskEpisode(self._episodes[index][1])


class LocalDatasetWriter(DatasetWriter):
    """Writer that appends Episodes into a local directory structure.

    - Stores episodes under root / {block:012d} / {episode_id:012d}
    - Exclusively locks the directory and scans existing episode numbers on context entry.
    - `new_episode()` allocates a new episode directory and returns a
      DiskEpisodeWriter.
    - Each new episode opens its video encoders for the frame sizes of the last closed episode.
    """

    def __init__(self, root: Path, *, video_encoder: VideoEncoder = DEFAULT_VIDEO_ENCODER) -> None:
        self.root = root.expanduser()
        video_encoder.ensure_available()
        self._video_encoder = video_encoder
        self._next_episode_id = 0
        self._lock: ExitStack | None = None
        self._video_frame_sizes: dict[str, FrameSize] = {}

    def __enter__(self) -> LocalDatasetWriter:
        if self._lock is not None:
            raise RuntimeError('Dataset writer is already open')
        self.root.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            # Lock the directory itself: a lock file in it would go to every mirror of the dataset.
            lock = os.open(self.root, os.O_RDONLY)
            stack.callback(os.close, lock)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f'Dataset is already open for writing: {self.root}') from exc
            self._next_episode_id = max(self._next_episode_id, self._compute_next_episode_id())
            self._lock = stack.pop_all()
        return self

    def _compute_next_episode_id(self) -> int:
        max_id = -1
        for block_dir in self.root.iterdir():
            if not _is_numeric_dir(block_dir):
                continue
            for ep_dir in block_dir.iterdir():
                if not _is_numeric_dir(ep_dir):
                    continue
                eid = int(ep_dir.name)
                if eid > max_id:
                    max_id = eid
        return max_id + 1

    def new_episode(self, *, created_ts_ns: int | None = None, uid: str | None = None) -> DiskEpisodeWriter:
        """Create a new episode writer.

        Args:
            created_ts_ns: Optional creation timestamp (defaults to current time).
                Use this to preserve original creation time during migration.
            uid: Optional episode identity (defaults to a fresh uuid4 hex).
                Use this to preserve identity when copying an existing recording.
        """
        if self._lock is None:
            raise RuntimeError('Open the dataset writer with a context manager before allocating an episode')
        eid = self._next_episode_id
        self._next_episode_id += 1  # Reserve id immediately

        block_dir = _ensure_block_dir(self.root, eid)
        # Do NOT create the episode directory here; DiskEpisodeWriter is
        # responsible for creating it and expects it to not exist yet.
        ep_dir = block_dir / f'{eid:012d}'

        return DiskEpisodeWriter(
            ep_dir,
            on_close=self._keep_video_frame_sizes,
            created_ts_ns=created_ts_ns,
            uid=uid,
            video_encoder=self._video_encoder,
            video_frame_sizes=self._video_frame_sizes,
        )

    def _keep_video_frame_sizes(self, episode: DiskEpisodeWriter) -> None:
        self._video_frame_sizes = episode.video_frame_sizes

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._lock is not None:
            self._lock.close()
            self._lock = None


def load_dataset(root: Path) -> EditedDataset:
    """Open a local dataset with its edit logs applied.

    `LocalDataset` reads the raw recordings; `EditedDataset` reads the dataset's `edits.jsonl` and each episode's
    own one, and applies them — dropped episodes hidden, static edits overlaid. The returned view also amends the
    episodes' logs via `set_static`/`drop`/`undrop`, each returning a fresh view over the same recordings.
    """
    ds = LocalDataset(root)
    # Read the dataset's log at its resolved root, not the caller's literal path (which may be `~`-relative).
    return EditedDataset(ds, (ds.root,))


def load_all_datasets(root: Path) -> EditedDataset:
    """Load every LocalDataset under a directory tree as one edit-curated view.

    The datasets follow path order, each directory's own recordings before its subdirectories'. The `edits.jsonl` of
    each directory that holds a dataset applies to the episodes under it, after the logs of the directories below
    it, and each episode's own log applies last.

    Args:
        root: Path to directory that may be a dataset and/or contain dataset subdirectories

    Returns:
        EditedDataset: the combined, edit-curated view, amendable via `set_static`/`drop`/`undrop`.

    Raises:
        FileNotFoundError: If root does not exist
        ValueError: If no valid datasets are found in root or if root is not a directory
    """
    root = Path(root).expanduser()
    if not root.exists():
        raise FileNotFoundError(f'Directory {root} does not exist')
    if not root.is_dir():
        raise ValueError(f'{root} is not a directory')
    datasets: list[Dataset] = []
    log_dirs: list[Path] = []
    _collect_subtree(root, datasets, log_dirs)
    if not datasets:
        raise ValueError(f'No valid datasets found in {root}')
    base = datasets[0] if len(datasets) == 1 else ConcatDataset(*datasets)
    return EditedDataset(base, log_dirs)


def _collect_subtree(directory: Path, datasets: list[Dataset], log_dirs: list[Path]) -> None:
    """Append the datasets under `directory` in path order, and `directory` itself to `log_dirs` after the
    directories below it when its subtree holds a dataset."""
    found = len(datasets)
    # Validity is judged on the raw recordings: a dataset whose episodes are all dropped by edits is still a
    # dataset — it loads as an empty curated view.
    try:
        base = LocalDataset(directory)
        if len(base) > 0:
            datasets.append(base)
    except FileNotFoundError:
        pass

    # Numeric subdirs are dataset block internals, not nested datasets.
    for sub in sorted(p for p in directory.iterdir() if p.is_dir() and not _is_numeric_dir(p)):
        _collect_subtree(sub, datasets, log_dirs)

    if len(datasets) > found:
        log_dirs.append(directory)
