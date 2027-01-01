"""Write the viewer for one dataset as static files.

The app is composed in this process and read with a test client. A page lands at
`<route>/index.html` and an API response at `api/<route>.json`.
"""

import gc
import itertools
import json
import logging
import mimetypes
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from copy import copy
from dataclasses import asdict, dataclass
from enum import StrEnum
from multiprocessing.pool import ThreadPool
from pathlib import Path, PurePosixPath
from typing import Any, cast
from urllib.parse import quote

import configuronic as cfn
import pos3
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from jinja2.utils import htmlsafe_json_dumps

import positronic.cfg.ds
from pimm.logging import init_logging
from positronic.dataset import Dataset, Episode, Signal, Time, TimeBounds
from positronic.dataset.episode import META_UID
from positronic.dataset.time import validate_timelines
from positronic.dataset.transforms.episode import _without_signals
from positronic.dataset_viewer.rerun_replay import (
    DEFAULT_MAX_HZ,
    DEFAULT_MAX_RESOLUTION,
    ReplayLayout,
    get_dataset_root,
)
from positronic.dataset_viewer.web_app import (
    API_FILE_SUFFIX,
    API_ROUTE,
    ASSET_ROUTE,
    DEFAULT_ASSET_DIR,
    DOWNLOAD_LINK,
    GROUP_INDEX_FILE,
    MAX_COMPONENT_BYTES,
    Attribution,
    GroupFile,
    GroupTableConfig,
    TableConfig,
    app,
    app_state_restored,
    check_summary_value,
    configure_pages,
    configure_tables,
    default_table,
    download_at,
    download_link,
    download_metadata,
    download_paths,
    ensure_episode_rrd,
    episode_link,
    episode_rrd_link,
    episodes_link,
    filter_spelling,
    group_api_link,
    group_link,
    holds_download,
    install_dataset,
    normalized_base_href,
    validated_asset_dir,
)

logger = logging.getLogger(__name__)

# A page is a directory with an index file, so a static host answers `episode/3` with it.
PAGE_FILE = 'index.html'
# The downloads and the recordings with no name sit under `build/<build_id>/`, a path a rebuild never rewrites.
BUILD_DIR = 'build'
# The file of a group table read with no filter, beside the index that names it.
UNFILTERED_FILE = 'all.json'
# An episode satisfies up to 2^k filter sets for k filter keys.
MAX_FILTER_KEYS_PER_GROUP = 6
# A group table is one file per filter set.
MAX_FILTER_SETS_PER_GROUP = 1024
# The object key limit of an S3-style host.
MAX_KEY_BYTES = 1024


def _available_cpus() -> int:
    """The CPUs this process may run on; a cgroup quota without a cpuset is not visible to a process."""
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 2


# A recording's build holds about two cores, so this many builds use every core. It is also the count of episodes
# an export reads at once.
DEFAULT_WORKERS = max(1, _available_cpus() // 2)
# Windows reports no path limit; its `MAX_PATH` counts UTF-16 units, the end mark included, unless a machine opts
# into long paths.
_REPORTS_PATH_MAX = hasattr(os, 'pathconf')
_WINDOWS_PATH_MAX = 260
# Windows reads these as devices, with or without a suffix, and trims a trailing dot off a name.
_WINDOWS_DEVICES = frozenset([
    'con',
    'prn',
    'aux',
    'nul',
    *(f'com{n}' for n in range(1, 10)),
    *(f'lpt{n}' for n in range(1, 10)),
])

# The `secrets.token_urlsafe` alphabet: a build id or a recording name is a path segment and sits inside a script
# string.
_TOKEN = re.compile(r'[A-Za-z0-9_-]*')


def _is_token(value: str) -> bool:
    return bool(_TOKEN.fullmatch(value)) and len(value) <= MAX_COMPONENT_BYTES


def validated_build_id(value: str) -> str:
    """`value` when a path, a file name and a page can carry it as it is; empty names no build."""
    if not _is_token(value):
        raise ValueError(f'build_id must match {_TOKEN.pattern!r} within {MAX_COMPONENT_BYTES} bytes, got {value!r}')
    return value


class FileKind(StrEnum):
    """Which part of the output directory a file sits in."""

    PAGE = 'page'
    API = 'api'
    BUILD = 'build'
    ASSET = 'asset'


# The first part of a path names its kind; a path under no such directory is a page.
_KIND_BY_DIRECTORY = {API_ROUTE: FileKind.API, BUILD_DIR: FileKind.BUILD, ASSET_ROUTE: FileKind.ASSET}


@dataclass(frozen=True)
class ExportedFile:
    """One file the export wrote, at `path` under the output directory."""

    path: PurePosixPath
    content_type: str
    size: int

    @property
    def kind(self) -> FileKind:
        return _KIND_BY_DIRECTORY.get(self.path.parts[0], FileKind.PAGE)


# `mimetypes` answers for neither on every box.
_CONTENT_TYPE_BY_SUFFIX = {'.wasm': 'application/wasm', '.rrd': 'application/octet-stream'}


def asset_content_type(path: Path) -> str:
    """The `Content-Type` an asset file is served under."""
    if path.suffix in _CONTENT_TYPE_BY_SUFFIX:
        return _CONTENT_TYPE_BY_SUFFIX[path.suffix]
    return mimetypes.guess_type(path.name)[0] or 'application/octet-stream'


def _path_max(directory: Path) -> int:
    """The longest path, its end mark included, the filesystem under `directory` takes: read off the nearest
    ancestor that exists where the platform reports it, and Windows' `MAX_PATH` where it does not."""
    if not _REPORTS_PATH_MAX:
        return _WINDOWS_PATH_MAX
    existing = next(candidate for candidate in (directory, *directory.parents) if candidate.exists())
    return os.pathconf(existing, 'PC_PATH_MAX')


def _path_length(path: Path) -> int:
    """`path` as its filesystem's limit counts it: bytes, or UTF-16 units under Windows' `MAX_PATH`."""
    return len(os.fsencode(path)) if _REPORTS_PATH_MAX else len(str(path).encode('utf-16-le')) // 2


class _Output:
    """The files the export writes under `directory`, as any host or filesystem holds them.

    A path is planned before it is written, a write of a path outside the plan is refused, and `plan` refuses:
    - a key past a host's limit, with `key_prefix`, the base href, in front;
    - a local path past the filesystem's limit, with `directory` in front;
    - a component Windows reads as a device or trims;
    - a path that folds onto a planned file or onto a directory above one, or whose directory folds onto a file.
    """

    def __init__(self, directory: Path, key_prefix: str = ''):
        # Absolute, so a path is measured with the working directory in front, as the filesystem measures it.
        self.directory = directory.absolute()
        self._key_prefix = key_prefix
        self.files: list[ExportedFile] = []
        self._path_max = _path_max(self.directory)
        self._planned: set[PurePosixPath] = set()
        self._folded_files: set[PurePosixPath] = set()
        self._folded_directories: set[PurePosixPath] = set()

    def plan(self, paths: Iterable[PurePosixPath]) -> None:
        """Register `paths`, each before its write."""
        for path in paths:
            if path.is_absolute() or '\\' in str(path) or '..' in path.parts:
                raise ValueError(f'{path} would land outside {self.directory}')
            key = self._key_prefix + str(path)
            if len(key.encode()) > MAX_KEY_BYTES:
                raise ValueError(f'{key} is past the {MAX_KEY_BYTES}-byte key limit of a host')
            local = self.directory.joinpath(*path.parts)
            if _path_length(local) >= self._path_max:
                raise ValueError(f'{local} is past the path limit of its filesystem, {self._path_max}')
            folded = PurePosixPath(str(path).casefold())
            for part in folded.parts:
                if part.partition('.')[0] in _WINDOWS_DEVICES or part.endswith('.'):
                    raise ValueError(f'{path} has a component Windows reads as a device or trims, {part!r}')
            directories = [parent for parent in folded.parents if parent.parts]
            taken = folded in self._folded_files or folded in self._folded_directories
            if taken or any(directory in self._folded_files for directory in directories):
                raise ValueError(f'{path} is one file with another the export writes on a filesystem that folds case')
            self._folded_files.add(folded)
            self._folded_directories.update(directories)
            self._planned.add(path)

    def write(self, path: PurePosixPath, body: bytes, content_type: str) -> ExportedFile:
        target = self._target(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
        return self._record(path, content_type, len(body))

    def copy(self, path: PurePosixPath, source: Path) -> ExportedFile:
        """Copy the file at `source` to `path` without holding it in memory."""
        target = self._target(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return self._record(path, asset_content_type(source), target.stat().st_size)

    def move(self, path: PurePosixPath, source: Path) -> ExportedFile:
        """Move the file at `source` to `path`, so the disk holds one copy of it."""
        target = self._target(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(source, target)
        return self._record(path, asset_content_type(source), target.stat().st_size)

    def _target(self, path: PurePosixPath) -> Path:
        if path not in self._planned:
            raise ValueError(f'{path} is not in the export plan')
        return self.directory.joinpath(*path.parts)

    def _record(self, path: PurePosixPath, content_type: str, size: int) -> ExportedFile:
        written = ExportedFile(path, content_type, size)
        self.files.append(written)
        return written


@dataclass(frozen=True)
class _Planned:
    """One file the export writes at `path`; `write` writes it while the app serves `reads`."""

    path: PurePosixPath
    reads: Dataset
    write: Callable[[_Output], ExportedFile]


def _fetch(client: TestClient, path: str, params: dict[str, str] | None = None) -> tuple[bytes, str]:
    response = client.get(path, params=params or {})
    response.raise_for_status()
    return response.content, response.headers.get('content-type', '')


def _planned_fetch(
    client: TestClient, route: str, path: PurePosixPath, reads: Dataset, params: dict[str, str] | None = None
) -> _Planned:
    """The plan to write the response of `route`, read with `params` while the app serves `reads`, at `path`."""
    return _Planned(path, reads, lambda out: out.write(path, *_fetch(client, route, params)))


class FilterSets:
    """Every non-empty filter set the episodes added so far satisfy; the episode that takes the count past `most`
    is refused.

    An episode satisfies each subset of its own values, so k filter keys give at most 2^k sets per
    episode, and a set no episode satisfies gets no file.
    """

    def __init__(self, most: int):
        self._most = most
        self._satisfied: set[tuple[tuple[str, str], ...]] = set()

    def add(self, values: Mapping[str, str]) -> None:
        items = sorted(values.items())
        self._satisfied.update(chosen for n in range(1, len(items) + 1) for chosen in itertools.combinations(items, n))
        if len(self._satisfied) > self._most:
            raise ValueError(
                f'more than {self._most} filter sets; a filter key with a value per episode is the usual cause'
            )

    def shortest_first(self) -> list[dict[str, str]]:
        return [dict(chosen) for chosen in sorted(self._satisfied, key=lambda chosen: (len(chosen), chosen))]


def _large_file_path(link: str, build_id: str) -> PurePosixPath:
    """Where the file a large-file `link` names is written: its segments as a directory tree, each keeping the
    encoded spelling the browser asks it by, under the build."""
    return PurePosixPath(BUILD_DIR, build_id, link) if build_id else PurePosixPath(link)


def _page_spelling(link: str) -> str:
    """`link` as a page carries it: a quoted JSON string, escaped as Jinja's `tojson` writes one."""
    return str(htmlsafe_json_dumps(link))


def _link_nodes(link: str) -> list[str]:
    """The nodes of an episode page that carry `link`: the recording's `appUrl(...)` call, a download's field."""
    spelling = _page_spelling(link)
    return [f'appUrl({spelling})', f'{_page_spelling(DOWNLOAD_LINK)}: {spelling}']


def _host_spelling(path: str) -> str:
    """The path a browser asks a static host for the file at `path`: a host percent-decodes a request path once
    before it looks the file up, so each `%` of the file's own name is escaped."""
    return quote(path, safe='/')


def with_links_moved(html: str, paths: Mapping[str, PurePosixPath]) -> str:
    """`html` with each link of `paths`, in the nodes a page carries it, moved to its path and spelled as a static
    host resolves it to the file on disk."""
    for link, path in paths.items():
        moved = _host_spelling(str(path))
        for node, moved_node in zip(_link_nodes(link), _link_nodes(moved), strict=True):
            html = html.replace(node, moved_node)
    return html


@dataclass(frozen=True)
class _Recording:
    """The path of one episode's recording, and whether the host already holds it."""

    path: PurePosixPath
    held: bool


@dataclass(frozen=True)
class _EpisodeLinks:
    """The large files one episode page links, as the app spells each link, and the path a static host has each at."""

    index: int
    recording: _Recording
    downloads: dict[str, PurePosixPath]


def _episode_page(client: TestClient, reads: Dataset, links: _EpisodeLinks) -> _Planned:
    """The plan to write the page of one episode, with its links moved to the paths of the files."""
    route = episode_link(links.index)
    path = PurePosixPath(route) / PAGE_FILE
    paths = {episode_rrd_link(links.index): links.recording.path, **links.downloads}

    def write(out: _Output) -> ExportedFile:
        body, content_type = _fetch(client, f'/{route}')
        page = body.decode()
        if not all(any(node in page for node in _link_nodes(link)) for link in paths):
            raise RuntimeError(f'episode page {links.index} does not carry every link the export expects')
        return out.write(path, with_links_moved(page, paths).encode(), content_type)

    return _Planned(path, reads, write)


def _page_plans(client: TestClient, reads: Dataset, group_names: Iterable[str]) -> list[_Planned]:
    """The plans to write every page but an episode's."""
    routes = [episodes_link(), *(group_link(name) for name in group_names)]
    return [
        _planned_fetch(client, '/', PurePosixPath(PAGE_FILE), reads),
        *(_planned_fetch(client, f'/{route}', PurePosixPath(route) / PAGE_FILE, reads) for route in routes),
    ]


def _group_plans(client: TestClient, reads: Dataset, name: str, sets: Iterable[dict[str, str]]) -> list[_Planned]:
    """The plans to write one file per filter set of the group table `name`, and the index naming them."""
    route = PurePosixPath(group_api_link(name))
    index = [GroupFile({}, UNFILTERED_FILE), *(GroupFile(params, f'{n}.json') for n, params in enumerate(sets, 1))]
    listing = json.dumps([asdict(entry) for entry in index]).encode()
    return [
        *(_planned_fetch(client, f'/{route}', route / entry.file, reads, entry.params) for entry in index),
        _Planned(
            route / GROUP_INDEX_FILE,
            reads,
            lambda out: out.write(route / GROUP_INDEX_FILE, listing, 'application/json'),
        ),
    ]


def _large_file_plans(client: TestClient, reads: Dataset, links: _EpisodeLinks) -> list[_Planned]:
    """The plans to write the recording, unless the host holds it, and the downloads of one episode; the recording
    is moved from the file the app builds, the downloads are read through the client."""
    plans = [_planned_fetch(client, f'/{link}', path, reads) for link, path in links.downloads.items()]
    if links.recording.held:
        return plans
    recording = links.recording.path
    return [_Planned(recording, reads, lambda out: out.move(recording, ensure_episode_rrd(links.index))), *plans]


def asset_files(asset_dir: PurePosixPath = DEFAULT_ASSET_DIR) -> list[tuple[PurePosixPath, Path]]:
    """The app's own scripts, styles and viewer, each as its path under `asset_dir` and the file to copy from."""
    directory = validated_asset_dir(asset_dir)
    static_dir = Path(__file__).resolve().parent / ASSET_ROUTE
    files = sorted(p for p in static_dir.rglob('*') if p.is_file())
    return [(directory / file.relative_to(static_dir).as_posix(), file) for file in files]


def _whole_api_routes() -> list[str]:
    """The API routes a page reads whole: every GET under the API segment that takes no path parameter.

    The flat episode table is one of them; a static page filters it in the browser.
    """
    return [
        route.path.removeprefix('/')
        for route in app.routes
        if isinstance(route, APIRoute) and route.path.startswith(f'/{API_ROUTE}/') and not route.param_convertors
    ]


def _closing_plans(
    client: TestClient, reads: Dataset, sets_by_group: Mapping[str, list[dict[str, str]]]
) -> list[_Planned]:
    """The plans to write every file that reads all the episodes: the pages but an episode's, the API responses a
    page reads whole, and the files of each group table, one per filter set of `sets_by_group`."""
    return [
        *_page_plans(client, reads, sets_by_group),
        *(
            _planned_fetch(client, f'/{route}', PurePosixPath(route + API_FILE_SUFFIX), reads)
            for route in _whole_api_routes()
        ),
        *itertools.chain.from_iterable(_group_plans(client, reads, name, sets) for name, sets in sets_by_group.items()),
    ]


class _TableEpisode(Episode):
    """What a table reads of one episode, kept after the export reads the episode no more: the static values a page
    shows inline, the downloads at the episode table's `columns`, the meta, and the bounds of each signal. A read of
    anything else raises. The columns hold every group and filter key, as `configure_tables` requires."""

    def __init__(self, episode: Episode, columns: frozenset[str]):
        static = episode.static
        self._static = {key: value for key, value in static.items() if key in columns or not holds_download(value)}
        self._downloads = frozenset(static) - frozenset(self._static)
        self._meta = dict(episode.meta)
        # A plain `Time` per bound: a bound read from a time index can hold the whole index.
        self._signal_bounds: dict[str, TimeBounds[Time]] = {}
        for name, signal in episode.signals.items():
            if not len(signal):
                continue
            bound = signal.bounds(signal.timelines)
            self._signal_bounds[name] = TimeBounds(
                Time(**{n: bound.start[n] for n in bound.start}), Time(**{n: bound.finish[n] for n in bound.finish})
            )

    def __getitem__(self, name: str) -> Any:
        # Not a `KeyError`: `Mapping.get` and `in` would read the download as absent.
        if name in self._downloads:
            raise TypeError(f'{name!r} holds a download, and a table episode keeps no download')
        return self._static[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._static)

    def __len__(self) -> int:
        return len(self._static)

    @property
    def meta(self) -> dict:
        return dict(self._meta)

    @property
    def signals(self) -> dict[str, Signal[Any]]:
        raise TypeError('a table episode keeps no signal; it holds the bounds of each signal')

    @property
    def time(self):
        raise TypeError('a table episode keeps no signal to read at a time')

    @property
    def timelines(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for bound in self._signal_bounds.values() for name in bound.start.timelines))

    def _signal_bounds_on(self, timelines: tuple[str, ...]) -> list[TimeBounds[Time]]:
        validate_timelines(timelines)
        return [
            TimeBounds(bound.start[timelines], bound.finish[timelines])
            for bound in self._signal_bounds.values()
            if set(timelines).issubset(bound.start.timelines)
        ]


@_without_signals.register
def _without_table_signals(episode: _TableEpisode, exclude: Callable[[str], bool]) -> _TableEpisode:
    view = copy(episode)
    view._signal_bounds = {name: bound for name, bound in episode._signal_bounds.items() if not exclude(name)}
    return view


class _TableDataset(Dataset):
    """The episodes the export has read, as a table reads them."""

    def __init__(self):
        self._episodes: list[_TableEpisode] = []

    def append(self, episode: _TableEpisode) -> None:
        self._episodes.append(episode)

    def __len__(self) -> int:
        return len(self._episodes)

    def _get_episode(self, index: int) -> Episode:
        return self._episodes[index]


def _check_full_episode(full_episode: Episode, shown_episode: Episode, index: int) -> None:
    """Refuse a full episode at `index` that is not the shown one, by uid, or that lacks a download the shown one
    links, of the type and the size the page reports beside the link."""
    if full_episode.meta[META_UID] != shown_episode.meta[META_UID]:
        raise ValueError(
            f'full_dataset episode {index} has uid {full_episode.meta[META_UID]!r} and dataset has '
            f'{shown_episode.meta[META_UID]!r}'
        )
    for path in download_paths(shown_episode.static):
        linked = download_metadata(cast(bytes | str, download_at(shown_episode.static, path)))
        held = download_at(full_episode.static, path)
        if held is None:
            raise ValueError(f'full_dataset episode {index} has no download at {"/".join(path)!r}, which dataset links')
        if download_metadata(held) != linked:
            raise ValueError(
                f'full_dataset episode {index} holds {download_metadata(held).type} of size '
                f'{download_metadata(held).size} at {"/".join(path)!r}, and dataset links {linked.type} of size '
                f'{linked.size}'
            )


def _read_episode(
    shown: Dataset, full: Dataset, index: int, build_id: str, recording: _Recording, columns: frozenset[str]
) -> tuple[_EpisodeLinks, _TableEpisode]:
    """The links the page of episode `index` carries, and what a table reads of it; `full` is checked against
    `shown` where the two differ."""
    episode = cast(Episode, shown[index])
    if full is not shown:
        _check_full_episode(cast(Episode, full[index]), episode, index)
    links = [download_link(index, path) for path in download_paths(episode.static)]
    downloads = {link: _large_file_path(link, build_id) for link in links}
    return _EpisodeLinks(index, recording, downloads), _TableEpisode(episode, columns)


def _planned_episode(
    out: _Output,
    client: TestClient,
    shown: Dataset,
    full: Dataset,
    index: int,
    build_id: str,
    recording: _Recording,
    columns: frozenset[str],
) -> tuple[list[_Planned], _TableEpisode]:
    """The plans to write the page, the `recording` and the downloads of episode `index`, each path planned, and
    what a table with the episode table's `columns` reads of the episode."""
    links, table_episode = _read_episode(shown, full, index, build_id, recording, columns)
    plans = [*_large_file_plans(client, full, links), _episode_page(client, shown, links)]
    out.plan(planned.path for planned in plans)
    return plans, table_episode


def _write_serving(out: _Output, plans: Iterable[_Planned]) -> list[ExportedFile]:
    """Write each of `plans` with the app serving the dataset it reads, and answer the files written."""
    written: list[ExportedFile] = []
    serving: Dataset | None = None
    for planned in plans:
        if planned.reads is not serving:
            install_dataset(planned.reads)
            serving = planned.reads
        written.append(planned.write(out))
    return written


def _filter_sets_by_group(group_tables: Mapping[str, GroupTableConfig]) -> dict[str, FilterSets]:
    """No filter set yet for each group table; a group past the filter key bound is refused."""
    for name, cfg in group_tables.items():
        if len(cfg.group_filter_keys) > MAX_FILTER_KEYS_PER_GROUP:
            raise ValueError(
                f'group table {name!r} has {len(cfg.group_filter_keys)} filter keys; an export writes up to 2^k '
                f'files per episode, so a group table takes at most {MAX_FILTER_KEYS_PER_GROUP}'
            )
    # One of the files is the unfiltered one.
    return {name: FilterSets(MAX_FILTER_SETS_PER_GROUP - 1) for name in group_tables}


def _add_filter_values(
    sets_by_group: Mapping[str, FilterSets], group_tables: Mapping[str, GroupTableConfig], episode: Episode
) -> None:
    """Add the values `episode` holds on each group table's filter keys, as a filter spells them; an absent value
    is left out."""
    for name, sets in sets_by_group.items():
        values = {
            key: spelling
            for key in group_tables[name].group_filter_keys
            if (spelling := filter_spelling(episode.get(key))) is not None
        }
        try:
            sets.add(values)
        except ValueError as past_bound:
            raise ValueError(f'group table {name!r} has {past_bound}; an export writes a file per set') from None


def _build_recordings(reads: Dataset, indexes: Iterable[int], workers: int) -> None:
    """Build the recording of each episode of `reads` at `indexes` into the cache, `workers` at a time, with the app
    serving `reads`; one worker builds them on the calling thread.

    The workers are threads: the decoder and the encoder release the interpreter lock, and a forked worker
    hangs on the threads a recording built earlier in the process leaves behind.
    """
    install_dataset(reads)

    def build_and_release(index: int) -> None:
        ensure_episode_rrd(index)
        # A video an episode opened closes only at a collection: PyAV keeps its containers in reference cycles.
        gc.collect()

    if workers == 1:
        for index in indexes:
            build_and_release(index)
        return
    with ThreadPool(workers) as pool:
        pool.map(build_and_release, indexes, chunksize=1)


@dataclass(frozen=True)
class ExportStep:
    """The files one step of an export wrote: those of the episode at `episode_index`, or, at the last step, where
    `episode_index` is None, the pages, the tables and the assets that read every episode."""

    episode_index: int | None
    files: list[ExportedFile]


def _recordings(count: int, build_id: str, names: Sequence[str] | None, held: Collection[str]) -> list[_Recording]:
    """The recording of each of `count` episodes, at its name when `names` are given, else at its index."""
    if names is None:
        if held:
            raise ValueError('held_recordings are names, so they take recording_names')
        return [_Recording(_large_file_path(episode_rrd_link(index), build_id), held=False) for index in range(count)]
    if len(names) != count:
        raise ValueError(f'recording_names holds {len(names)} names and dataset holds {count} episodes')
    seen: set[str] = set()
    for name in names:
        if not name or not _is_token(name):
            raise ValueError(
                f'a recording name is 1 to {MAX_COMPONENT_BYTES} letters, digits, "_" and "-", got {name!r}'
            )
        if name.casefold() in seen:
            raise ValueError(f'recording name {name!r} names two episodes on a filesystem that folds case')
        seen.add(name.casefold())
    # Outside the build directory, so the next build links the same path.
    directory = PurePosixPath(episode_rrd_link(0)).parent
    return [_Recording(directory / name, name in held) for name in names]


def export_static(
    dataset: Dataset,
    out_dir: Path,
    *,
    ep_table_cfg: TableConfig | None = None,
    group_tables: dict[str, GroupTableConfig] | None = None,
    home_page: str | None = None,
    summary_column: str | None = None,
    max_resolution: int = DEFAULT_MAX_RESOLUTION,
    max_hz: float = DEFAULT_MAX_HZ,
    layout: ReplayLayout | None = None,
    base_href: str = '/',
    title: str = '',
    show_paths: bool = False,
    build_id: str = '',
    full_dataset: Dataset | None = None,
    assets: bool = True,
    asset_dir: PurePosixPath = DEFAULT_ASSET_DIR,
    attribution: Attribution | None = None,
    scratch_dir: Path | None = None,
    workers: int = DEFAULT_WORKERS,
    recording_names: Sequence[str] | None = None,
    held_recordings: Collection[str] = frozenset(),
) -> Iterator[ExportStep]:
    """Write the viewer for `dataset` under `out_dir`, and yield the files of each step.

    The export reads the episodes `workers` at a time, in index order. It builds their recordings in a directory
    of its own under `scratch_dir`, or the system's temporary directory when None. Then it yields one step per
    episode, with the episode's page, recording and downloads. After that step the export does not read the
    episode again, so a caller may delete the episode and the step's files. The tables keep, for each episode, the
    static values a page shows inline, the downloads at the columns of `ep_table_cfg`, the meta and the bounds of
    each signal. The last step holds the pages, the tables and the assets that read every episode. A problem in an
    episode stops the export before it writes the files of that episode.

    - The pages and the tables read `dataset`. The recordings and the downloads read `full_dataset` when given. It
      holds the same episodes in the same order, and each episode's static values hold its robot model.
    - `assets` writes the app's scripts, styles and viewer under `asset_dir`, a directory under `static/` at the
      host root, so it takes the root base href. An export under a prefix shares the host's copy. A host that
      serves several exports names a directory per set of assets.
    - `recording_names` names the recording of each episode, in episode order. A named recording sits at
      `api/episode_rrd/<name>` and not at the episode's index, whatever `build_id` is, so a later export into the
      same host can link it. A name stands for the content: a recording that changes takes another name.
    - `held_recordings` are the names the host already holds. The export neither builds nor writes such a recording,
      and decodes no video of its episode. It still writes the page, the downloads and the tables, which read the
      times of every signal. A dataset on disk lists a camera by its video file, so the file must exist, with any
      content.
    - `summary_column` names a column of `ep_table_cfg` whose values the page header counts.
    - An export holds the app's state from its first step to its last. A second export in the process waits for
      it, and an export into the same directory is then refused.

    The export holds no episode between two reads; a dataset that caches its episodes holds them all open.
    """
    out = _Output(Path(out_dir), normalized_base_href(base_href).removeprefix('/'))
    if scratch_dir is not None and Path(scratch_dir).resolve().is_relative_to(out.directory.resolve()):
        raise ValueError(
            f'scratch_dir {scratch_dir} lies inside out_dir {out.directory}; the recordings are built beside it'
        )
    if assets and normalized_base_href(base_href) != '/':
        raise ValueError('assets sit under static/ at the host root; an export under a prefix takes assets=False')
    if workers < 1:
        raise ValueError(f'workers={workers}; a recording is built by at least one')
    validated_build_id(build_id)
    validated_asset_dir(asset_dir)
    sets_by_group = _filter_sets_by_group(group_tables or {})
    full = dataset if full_dataset is None else full_dataset
    if len(full) != len(dataset):
        raise ValueError(f'full_dataset holds {len(full)} episodes and dataset holds {len(dataset)}')
    recordings = _recordings(len(dataset), build_id, recording_names, held_recordings)
    tables = _TableDataset()
    columns = frozenset(ep_table_cfg or {})
    with app_state_restored(), tempfile.TemporaryDirectory(dir=scratch_dir) as scratch:
        # Under the lock, so a second export into the directory of a running one finds it full.
        if out.directory.exists() and any(out.directory.iterdir()):
            raise ValueError(f'{out.directory} is not empty; an export goes into a new or an empty directory')
        configure_tables(
            root=get_dataset_root(dataset) or 'unknown_dataset',
            cache_dir=Path(scratch),
            ep_table_cfg=ep_table_cfg,
            group_tables=group_tables,
            home_page=home_page,
            max_resolution=max_resolution,
            max_hz=max_hz,
            layout=layout,
            summary_column=summary_column,
        )
        configure_pages(
            base_href=base_href,
            title=title,
            show_paths=show_paths,
            static_export=True,
            asset_dir=asset_dir,
            attribution=attribution,
        )
        client = TestClient(app)
        # Past `configure_tables`, every group name is one segment the route builders spell. The files of the filter
        # sets are known once every episode is read; every other path is planned before the first episode.
        known_upfront = _closing_plans(client, tables, {name: [] for name in sets_by_group})
        assets_to_copy = asset_files(asset_dir) if assets else []
        out.plan(itertools.chain((planned.path for planned in known_upfront), (path for path, _ in assets_to_copy)))
        for start in range(0, len(dataset), workers):
            window = range(start, min(start + workers, len(dataset)))
            plans_by_episode: list[list[_Planned]] = []
            for index in window:
                plans, table_episode = _planned_episode(
                    out, client, dataset, full, index, build_id, recordings[index], columns
                )
                check_summary_value(index, table_episode)
                _add_filter_values(sets_by_group, group_tables or {}, table_episode)
                tables.append(table_episode)
                plans_by_episode.append(plans)
            _build_recordings(full, [index for index in window if not recordings[index].held], workers)
            for index, plans in zip(window, plans_by_episode, strict=True):
                yield ExportStep(index, _write_serving(out, plans))
        closing = _closing_plans(client, tables, {name: sets.shortest_first() for name, sets in sets_by_group.items()})
        planned_upfront = {planned.path for planned in known_upfront}
        out.plan(planned.path for planned in closing if planned.path not in planned_upfront)
        files = _write_serving(out, closing)
    files.extend(out.copy(path, file) for path, file in assets_to_copy)
    logger.info('wrote %d files under %s', len(out.files), out_dir)
    yield ExportStep(None, files)


@cfn.config(dataset=positronic.cfg.ds.local_all, ep_table_cfg=default_table, group_tables=None)
def main(
    dataset: Dataset,
    out_dir: str,
    ep_table_cfg: TableConfig | None,
    max_resolution: int = DEFAULT_MAX_RESOLUTION,
    max_hz: float = DEFAULT_MAX_HZ,
    layout: ReplayLayout | None = None,
    group_tables: dict[str, GroupTableConfig] | None = None,
    home_page: str | None = None,
    summary_column: str | None = None,
    base_href: str = '/',
    title: str = '',
    show_paths: bool = False,
    build_id: str = '',
    assets: bool = True,
    asset_dir: str = ASSET_ROUTE,
    workers: int = DEFAULT_WORKERS,
):
    """Write the viewer for a Dataset as static files, for any static host.

    Args:
        dataset: Dataset to export
        out_dir: Directory the files are written under; it is created
        ep_table_cfg: Columns of the episode table, by static key
        max_resolution: Long side an episode's videos are re-encoded down to
        max_hz: Rate an episode's raw image streams and numeric signals are thinned to; 0 keeps every sample
        layout: Where an episode's replay shows its views; None keeps the default replay
        group_tables: Grouped tables, by name
        home_page: The group table served at the root, or None for the episodes
        summary_column: A column of the episode table whose values the page header counts; None shows no count
        base_href: Path at the host root the export is served under
        title: Header text; the dataset root when empty
        show_paths: Whether the pages report where the dataset lives
        build_id: Names one build; the recordings and the downloads are written under `build/<build_id>/`
        assets: Whether to write the app's own assets under `asset_dir`; with the root base href only
        asset_dir: Directory under `static/` the assets sit in, so a host holds one per set of assets
        workers: Recordings built at once, so episodes held at once; half the machine's cores by default
    """
    steps = export_static(
        dataset,
        Path(out_dir).expanduser(),
        ep_table_cfg=ep_table_cfg,
        group_tables=group_tables,
        home_page=home_page,
        summary_column=summary_column,
        max_resolution=max_resolution,
        max_hz=max_hz,
        layout=layout,
        base_href=base_href,
        title=title,
        show_paths=show_paths,
        build_id=build_id,
        assets=assets,
        asset_dir=PurePosixPath(asset_dir),
        workers=workers,
    )
    written = [file for step in steps for file in step.files]
    logging.info(f'{len(written)} files, {sum(file.size for file in written) / 1e6:.1f} MB, under {out_dir}')


@pos3.with_mirror()
def _internal_main():
    init_logging()
    cfn.cli(main)


if __name__ == '__main__':
    _internal_main()
