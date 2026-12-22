"""A FastAPI web server for visualizing Positronic LocalDatasets using Rerun."""

import atexit
import hashlib
import ipaddress
import json
import logging
import os
import shutil
import socket
import subprocess
import tempfile
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from enum import Enum, StrEnum
from functools import singledispatch, wraps
from pathlib import Path, PurePosixPath
from typing import Any, cast
from urllib.parse import quote, unquote, urlsplit

import configuronic as cfn
import pos3
import psutil
import rerun as rr
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

import positronic.cfg.ds
from pimm.logging import init_logging
from positronic import keys
from positronic.dataset import CachedDataset, Dataset, Episode
from positronic.dataset.episode import META_PATH, META_UID
from positronic.dataset.local_dataset import LocalDataset
from positronic.dataset.transforms.episode import Identity
from positronic.dataset_viewer.rerun_replay import (
    DEFAULT_MAX_HZ,
    DEFAULT_MAX_RESOLUTION,
    DURATION_COLUMN,
    EPISODE_INDEX_FIELD,
    GROUP_META_KEY,
    INDEX_COLUMN,
    META_FIELD,
    ReplayLayout,
    get_dataset_root,
    get_episodes_list,
    replay_axes,
    sampled_duration_timeline,
    stream_episode_rrd,
)

# Response cache for api_groups and api_episodes (dataset is immutable once loaded)
_api_cache: dict[tuple, dict] = {}

# The app's own scripts, styles and viewer sit under this route at the host root.
ASSET_ROUTE = 'static'
# The directory of assets a page reads when nothing names another.
DEFAULT_ASSET_DIR = PurePosixPath(ASSET_ROUTE)


@dataclass(frozen=True)
class Attribution:
    """Who published the pages: the name a header shows and the address it links."""

    label: str
    url: str


@dataclass(frozen=True)
class PageConfig:
    """The settings every page is rendered with."""

    base_href: str = '/'
    title: str = ''  # empty = the dataset root
    show_paths: bool = True
    static_export: bool = False
    asset_dir: PurePosixPath = DEFAULT_ASSET_DIR
    attribution: Attribution | None = None


# The app state's key for the `PageConfig` every page reads.
_PAGE_CONFIG_KEY = 'pages'
# The app state's key for the episode-table column whose values the page header counts.
_SUMMARY_COLUMN_KEY = 'summary_column'

# Global app state
app_state: dict[str, object] = {
    'dataset': None,
    'loading_state': True,
    'root': '',
    'cache_dir': '',
    'episode_keys': {},
    'max_resolution': DEFAULT_MAX_RESOLUTION,
    'max_hz': DEFAULT_MAX_HZ,
    'layout': None,
    'group_tables_cfg': {},
    'home_page': None,  # None = episodes, or group name like 'tasks'
    _SUMMARY_COLUMN_KEY: None,
    _PAGE_CONFIG_KEY: PageConfig(),
}


def _pkg_path(*parts: str) -> str:
    return str(Path(__file__).resolve().parent.joinpath(*parts))


def require_dataset(func):
    """Decorator that checks if dataset is loaded before executing the endpoint."""

    @wraps(func)
    async def wrapper(*args, **kwargs):
        if app_state['loading_state']:
            raise HTTPException(status_code=202, detail='Dataset is loading...')
        ds: LocalDataset | None = app_state.get('dataset')  # type: ignore[assignment]
        if ds is None:
            raise HTTPException(status_code=500, detail='Dataset failed to load')
        return await func(*args, **kwargs)

    return wrapper


MAX_COMPONENT_BYTES = 200


def _is_one_path_segment(value: str) -> bool:
    """Whether a URL path and a filename both carry `value` as one segment, as it is written."""
    return (
        bool(value)
        and value not in ('.', '..')
        and quote(value, safe='') == value
        and len(value) <= MAX_COMPONENT_BYTES
    )


def _path_component(value: str) -> str:
    """``value`` as one filename component, injectively and within any filesystem's name limit."""
    encoded = quote(value, safe='')
    if len(encoded.encode()) <= MAX_COMPONENT_BYTES:
        return encoded
    # A digest is never read back as an encoded value: `quote` escapes '='.
    return '=' + hashlib.sha256(value.encode()).hexdigest()


def _get_rrd_cache_path(episode_id: int, max_hz: float, max_resolution: int, layout: ReplayLayout | None) -> Path:
    ds: LocalDataset | None = app_state.get('dataset')  # type: ignore[assignment]
    if ds is None:
        raise RuntimeError('Dataset not loaded')
    ds_id = _path_component(str(Path(str(app_state['root'])).resolve()))
    episode_cache_dir = Path(str(app_state['cache_dir'])) / ds_id
    episode_cache_dir.mkdir(parents=True, exist_ok=True)
    # The uid, because an episode's position is view-dependent.
    uid = _path_component(str(cast(Episode, ds[episode_id]).meta[META_UID]))
    layout_suffix = '' if layout is None else '-' + hashlib.sha256(json.dumps(asdict(layout)).encode()).hexdigest()[:16]
    return episode_cache_dir / f'v5-{uid}-{max_hz!r}hz-{max_resolution}px{layout_suffix}.rrd'


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    yield
    # Shutdown
    pass


app = FastAPI(lifespan=lifespan)

# Every API route sits under this segment; a static export writes each response a page reads whole under it.
API_ROUTE = 'api'
app.mount(f'/{ASSET_ROUTE}', StaticFiles(directory=_pkg_path(ASSET_ROUTE)), name=ASSET_ROUTE)
templates = Jinja2Templates(directory=_pkg_path('templates'))


# The rerun viewer sits under `<asset directory>/rerun/<release>/`, one directory per release.
VIEWER_DIR = 'rerun'
# The viewer's pages, which this repository edits, so a browser asks for them again. `embedded.html` is
# `index.html` with rerun's browser history off, for a viewer in an iframe.
VIEWER_PAGES = ('index.html', 'embedded.html')


def validated_asset_dir(value: PurePosixPath) -> PurePosixPath:
    """`value` when it names a directory of assets under the asset route."""
    route, *segments = value.parts
    if route != ASSET_ROUTE:
        raise ValueError(f'an asset directory sits under {ASSET_ROUTE!r}, got {str(value)!r}')
    for segment in segments:
        if not _is_one_path_segment(segment):
            raise ValueError(
                f'an asset directory is URL path segments of at most {MAX_COMPONENT_BYTES} letters, digits, "_", '
                f'"-" and ".", got {str(value)!r}'
            )
    return value


def asset_link(name: str) -> str:
    """The path at the host root the asset file `name` is served at."""
    return f'/{_page_config().asset_dir}/{name}'


@app.middleware('http')
async def cache_rerun_assets(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith(asset_link(f'{VIEWER_DIR}/')):
        response.headers['Cache-Control'] = (
            'no-cache'
            if PurePosixPath(request.url.path).name in VIEWER_PAGES
            else 'public, max-age=31536000, immutable'
        )
    return response


# The field a group table's response carries its filters under, and the field of each filter
# holding its values.
GROUP_FILTERS = 'group_filters'
FILTER_VALUES = 'values'
# The field of a dataset_info response that holds its `ColumnSummary`, or null where none is configured.
DATASET_SUMMARY = 'summary'
# A static export holds a group table as one file per filter set some episode satisfies, and this index beside them.
GROUP_INDEX_FILE = 'index.json'
# A static export holds an API response read whole at the route's path with this suffix.
API_FILE_SUFFIX = '.json'


@dataclass(frozen=True)
class GroupFile:
    """One file of a group table: the filter set it was read with, and its name beside the index."""

    params: dict[str, str]
    file: str


def _page_config() -> PageConfig:
    return cast(PageConfig, app_state[_PAGE_CONFIG_KEY])


def _shown_root() -> str:
    """The dataset root the pages report; empty when the viewer hides paths."""
    return str(app_state['root']) if _page_config().show_paths else ''


def _route(endpoint: Callable, **params: str) -> str:
    """The path `endpoint` answers at, relative to the base href."""
    return app.url_path_for(endpoint.__name__, **params).removeprefix('/')


def episodes_link() -> str:
    return _route(episodes_view)


def episode_link(episode_id: int) -> str:
    return _route(episode_viewer, episode_id=str(episode_id))


def episode_rrd_link(episode_id: int) -> str:
    return _route(api_episode_rrd, episode_id=str(episode_id))


def _download_segment(key: str) -> str:
    """`key` as one segment of a download link: percent-encoded, and within any filesystem's name limit.

    A browser rewrites a segment that is empty or all dots, and a filesystem refuses a name past its
    limit, so such a key has no link.
    """
    if key in ('', '.', '..'):
        raise ValueError(f'a static value with a key {key!r} has no link a browser keeps')
    encoded = quote(key, safe='')
    if len(encoded.encode()) > MAX_COMPONENT_BYTES:
        raise ValueError(
            f'a static value with a key of {len(encoded.encode())} encoded bytes has no link a file is named by'
        )
    return encoded


def _download_path(field_path: tuple[str, ...]) -> str:
    """`field_path` as the segments of a download link, one percent-encoded segment per key."""
    return '/'.join(_download_segment(key) for key in field_path)


def download_link(episode_id: int, field_path: tuple[str, ...]) -> str:
    """The download's path: one percent-encoded segment per key, so a `.`, `/`, `?` or space inside a key
    stays in its segment and two static values never share a link."""
    return _route(api_episode_static_field, episode_id=str(episode_id), field_path=_download_path(field_path))


def group_link(name: str) -> str:
    return _route(grouped_view, suffix=name)


def group_api_link(name: str) -> str:
    return _route(api_groups, suffix=name)


def _episode_page_affixes() -> tuple[str, str]:
    """What an episode page's link carries before and after the episode's index, read off the route's path."""
    route = next(r for r in app.routes if isinstance(r, APIRoute) and r.name == episode_viewer.__name__)
    before, _, rest = route.path.removeprefix('/').partition('{')
    return before, rest.partition('}')[2]


def _server_names() -> dict[str, str]:
    """Every name the page reads from the server rather than spelling it again: a route, a file, a field."""
    params, file = (field.name for field in fields(GroupFile))
    summary_column, summary_counts = (field.name for field in fields(ColumnSummary))
    count_value, count_count = (field.name for field in fields(ValueCount))
    before_index, after_index = _episode_page_affixes()
    return {
        'dataset_status': _route(api_dataset_status),
        'dataset_info': _route(api_dataset_info),
        'episodes_api': _route(api_episodes),
        'api_file_suffix': API_FILE_SUFFIX,
        'episode_page_before': before_index,
        'episode_page_after': after_index,
        'group_index_file': GROUP_INDEX_FILE,
        'entry_params': params,
        'entry_file': file,
        'group_filters': GROUP_FILTERS,
        'filter_values': FILTER_VALUES,
        'dataset_summary': DATASET_SUMMARY,
        'summary_column': summary_column,
        'summary_counts': summary_counts,
        'count_value': count_value,
        'count_count': count_count,
    }


def _page_context() -> dict[str, Any]:
    """The template context every page shares."""
    home_page = app_state.get('home_page')
    group_tables = app_state.get('group_tables_cfg', {})

    nav_items = []
    episodes_url = episodes_link() if home_page else '.'

    # If home_page is set, it goes first
    if home_page and home_page in group_tables:
        label = home_page.replace('_', ' ').title()
        nav_items.append({'name': home_page, 'url': '.', 'label': label})

    # Other group links
    for group_name in group_tables.keys():
        if group_name == home_page:
            continue  # Already added as home
        url = group_link(group_name)
        label = group_name.replace('_', ' ').title()
        nav_items.append({'name': group_name, 'url': url, 'label': label})

    # Episodes link last (unless it's the home page)
    if home_page:
        nav_items.append({'name': 'episodes', 'url': episodes_url, 'label': 'Episodes'})
    else:
        # Episodes is home, insert at beginning
        nav_items.insert(0, {'name': 'episodes', 'url': '.', 'label': 'Episodes'})

    pages = _page_config()
    return {
        'nav_items': nav_items,
        'server_names': _server_names(),
        'asset_link': asset_link,
        'home_page': home_page,
        'episodes_url': episodes_url,
        'base_href': pages.base_href,
        'title': pages.title or _shown_root(),
        'show_paths': pages.show_paths,
        'static_export': pages.static_export,
        'attribution': pages.attribution,
    }


@app.get('/', response_class=HTMLResponse)
async def index(request: Request):
    home_page = app_state.get('home_page')
    if home_page:
        # Render group view as home page
        return templates.TemplateResponse(
            request,
            'grouped.html',
            {'api_endpoint': group_api_link(str(home_page)), **_page_context(), 'current_page': home_page},
        )
    # Default: render episodes
    return templates.TemplateResponse(request, 'index.html', {**_page_context(), 'current_page': 'episodes'})


@app.get('/episodes', response_class=HTMLResponse)
async def episodes_view(request: Request):
    """Episodes list view (used when home_page is set to a group)."""
    return templates.TemplateResponse(request, 'index.html', {**_page_context(), 'current_page': 'episodes'})


def normalized_base_href(value: str) -> str:
    """`value` with the trailing slash a relative link needs.

    Only a path at the server root: a relative one, a netloc, a query or a fragment each send a
    relative link somewhere other than the prefix, and so does a path opening with two slashes, which
    a browser reads as a host. A browser resolves a dot segment and a backslash before it reads the
    `<base>`, so a path holding one names a different prefix than it shows. A host decodes an encoded
    slash or backslash once, so a segment holding one names a different prefix on the host than in the
    browser.
    """
    parts = urlsplit(value)
    rooted = parts.path.startswith('/') and not parts.path.startswith('//')
    if parts.scheme or parts.netloc or parts.query or parts.fragment or not rooted:
        raise ValueError(f'base_href must be a path at the server root and nothing else, got {value!r}')
    segments = [unquote(segment) for segment in parts.path.split('/')]
    if any(segment in ('.', '..') or '/' in segment or '\\' in segment for segment in segments):
        raise ValueError(
            f'base_href must hold no dot segment and no slash or backslash inside a segment, got {value!r}'
        )
    return parts.path if parts.path.endswith('/') else parts.path + '/'


def configure_pages(
    *,
    base_href: str = '/',
    title: str = '',
    show_paths: bool = True,
    static_export: bool = False,
    asset_dir: PurePosixPath = DEFAULT_ASSET_DIR,
    attribution: Attribution | None = None,
) -> None:
    """Set where the pages are served and what they show.

    `base_href` is the path at the server root every page link and API call resolves against. `title` is
    the header text, the dataset root when empty. `show_paths` says whether a page reports where the
    dataset lives. `static_export` makes the pages read the files a static export writes. `asset_dir` is
    the directory under the asset route the pages read the app's own scripts, styles and viewer from.
    `attribution` is the publisher; None names nobody.
    """
    app_state[_PAGE_CONFIG_KEY] = PageConfig(
        base_href=normalized_base_href(base_href),
        title=title,
        show_paths=show_paths,
        static_export=static_export,
        asset_dir=validated_asset_dir(asset_dir),
        attribution=attribution,
    )


def install_dataset(dataset: Dataset) -> None:
    """Serve `dataset` from now on."""
    app_state['dataset'] = dataset
    _api_cache.clear()
    app_state['loading_state'] = False


_APP_STATE_HELD = threading.Lock()


@contextmanager
def app_state_restored() -> Iterator[None]:
    """Hold the app's state for the block and give it back on exit; a second holder waits."""
    with _APP_STATE_HELD:
        saved = dict(app_state)
        try:
            yield
        finally:
            app_state.clear()
            app_state.update(saved)
            _api_cache.clear()


# The field of a static value's sidebar entry that holds its download link.
DOWNLOAD_LINK = '__download__'


def is_download(value: object) -> bool:
    """Whether a static value reaches a page as a download link rather than inline."""
    return isinstance(value, bytes) or (isinstance(value, str) and len(value) > 1024)


def _downloads(value: object, prefix: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], object]]:
    if is_download(value):
        yield prefix, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _downloads(item, prefix + (key,))
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from _downloads(item, prefix + (str(index),))


def download_paths(static: dict) -> Iterator[tuple[str, ...]]:
    """The key path of every static value an episode page links as a download; a list or tuple item by its index.

    Each key is one URL segment, so distinct paths never share a link. A key that makes no segment —
    empty, `.`, `..`, or past a file name's limit once encoded — is refused.
    """
    for key_path, _ in _downloads(static, ()):
        _download_path(key_path)
        yield key_path


def holds_download(value: object) -> bool:
    """Whether a page links `value`, or a value inside it, as a download."""
    return next(_downloads(value, ()), None) is not None


_MISSING = object()


def _list_index(key: str, items: Sequence[object]) -> int | None:
    """The index `key` names into `items`, spelled as `str` spells it and within the length; None otherwise."""
    if not (key.isascii() and key.isdigit() and len(key) <= len(str(len(items)))):
        return None
    index = int(key)
    return index if key == str(index) and index < len(items) else None


def _value_at(static: dict, key_path: Sequence[str]) -> object:
    """The value each key of `key_path` names in turn into `static`, or `_MISSING`.

    Every key is one path segment, so a key holding a dot (`link0.stl`) is one step; a list or a tuple is
    walked by an index.
    """
    value: object = static
    for key in key_path:
        if isinstance(value, list | tuple):
            index = _list_index(key, value)
            if index is None:
                return _MISSING
            value = value[index]
        elif isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return _MISSING
    return value


def download_at(static: dict, key_path: tuple[str, ...]) -> bytes | str | None:
    """The value a page links as a download at `key_path` into `static`, a list or tuple item by its index; None
    where `static` holds no download there."""
    value = _value_at(static, key_path)
    return cast(bytes | str, value) if is_download(value) else None


class DownloadKind(StrEnum):
    """What a download is, as the page tells them apart."""

    BYTES = 'bytes'
    TEXT = 'text'


@dataclass(frozen=True)
class DownloadMetadata:
    """What a page says about a download beside its link: its kind, and its size in bytes."""

    type: DownloadKind
    size: int


def download_metadata(value: bytes | str) -> DownloadMetadata:
    if isinstance(value, bytes):
        return DownloadMetadata(DownloadKind.BYTES, len(value))
    return DownloadMetadata(DownloadKind.TEXT, len(value.encode()))


@app.get('/episode/{episode_id}', response_class=HTMLResponse)
@require_dataset
async def episode_viewer(request: Request, episode_id: int):
    ds = cast(Dataset, app_state.get('dataset'))

    try:
        episode = cast(Episode, ds[episode_id])
    except IndexError as e:
        raise HTTPException(status_code=404, detail='Episode not found') from e

    meta = episode.meta
    size_mb = meta.get('size_mb')
    size_mb_display = f'{size_mb:.2f}' if isinstance(size_mb, int | float) else None
    seek_timeline = sampled_duration_timeline(episode)
    # A string: a clock reading can pass 2**53, where a JavaScript number loses nanoseconds.
    seek_start_ns = None if seek_timeline is None else str(replay_axes(episode).starts[seek_timeline])

    def _make_serializable(obj, key_path=()):
        if is_download(obj):
            return {DOWNLOAD_LINK: download_link(episode_id, key_path), **asdict(download_metadata(obj))}
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, dict):
            return {k: _make_serializable(v, key_path + (k,)) for k, v in obj.items()}
        if isinstance(obj, list | tuple):
            return [_make_serializable(v, key_path + (str(i),)) for i, v in enumerate(obj)]
        return obj

    return templates.TemplateResponse(
        request,
        'episode.html',
        {
            'episode_id': episode_id,
            'num_episodes': len(ds),
            'prev_link': episode_link((episode_id - 1) % len(ds)),
            'next_link': episode_link((episode_id + 1) % len(ds)),
            'viewer_path': asset_link(f'{VIEWER_DIR}/{rr.__version__}/index.html') + '?v=2',
            'seek_timeline': seek_timeline,
            'seek_start_ns': seek_start_ns,
            'task': episode.static.get(keys.TASK, None),
            'rrd_path': episode_rrd_link(episode_id),
            'episode_path': meta.get(META_PATH),
            'episode_size_mb': size_mb_display,
            'static_data': _make_serializable(episode.static),
            **_page_context(),
        },
    )


@app.get(f'/{API_ROUTE}/dataset_info')
@require_dataset
async def api_dataset_info():
    ds = cast(Dataset, app_state['dataset'])
    return {'root': _shown_root(), 'num_episodes': len(ds), DATASET_SUMMARY: _dataset_summary(ds)}


def _dataset_summary(ds: Dataset) -> dict | None:
    """The summary column's counts over `ds`, read once per dataset and table settings; None with no summary column."""
    key = cast(str | None, app_state[_SUMMARY_COLUMN_KEY])
    if key is None:
        return None
    cache_key = ('dataset_summary',)
    if cache_key not in _api_cache:
        cfg = cast(TableConfig, app_state['episode_table_cfg'])[key]
        _api_cache[cache_key] = asdict(column_summary(ds, key, cfg))
    return _api_cache[cache_key]


@dataclass
class RendererConfig:
    """Custom cell renderer sent to the frontend.

    Attributes:
        type: Renderer type dispatched in app.js — ``'badge'`` or ``'icon'``.
        options: Value-keyed mapping. For badges: ``{value: {'label', 'variant'}}``.
            For icons: ``{value: {'src', 'label?', 'tags?', 'class?', 'href?'}}``.
            Icon entries may include:
              - ``tags``: list of string labels rendered as chips below the name.
              - ``class``: CSS class added to the cell element (useful for row-level
                styling via ``tr:has(.my-class)``).
              - ``href``: makes the name a link. ``{value}`` in the string is replaced
                with the URL-encoded raw cell value.
            The reserved key ``'_tagStyles'`` maps tag names to style dicts
            ``{'bg', 'color', 'border'}`` applied as inline styles on tag chips.
    """

    type: str
    options: dict = field(default_factory=dict)


@dataclass
class ColumnConfig:
    """Column definition for an episodes or grouped table.

    Attributes:
        label: Header text shown in the table.
        format: Printf-style format string, e.g. ``'%.1f'``, ``'%Y-%m-%d %H:%M'``.
        default: Fallback value when the cell is None/missing.
        renderer: Optional custom renderer (badge, icon, …).
        filter: Whether to show a client-side filter dropdown for this column.
        display: Whether to draw the column. A False column still carries its value to the page and
            still filters, so a View link filters on it, but the page draws no header, cell or dropdown.
    """

    label: str
    subtitle: str | None = None
    format: str | None = None
    default: Any = None
    renderer: RendererConfig | None = None
    filter: bool = False
    display: bool = True
    align: str | None = None
    sortable: bool = True


@dataclass
class SortConfig:
    """Default sort order for a table.

    Attributes:
        column: Column key to sort by.
        direction: ``'asc'`` or ``'desc'``.
    """

    column: str
    direction: str = 'desc'


TableConfig = dict[str, ColumnConfig]


@singledispatch
def _without_signals(episode: Episode, exclude: Callable[[str], bool]) -> Episode:
    """A view for computing bounds after excluding signals by name, including in static tables."""
    return Identity(remove=[name for name in episode if exclude(name)])(episode)


@dataclass
class GroupTableConfig:
    """Configuration for a grouped table view (e.g. leaderboard).

    Attributes:
        group_keys: Column key(s) to group episodes by. A single string or tuple of strings.
        group_fn: Aggregation function that takes a list of episodes and returns a row dict. In a static
            export an episode holds its static values a page shows inline, its downloads at the episode table's
            columns, its meta and the bounds of each of its signals, and no signal.
        format_table: Column definitions for the output table.
        group_filter_keys: Server-side filter dropdowns — maps column key to display label.
        default_sort: Initial sort order applied on first page load.
    """

    group_keys: str | tuple[str, ...]
    group_fn: Any  # Callable[[list[Episode]], dict]
    format_table: TableConfig
    group_filter_keys: dict[str, str] = field(default_factory=dict)
    default_sort: SortConfig | None = None


@dataclass(frozen=True)
class ValueCount:
    """How many episodes hold one value of the summary column."""

    value: Any
    count: int


@dataclass(frozen=True)
class ColumnSummary:
    """The values of one episode-table column, with the count of each, for the page header.

    `column` is the column as the episode table sends it, so the header draws a value as a cell does.
    """

    column: dict[str, Any]
    counts: list[ValueCount]


# The value types a summary column counts. Each counts apart, so `True` and `1` are two values.
SUMMARY_VALUE_TYPES = (str, int, float, bool)


def _plain(value: Any) -> Any:
    """An enum member as its value, as the episode table sends it; any other value as it is."""
    return value.value if isinstance(value, Enum) else value


def summary_value(index: int, episode: Episode, key: str, cfg: ColumnConfig) -> Any:
    """The value episode `index` holds in the `key` column of the episode table, as the summary counts it.

    An absent value is the column default. None means the episode is not counted. Raises ValueError on a value that
    is not one of `SUMMARY_VALUE_TYPES`.
    """
    stored = {INDEX_COLUMN: index, **episode_table_row(index, episode)}.get(key)
    value = _plain(cfg.default if stored is None else stored)
    if value is not None and type(value) not in SUMMARY_VALUE_TYPES:
        raise ValueError(
            f'summary_column {key!r} holds a {type(value).__name__} in episode {index}; a summary counts '
            f'{", ".join(kind.__name__ for kind in SUMMARY_VALUE_TYPES)} values only'
        )
    return value


def check_summary_value(index: int, episode: Episode) -> None:
    """Raise ValueError when episode `index` holds a value the configured summary column cannot count."""
    key = cast(str | None, app_state[_SUMMARY_COLUMN_KEY])
    if key is not None:
        summary_value(index, episode, key, cast(TableConfig, app_state['episode_table_cfg'])[key])


def column_summary(ds: Dataset, key: str, cfg: ColumnConfig) -> ColumnSummary:
    """The value each episode holds in the `key` column of the episode table, with its count.

    Each value is the one `summary_value` reads. The values a renderer lists come first, in its order, and the
    others follow by count.
    """
    counts: Counter[tuple[type, Any]] = Counter()
    for index, episode in enumerate(ds):
        value = summary_value(index, episode, key, cfg)
        if value is not None:
            counts[type(value), value] += 1
    options = (_plain(option) for option in (cfg.renderer.options if cfg.renderer else ()))
    listed = {(type(option), option): rank for rank, option in enumerate(options)}

    def place(item: tuple[tuple[type, Any], int]) -> tuple[int, int, str, str]:
        (kind, value), count = item
        return listed.get((kind, value), len(listed)), -count, kind.__name__, str(value)

    (column,), _, _ = parse_table_cfg({key: cfg})
    return ColumnSummary(column, [ValueCount(value, n) for (_, value), n in sorted(counts.items(), key=place)])


def parse_table_cfg(table_cfg: TableConfig) -> tuple:
    columns = []
    formatters = {}
    defaults = {}
    for key, cfg in table_cfg.items():
        column: dict[str, Any] = {'key': key, 'label': cfg.label}
        formatters[key] = cfg.format
        defaults[key] = cfg.default

        if cfg.subtitle:
            column['subtitle'] = cfg.subtitle

        if cfg.align:
            column['align'] = cfg.align

        if cfg.renderer:
            column['renderer'] = asdict(cfg.renderer)

        if cfg.filter:
            column['filter'] = cfg.filter

        if not cfg.display:
            column['display'] = False

        if not cfg.sortable:
            column['sortable'] = False

        columns.append(column)
    return columns, formatters, defaults


def filter_spelling(value: object) -> str | None:
    """The string a page offers a static value as and sends back in a query; None for an absent value."""
    return None if value is None else str(value)


def episode_table_row(index: int, episode: Episode) -> dict:
    """The mapping the episode table reads its cells from: the static values and the synthetic columns."""
    duration = None
    timeline = sampled_duration_timeline(episode)
    if timeline is not None:
        # Count from the first sample of any stream. `Episode.bounds` starts at the latest first sample.
        bounds = episode._signal_bounds_on((timeline,))
        first = min(bound.start[timeline] for bound in bounds)
        last = max(bound.finish[timeline] for bound in bounds)
        duration = (last - first) / 1e9
    return {EPISODE_INDEX_FIELD: index, META_FIELD: episode.meta, DURATION_COLUMN: duration, **episode.static}


@app.get(f'/{API_ROUTE}/episodes')
@require_dataset
async def api_episodes(request: Request):
    cache_key = ('episodes', tuple(sorted(request.query_params.items())))
    if cache_key in _api_cache:
        return _api_cache[cache_key]

    ds = cast(Dataset, app_state['dataset'])
    config = cast(TableConfig, app_state['episode_table_cfg'])
    columns, formatters, defaults = parse_table_cfg(config)
    filters = {k: v for k, v in request.query_params.items() if v}

    def matches(ep: Episode) -> bool:
        return all(filter_spelling(ep.static.get(k)) == v for k, v in filters.items())

    ep_it = (episode_table_row(i, ep) for i, ep in enumerate(ds) if matches(ep))
    episodes = get_episodes_list(ep_it, list(config), formatters=formatters, defaults=defaults)
    result = {'columns': columns, 'episodes': episodes}
    _api_cache[cache_key] = result
    return result


def _group_id(episode: Episode, group_keys: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple(episode.static.get(k) for k in group_keys)


def _grouped(
    ds: Dataset, group_keys: tuple[str, ...], filter_keys: Iterable[str], active_filters: dict[str, str]
) -> tuple[dict[str, set[str]], dict[tuple[Any, ...], list[Episode]]]:
    """The values each filter offers, and the episodes that match `active_filters`, by group id."""
    offered: dict[str, set[str]] = {key: set() for key in filter_keys}
    groups: dict[tuple[Any, ...], list[Episode]] = defaultdict(list)
    for episode in ds:
        # Every value is offered, whichever filters are active
        for filter_key in offered:
            spelling = filter_spelling(episode.static.get(filter_key))
            if spelling is not None:
                offered[filter_key].add(spelling)
        if all(filter_spelling(episode.static.get(key)) == value for key, value in active_filters.items()):
            groups[_group_id(episode, group_keys)].append(episode)
    return offered, groups


@app.get(f'/{API_ROUTE}' + '/groups/{suffix}')
@require_dataset
async def api_groups(request: Request, suffix: str):
    cache_key = ('groups', suffix, tuple(sorted(request.query_params.items())))
    if cache_key in _api_cache:
        return _api_cache[cache_key]

    ds = app_state.get('dataset')
    group_tables = app_state.get('group_tables_cfg', {})
    if not isinstance(group_tables, dict) or suffix not in group_tables:
        raise HTTPException(
            status_code=404,
            detail=f'Group configuration "{suffix}" not found, available: {", ".join(group_tables.keys())}',
        )

    cfg = group_tables[suffix]
    group_keys = (cfg.group_keys,) if isinstance(cfg.group_keys, str) else cfg.group_keys

    # Ensure group keys are visible in the output table
    for k in group_keys:
        assert k in cfg.format_table, f'Group key {k} not found in format_table'

    columns, formatters, defaults = parse_table_cfg(cfg.format_table)

    # Take only those query parameters that are in group_filter_keys
    active_filters = {}
    for filter_key in cfg.group_filter_keys:
        filter_value = request.query_params.get(filter_key)
        if filter_value:
            active_filters[filter_key] = filter_value

    offered, groups = _grouped(cast(Dataset, ds), group_keys, cfg.group_filter_keys, active_filters)
    group_filters = {
        key: {'label': label or key, FILTER_VALUES: sorted(offered[key])}
        for key, label in cfg.group_filter_keys.items()
    }

    rows = []
    for group_id, episodes in groups.items():
        key_fields = {k: group_id[i] for i, k in enumerate(group_keys)}
        rows.append({**key_fields, META_FIELD: {GROUP_META_KEY: key_fields}, **cfg.group_fn(episodes)})

    episodes = get_episodes_list(rows, cfg.format_table.keys(), formatters=formatters, defaults=defaults)
    result = {'columns': columns, 'episodes': episodes, GROUP_FILTERS: group_filters}
    if cfg.default_sort:
        result['default_sort'] = asdict(cfg.default_sort)
    _api_cache[cache_key] = result
    return result


@app.get('/groups/{suffix}', response_class=HTMLResponse)
async def grouped_view(request: Request, suffix: str):
    return templates.TemplateResponse(
        request, 'grouped.html', {'api_endpoint': group_api_link(suffix), **_page_context(), 'current_page': suffix}
    )


@app.get(f'/{API_ROUTE}/dataset_status')
async def api_dataset_status():
    return {
        'loading': app_state['loading_state'],
        'loaded': app_state.get('dataset', None) is not None,
        'repo_id': _shown_root(),
    }


def _static_at(static: dict, key_path: Sequence[str]) -> object:
    """The value `key_path` names into `static`, or an HTTP 404 where `static` holds none there."""
    value = _value_at(static, key_path)
    if value is _MISSING:
        raise HTTPException(status_code=404, detail=f'Field not found: {"/".join(key_path)}')
    return value


def _content_disposition(disposition: str, filename: str) -> str:
    """The `Content-Disposition` value naming a download `filename`; a name outside the plain ASCII characters,
    a `/` included, is percent-encoded."""
    encoded = quote(filename, safe='')
    if encoded == filename:
        return f'{disposition}; filename="{filename}"'
    return f"{disposition}; filename*=utf-8''{encoded}"


@app.get(f'/{API_ROUTE}' + '/episode/{episode_id}/static/{field_path:path}')
@require_dataset
async def api_episode_static_field(episode_id: int, field_path: str, request: Request):
    ds = app_state.get('dataset')
    try:
        episode = ds[episode_id]
    except IndexError as e:
        raise HTTPException(status_code=404, detail='Episode not found') from e

    # The raw path keeps `%2F` apart from a `/` that separates two keys, which the decoded path loses.
    prefix = '/' + _route(api_episode_static_field, episode_id=str(episode_id), field_path='')
    tail = request.scope['raw_path'].decode('ascii').split('?', 1)[0].removeprefix(prefix)
    key_path = [unquote(segment) for segment in tail.split('/')]
    value = _static_at(episode.static, key_path)
    filename = key_path[-1]
    if isinstance(value, bytes):
        return Response(
            content=value,
            media_type='application/octet-stream',
            headers={'Content-Disposition': _content_disposition('attachment', filename)},
        )
    if isinstance(value, str):
        return Response(
            content=value.encode(),
            media_type='text/plain; charset=utf-8',
            headers={'Content-Disposition': _content_disposition('inline', f'{filename}.txt')},
        )
    raise HTTPException(status_code=400, detail=f'Field {"/".join(key_path)} is not downloadable')


@dataclass(frozen=True)
class _RecordingSettings:
    """What the app builds each recording from."""

    dataset: Dataset
    max_hz: float
    max_resolution: int
    layout: ReplayLayout | None


def _recording_settings() -> _RecordingSettings:
    return _RecordingSettings(
        dataset=cast(Dataset, app_state['dataset']),
        max_hz=cast(float, app_state['max_hz']),
        max_resolution=cast(int, app_state['max_resolution']),
        layout=cast(ReplayLayout | None, app_state['layout']),
    )


def _recording_cache_path(episode_id: int) -> Path:
    settings = _recording_settings()
    return _get_rrd_cache_path(episode_id, settings.max_hz, settings.max_resolution, settings.layout)


def _recording_chunks_cached(settings: _RecordingSettings, episode_id: int, cache_path: Path) -> Iterator[bytes]:
    """The recording's chunks as they are built, written to `cache_path`; the path names a complete file only."""
    fd, name = tempfile.mkstemp(dir=cache_path.parent, prefix=f'{cache_path.name}.', suffix='.partial')
    partial = Path(name)
    published = False
    try:
        with os.fdopen(fd, 'wb') as cache_file:
            for chunk in stream_episode_rrd(
                settings.dataset,
                episode_id,
                max_hz=settings.max_hz,
                max_resolution=settings.max_resolution,
                layout=settings.layout,
            ):
                cache_file.write(chunk)
                yield chunk
        os.replace(partial, cache_path)
        published = True
    finally:
        if not published:
            partial.unlink(missing_ok=True)


def ensure_episode_rrd(episode_id: int) -> Path:
    """Build the recording of `episode_id` into the cache when the cache holds none, and answer its path."""
    cache_path = _recording_cache_path(episode_id)
    if not cache_path.exists():
        for _ in _recording_chunks_cached(_recording_settings(), episode_id, cache_path):
            pass
    return cache_path


@app.get(f'/{API_ROUTE}' + '/episode_rrd/{episode_id}')
@require_dataset
async def api_episode_rrd(episode_id: int):
    cache_path = _recording_cache_path(episode_id)
    if cache_path.exists():
        logging.debug(f'Serving cached RRD for episode {episode_id} from {cache_path}')
        return FileResponse(cache_path, media_type='application/octet-stream', filename=f'episode_{episode_id}.rrd')
    return StreamingResponse(
        _recording_chunks_cached(_recording_settings(), episode_id, cache_path),
        media_type='application/octet-stream',
        headers={'Content-Disposition': f'attachment; filename=episode_{episode_id}.rrd'},
    )


@cfn.config()
def default_table() -> TableConfig:
    return {
        INDEX_COLUMN: ColumnConfig(label='#', format='%d'),
        DURATION_COLUMN: ColumnConfig(label='Duration', format='%.2f sec'),
        'task': ColumnConfig(label='Task', filter=True),
    }


def _as_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """The host parsed as an IP literal, or None when it is a name. A name is never resolved here."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _local_ip_addresses(version: int | None = None) -> list[str]:
    """Every IP address on a local interface, of `version` when one is named.

    An IPv6 link-local address is left out: it carries a zone no URL a browser is given can name.
    """
    addresses: list[str] = []
    for interface in psutil.net_if_addrs().values():
        for addr in interface:
            if addr.family not in (socket.AF_INET, socket.AF_INET6):
                continue
            ip = _as_ip(addr.address.split('%')[0])
            if ip is None or (version is not None and ip.version != version):
                continue
            if ip.version == 6 and ip.is_link_local:
                continue
            if str(ip) not in addresses:
                addresses.append(str(ip))
    return addresses


def _served_addresses(host: str) -> list[str]:
    """The addresses a server bound to `host` answers on.

    A concrete host answers on itself, a name on itself. A wildcard answers on the local addresses
    of the family it binds: `0.0.0.0` and an empty host listen on AF_INET alone, `::` takes IPv4 too.
    """
    if host == '':
        return _local_ip_addresses(version=4)
    ip = _as_ip(host)
    if ip is None:
        return [host]
    if not ip.is_unspecified:
        return [str(ip)]
    return _local_ip_addresses() if ip.version == 6 else _local_ip_addresses(version=4)


def _is_loopback(host: str) -> bool:
    ip = _as_ip(host)
    return ip.is_loopback if ip is not None else host == 'localhost'


def _access_url(scheme: str, host: str, port: int) -> str:
    """The URL a browser reaches `host` on."""
    ip = _as_ip(host)
    literal = f'[{host}]' if ip is not None and ip.version == 6 else host
    return f'{scheme}://{literal}:{port}'


@dataclass(frozen=True)
class _SelfSignedCert:
    keyfile: Path
    certfile: Path


def _generate_self_signed_cert(hosts: list[str]) -> _SelfSignedCert:
    """A self-signed certificate naming every host the server answers on.

    The subject is a fixed name: a client matches `subjectAltName` (RFC 6125), and X.509 caps the
    subject CN at 64 bytes, which a longer host name exceeds. An IP entry drops its zone, which
    OpenSSL refuses as a bad address.
    """
    entries = [f'IP:{host.split("%")[0]}' if _as_ip(host) is not None else f'DNS:{host}' for host in hosts]

    ssl_dir = Path(tempfile.mkdtemp(prefix='positronic-ssl-'))
    keyfile, certfile = ssl_dir / 'key.pem', ssl_dir / 'cert.pem'
    subprocess.run(
        [
            'openssl',
            'req',
            '-x509',
            '-newkey',
            'rsa:2048',
            '-keyout',
            keyfile,
            '-out',
            certfile,
            '-days',
            '365',
            '-nodes',
            '-subj',
            '/CN=positronic-dataset-viewer',
            '-addext',
            f'subjectAltName={",".join([*entries, "DNS:localhost"])}',
        ],
        check=True,
        capture_output=True,
    )
    atexit.register(shutil.rmtree, ssl_dir, True)
    return _SelfSignedCert(keyfile, certfile)


def configure_tables(
    *,
    root: str,
    cache_dir: Path,
    ep_table_cfg: TableConfig | None,
    group_tables: dict[str, GroupTableConfig] | None,
    home_page: str | None,
    max_resolution: int,
    max_hz: float,
    layout: ReplayLayout | None,
    summary_column: str | None = None,
) -> None:
    """Set what the tables show and how a recording is built.

    `ep_table_cfg` maps an episode's static keys to the columns of the episode table. `group_tables` holds
    each grouped table by name, and `home_page` names the one served at the root, or None for the episodes.
    `summary_column` names a column of the episode table with no format whose values the page header counts, or
    None for no count.
    A recording's videos are re-encoded down to `max_resolution` on the long side, and its raw image streams and
    its numeric signals with a known nanosecond clock are thinned to `max_hz`; 0 disables thinning. It shows its
    views as `layout` places them, or as `stream_episode_rrd` places them without one. `root` is the dataset
    path the pages report, and the recordings are cached under `cache_dir`. A table response cached under
    the previous settings is dropped.
    """
    episode_columns = set(ep_table_cfg or {})
    for name, cfg in (group_tables or {}).items():
        if not _is_one_path_segment(name):
            raise ValueError(
                f'a group name is one URL path segment of at most {MAX_COMPONENT_BYTES} letters, digits, "_", "-" '
                f'and ".", got {name!r}'
            )
        group_keys = (cfg.group_keys,) if isinstance(cfg.group_keys, str) else cfg.group_keys
        for key in (*group_keys, *cfg.group_filter_keys):
            if key not in episode_columns:
                raise ValueError(
                    f'group table {name!r} sends {key!r} to a View link, and it is no column of the episode '
                    f'table, so the flat table cannot filter on it; the episode columns are {sorted(episode_columns)}'
                )
    if home_page and home_page not in (group_tables or {}):
        raise ValueError(f'home_page {home_page!r} names no group table; the tables are {sorted(group_tables or {})}')
    if summary_column is not None and summary_column not in episode_columns:
        raise ValueError(
            f'summary_column {summary_column!r} is no column of the episode table; '
            f'the columns are {sorted(episode_columns)}'
        )
    if summary_column is not None and (ep_table_cfg or {})[summary_column].format is not None:
        raise ValueError(f'summary_column {summary_column!r} has a format; the header shows a raw value only')
    app_state['root'] = root
    app_state['cache_dir'] = cache_dir
    app_state['episode_table_cfg'] = ep_table_cfg or {}
    app_state['group_tables_cfg'] = group_tables or {}
    app_state['max_resolution'] = max_resolution
    app_state['max_hz'] = max_hz
    app_state['layout'] = layout
    app_state['home_page'] = home_page
    app_state[_SUMMARY_COLUMN_KEY] = summary_column
    _api_cache.clear()


@cfn.config(
    dataset=positronic.cfg.ds.local_all,
    ep_table_cfg=default_table,
    max_resolution=DEFAULT_MAX_RESOLUTION,
    group_tables=None,
)
def main(
    dataset: Dataset,
    ep_table_cfg: TableConfig | None,
    max_resolution: int,
    max_hz: float = DEFAULT_MAX_HZ,
    cache_dir: str = '~/.cache/positronic/server/',
    host: str = '0.0.0.0',
    port: int = 8400,
    debug: bool = False,
    https: bool = True,
    reset_cache: bool = False,
    group_tables: dict[str, GroupTableConfig] | None = None,
    home_page: str | None = None,
    base_href: str = '/',
    title: str = '',
    show_paths: bool = True,
    layout: ReplayLayout | None = None,
    summary_column: str | None = None,
):
    """Visualize a Dataset with Rerun.

    Each signal retains its timeline names. Known nanosecond clocks use durations from their first sample in the
    episode; other names use integer sequences.
    The initial timeline is `harness.world`, `received.world`, `recorded`, another known clock, or the first available
    name. A signal on `recorded` alone is also put on the initial timeline.

    Episode viewer URL params (`t` and `ts_ns` require a known nanosecond clock):
        /episode/<id>?t=<seconds>      — open paused at seconds from episode start
        /episode/<id>?ts_ns=<nanos>    — open paused at a nanosecond timestamp of the clock as recorded
        /episode/<id>?embed            — for a frame in another page: no site menu, dataset title or episode navigation

    Args:
        dataset: Dataset to visualize
        max_resolution: Long side an episode RRD's videos are re-encoded down to
        max_hz: Rate cap for raw image streams and numeric signals with a known nanosecond clock; 0 disables thinning
        cache_dir: Directory to cache generated RRD files
        host: Server host
        port: Server port
        debug: Enable debug logging
        reset_cache: If True, clear cache_dir at startup
        ep_table_cfg: Mapping of episode static data keys to display in episode list,
            where the value is either:
            - A string label to display as the column header
            - A dict with 'label' and optional 'format' and 'renderer' keys
                - 'label': Column header label
                - 'format': (optional) Format string for displaying the value
                - 'default': (optional) Default value to use if the actual value is missing
                - 'renderer': (optional) Renderer configuration for custom display
                - 'filter': (optional) Boolean indicating if the column is filterable

            There are special keys:
            - '__index__': Episode index
            - '__duration__': Episode duration in seconds

            Example:
            {
                '__duration__': {'label': 'Duration', 'format': '%.2f sec'},
                'task': 'Task',
                'status': {
                    'label': 'Status',
                    'renderer': {
                        'type': 'badge',
                        'options': {
                            'degraded': {'label': 'Degraded', 'variant': 'danger'},
                            'assist': {'label': 'Assist', 'variant': 'warning'},
                            'pass': {'label': 'Pass', 'variant': 'success'},
                        },
                    },
                },
            }
        group_tables: Mapping of group name to GroupTableConfig
        base_href: Path at the server root that every page link and API call resolves against
        title: Header text; the dataset root when empty
        show_paths: Whether the pages report where the dataset lives
        layout: Where an episode's replay shows its views, for example
            ``positronic.cfg.dataset_viewer.single_arm_replay_layout``. None keeps the default replay
        summary_column: A column of the episode table whose values the page header counts; None shows no count
    """
    root = get_dataset_root(dataset) or 'unknown_dataset'
    deb_level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(level=deb_level, format='%(asctime)s - %(levelname)s - %(message)s')

    # configuronic passes this CLI value through uncoerced.
    cache_root = Path(cache_dir).expanduser()
    configure_tables(
        root=root,
        cache_dir=cache_root,
        ep_table_cfg=ep_table_cfg,
        group_tables=group_tables,
        home_page=home_page,
        max_resolution=max_resolution,
        max_hz=max_hz,
        layout=layout,
        summary_column=summary_column,
    )
    configure_pages(base_href=base_href, title=title, show_paths=show_paths)
    app_state['loading_state'] = True

    if reset_cache and cache_root.exists():
        logging.info(f'Clearing RRD cache directory: {cache_root.resolve()}')
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    logging.info(f'Loading dataset from: {root}')
    logging.info(f'RRD cache directory: {cache_root.resolve()}')

    def load_dataset():
        try:
            ds = CachedDataset(dataset)
            logging.info(f'Dataset loaded. Episodes: {len(ds)}')
            install_dataset(ds)
        except Exception as e:
            logging.error(f'Failed to load dataset: {e}', exc_info=True)
            app_state['loading_state'] = False

    # Load dataset in background
    t = threading.Thread(target=load_dataset, daemon=True)
    t.start()

    served = _served_addresses(host)
    cert = _generate_self_signed_cert(served) if https else None
    ssl_kwargs = {'ssl_keyfile': str(cert.keyfile), 'ssl_certfile': str(cert.certfile)} if cert else {}
    scheme = 'https' if https else 'http'

    exposed = [] if https else [address for address in served if not _is_loopback(address)]
    if exposed:
        logging.warning(
            f'Serving plain HTTP on {", ".join(exposed)}. A browser exposes WebCodecs only to a secure context, '
            f'so video panels fail to decode there with "VideoDecoder is not defined". Serve over HTTPS, or '
            f'reach the server on a loopback address.'
        )
    urls = [_access_url(scheme, address, port) for address in served] or [_access_url(scheme, host, port)]
    logging.info(f'Starting server on {", ".join(urls)}')

    uvicorn.run(app, host=host, port=port, log_level='debug' if debug else 'info', **ssl_kwargs)


@pos3.with_mirror()
def _internal_main():
    init_logging()
    cfn.cli(main)


if __name__ == '__main__':
    _internal_main()
