import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import threading
from collections import namedtuple
from dataclasses import asdict, fields, replace
from enum import Enum, StrEnum
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psutil
import pytest
import rerun as rr
from cryptography import x509
from cryptography.x509.oid import NameOID
from fastapi.testclient import TestClient

from pimm.time import RECEIVED_WORLD
from positronic import keys
from positronic.dataset import TimeBounds
from positronic.dataset.episode import META_PATH, META_UID, EpisodeContainer
from positronic.dataset.tests.utils import DummySignal
from positronic.dataset.vector import RECORDED_TIME
from positronic.dataset_viewer import web_app
from positronic.dataset_viewer.rerun_replay import DURATION_COLUMN, INDEX_COLUMN, ReplayLayout
from positronic.dataset_viewer.web_app import (
    _PAGE_CONFIG_KEY,
    API_FILE_SUFFIX,
    DATASET_SUMMARY,
    FILTER_VALUES,
    GROUP_FILTERS,
    GROUP_INDEX_FILE,
    MAX_COMPONENT_BYTES,
    VIEWER_DIR,
    VIEWER_PAGES,
    Attribution,
    ColumnConfig,
    ColumnSummary,
    GroupFile,
    GroupTableConfig,
    PageConfig,
    RendererConfig,
    ValueCount,
    _access_url,
    _generate_self_signed_cert,
    _get_rrd_cache_path,
    _is_loopback,
    _path_component,
    _route,
    _served_addresses,
    api_dataset_info,
    api_dataset_status,
    api_episodes,
    app,
    app_state,
    app_state_restored,
    asset_link,
    configure_pages,
    configure_tables,
    download_link,
    download_metadata,
    download_paths,
    episode_link,
    normalized_base_href,
    parse_table_cfg,
)

_Addr = namedtuple('_Addr', 'family address netmask broadcast ptp')

_INTERFACES = {
    'lo': [_Addr(socket.AF_INET, '127.0.0.1', None, None, None), _Addr(socket.AF_INET6, '::1', None, None, None)],
    'eth0': [
        _Addr(socket.AF_INET, '192.168.0.8', None, None, None),
        _Addr(socket.AF_INET6, 'fe80::1%eth0', None, None, None),
        _Addr(psutil.AF_LINK, '02:00:00:00:00:01', None, None, None),
    ],
    'vpn0': [_Addr(socket.AF_INET, '198.51.100.7', None, None, None)],
}


@pytest.fixture
def multi_homed(monkeypatch):
    monkeypatch.setattr(psutil, 'net_if_addrs', lambda: _INTERFACES)


def _certificate(hosts: list[str]) -> x509.Certificate:
    return x509.load_pem_x509_certificate(_generate_self_signed_cert(hosts).certfile.read_bytes())


def _alt_names(cert: x509.Certificate) -> x509.SubjectAlternativeName:
    return cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value


def test_wildcard_bind_serves_every_routable_local_address(multi_homed):
    assert _served_addresses('::') == ['127.0.0.1', '::1', '192.168.0.8', '198.51.100.7']


def test_an_ipv4_wildcard_advertises_no_address_its_listener_cannot_answer(multi_homed):
    assert _served_addresses('0.0.0.0') == ['127.0.0.1', '192.168.0.8', '198.51.100.7']
    assert '::1' in _served_addresses('::')


def test_every_spelling_of_the_wildcard_is_one(multi_homed):
    assert _served_addresses('0:0:0:0:0:0:0:0') == _served_addresses('::')
    assert _served_addresses('') == _served_addresses('0.0.0.0')


def test_a_wildcard_serves_an_ipv4_link_local_address(monkeypatch):
    monkeypatch.setattr(
        psutil, 'net_if_addrs', lambda: {'eth0': [_Addr(socket.AF_INET, '169.254.10.2', None, None, None)]}
    )
    assert _served_addresses('0.0.0.0') == ['169.254.10.2']


def test_concrete_bind_serves_only_the_address_it_binds(multi_homed):
    assert _served_addresses('198.51.100.7') == ['198.51.100.7']
    assert _served_addresses('127.0.0.1') == ['127.0.0.1']


def test_a_name_the_resolver_would_take_stays_a_name(multi_homed):
    assert _served_addresses('rig.local') == ['rig.local']
    assert _served_addresses('localhost') == ['localhost']


def test_certificate_names_every_served_address():
    names = _alt_names(_certificate(['198.51.100.7', '2001:db8::7']))

    assert set(names.get_values_for_type(x509.IPAddress)) == {
        ipaddress.ip_address('198.51.100.7'),
        ipaddress.ip_address('2001:db8::7'),
    }


def test_certificate_names_a_host_name_as_a_dns_entry():
    names = _alt_names(_certificate(['rig.local']))

    assert 'rig.local' in names.get_values_for_type(x509.DNSName)
    assert not names.get_values_for_type(x509.IPAddress)


def test_certificate_drops_a_zone_from_an_ip_it_names():
    names = _alt_names(_certificate(['fe80::1%eth0']))

    assert names.get_values_for_type(x509.IPAddress) == [ipaddress.ip_address('fe80::1')]


def test_certificate_carries_a_subject_a_long_host_name_would_overflow():
    host = 'a' * 60 + '.example.com'
    assert len(host.encode()) > 64
    cert = _certificate([host])

    assert cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value == 'positronic-dataset-viewer'
    assert host in _alt_names(cert).get_values_for_type(x509.DNSName)


def test_a_bind_naming_no_address_still_certifies():
    names = _alt_names(_certificate([]))

    assert 'localhost' in names.get_values_for_type(x509.DNSName)
    assert not names.get_values_for_type(x509.IPAddress)


def test_advertised_url_follows_the_bind_address():
    assert _access_url('http', '127.0.0.1', 8412) == 'http://127.0.0.1:8412'
    assert _access_url('https', '198.51.100.7', 8913) == 'https://198.51.100.7:8913'
    assert _access_url('https', 'rig.local', 8400) == 'https://rig.local:8400'


def test_advertised_url_brackets_an_ipv6_literal():
    assert _access_url('https', '::1', 8400) == 'https://[::1]:8400'


def test_a_loopback_bind_is_told_from_an_exposed_one(multi_homed):
    assert _is_loopback('127.0.0.1')
    assert _is_loopback('::1')
    assert _is_loopback('localhost')
    assert not _is_loopback('192.168.0.8')
    assert not _is_loopback('rig.local')


class _OneEpisodeDataset:
    def __init__(self, uid: str = 'ep-uid'):
        self._uid = uid

    def __getitem__(self, index):
        return SimpleNamespace(meta={META_UID: self._uid})


@pytest.fixture
def rrd_cache(tmp_path, monkeypatch):
    monkeypatch.setitem(app_state, 'dataset', _OneEpisodeDataset())
    monkeypatch.setitem(app_state, 'cache_dir', str(tmp_path))
    monkeypatch.setitem(app_state, 'root', str(tmp_path))

    def path_under(max_hz: float, max_resolution: int, layout: ReplayLayout | None = None) -> Path:
        return _get_rrd_cache_path(0, max_hz, max_resolution, layout)

    return path_under


def test_a_cached_rrd_written_under_other_caps_is_not_served(rrd_cache):
    assert rrd_cache(30.0, 640) != rrd_cache(30.0, 1280)
    assert rrd_cache(30.0, 640) != rrd_cache(60.0, 640)
    assert rrd_cache(30.000001, 640) != rrd_cache(30.000002, 640)


def test_the_same_caps_reach_the_same_cached_rrd(rrd_cache):
    assert rrd_cache(30.0, 640) == rrd_cache(30.0, 640)


def test_a_single_timeline_cached_rrd_is_not_reused(rrd_cache):
    current = rrd_cache(30.0, 640)
    old = current.parent / 'ep-uid-30.0hz-640px.rrd'
    old.write_bytes(b'single timeline recording')
    assert current != old
    assert not current.exists()


def test_a_cached_rrd_with_raw_clock_axes_is_not_reused(rrd_cache):
    current = rrd_cache(30.0, 640)
    old = current.parent / ('v4-' + current.name.split('-', 1)[1])
    old.write_bytes(b'recording with raw clock axes')
    assert current != old
    assert not current.exists()


_GRIP_LAYOUT = ReplayLayout(split_shares=(3, 1), view_shares=(1, 3), charts={'Grip': [keys.GRIP]})


def test_a_cached_rrd_built_under_another_layout_is_not_served(rrd_cache):
    reordered = {'Joints': [keys.JOINTS], 'Grip': [keys.GRIP]}
    assert rrd_cache(30.0, 640) != rrd_cache(30.0, 640, _GRIP_LAYOUT)
    assert rrd_cache(30.0, 640, _GRIP_LAYOUT) != rrd_cache(30.0, 640, replace(_GRIP_LAYOUT, show_unnamed_signals=False))
    assert rrd_cache(30.0, 640, _GRIP_LAYOUT) != rrd_cache(30.0, 640, replace(_GRIP_LAYOUT, split_shares=(3, 2)))
    assert rrd_cache(30.0, 640, replace(_GRIP_LAYOUT, charts={'Grip': [keys.GRIP], 'Joints': [keys.JOINTS]})) != (
        rrd_cache(30.0, 640, replace(_GRIP_LAYOUT, charts=reordered))
    )


def test_an_equal_layout_reaches_the_same_cached_rrd(rrd_cache):
    assert rrd_cache(30.0, 640, _GRIP_LAYOUT) == rrd_cache(
        30.0, 640, replace(_GRIP_LAYOUT, charts={'Grip': [keys.GRIP]})
    )


def test_a_uid_carrying_a_separator_stays_in_the_cache_directory(rrd_cache, monkeypatch):
    inside = rrd_cache(30.0, 640).parent
    monkeypatch.setitem(app_state, 'dataset', _OneEpisodeDataset('../../etc/ep-uid'))

    assert _get_rrd_cache_path(0, 30.0, 640, None).parent == inside


def test_two_uids_that_differ_reach_different_cached_rrds(rrd_cache, monkeypatch):
    def path_for(uid: str) -> Path:
        monkeypatch.setitem(app_state, 'dataset', _OneEpisodeDataset(uid))
        return _get_rrd_cache_path(0, 30.0, 640, None)

    assert path_for('camera/left') != path_for('camera_left')
    assert path_for('a%2Fb') != path_for('a/b')
    assert path_for('x' * 400) != path_for('y' * 400)


def test_a_path_component_is_one_short_injective_name():
    assert '/' not in _path_component('../../etc/passwd')
    assert os.sep not in _path_component('../../etc/passwd')
    assert _path_component('camera/left') != _path_component('camera_left')

    long_name = _path_component('x' * 4000)
    assert len(long_name.encode()) <= MAX_COMPONENT_BYTES
    # A value short enough to survive encoding can never collide with a hashed one.
    assert _path_component(long_name) != long_name


def test_a_stream_that_dies_partway_leaves_no_cached_rrd(rrd_cache, monkeypatch):
    monkeypatch.setitem(app_state, 'loading_state', False)
    monkeypatch.setitem(app_state, 'max_hz', 30.0)
    monkeypatch.setitem(app_state, 'max_resolution', 640)

    def _dies_partway(ds, episode_id, *, max_hz, max_resolution, layout):
        yield b'half an episode'
        raise RuntimeError('encoder died')

    monkeypatch.setattr(web_app, 'stream_episode_rrd', _dies_partway)

    with pytest.raises(RuntimeError):
        TestClient(app).get('/api/episode_rrd/0')

    cache_path = rrd_cache(30.0, 640)
    assert not cache_path.exists()
    assert list(cache_path.parent.iterdir()) == []


# A URL that starts at the server root, in an attribute or in a script's string.
_ROOTED_URL = re.compile(r"""["'(`](/[^"'`)\s]*)""")

# The object every page hands the script, as `base.html` writes it.
_SERVER_NAMES = re.compile(r'window\.SERVER_NAMES = (\{.*?\});')


def _server_rooted_urls(html: str, base_href: str) -> list[str]:
    """Every URL the page pins to the server root, apart from the app-level assets and the base."""
    return [url for url in _ROOTED_URL.findall(html) if not url.startswith('/static/') and url != base_href]


class _StubEpisode:
    meta = {META_PATH: '/datasets/run-7/episode_3', 'size_mb': 12.5}
    static = {keys.TASK: 'pick the cube', 'scene': b'a mesh'}
    timelines = (RECORDED_TIME,)
    signals = {'value': DummySignal([1000, 2000], [0, 1])}

    def bounds(self, timelines: str) -> TimeBounds[int]:
        return TimeBounds(1000, 2000)


class _StubDataset:
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> _StubEpisode:
        if index >= len(self):
            raise IndexError(index)
        return _StubEpisode()


@pytest.fixture
def viewer(monkeypatch):
    monkeypatch.setitem(app_state, 'dataset', _StubDataset())
    monkeypatch.setitem(app_state, 'loading_state', False)
    monkeypatch.setitem(app_state, 'root', '/datasets/run-7')
    monkeypatch.setitem(app_state, 'episode_table_cfg', {})
    monkeypatch.setitem(app_state, 'group_tables_cfg', {'leaderboard': None})
    return TestClient(app)


_PAGES = ['/', '/episodes', '/groups/leaderboard', '/episode/0']


@pytest.mark.parametrize('page', _PAGES)
def test_a_viewer_at_the_server_root_says_so(viewer, page):
    body = viewer.get(page).text

    assert '<base href="/" />' in body
    assert 'window.STATIC_EXPORT' not in body


@pytest.mark.parametrize('page', _PAGES)
def test_a_viewer_under_a_prefix_pins_no_page_link_to_the_server_root(viewer, monkeypatch, page):
    monkeypatch.setitem(app_state, _PAGE_CONFIG_KEY, PageConfig(base_href='/v/tok/'))

    body = viewer.get(page).text

    assert '<base href="/v/tok/" />' in body
    assert _server_rooted_urls(body, '/v/tok/') == []


def test_a_base_href_gains_the_trailing_slash_a_relative_link_needs(viewer):
    with app_state_restored():
        configure_pages(base_href='/v/tok')

        assert '<base href="/v/tok/" />' in viewer.get('/').text


_VIEWER = Path(web_app.__file__).parent / 'static' / VIEWER_DIR / rr.__version__
_HISTORY_ON = 'enable_history: true,'


def test_the_embedded_viewer_page_is_the_viewer_page_with_browser_history_off():
    page = (_VIEWER / 'index.html').read_text().splitlines()
    embedded = (_VIEWER / 'embedded.html').read_text().splitlines()

    assert len(embedded) == len(page)
    changed = [(ours, theirs) for ours, theirs in zip(page, embedded, strict=True) if ours != theirs]
    assert changed == [
        (line, line.replace(_HISTORY_ON, 'enable_history: false,')) for line in page if _HISTORY_ON in line
    ]
    assert len(changed) == 1


def test_the_replay_element_loads_the_viewer_of_the_rerun_release_installed():
    script = (_VIEWER.parents[1] / 'replay' / 'media.js').read_text()

    assert f"export const RERUN_VERSION = '{rr.__version__}';" in script


@pytest.mark.parametrize('page', VIEWER_PAGES)
def test_a_browser_asks_again_for_a_viewer_page_and_keeps_the_other_viewer_files(viewer, page):
    viewer_link = asset_link(f'{VIEWER_DIR}/{rr.__version__}')

    assert viewer.get(f'{viewer_link}/{page}').headers['Cache-Control'] == 'no-cache'
    assert 'immutable' in viewer.get(f'{viewer_link}/re_viewer.js').headers['Cache-Control']


def test_a_static_export_tells_the_page_to_read_the_files_it_wrote(viewer, monkeypatch):
    monkeypatch.setitem(app_state, _PAGE_CONFIG_KEY, PageConfig(static_export=True))

    assert 'window.STATIC_EXPORT = true;' in viewer.get('/').text


def test_a_title_stands_in_for_the_dataset_root(viewer, monkeypatch):
    monkeypatch.setitem(app_state, _PAGE_CONFIG_KEY, PageConfig(title='Tote rollouts, 29 August'))

    for page in ['/', '/episode/0']:
        body = viewer.get(page).text
        assert 'Tote rollouts, 29 August' in body


def test_the_header_falls_back_to_the_dataset_root(viewer):
    assert '/datasets/run-7' in viewer.get('/').text


@pytest.mark.parametrize('page', _PAGES)
def test_an_attribution_names_the_publisher_and_links_their_address(viewer, monkeypatch, page):
    publisher = Attribution(label='Positronic Robotics', url='https://positronic.ro/')
    monkeypatch.setitem(app_state, _PAGE_CONFIG_KEY, PageConfig(attribution=publisher))

    body = viewer.get(page).text

    assert 'by <a href="https://positronic.ro/" target="_blank" rel="noopener">Positronic Robotics</a>' in body


def test_the_run_list_names_the_publisher_beside_its_kicker(viewer, monkeypatch):
    publisher = Attribution(label='Positronic Robotics', url='https://positronic.ro/')
    monkeypatch.setitem(app_state, _PAGE_CONFIG_KEY, PageConfig(attribution=publisher))

    body = viewer.get('/').text

    assert '<div class="page-kicker">Run explorer <span class="attribution">by <a href=' in body


@pytest.mark.parametrize('page', _PAGES)
def test_a_page_with_no_attribution_names_nobody(viewer, page):
    assert 'attribution' not in viewer.get(page).text


def test_an_episode_page_hides_where_the_episode_lives(viewer, monkeypatch):
    monkeypatch.setitem(app_state, _PAGE_CONFIG_KEY, PageConfig(show_paths=False))

    body = viewer.get('/episode/0').text

    assert 'Episode path' not in body
    assert '/datasets/run-7' not in body


def test_an_episode_keeps_its_size_where_the_page_hides_paths(viewer, monkeypatch):
    monkeypatch.setitem(app_state, _PAGE_CONFIG_KEY, PageConfig(show_paths=False))

    assert '12.50 MB' in viewer.get('/episode/0').text


def test_two_exports_on_one_origin_keep_their_own_session_state():
    app_js = (Path(web_app.__file__).parent / 'static' / 'app.js').read_text()

    assert 'return `${name}:${document.baseURI}`' in app_js
    assert app_js.count("sessionStorage.setItem('") == 0


def test_an_episode_page_shows_where_the_episode_lives_by_default(viewer):
    body = viewer.get('/episode/0').text

    assert 'Episode path' in body
    assert '/datasets/run-7/episode_3' in body


_EMBEDDED_CLASS = 'embedded'
_HIDDEN_WHEN_EMBEDDED = 'hidden-when-embedded'
_VOID_TAGS = {'base', 'col', 'input', 'link', 'meta'}

_RUN_HEAD_SCRIPTS = """
const [scripts, search] = process.argv.slice(1).map((value) => JSON.parse(value));
const classes = new Set();
globalThis.window = {location: {search}};
globalThis.document = {documentElement: {classList: {add: (name) => classes.add(name)}}};
scripts.forEach((script) => (0, eval)(script));
process.stdout.write(JSON.stringify([...classes]));
"""


def _root_classes_before_the_body(html: str, search: str) -> list[str]:
    """The classes that the scripts of the head give the root element of a page opened with the query `search`."""
    node = shutil.which('node')
    if node is None:
        pytest.skip('node is required to run the viewer JavaScript')
    scripts = re.findall(r'<script>(.*?)</script>', html.split('</head>')[0], re.DOTALL)
    result = subprocess.run(
        [node, '-e', _RUN_HEAD_SCRIPTS, json.dumps(scripts), json.dumps(search)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return json.loads(result.stdout)


class _TextShownWhenEmbedded(HTMLParser):
    """The text of a page, less its scripts and each element that the embedded mode hides."""

    def __init__(self, html: str):
        super().__init__()
        self._dropped_by_open_tag: list[bool] = []
        self._parts: list[str] = []
        self.feed(html)
        self.text = ' '.join(' '.join(self._parts).split())

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in _VOID_TAGS:
            classes = (dict(attrs).get('class') or '').split()
            self._dropped_by_open_tag.append(tag in ('head', 'script') or _HIDDEN_WHEN_EMBEDDED in classes)

    def handle_endtag(self, tag: str) -> None:
        if tag not in _VOID_TAGS:
            self._dropped_by_open_tag.pop()

    def handle_data(self, data: str) -> None:
        if not any(self._dropped_by_open_tag):
            self._parts.append(data)


@pytest.mark.parametrize(
    'search, classes', [('', []), ('?t=3', []), ('?embed', [_EMBEDDED_CLASS]), ('?t=3&embed=', [_EMBEDDED_CLASS])]
)
def test_an_episode_page_is_embedded_where_its_url_holds_embed(
    viewer: TestClient, search: str, classes: list[str]
) -> None:
    assert _root_classes_before_the_body(viewer.get('/episode/0').text, search) == classes


def test_an_embedded_episode_page_shows_the_task_the_publisher_and_the_static_data_button(
    viewer: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    publisher = Attribution(label='Positronic Robotics', url='https://positronic.ro/')
    monkeypatch.setitem(app_state, _PAGE_CONFIG_KEY, PageConfig(attribution=publisher))
    shown = _TextShownWhenEmbedded(viewer.get('/episode/0').text).text

    assert shown == 'pick the cube by Positronic Robotics ☰ Static Data Dataset Info'
    stylesheet = viewer.get(asset_link('styles.css')).text
    assert re.search(rf'\.{_EMBEDDED_CLASS} \.{_HIDDEN_WHEN_EMBEDDED} {{\s*display: none;\s*}}', stylesheet)


def test_the_api_reports_no_dataset_root_when_the_viewer_hides_paths(viewer, monkeypatch):
    monkeypatch.setitem(app_state, _PAGE_CONFIG_KEY, PageConfig(show_paths=False))

    assert viewer.get('/api/dataset_info').json()['root'] == ''
    assert viewer.get('/api/dataset_status').json()['repo_id'] == ''


def test_the_api_reports_the_dataset_root_by_default(viewer):
    assert viewer.get('/api/dataset_info').json()['root'] == '/datasets/run-7'
    assert viewer.get('/api/dataset_status').json()['repo_id'] == '/datasets/run-7'


def test_a_page_links_its_stylesheet_and_its_script_where_the_app_serves_them(viewer):
    body = viewer.get('/').text

    assert f'href="{asset_link("styles.css")}"' in body and f'src="{asset_link("app.js")}"' in body
    assert viewer.get(asset_link('styles.css')).status_code == 200


def test_the_episode_page_links_its_recording_and_its_downloads_at_their_routes(viewer):
    body = viewer.get('/episode/0').text

    assert 'appUrl("api/episode_rrd/0")' in body
    assert '"api/episode/0/static/scene"' in body
    assert viewer.get('/api/episode/0/static/scene').content == b'a mesh'


def test_the_episode_page_hands_the_script_the_start_of_its_seek_clock_as_a_string(viewer):
    body = viewer.get('/episode/0').text

    assert 'const seekTimeline = "recorded";' in body
    assert 'const seekStartNs = "1000";' in body


def test_a_download_is_named_in_the_header_and_a_name_outside_ascii_is_percent_encoded(viewer, monkeypatch):
    monkeypatch.setattr(_StubEpisode, 'static', {'scene': b'a mesh', 'notes & é': 'n' * 2000})

    assert viewer.get('/api/episode/0/static/scene').headers['content-disposition'] == 'attachment; filename="scene"'
    assert viewer.get('/api/episode/0/static/notes & é').headers['content-disposition'] == (
        "inline; filename*=utf-8''notes%20%26%20%C3%A9.txt"
    )


def test_a_text_download_reports_the_size_of_the_bytes_the_route_answers(viewer, monkeypatch):
    monkeypatch.setattr(_StubEpisode, 'static', {'notes': 'é' * 3})

    assert download_metadata('é' * 3).size == len(viewer.get('/api/episode/0/static/notes').content) == 6


def test_a_download_name_holding_a_slash_is_percent_encoded_in_the_header(viewer, monkeypatch):
    monkeypatch.setattr(_StubEpisode, 'static', {'café/mesh': b'a mesh'})

    assert viewer.get(f'/{download_link(0, ("café/mesh",))}').headers['content-disposition'] == (
        "attachment; filename*=utf-8''caf%C3%A9%2Fmesh"
    )


def test_a_list_index_the_route_cannot_parse_is_a_missing_field(viewer, monkeypatch):
    monkeypatch.setattr(_StubEpisode, 'static', {'many': [b'x']})

    for segment in ('\u00b2', '9' * 5000, '-1', '1_0', '01'):
        assert viewer.get(f'/api/episode/0/static/many/{segment}').status_code == 404
    assert viewer.get('/api/episode/0/static/many/0').content == b'x'

    monkeypatch.setattr(_StubEpisode, 'static', {'many': [b'x'] * 10})
    assert viewer.get('/api/episode/0/static/many/01').status_code == 404
    assert viewer.get('/api/episode/0/static/many/1').content == b'x'


def test_a_download_link_carries_each_key_encoded_and_the_route_answers_it(viewer, monkeypatch):
    monkeypatch.setattr(_StubEpisode, 'static', {'a?b c': b'a mesh', 'a/b': b'nested'})

    link, slashed = download_link(0, ('a?b c',)), download_link(0, ('a/b',))

    assert (link, slashed) == ('api/episode/0/static/a%3Fb%20c', 'api/episode/0/static/a%2Fb')
    assert viewer.get(f'/{link}').content == b'a mesh' and viewer.get(f'/{slashed}').content == b'nested'
    assert f'"{link}"' in viewer.get('/episode/0').text


def test_a_download_inside_a_tuple_is_linked_by_its_index_like_one_inside_a_list(viewer, monkeypatch):
    monkeypatch.setattr(_StubEpisode, 'static', {'many': (b'x', 'short')})

    link = download_link(0, ('many', '0'))

    assert list(download_paths(_StubEpisode.static)) == [('many', '0')]
    assert link == 'api/episode/0/static/many/0'
    assert viewer.get(f'/{link}').content == b'x'
    assert f'"{link}"' in viewer.get('/episode/0').text


def test_a_nested_value_and_a_dotted_top_level_key_get_apart_links_the_route_tells_apart(viewer, monkeypatch):
    monkeypatch.setattr(_StubEpisode, 'static', {'scene.mesh': b'top', 'scene': {'mesh': b'nested'}})

    top, nested = download_link(0, ('scene.mesh',)), download_link(0, ('scene', 'mesh'))

    assert (top, nested) == ('api/episode/0/static/scene.mesh', 'api/episode/0/static/scene/mesh')
    assert viewer.get(f'/{top}').content == b'top'
    assert viewer.get(f'/{nested}').content == b'nested'


def test_a_key_a_browser_rewrites_in_a_path_gets_no_link():
    for keys_ in (('.',), ('..',), ('a', '..', 'b'), ('a', '', 'b')):
        with pytest.raises(ValueError, match='no link'):
            download_link(0, keys_)


def test_reconfiguring_the_tables_drops_a_cached_table_response(grouped):
    before = grouped.get('/api/groups/by_task').json()
    renamed = replace(
        _BY_TASK, format_table={keys.TASK: ColumnConfig(label='Job'), 'count': ColumnConfig(label='Episodes')}
    )

    ep_table_cfg = {keys.TASK: ColumnConfig(label='Task'), ASSISTED: ColumnConfig(label='Assisted')}
    with app_state_restored():
        configure_tables(
            root='',
            cache_dir=Path(),
            ep_table_cfg=ep_table_cfg,
            group_tables={'by_task': renamed},
            home_page=None,
            max_resolution=64,
            max_hz=0,
            layout=None,
        )
        after = grouped.get('/api/groups/by_task').json()

    assert [column['label'] for column in before['columns']] == ['Task', 'Episodes']
    assert [column['label'] for column in after['columns']] == ['Job', 'Episodes']


def test_every_static_value_a_page_links_as_a_download_is_named_by_its_field_path():
    static = {
        'scene': b'a mesh',
        'notes': 'n' * 2000,
        'short': 'ok',
        'nested': {'blob': b'x', 'n': 1},
        'many': [{'a': b'x'}, b'y'],
    }

    assert list(download_paths(static)) == [
        ('scene',),
        ('notes',),
        ('nested', 'blob'),
        ('many', '0', 'a'),
        ('many', '1'),
    ]


def test_a_static_value_whose_key_a_browser_rewrites_in_a_path_gets_no_link():
    for static in ({'': b'x'}, {'a': {'': b'x'}}, {'..': b'x'}, {'a': {'.': b'x'}}):
        with pytest.raises(ValueError, match='no link'):
            list(download_paths(static))


def test_a_key_past_a_file_name_s_limit_once_encoded_gets_no_link():
    for key in ('x' * (MAX_COMPONENT_BYTES + 1), 'é' * (MAX_COMPONENT_BYTES // 6 + 1)):  # `é` encodes to 6 bytes
        with pytest.raises(ValueError, match='no link'):
            list(download_paths({key: b'x'}))


def test_a_key_within_a_file_name_s_limit_once_encoded_keeps_its_link():
    key = 'x' * MAX_COMPONENT_BYTES

    assert list(download_paths({key: b'x'})) == [(key,)]
    assert download_link(0, (key,)) == f'api/episode/0/static/{key}'


def test_a_path_of_any_depth_keeps_its_link_on_the_live_server():
    """A host's key limit binds the export alone; the live server links every path its route carries."""
    keys_ = ('k' * MAX_COMPONENT_BYTES,) * 8

    assert download_link(0, keys_).startswith('api/episode/0/static/')


@pytest.mark.parametrize('page', _PAGES)
def test_a_page_hands_the_script_every_route_and_file_it_reads(viewer, page):
    written = _SERVER_NAMES.search(viewer.get(page).text)
    assert written is not None, f'{page} hands the script no names'
    names = json.loads(written.group(1))
    params, file = (field.name for field in fields(GroupFile))
    summary_column, summary_counts = (field.name for field in fields(ColumnSummary))
    count_value, count_count = (field.name for field in fields(ValueCount))

    assert names.pop('episode_page_before') + '3' + names.pop('episode_page_after') == episode_link(3)
    assert names == {
        'dataset_status': _route(api_dataset_status),
        'dataset_info': _route(api_dataset_info),
        'episodes_api': _route(api_episodes),
        'api_file_suffix': API_FILE_SUFFIX,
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


def test_the_flat_table_takes_a_url_filter_only_for_a_value_some_row_carries():
    app_js = (Path(web_app.__file__).parent / 'static' / 'app.js').read_text()

    assert 'if (state.filtersData[key].includes(value)) state.filters[key] = value;' in app_js


def test_a_dotted_key_and_a_nested_value_that_spell_alike_each_keep_their_own_link():
    assert list(download_paths({'a.b': b'1', 'a': {'b': b'2'}})) == [('a.b',), ('a', 'b')]


def test_a_base_href_that_starts_at_the_server_root_stands():
    assert normalized_base_href('/') == '/'
    assert normalized_base_href('/v//tok/') == '/v//tok/'
    assert normalized_base_href('/v/tok/') == '/v/tok/'
    assert normalized_base_href('/v/tok') == '/v/tok/'


def test_a_base_href_that_is_not_a_path_at_the_server_root_is_refused():
    outside = (
        'shares/run',
        '',
        'https://app.example.com/v/tok/',
        '//other.example/',
        '////other.example/',
        '/p?q/',
        '/p#f/',
    )

    for value in outside:
        with pytest.raises(ValueError, match='server root'):
            normalized_base_href(value)


def test_a_base_href_a_browser_would_resolve_outside_the_prefix_is_refused():
    """A browser applies a dot segment and a backslash before it reads the `<base>`."""
    escaping = ('/v/../', '/v/%2e%2e/', '/v/%2E./tok/', '/v/./tok/', '/v/tok/..', '/v\\tok/')

    for value in escaping:
        with pytest.raises(ValueError, match='dot segment'):
            normalized_base_href(value)


def test_a_base_href_holding_an_encoded_separator_is_refused():
    """A host decodes `%2F` and `%5C` once, and a browser sends them as written."""
    for value in ('/v/%2Ftok/', '/v/%2ftok/', '/v/%5Ctok/', '/v/tok%5C/'):
        with pytest.raises(ValueError, match='dot segment'):
            normalized_base_href(value)


def test_a_base_href_whose_segment_holds_another_encoded_character_stands():
    for value in ('/v/caf%C3%A9/', '/v/a%20b/'):
        assert normalized_base_href(value) == value


def test_a_base_href_whose_segment_only_contains_dots_stands():
    for value in ('/v/tok.1/', '/v/..tok/', '/v/tok../', '/v/a.b.c/'):
        assert normalized_base_href(value) == value


def test_configure_pages_checks_what_it_is_given_and_fills_the_state(monkeypatch):
    monkeypatch.setitem(app_state, _PAGE_CONFIG_KEY, app_state[_PAGE_CONFIG_KEY])

    publisher = Attribution(label='Positronic Robotics', url='https://positronic.ro/')
    configure_pages(base_href='/v/tok', title='A run', show_paths=False, static_export=True, attribution=publisher)

    assert app_state[_PAGE_CONFIG_KEY] == PageConfig(
        base_href='/v/tok/', title='A run', show_paths=False, static_export=True, attribution=publisher
    )
    with pytest.raises(ValueError, match='server root'):
        configure_pages(base_href='v/tok')


def test_a_group_name_reaches_the_page_script_as_json(viewer):
    body = viewer.get('/groups/a&b').text

    assert 'window.API_ENDPOINT = "api/groups/a\\u0026b";' in body
    assert 'a&amp;b' not in body


class _Statics:
    """A dataset of episodes that hold static values and nothing else."""

    def __init__(self, *statics: dict):
        self._statics = statics

    def __len__(self) -> int:
        return len(self._statics)

    def __getitem__(self, index: int) -> SimpleNamespace:
        if index >= len(self):
            raise IndexError(index)
        return SimpleNamespace(static=self._statics[index], meta={}, timelines=())


ASSISTED = 'assisted'
_BY_TASK = GroupTableConfig(
    group_keys=keys.TASK,
    group_fn=lambda episodes: {'count': len(episodes)},
    format_table={keys.TASK: ColumnConfig(label='Task'), 'count': ColumnConfig(label='Episodes')},
    group_filter_keys={ASSISTED: 'Assisted'},
)


@pytest.fixture
def grouped(monkeypatch):
    episodes = _Statics(
        {keys.TASK: 'fold', ASSISTED: True},
        {keys.TASK: 'fold', ASSISTED: False},
        {keys.TASK: 'stack', ASSISTED: False},
        {keys.TASK: 'stack'},
    )
    monkeypatch.setitem(app_state, 'dataset', episodes)
    monkeypatch.setitem(app_state, 'loading_state', False)
    monkeypatch.setitem(app_state, 'group_tables_cfg', {'by_task': _BY_TASK})
    monkeypatch.setattr(web_app, '_api_cache', {})
    return TestClient(app)


def test_a_group_filter_offers_each_value_as_the_string_a_query_carries_and_no_absent_one(grouped):
    table = grouped.get('/api/groups/by_task').json()

    assert table[GROUP_FILTERS][ASSISTED][FILTER_VALUES] == ['False', 'True']


def test_a_group_filter_matches_the_value_it_offered(grouped):
    assisted = grouped.get('/api/groups/by_task', params={ASSISTED: 'True'}).json()
    unassisted = grouped.get('/api/groups/by_task', params={ASSISTED: 'False'}).json()

    assert [row[1][0] for row in assisted['episodes']] == ['fold']
    assert [row[1][0] for row in unassisted['episodes']] == ['fold', 'stack']


def test_a_second_holder_of_the_app_state_waits_for_the_first():
    first_holds, released, second_holds = threading.Event(), threading.Event(), threading.Event()

    def first():
        with app_state_restored():
            first_holds.set()
            released.wait(5)

    def second():
        with app_state_restored():
            second_holds.set()

    holders = [threading.Thread(target=first), threading.Thread(target=second)]
    holders[0].start()
    assert first_holds.wait(5)
    holders[1].start()

    assert not second_holds.wait(0.2)
    released.set()
    for holder in holders:
        holder.join(5)
    assert second_holds.is_set()


def _configure(ep_table_cfg, group_tables):
    configure_tables(
        root='',
        cache_dir=Path(),
        ep_table_cfg=ep_table_cfg,
        group_tables=group_tables,
        home_page=None,
        max_resolution=64,
        max_hz=0,
        layout=None,
    )


def test_a_group_key_that_is_no_episode_column_is_refused():
    ep_table_cfg = {keys.TASK: ColumnConfig(label='Task')}
    group_tables = {'by_object': replace(_BY_TASK, group_keys='object', group_filter_keys={})}
    with app_state_restored(), pytest.raises(ValueError, match='no column of the episode table'):
        _configure(ep_table_cfg, group_tables)


def test_a_group_filter_key_that_is_no_episode_column_is_refused():
    ep_table_cfg = {keys.TASK: ColumnConfig(label='Task')}
    with app_state_restored(), pytest.raises(ValueError, match='no column of the episode table'):
        _configure(ep_table_cfg, {'by_task': _BY_TASK})  # _BY_TASK filters on ASSISTED, which is no column here


def test_a_group_name_past_a_file_name_s_limit_is_refused():
    ep_table_cfg = {keys.TASK: ColumnConfig(label='Task'), ASSISTED: ColumnConfig(label='Assisted')}
    with app_state_restored(), pytest.raises(ValueError, match='group name'):
        _configure(ep_table_cfg, {'g' * (MAX_COMPONENT_BYTES + 1): _BY_TASK})


def test_a_group_name_within_a_file_name_s_limit_is_accepted():
    ep_table_cfg = {keys.TASK: ColumnConfig(label='Task'), ASSISTED: ColumnConfig(label='Assisted')}
    with app_state_restored():
        _configure(ep_table_cfg, {'g' * MAX_COMPONENT_BYTES: _BY_TASK})


def test_group_keys_that_are_episode_columns_are_accepted():
    ep_table_cfg = {keys.TASK: ColumnConfig(label='Task'), ASSISTED: ColumnConfig(label='Assisted')}
    with app_state_restored():
        _configure(ep_table_cfg, {'by_task': _BY_TASK})  # the group key and the filter key are both episode columns


def test_the_flat_table_applies_a_url_key_that_names_any_episode_column():
    """A View link carries a group key; the flat table filters on it when it is a column, not only a filter one."""
    app_js = (Path(web_app.__file__).parent / 'static' / 'app.js').read_text()

    assert 'function readFiltersFromURL(serverFilterKeys, columns, episodes)' in app_js
    assert 'const index = columns.findIndex((c) => c.key === key);' in app_js
    assert 'state.filters[key] = value;' in app_js


def test_the_flat_table_compares_a_url_filter_with_a_cell_s_raw_value():
    """A formatted cell is `[raw, formatted]`, and a View link carries the raw value as the server spells it."""
    app_js = (Path(web_app.__file__).parent / 'static' / 'app.js').read_text()

    assert 'return String(rawValue(episodeData[colIdx])) === value;' in app_js
    assert 'const v = rawValue(episodeData[index]);' in app_js


def test_a_shown_column_carries_no_display_flag_and_a_hidden_one_carries_false():
    columns, _, _ = parse_table_cfg({
        keys.TASK: ColumnConfig(label='Task'),
        'model': ColumnConfig(label='Model', filter=True, display=False),
    })
    by_key = {column['key']: column for column in columns}

    assert 'display' not in by_key[keys.TASK]  # a shown column carries no flag
    assert by_key['model']['display'] is False  # the page reads this and draws nothing
    assert by_key['model']['filter'] is True  # a hidden column still filters


@pytest.fixture
def flat_with_hidden(monkeypatch):
    episodes = _Statics({keys.TASK: 'stack', 'model': 'groot'}, {keys.TASK: 'stack', 'model': 'pi0'})
    ep_table_cfg = {
        keys.TASK: ColumnConfig(label='Task'),
        'model': ColumnConfig(label='Model', filter=True, display=False),
    }
    monkeypatch.setitem(app_state, 'dataset', episodes)
    monkeypatch.setitem(app_state, 'loading_state', False)
    monkeypatch.setitem(app_state, 'episode_table_cfg', ep_table_cfg)
    monkeypatch.setattr(web_app, '_api_cache', {})
    return TestClient(app)


@pytest.mark.parametrize('axis', [RECEIVED_WORLD, RECORDED_TIME])
def test_episode_table_handles_disjoint_timelines(flat_with_hidden, monkeypatch, axis):
    signals = {
        'device_value': DummySignal([100, 200], [1, 2], timelines=('device',)),
        'value': DummySignal([0, 2_000_000_000], [1, 2], timelines=(axis,)),
    }
    monkeypatch.setitem(app_state, 'dataset', [EpisodeContainer(signals)])
    monkeypatch.setitem(app_state, 'episode_table_cfg', {DURATION_COLUMN: ColumnConfig(label='Duration')})
    response = flat_with_hidden.get('/api/episodes')
    assert response.status_code == 200
    assert response.json()['episodes'] == [[0, [2.0]]]


def test_the_duration_runs_from_the_first_sample_when_a_command_stream_starts_late(flat_with_hidden, monkeypatch):
    signals = {
        'state': DummySignal([1_000_000_000, 10_500_000_000], [1, 2]),
        'command': DummySignal([4_000_000_000, 11_000_000_000], [1, 2]),
    }
    monkeypatch.setitem(app_state, 'dataset', [EpisodeContainer(signals)])
    monkeypatch.setitem(app_state, 'episode_table_cfg', {DURATION_COLUMN: ColumnConfig(label='Duration')})
    response = flat_with_hidden.get('/api/episodes')
    assert response.json()['episodes'] == [[0, [10.0]]]


def test_the_duration_of_streams_that_start_together_runs_to_the_last_sample(flat_with_hidden, monkeypatch):
    signals = {
        'state': DummySignal([1_000_000_000, 11_000_000_000], [1, 2]),
        'command': DummySignal([1_000_000_000, 10_500_000_000], [1, 2]),
    }
    monkeypatch.setitem(app_state, 'dataset', [EpisodeContainer(signals)])
    monkeypatch.setitem(app_state, 'episode_table_cfg', {DURATION_COLUMN: ColumnConfig(label='Duration')})
    response = flat_with_hidden.get('/api/episodes')
    assert response.json()['episodes'] == [[0, [10.0]]]


def test_the_duration_skips_a_clock_that_only_a_signal_with_no_rows_carries(flat_with_hidden, monkeypatch):
    signals = {
        'marks': DummySignal([], [], timelines=(RECEIVED_WORLD,)),  # the preferred clock
        'value': DummySignal([0, 2_000_000_000], [1, 2], timelines=(RECORDED_TIME,)),
    }
    monkeypatch.setitem(app_state, 'dataset', [EpisodeContainer(signals)])
    monkeypatch.setitem(app_state, 'episode_table_cfg', {DURATION_COLUMN: ColumnConfig(label='Duration')})
    response = flat_with_hidden.get('/api/episodes')
    assert response.status_code == 200
    assert response.json()['episodes'] == [[0, [2.0]]]


def test_an_episode_whose_only_signal_has_no_rows_has_no_duration(flat_with_hidden, monkeypatch):
    episode = EpisodeContainer({'marks': DummySignal([], [], timelines=(RECORDED_TIME,))})
    monkeypatch.setitem(app_state, 'dataset', [episode])
    monkeypatch.setitem(app_state, 'episode_table_cfg', {DURATION_COLUMN: ColumnConfig(label='Duration', default='—')})
    response = flat_with_hidden.get('/api/episodes')
    assert response.status_code == 200
    assert response.json()['episodes'] == [[0, ['—']]]


def test_episode_table_does_not_interpret_ticks_as_seconds(flat_with_hidden, monkeypatch):
    episode = EpisodeContainer({'value': DummySignal([1, 2], [10, 20], timelines=('tick',))})
    monkeypatch.setitem(app_state, 'dataset', [episode])
    monkeypatch.setitem(app_state, 'episode_table_cfg', {DURATION_COLUMN: ColumnConfig(label='Duration', default='—')})
    response = flat_with_hidden.get('/api/episodes')
    assert response.status_code == 200
    assert response.json()['episodes'] == [[0, ['—']]]


def test_the_flat_table_carries_a_hidden_column_value_to_the_page(flat_with_hidden):
    table = flat_with_hidden.get('/api/episodes').json()
    model_index = [column['key'] for column in table['columns']].index('model')

    assert table['columns'][model_index]['display'] is False  # the page knows not to draw it
    assert [row[1][model_index] for row in table['episodes']] == ['groot', 'pi0']  # the value still ships


def test_the_flat_table_filters_on_a_hidden_column(flat_with_hidden):
    filtered = flat_with_hidden.get('/api/episodes', params={'model': 'groot'}).json()

    assert [row[0] for row in filtered['episodes']] == [0]  # a View link filters on the hidden column


def test_a_group_filter_key_that_is_a_hidden_episode_column_is_accepted():
    ep_table_cfg = {
        keys.TASK: ColumnConfig(label='Task'),
        ASSISTED: ColumnConfig(label='Assisted', filter=True, display=False),
    }
    with app_state_restored():
        _configure(ep_table_cfg, {'by_task': _BY_TASK})  # a hidden column is still a column a View link filters on


def test_the_page_draws_nothing_for_a_hidden_column():
    app_js = (Path(web_app.__file__).parent / 'static' / 'app.js').read_text()

    assert 'if (display === false) { headerCells.push(null); continue; }' in app_js  # no header
    assert 'if (columns[i].display === false) continue;' in app_js  # no cell
    assert 'if (column.display === false) continue;' in app_js  # no dropdown


OUTCOME = 'outcome'
_OUTCOME_BADGE = RendererConfig(
    type='badge',
    options={
        'Success': {'label': 'Success', 'variant': 'success'},
        'Fail': {'label': 'Fail', 'variant': 'danger'},
        'Out of time': {'label': 'Out of time', 'variant': 'default'},
    },
)
_OUTCOME_TABLE = {
    keys.TASK: ColumnConfig(label='Task'),
    OUTCOME: ColumnConfig(label='Outcome', default='Unscored', renderer=_OUTCOME_BADGE),
}


@app_state_restored()
def _dataset_info(*statics: dict, table=None, summary_column: str | None = OUTCOME) -> dict:
    """The dataset_info route's response for episodes holding `statics`."""
    configure_tables(
        root='',
        cache_dir=Path(),
        ep_table_cfg=table or _OUTCOME_TABLE,
        group_tables=None,
        home_page=None,
        max_resolution=64,
        max_hz=0,
        layout=None,
        summary_column=summary_column,
    )
    app_state['dataset'] = _Statics(*statics)
    app_state['loading_state'] = False
    return TestClient(app).get('/api/dataset_info').json()


def _summary_of(*statics: dict, table=None, summary_column: str = OUTCOME) -> dict:
    summary = _dataset_info(*statics, table=table, summary_column=summary_column)[DATASET_SUMMARY]
    assert summary is not None
    return summary


def _counts(*pairs: tuple[Any, int]) -> list[dict]:
    """The `counts` of a `ColumnSummary` as the route sends them."""
    return [asdict(ValueCount(value, count)) for value, count in pairs]


def _sent_counts(summary: dict) -> list[dict]:
    return summary[fields(ColumnSummary)[1].name]


def test_the_header_counts_each_outcome_in_the_order_the_badge_lists_them():
    summary = _summary_of(
        {OUTCOME: 'Fail'}, {OUTCOME: 'Out of time'}, {OUTCOME: 'Success'}, {OUTCOME: 'Success'}, {OUTCOME: 'Fail'}
    )

    assert _sent_counts(summary) == _counts(('Success', 2), ('Fail', 2), ('Out of time', 1))


def test_the_header_draws_a_value_with_the_column_the_episode_table_sends():
    summary = _summary_of({OUTCOME: 'Success'})

    (column,), _, _ = parse_table_cfg({OUTCOME: _OUTCOME_TABLE[OUTCOME]})
    assert summary[fields(ColumnSummary)[0].name] == json.loads(json.dumps(column))


def test_an_episode_with_no_value_counts_as_the_column_default_after_the_listed_values():
    summary = _summary_of({OUTCOME: 'Fail'}, {keys.TASK: 'stack'}, {keys.TASK: 'fold'}, {OUTCOME: 'Weird'})

    assert _sent_counts(summary) == _counts(('Fail', 1), ('Unscored', 2), ('Weird', 1))


def test_an_episode_with_no_value_and_no_column_default_is_not_counted():
    table = {OUTCOME: ColumnConfig(label='Outcome')}
    summary = _summary_of({OUTCOME: 'b'}, {keys.TASK: 'stack'}, {OUTCOME: 'a'}, {OUTCOME: 'b'}, table=table)

    assert _sent_counts(summary) == _counts(('b', 2), ('a', 1))


def test_the_header_counts_nothing_without_a_summary_column():
    assert _dataset_info({OUTCOME: 'Success'}, summary_column=None)[DATASET_SUMMARY] is None


def test_a_summary_column_that_is_no_column_of_the_episode_table_is_refused():
    with app_state_restored(), pytest.raises(ValueError, match='summary_column'):
        configure_tables(
            root='',
            cache_dir=Path(),
            ep_table_cfg={keys.TASK: ColumnConfig(label='Task')},
            group_tables=None,
            home_page=None,
            max_resolution=64,
            max_hz=0,
            layout=None,
            summary_column=OUTCOME,
        )


def test_a_summary_column_with_a_format_is_refused():
    with app_state_restored(), pytest.raises(ValueError, match='has a format'):
        configure_tables(
            root='',
            cache_dir=Path(),
            ep_table_cfg={OUTCOME: ColumnConfig(label='Items', format='%d items')},
            group_tables=None,
            home_page=None,
            max_resolution=64,
            max_hz=0,
            layout=None,
            summary_column=OUTCOME,
        )


def test_a_bool_and_an_equal_number_count_as_two_values():
    table = {OUTCOME: ColumnConfig(label='Done')}
    summary = _summary_of({OUTCOME: True}, {OUTCOME: 1}, {OUTCOME: 1}, {OUTCOME: False}, {OUTCOME: 0}, table=table)

    assert _sent_counts(summary) == _counts((1, 2), (False, 1), (True, 1), (0, 1))


def test_a_summary_column_holding_a_list_is_refused_when_the_header_reads_it():
    table = {OUTCOME: ColumnConfig(label='Tags')}
    with pytest.raises(ValueError, match='holds a list in episode 1'):
        _summary_of({OUTCOME: 'a'}, {OUTCOME: ['a', 'b']}, table=table)


def test_the_header_counts_a_synthetic_column_from_the_value_the_table_computes():
    table = {INDEX_COLUMN: ColumnConfig(label='#')}
    summary = _summary_of({OUTCOME: 'Fail'}, {OUTCOME: 'Fail'}, table=table, summary_column=INDEX_COLUMN)

    assert _sent_counts(summary) == _counts((0, 1), (1, 1))


class _Verdict(StrEnum):
    PASS = 'Pass'
    FAIL = 'Fail'


def test_an_enum_value_counts_as_the_value_the_episode_table_sends():
    table = {OUTCOME: ColumnConfig(label='Verdict')}
    summary = _summary_of({OUTCOME: _Verdict.PASS}, {OUTCOME: 'Pass'}, {OUTCOME: _Verdict.FAIL}, table=table)

    assert _sent_counts(summary) == _counts(('Pass', 2), ('Fail', 1))


class _Grade(Enum):
    LOW = 'low'
    HIGH = 'high'


def test_a_plain_enum_column_counts_in_the_order_its_renderer_lists_the_members():
    badge = RendererConfig(
        type='badge',
        options={
            _Grade.HIGH: {'label': 'High', 'variant': 'success'},
            _Grade.LOW: {'label': 'Low', 'variant': 'danger'},
        },
    )
    table = {OUTCOME: ColumnConfig(label='Grade', renderer=badge)}
    summary = _summary_of({OUTCOME: _Grade.LOW}, {OUTCOME: _Grade.LOW}, {OUTCOME: _Grade.HIGH}, table=table)

    assert _sent_counts(summary) == _counts(('high', 1), ('low', 2))


def test_the_renderer_order_tells_a_bool_from_its_string_spelling():
    badge = RendererConfig(type='badge', options={'True': {'label': 'Text'}, True: {'label': 'Flag'}})
    table = {OUTCOME: ColumnConfig(label='Done', renderer=badge)}
    summary = _summary_of({OUTCOME: True}, {OUTCOME: 'True'}, table=table)

    assert _sent_counts(summary) == _counts(('True', 1), (True, 1))
