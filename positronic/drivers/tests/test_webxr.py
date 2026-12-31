import asyncio
import collections
import contextlib
import functools
import grp
import io
import itertools
import json
import logging
import math
import os
import pwd
import re
import socket
import ssl
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any, cast

import aioice
import aioice.ice
import aioice.stun
import aioice.turn
import aiortc.rtcicetransport
import av
import httpx
import numpy as np
import psutil
import pytest
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCDataChannel,
    RTCIceServer,
    RTCPeerConnection,
    RTCRtpCodecParameters,
    RTCRtpReceiver,
    RTCRtpSender,
    RTCSessionDescription,
    rtcrtpsender,
)
from aiortc.codecs.h264 import H264Encoder
from aiortc.mediastreams import VIDEO_TIME_BASE
from aiortc.rtp import RtpPacket
from pydantic import TypeAdapter
from websockets import exceptions as ws_exceptions
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as ws_connect
from websockets.sync import client as ws_client

import pimm
from positronic import keys, utils
from positronic.cfg import webxr as cfg_webxr
from positronic.drivers import webrtc, webxr
from positronic.drivers.webxr import Frontend, SessionMode, WebXR
from positronic.geom import Rotation, Transform3D
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter
from positronic.tests.testing_inference import free_port

_KEY = 'pairkey2'
# The query that gives `_KEY` to `/ws` and `/input`.
_PAIRED = f'?{webxr.PAIRING_FIELD}={_KEY}'


@pytest.fixture
def world():
    with pimm.World(virtual_time=True) as w:
        yield w


def test_the_headset_video_skips_a_lost_camera_and_resumes_on_its_next_frame(world):
    webxr = WebXR(port=0)
    emitter, receiver = world.local_pipe()
    webxr.frame._bind(receiver)

    emitter.emit('frame 1')
    first = webxr._next_frame(None)
    assert first is not None and first.data == 'frame 1'

    emitter.emit(pimm.SignalError('camera lost'))
    assert webxr._next_frame(first.time) is None

    emitter.emit('frame 2')
    second = webxr._next_frame(first.time)
    assert second is not None and second.data == 'frame 2'


@contextlib.contextmanager
def _served_webxr(frontend: Frontend = Frontend.HEADSET, webxr: WebXR | None = None) -> Iterator[str]:
    """A ``WebXR`` server of ``frontend`` on a free port, or ``webxr`` when given, and its base URL once it answers."""
    if webxr is None:
        webxr = WebXR(port=0, frontend=frontend, use_https=False, pairing_key=_KEY)
    stop = types.SimpleNamespace(value=False)
    run = webxr.run(cast(pimm.SignalReceiver, stop), cast(pimm.Clock, None))
    next(run)
    base = f'{"https" if webxr.use_https else "http"}://127.0.0.1:{webxr.port}'
    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                httpx.get(base + '/core.js', timeout=1.0, verify=False)
                break
            except httpx.TransportError:
                assert time.monotonic() < deadline, 'the headset page never answered'
                time.sleep(0.05)
        yield base
    finally:
        stop.value = True
        list(run)


def test_a_server_on_port_0_holds_a_free_port_and_gives_it_once_it_starts():
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    with _served_webxr(webxr=served) as base:
        assert served.port > 0 and base == f'http://127.0.0.1:{served.port}'
        with socket.socket() as other, pytest.raises(OSError):
            other.bind(('127.0.0.1', served.port))


def test_each_https_server_on_port_0_makes_its_own_tls_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    stop = types.SimpleNamespace(value=False)
    runs = [WebXR(port=0).run(cast(pimm.SignalReceiver, stop), cast(pimm.Clock, None)) for _ in range(2)]
    try:
        for run in runs:
            next(run)
        assert len(list(tmp_path.glob('webxr_*.pem'))) == 4
    finally:
        stop.value = True
        for run in runs:
            list(run)


def test_a_server_on_a_taken_port_fails_as_it_starts():
    with socket.create_server(('0.0.0.0', 0)) as taken:
        with pytest.raises(OSError), _served_webxr(webxr=WebXR(port=taken.getsockname()[1], use_https=False)):
            pass


@pytest.mark.parametrize(
    'route',
    [
        '/',
        '/core.js',
        '/three.min.js',
        '/webxr-button.js',
        '/video-player.js',
        '/webrtc-video.js',
        '/quest-trigger.js',
        '/press-count.js',
        '/haptics.js',
        '/trial-cue.js',
        '/service-link.js',
    ],
)
def test_the_headset_page_is_served_from_any_working_directory(tmp_path, monkeypatch, route):
    monkeypatch.chdir(tmp_path)
    with _served_webxr() as base:
        assert httpx.get(base + route, timeout=1.0).status_code == 200


@pytest.mark.parametrize(
    ('frontend', 'route'),
    [
        (Frontend.HEADSET, '/'),
        (Frontend.HEADSET, '/core.js'),
        (Frontend.HEADSET, '/webrtc-video.js'),
        (Frontend.HEADSET, '/session-mode.js'),
        (Frontend.PHONE, '/'),
    ],
)
def test_the_browser_checks_for_a_new_copy_of_the_page_and_its_scripts_on_each_load(frontend, route):
    with _served_webxr(frontend) as base:
        assert httpx.get(base + route, timeout=1.0).headers['cache-control'] == 'no-cache'


def test_the_headset_server_logs_through_the_process_handlers():
    root = logging.getLogger()
    handlers = list(root.handlers)
    with _served_webxr():
        assert root.handlers == handlers


def test_the_phone_serves_the_page_and_touch_controls():
    with _served_webxr(Frontend.PHONE) as base:
        for route in ('/', '/touch.js', '/touch.css', '/webrtc-video.js'):
            assert httpx.get(base + route, timeout=1.0).status_code == 200


@pytest.mark.parametrize(('preset', 'session'), [(cfg_webxr.oculus, 'immersive-ar'), (cfg_webxr.psvr2, 'immersive-vr')])
def test_the_headset_page_serves_the_session_mode_of_its_preset(preset, session):
    served = preset.override(port=0, use_https=False, pairing_key=_KEY).instantiate()
    with _served_webxr(webxr=served) as base:
        assert httpx.get(base + '/', timeout=1.0).status_code == 200
        script = httpx.get(base + '/session-mode.js', timeout=1.0)
        assert script.headers['content-type'].startswith('text/javascript')
        assert script.text == f'export const SESSION_MODE = "{session}";\nexport const CONTROLLER_BUTTONS = 6;\n'


@pytest.mark.parametrize('frontend', list(Frontend))
def test_the_page_drops_a_query(frontend):
    with _served_webxr(frontend) as base:
        stale = httpx.get(f'{base}/?mode=teleop', timeout=1.0)
        assert stale.status_code == 307 and stale.headers['location'] == '/'


def test_a_vr_session_on_the_phone_page_is_refused():
    with pytest.raises(ValueError, match='session_mode VR needs the headset frontend'):
        WebXR(port=0, frontend=Frontend.PHONE, session_mode=SessionMode.VR)


def test_the_banner_lists_each_ipv4_address_that_is_not_a_loopback(monkeypatch):
    address = collections.namedtuple('address', 'family address')
    interfaces = {
        'lo0': [address(socket.AF_INET, '127.0.0.1')],
        'en0': [address(socket.AF_INET6, 'fe80::1'), address(socket.AF_INET, '10.0.0.5')],
        'utun3': [address(socket.AF_INET, '100.64.0.2')],
    }
    monkeypatch.setattr(psutil, 'net_if_addrs', lambda: interfaces)
    assert utils.interface_ipv4_addresses() == [('en0', '10.0.0.5'), ('utun3', '100.64.0.2')]


@pytest.mark.parametrize('fps', [0, -1, 30.0])
def test_a_video_rate_that_is_not_a_positive_integer_is_refused(fps):
    with pytest.raises(ValueError, match='video_fps must be a positive integer'):
        WebXR(port=0, video_fps=fps)


def test_the_page_state_is_empty_until_something_sends_one(world):
    served = WebXR(port=0, frontend=Frontend.PHONE, use_https=False, pairing_key=_KEY)
    emitter, receiver = world.local_pipe()
    served.page_state._bind(receiver)
    with _served_webxr(webxr=served) as base:
        assert httpx.get(base + '/state', timeout=1.0).json() == {}
        emitter.emit({'phase': 'running', 'control': True})
        assert httpx.get(base + '/state', timeout=1.0).json() == {'phase': 'running', 'control': True}


def test_the_page_input_emits_each_object_that_a_paired_page_posts_and_refuses_a_page_with_no_key_or_a_wrong_key(world):
    """The teleoperator chooses on the page, such as the camera of the headset. A client that is not paired cannot."""
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    inputs = RecordingEmitter()
    served.page_input._bind(inputs, clock=world.clock)
    with _served_webxr(webxr=served) as base:
        paired = base + webxr.INPUT_PATH + _PAIRED
        assert httpx.post(paired, json={'headset_camera': keys.WRIST_IMAGE}, timeout=1.0).status_code == 200
        assert httpx.post(paired, json=['not', 'an', 'object'], timeout=1.0).status_code == 422
        assert httpx.post(paired, content=b'not json', timeout=1.0).status_code == 422
        assert httpx.post(base + webxr.INPUT_PATH, json={'x': 0}, timeout=1.0).status_code == 403
        wrong = f'{base}{webxr.INPUT_PATH}?{webxr.PAIRING_FIELD}=wrongkey'
        assert httpx.post(wrong, json={'x': 0}, timeout=1.0).status_code == 403
        assert httpx.post(paired, json={'x': 1}, timeout=1.0).status_code == 200
    assert [data for _, data in inputs.emitted] == [{'headset_camera': keys.WRIST_IMAGE}, {'x': 1}]


@pytest.mark.parametrize('image', ['1', 1.5, -1, True])
def test_a_touch_answer_needs_a_source_image_number(image: Any):
    with pytest.raises(ValueError, match='A touch image must be'):
        webxr.Touch('trial', 41, confirm_image=image)


@pytest.mark.parametrize('views', [(1,) * 5, (True,) * 6, (-1,) * 6, (0.5,) * 6, ('1',) * 6])
def test_a_page_needs_a_view_number_or_null_for_each_button(views: tuple[Any, ...]):
    with pytest.raises(ValueError, match='view number'):
        webxr.ControllerButtons((0.0,) * 6, (0,) * 6, press_views=views)


@pytest.mark.parametrize('durations', [(0,) * 5, (0,) * 7, (0,) * 5 + (-1,), (0,) * 5 + (True,), (0,) * 5 + (1.5,)])
def test_each_button_needs_a_nonnegative_duration_in_whole_milliseconds(durations: tuple[Any, ...]):
    with pytest.raises(ValueError, match='duration'):
        webxr.ControllerButtons((0.0,) * 6, (0,) * 6, held_ms=durations)


def test_a_controller_message_keeps_the_view_shown_at_each_last_press():
    sent = webxr.ControllerButtons(
        (0.0,) * 6, (0, 0, 0, 2, 0, 1), press_views=(None, None, None, 9, None, 7), held_ms=(0, 0, 0, 100, 0, 440)
    )
    message = webxr.controller_message({webxr.RIGHT: Transform3D()}, {webxr.RIGHT: sent})
    _, buttons = webxr.parse_controller_message(json.loads(json.dumps(message)))
    assert buttons[webxr.RIGHT] == sent


@pytest.mark.parametrize('touch', [None, webxr.Touch('trial', 41, 20, 30), webxr.Touch('trial', None)])
def test_a_controller_message_parses_back_to_its_poses_and_buttons(touch: webxr.Touch | None):
    pose = Transform3D(np.array([0.1, 1.0, -0.3]), Rotation.from_quat([0.0, 1.0, 0.0, 0.0]))
    sent = webxr.ControllerButtons((0.5, 0.0, 1.0, 0.0, 1.0, 0.0), (0, 0, 3, 0, 7, 1), losses=2, touch=touch)
    message = webxr.controller_message({webxr.RIGHT: pose}, {webxr.RIGHT: sent})
    positions, buttons = webxr.parse_controller_message(json.loads(json.dumps(message)))
    assert positions[webxr.LEFT] is None and buttons[webxr.LEFT] is None
    right = positions[webxr.RIGHT]
    assert right is not None
    np.testing.assert_allclose(right.translation, pose.translation)
    np.testing.assert_allclose(right.rotation.as_quat, pose.rotation.as_quat)
    assert buttons[webxr.RIGHT] == sent


@pytest.mark.parametrize(
    ('presses', 'match'),
    [((0,) * 5, 'a press count for each button value'), ((0, 0, -1, 0, 0, 0), 'an integer of at least 0')],
    ids=['too few counts', 'a negative count'],
)
def test_controller_buttons_refuse_press_counts_that_do_not_match_the_values(presses, match):
    with pytest.raises(ValueError, match=match):
        webxr.ControllerButtons((0.0,) * 6, presses)


RELEASED = webxr.ControllerButtons((0.0,) * 6, (0,) * 6)


def _hand_message(values: list[float]) -> dict:
    """A page message of a right hand that the headset tracks with no controller in it, with ``values``."""
    message = webxr.controller_message({webxr.RIGHT: Transform3D()}, {webxr.RIGHT: RELEASED})
    message['controllers'][webxr.RIGHT]['buttons'] = values
    return message


@pytest.mark.parametrize('values', [[], [0.0, 1.0]], ids=['no values', 'too few values'])
def test_a_hand_with_too_few_button_values_parses_as_a_controller_that_is_not_tracked(values):
    positions, buttons = webxr.parse_controller_message(json.loads(json.dumps(_hand_message(values))))
    assert positions[webxr.RIGHT] is None and buttons[webxr.RIGHT] is None


def test_the_controller_stream_emits_a_sample_in_which_no_controller_is_tracked(world):
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    positions, buttons = RecordingEmitter(), RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(buttons, clock=world.clock)
    controller = webxr.controller_message({webxr.RIGHT: Transform3D()}, {webxr.RIGHT: RELEASED})
    hand = _hand_message([])
    with (
        _served_webxr(webxr=served) as base,
        ws_client.connect(base.replace('http', 'ws') + webxr.CONTROLLER_PATH + _PAIRED) as ws,
    ):
        ws.send(json.dumps(controller))
        ws.send(json.dumps(hand))
        deadline = time.monotonic() + 5
        while len(positions.emitted) < 2 or len(buttons.emitted) < 2:
            assert time.monotonic() < deadline, 'the stream emitted no sample of the hand'
            time.sleep(0.01)
    assert positions.emitted[0][1][webxr.RIGHT] is not None
    assert positions.emitted[1][1] == {webxr.LEFT: None, webxr.RIGHT: None}
    assert buttons.emitted[1][1] == {webxr.LEFT: None, webxr.RIGHT: None}


def _xs(positions: RecordingEmitter) -> list[float | None]:
    """The x of the right controller in each sample that ``positions`` recorded, or None where it is not tracked."""
    return [None if (pose := sample[webxr.RIGHT]) is None else pose.translation[0] for _, sample in positions.emitted]


def _sample(x: float, sent_ms: float | None = None) -> str:
    """A page message of a right controller at ``x`` along x of the headset, sent at ``sent_ms``, or now."""
    pose = {webxr.RIGHT: Transform3D([x, 0, 0])}
    return json.dumps(webxr.controller_message(pose, {webxr.RIGHT: RELEASED}, sent_ms))


@pytest.mark.parametrize('failed_signal', [False, True])
def test_one_phone_controls_until_it_disconnects_and_sends_a_release(
    world: pimm.World, monkeypatch: pytest.MonkeyPatch, failed_signal: bool
):
    if failed_signal:

        async def failed_send(*args: object, **kwargs: object) -> None:
            raise OSError('phone left while sending the ICE servers')

        monkeypatch.setattr(webxr.WebSocket, 'send_json', failed_send)

    # A phone that sends nothing keeps control, so this limit does nothing
    served = WebXR(
        port=0, frontend=Frontend.PHONE, use_https=False, pairing_key=_KEY, holder_silence_limit=sys.float_info.min
    )
    positions, buttons = RecordingEmitter(), RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(buttons, clock=world.clock)
    with _served_webxr(webxr=served) as base:
        url = base.replace('http', 'ws') + webxr.CONTROLLER_PATH + _PAIRED
        with ws_client.connect(url) as first:
            first.send(_sample(1.0))
            with ws_client.connect(url) as second, pytest.raises(ws_exceptions.ConnectionClosed) as closed:
                second.recv(timeout=5)
            assert closed.value.rcvd is not None and closed.value.rcvd.code == webxr.PHONE_BUSY_CODE
            first.send(_sample(2.0))
        deadline = time.monotonic() + 5
        while len(buttons.emitted) < 3:
            assert time.monotonic() < deadline, 'the disconnected phone did not release control'
            time.sleep(0.01)
        with ws_client.connect(url) as replacement:
            replacement.send(_sample(3.0))
    assert _xs(positions) == [1.0, 2.0, None, 3.0, None]
    assert buttons.emitted[2][1][webxr.RIGHT] is None
    assert buttons.emitted[3][1][webxr.RIGHT].losses == 1


def test_another_headset_page_takes_control_after_the_silence_limit_of_the_server(
    world: pimm.World, monkeypatch: pytest.MonkeyPatch
):
    clock = _ManualClock()
    monkeypatch.setattr(webxr, '_PageControl', functools.partial(webxr._PageControl, clock=clock))
    served = WebXR(port=0, use_https=False, pairing_key=_KEY, holder_silence_limit=0.05)
    positions = RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    with _served_webxr(webxr=served) as base:
        url = base.replace('http', 'ws') + webxr.CONTROLLER_PATH + _PAIRED
        with ws_client.connect(url) as silent, ws_client.connect(url) as other:
            silent.send(_sample(1.0))
            deadline = time.monotonic() + 5
            while len(positions.emitted) < 3:
                assert time.monotonic() < deadline, 'the other page did not take control'
                time.sleep(0.02)
                if positions.emitted:
                    clock.now = 0.06
                    other.send(_sample(2.0))
    assert _xs(positions)[:3] == [1.0, None, 2.0]


def _assert_closed_as_not_paired(url: str) -> None:
    with ws_client.connect(url) as ws:
        with contextlib.suppress(ws_exceptions.ConnectionClosed):
            ws.send(_sample(9.0))
        with pytest.raises(ws_exceptions.ConnectionClosed) as closed:
            ws.recv(timeout=5)
    assert closed.value.rcvd is not None and closed.value.rcvd.code == webxr.NOT_PAIRED_CODE


@pytest.mark.parametrize('query', ['', f'?{webxr.PAIRING_FIELD}=wrongkey'], ids=['no key', 'wrong key'])
def test_the_controller_stream_closes_a_client_that_is_not_paired_with_code_1008_and_emits_none_of_its_samples(
    world, query
):
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    positions = RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    with _served_webxr(webxr=served) as base:
        url = base.replace('http', 'ws') + webxr.CONTROLLER_PATH
        _assert_closed_as_not_paired(url + query)
        with ws_client.connect(url + _PAIRED) as paired:
            paired.send(_sample(1.0))
            deadline = time.monotonic() + 5
            while not positions.emitted:
                assert time.monotonic() < deadline, 'the stream emitted no sample of the paired client'
                time.sleep(0.01)
    # The close of the paired page emits the sample with no controller
    assert _xs(positions) == [1.0, None]


def _banner_key(capsys: pytest.CaptureFixture[str]) -> str:
    """The pairing key in the page URL of the last banner that a server printed."""
    *_, url = re.findall(r'>>> WEBXR interface available at: (\S+) <<<', capsys.readouterr().out)
    return url.split(f'#{webxr.PAIRING_FIELD}=')[1]


@pytest.mark.parametrize('on_terminal', [True, False])
def test_the_banner_shows_the_pairing_key_only_on_a_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], on_terminal: bool
):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    monkeypatch.setattr(sys.stdout, 'isatty', lambda: on_terminal)
    port = free_port()
    with _served_webxr(webxr=WebXR(port=port, use_https=False)):
        out = capsys.readouterr().out
    key = (tmp_path / f'webxr_pairing_key_{port}').read_text()
    assert (key in out) == on_terminal
    assert (str(tmp_path / f'webxr_pairing_key_{port}') in out) != on_terminal


def test_servers_on_one_port_with_no_pairing_key_serve_one_key_from_a_file_that_only_this_user_can_read(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    monkeypatch.setattr(sys.stdout, 'isatty', lambda: True)
    port = free_port()
    served_keys = []
    for _ in range(2):
        with _served_webxr(webxr=WebXR(port=port, use_https=False)) as base:
            key = _banner_key(capsys)
            paired = f'{base}{webxr.INPUT_PATH}?{webxr.PAIRING_FIELD}={key}'
            assert httpx.post(paired, json={}, timeout=1.0).status_code == 200
        served_keys.append(key)
    first, second = served_keys
    assert first and first == second
    [path] = tmp_path.iterdir()
    assert path.read_text() == first
    assert path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO) == 0
    with _served_webxr(webxr=WebXR(port=0, use_https=False)):
        assert _banner_key(capsys) != first


def _readable(path, monkeypatch):
    path.write_text('knownkey')
    path.chmod(0o644)


def _of_another_user(path, monkeypatch):
    path.write_text('knownkey')
    path.chmod(0o600)
    uid = os.getuid()
    monkeypatch.setattr(os, 'getuid', lambda: uid + 1)


def _closed_of_another_user(path, monkeypatch):
    _of_another_user(path, monkeypatch)
    path.chmod(0)


def _link(path, monkeypatch):
    target = path.with_name('known')
    target.write_text('knownkey')
    target.chmod(0o600)
    path.symlink_to(target)


def _empty(path, monkeypatch):
    path.write_text('')
    path.chmod(0o600)


def _fifo(path, monkeypatch):
    os.mkfifo(path, 0o600)


@pytest.mark.parametrize(
    ('make', 'error', 'match'),
    [
        (_readable, PermissionError, 'other users can read it'),
        (_of_another_user, PermissionError, 'belongs to another user'),
        (_closed_of_another_user, PermissionError, 'belongs to another user'),
        (_link, PermissionError, 'is a link'),
        (_empty, ValueError, 'is empty'),
        (_fifo, PermissionError, 'is not a regular file'),
    ],
    ids=['readable', 'another user', 'closed to this user', 'link', 'empty', 'fifo'],
)
def test_a_server_with_no_pairing_key_refuses_a_key_file_that_can_give_a_known_key(
    tmp_path, monkeypatch, make, error, match
):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    port = free_port()
    make(tmp_path / f'webxr_pairing_key_{port}', monkeypatch)
    run = WebXR(port=port, use_https=False).run(
        cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), cast(pimm.Clock, None)
    )
    with pytest.raises(error, match=match):
        next(run)


def _served_certificate(port: int) -> bytes:
    """The certificate that the server on ``port`` sends, in DER."""
    return ssl.PEM_cert_to_DER_cert(ssl.get_server_certificate(('127.0.0.1', port), timeout=5))


def _serve_https_once(port: int = 0, ssl_keyfile: str | None = None, ssl_certfile: str | None = None) -> bytes:
    """The certificate of a ``WebXR`` server on HTTPS on ``port`` with the TLS files ``ssl_keyfile`` and
    ``ssl_certfile``, which pairs a client and stops before it returns."""
    served = WebXR(port=port, pairing_key=_KEY, ssl_keyfile=ssl_keyfile, ssl_certfile=ssl_certfile)
    with _served_webxr(webxr=served) as base:
        assert httpx.post(base + webxr.INPUT_PATH + _PAIRED, json={}, timeout=1.0, verify=False).status_code == 200
        return _served_certificate(served.port)


def _group_of(members: list[str], monkeypatch) -> None:
    """Make each group have the ``members``, and make this user ``me``, whose own group holds each new file."""
    me = pwd.struct_passwd(('me', 'x', os.geteuid(), os.getegid(), '', '/', '/bin/sh'))
    monkeypatch.setattr(pwd, 'getpwuid', lambda uid: me)
    monkeypatch.setattr(pwd, 'getpwall', lambda: [me])
    monkeypatch.setattr(grp, 'getgrgid', lambda gid: grp.struct_group(('team', 'x', gid, members)))


@pytest.mark.parametrize('mode', [0o700, 0o1777, 0o770], ids=['private', 'sticky', 'private group'])
def test_servers_on_one_port_on_https_serve_one_certificate_from_files_that_only_this_user_can_change(
    tmp_path, monkeypatch, mode
):
    tmp_path.chmod(mode)
    _group_of([], monkeypatch)
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    monkeypatch.chdir(tmp_path)
    port = free_port()
    umask = os.umask(0o002)
    try:
        first, second = _serve_https_once(port), _serve_https_once(port)
    finally:
        os.umask(umask)
    assert first == second
    key, cert = tmp_path / f'webxr_key_{port}.pem', tmp_path / f'webxr_cert_{port}.pem'
    assert ssl.PEM_cert_to_DER_cert(cert.read_text()) == first
    assert key.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO) == 0
    assert cert.stat().st_mode & (stat.S_IWGRP | stat.S_IWOTH) == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([key.name, cert.name])


def _start(server: WebXR) -> None:
    """Take the first step of ``server``, in which it reads its keys and starts."""
    next(server.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), cast(pimm.Clock, None)))


@pytest.mark.parametrize('scope', ['directory', 'parent'])
def test_a_server_on_https_refuses_a_tls_directory_when_other_users_can_replace_its_entries(
    tmp_path, monkeypatch, scope
):
    directory = tmp_path / 'tls'
    directory.mkdir(mode=0o700)
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(directory))
    monkeypatch.chdir(tmp_path)
    unsafe = directory if scope == 'directory' else directory.parent
    unsafe.chmod(0o777)
    access = 'change' if scope == 'directory' else 'replace'
    problem = f'{unsafe} has mode 0o777, so other users can {access} {directory}. Set TMPDIR'
    with pytest.raises(PermissionError, match=re.escape(problem)):
        _start(WebXR(port=0, pairing_key=_KEY))
    assert list(directory.iterdir()) == []


@pytest.mark.parametrize('missing', ['key', 'cert'])
def test_a_server_on_https_makes_a_new_pair_when_a_file_of_the_pair_is_missing(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    monkeypatch.chdir(tmp_path)
    port = free_port()
    first = _serve_https_once(port)
    (tmp_path / f'webxr_{missing}_{port}.pem').unlink()
    assert _serve_https_once(port) != first


def _key_readable(key, cert, monkeypatch):
    key.chmod(0o640)


def _cert_writable(key, cert, monkeypatch):
    cert.chmod(0o664)


def _pair_of_another_user(key, cert, monkeypatch):
    uid = os.getuid()
    monkeypatch.setattr(os, 'getuid', lambda: uid + 1)


def _key_closed_of_another_user(key, cert, monkeypatch):
    _pair_of_another_user(key, cert, monkeypatch)
    key.chmod(0)


def _key_link(key, cert, monkeypatch):
    target = key.with_name('known.pem')
    key.rename(target)
    key.symlink_to(target)


def _cert_fifo(key, cert, monkeypatch):
    cert.unlink()
    os.mkfifo(cert, 0o644)


@pytest.mark.parametrize(
    ('make', 'match'),
    [
        (_key_readable, 'other users can read it'),
        (_cert_writable, 'other users can change it'),
        (_pair_of_another_user, 'belongs to another user'),
        (_key_closed_of_another_user, 'belongs to another user'),
        (_key_link, 'is a link'),
        (_cert_fifo, 'is not a regular file'),
    ],
    ids=[
        'readable key',
        'writable certificate',
        'another user',
        'key closed to this user',
        'key link',
        'certificate fifo',
    ],
)
def test_a_server_on_https_refuses_tls_files_that_another_user_can_change_or_read(tmp_path, monkeypatch, make, match):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    monkeypatch.chdir(tmp_path)
    port = free_port()
    _serve_https_once(port)
    make(tmp_path / f'webxr_key_{port}.pem', tmp_path / f'webxr_cert_{port}.pem', monkeypatch)
    with pytest.raises(PermissionError, match=match):
        _start(WebXR(port=port, pairing_key=_KEY))


def _contents(directory):
    """Each entry of ``directory`` by name: whether it is a link, and the bytes it reads."""
    return {path.name: (path.is_symlink(), path.read_bytes()) for path in directory.iterdir()}


@pytest.mark.parametrize(
    ('make', 'problem'),
    [(_pair_of_another_user, 'belongs to another user'), (_key_link, 'is a link')],
    ids=['another user', 'key link'],
)
def test_a_server_on_https_refuses_a_lone_tls_file_that_fails_a_check_and_leaves_it_as_it_is(
    tmp_path, monkeypatch, make, problem
):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    monkeypatch.chdir(tmp_path)
    port = free_port()
    _serve_https_once(port)
    key, cert = tmp_path / f'webxr_key_{port}.pem', tmp_path / f'webxr_cert_{port}.pem'
    cert.unlink()
    make(key, cert, monkeypatch)
    known = _contents(tmp_path)
    remedy = 'Use another port, or set ssl_keyfile and ssl_certfile'
    with pytest.raises(PermissionError, match=re.escape(f'{key} {problem}. {remedy}')):
        _start(WebXR(port=port, pairing_key=_KEY))
    assert _contents(tmp_path) == known


def _make_tls_pair(directory: Path) -> tuple[Path, Path]:
    """A new ``key.pem`` in ``directory``, and ``cert.pem`` that the key signs."""
    key, cert = directory / 'key.pem', directory / 'cert.pem'
    command = ['openssl', 'req', '-x509', '-nodes', '-days', '1', '-newkey', 'rsa:2048', '-subj', '/CN=localhost']
    subprocess.run([*command, '-keyout', key, '-out', cert], check=True, capture_output=True)
    return key, cert


def test_a_server_on_https_serves_the_given_pair_with_a_key_that_its_group_can_read(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    (certs := tmp_path / 'certs').mkdir()
    key, cert = _make_tls_pair(certs)
    key.chmod(0o640)
    served = _serve_https_once(ssl_keyfile=str(key), ssl_certfile=str(cert))
    assert served == ssl.PEM_cert_to_DER_cert(cert.read_text())
    assert not list(tmp_path.glob('webxr_*'))


def test_a_server_on_https_serves_the_pair_of_this_user_in_a_sticky_working_directory_that_all_users_can_change(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    (shared := tmp_path / 'shared').mkdir()
    shared.chmod(0o1777)
    monkeypatch.chdir(shared)
    _, cert = _make_tls_pair(shared)
    assert _serve_https_once() == ssl.PEM_cert_to_DER_cert(cert.read_text())
    assert not list(tmp_path.glob('webxr_*'))


def test_a_server_on_https_serves_the_pair_in_a_working_directory_that_only_the_private_group_of_this_user_can_change(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    (work := tmp_path / 'work').mkdir()
    work.chmod(0o775)
    monkeypatch.chdir(work)
    _, cert = _make_tls_pair(work)
    _group_of([], monkeypatch)
    assert _serve_https_once() == ssl.PEM_cert_to_DER_cert(cert.read_text())


@pytest.mark.parametrize('given', [True, False], ids=['given', 'working directory'])
def test_a_server_on_https_refuses_a_key_that_all_users_can_read(tmp_path, monkeypatch, given):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    (certs := tmp_path / 'certs').mkdir()
    monkeypatch.chdir(certs)
    key, cert = _make_tls_pair(certs)
    key.chmod(0o644)
    keyfile, certfile = (str(key), str(cert)) if given else (None, None)
    problem = f'{key} has mode 0o644, so all users can read it. Run chmod o-r {key}'
    with pytest.raises(PermissionError, match=re.escape(problem)):
        _start(WebXR(port=0, pairing_key=_KEY, ssl_keyfile=keyfile, ssl_certfile=certfile))
    assert not list(tmp_path.glob('webxr_*'))


def test_a_server_on_https_serves_a_given_pair_in_the_home_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path))
    (certs := tmp_path / 'certs').mkdir()
    _, cert = _make_tls_pair(certs)
    served = _serve_https_once(ssl_keyfile='~/certs/key.pem', ssl_certfile='~/certs/cert.pem')
    assert served == ssl.PEM_cert_to_DER_cert(cert.read_text())


def test_a_server_on_https_names_the_tls_files_that_it_cannot_load(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    (certs := tmp_path / 'certs').mkdir()
    (other := tmp_path / 'other').mkdir()
    key, _ = _make_tls_pair(certs)
    _, cert = _make_tls_pair(other)
    with pytest.raises(ssl.SSLError, match=re.escape(f'The TLS key is {key}, and the certificate is {cert}')):
        _start(WebXR(port=0, pairing_key=_KEY, ssl_keyfile=str(key), ssl_certfile=str(cert)))


@pytest.mark.parametrize('missing', ['ssl_keyfile', 'ssl_certfile'])
def test_a_server_on_https_refuses_a_given_path_with_no_file(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    (certs := tmp_path / 'certs').mkdir()
    key, cert = _make_tls_pair(certs)
    files = {'ssl_keyfile': key, 'ssl_certfile': cert}
    files[missing].unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(f'There is no {missing} at {files[missing]}')):
        _start(WebXR(port=0, pairing_key=_KEY, ssl_keyfile=str(key), ssl_certfile=str(cert)))
    assert not list(tmp_path.glob('webxr_*'))


@pytest.mark.parametrize(
    'files',
    [{'ssl_keyfile': 'key.pem'}, {'ssl_certfile': 'cert.pem'}, {'ssl_keyfile': '', 'ssl_certfile': 'cert.pem'}],
    ids=['key alone', 'certificate alone', 'empty key'],
)
def test_a_server_refuses_ssl_keyfile_and_ssl_certfile_that_are_not_two_paths(files):
    with pytest.raises(ValueError, match='Give ssl_keyfile and ssl_certfile as two paths, or neither'):
        WebXR(port=0, **files)


@pytest.mark.parametrize(('there', 'missing'), [('key.pem', 'cert.pem'), ('cert.pem', 'key.pem')])
def test_a_server_on_https_refuses_a_working_directory_with_one_file_of_the_pair(tmp_path, monkeypatch, there, missing):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    (work := tmp_path / 'work').mkdir()
    monkeypatch.chdir(work)
    _make_tls_pair(work)
    (work / missing).unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(f'{work} has {there} and no {missing}')):
        _start(WebXR(port=0, pairing_key=_KEY))
    assert not list(tmp_path.glob('webxr_*'))


def _entry_of_another_user(path, monkeypatch):
    """Make ``os.lstat`` give ``path`` the owner of another user."""
    lstat, other = os.lstat, os.geteuid() + 1

    def lstat_of_another_user(entry, *args, **kwargs):
        status = lstat(entry, *args, **kwargs)
        if os.fspath(entry) != os.fspath(path):
            return status
        fields = list(status[:10])
        fields[4] = other
        return os.stat_result(fields)

    monkeypatch.setattr(os, 'lstat', lstat_of_another_user)


def _shared_key_of_another_user(work, monkeypatch):
    _entry_of_another_user(work / 'key.pem', monkeypatch)
    return work / 'key.pem', 'belongs to another user, so other users can change key.pem'


def _shared_key_link_of_another_user(work, monkeypatch):
    (known := work.parent / 'known').mkdir()
    (work / 'key.pem').rename(known / 'key.pem')
    (work / 'key.pem').symlink_to(known / 'key.pem')
    _entry_of_another_user(work / 'key.pem', monkeypatch)
    return work / 'key.pem', 'belongs to another user, so other users can replace key.pem'


def _shared_directory_not_sticky(work, monkeypatch):
    work.chmod(0o777)
    return work, 'has mode 0o777, so other users can replace key.pem'


def _shared_group_directory(work, monkeypatch):
    work.chmod(0o775)
    _group_of(['other'], monkeypatch)
    return work, 'has mode 0o775, and this user is not the one member of its group, so other users can replace key.pem'


def _shared_directory_with_an_access_acl(work, monkeypatch):
    work.chmod(0o775)
    _group_of([], monkeypatch)
    listxattr = os.listxattr

    def listxattr_with_an_acl(path, **kwargs):
        return ['system.posix_acl_access'] if os.fspath(path) == os.fspath(work) else listxattr(path, **kwargs)

    monkeypatch.setattr(os, 'listxattr', listxattr_with_an_acl)
    return work, 'has mode 0o775 and an access ACL, so other users can replace key.pem'


def _cert_that_all_users_can_change(work, monkeypatch):
    (work / 'cert.pem').chmod(0o666)
    return work / 'cert.pem', 'has mode 0o666, so other users can change cert.pem'


def _key_link_to_a_directory_that_is_not_sticky(work, monkeypatch):
    (elsewhere := work.parent / 'elsewhere').mkdir()
    elsewhere.chmod(0o777)
    (work / 'key.pem').rename(elsewhere / 'key.pem')
    (work / 'key.pem').symlink_to(elsewhere / 'key.pem')
    return elsewhere, 'has mode 0o777, so other users can replace key.pem'


@pytest.mark.parametrize(
    'make',
    [
        _shared_key_of_another_user,
        _shared_key_link_of_another_user,
        _shared_directory_not_sticky,
        _shared_group_directory,
        pytest.param(
            _shared_directory_with_an_access_acl,
            marks=pytest.mark.skipif(sys.platform != 'linux', reason='The check reads an ACL only on Linux'),
        ),
        _cert_that_all_users_can_change,
        _key_link_to_a_directory_that_is_not_sticky,
    ],
    ids=[
        'key of another user',
        'key link of another user',
        'not sticky',
        'shared group',
        'access ACL',
        'certificate that all users can change',
        'key link',
    ],
)
def test_a_server_on_https_refuses_a_pair_in_a_shared_working_directory_that_another_user_can_change(
    tmp_path, monkeypatch, make
):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    (work := tmp_path / 'shared').mkdir()
    work.chmod(0o1777)
    monkeypatch.chdir(work)
    _make_tls_pair(work)
    part, problem = make(work, monkeypatch)
    remedy = 'Run in another directory, or give ssl_keyfile and ssl_certfile'
    with pytest.raises(PermissionError, match=re.escape(f'{part} {problem}. {remedy}')):
        _start(WebXR(port=0, pairing_key=_KEY))
    assert not list(tmp_path.glob('webxr_*'))


def _given_pair_in_the_directory(certs, tmp_path):
    return certs, certs / 'key.pem', certs / 'cert.pem'


def _given_pair_through_a_link_in_the_directory(certs, tmp_path):
    (shared := tmp_path / 'shared').mkdir()
    (shared / 'certs').symlink_to(certs)
    return shared, shared / 'certs' / 'key.pem', shared / 'certs' / 'cert.pem'


def _given_pair_through_a_second_link_in_the_directory(certs, tmp_path):
    (shared := tmp_path / 'shared').mkdir()
    (home := tmp_path / 'home').mkdir()
    for name in ('key.pem', 'cert.pem'):
        (shared / name).symlink_to(certs / name)
        (home / name).symlink_to(shared / name)
    return shared, home / 'key.pem', home / 'cert.pem'


@pytest.mark.parametrize(
    'make',
    [
        _given_pair_in_the_directory,
        _given_pair_through_a_link_in_the_directory,
        _given_pair_through_a_second_link_in_the_directory,
    ],
    ids=['directory', 'link in the directory', 'second link in the directory'],
)
def test_a_server_on_https_refuses_a_given_pair_in_a_directory_that_all_users_can_change_and_is_not_sticky(
    tmp_path, monkeypatch, make
):
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path))
    (certs := tmp_path / 'certs').mkdir()
    _make_tls_pair(certs)
    shared, key, cert = make(certs, tmp_path)
    shared.chmod(0o777)
    problem = f'{shared} has mode 0o777, so other users can replace {key}'
    remedy = 'Give a key and a certificate that only this user and root can change or replace'
    with pytest.raises(PermissionError, match=re.escape(f'{problem}. {remedy}')):
        _start(WebXR(port=0, pairing_key=_KEY, ssl_keyfile=str(key), ssl_certfile=str(cert)))


def test_an_empty_pairing_key_is_refused():
    with pytest.raises(ValueError, match='must not be empty'):
        WebXR(port=0, pairing_key='')


def test_the_banner_prints_the_page_url_with_the_pairing_key_in_its_fragment_on_a_terminal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(sys.stdout, 'isatty', lambda: True)
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    with _served_webxr(webxr=served):
        pass
    assert f':{served.port}/#{webxr.PAIRING_FIELD}={_KEY} <<<' in capsys.readouterr().out


def test_the_banner_goes_out_at_once_when_the_output_is_a_pipe(monkeypatch):
    read_end, write_end = os.pipe()
    os.set_blocking(read_end, False)
    # As Python opens the output when it is a pipe: with a buffer that goes out only when it is full
    pipe = open(write_end, 'w', buffering=io.DEFAULT_BUFFER_SIZE)
    monkeypatch.setattr(sys, 'stdout', pipe)
    out = ''
    try:
        with _served_webxr(), contextlib.suppress(BlockingIOError):
            out = os.read(read_end, io.DEFAULT_BUFFER_SIZE).decode()
    finally:
        monkeypatch.undo()
        pipe.close()
        os.close(read_end)
    assert f'#{webxr.PAIRING_FIELD}=<key> <<<' in out
    assert _KEY not in out


def test_the_socket_sends_the_hands_whose_buzz_count_grew_after_a_message_of_the_page_and_no_buzz_from_before_it(world):
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    served.controller_positions._bind(RecordingEmitter(), clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    buzz = ManualCommandReceiver[dict[str, int]]()
    served.buzz._bind(buzz)
    controller = json.dumps(webxr.controller_message({webxr.RIGHT: Transform3D()}, {webxr.RIGHT: RELEASED}))
    buzz.push({webxr.LEFT: 3, webxr.RIGHT: 1})
    with (
        _served_webxr(webxr=served) as base,
        ws_client.connect(base.replace('http', 'ws') + webxr.CONTROLLER_PATH + _PAIRED) as ws,
    ):
        assert webxr.SIGNAL_FIELD in json.loads(ws.recv(timeout=5)), 'the first message gives the ICE servers'
        ws.send(controller)
        with pytest.raises(TimeoutError):
            ws.recv(timeout=0.3)
        buzz.push({webxr.LEFT: 4, webxr.RIGHT: 1})
        buzz.push({webxr.LEFT: 6, webxr.RIGHT: 2})
        ws.send(controller)
        assert json.loads(ws.recv(timeout=5)) == {webxr.BUZZ_FIELD: [webxr.LEFT]}
        ws.send(controller)
        # The left count grew by 2 since the last message: one buzz of each hand for each message, at most
        assert json.loads(ws.recv(timeout=5)) == {webxr.BUZZ_FIELD: [webxr.LEFT, webxr.RIGHT]}
        ws.send(controller)
        with pytest.raises(TimeoutError):
            ws.recv(timeout=0.3)


def _presses_of_a(world, connections: list[list[tuple[int, float]]]) -> list[int]:
    """The presses of A that the controller stream emits for ``connections``, one after the other. Each message of a
    connection is the count of A presses on the page and how many milliseconds before it reaches the stream the page
    sent it. The page clock is far from the clock of the stream."""
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    buttons = RecordingEmitter()
    served.controller_positions._bind(RecordingEmitter(), clock=world.clock)
    served.buttons._bind(buttons, clock=world.clock)
    page_clock_ms = -1e9

    def tracked() -> list[webxr.ControllerButtons]:
        # The close of each connection emits a sample with no controller
        return [right for _, sample in buttons.emitted if (right := sample[webxr.RIGHT]) is not None]

    def message(presses_of_a: int, delay_ms: float) -> str:
        state = webxr.ControllerButtons((0.0,) * 6, (0, 0, 0, 0, presses_of_a, 0))
        sent_ms = time.monotonic() * 1000 + page_clock_ms - delay_ms
        return json.dumps(webxr.controller_message({webxr.RIGHT: Transform3D()}, {webxr.RIGHT: state}, sent_ms))

    with _served_webxr(webxr=served) as base:
        for messages in connections:
            with ws_client.connect(base.replace('http', 'ws') + webxr.CONTROLLER_PATH + _PAIRED) as ws:
                sent = len(tracked()) + len(messages)
                for presses_of_a, delay_ms in messages:
                    ws.send(message(presses_of_a, delay_ms))
                deadline = time.monotonic() + 5
                while len(tracked()) < sent:
                    assert time.monotonic() < deadline, 'the stream emitted no sample'
                    time.sleep(0.01)
    return [right.presses[4] for right in tracked()]


def test_a_press_that_the_page_counted_while_its_socket_was_closed_does_not_count(world):
    # The page counts 3 presses of A while it is not connected
    assert _presses_of_a(world, [[(1, 0), (2, 0)], [(5, 0), (6, 0)]]) == [0, 1, 0, 1]


def test_the_presses_of_a_backlog_after_a_stall_of_the_network_do_not_count(world):
    # The page sends 3 presses during a stall of 3 s, and they all come at once when the stall ends
    backlog = [(2, 3000), (3, 2000), (4, 1000)]
    assert _presses_of_a(world, [[(0, 0), (1, 0), *backlog, (5, 0)]]) == [0, 1, 0, 0, 0, 1]


def test_a_press_right_after_a_slow_stretch_that_is_not_stale_counts(world):
    # Each message comes later than the one before, but never more than the stale limit of 500 ms later than the first
    assert _presses_of_a(world, [[(0, 0), (0, 200), (0, 400), (1, 400)]]) == [0, 0, 0, 1]


def test_a_press_at_the_end_of_a_long_connection_counts_while_the_page_clock_runs_slow():
    # The page sends once each second for 3 hours, and its clock runs 100 ppm slow: the delay grows by 1080 ms
    delay, presses = webxr._ConnectionDelay(stale_limit=0.5), webxr._HolderPresses()
    received = np.arange(3 * 3600 + 1) * 1000.0
    sent = received * (1 - 100e-6) - 1e9
    counts = [0] * (len(received) - 1) + [1]
    seen = []
    for count, sent_ms, received_ms in zip(counts, sent, received, strict=True):
        state = webxr.ControllerButtons((0.0,) * 6, (0, 0, 0, 0, count, 0))
        stale = delay.add(sent_ms, received_ms) is webxr._Arrival.STALE
        right = presses.counted({webxr.RIGHT: state}, stale)[webxr.RIGHT]
        assert right is not None
        seen.append(right.presses[4])
    assert seen == counts


def _stream(served: WebXR, clock: Callable[[], float] = time.monotonic) -> webxr._ControllerStream:
    """The controller stream of the only page of ``served``, on ``clock``."""
    return webxr._ControllerStream(served, webxr._PageControl(served, math.inf, clock))


def _losses_emitted(world: pimm.World, connections: list[list[tuple[int | None, bool, float]]]) -> list[int | None]:
    """The losses of tracking of the right controller that the controller stream emits for ``connections``, one after
    the other, or ``None`` for a sample that does not track it. Each message of a connection gives the count of losses
    of the right controller that the page sends, or ``None`` for a page that sends no count; whether the page tracks
    the controller; and how many milliseconds before it reaches the stream the page sent it."""
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    buttons = RecordingEmitter()
    served.controller_positions._bind(RecordingEmitter(), clock=world.clock)
    served.buttons._bind(buttons, clock=world.clock)
    for messages in connections:
        stream = _stream(served)
        for losses, tracked, delay_ms in messages:
            sent_ms = time.monotonic() * 1000 - delay_ms
            pose = {webxr.RIGHT: Transform3D()} if tracked else {}
            message = webxr.controller_message(pose, {webxr.RIGHT: RELEASED} if tracked else {}, sent_ms)
            if losses is None:
                message.pop(webxr.LOSSES_FIELD, None)
            else:
                message[webxr.LOSSES_FIELD] = {webxr.LEFT: 0, webxr.RIGHT: losses}
            stream.take_from_socket(message)
    return [None if sample[webxr.RIGHT] is None else sample[webxr.RIGHT].losses for _, sample in buttons.emitted]


def test_the_controller_stream_emits_the_losses_that_each_connection_counted_and_none_from_before_it(world: pimm.World):
    connections = [
        # A sample that does not track the controller does not show its count, and the next one that tracks it does
        [(0, True, 0), (1, True, 0), (2, False, 0), (3, True, 0)],
        # The page connects again: it counts on from 3
        [(3, True, 0), (4, True, 0)],
        # A new page counts from 0, and a page that counted losses before it connected
        [(0, True, 0), (1, True, 0)],
        [(7, True, 0), (7, True, 0)],
        # A page that sends no count
        [(None, True, 0), (None, True, 0)],
        # A backlog after a stall of the network keeps its losses, as a backlog that a channel loses does
        [(0, True, 0), (1, True, 3000), (1, True, 0)],
    ]
    assert _losses_emitted(world, connections) == [0, 1, None, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6]


class _ManualClock:
    """A monotonic clock in seconds that the test sets."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.mark.parametrize('socket_path', [True, False], ids=['socket', 'channel'])
def test_a_stale_touch_stream_loses_tracking_once_and_discards_the_press_during_the_delay(
    world: pimm.World, socket_path: bool
):
    served = WebXR(port=0, frontend=Frontend.PHONE, stale_limit=0.05)
    positions, buttons = RecordingEmitter(), RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(buttons, clock=world.clock)
    clock = _ManualClock()
    stream = _stream(served, clock)
    messages = [(0, 0, 0), (33, 1, 0), (66, 2, 0), (99, 3, 1), (240, 3, 1), (300, 4, 1)]
    for i, (sent_ms, count, losses) in enumerate(messages):
        clock.now = i * 0.06
        state = webxr.ControllerButtons((1.0,) * 6, (0, 0, 0, 0, count, 0), losses, webxr.Touch('trial', 1))
        message = webxr.controller_message({webxr.RIGHT: Transform3D()}, {webxr.RIGHT: state}, sent_ms)
        if socket_path:
            stream.take_from_socket(message)
        else:
            stream.take_from_channel(json.dumps(message))
    assert [sample[webxr.RIGHT] is None for _, sample in positions.emitted] == [False, False, True, True, False, False]
    assert [
        None if (right := sample[webxr.RIGHT]) is None else (right.presses[4], right.losses)
        for _, sample in buttons.emitted
    ] == [(0, 0), (1, 0), None, None, (0, 2), (1, 2)]


@pytest.mark.parametrize('silence_s', [2.9, 3.1])
def test_a_page_keeps_control_through_a_short_silence_and_loses_it_to_another_page_after_a_long_one(
    world: pimm.World, silence_s: float
):
    served = WebXR(port=0)
    positions, buttons = RecordingEmitter(), RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(buttons, clock=world.clock)
    clock = _ManualClock()
    control = webxr._PageControl(served, served.holder_silence_limit, clock)
    silent, other = webxr._ControllerStream(served, control), webxr._ControllerStream(served, control)
    silent.take_from_channel(_sample(1.0, 0.0))
    clock.now = silence_s
    other.take_from_channel(_sample(2.0, 0.0))
    silent.take_from_channel(_sample(3.0, 3500.0))
    if silence_s < 3:
        assert _xs(positions) == [1.0, 3.0]
    else:
        assert _xs(positions) == [1.0, None, 2.0]
        assert buttons.emitted[1][1] == {webxr.LEFT: None, webxr.RIGHT: None}
        assert served.tracking_losses == {webxr.LEFT: 1, webxr.RIGHT: 1}


@pytest.mark.parametrize('disconnects', [True, False], ids=['disconnect', 'silence'])
def test_while_viewers_are_kept_a_lost_control_goes_to_a_page_that_connects_after_the_loss_and_not_to_an_open_one(
    world: pimm.World, disconnects: bool
):
    served = WebXR(port=0)
    positions = RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    viewer_hold = ManualCommandReceiver[webxr.ViewerHold]()
    served.viewer_hold._bind(viewer_hold)
    clock = _ManualClock()
    control = webxr._PageControl(served, served.holder_silence_limit, clock)
    holder, viewer = webxr._ControllerStream(served, control), webxr._ControllerStream(served, control)
    viewer_hold.push(webxr.ViewerHold(True, 0))
    clock.now = 1.0
    holder.take_from_channel(_sample(1.0, 0.0))
    if disconnects:
        control.release(holder)
    clock.now = 2.0
    again = webxr._ControllerStream(served, control)
    clock.now = 10.0
    viewer.take_from_channel(_sample(-1.0, 0.0))
    again.take_from_channel(_sample(2.0, 0.0))
    control.release(again)
    viewer.take_from_channel(_sample(-2.0, 10.0))
    viewer_hold.push(webxr.ViewerHold(False, 2))
    viewer.take_from_channel(_sample(3.0, 20.0))
    assert _xs(positions) == [1.0, None, 2.0, None, 3.0]


@pytest.mark.parametrize('disconnects', [True, False], ids=['disconnect', 'silence'])
def test_an_open_page_takes_a_lost_control_only_after_the_viewer_hold_has_the_release(
    world: pimm.World, disconnects: bool
):
    served = WebXR(port=0)
    positions = RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    viewer_hold = ManualCommandReceiver[webxr.ViewerHold]()
    served.viewer_hold._bind(viewer_hold)
    clock = _ManualClock()
    control = webxr._PageControl(served, served.holder_silence_limit, clock)
    holder, viewer = webxr._ControllerStream(served, control), webxr._ControllerStream(served, control)
    viewer_hold.push(webxr.ViewerHold(False, 0))
    clock.now = 1.0
    holder.take_from_channel(_sample(1.0, 0.0))
    if disconnects:
        holder.close()
    clock.now = 10.0
    for sent_ms in (0.0, 10.0):
        viewer.take_from_channel(_sample(2.0, sent_ms))
    assert _xs(positions) == [1.0, None]
    viewer_hold.push(webxr.ViewerHold(False, positions.emitted[-1][0][webxr.CONTROL_RELEASES]))
    viewer.take_from_channel(_sample(3.0, 20.0))
    assert _xs(positions) == [1.0, None, 3.0]


def test_a_freed_control_goes_to_one_of_two_viewers(world: pimm.World):
    served = WebXR(port=0)
    positions = RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    clock = _ManualClock()
    control = webxr._PageControl(served, served.holder_silence_limit, clock)
    holder, second, third = (webxr._ControllerStream(served, control) for _ in range(3))
    for x, page in [(1.0, holder), (2.0, second), (3.0, third)]:
        page.take_from_channel(_sample(x, 10.0))
    control.release(holder)
    for x, page in [(4.0, third), (5.0, second), (6.0, third)]:
        page.take_from_channel(_sample(x, 10.0 * x))
    assert _xs(positions) == [1.0, None, 4.0, 6.0]


def test_a_page_whose_controllers_the_headset_does_not_track_keeps_control(world: pimm.World):
    served = WebXR(port=0)
    positions = RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    clock = _ManualClock()
    control = webxr._PageControl(served, served.holder_silence_limit, clock)
    holder, other = webxr._ControllerStream(served, control), webxr._ControllerStream(served, control)
    for second in range(1, 6):
        clock.now = float(second)
        holder.take_from_channel(json.dumps(webxr.controller_message({}, {}, second * 1000.0)))
        other.take_from_channel(_sample(9.0, second * 1000.0))
    assert _xs(positions) == [None] * 5


def test_a_page_that_no_other_page_replaced_goes_on_after_a_long_silence_with_no_loss(world: pimm.World):
    served = WebXR(port=0)
    positions, buttons = RecordingEmitter(), RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(buttons, clock=world.clock)
    clock = _ManualClock()
    stream = webxr._ControllerStream(served, webxr._PageControl(served, served.holder_silence_limit, clock))
    stream.take_from_socket(json.loads(_sample(1.0, 0.0)))
    clock.now = 60.0
    stream.take_from_socket(json.loads(_sample(2.0, 60_000.0)))
    assert _xs(positions) == [1.0, 2.0]
    assert [sample[webxr.RIGHT].holder for _, sample in buttons.emitted] == [1, 1]
    assert served.tracking_losses == {webxr.LEFT: 0, webxr.RIGHT: 0}


def test_the_presses_and_the_losses_of_a_page_while_another_page_has_control_do_not_count(world: pimm.World):
    served = WebXR(port=0)
    buttons = RecordingEmitter()
    served.controller_positions._bind(RecordingEmitter(), clock=world.clock)
    served.buttons._bind(buttons, clock=world.clock)
    clock = _ManualClock()
    control = webxr._PageControl(served, served.holder_silence_limit, clock)
    first, second = webxr._ControllerStream(served, control), webxr._ControllerStream(served, control)

    def send(page: webxr._ControllerStream, presses: int, losses: int) -> None:
        clock.now += 0.01
        state = webxr.ControllerButtons((0.0,) * 6, (0, 0, 0, 0, presses, 0), losses)
        message = webxr.controller_message({webxr.RIGHT: Transform3D()}, {webxr.RIGHT: state}, clock.now * 1000)
        page.take_from_socket(message)

    send(first, 0, 0)
    send(first, 1, 0)
    clock.now += 4
    send(second, 5, 7)
    # The first page is back, and sees that the second page has control
    send(first, 3, 2)
    control.release(second)
    send(first, 4, 3)
    send(first, 5, 4)
    seen = [
        None if (right := sample[webxr.RIGHT]) is None else (right.holder, right.presses[4], right.losses)
        for _, sample in buttons.emitted
    ]
    # Each release adds one loss
    assert seen == [(1, 0, 0), (1, 1, 0), None, (2, 0, 1), None, (3, 0, 2), (3, 1, 3)]


@pytest.mark.parametrize('from_socket', [True, False], ids=['socket', 'channel'])
def test_a_delayed_press_does_not_count_when_its_page_gets_control_again(world: pimm.World, from_socket: bool):
    served = WebXR(port=0)
    buttons = RecordingEmitter()
    served.controller_positions._bind(RecordingEmitter(), clock=world.clock)
    served.buttons._bind(buttons, clock=world.clock)
    clock = _ManualClock()
    control = webxr._PageControl(served, served.holder_silence_limit, clock)
    delayed, other = webxr._ControllerStream(served, control), webxr._ControllerStream(served, control)

    def send(page: webxr._ControllerStream, presses: int, sent_s: float) -> None:
        state = webxr.ControllerButtons((0.0,) * 6, (0, 0, 0, 0, 0, presses))
        message = webxr.controller_message({webxr.RIGHT: Transform3D()}, {webxr.RIGHT: state}, sent_s * 1000)
        if from_socket:
            page.take_from_socket(message)
        else:
            page.take_from_channel(json.dumps(message))

    send(delayed, 0, 0.0)
    clock.now = 4.0
    send(other, 0, 4.0)
    other.close()
    for presses, sent_s in [(0, 0.1), (0, 0.2), (1, 0.3)]:
        clock.now += 0.01
        send(delayed, presses, sent_s)
    clock.now = 5.0
    send(delayed, 2, 5.0)
    seen = [None if (right := sample[webxr.RIGHT]) is None else right.presses[5] for _, sample in buttons.emitted]
    assert seen == [0, None, 0, None, 0, 0, 0, 1]


def _arrival_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [message for message in caplog.messages if message.startswith('Controller messages:')]


def test_the_controller_stream_logs_how_its_messages_came_on_each_path_each_5_s(
    world: pimm.World, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.INFO, logger=webxr.__name__)
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    served.controller_positions._bind(RecordingEmitter(), clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    clock = _ManualClock()
    stream = _stream(served, clock)
    CHANNEL, SOCKET = webxr._MessagePath.CHANNEL, webxr._MessagePath.SOCKET
    # The arrival time in s on the clock of the service, the path, and the page time in ms or None for a bad message
    messages = [
        (0.00, SOCKET, 0.0),
        (0.05, SOCKET, 50.0),
        (0.10, CHANNEL, 100.0),
        (0.30, CHANNEL, 150.0),
        # Not newer than the message of 150 ms, so the stream does not apply them
        (0.31, CHANNEL, 120.0),
        (0.32, SOCKET, 140.0),
        (0.33, CHANNEL, None),
        (4.90, CHANNEL, 200.0),
        (5.00, CHANNEL, 250.0),
        (5.10, CHANNEL, 300.0),
    ]
    for received_s, path, sent_ms in messages:
        clock.now = received_s
        if path is SOCKET:
            stream.take_from_socket(json.loads(_sample(1.0, sent_ms)))
        else:
            stream.take_from_channel('not a controller message' if sent_ms is None else _sample(1.0, sent_ms))
    assert _arrival_lines(caplog) == [
        'Controller messages: 9 in 5.0 s, 6 on the channel, 3 on /ws, 6 applied; '
        'gap between applied 100/3720/4600 ms (median/95th/max); page interval 50/50/50 ms (median/95th/max); '
        'page frames: unknown'
    ]
    clock.now = 10.0
    stream.take_from_channel(_sample(1.0, 410.0))
    assert _arrival_lines(caplog)[1:] == [
        'Controller messages: 2 in 5.0 s, 2 on the channel, 0 on /ws, 2 applied; '
        'gap between applied 2500/4660/4900 ms (median/95th/max); page interval 80/107/110 ms (median/95th/max); '
        'page frames: unknown'
    ]


@pytest.mark.parametrize(
    ('late', 'logged'),
    [
        # The page counted 7 late frames before it connected
        ([7, 7, 9, 9, 10], ['2 late, 3 with no head pose', '1 late, 0 with no head pose']),
        # A browser that gives no frame rate
        ([None] * 5, ['unknown late, 3 with no head pose', 'unknown late, 0 with no head pose']),
    ],
)
def test_the_controller_stream_logs_the_new_late_frames_and_frames_with_no_head_pose_of_the_page(
    world: pimm.World, caplog: pytest.LogCaptureFixture, late: list[int | None], logged: list[str]
):
    caplog.set_level(logging.INFO, logger=webxr.__name__)
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    served.controller_positions._bind(RecordingEmitter(), clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    clock = _ManualClock()
    stream = _stream(served, clock)
    for received_s, late_frames, poseless in zip([0.0, 2.0, 5.0, 7.0, 10.0], late, [4, 4, 7, 7, 7], strict=True):
        clock.now = received_s
        message = json.loads(_sample(1.0, received_s * 1000))
        message[webxr.FRAMES_FIELD] = {webxr.LATE_FRAMES: late_frames, webxr.POSELESS_FRAMES: poseless}
        stream.take_from_channel(json.dumps(message))
    assert [line.split('page frames: ')[1] for line in _arrival_lines(caplog)] == logged


@pytest.mark.parametrize('limit', [0.0, -0.5, float('inf'), float('nan')])
def test_a_time_limit_that_is_not_finite_and_positive_is_refused(limit: float):
    with pytest.raises(ValueError, match='stale_limit must be finite and positive'):
        WebXR(port=0, stale_limit=limit)
    with pytest.raises(ValueError, match='holder_silence_limit must be finite and positive'):
        WebXR(port=0, holder_silence_limit=limit)


def test_a_controller_message_refuses_a_controller_with_a_pose_and_no_buttons():
    with pytest.raises(ValueError, match='positions and buttons must name the same controllers'):
        webxr.controller_message({webxr.RIGHT: Transform3D()}, {})


def test_a_controller_message_refuses_a_controller_with_fewer_button_values_than_a_controller_has():
    with pytest.raises(ValueError, match='at least 6 button values'):
        webxr.controller_message(
            {webxr.RIGHT: Transform3D()}, {webxr.RIGHT: webxr.ControllerButtons((0.0,) * 5, (0,) * 5)}
        )


async def _first_signal(page: ClientConnection) -> dict:
    """The first setup message that ``page`` gets on ``/ws``."""
    return json.loads(await asyncio.wait_for(page.recv(), 10))[webxr.SIGNAL_FIELD]


def _page_socket(base: str) -> contextlib.AbstractAsyncContextManager[ClientConnection]:
    """A paired page on ``/ws`` of ``base``."""
    return ws_connect(base.replace('http', 'ws') + webxr.CONTROLLER_PATH + _PAIRED)


@contextlib.asynccontextmanager
async def _page_peer(
    base: str, offer_id: int = 1, codec: str | None = None
) -> AsyncIterator[tuple[MediaStreamTrack, RTCDataChannel, RTCDataChannel]]:
    """A page on ``/ws`` of ``base`` whose peer connection receives the headset video, as ``_peer_of_page`` gives."""
    async with _page_socket(base) as page, _peer_of_page(page, offer_id, codec) as peer:
        yield peer


@contextlib.asynccontextmanager
async def _peer_of_page(
    page: ClientConnection, offer_id: int = 1, codec: str | None = None
) -> AsyncIterator[tuple[MediaStreamTrack, RTCDataChannel, RTCDataChannel]]:
    """The peer connection of ``page`` that receives the headset video: its video track, its timing channel and its
    controller channel, once the service answers its offer ``offer_id``. The connection takes the ICE servers that the
    service sends first, as the page does. With ``codec``, such as ``video/H264``, the page offers only that video
    codec."""
    servers = await _first_signal(page)
    connection = RTCPeerConnection(RTCConfiguration(iceServers=[RTCIceServer(**s) for s in servers['iceServers']]))
    transceiver = connection.addTransceiver('video', direction='recvonly')
    if codec is not None:
        capabilities = RTCRtpSender.getCapabilities('video').codecs
        transceiver.setCodecPreferences([c for c in capabilities if c.mimeType.lower() == codec.lower()])
    timing = connection.createDataChannel(webrtc.TIMING_CHANNEL)
    controllers = connection.createDataChannel(webxr.CONTROLLER_CHANNEL, ordered=False, maxRetransmits=0)
    tracks: asyncio.Queue[MediaStreamTrack] = asyncio.Queue()
    connection.on('track', tracks.put_nowait)
    try:
        await connection.setLocalDescription(await connection.createOffer())
        offer = webrtc.Offer(id=offer_id, sdp=connection.localDescription.sdp)
        await page.send(json.dumps({webxr.SIGNAL_FIELD: offer.model_dump()}))
        reply = json.loads(await asyncio.wait_for(page.recv(), 10))
        answer = webrtc.Answer.model_validate(reply[webxr.SIGNAL_FIELD])
        assert answer.id == offer_id
        await connection.setRemoteDescription(RTCSessionDescription(answer.sdp, 'answer'))
        yield await asyncio.wait_for(tracks.get(), 10), timing, controllers
    finally:
        await connection.close()


async def _emit_frames(emitter: pimm.SignalEmitter, images: Iterator[np.ndarray]) -> None:
    """Emit each of ``images``, one each 20 ms."""
    for image in images:
        emitter.emit(image, time=pimm.Time(**{webrtc.VIEW_IMAGE: 81, webrtc.VIEW_BUTTONS: 4}))
        await asyncio.sleep(0.02)


@contextlib.asynccontextmanager
async def _frames_flowing(
    emitter: pimm.SignalEmitter, images: Iterator[np.ndarray] | None = None
) -> AsyncIterator[None]:
    """New frames on ``emitter`` until the block ends, as the view of the service gives them: ``images``, or plain
    frames of two colours."""
    if images is None:
        images = (np.full((120, 160, 3), color, np.uint8) for color in itertools.cycle([40, 200]))
    frames = asyncio.ensure_future(_emit_frames(emitter, images))
    try:
        yield
    finally:
        frames.cancel()


async def _received_frame(track: MediaStreamTrack) -> tuple[av.VideoFrame, int]:
    """The next frame of ``track`` and its RTP time from the first frame."""
    frame = await asyncio.wait_for(track.recv(), 10)
    assert isinstance(frame, av.VideoFrame) and frame.pts is not None
    return frame, frame.pts


async def _open(channel: RTCDataChannel) -> None:
    deadline = time.monotonic() + 10
    while channel.readyState != 'open':
        assert time.monotonic() < deadline, 'the data channel never opened'
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_a_webrtc_peer_of_the_page_receives_the_frames_of_the_headset_video_as_a_video_track(world):
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    emitter, receiver = world.local_pipe()
    served.frame._bind(receiver)
    with _served_webxr(webxr=served) as base:
        async with _page_peer(base) as (track, _timing, _controllers), _frames_flowing(emitter):
            received = [(await _received_frame(track))[0] for _ in range(5)]
    images = [frame.to_ndarray(format='rgb24') for frame in received]
    assert {image.shape for image in images} == {(120, 160, 3)}
    assert {round(float(image.mean()) / 160) for image in images} <= {0, 1}, 'each frame is one of the emitted frames'


# A path with the minimum MTU of IPv6, as a VPN tunnel has, carries a UDP datagram whole up to this size: the MTU less
# the IPv6 and UDP headers. A relay can drop the fragments of a larger datagram.
_TUNNEL_DATAGRAM_MAX = 1280 - 40 - 8


@pytest.fixture
def datagram_sizes(monkeypatch) -> list[int]:
    """The size of each UDP datagram that a peer connection in the test receives."""
    sizes: list[int] = []
    receive = aioice.ice.StunProtocol.datagram_received

    def recorded(protocol: aioice.ice.StunProtocol, data: bytes | str, addr: tuple) -> None:
        sizes.append(len(data))
        receive(protocol, data, addr)

    monkeypatch.setattr(aioice.ice.StunProtocol, 'datagram_received', recorded)
    return sizes


@pytest.mark.asyncio
async def test_each_datagram_of_the_headset_video_fits_a_tunnel_with_the_minimum_mtu_of_ipv6(world, datagram_sizes):
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    emitter, receiver = world.local_pipe()
    served.frame._bind(receiver)
    rng = np.random.default_rng(0)
    # Noise gives large frames, which the peer cuts into the largest packets that it sends
    images = (rng.integers(0, 256, (480, 640, 3), np.uint8) for _ in itertools.count())
    with _served_webxr(webxr=served) as base:
        async with _page_peer(base) as (track, _timing, _controllers), _frames_flowing(emitter, images):
            for _ in range(20):
                await _received_frame(track)
    assert max(datagram_sizes) <= _TUNNEL_DATAGRAM_MAX


@pytest.mark.asyncio
@pytest.mark.parametrize('codec', ['video/VP8', 'video/H264'])
async def test_the_timing_channel_identifies_the_frames_on_the_wire_and_answers_a_ping(
    world: pimm.World, monkeypatch: pytest.MonkeyPatch, codec: str
):
    timestamps: list[int] = []
    handle = RTCRtpReceiver._handle_rtp_packet

    async def record(self: RTCRtpReceiver, packet: RtpPacket, arrival_time_ms: int) -> None:
        if packet.marker:
            timestamps.append(packet.timestamp)
        await handle(self, packet, arrival_time_ms)

    monkeypatch.setattr(RTCRtpReceiver, '_handle_rtp_packet', record)
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    emitter, receiver = world.local_pipe()
    served.frame._bind(receiver)
    with _served_webxr(webxr=served) as base:
        async with _page_peer(base, codec=codec) as (track, timing, _controllers):
            messages: asyncio.Queue[str] = asyncio.Queue()
            timing.on('message', messages.put_nowait)
            await _open(timing)
            timing.send(webrtc.Ping(ping=12.5).model_dump_json())
            async with _frames_flowing(emitter):
                rtp_times = [(await _received_frame(track))[1] for _ in range(5)]
                await asyncio.sleep(0.1)
    service_message = TypeAdapter(webrtc.Pong | webrtc.FrameSent)
    parsed = [service_message.validate_json(messages.get_nowait()) for _ in range(messages.qsize())]
    pongs = [message for message in parsed if isinstance(message, webrtc.Pong)]
    assert [pong.pong for pong in pongs] == [12.5] and pongs[0].service_ms > 0
    frames = [message for message in parsed if isinstance(message, webrtc.FrameSent)]
    assert {(message.image, message.button_view) for message in frames} == {(81, 4)}
    assert len(frames) >= len(rtp_times)
    assert [message.rtp for message in frames[: len(rtp_times)]] == timestamps[: len(rtp_times)]
    # The receiver returns video time relative to its first frame. Decoding rounds by at most one tick.
    for sent, received in zip(frames, rtp_times, strict=False):
        assert abs((sent.frame - frames[0].frame) - (received - rtp_times[0])) <= 1


@pytest.mark.asyncio
async def test_the_service_logs_each_report_of_the_page_on_its_timing_channel(world, caplog):
    caplog.set_level(logging.INFO, logger=webrtc.__name__)
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    emitter, receiver = world.local_pipe()
    served.frame._bind(receiver)
    emitter.emit(np.zeros((120, 160, 3), np.uint8))
    report = webrtc.VideoReport(
        seconds=5.0,
        frames=150,
        ages_ms=[30.0, 40.0, 50.0],
        stalls_ms=[300.0],
        packets_lost=2,
        nacks=2,
        plis=0,
        keyframes=75,
        freezes=22,
        freeze_ms=9700.0,
        rtt_ms=4.0,
        path='relay udp',
        codec='video/H264',
    )
    with _served_webxr(webxr=served) as base:
        async with _page_peer(base) as (_track, timing, _controllers):
            await _open(timing)
            timing.send(webrtc.PageReport(report=report).model_dump_json())
            deadline = time.monotonic() + 10
            while not any('Video over WebRTC' in line for line in caplog.messages):
                assert time.monotonic() < deadline, 'the service never logged the report'
                await asyncio.sleep(0.01)
    assert (
        'Video over WebRTC: 150 frames in 5.0 s, age 40/49/50 ms (median/95th/max), 1 stalls (300 ms); since '
        'the connect 2 packets lost, 2 NACK, 0 PLI, 75 keyframes, 22 freezes (9700 ms); RTT 4 ms; path relay udp; '
        'video/H264'
    ) in caplog.messages


def _encoded(encoder: H264Encoder, bitrates: list[int]) -> None:
    """Encode one frame at the start bitrate, then one frame at each target bitrate of ``bitrates``."""
    for index, bitrate in enumerate([None, *bitrates]):
        if bitrate is not None:
            encoder.target_bitrate = bitrate
        frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), np.uint8), format='rgb24')
        frame.pts = index * 3000
        frame.time_base = VIDEO_TIME_BASE
        encoder.encode(frame)


def _starts(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [line for line in caplog.messages if 'video encoder starts' in line]


@pytest.fixture
def h264_encoder(caplog) -> H264Encoder:
    caplog.set_level(logging.INFO, logger=webrtc.__name__)
    return webrtc.SteadyH264Encoder(webrtc.H264Settings())


def test_a_sender_out_of_a_video_peer_gets_no_h264_encoder():
    h264 = RTCRtpCodecParameters(mimeType='video/H264', clockRate=90000, payloadType=102)
    with pytest.raises(RuntimeError, match='needs the H264 settings of its VideoPeer'):
        rtcrtpsender.get_encoder(h264)  # pyright: ignore[reportPrivateImportUsage]


def test_the_h264_encoder_starts_at_2000_kbps(h264_encoder, caplog):
    _encoded(h264_encoder, [])
    assert _starts(caplog) == ['The video encoder starts with a keyframe at 2000 kbps']


def test_the_h264_encoder_keeps_its_codec_until_the_target_bitrate_moves_by_half_of_the_codec_bitrate(
    h264_encoder, caplog
):
    _encoded(h264_encoder, [1_100_000, 2_900_000, 3_000_000, 1_600_000, 1_500_000])
    assert _starts(caplog) == [
        'The video encoder starts with a keyframe at 2000 kbps',
        'The video encoder starts with a keyframe at 3000 kbps',
        'The video encoder starts with a keyframe at 1500 kbps',
    ]


def test_the_h264_encoder_holds_the_target_bitrate_at_1000_kbps_or_more(h264_encoder, caplog):
    _encoded(h264_encoder, [500_000, 300_000])
    assert _starts(caplog) == [
        'The video encoder starts with a keyframe at 2000 kbps',
        'The video encoder starts with a keyframe at 1000 kbps',
    ]


def _moving_noise(height: int, width: int) -> Iterator[np.ndarray]:
    """One noise image that moves 8 px to the right on each image. Each frame shows the same scene, so x264 makes no
    keyframe for a scene cut."""
    image = np.random.default_rng(0).integers(0, 256, (height, width, 3), np.uint8)
    for index in itertools.count():
        yield np.roll(image, 8 * index, axis=1)


def _noise_frames(height: int, width: int) -> Iterator[av.VideoFrame]:
    """The images of ``_moving_noise`` as frames at 30 fps."""
    for index, image in enumerate(_moving_noise(height, width)):
        frame = av.VideoFrame.from_ndarray(image, format='rgb24')
        frame.pts = index * VIDEO_TIME_BASE.denominator // 30
        frame.time_base = VIDEO_TIME_BASE
        yield frame


def _frame_sizes_kb(settings: webrtc.H264Settings, keyframe_at: int) -> list[float]:
    """The size of each of 30 frames of moving noise that a new encoder of ``settings`` gives, with a forced keyframe
    at the frame ``keyframe_at``."""
    encoder = webrtc.SteadyH264Encoder(settings)
    frames = enumerate(itertools.islice(_noise_frames(240, 320), 30))
    return [sum(map(len, encoder.encode(frame, index == keyframe_at)[0])) / 1000 for index, frame in frames]


def test_the_vbv_of_the_h264_encoder_caps_each_frame_and_a_forced_keyframe_at_its_buffer():
    bitrate = webrtc.VideoBitrate(1_000_000, 1_000_000, 1_000_000)
    uncapped = _frame_sizes_kb(webrtc.H264Settings(bitrate), keyframe_at=20)
    capped = _frame_sizes_kb(webrtc.H264Settings(bitrate, vbv_frames=2.0), keyframe_at=20)
    buffer_kb = 1_000 * 2 / 30 / 8
    assert min(uncapped[0], uncapped[20]) > 2 * buffer_kb
    assert max(capped) <= buffer_kb


def _x264_options(payloads: list[bytes]) -> str:
    """The options that x264 writes in the SEI of a keyframe."""
    found = re.search(rb'options: ([ -~]+)', b''.join(payloads))
    assert found is not None, 'the frame has no x264 options'
    return found.group(1).decode()


def test_each_new_codec_of_the_h264_encoder_has_the_preset_and_a_vbv_at_its_own_bitrate():
    settings = webrtc.H264Settings(webrtc.VideoBitrate(), 'veryfast', vbv_frames=2.0)
    encoder = webrtc.SteadyH264Encoder(settings)
    frames = _noise_frames(48, 64)
    first = _x264_options(encoder.encode(next(frames))[0])
    encoder.target_bitrate = 1_000_000
    second = _x264_options(encoder.encode(next(frames))[0])
    # `veryfast` sets the subpixel refinement `subme` to 2, and the default preset `medium` sets it to 7
    assert 'subme=2' in first.split() and 'subme=2' in second.split()
    assert {'vbv_maxrate=2000', 'vbv_bufsize=133'} <= set(first.split())
    assert {'vbv_maxrate=1000', 'vbv_bufsize=67'} <= set(second.split())


@pytest.mark.asyncio
async def test_the_h264_video_of_the_page_starts_at_the_configured_bitrate(world, caplog):
    caplog.set_level(logging.INFO, logger=webrtc.__name__)
    served = WebXR(port=0, use_https=False, pairing_key=_KEY, video_start_bitrate=1_500_000)
    emitter, receiver = world.local_pipe()
    served.frame._bind(receiver)
    with _served_webxr(webxr=served) as base:
        async with _page_peer(base, codec='video/H264') as (track, _t, _c), _frames_flowing(emitter):
            await _received_frame(track)
    assert _starts(caplog)[0] == 'The video encoder starts with a keyframe at 1500 kbps'


@contextlib.asynccontextmanager
async def _h264_page_of_peer(
    frames: pimm.SignalReceiver, h264: webrtc.H264Settings
) -> AsyncIterator[tuple[RTCPeerConnection, MediaStreamTrack]]:
    """A page connection that receives the H264 video of a ``VideoPeer`` of ``frames``: the connection and its track."""

    def next_frame(last_time: pimm.Time | None) -> pimm.Message | None:
        message = frames.read()
        return None if message is None or message.time == last_time else message

    signals: asyncio.Queue[dict] = asyncio.Queue()
    page = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    transceiver = page.addTransceiver('video', direction='recvonly')
    capabilities = RTCRtpSender.getCapabilities('video').codecs
    transceiver.setCodecPreferences([c for c in capabilities if c.mimeType.lower() == 'video/h264'])
    tracks: asyncio.Queue[MediaStreamTrack] = asyncio.Queue()
    page.on('track', tracks.put_nowait)
    peer = webrtc.VideoPeer(next_frame, signals.put, [], {}, h264)
    try:
        await page.setLocalDescription(await page.createOffer())
        peer.signal(webrtc.Offer(id=1, sdp=page.localDescription.sdp).model_dump())
        # The peer sends the ICE servers first, then the answer
        await asyncio.wait_for(signals.get(), 10)
        answer = webrtc.Answer.model_validate(await asyncio.wait_for(signals.get(), 10))
        await page.setRemoteDescription(RTCSessionDescription(answer.sdp, answer.type))
        yield page, await asyncio.wait_for(tracks.get(), 10)
    finally:
        await peer.close()
        await page.close()


@pytest.mark.asyncio
async def test_the_h264_video_answers_a_picture_loss_of_the_page_with_a_keyframe_within_200_ms(world: pimm.World):
    emitter, receiver = world.local_pipe()
    # One fixed bitrate keeps one codec, so the keyframes are the first frame and the answer to the picture loss
    h264 = webrtc.H264Settings(webrtc.VideoBitrate(start=1_000_000, low=1_000_000, high=1_000_000))
    async with _h264_page_of_peer(receiver, h264) as (page, track), _frames_flowing(emitter, _moving_noise(240, 320)):
        first, *others = [(await _received_frame(track))[0] for _ in range(10)]
        rtp_receiver = page.getReceivers()[0]
        (source,) = rtp_receiver.getSynchronizationSources()
        lost_at = time.monotonic()
        await rtp_receiver._send_rtcp_pli(source.source)
        for _ in range(30):
            if (await _received_frame(track))[0].key_frame:
                break
        else:
            pytest.fail('no keyframe came in the 30 frames after the picture loss')
        answer_sec = time.monotonic() - lost_at
    assert first.key_frame and not any(frame.key_frame for frame in others)
    assert answer_sec < 0.2, f'the keyframe came {answer_sec * 1000:.0f} ms after the picture loss'


@pytest.mark.parametrize(('start', 'low', 'high'), [(900_000, 1_000_000, 3_000_000), (2_000_000, 0, 3_000_000)])
def test_the_service_refuses_video_bitrates_out_of_order(start, low, high):
    with pytest.raises(ValueError, match='0 < low <= start <= high'):
        WebXR(port=0, video_start_bitrate=start, video_min_bitrate=low, video_max_bitrate=high)


_STEREO_BITRATE = 5_000_000


@contextlib.asynccontextmanager
async def _h264_page_packets(base: str) -> AsyncIterator[tuple[RTCRtpReceiver, list[RtpPacket]]]:
    """A page on ``/ws`` of ``base`` that receives the headset video in H264 with retransmissions (RTX), and the RTP
    packets that its receiver gets, in their order of arrival."""
    async with _page_socket(base) as page:
        servers = await _first_signal(page)
        connection = RTCPeerConnection(RTCConfiguration(iceServers=[RTCIceServer(**s) for s in servers['iceServers']]))
        transceiver = connection.addTransceiver('video', direction='recvonly')
        h264 = [c for c in RTCRtpSender.getCapabilities('video').codecs if c.mimeType.lower() == 'video/h264'][:1]
        rtx = [c for c in RTCRtpSender.getCapabilities('video').codecs if c.mimeType.lower() == 'video/rtx'][:1]
        transceiver.setCodecPreferences(h264 + rtx)
        receiver, packets = transceiver.receiver, []
        handle = receiver._handle_rtp_packet

        async def record(packet: RtpPacket, arrival_time_ms: int) -> None:
            packets.append(packet)
            await handle(packet, arrival_time_ms)

        receiver._handle_rtp_packet = record
        try:
            await connection.setLocalDescription(await connection.createOffer())
            offer = webrtc.Offer(id=1, sdp=connection.localDescription.sdp)
            await page.send(json.dumps({webxr.SIGNAL_FIELD: offer.model_dump()}))
            reply = json.loads(await asyncio.wait_for(page.recv(), 10))
            answer = webrtc.Answer.model_validate(reply[webxr.SIGNAL_FIELD])
            await connection.setRemoteDescription(RTCSessionDescription(answer.sdp, 'answer'))
            yield receiver, packets
        finally:
            await connection.close()


def _sent_again(packets: list[RtpPacket], media: RtpPacket) -> bool:
    """``packets`` hold a retransmission of ``media``: an RTX packet that carries its sequence number, or a copy."""
    resent = [p for p in packets if p.ssrc != media.ssrc and p.payload[:2] == media.sequence_number.to_bytes(2, 'big')]
    copies = [p for p in packets if p.ssrc == media.ssrc and p.sequence_number == media.sequence_number]
    return bool(resent) or len(copies) > 1


@pytest.mark.asyncio
async def test_the_video_resends_a_packet_that_the_page_lost_500_ms_ago_at_the_stereo_bitrate(world: pimm.World):
    served = WebXR(
        port=0,
        use_https=False,
        pairing_key=_KEY,
        video_start_bitrate=_STEREO_BITRATE,
        video_min_bitrate=_STEREO_BITRATE,
        video_max_bitrate=_STEREO_BITRATE,
    )
    emitter, receiver = world.local_pipe()
    served.frame._bind(receiver)
    rng = np.random.default_rng(0)
    noise = (rng.integers(0, 256, (480, 640, 3), np.uint8) for _ in itertools.count())
    # The packets of 500 ms of video at the stereo bitrate, with the largest RTP payload.
    age = _STEREO_BITRATE // 2 // 8 // webrtc._RTP_PAYLOAD_MAX
    with _served_webxr(webxr=served) as base:
        async with _h264_page_packets(base) as (page, packets), _frames_flowing(emitter, noise):
            deadline = time.monotonic() + 20
            while len(packets) < 2 * age:
                assert time.monotonic() < deadline, f'the page got {len(packets)} packets, not {2 * age}'
                await asyncio.sleep(0.05)
            media = [p for p in packets if p.ssrc == packets[0].ssrc]
            lost = media[-age]
            await page._send_rtcp_nack(lost.ssrc, [lost.sequence_number])
            deadline = time.monotonic() + 2
            while not _sent_again(packets, lost):
                assert time.monotonic() < deadline, f'the video did not resend the packet {age} packets back'
                await asyncio.sleep(0.02)


def test_the_stereo_headset_preset_holds_its_video_at_the_stereo_bitrate():
    served = cfg_webxr.oculus_stereo.override(port=0, use_https=False, pairing_key=_KEY).instantiate()
    assert served.video_h264.bitrate == webrtc.VideoBitrate(_STEREO_BITRATE, _STEREO_BITRATE, _STEREO_BITRATE)


def test_the_service_refuses_a_video_preset_that_libx264_does_not_have():
    with pytest.raises(ValueError, match="libx264 has no preset 'quick'"):
        WebXR(port=0, video_preset='quick')


@pytest.mark.parametrize('frames', [0.0, -1.0, float('inf'), float('nan')])
def test_the_service_refuses_a_vbv_buffer_that_is_not_finite_and_positive(frames: float):
    with pytest.raises(ValueError, match='vbv_frames must be finite and positive'):
        WebXR(port=0, video_vbv_frames=frames)


async def _emitted(recorder: RecordingEmitter, count: int) -> None:
    deadline = time.monotonic() + 10
    while len(recorder.emitted) < count:
        assert time.monotonic() < deadline, f'the stream emitted {len(recorder.emitted)} samples, not {count}'
        await asyncio.sleep(0.01)


async def _viewer_message(page: ClientConnection) -> bool:
    """Whether ``page`` is a viewer, from the next message of the service that says so."""
    while True:
        message = json.loads(await asyncio.wait_for(page.recv(), 10))
        if webxr.VIEWER_FIELD in message:
            return message[webxr.VIEWER_FIELD]


@pytest.mark.asyncio
async def test_a_second_headset_page_gets_the_video_and_controls_only_after_the_page_in_control_disconnects(
    world: pimm.World,
):
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    emitter, receiver = world.local_pipe()
    served.frame._bind(receiver)
    positions, buttons = RecordingEmitter(), RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(buttons, clock=world.clock)
    with _served_webxr(webxr=served) as base:
        async with _page_socket(base) as second, _peer_of_page(second) as (track, _timing, channel):
            await _open(channel)
            async with _page_socket(base) as first:
                await first.send(_sample(1.0, 10.0))
                await _emitted(positions, 1)
                channel.send(_sample(-1.0, 10.0))
                await second.send(_sample(-2.0, 20.0))
                assert await _viewer_message(second)
                async with _frames_flowing(emitter):
                    await _received_frame(track)
                await first.send(_sample(2.0, 20.0))
                await _emitted(positions, 2)
            await _emitted(positions, 3)
            assert not await _viewer_message(second)
            channel.send(_sample(3.0, 30.0))
            await _emitted(positions, 4)
    assert _xs(positions) == [1.0, 2.0, None, 3.0, None]
    assert positions.emitted[2][1] == buttons.emitted[2][1] == {webxr.LEFT: None, webxr.RIGHT: None}
    first_buttons, second_buttons = buttons.emitted[1][1][webxr.RIGHT], buttons.emitted[3][1][webxr.RIGHT]
    assert (first_buttons.holder, first_buttons.losses) == (1, 0)
    assert (second_buttons.holder, second_buttons.losses) == (2, 1)


@pytest.mark.asyncio
async def test_the_controller_channel_emits_each_message_newer_than_the_ones_before_it_and_logs_a_bad_one(
    world, caplog
):
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    positions = RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    with _served_webxr(webxr=served) as base:
        async with _page_peer(base) as (_track, _timing, controllers):
            await _open(controllers)
            # The channel is unordered, so the message of 20 ms can come after the message of 30 ms
            for x, sent_ms in [(1.0, 10.0), (3.0, 30.0), (2.0, 20.0)]:
                controllers.send(_sample(x, sent_ms))
            controllers.send('not a controller message')
            controllers.send(_sample(4.0, 40.0))
            await _emitted(positions, 3)
    assert _xs(positions) == [1.0, 3.0, 4.0, None]
    assert 'The WebXR server cannot use a controller message of the page' in caplog.text


@pytest.mark.asyncio
async def test_the_controller_channel_answers_each_message_with_the_buzz_counts_of_each_hand(world):
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    served.controller_positions._bind(RecordingEmitter(), clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    buzz = ManualCommandReceiver[dict[str, int]]()
    served.buzz._bind(buzz)
    buzz.push({webxr.LEFT: 3, webxr.RIGHT: 1})
    with _served_webxr(webxr=served) as base:
        async with _page_peer(base) as (_track, _timing, controllers):
            replies: asyncio.Queue[str] = asyncio.Queue()
            controllers.on('message', replies.put_nowait)
            await _open(controllers)
            controllers.send(_sample(1.0, 10.0))
            first = json.loads(await asyncio.wait_for(replies.get(), 10))
            buzz.push({webxr.LEFT: 4, webxr.RIGHT: 1})
            controllers.send(_sample(1.0, 20.0))
            second = json.loads(await asyncio.wait_for(replies.get(), 10))
    assert [first, second] == [
        {webxr.BUZZ_COUNTS_FIELD: {webxr.LEFT: 3, webxr.RIGHT: 1}},
        {webxr.BUZZ_COUNTS_FIELD: {webxr.LEFT: 4, webxr.RIGHT: 1}},
    ]


@pytest.mark.asyncio
async def test_a_page_whose_socket_closed_has_no_control_while_its_channel_is_still_open(
    world: pimm.World, monkeypatch: pytest.MonkeyPatch
):
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    positions = RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    buzz = ManualCommandReceiver[dict[str, int]]()
    served.buzz._bind(buzz)
    buzz.push({webxr.LEFT: 0, webxr.RIGHT: 0})
    finish, stop = threading.Event(), RTCRtpSender.stop

    async def stop_late(sender: RTCRtpSender) -> None:
        while not finish.is_set():
            await asyncio.sleep(0.01)
        await stop(sender)

    monkeypatch.setattr(RTCRtpSender, 'stop', stop_late)
    try:
        with _served_webxr(webxr=served) as base:
            async with _page_socket(base) as page, _peer_of_page(page) as (_track, _timing, controllers):
                replies: asyncio.Queue[str] = asyncio.Queue()
                controllers.on('message', replies.put_nowait)
                try:
                    await _open(controllers)
                    controllers.send(_sample(1.0, 10.0))
                    await asyncio.wait_for(replies.get(), 10)
                    await page.close()
                    await _emitted(positions, 2)
                    controllers.send(_sample(2.0, 20.0))
                    # The reply shows that the service got the message
                    await asyncio.wait_for(replies.get(), 10)
                finally:
                    # The peer of the page waits for this too, so set it before the peer closes
                    finish.set()
    finally:
        finish.set()
    assert _xs(positions) == [1.0, None]


@pytest.mark.asyncio
async def test_the_service_logs_once_when_the_controller_channel_of_a_connection_opens_and_once_when_it_closes(
    world: pimm.World, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.INFO, logger=webrtc.__name__)
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    served.controller_positions._bind(RecordingEmitter(), clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    opened = f'The data channel {webxr.CONTROLLER_CHANNEL!r} of the video connection 1 of the page is open'
    closed = f'The data channel {webxr.CONTROLLER_CHANNEL!r} of the video connection 1 of the page is closed'
    with _served_webxr(webxr=served) as base:
        async with _page_peer(base) as (_track, _timing, controllers):
            await _open(controllers)
            deadline = time.monotonic() + 10
            while opened not in caplog.messages:
                assert time.monotonic() < deadline, 'the service never logged the open of the channel'
                await asyncio.sleep(0.01)
        await _service_closed_the_video_connection(caplog)
        deadline = time.monotonic() + 10
        while closed not in caplog.messages:
            assert time.monotonic() < deadline, 'the service never logged the close of the channel'
            await asyncio.sleep(0.01)
    assert (caplog.messages.count(opened), caplog.messages.count(closed)) == (1, 1)


@pytest.mark.asyncio
async def test_the_controller_stream_emits_no_message_of_the_socket_or_the_channel_older_than_one_of_the_other(
    world: pimm.World,
):
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    positions = RecordingEmitter()
    served.controller_positions._bind(positions, clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    with _served_webxr(webxr=served) as base:
        async with _page_socket(base) as page, _peer_of_page(page) as (_track, _timing, controllers):
            await _open(controllers)
            await page.send(_sample(1.0, 10.0))
            await _emitted(positions, 1)
            controllers.send(_sample(3.0, 30.0))
            await _emitted(positions, 2)
            # The socket keeps the order of its messages, so the message of 40 ms comes after the message of 20 ms
            for x, sent_ms in [(2.0, 20.0), (4.0, 40.0)]:
                await page.send(_sample(x, sent_ms))
            await _emitted(positions, 3)
            for x, sent_ms in [(3.5, 35.0), (5.0, 50.0)]:
                controllers.send(_sample(x, sent_ms))
            await _emitted(positions, 4)
    assert _xs(positions) == [1.0, 3.0, 4.0, 5.0, None]


@pytest.mark.asyncio
async def test_the_socket_gives_a_buzz_that_a_reply_on_the_controller_channel_gave_as_the_reply_can_be_lost(
    world: pimm.World,
):
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    served.controller_positions._bind(RecordingEmitter(), clock=world.clock)
    served.buttons._bind(RecordingEmitter(), clock=world.clock)
    buzz = ManualCommandReceiver[dict[str, int]]()
    served.buzz._bind(buzz)
    buzz.push({webxr.LEFT: 3, webxr.RIGHT: 1})
    with _served_webxr(webxr=served) as base:
        async with _page_socket(base) as page, _peer_of_page(page) as (_track, _timing, controllers):
            replies: asyncio.Queue[str] = asyncio.Queue()
            controllers.on('message', replies.put_nowait)
            await _open(controllers)
            buzz.push({webxr.LEFT: 4, webxr.RIGHT: 1})
            controllers.send(_sample(1.0, 10.0))
            reply = json.loads(await asyncio.wait_for(replies.get(), 10))
            await page.send(_sample(1.0, 20.0))
            socket_reply = json.loads(await asyncio.wait_for(page.recv(), 10))
    assert reply == {webxr.BUZZ_COUNTS_FIELD: {webxr.LEFT: 4, webxr.RIGHT: 1}}
    assert socket_reply == {webxr.BUZZ_FIELD: [webxr.LEFT]}


@pytest.mark.asyncio
async def test_a_bad_setup_message_logs_an_error_and_the_next_offer_still_gets_the_video(world, caplog):
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    emitter, receiver = world.local_pipe()
    served.frame._bind(receiver)
    with _served_webxr(webxr=served) as base:
        async with _page_socket(base) as page:
            await page.send(json.dumps({webxr.SIGNAL_FIELD: webrtc.Offer(id=1, sdp='not an offer').model_dump()}))
            deadline = time.monotonic() + 10
            while not any(record.levelno == logging.ERROR for record in caplog.records):
                assert time.monotonic() < deadline, 'the service never logged the bad offer'
                await asyncio.sleep(0.01)
        async with _page_peer(base, offer_id=2) as (track, _timing, _controllers), _frames_flowing(emitter):
            frame, _ = await _received_frame(track)
    assert frame.width == 160
    assert 'The video peer cannot use a setup message of the page' in caplog.text


@pytest.mark.asyncio
async def test_a_video_peer_closes_its_connection_when_the_page_is_gone_before_the_answer(caplog):
    caplog.set_level(logging.INFO, logger=webrtc.__name__)
    page = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    page.addTransceiver('video', direction='recvonly')
    await page.setLocalDescription(await page.createOffer())
    answer_tried = asyncio.Event()

    async def send_to_closed_page(message: dict) -> None:
        if message['type'] == 'answer':
            answer_tried.set()
            raise ConnectionError('the page is gone')

    peer = webrtc.VideoPeer(lambda _time: None, send_to_closed_page, [], {}, webrtc.H264Settings())
    try:
        peer.signal(webrtc.Offer(id=1, sdp=page.localDescription.sdp).model_dump())
        await asyncio.wait_for(answer_tried.wait(), 10)
        await asyncio.sleep(0.05)
        with pytest.raises(ConnectionError, match='the page is gone'):
            await peer.close()
    finally:
        await page.close()
    assert 'The video connection 1 of the page is closed' in caplog.messages


async def _service_closed_the_video_connection(caplog: pytest.LogCaptureFixture) -> None:
    """Wait until the service closed the video connection 1. The level of ``caplog`` must show the INFO lines of
    ``webrtc``."""
    deadline = time.monotonic() + 10
    while 'The video connection 1 of the page is closed' not in caplog.messages:
        assert time.monotonic() < deadline, 'the service never closed the video connection'
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_the_video_connection_closes_with_the_socket_of_the_page(world, caplog):
    caplog.set_level(logging.INFO, logger=webrtc.__name__)
    served = WebXR(port=0, use_https=False, pairing_key=_KEY)
    emitter, receiver = world.local_pipe()
    served.frame._bind(receiver)
    with _served_webxr(webxr=served) as base:
        async with _page_peer(base) as (track, _timing, _controllers), _frames_flowing(emitter):
            await _received_frame(track)
        await _service_closed_the_video_connection(caplog)


def _ice_servers_file(directory: Path, servers: object) -> Path:
    """A file of ``servers`` in ``directory`` that only this user can read."""
    path = directory / 'ice_servers.json'
    path.write_text(json.dumps(servers))
    path.chmod(0o600)
    return path


async def _first_signal_of_a_page(base: str) -> dict:
    async with _page_socket(base) as page:
        return await _first_signal(page)


@pytest.mark.asyncio
async def test_a_page_on_the_socket_first_gets_no_ice_servers_when_the_service_has_none():
    with _served_webxr() as base:
        assert await _first_signal_of_a_page(base) == {'type': 'ice_servers', 'iceServers': []}


@pytest.mark.asyncio
async def test_a_page_on_the_socket_first_gets_the_ice_servers_of_the_file_with_a_list_of_urls_and_no_empty_fields(
    tmp_path,
):
    stun = {'urls': 'stun:stun.example.org:3478'}
    turn = {'urls': ['turn:turn.example.org:3478?transport=udp'], 'username': 'operator', 'credential': 'placeholder'}
    path = _ice_servers_file(tmp_path, [stun, turn])
    served = WebXR(port=0, use_https=False, pairing_key=_KEY, ice_servers_file=str(path))
    with _served_webxr(webxr=served) as base:
        signal = await _first_signal_of_a_page(base)
    assert signal == {'type': 'ice_servers', 'iceServers': [{'urls': ['stun:stun.example.org:3478']}, turn]}


def test_a_server_refuses_an_ice_servers_file_that_all_users_can_read(tmp_path):
    path = _ice_servers_file(tmp_path, [{'urls': ['stun:stun.example.org:3478']}])
    path.chmod(0o644)
    served = WebXR(port=0, use_https=False, pairing_key=_KEY, ice_servers_file=str(path))
    with pytest.raises(PermissionError, match='all users can read it'), _served_webxr(webxr=served):
        pass


@pytest.mark.parametrize(
    'servers',
    [
        {'urls': ['turn:turn.example.org:3478'], 'username': 'operator', 'credential': 'placeholder'},
        [{'urls': ['turn:turn.example.org:3478'], 'username': 'operator', 'credential': 31337}],
        [{'urls': ['turn:turn.example.org:3478'], 'username': 'operator', 'secret': 'placeholder'}],
    ],
    ids=['not_a_list', 'credential_not_text', 'unknown_field'],
)
def test_a_server_refuses_an_ice_servers_file_that_is_not_a_list_of_ice_servers_and_shows_none_of_its_values(
    tmp_path, servers
):
    path = _ice_servers_file(tmp_path, servers)
    served = WebXR(port=0, use_https=False, pairing_key=_KEY, ice_servers_file=str(path))
    with pytest.raises(ValueError, match='is not a JSON list of ICE servers') as error, _served_webxr(webxr=served):
        pass
    assert str(path) in str(error.value)
    assert not {'operator', 'placeholder', '31337'} & set(re.findall(r'\w+', str(error.value)))


class _TurnRelay(asyncio.DatagramProtocol):
    """The relayed address of one allocation of ``_TurnServer``. It gives the data of each peer with a channel to the
    client of the allocation."""

    def __init__(self, server: '_TurnServer', client: tuple[str, int]) -> None:
        self.server = server
        self.client = client
        self.peers: dict[int, tuple[str, int]] = {}
        self.transport: asyncio.DatagramTransport

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = cast(asyncio.DatagramTransport, transport)

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        channel = next((number for number, peer in self.peers.items() if peer == addr), None)
        if channel is not None:
            self.server.transport.sendto(struct.pack('!HH', channel, len(data)) + data, self.client)
            self.server.relayed_bytes += len(data)


class _TurnServer(asyncio.DatagramProtocol):
    """A TURN server on UDP with one user, as far as the TURN client of aioice uses one: allocate, refresh, and the data
    on channels. It counts the bytes that it relays."""

    REALM, NONCE = 'test', b'nonce'

    def __init__(self, username: str, key: str) -> None:
        self._username = username
        self._key = aioice.turn.make_integrity_key(username, self.REALM, key)
        self._relays: dict[tuple[str, int], _TurnRelay] = {}
        self.relayed_bytes = 0
        self.transport: asyncio.DatagramTransport

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = cast(asyncio.DatagramTransport, transport)

    def close(self) -> None:
        for relay in self._relays.values():
            relay.transport.close()
        self.transport.close()

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        if aioice.turn.is_channel_data(data):
            channel, length = struct.unpack('!HH', data[:4])
            relay = self._relays[addr]
            relay.transport.sendto(data[4 : 4 + length], relay.peers[channel])
            self.relayed_bytes += length
            return
        request = aioice.stun.parse_message(data)
        if request.attributes.get('USERNAME') != self._username or not self._signed(data):
            refusal = {'ERROR-CODE': (401, 'Unauthorized'), 'REALM': self.REALM, 'NONCE': self.NONCE}
            self._reply(request, addr, aioice.stun.Class.ERROR, refusal)
        elif request.message_method == aioice.stun.Method.ALLOCATE:
            asyncio.ensure_future(self._allocate(request, addr))
        elif request.message_method == aioice.stun.Method.CHANNEL_BIND:
            peer = request.attributes['XOR-PEER-ADDRESS']
            self._relays[addr].peers[request.attributes['CHANNEL-NUMBER']] = peer
            self._reply(request, addr, aioice.stun.Class.RESPONSE, {})
        else:
            self._reply(request, addr, aioice.stun.Class.RESPONSE, {'LIFETIME': request.attributes['LIFETIME']})

    def _signed(self, data: bytes) -> bool:
        try:
            return 'MESSAGE-INTEGRITY' in aioice.stun.parse_message(data, integrity_key=self._key).attributes
        except ValueError:
            return False

    async def _allocate(self, request: aioice.stun.Message, client: tuple[str, int]) -> None:
        loop = asyncio.get_running_loop()
        transport, relay = await loop.create_datagram_endpoint(
            lambda: _TurnRelay(self, client), local_addr=('127.0.0.1', 0)
        )
        self._relays[client] = relay
        relayed = transport.get_extra_info('sockname')
        attributes = {'XOR-RELAYED-ADDRESS': relayed, 'XOR-MAPPED-ADDRESS': client, 'LIFETIME': 600}
        self._reply(request, client, aioice.stun.Class.RESPONSE, attributes)

    def _reply(
        self, request: aioice.stun.Message, client: tuple[str, int], message_class: aioice.stun.Class, attributes: dict
    ) -> None:
        response = aioice.stun.Message(request.message_method, message_class, request.transaction_id)
        response.attributes.update(attributes)
        self.transport.sendto(bytes(response), client)


@contextlib.asynccontextmanager
async def _turn_server(username: str, key: str) -> AsyncIterator[tuple[_TurnServer, int]]:
    """A ``_TurnServer`` on a free port of the loopback, and its port."""
    loop = asyncio.get_running_loop()
    transport, server = await loop.create_datagram_endpoint(
        lambda: _TurnServer(username, key), local_addr=('127.0.0.1', 0)
    )
    try:
        yield server, transport.get_extra_info('sockname')[1]
    finally:
        server.close()


@pytest.fixture
def relay_only(monkeypatch):
    """Each peer connection of the test gathers only relay candidates, as a browser does with the ICE transport policy
    ``relay``."""
    relayed = functools.partial(aioice.Connection, transport_policy=aioice.TransportPolicy.RELAY)
    monkeypatch.setattr(aiortc.rtcicetransport, 'Connection', relayed)


@pytest.mark.asyncio
async def test_the_headset_video_and_the_controller_messages_go_through_the_turn_server_of_the_ice_servers_file(
    world, tmp_path, relay_only, caplog
):
    caplog.set_level(logging.INFO, logger=webrtc.__name__)
    emitter, receiver = world.local_pipe()
    positions = RecordingEmitter()
    async with _turn_server('operator', 'placeholder') as (turn, port):
        server = {'urls': [f'turn:127.0.0.1:{port}?transport=udp'], 'username': 'operator', 'credential': 'placeholder'}
        served = WebXR(
            port=0, use_https=False, pairing_key=_KEY, ice_servers_file=str(_ice_servers_file(tmp_path, [server]))
        )
        served.frame._bind(receiver)
        served.controller_positions._bind(positions, clock=world.clock)
        served.buttons._bind(RecordingEmitter(), clock=world.clock)
        with _served_webxr(webxr=served) as base:
            async with _page_peer(base) as (track, _timing, controllers), _frames_flowing(emitter):
                frames = [(await _received_frame(track))[0] for _ in range(5)]
                await _open(controllers)
                controllers.send(_sample(1.0))
                await _emitted(positions, 1)
            # The service deletes its TURN allocation as it closes the connection, and the TURN server answers on the
            # loop of this test. The stop of the server blocks that loop.
            await _service_closed_the_video_connection(caplog)
    assert {frame.width for frame in frames} == {160}
    assert turn.relayed_bytes > 0
