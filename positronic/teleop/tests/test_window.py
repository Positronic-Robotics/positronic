import io
import json
import re
import shutil
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import ANY
from urllib.parse import urlencode

import httpx
import numpy as np
import PIL.Image
import pytest
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient
from positronic_model_server.serialization import encode_jpeg
from positronic_model_server.websocket_wire import ServedUnixSocket
from pydantic import TypeAdapter
from starlette.status import WS_1008_POLICY_VIOLATION

from positronic import geom, keys
from positronic.drivers.webxr import RIGHT, ControllerButtons, Frontend
from positronic.policy.base import PolicyEnd
from positronic.policy.control import CONTROL_WAITING_HELP
from positronic.policy.help import Help, HelpKind, WaitingHelp
from positronic.policy.keys import ANSWER, END
from positronic.teleop import protocol
from positronic.teleop.controls import Control, ControlSample
from positronic.teleop.protocol import session_query
from positronic.teleop.service import Button, ControlMap, Event, Phase, TeleopService
from positronic.teleop.stereo import STEREO_PATH, StereoSwitch
from positronic.teleop.tests.conftest import TeleopConnection
from positronic.teleop.window import STATIC_DIR, Window, WindowStatus, window_app
from positronic.tests.testing_inference import free_port


@pytest.fixture
def service(socket_path):
    with TeleopService(ServedUnixSocket(socket_path), ready_limit=5.0, silence_limit=0.1, hold_sec=0.2) as served:
        yield served


@pytest.fixture
def window(service):
    return TestClient(window_app(service), base_url='http://127.0.0.1:5006')


FRAME_REQUEST = {
    protocol.TASK: 'pick up the cube',
    protocol.EE_POSE: geom.Transform3D().as_vector(geom.Rotation.Representation.QUAT),
    protocol.GRIP: [0.0],
}


def _waiting_connection(service, socket_path, connect, query: str = ''):
    """A session that waits for Ready."""
    connection = connect(socket_path, query)
    while service.phase is not Phase.READY_WAIT:
        time.sleep(0.005)
    return connection


@pytest.fixture
def waiting(service, socket_path, connect):
    return _waiting_connection(service, socket_path, connect)


def test_the_window_says_when_no_trial_waits(window):
    assert window.get('/status').json() == {
        'phase': 'idle',
        'button_view': ANY,
        'task': '',
        'control': False,
        'cameras': [],
        'tracked': False,
        'clutch_key': False,
        'clutch_in': None,
        'keys': False,
        'needs_window_prompt': False,
        'lines': ['Waiting for a trial'],
    }


def _b(down: bool, presses: int, view: int | None = None) -> ControllerButtons:
    """The buttons of the right controller with B ``down`` or up, and ``presses`` presses of B."""
    values, counts = [0.0] * (max(Button) + 1), [0] * (max(Button) + 1)
    values[Button.B], counts[Button.B] = float(down), presses
    return ControllerButtons(tuple(values), tuple(counts), press_views=(view,) * len(values))


def test_the_status_says_whether_the_service_gets_controller_data(socket_path):
    service = TeleopService(ServedUnixSocket(socket_path), ready_limit=5.0, silence_limit=60.0, hold_sec=0.2)
    window = TestClient(window_app(service), base_url='http://127.0.0.1:5006')
    assert window.get('/status').json()['tracked'] is False
    service.take_sample({RIGHT: geom.Transform3D()}, {RIGHT: _b(False, 0)})
    assert window.get('/status').json()['tracked'] is True


def _ready_from_the_headset(service, waiting) -> None:
    """Press B on the headset, as only the headset or the phone gives Ready."""
    service.take_sample({}, {RIGHT: _b(False, 0)})
    service.take_sample({}, {RIGHT: _b(True, 1, service.state().button_view)})
    waiting.wait_open()


def test_the_window_offers_no_ready(window, waiting):
    assert window.post('/ready').status_code in (404, 405)
    assert 'id="ready"' not in window.get('/').text
    status = window.get('/status').json()
    assert status['phase'] == 'ready_wait'
    assert status['lines'] == ['Human trial', 'Press B: Ready', 'Press the right stick: Cancel']


def test_cancel_from_the_window_cancels_the_trial(window, waiting):
    view = window.get('/status').json()['button_view']
    assert window.post('/cancel', params={'button_view': view - 1}).status_code == 409
    assert window.post('/cancel', params={'button_view': view}).status_code == 200
    with pytest.raises(RuntimeError, match='cancelled the trial'):
        waiting.wait_open()
    assert window.get('/status').json()['phase'] == 'idle'


def test_cancel_with_no_trial_that_waits_is_refused(window):
    answer = window.post('/cancel', params={'button_view': 0})
    assert answer.status_code == 409
    assert answer.json()['detail'] == 'no trial waits for Ready'


def test_the_clutch_key_with_no_trial_that_leader_arms_drive_is_refused(window: TestClient):
    answer = window.post('/clutch', params={'button_view': 0, 'repeated': False})
    assert answer.status_code == 409
    assert answer.json()['detail'] == 'no trial that leader arms drive runs'


@pytest.fixture
def key_window(service: TeleopService) -> TestClient:
    """The window of a run whose controls come from the keys of the window."""
    return TestClient(window_app(service, keys=True), base_url='http://127.0.0.1:5006')


def _keys(window: TestClient, *down: str, confirm: int = 0, cancel: int = 0, view: int | None = None) -> None:
    """Send the window keys that are ``down`` and the press count of each control."""
    if view is None:
        view = window.get('/status').json()['button_view']
    counts = {'confirm': confirm, 'cancel': cancel}
    answer = window.post(
        '/keys', json={'down': list(down), 'presses': counts, 'press_views': dict.fromkeys(counts, view), 'held_ms': {}}
    )
    assert answer.status_code == 200, answer.text


def test_enter_cannot_answer_a_request_that_the_window_did_not_show(key_window: TestClient, waiting: TeleopConnection):
    _keys(key_window)
    _keys(key_window, 'confirm', confirm=1)
    waiting.wait_open()
    _keys(key_window, confirm=1)
    old = key_window.get('/status').json()['button_view']
    help_request = Help(kind=HelpKind.APPROVE, reason='Continue?')
    request = {**FRAME_REQUEST, CONTROL_WAITING_HELP: WaitingHelp(request=help_request, n=1).model_dump_json()}
    assert ANSWER not in waiting.frame(request)
    status = key_window.get('/status').json()
    assert help_request.reason in status['lines']
    _keys(key_window, 'confirm', confirm=2, view=old)
    _keys(key_window, confirm=2, view=old)
    assert ANSWER not in waiting.frame(request)
    _keys(key_window, 'confirm', confirm=3, view=status['button_view'])
    assert ANSWER in waiting.frame(request)


def test_a_press_of_enter_is_ready_and_a_hold_of_enter_completes_the_trial(
    key_window: TestClient, waiting: TeleopConnection
):
    _keys(key_window)
    _keys(key_window, 'confirm', confirm=1)
    waiting.wait_open()
    _keys(key_window, confirm=1)
    _keys(key_window, 'confirm', confirm=2)
    time.sleep(0.3)
    _keys(key_window, 'confirm', confirm=2)
    assert waiting.frame(FRAME_REQUEST)[END] == PolicyEnd.COMPLETE.value


def test_a_hold_of_escape_gives_up_the_trial(key_window: TestClient, waiting: TeleopConnection):
    _keys(key_window)
    _keys(key_window, 'confirm', confirm=1)
    waiting.wait_open()
    _keys(key_window, confirm=1)
    _keys(key_window, 'cancel', confirm=1, cancel=1)
    time.sleep(0.3)
    _keys(key_window, 'cancel', confirm=1, cancel=1)
    assert waiting.frame(FRAME_REQUEST)[END] == PolicyEnd.GIVE_UP.value


def test_a_press_of_escape_cancels_a_trial_that_waits_for_ready(key_window: TestClient, waiting: TeleopConnection):
    _keys(key_window)
    _keys(key_window, 'cancel', cancel=1)
    with pytest.raises(RuntimeError, match='cancelled the trial'):
        waiting.wait_open()


def test_a_page_that_loads_again_counts_from_zero(key_window: TestClient, waiting: TeleopConnection):
    _keys(key_window, confirm=3)
    _keys(key_window)
    assert key_window.get('/status').json()['phase'] == 'ready_wait'
    _keys(key_window, 'confirm', confirm=1)
    waiting.wait_open()


def test_the_window_takes_no_keys_when_another_device_gives_the_controls(window: TestClient):
    assert window.get('/status').json()['keys'] is False
    assert window.post('/keys', json={'down': [], 'presses': {}}).status_code == 404


@pytest.fixture
def phone_service(socket_path: Path) -> Iterator[TeleopService]:
    with TeleopService(
        ServedUnixSocket(socket_path), ready_limit=5.0, silence_limit=60.0, hold_sec=0.2, frontend=Frontend.PHONE
    ) as served:
        yield served


def test_a_window_with_keys_takes_the_station_prompt_of_a_trial_that_its_keys_do_not_drive(
    phone_service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    """A phone approval in a headset trial needs the station prompt also where the window keys drive the leaders."""
    window = TestClient(window_app(phone_service, keys=True), base_url='http://127.0.0.1:5006')
    waiting = _waiting_connection(phone_service, socket_path, connect)
    _ready_from_the_headset(phone_service, waiting)
    help_request = Help(kind=HelpKind.APPROVE, reason='Continue?')
    waiting.frame({**FRAME_REQUEST, CONTROL_WAITING_HELP: WaitingHelp(request=help_request, n=1).model_dump_json()})
    status = window.get('/status').json()
    assert status['needs_window_prompt'] and status['keys'] is False
    answer = window.post('/status', params={'button_view': status['button_view']})
    assert answer.status_code == 200, answer.text
    assert window.get('/status').json()['needs_window_prompt'] is False


def _window_keys(script: str, data: object) -> list[dict[str, object]]:
    """Run the window keys under Node and return the samples the script reports."""
    setup = """
    const { WindowKeys } = await import(process.argv[1]);
    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const keys = new WindowKeys();
    keys.delivered(keys.sample());
    """
    node = subprocess.run(
        ['node', '--input-type=module', '-e', setup + script, (STATIC_DIR / 'window-keys.js').as_uri()],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(node.stdout)


def _window_key_samples(events: list[list]) -> list[dict]:
    """The `/keys` body of the window page after each of ``events``: a key down as ``['down', key, repeat]``, a key up
    as ``['up', key]``, or a loss of the focus as ``['blur']``."""
    script = """
    const take = {
      down: (key, repeat, view) => keys.press(key, repeat, view),
      up: (key) => keys.release(key),
      blur: () => keys.releaseAll(),
    };
    console.log(JSON.stringify(JSON.parse(input).map(([kind, ...args]) => {
      take[kind](...args);
      const sample = keys.sample();
      keys.delivered(sample);
      return sample;
    })));
    """
    return _window_keys(script, events)


@pytest.mark.skipif(shutil.which('node') is None, reason='node runs the modules of the window page')
def test_the_page_sends_enter_as_confirm_and_escape_as_cancel_and_counts_no_repeat_as_a_press():
    samples = _window_key_samples([
        ['down', 'Enter', False, 3],
        ['down', 'Enter', True, 4],
        ['down', 'a', False, 4],
        ['up', 'Enter'],
        ['down', 'Escape', False, 5],
        ['blur'],
    ])
    held = [sample.pop('held_ms') for sample in samples]
    assert all(set(duration) == {'confirm'} for duration in held[:4])
    assert held[0]['confirm'] <= held[1]['confirm'] <= held[2]['confirm'] <= held[3]['confirm']
    assert held[4] == {**held[3], 'cancel': held[4]['cancel']} and held[5] == {}
    assert [sample.pop('press_views') for sample in samples] == [*[{'confirm': 3}] * 4, {'confirm': 3, 'cancel': 5}, {}]
    assert samples == [
        {'down': ['confirm'], 'presses': {'confirm': 1, 'cancel': 0}},
        {'down': ['confirm'], 'presses': {'confirm': 1, 'cancel': 0}},
        {'down': ['confirm'], 'presses': {'confirm': 1, 'cancel': 0}},
        {'down': [], 'presses': {'confirm': 1, 'cancel': 0}},
        {'down': ['cancel'], 'presses': {'confirm': 1, 'cancel': 1}},
        {'down': [], 'presses': {'confirm': 0, 'cancel': 0}},
    ]


@pytest.mark.skipif(shutil.which('node') is None, reason='node runs the modules of the window page')
@pytest.mark.parametrize(('end', 'expected'), [(['blur'], []), (['up', 'Enter'], [Event.HAND_BACK])])
def test_only_a_physical_release_of_enter_hands_back_to_the_model(end: list[str], expected: list[Event]):
    keys = _window_key_samples([['up', 'Enter'], ['down', 'Enter', False], end])
    controls = ControlMap(1)
    events = []
    for i, sample in enumerate(keys):
        state = TypeAdapter(ControlSample).validate_python(sample)
        events.extend(controls.events(state, i * 100_000_000, hand_back=True))
    assert events == expected


@pytest.mark.skipif(shutil.which('node') is None, reason='node runs the modules of the window page')
def test_an_enter_after_refocus_answers_once_even_when_the_previous_request_still_waits(
    key_window: TestClient, waiting: TeleopConnection
):
    ready = key_window.get('/status').json()['button_view']
    _keys(key_window)
    _keys(key_window, 'confirm', confirm=1, view=ready)
    waiting.wait_open()
    _keys(key_window, confirm=1, view=ready)
    request = Help(kind=HelpKind.APPROVE, reason='Continue?')
    frame = {**FRAME_REQUEST, CONTROL_WAITING_HELP: WaitingHelp(request=request, n=1).model_dump_json()}
    assert ANSWER not in waiting.frame(frame)
    view = key_window.get('/status').json()['button_view']
    script = """
    const [ready, view] = JSON.parse(input);
    keys.press('Enter', false, ready);
    keys.delivered(keys.sample());
    keys.release('Enter');
    const delayed = keys.sample();
    keys.releaseAll();
    keys.press('Enter', false, view);
    keys.delivered(delayed);
    const failed = keys.sample();
    const reset = keys.sample();
    keys.delivered(reset);
    console.log(JSON.stringify([delayed, failed, reset, keys.sample()]));
    """
    delayed, failed, reset, fresh = _window_keys(script, [ready, view])
    assert failed == reset
    for sample in (delayed, reset):
        assert key_window.post('/keys', json=sample).status_code == 200
        assert ANSWER not in waiting.frame(frame)
    assert key_window.post('/keys', json=fresh).status_code == 200
    answer = waiting.frame(frame)[ANSWER]
    assert answer['n'] == 1
    assert key_window.post('/keys', json=fresh).status_code == 200
    # The same request keeps its answer, including the time of the original press.
    assert waiting.frame(frame)[ANSWER] == answer


@pytest.mark.skipif(shutil.which('node') is None, reason='node runs the modules of the window page')
@pytest.mark.parametrize(('start', 'arrival', 'hand_back'), [(10, 450, False), (350, 450, True), (350, 600, False)])
def test_a_handback_needs_a_short_tap_and_a_timely_release_after_reset(
    key_window: TestClient,
    service: TeleopService,
    monkeypatch: pytest.MonkeyPatch,
    start: int,
    arrival: int,
    hand_back: bool,
):
    script = """
    let now = JSON.parse(input);
    globalThis.performance = {now: () => now};
    keys.releaseAll();
    const reset = keys.sample();
    keys.press('Enter', false, 7);
    now = 350;
    keys.delivered(reset);
    const down = keys.sample();
    now = 450;
    keys.release('Enter');
    console.log(JSON.stringify([reset, down, keys.sample()]));
    """
    received: list[ControlSample] = []
    monkeypatch.setattr(service, 'take_controls', received.append)
    controls = ControlMap(0.4)
    events = []
    for ms, data in zip((0, 350, arrival), _window_keys(script, start), strict=True):
        assert key_window.post('/keys', json=data).status_code == 200
        events.extend(controls.events(received[-1], ms * 1_000_000, hand_back=True))
    assert received[-1].held_ms == {Control.CONFIRM: 450 - start}
    assert events == ([Event.HAND_BACK] if hand_back else [])


def test_the_window_serves_the_keys_module_of_its_page(window: TestClient):
    answer = window.get('/window-keys.js')
    assert answer.status_code == 200
    assert answer.headers['content-type'].startswith('text/javascript')


def test_a_page_on_another_site_cannot_cancel_a_trial(window, waiting):
    assert window.post('/cancel', headers={'origin': 'https://example.com'}).status_code == 403
    assert window.get('/status').json()['phase'] == 'ready_wait'


def test_the_window_lists_and_serves_each_camera_of_the_run(window, service, socket_path, connect):
    images = {
        keys.WRIST_IMAGE: np.full((24, 32, 3), 50, np.uint8),
        keys.EXTERIOR_IMAGE: np.full((48, 64, 3), 200, np.uint8),
    }
    waiting = _waiting_connection(service, socket_path, connect, session_query(cameras=list(images)))
    _ready_from_the_headset(service, waiting)
    encoded = {name: encode_jpeg(image) for name, image in images.items()}
    waiting.frame({**FRAME_REQUEST, **encoded})
    assert window.get('/status').json()['cameras'] == [keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE]
    for name, image in images.items():
        answer = window.get(f'/camera/{name}.jpg')
        assert answer.headers['content-type'] == 'image/jpeg'
        assert np.asarray(PIL.Image.open(io.BytesIO(answer.content)).convert('RGB')).shape == image.shape
    assert window.get('/camera/image.nowhere.jpg').status_code == 404


def test_the_page_offers_cancel_and_reads_each_status_field_by_its_name(window):
    page = window.get('/').text
    assert 'id="cancel"' in page
    for field in ('phase', 'task', 'cameras'):
        assert field in WindowStatus.model_fields and f"{field}: '{field}'" in page


def test_the_window_serves_on_its_port_while_open(service):
    port = free_port()
    with Window(window_app(service), port) as served:
        for _ in range(200):
            try:
                assert httpx.get(served.url + 'status', timeout=1.0).status_code == 200
                break
            except httpx.TransportError:
                time.sleep(0.05)
        else:
            raise AssertionError('the window never answered')


def test_a_window_that_cannot_bind_its_port_raises(service):
    with socket.socket() as taken:
        taken.bind(('127.0.0.1', 0))
        taken.listen()
        port = taken.getsockname()[1]
        with pytest.raises(RuntimeError, match='could not serve'):
            with Window(window_app(service), port):
                pass


def test_a_request_under_another_host_name_gets_no_answer(service, waiting):
    rebound = TestClient(window_app(service), base_url='http://attacker.example:5006')
    assert rebound.get('/status').status_code == 400
    answer = rebound.post('/cancel', headers={'origin': 'http://attacker.example:5006'})
    assert answer.status_code == 400
    assert service.phase is Phase.READY_WAIT


def test_a_policy_that_leaves_mid_trial_leaves_no_old_task_in_the_window(window, service, waiting):
    _ready_from_the_headset(service, waiting)
    # A session that leaves after one frame stays for a client that opens it again, so this one makes two.
    waiting.frame(FRAME_REQUEST)
    waiting.frame(FRAME_REQUEST)
    assert window.get('/status').json()['task'] == 'pick up the cube'
    waiting.close()
    deadline = time.monotonic() + 5
    while service.phase is not Phase.IDLE:
        assert time.monotonic() < deadline, 'the session never ended'
        time.sleep(0.005)
    # The samples of the trial can be younger than the silence limit.
    assert window.get('/status').json() == {
        'phase': 'idle',
        'button_view': ANY,
        'task': '',
        'control': False,
        'cameras': [],
        'tracked': ANY,
        'clutch_key': False,
        'clutch_in': None,
        'keys': False,
        'needs_window_prompt': False,
        'lines': ['Waiting for a trial'],
    }


def test_the_window_shows_no_trial_after_the_last_session_ends_with_complete(window, service, waiting):
    _ready_from_the_headset(service, waiting)
    service.take_sample({}, {RIGHT: _b(False, 1)})
    service.take_sample({}, {RIGHT: _b(True, 2, service.state().button_view)})
    time.sleep(0.3)
    service.take_sample({}, {RIGHT: _b(True, 2, service.state().button_view)})
    assert waiting.frame(FRAME_REQUEST)[END] == PolicyEnd.COMPLETE.value
    assert window.get('/status').json()['phase'] == 'ended'
    waiting.close()
    deadline = time.monotonic() + 5
    while service.phase is not Phase.IDLE:
        assert time.monotonic() < deadline, 'the session never ended'
        time.sleep(0.005)
    # The samples of the trial can be younger than the silence limit.
    assert window.get('/status').json() == {
        'phase': 'idle',
        'button_view': ANY,
        'task': '',
        'control': False,
        'cameras': [],
        'tracked': ANY,
        'clutch_key': False,
        'clutch_in': None,
        'keys': False,
        'needs_window_prompt': False,
        'lines': ['Waiting for a trial'],
    }


def test_the_window_page_reads_the_fields_of_the_status():
    page = (STATIC_DIR / 'window.html').read_text()
    [fields] = re.findall(r'const STATUS_FIELD = \{([^}]*)\};', page)
    assert set(re.findall(r"'(\w+)'", fields)) == set(WindowStatus.model_fields)


def _stereo_route(camera: str, hfov_deg: float) -> str:
    """The stereo route of the window under its trusted host, with a camera and a field of view in its query."""
    return f'ws://127.0.0.1:5006{STEREO_PATH}?{urlencode({"camera": camera, "hfov_deg": hfov_deg})}'


def test_the_window_refuses_a_stereo_feed_from_a_page_and_a_field_of_view_out_of_range(window: TestClient):
    page = {'origin': 'http://127.0.0.1:5006'}
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        window.websocket_connect(_stereo_route(keys.EXTERIOR_IMAGE, 90.0), headers=page),
    ):
        pass
    assert refused.value.reason == 'a page cannot feed stereo pairs'
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        window.websocket_connect(_stereo_route(keys.EXTERIOR_IMAGE, 180.0)),
    ):
        pass
    assert refused.value.code == WS_1008_POLICY_VIOLATION


def test_the_window_drops_a_stereo_feed_that_sends_no_jpeg(window: TestClient):
    with (
        pytest.raises(ValueError, match='no JPEG image'),
        window.websocket_connect(_stereo_route(keys.EXTERIOR_IMAGE, 90.0)) as feed,
    ):
        StereoSwitch.model_validate_json(feed.receive_text())
        feed.send_bytes(b'no image')
        feed.receive()


def test_the_window_tells_a_stereo_feed_at_its_connect_and_at_each_change_whether_the_service_asks_for_its_pairs(
    window: TestClient, service: TeleopService
):
    service.ask_for_stereo(keys.WRIST_IMAGE)
    with window.websocket_connect(_stereo_route(keys.EXTERIOR_IMAGE, 90.0)) as feed:
        switches = [StereoSwitch.model_validate_json(feed.receive_text())]
        for camera in (keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE, None):
            service.ask_for_stereo(camera)
            switches.append(StereoSwitch.model_validate_json(feed.receive_text()))
    assert [switch.on for switch in switches] == [False, True, False, True, False]


@pytest.mark.skipif(shutil.which('node') is None, reason='node runs the modules of the window page')
@pytest.mark.parametrize('duration', [200, 420])
def test_a_late_enter_sample_cannot_complete_a_trial_without_a_full_hold(
    key_window: TestClient, service: TeleopService, monkeypatch: pytest.MonkeyPatch, duration: int
):
    script = """
    let now = 0;
    globalThis.performance = {now: () => now};
    keys.press('Enter', false, 7);
    const down = keys.sample();
    now = JSON.parse(input);
    const pending = keys.sample();
    now += 50;
    keys.release('Enter');
    console.log(JSON.stringify([down, pending, keys.sample()]));
    """
    received: list[ControlSample] = []
    monkeypatch.setattr(service, 'take_controls', received.append)
    controls = ControlMap(0.4)
    events = []
    for ms, data in zip((0, 420, 480), _window_keys(script, duration), strict=True):
        assert key_window.post('/keys', json=data).status_code == 200
        events.extend(controls.events(received[-1], ms * 1_000_000, hand_back=True))
    assert events == ([Event.COMPLETE] if duration >= 400 else [])


@pytest.mark.skipif(shutil.which('node') is None, reason='node runs the modules of the window page')
def test_a_failed_poll_with_live_keyboard_reports_withdraws_enter_until_the_next_paint():
    script = """
    const elements = {};
    const get = id => elements[id] ??= {
      replaceChildren() {}, querySelectorAll: () => [],
      getBoundingClientRect: () => ({left: 0, top: 0, right: 50, bottom: 50}),
    };
    globalThis.window = Object.assign(new EventTarget(), {innerWidth: 390, innerHeight: 844});
    globalThis.document = Object.assign(new EventTarget(), {getElementById: get, createElement: () => get(Symbol())});
    let tick, poll, ok = true;
    const pending = [], messages = [];
    globalThis.setTimeout = fn => { poll = fn; };
    globalThis.setInterval = fn => { tick = fn; };
    globalThis.requestAnimationFrame = fn => pending.push(fn);
    const paint = () => { while (pending.length) pending.shift()(); };
    const prompt = {phase: 'running', button_view: 7, cameras: [], keys: true, lines: ['Enter: Yes']};
    globalThis.fetch = async (url, options) => {
      if (url === '/keys') messages.push(JSON.parse(options.body));
      return {ok: url === '/keys' || ok, status: ok ? 200 : 503, json: async () => prompt};
    };
    const page = JSON.parse(input).replace("'/window-keys.js'", JSON.stringify(process.argv[1]));
    await import('data:text/javascript,' + encodeURIComponent(page));
    await tick();
    const enter = async () => {
      const key = {key: 'Enter', repeat: false};
      document.dispatchEvent(Object.assign(new Event('keydown'), key));
      await Promise.resolve();
      document.dispatchEvent(Object.assign(new Event('keyup'), key));
      await Promise.resolve();
    };
    paint();
    await enter();
    await poll();
    ok = false;
    await poll();
    paint();
    await enter();
    ok = true;
    await poll();
    await enter();
    paint();
    await enter();
    console.log(JSON.stringify(messages.filter(sample => sample.down.includes('confirm'))));
    """
    page = (STATIC_DIR / 'window.html').read_text().split('<script type="module">')[1].split('</script>')[0]
    samples = _window_keys(script, page)
    assert [sample['press_views'] for sample in samples] == [{'confirm': view} for view in (7, None, None, 7)]
