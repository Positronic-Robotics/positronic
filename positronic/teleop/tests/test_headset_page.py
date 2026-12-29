import json
import re
import shutil
import subprocess
from collections.abc import Sequence
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from positronic import geom
from positronic.drivers import webxr
from positronic.drivers.webrtc import VideoReport
from positronic.drivers.webxr import INPUT_PATH, LEFT, RIGHT, STATE_PATH, ControllerButtons
from positronic.teleop import command
from positronic.teleop import service as service_module
from positronic.teleop.service import HEADSET_LAYOUT, Button, ControlMap, Event, HeadsetControls, Phase
from positronic.utils import package_assets_path


def test_the_phone_page_reads_fields_of_the_page_state():
    page = Path(package_assets_path('assets/webxr_phone/index.html')).read_text()
    [fields] = re.findall(r'const STATE_FIELD = \{([^}]*)\};', page)
    assert set(re.findall(r"'(\w+)'", fields)) <= set(command.PageState.__dataclass_fields__)


def test_the_pages_name_the_routes_the_page_state_fields_and_the_input_fields_of_the_service():
    page = Path(package_assets_path('assets/webxr/index.html')).read_text()
    phone = Path(package_assets_path('assets/webxr_phone/index.html')).read_text()
    touch = Path(package_assets_path('assets/webxr_phone/touch.js')).read_text()
    routes_and_inputs = [STATE_PATH, INPUT_PATH, command.HEADSET_CAMERA, command.TEXT_ONLY, command.TASK_HIDDEN]
    # The phone reads the prompt and key clutch from a poll. In VR the video carries both.
    phone_only = {'touch_trial', 'touch_grip', 'shown_image_count', 'button_view', 'key_clutch_in', 'waiting_for_robot'}
    contract = [*routes_and_inputs, *(command.PageState.__dataclass_fields__.keys() - phone_only), *Phase]
    assert [name for name in contract if not re.search(f"""['"]{re.escape(name)}['"]""", page)] == []
    assert all(f"'{name}'" in touch for name in (INPUT_PATH, command.HEADSET_CAMERA))
    assert all(f"'{name}'" in phone for name in phone_only)


def test_the_headset_page_reads_each_field_of_the_stereo_layout():
    page = Path(package_assets_path('assets/webxr/index.html')).read_text()
    [fields] = re.findall(r'const STEREO_FIELD = \{([^}]*)\};', page)
    assert set(re.findall(r"'(\w+)'", fields)) == set(service_module.StereoLayout.__dataclass_fields__)


# The part of the travel of a Quest 3 trigger that reads 0
DEAD_ZONE = 0.17
QUEST_3 = ['meta-quest-touch-plus', 'oculus-touch-v3', 'oculus-touch', 'generic-trigger-squeeze-thumbstick']


def _node_has_register_hooks() -> bool:
    if shutil.which('node') is None:
        return False
    script = "process.exit(typeof require('node:module').registerHooks === 'function' ? 0 : 1)"
    return subprocess.run(['node', '-e', script], check=False).returncode == 0


needs_node = pytest.mark.skipif(
    not _node_has_register_hooks(), reason='the page modules run under node 22.15 or later, which has registerHooks'
)


# The start of a node script that imports ``core.js`` from the URL in its first argument, as ``coreUrl``. The server
# serves two modules of ``core.js``, and the script has a stand-in for each.
_CORE_JS_STAND_INS = """
    import { registerHooks } from 'node:module';
    const coreUrl = process.argv[1];
    const served = {
      '/session-mode.js': 'export const SESSION_MODE = "immersive-ar"; export const CONTROLLER_BUTTONS = 6;',
      '/webxr-button.js':
        'export class WebXRButton { constructor(o) { globalThis.xrButton = o; this.domElement = {} } setSession() {} }',
    };
    registerHooks({
      resolve(specifier, context, next) {
        if (specifier in served) {
          return { url: 'data:text/javascript,' + encodeURIComponent(served[specifier]), shortCircuit: true };
        }
        return next(specifier, context);
      },
    });
"""


# The start of a node script that runs ``core.js`` with stand-ins: a socket, a page, three.js and an XR ``session``. The
# socket keeps each message of the page in ``sent``, and each listener of the server messages in ``socketListeners``.
_XR_SESSION_STAND_INS = (
    _CORE_JS_STAND_INS
    + """
    const sent = [];
    const socketListeners = [];
    globalThis.WebSocket = class {
      static OPEN = 1;
      readyState = 1;
      send(text) { sent.push(JSON.parse(text)); }
      addEventListener(type, listener) { if (type === 'message') socketListeners.push(listener); }
    };
    const element = () => ({ appendChild() {}, classList: { add() {}, remove() {} } });
    globalThis.window = {
      location: { protocol: 'http:', host: 'page', hash: '' }, innerWidth: 1, innerHeight: 1, addEventListener() {},
    };
    globalThis.document = { body: element(), createElement: element, querySelector: () => null };
    const matrix = () => ({ fromArray() {} });
    globalThis.THREE = {
      Scene: class { add() {} },
      AmbientLight: class {},
      PerspectiveCamera: class { matrix = matrix(); projectionMatrix = matrix(); updateMatrixWorld() {} },
      WebGLRenderer: class {
        xr = { setSession() {} };
        domElement = {};
        setSize() {}
        setPixelRatio() {}
        render() {}
        getContext() { return { bindFramebuffer() {}, viewport() {} }; }
      },
    };
    let nextFrame = null;
    const sessionListeners = {};
    const session = {
      inputSources: [],
      visibilityState: 'visible',
      renderState: { baseLayer: { getViewport: () => ({ x: 0, y: 0, width: 1, height: 1 }) } },
      addEventListener(event, listener) { sessionListeners[event] = listener; },
      requestReferenceSpace: async () => ({}),
      requestAnimationFrame: callback => { nextFrame = callback; },
    };
    const xr = { isSessionSupported: async () => true, requestSession: async () => session };
    Object.defineProperty(globalThis, 'navigator', { value: { xr }, configurable: true });
"""
)


@cache
def _node_output(script: str, url: str, data: str) -> str:
    """What ``script`` prints under node. The same arguments give the same output, so node runs once for them."""
    node = subprocess.run(
        ['node', '--input-type=module', '-e', script, url], input=data, capture_output=True, text=True, check=True
    )
    return node.stdout


def _run_page_module(module: str, script: str, data: object) -> Any:
    """The JSON that ``script`` prints under node for ``data`` on its input, with the URL of page ``module`` as its
    first argument."""
    url = Path(package_assets_path(f'assets/webxr/{module}')).as_uri()
    return json.loads(_node_output(script, url, json.dumps(data)))


# Drive the phone module with a clock, a video frame callback and a socket that records its controller messages.
_PHONE_PAGE = (
    _CORE_JS_STAND_INS
    + """
    import { readFileSync } from 'node:fs';
    const page = readFileSync(new URL('../webxr_phone/index.html', coreUrl), 'utf8');
    const coreCapturingFrames = `
      export * from '${coreUrl}';
      import {startXRApp as start} from '${coreUrl}';
      export function startXRApp(options) {
        globalThis.poseFrame = options.onFrame;
        return start(options);
      }
    `;
    const modules = {
      '/core.js': 'data:text/javascript,' + encodeURIComponent(coreCapturingFrames),
      '/webrtc-video.js': new URL('webrtc-video.js', coreUrl).href,
      '/touch.js': new URL('../webxr_phone/touch.js', coreUrl).href,
    };
    registerHooks({
      resolve(specifier, context, next) {
        if (specifier in modules) return { url: modules[specifier], shortCircuit: true };
        return next(specifier, context);
      },
    });
    const sent = [];
    let socket;
    const record = text => sent.push(JSON.parse(text).controllers.right);
    globalThis.WebSocket = class {
      static OPEN = 1;
      readyState = 1;
      bufferedAmount = 0;
      constructor() { socket = this; }
      send = record;
      addEventListener() {}
    };
    globalThis.RTCRtpReceiver = {};
    const channels = {};
    globalThis.RTCPeerConnection = class {
      addTransceiver() { return {}; }
      createDataChannel(label) {
        return channels[label] = { readyState: 'open', bufferedAmount: 0, send: record };
      }
      createOffer() { return new Promise(() => {}); }
    };
    globalThis.localStorage = { getItem: () => null };
    globalThis.screen = { orientation: { angle: 0 } };
    let now = 0, tick, poll, paint;
    globalThis.requestAnimationFrame = fn => fn();
    globalThis.performance = { now: () => now };
    globalThis.setInterval = fn => { tick = fn; };
    globalThis.setTimeout = fn => { poll = fn; };
    const state = {
      phase: 'ready_wait', touch_trial: 'trial1', touch_grip: 0, control: false, tracked: true, button_view: 1,
      shown: 'main', cameras: ['main', 'wrist'], shown_image_count: 0,
    };
    globalThis.fetch = async () => ({ok: true, json: async () => ({...state})});
    const elements = {};
    const get = id => elements[id] ??= {
      classList: {add() {}, remove() {}, toggle() {}}, style: {}, dataset: {},
      setPointerCapture() {}, getBoundingClientRect: () => ({left: 0, top: 0, width: 100, height: 100}),
      setAttribute(k, v) { this[k] = v; }, getAttribute(k) { return this[k]; },
      querySelector: get, querySelectorAll: () => ['up','down','tilt','openGrip','closeGrip'].map(get),
      replaceChildren(...children) { this.children = children; },
      requestVideoFrameCallback(fn) { paint = fn; },
    };
    globalThis.window = Object.assign(new EventTarget(), {
      RTCPeerConnection, DeviceOrientationEvent: class {}, location: {protocol: 'http:', host: 'page', hash: ''},
    });
    globalThis.document = Object.assign(new EventTarget(), {
      body: get('body'), getElementById: get, createElement: () => get(Symbol()), querySelector: () => null,
    });
    const code = page.split('<script type="module">')[1].split('</script>')[0];
    await import('data:text/javascript,' + encodeURIComponent(code));
    socket.onmessage({data: JSON.stringify({webrtc: {type: 'ice_servers', iceServers: []}})});
"""
)


@needs_node
def test_a_phone_missing_view_reports_the_missing_hand_to_the_shared_loss_counter():
    script = _PHONE_PAGE + 'console.log(JSON.stringify(poseFrame({view: null})));'
    assert _run_page_module('core.js', script, []) == {'left': None, 'right': None}


@needs_node
def test_phone_pose_controls_distinguish_a_pause_an_approval_and_a_handback():
    script = (
        _PHONE_PAGE
        + """
        const show = async changes => {
          Object.assign(state, changes);
          await poll();
          return [get('phase').textContent, get('btnA').title, get('btnB').title, get('btnCancel').title];
        };
        const ready = await show({touch_trial: null, paused: false, hold_sec: 1.5});
        const model = await show({phase: 'running'});
        const locked = [get('gripSlider').inert];
        const driven = await show({control: true, confirm_tap: 'hand_back'});
        locked.push(get('gripSlider').inert);
        const paused = await show({control: false, paused: true});
        locked.push(get('gripSlider').inert);
        const press = {pointerId: 1};
        get('btnB').onpointerdown(press);
        get('btnB').onpointerup({...press, type: 'pointerup'});
        const delivered = sent.length;
        get('btnB').onpointerdown(press);
        get('btnB').onpointercancel({...press, type: 'pointercancel'});
        const cancelled = sent.slice(delivered);
        const pending = await show({confirm_tap: 'yes', button_view: 0});
        if (!get('btnB').disabled || get('btnCancel').disabled) throw new Error(pending);
        if (!get('btnA').disabled) throw new Error('Resume needs the station prompt');
        const moving = await show({control: true, paused: false});
        if (get('btnA').disabled || !get('btnB').disabled) throw new Error(moving);
        await show({control: false, paused: true});
        const approval = await show({button_view: 3});
        if (get('btnB').disabled) throw new Error(approval);
        const leader = await show({paused: null, confirm_tap: 'hand_back'});
        if (!get('btnB').title.includes('Tap for model')) throw new Error(leader);
        const ordinary = await show({paused: null, confirm_tap: null});
        console.log(JSON.stringify({ready, model, driven, paused, cancelled, pending, approval, ordinary, locked}));
    """
    )
    labels = _run_page_module('core.js', script, [])
    assert labels['ready'][0] == 'Ready starts the model'
    assert labels['model'] == ['Model selected', 'Take over', 'Complete (hold 1.5 s)', 'Give up (hold 1.5 s)']
    ends = ['Tap for model (hold 1.5 s to complete)', 'Give up (hold 1.5 s)']
    assert labels['driven'] == ['Operator selected', 'Pause', *ends]
    assert labels['paused'] == ['Correction paused', 'Resume', *ends]
    assert labels['pending'][0] == 'Open the request in the station window to answer.'
    assert labels['pending'][2:] == ['Wait', 'Give up (hold 1.5 s)']
    assert labels['approval'][0] == 'Correction paused. Check the request before answering.'
    assert labels['approval'][2:] == ['Yes', 'No']
    assert labels['cancelled'] == [None]
    assert labels['locked'] == [True, False, True]
    assert labels['ordinary'][1:3] == ['Control (tap: on / off)', 'Complete (hold 1.5 s)']


@needs_node
def test_the_phone_waits_for_the_first_robot_frame_before_allowing_takeover():
    script = (
        _PHONE_PAGE
        + """
        Object.assign(state, {touch_trial: null, leader_takeover: true, phase: 'running', waiting_for_robot: true});
        await poll();
        const a = get('btnA');
        const waiting = [get('phase').textContent, a.title, a.disabled];
        delete state.waiting_for_robot;
        state.button_view = 7;
        await poll();
        console.log(JSON.stringify([waiting, a.title, a.disabled]));
    """
    )
    waiting, title, disabled = _run_page_module('core.js', script, [])
    assert waiting == ['Waiting for the robot.', 'Please wait', True]
    assert title == 'Hold to take over' and not disabled


@needs_node
def test_the_phone_names_the_start_and_the_held_clutch_of_a_leader_takeover():
    script = (
        _PHONE_PAGE
        + """
        Object.assign(state, {touch_trial: null, leader_takeover: true, phase: 'ready_wait'});
        await poll();
        const ready = get('phase').textContent;
        Object.assign(state, {phase: 'running', control: false});
        await poll();
        const take = get('btnA').title;
        Object.assign(state, {control: true, confirm_tap: 'hand_back'});
        await poll();
        const held = get('btnA').title;
        const phase = get('phase').textContent;
        Object.assign(state, {key_clutch_in: 0});
        await poll();
        const key = get('btnA').title;
        Object.assign(state, {control: false, key_clutch_in: 2});
        await poll();
        const a = get('btnA');
        a.onpointerdown({pointerId: 1});
        const view = {transform: {position: {x: 0, y: 1, z: 0}, orientation: {x: 0, y: 0, z: 0, w: 1}}};
        const sample = poseFrame({view}).right;
        console.log(JSON.stringify([ready, take, held, phase, key, a.title, sample]));
    """
    )
    ready, take, held, phase, key, armed, sample = _run_page_module('core.js', script, [])
    assert sample['presses'][Button.A] == 0 and sample['buttons'][Button.A] == 0
    assert key == 'Press Space to stop following'
    assert armed == 'Press Space to cancel'
    assert ready == 'Ready starts the model'
    assert take == 'Hold to take over' and held == 'Release to stop following'
    assert 'hands off' in phase.lower()


@needs_node
def test_a_second_phone_tap_keeps_the_action_shown_at_press_even_if_the_next_poll_changes_it():
    script = (
        _PHONE_PAGE
        + """
        Object.assign(state, {
          touch_trial: null, phase: 'running', paused: true, confirm_tap: 'hand_back', button_view: 8
        });
        await poll();
        const view = {transform: {position: {x: 0, y: 1, z: 0}, orientation: {x: 0, y: 0, z: 0, w: 1}}};
        const b = get('btnB');
        const samples = [];
        for (let pointerId = 1; pointerId <= 3; ++pointerId) {
          b.onpointerdown({pointerId});
          if (pointerId === 2) {
            Object.assign(state, {confirm_tap: 'yes', button_view: 9, approval_number: 2});
            await poll();
          }
          samples.push(poseFrame({view}).right);
          b.onpointerup({pointerId, type: 'pointerup'});
          samples.push(poseFrame({view}).right);
        }
        console.log(JSON.stringify([get('phase').textContent, samples]));
    """
    )
    text, samples = _run_page_module('core.js', script, [])
    assert text == 'Correction paused. Check request 2 before answering.'
    views = []
    for sample in samples:
        _, buttons = webxr.parse_controller_message({'controllers': {RIGHT: sample, LEFT: None}})
        frame = buttons[RIGHT]
        assert frame is not None and frame.press_views is not None
        views.append(frame.press_views[Button.B])
    assert views == [8, 8, 8, 8, 9, 9]


@needs_node
def test_the_phone_changes_the_button_view_and_the_hold_together_after_paint_and_keeps_stop_on_poll_failure():
    script = (
        _PHONE_PAGE
        + """
        Object.assign(state, {touch_trial: null, phase: 'running', paused: false, button_view: 7});
        await poll();
        const paintQueue = [];
        globalThis.requestAnimationFrame = fn => paintQueue.push(fn);
        Object.assign(state, {button_view: 8, confirm_tap: 'yes', approval_number: 3});
        await poll();
        const view = {transform: {position: {x: 0, y: 1, z: 0}, orientation: {x: 0, y: 0, z: 0, w: 1}}};
        const sample = () => poseFrame({view}).right;
        const b = get('btnB');
        const frames = [];
        paintQueue.shift()();
        b.onpointerdown({pointerId: 1});
        frames.push(sample());
        paintQueue.shift()();
        frames.push(sample());
        b.onpointerup({pointerId: 1, type: 'pointerup'});
        b.onpointerdown({pointerId: 2});
        frames.push(sample());
        b.onpointerup({pointerId: 2, type: 'pointerup'});
        globalThis.fetch = async () => ({ok: false, statusText: 'offline'});
        await poll();
        get('btnCancel').onpointerdown({pointerId: 3});
        frames.push(sample());
        console.log(JSON.stringify([get('btnCancel').title, frames]));
        """
    )
    title, samples = _run_page_module('core.js', script, [])
    assert title == 'Hold to give up'
    for sample, button, view, level in zip(
        samples, (Button.B, Button.B, Button.B, Button.STICK), (7, 7, 8, None), (1, 1, 0, 1), strict=True
    ):
        _, buttons = webxr.parse_controller_message({'controllers': {RIGHT: sample, LEFT: None}})
        frame = buttons[RIGHT]
        assert frame is not None and frame.press_views is not None
        assert frame.press_views[button] == view and frame.values[button] == level


@needs_node
def test_the_quest_keeps_the_view_of_each_press_even_when_it_cannot_send_a_pose_until_later():
    script = """
    const { PressCounter, countPresses } = await import(process.argv[1]);
    const counters = { right: new PressCounter() };
    const frame = (pressed, view) => {
      const gamepad = {buttons: pressed.map(pressed => ({pressed}))};
      const session = {inputSources: [{handedness: 'right', gamepad}]};
      countPresses(session, counters, view);
      return counters.right.pressViews;
    };
    console.log(JSON.stringify([
      frame([false, true], 4), frame([true, true], 5), frame([false, false], 6), frame([true, false], null)
    ]));
    """
    assert _run_page_module('press-count.js', script, []) == [[None, 4], [5, 4], [5, 4], [None, 4]]


@needs_node
def test_a_second_phone_yes_before_the_next_poll_cannot_become_a_handback():
    script = (
        _PHONE_PAGE
        + """
        Object.assign(state, {touch_trial: null, phase: 'running', paused: true, confirm_tap: 'yes'});
        await poll();
        const view = {transform: {position: {x: 0, y: 1, z: 0}, orientation: {x: 0, y: 0, z: 0, w: 1}}};
        const frames = [poseFrame({view}).right];
        const b = get('btnB');
        for (let pointerId = 1; pointerId <= 2; ++pointerId) {
          b.onpointerdown({pointerId});
          frames.push(poseFrame({view}).right);
          b.onpointerup({pointerId, type: 'pointerup'});
          frames.push(poseFrame({view}).right);
        }
        console.log(JSON.stringify(frames));
    """
    )
    samples = _run_page_module('core.js', script, [])
    device = HeadsetControls(HEADSET_LAYOUT[RIGHT])
    controls = ControlMap(1)
    events = []
    for i, frame in enumerate(samples):
        buttons = ControllerButtons(tuple(frame['buttons']), tuple(frame['presses']))
        events.extend(controls.events(device.sample(buttons), i * 50_000_000, answers=i <= 1, hand_back=i > 1))
    assert events == [Event.YES]


@needs_node
def test_cancelling_a_phone_gesture_reports_loss_even_before_the_next_page_poll():
    script = (
        _PHONE_PAGE
        + """
        Object.assign(state, {touch_trial: null, phase: 'running', paused: false, control: false});
        await poll();
        const press = {pointerId: 1};
        const b = get('btnB');
        // The service can accept A while the phone still shows the model.
        get('btnA').onpointerdown(press);
        get('btnA').onpointerup({...press, type: 'pointerup'});
        b.onpointerdown(press);
        b.onpointercancel({...press, type: 'pointercancel'});
        // An approval can also end before the page sees it.
        Object.assign(state, {control: true, confirm_tap: 'yes'});
        await poll();
        b.onpointerdown(press);
        b.onlostpointercapture({...press, type: 'lostpointercapture'});
        b.onpointerdown(press);
        window.dispatchEvent(new Event('blur'));
        console.log(JSON.stringify(sent));
    """
    )
    assert _run_page_module('core.js', script, []) == [None, None, None]


_PHONE = (
    _PHONE_PAGE
    + """
    get('useTouch').onclick();
    const timing = data => channels.timing.onmessage({data: JSON.stringify(data)});
    timing({pong: 0, service_ms: 0});
    const show = (frame, image) => {
      timing({frame, rtp: frame + 12345, image});
      paint(now, {presentationTime: now, rtpTimestamp: frame + 12345});
    };
    for (const frame of [0, 31, 155]) show(frame, 0);
    const step = async (changes = {}, painted = true) => {
      now += 125;
      Object.assign(state, changes);
      await poll();
      if (painted) show(now * 90, painted === true ? state.shown_image_count : painted.image);
      tick();
      return sent.at(-1);
    };
    const point = (pointerId, clientX) => ({pointerId, clientX, clientY: 50});
    const start = async () => {
      await step();
      await step({phase: 'running'});
      await step({shown_image_count: 1});
    };
"""
)


@needs_node
def test_phone_touch_pauses_without_dropping_tracking_and_releases_only_on_a_deliberate_tap():
    script = (
        _PHONE
        + """
        const a = get('btnA'), b = get('btnB'), release = get('releaseControl');
        const lift = (button, id) => button.onpointerup({pointerId: id, type: 'pointerup'});
        await step({paused: false});
        const ready = get('.notice').textContent;
        b.onpointerdown(point(1, 0));
        await step();
        await step({phase: 'running', button_view: 2});
        lift(b, 1);
        await step({shown_image_count: 1});
        const idle = [a.title, get('.notice').textContent, release.disabled];
        a.onpointerdown(point(2, 0));
        lift(a, 2);
        const take = await step({shown_image_count: 2});
        await step({button_view: 3, control: true, confirm_tap: 'hand_back', shown_image_count: 3});
        get('up').onpointerdown(point(3, 0));
        const moving = await step({shown_image_count: 4});
        const operator = [a.title, b.title, release.disabled];
        a.onpointerdown(point(4, 0));
        const stop = sent.at(-1);
        await step({paused: true, control: false, button_view: 4, shown_image_count: 5});
        await step({shown_image_count: 6});
        const held = [a.title, release.disabled, get('up').disabled, get('.notice').textContent];
        a.onpointerdown(point(5, 0));
        lift(a, 5);
        const resume = await step({shown_image_count: 7});
        const resumed = await step({button_view: 5, paused: false, control: true, shown_image_count: 8});
        if (sent.includes(null)) throw Error('A pause must not disconnect the phone');
        release.onpointerdown(point(6, 0));
        release.onpointercancel({pointerId: 6, type: 'pointercancel'});
        const cancelled = await step({shown_image_count: 9});
        release.onpointerdown(point(7, 0));
        lift(release, 7);
        const released = await step({shown_image_count: 10});
        console.log(JSON.stringify({ready, idle, take, moving, operator, stop, held, resume, resumed,
                                    cancelled, released}));
        """
    )
    result = _run_page_module('core.js', script, [])
    assert result['ready'] == 'Tap Ready to start'
    assert result['idle'] == ['Take control', 'Not controlling', True]
    assert result['take']['press_views'][Button.A] == 2
    assert result['moving']['position'][1] > 0
    assert result['operator'] == ['Pause', 'Complete (hold 1 s)', False]
    assert result['stop']['touch']['image'] is None
    assert result['held'] == ['Resume', False, True, 'Paused · you have control']
    assert result['resume']['press_views'][Button.A] == 4
    assert result['resumed']['position'] == result['moving']['position']
    assert result['cancelled']['presses'][Button.RELEASE] == 0
    assert result['released']['presses'][Button.RELEASE] == 1
    assert result['released']['press_views'][Button.RELEASE] == 5


@needs_node
def test_touch_keeps_the_stop_hold_visible_during_an_approval_even_when_the_video_stops():
    script = (
        _PHONE
        + """
        await start();
        await step({hold_sec: 1.5, confirm_tap: 'yes'});
        const titles = () => [get('btnB').title, get('btnCancel').title];
        const live = titles();
        now += 2000;
        await step({}, false);
        console.log(JSON.stringify([live, titles()]));
    """
    )
    assert _run_page_module('core.js', script, []) == [['Complete (hold 1.5 s)', 'Give up (hold 1.5 s)']] * 2


@needs_node
def test_phone_names_the_control_action_and_shows_the_session_hold_time():
    script = (
        _PHONE
        + """
        await start();
        await step({hold_sec: 1.5});
        const off = [get('btnA').title, get('btnB').title, get('btnCancel').title];
        await step({control: true});
        const on = get('btnA').title;
        await step({phase: 'ready_wait', control: false});
        const ready = [get('btnB').title, get('btnCancel').title];
        console.log(JSON.stringify({off, on, ready}));
    """
    )
    result = _run_page_module('core.js', script, [])
    assert result['off'] == ['Take control', 'Complete (hold 1.5 s)', 'Give up (hold 1.5 s)']
    assert result['on'] == 'Pause'
    assert result['ready'] == ['Ready', 'Cancel']


@needs_node
def test_touch_waits_for_a_new_source_image_and_video_frame_after_each_camera_or_phase_change():
    script = (
        _PHONE
        + """
        const enabled = [];
        const check = async (...args) => { await step(...args); enabled.push(!get('btnA').disabled); };
        await check();
        await check({phase: 'running', shown_image_count: 3});
        await check({shown_image_count: 4}, false);
        await check();
        await check({shown: 'wrist', shown_image_count: 5});
        await check();
        await check({shown_image_count: 6});
        for (let i = 0; i < 5; i++) await step({control: true});
        await check();
        const released = sent.at(-1)?.touch.image === null;
        await check({shown_image_count: 7});
        await check({control: false});
        console.log(JSON.stringify({enabled, released}));
    """
    )
    result = _run_page_module('core.js', script, [])
    assert result['enabled'] == [False, False, False, True, False, False, True, False, False, True]
    assert result['released']


@needs_node
def test_delayed_video_cannot_enable_control_after_changing_the_camera():
    script = (
        _PHONE
        + """
        await start();
        await step({shown: 'wrist', shown_image_count: 4}, {image: 3});
        await step({shown_image_count: 5}, {image: 4});
        const old = get('btnA').disabled;
        const fresh = await step({shown_image_count: 6, touch_grip: 0.8}, {image: 5});
        const live = !get('btnA').disabled;
        for (let n = 7; n < 14; n++) await step({shown_image_count: n}, {image: 5});
        console.log(JSON.stringify({old, live, fresh, frozen:get('btnA').disabled}));
    """
    )
    result = _run_page_module('core.js', script, [])
    assert result['old'] and result['live'] and result['frozen']
    assert result['fresh']['buttons'][Button.TRIGGER] == pytest.approx(0.8)
    assert result['fresh']['touch'] == {'trial': 'trial1', 'image': 5}


@needs_node
def test_touch_sends_the_image_at_each_button_press_even_when_the_video_advances_before_the_sample():
    result = _run_page_module(
        'core.js',
        _PHONE
        + """
        await start();
        get('btnB').onpointerdown(point(2, 0));
        show(now * 90 + 5, 2);
        get('btnCancel').onpointerdown(point(3, 0));
        get('btnCancel').onpointerup(point(3, 0));
        const first = await step({shown_image_count: 3});
        const held = await step({shown_image_count: 4});
        get('btnB').onpointerup(point(2, 0));
        get('btnB').onpointerdown(point(4, 0));
        const next = await step({shown_image_count: 5});
        console.log(JSON.stringify([first.touch, held.touch, next.touch]));
        """,
        [],
    )
    assert [(sample['image'], sample['confirm_image'], sample['cancel_image']) for sample in result] == [
        (3, 1, 2),
        (4, 1, 2),
        (5, 4, 2),
    ]


@needs_node
def test_immediate_restart_uses_the_first_grip_after_a_service_stop():
    result = _run_page_module(
        'core.js',
        _PHONE
        + """
        state.touch_grip = .8;
        await start();
        await step({control: true, shown_image_count: 2});
        get('openGrip').onpointerdown(point(1, 0));
        const stale = await step({shown_image_count: 3});
        const off = await step({control: false, shown_image_count: 4});
        get('btnA').onpointerdown(point(2, 0));
        now += 33;
        tick();
        const restarted = sent.at(-1);
        await step({control: true, shown_image_count: 5});
        get('openGrip').onpointerdown(point(3, 0));
        const opened = await step({shown_image_count: 6});
        console.log(JSON.stringify({stale, off, restarted, opened}));
        """,
        [],
    )
    assert result['stale']['buttons'][Button.TRIGGER] == 0
    assert result['off']['buttons'][Button.TRIGGER] == result['restarted']['buttons'][Button.TRIGGER] == 0.8
    assert result['restarted']['presses'][Button.A] == 1
    assert result['opened']['buttons'][Button.TRIGGER] == 0


@needs_node
@pytest.mark.parametrize('grip', [0.0, 0.2, 0.8, 1.0])
def test_pressing_the_displayed_grip_handle_does_not_move_the_gripper(grip: float):
    result = _run_page_module(
        'core.js',
        _PHONE
        + f'state.touch_grip = {grip};'
        + """
        await start();
        await step({control: true, shown_image_count: 2});
        const x = parseFloat(get('sliderHandle').style.left);
        get('gripSlider').onpointerdown(point(1, x));
        const held = await step({shown_image_count: 3});
        get('gripSlider').onpointermove(point(1, 15));
        const open = await step({shown_image_count: 4});
        get('gripSlider').onpointermove(point(1, 85));
        const closed = await step({shown_image_count: 5});
        console.log(JSON.stringify([held, open, closed]));
        """,
        [],
    )
    assert [sample['buttons'][Button.TRIGGER] for sample in result] == pytest.approx([grip, 0, 1])


@needs_node
def test_touch_cannot_engage_before_the_first_grip_reading():
    result = _run_page_module(
        'core.js',
        _PHONE
        + """
        state.touch_grip = null;
        await start();
        const waiting = [get('btnA').disabled, get('btnCancel').disabled];
        get('btnA').onpointerdown(point(1, 0));
        get('btnA').onpointerup(point(1, 0));
        const first = await step({touch_grip: .8, shown_image_count: 2});
        get('btnA').onpointerdown(point(2, 0));
        const on = await step({shown_image_count: 3});
        console.log(JSON.stringify({waiting, first, on}));
        """,
        [],
    )
    assert result['waiting'] == [True, False]
    assert result['first']['presses'][Button.A] == 0
    assert result['on']['presses'][Button.A] == 1
    assert result['on']['buttons'][Button.TRIGGER] == pytest.approx(0.8)


@needs_node
@pytest.mark.parametrize('control', ['openGrip', 'closeGrip', 'gripSlider', 'sliderMove', 'pad', 'up', 'down', 'tilt'])
def test_a_motion_input_on_an_unmatched_picture_releases_the_phone(control: str):
    result = _run_page_module(
        'core.js',
        _PHONE
        + f"const target = '{control}';"
        + """
        state.touch_grip = .7;
        await start();
        await step({control: true});
        window.dispatchEvent(Object.assign(new Event('deviceorientation'), {beta: 15, gamma: 10}));
        if (target === 'sliderMove') get('gripSlider').onpointerdown(point(1, 70));
        const frame = now * 90 + 5;
        paint(now, {presentationTime: now, rtpTimestamp: frame + 12345});
        if (target === 'sliderMove') get('gripSlider').onpointermove(point(1, 0));
        else get(target).onpointerdown(point(1, 0));
        const released = sent.at(-1)?.touch.image === null;
        timing({frame, rtp: frame + 12345, image: 2});
        const waiting = await step({shown_image_count: 2});
        const off = await step({control: false, shown_image_count: 3});
        const live = await step({shown_image_count: 4});
        console.log(JSON.stringify({released, waiting, off, live}));
        """,
        [],
    )
    assert result['released'] and result['waiting']['touch']['image'] is None
    for sample in [result['off'], result['live']]:
        assert sample['position'] == [0, 0, 0]
        assert sample['buttons'][Button.TRIGGER] == pytest.approx(0.7)


@needs_node
@pytest.mark.parametrize('matched', [True, False])
def test_a_stop_on_the_phone_only_releases_even_when_the_service_already_stopped(matched: bool):
    result = _run_page_module(
        'core.js',
        _PHONE
        + f'const matched = {json.dumps(matched)};'
        + """
        await start();
        get('btnA').onpointerdown(point(1, 0));
        await step();
        get('btnA').onpointerup(point(1, 0));
        await step({control: true, shown_image_count: 2});
        get('up').onpointerdown(point(2, 0));
        const held = await step({shown_image_count: 3});
        if (!matched) paint(now, {presentationTime: now, rtpTimestamp: 1234});
        get('btnA').onpointerdown(point(3, 0));
        get('btnA').onpointerup(point(3, 0));
        const released = sent.at(-1)?.touch.image === null;
        const waiting = await step({shown_image_count: 4});
        const off = await step({control: false, shown_image_count: 5});
        await step({shown_image_count: 6});
        get('btnA').onpointerdown(point(4, 0));
        const fresh = await step({shown_image_count: 7});
        const again = await step({control: true, shown_image_count: 8});
        console.log(JSON.stringify({held, released, waiting, off, fresh, again}));
        """,
        [],
    )
    assert result['held']['position'][1] > 0
    assert result['released'] and result['waiting']['touch']['image'] is None
    assert result['off']['presses'][Button.A] == 0
    assert result['fresh']['presses'][Button.A] == 1
    assert result['again']['position'] == result['held']['position']


@needs_node
def test_control_ignores_a_tap_on_an_unmatched_frame_even_if_timing_arrives_before_the_next_tick():
    result = _run_page_module(
        'core.js',
        _PHONE
        + """
        await start();
        const frame = now * 90 + 5;
        paint(now, {presentationTime: now, rtpTimestamp: frame + 12345});
        get('btnA').onpointerdown(point(2, 0));
        get('btnA').onpointerup(point(2, 0));
        timing({frame, rtp: frame + 12345, image: 2});
        const recovered = await step({shown_image_count: 2});
        get('btnA').onpointerdown(point(3, 0));
        const pressed = await step({shown_image_count: 3});
        console.log(JSON.stringify([recovered, pressed]));
        """,
        [],
    )
    assert [s['presses'][Button.A] for s in result] == [0, 1]


@needs_node
def test_a_give_up_press_during_a_video_stall_cannot_answer_when_video_recovers_before_the_next_sample():
    result = _run_page_module(
        'core.js',
        _PHONE
        + """
        await start();
        for (let i = 0; i < 8; i++) await step();
        get('btnCancel').onpointerdown(point(1, 0));
        const pressed = await step({shown_image_count: 2});
        console.log(JSON.stringify(pressed));
        """,
        [],
    )
    assert result['buttons'][Button.STICK] == 1
    assert result['touch']['image'] == 2
    assert result['touch']['cancel_image'] is None


@needs_node
@pytest.mark.parametrize('frozen', [True, False])
def test_a_give_up_hold_survives_one_frame_per_second_while_control_is_off(frozen: bool):
    result = _run_page_module(
        'core.js',
        _PHONE
        + f'const frozen = {json.dumps(frozen)};'
        + """
        await start();
        if (frozen) for (let i = 0; i < 8; i++) await step();
        const baseline = sent.at(-1);
        get('btnCancel').onpointerdown(point(1, 0));
        const held = [];
        for (let i = 0; i < 24; i++) {
          if (i % 8 === 2) state.shown_image_count++;
          held.push(await step());
        }
        get('btnCancel').onpointerup(point(1, 0));
        const released = await step({shown_image_count: 5});
        console.log(JSON.stringify({baseline, held, released}));
        """,
        [],
    )
    buttons = HeadsetControls(HEADSET_LAYOUT[RIGHT])
    controls = ControlMap(1.0)
    baseline = result['baseline']
    controls.observe(buttons.sample(ControllerButtons(tuple(baseline['buttons']), tuple(baseline['presses']))), 0)
    events = []
    for i, sample in enumerate(result['held'], 1):
        assert sample is not None and sample['position'] == baseline['position']
        assert sample['buttons'][Button.STICK] == 1
        assert sample['touch']['cancel_image'] == (None if frozen else 1)
        pressed = ControllerButtons(tuple(sample['buttons']), tuple(sample['presses']))
        events.extend(controls.events(buttons.sample(pressed), i * 125_000_000))
    assert events == [Event.GIVE_UP]
    assert result['released']['buttons'][Button.STICK] == 0


@needs_node
def test_only_a_new_give_up_hold_reaches_the_service_while_video_is_frozen():
    script = (
        _PHONE
        + """
        await start();
        get('btnA').onpointerdown(point(0, 0));
        await step();
        get('btnA').onpointerup(point(0, 0));
        await step({control: true});
        get('up').onpointerdown(point(1, 0));
        for (let i = 0; i < 2; i++) await step();
        const last = sent.at(-1);
        get('btnA').onpointerdown(point(2, 0));
        get('btnB').onpointerdown(point(3, 0));
        get('closeGrip').onpointerdown(point(4, 0));
        get('btnCancel').onpointerdown(point(5, 0));
        const released = await step();
        const waiting = await step();
        const paused = await step({control: false, tracked: false});
        const disabled = ['btnA', 'btnB', 'closeGrip', 'up', 'btnCancel'].map(id => get(id).disabled);
        get('btnA').onpointerdown(point(6, 0));
        get('btnB').onpointerdown(point(7, 0));
        get('btnCancel').onpointerdown(point(8, 0));
        const held = [];
        for (let i = 0; i <= 8; i++) held.push(await step());
        const blocked = await step({control: true});
        console.log(JSON.stringify({last, released, waiting, paused, disabled, held, blocked}));
    """
    )
    result = _run_page_module('core.js', script, [])
    for name in ['released', 'waiting', 'blocked']:
        assert result[name]['touch']['image'] is None
    assert result['disabled'] == [True, True, True, True, False]
    assert result['paused']['position'] == result['last']['position']
    assert not any(result['paused']['buttons'])
    buttons = HeadsetControls(HEADSET_LAYOUT[RIGHT])
    controls = ControlMap(1.0)
    counts = (0,) * len(result['last']['presses'])
    controls.observe(buttons.sample(ControllerButtons(counts, counts)), 0)
    events = []
    # A service that missed the last Control sample must not receive that press after the pause.
    for i, sample in enumerate([result['paused'], *result['held']]):
        assert sample['position'] == result['last']['position']
        assert sample['buttons'][Button.TRIGGER] == sample['buttons'][Button.A] == sample['buttons'][Button.B] == 0
        pressed = ControllerButtons(tuple(sample['buttons']), tuple(sample['presses']))
        events.extend(controls.events(buttons.sample(pressed), i * 125_000_000))
    assert events == [Event.GIVE_UP]


@needs_node
def test_a_state_request_from_before_the_release_cannot_enable_give_up():
    script = (
        _PHONE
        + """
        await start();
        for (let i = 0; i < 5; i++) await step({control: true});
        state.control = false;
        const delayed = poll();
        now += 125;
        tick();
        await delayed;
        tick();
        const pending = sent.at(-1);
        const disabled = get('btnCancel').disabled;
        await step();
        console.log(JSON.stringify({pending, disabled, enabled: !get('btnCancel').disabled}));
    """
    )
    result = _run_page_module('core.js', script, [])
    assert result['pending']['touch']['image'] is None
    assert result['disabled'] and result['enabled']


@needs_node
def test_phone_height_stops_when_the_finger_leaves_each_button():
    script = (
        _PHONE
        + """
        await start();
        await step({control: true});
        const heights = [];
        for (const id of ['up', 'down']) {
          get(id).onpointerdown(point(1, 50));
          heights.push((await step({shown_image_count: heights.length + 2})).position[1]);
          get(id).onpointercancel(point(1, 50));
          heights.push((await step({shown_image_count: heights.length + 2})).position[1]);
        }
        console.log(JSON.stringify(heights));
    """
    )
    up, stopped, down, released = _run_page_module('core.js', script, [])
    assert up == stopped > down == released


@needs_node
def test_a_second_finger_changes_the_grip_while_the_first_steers():
    script = (
        _PHONE
        + """
        await start();
        await step({control: true});
        get('pad').onpointerdown(point(1, 100));
        get('gripSlider').onpointerdown(point(2, 85));
        const first = await step();
        get('pad').onpointerup(point(1, 100));
        get('gripSlider').onpointermove(point(2, 50));
        const second = await step();
        get('gripSlider').onpointercancel(point(2, 50));
        get('gripSlider').onpointermove(point(2, 15));
        const third = await step();
        console.log(JSON.stringify([first, second, third]));
    """
    )
    first, second, third = _run_page_module('core.js', script, [])
    assert first['position'][0] > 0
    assert first['position'] == second['position'] == third['position']
    assert [sample['buttons'][Button.TRIGGER] for sample in (first, second, third)] == pytest.approx([1, 0.5, 0.5])


@needs_node
def test_tilt_without_an_orientation_at_the_press_waits_for_another_hold():
    result = _run_page_module(
        'core.js',
        _PHONE
        + """
        await start();
        await step({control: true});
        get('tilt').onpointerdown(point(1, 0));
        for (const gamma of [25, 0]) {
          window.dispatchEvent(Object.assign(new Event('deviceorientation'), {beta: 20, gamma}));
        }
        const sample = await step();
        console.log(JSON.stringify(sample.position));
        """,
        [],
    )
    assert result == [0, 0, 0]


@needs_node
def test_tilt_uses_the_angle_of_each_hold_as_neutral_and_stops_on_release():
    script = (
        _PHONE
        + """
        await start();
        await step({control: true});
        const tilt = gamma => window.dispatchEvent(Object.assign(new Event('deviceorientation'), {beta: 20, gamma}));
        tilt(10);
        get('tilt').onpointerdown(point(1, 0));
        const neutral = await step();
        tilt(30);
        const moved = await step({shown_image_count: 2});
        tilt(10);
        const back = await step({shown_image_count: 3});
        get('tilt').onpointerup(point(1, 0));
        tilt(40);
        const stopped = await step();
        get('tilt').onpointerdown(point(2, 0));
        tilt(40);
        const next = await step({shown_image_count: 4});
        console.log(JSON.stringify([neutral, moved, back, stopped, next].map(s => s.position)));
    """
    )
    neutral, moved, back, stopped, next_hold = _run_page_module('core.js', script, [])
    assert neutral == [0, 0, 0]
    assert moved[0] > 0 and moved == back == stopped == next_hold


@needs_node
def test_a_phone_camera_tap_stops_motion_even_while_the_controller_channel_is_busy():
    script = (
        _PHONE
        + """
        await start();
        await step({control: true, shown_image_count: 2});
        get('up').onpointerdown(point(1, 0));
        const requests = [];
        const fetchState = globalThis.fetch;
        globalThis.fetch = async (url, options) => {
          if (options?.method === 'POST') requests.push(JSON.parse(options.body));
          return fetchState();
        };
        const before = sent.length;
        channels.controllers.bufferedAmount = 1;
        await get('nav').children[1].onclick();
        const stopped = get('up').disabled;
        channels.controllers.bufferedAmount = 0;
        await step({shown: 'wrist', shown_image_count: 3});
        await step({shown_image_count: 4});
        const after = sent.slice(before);
        const idle = await step({control: false, shown_image_count: 5});
        console.log(JSON.stringify({requests, stopped, after, idle}));
    """
    )
    result = _run_page_module('core.js', script, [])
    assert result['requests'] == [{command.HEADSET_CAMERA: 'wrist'}]
    assert result['stopped']
    assert result['after'] and all(sample['touch']['image'] is None for sample in result['after'])
    assert result['idle']['presses'][Button.A] == result['idle']['buttons'][Button.A] == 0


@needs_node
@pytest.mark.parametrize('blocked', ['socket', 'controllers'])
def test_a_blocked_connection_gets_no_more_messages_and_no_press_on_recovery(blocked: str):
    script = (
        _PHONE
        + """
        await start();
        let input = '';
        for await (const chunk of process.stdin) input += chunk;
        const blocked = JSON.parse(input) === 'socket' ? socket : channels.controllers;
        const before = sent.length;
        get('btnA').onpointerdown(point(1, 0));
        blocked.bufferedAmount = 4096;
        await step();
        get('btnA').onpointerdown(point(2, 0));
        await step();
        const queued = sent.length - before;
        blocked.bufferedAmount = 0;
        await step();
        const sample = await step({shown_image_count: 2});
        console.log(JSON.stringify({queued, sample}));
    """
    )
    result = _run_page_module('core.js', script, blocked)
    assert result['queued'] == 0
    assert result['sample']['presses'][Button.A] == result['sample']['buttons'][Button.A] == 0


@needs_node
def test_a_lost_controller_channel_releases_touch_and_requires_a_new_press_on_the_socket():
    script = (
        _PHONE
        + """
        await start();
        await step({control: true});
        get('btnA').onpointerdown(point(1, 0));
        channels.controllers.readyState = 'closed';
        const release = await step();
        const waiting = await step({shown_image_count: 2});
        const idle = await step({control: false, shown_image_count: 3});
        get('btnA').onpointerdown(point(2, 0));
        const pressed = await step();
        console.log(JSON.stringify({release, waiting, idle, pressed}));
    """
    )
    result = _run_page_module('core.js', script, [])
    assert result['release'] is None
    assert result['waiting']['touch']['image'] is None
    assert result['idle']['presses'][Button.A] == result['idle']['buttons'][Button.A] == 0
    assert result['pressed']['presses'][Button.A] == result['pressed']['buttons'][Button.A] == 1


@needs_node
def test_a_blur_releases_the_controller_and_cancels_old_touches():
    script = (
        _PHONE
        + """
        await start();
        await step({control: true});
        get('up').onpointerdown(point(1, 0));
        get('gripSlider').onpointerdown(point(2, 85));
        const moving = await step();
        window.dispatchEvent(new Event('blur'));
        const blurred = await step({control: false, touch_grip: moving.buttons[0], shown_image_count: 2});
        window.dispatchEvent(new Event('focus'));
        await step({shown_image_count: 3});
        await step({control: true});
        get('gripSlider').onpointermove(point(2, 15));
        const restored = await step();
        console.log(JSON.stringify({moving, blurred, restored}));
    """
    )
    result = _run_page_module('core.js', script, [])
    assert result['moving']['position'][1] > 0
    assert result['blurred'] is None
    assert result['restored']['touch']['image'] == 3
    assert result['moving'] | {'touch': result['restored']['touch']} == result['restored']


def _bend_quest_trigger(cases: list[dict]) -> list[list[float]]:
    script = """
    const { bendQuestTrigger } = await import(process.argv[1]);
    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    console.log(JSON.stringify(JSON.parse(input).map(c => bendQuestTrigger(c.buttons, c.profiles))));
    """
    return _run_page_module('quest-trigger.js', script, cases)


def _press_counts(frames: list[list[bool]]) -> list[list[int]]:
    """The press counts that the headset page sends for a controller whose buttons are down as in each of ``frames``."""
    script = """
    const { PressCounter } = await import(process.argv[1]);
    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const counter = new PressCounter();
    console.log(JSON.stringify(JSON.parse(input).map(pressed => counter.count(pressed))));
    """
    return _run_page_module('press-count.js', script, frames)


def _buzzes(message: dict) -> list[list]:
    """The buzz that ``buzz`` of the headset page asks for ``message`` of the server of each controller of a session
    with a left controller that has a haptic actuator, and a right controller that has only a vibration actuator."""
    script = """
    const { buzz } = await import(process.argv[1]);
    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const asked = [];
    const left = { hapticActuators: [{ pulse: (value, ms) => asked.push(['left', 'pulse', value, ms]) }] };
    const right = {
      vibrationActuator: { playEffect: (effect, p) => asked.push(['right', effect, p.strongMagnitude, p.duration]) },
    };
    const session = {
      inputSources: [
        { handedness: 'left', gamepad: left }, { handedness: 'right', gamepad: right }, { handedness: 'none' },
      ],
    };
    buzz(session, JSON.parse(input));
    console.log(JSON.stringify(asked));
    """
    return _run_page_module('haptics.js', script, message)


@needs_node
def test_the_headset_page_buzzes_only_the_controllers_that_a_buzz_names_with_the_actuator_that_each_has():
    both = [[webxr.LEFT, 'pulse', 0.8, 80], [webxr.RIGHT, 'dual-rumble', 0.8, 80]]
    assert _buzzes({webxr.BUZZ_FIELD: [webxr.RIGHT]}) == [[webxr.RIGHT, 'dual-rumble', 0.8, 80]]
    assert _buzzes({webxr.BUZZ_FIELD: [webxr.LEFT, webxr.RIGHT]}) == both
    assert _buzzes({webxr.BUZZ_FIELD: []}) == []
    assert _buzzes({webxr.SIGNAL_FIELD: {}}) == []


def _buzzes_of_counts(messages: Sequence[dict | str]) -> list[list]:
    """The buzzes that ``BuzzCounts`` of the headset page asks for, for each of ``messages`` of the server in turn, with
    a left and a right controller that each have a haptic actuator. A message ``'new channel'`` resets it."""
    script = """
    const { BuzzCounts } = await import(process.argv[1]);
    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const pulse = (hand) => ({ hapticActuators: [{ pulse: () => asked.at(-1).push(hand) }] });
    const session = {
      inputSources: [{ handedness: 'left', gamepad: pulse('left') }, { handedness: 'right', gamepad: pulse('right') }],
    };
    const buzzes = new BuzzCounts();
    const asked = [];
    for (const message of JSON.parse(input)) {
      asked.push([]);
      if (message === 'new channel') buzzes.reset();
      else buzzes.take(session, message);
    }
    console.log(JSON.stringify(asked));
    """
    return _run_page_module('haptics.js', script, messages)


@needs_node
def test_the_headset_page_buzzes_a_hand_whose_channel_count_is_above_each_count_before_it():
    def counts(left: int, right: int) -> dict:
        return {webxr.BUZZ_COUNTS_FIELD: {webxr.LEFT: left, webxr.RIGHT: right}}

    # The first counts start the page. The reply of (2, 1) is lost, so (3, 1) buzzes the left hand. The late reply of
    # (2, 1) and a repeat of (3, 1) buzz nothing. A buzz list on the socket still buzzes
    messages = [counts(1, 1), counts(1, 1), counts(3, 1), counts(2, 1), counts(3, 1), counts(3, 2)]
    messages.append({webxr.BUZZ_FIELD: [webxr.LEFT]})
    assert _buzzes_of_counts(messages) == [[], [], [webxr.LEFT], [], [], [webxr.RIGHT], [webxr.LEFT]]


@needs_node
def test_the_headset_page_takes_the_first_counts_of_a_new_channel_as_its_start():
    def counts(left: int, right: int) -> dict:
        return {webxr.BUZZ_COUNTS_FIELD: {webxr.LEFT: left, webxr.RIGHT: right}}

    # The service started again with the new channel, and counts from zero
    messages = [counts(5, 5), counts(6, 5), 'new channel', counts(1, 0), counts(2, 0)]
    assert _buzzes_of_counts(messages) == [[], [webxr.LEFT], [], [], [webxr.LEFT]]


def _trial_cues(steps: Sequence[bool | str]) -> list[list]:
    """The tones and the controller pulses that ``TrialCue`` of the headset page plays for each of ``steps`` in turn, in
    a session with a left and a right controller. A step ``True`` or ``False`` tells whether the trial waits for Ready,
    ``'unlock'`` unlocks the audio, and ``'suspend'`` suspends it."""
    script = """
    const { TrialCue } = await import(process.argv[1]);
    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const played = [];
    class Node { connect(next) { return next; } }
    let audio = null;
    globalThis.AudioContext = class {
      state = 'suspended';
      currentTime = 0;
      destination = new Node();
      constructor() { audio = this; }
      resume() { this.state = 'running'; }
    };
    globalThis.OscillatorNode = class extends Node {
      constructor(audio, options) { super(); this.hz = options.frequency; }
      start() { played.at(-1).push(['tone', this.hz]); }
      stop() {}
    };
    const param = { setValueAtTime() {}, linearRampToValueAtTime() {}, exponentialRampToValueAtTime() {} };
    globalThis.GainNode = class extends Node { gain = param; };
    const pulse = (hand) => ({ hapticActuators: [{ pulse: (value, ms) => played.at(-1).push([hand, value, ms]) }] });
    const session = {
      inputSources: [{ handedness: 'left', gamepad: pulse('left') }, { handedness: 'right', gamepad: pulse('right') }],
    };
    const cue = new TrialCue();
    for (const step of JSON.parse(input)) {
      played.push([]);
      if (step === 'unlock') cue.unlockAudio();
      else if (step === 'suspend') Object.assign(audio, { state: 'suspended', resume() {} });
      else cue.take(session, step);
    }
    console.log(JSON.stringify(played));
    """
    return _run_page_module('trial-cue.js', script, steps)


@needs_node
def test_the_headset_page_plays_two_tones_and_pulses_both_controllers_once_each_time_a_trial_starts_to_wait():
    cue = [['tone', 660], ['tone', 990], [webxr.LEFT, 1.0, 300], [webxr.RIGHT, 1.0, 300]]
    steps = ['unlock', False, True, True, True, False, True]
    assert _trial_cues(steps) == [[], [], cue, [], [], [], cue]


@needs_node
def test_the_headset_page_pulses_the_controllers_with_no_tones_while_its_audio_is_locked_or_suspended():
    pulses = [[webxr.LEFT, 1.0, 300], [webxr.RIGHT, 1.0, 300]]
    assert _trial_cues([True, False, 'unlock', 'suspend', True]) == [pulses, [], [], [], pulses]


def _links_lost(steps: Sequence[tuple[int, bool, bool]]) -> list[bool]:
    """Whether ``ServiceLink`` of the headset page, with a limit of 2000 ms from 0 ms, is lost after each of ``steps``.
    A step gives its time in ms, whether ``/state`` answered and whether the server answers the controller socket."""
    script = """
    const { ServiceLink } = await import(process.argv[1]);
    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const link = new ServiceLink(2000, 0);
    console.log(JSON.stringify(JSON.parse(input).map(([now, answered, socketAnswers]) => {
      if (answered) link.takeAnswer(now);
      link.takeSocket(now, socketAnswers);
      return link.isLostAt(now);
    })));
    """
    return _run_page_module('service-link.js', script, steps)


@needs_node
def test_the_headset_page_shows_no_lost_connection_for_one_slow_state_poll():
    steps = [(500, True, True), (1000, False, True), (1500, True, True), (3499, False, True)]
    assert _links_lost(steps) == [False, False, False, False]


@needs_node
def test_the_headset_page_shows_a_lost_connection_after_2_s_with_no_state_answer_until_the_next_answer():
    steps = [(500, True, True), (2499, False, True), (2500, False, True), (9000, False, True), (9100, True, True)]
    assert _links_lost(steps) == [False, False, True, True, False]


@needs_node
def test_the_headset_page_shows_a_lost_connection_after_2_s_with_no_answer_on_the_socket_until_the_socket_answers():
    steps = [(500, True, True), (1000, True, False), (2499, True, False), (2500, True, False), (2600, True, True)]
    assert _links_lost(steps) == [False, False, False, True, False]


def _messages_of_core(messages: list[dict]) -> list:
    """What ``onMessage`` of ``startXRApp`` gets for each of ``messages`` of the server, before and in the session."""
    script = (
        _XR_SESSION_STAND_INS
        + """
    const { startXRApp } = await import(coreUrl);
    const got = [];
    startXRApp({ onMessage: (gotSession, message) => got.push([gotSession === session, message]) });
    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const deliver = () => {
      for (const message of JSON.parse(input)) {
        for (const listener of socketListeners) listener({ data: JSON.stringify(message) });
      }
    };
    deliver();
    await globalThis.xrButton.onRequestSession();
    await new Promise(resolve => setTimeout(resolve));
    deliver();
    console.log(JSON.stringify(got));
    """
    )
    return _run_page_module('core.js', script, messages)


@needs_node
def test_the_xr_app_passes_each_message_of_the_server_to_its_hook_only_in_the_session():
    messages = [{webxr.BUZZ_FIELD: [webxr.RIGHT]}, {webxr.SIGNAL_FIELD: {}}]
    assert _messages_of_core(messages) == [[True, message] for message in messages]


@needs_node
def test_the_headset_page_counts_each_press_of_a_button_once():
    frames = [[False, False], [True, False], [True, False], [False, True], [True, True], [False, False]]
    assert _press_counts(frames) == [[0, 0], [1, 0], [1, 0], [1, 1], [2, 1], [2, 1]]


class _Channel(StrEnum):
    """The state of the controller channel of the headset page in a frame."""

    OPEN = 'open'
    # The channel holds a message that did not go out
    BUSY = 'busy'
    CLOSED = 'closed'


def _page_packets(frames: list[dict[str, Any]]) -> list[tuple[str, dict] | None]:
    """The path (``'channel'`` or ``'socket'``) and the message that the headset page sends in each of ``frames``, or
    ``None`` for no message. A frame gives the button states and the pose of each hand that has a controller, by hand:
    ``'pose'``, ``'emulated'`` (a grip position that WebXR emulates) or ``'no_grip_pose'``. It gives ``viewer``, false
    when the headset has no pose and the page draws no frame, and the state of the controller channel, a ``_Channel``.

    The frame loop of ``startXRApp`` in ``core.js`` runs each frame, in a fake XR session with a fake socket and a fake
    data channel. The page hooks are those of the headset page."""
    script = (
        _XR_SESSION_STAND_INS
        + """

    const { ControllerChannel, controllerSample, startXRApp } = await import(coreUrl);
    const { CONTROLLER_BUTTONS } = await import('/session-mode.js');
    const { PressCounter, controllerInFrame, countPresses } = await import(new URL('press-count.js', coreUrl));
    const counters = { left: new PressCounter(), right: new PressCounter() };
    const onChannel = [];
    const dataChannel = { readyState: 'open', bufferedAmount: 0, send(text) { onChannel.push(JSON.parse(text)); } };
    const controllerChannel = new ControllerChannel();
    controllerChannel.open({ createDataChannel: () => dataChannel });
    startXRApp({
      controllerChannel,
      readRendered: () => videoView,
      onEveryFrame: ({ session, rendered }) => countPresses(session, counters, rendered),
      onFrame: ({ session, frame, refSpace, everyFrame: presses }) => {
        const controllers = { left: null, right: null };
        for (const inputSource of session.inputSources) {
          const controller = controllerInFrame(inputSource, frame, refSpace, CONTROLLER_BUTTONS);
          if (controller === null) continue;
          const hand = inputSource.handedness;
          controllers[hand] = controllerSample(
            [0, 0, 0], [1, 0, 0, 0], controller.values, presses[hand], counters[hand].pressViews, counters[hand].heldMs
          );
        }
        return controllers;
      },
    });
    await globalThis.xrButton.onRequestSession();
    await new Promise(resolve => setTimeout(resolve));

    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const identity = { position: { x: 0, y: 0, z: 0 }, orientation: { x: 0, y: 0, z: 0, w: 1 } };
    const view = { transform: { matrix: [] }, projectionMatrix: [] };
    let videoView = null;
    const read = JSON.parse(input).map(({ hands, viewer, channel, prompt, ms, visibility = 'visible' }) => {
      if (session.visibilityState !== visibility) {
        session.visibilityState = visibility;
        sessionListeners.visibilitychange?.();
      }
      if (ms !== undefined) globalThis.performance = {now: () => ms};
      videoView = prompt;
      dataChannel.readyState = channel === 'closed' ? 'closed' : 'open';
      dataChannel.bufferedAmount = channel === 'busy' ? 1 : 0;
      session.inputSources = Object.entries(hands).map(([handedness, [pressed]]) => ({
        gamepad: pressed === null ? null : { buttons: pressed.map(down => ({ pressed: down, value: down ? 1 : 0 })) },
        gripSpace: { handedness },
        handedness,
        profiles: [],
      }));
      const before = [onChannel.length, sent.length];
      nextFrame(0, {
        session,
        getViewerPose: () => (viewer ? { views: [view] } : null),
        getPose: space => {
          const pose = hands[space.handedness][1];
          return pose === 'no_grip_pose' ? null : { transform: identity, emulatedPosition: pose === 'emulated' };
        },
      });
      const packets = [
        ...onChannel.slice(before[0]).map(packet => ['channel', packet]),
        ...sent.slice(before[1]).map(packet => ['socket', packet]),
      ];
      if (packets.length > 1) throw new Error('multiple packets per frame');
      return packets[0] ?? null;
    });
    console.log(JSON.stringify(read));
    """
    )
    return [None if sent is None else tuple(sent) for sent in _run_page_module('core.js', script, frames)]


def _frame(
    right: str | None = 'pose',
    left: str | None = None,
    channel: _Channel = _Channel.OPEN,
    pressed: Sequence[bool] = (False,) * 6,
    viewer: bool = True,
) -> dict[str, Any]:
    """A frame of ``_page_packets`` with the pose of each hand that has a controller, and ``pressed`` on the right."""
    hands = {}
    if right is not None:
        hands[webxr.RIGHT] = [list(pressed), right]
    if left is not None:
        hands[webxr.LEFT] = [[False] * 6, left]
    return {'hands': hands, 'viewer': viewer, 'channel': channel}


def _presses_in_frames(frames: list[tuple[list[bool], str]]) -> list[list[int] | str | None]:
    """The press counts that the headset page sends for a right controller in each of ``frames``, or ``None`` for a
    missing right controller and ``'skipped'`` for no packet. Each frame gives the button states and a pose of
    ``_page_packets``, or ``'no_viewer_pose'``."""
    sent = _page_packets([_frame(pose, pressed=pressed, viewer=pose != 'no_viewer_pose') for pressed, pose in frames])
    rights = [None if packet is None else packet[1]['controllers'][webxr.RIGHT] for packet in sent]
    return [
        'skipped' if packet is None else None if right is None else right['presses']
        for packet, right in zip(sent, rights, strict=True)
    ]


class _PageEvent(StrEnum):
    """An event that the headset page gets, after it opens with ``#key=old``"""

    REFUSE = 'refuse'  # the server refuses the key of the last WebSocket
    STORE = 'store'  # another page stores the key ``new``
    FRAGMENT = 'fragment'  # the fragment of the page URL changes to ``#key=new``
    RELOAD = 'reload'  # the browser loads the page again from its URL


def _keys_of_the_headset_page(events: list[_PageEvent]) -> dict:
    """The key of each WebSocket that the headset page opens, the key that it sends to ``/input`` and the stored key,
    after ``events`` in that order.

    ``startXRApp`` in ``core.js`` runs with a fake WebSocket, a fake window, a fake history and a fake local storage."""
    script = (
        _CORE_JS_STAND_INS
        + """
    const sockets = [];
    globalThis.WebSocket = class {
      constructor(url) { this.url = url; sockets.push(this); }
      addEventListener() {}
    };
    let listeners = {};
    globalThis.window = {
      location: { protocol: 'http:', host: 'page', pathname: '/', search: '', hash: '#key=old' },
      addEventListener(type, listener) { listeners[type] = listener; },
    };
    globalThis.history = {
      state: null,
      replaceState(state, unused, url) { window.location.hash = new URL(url, 'http://page').hash; },
    };
    globalThis.document = { getElementById: () => null, createElement: () => ({}), querySelector: () => null };
    const stored = new Map();
    const storage = { getItem: key => stored.get(key) ?? null, setItem: (key, value) => stored.set(key, value) };
    Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true });
    Object.defineProperty(globalThis, 'navigator', { value: {}, configurable: true });

    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    let page = await import(coreUrl);
    page.startXRApp({});
    for (const [index, event] of JSON.parse(input).entries()) {
      if (event === 'refuse') sockets.at(-1).onclose({ code: 1008 });
      if (event === 'store') {
        stored.set('webxr_pairing_key', 'new');
        listeners.storage({ key: 'webxr_pairing_key', newValue: 'new' });
      }
      if (event === 'fragment') {
        window.location.hash = '#key=new';
        listeners.hashchange();
      }
      if (event === 'reload') {
        listeners = {};
        page = await import(`${coreUrl}?load=${index}`);
        page.startXRApp({});
      }
    }
    const key = url => new URL(url, 'http://page').searchParams.get('key');
    console.log(JSON.stringify({
      ws: sockets.map(socket => key(socket.url)),
      input: key(page.withPairingKey('/input')),
      stored: stored.get('webxr_pairing_key') ?? null,
    }));
    """
    )
    return _run_page_module('core.js', script, events)


@needs_node
def test_a_headset_page_that_the_server_refused_connects_again_with_the_key_that_another_page_stores():
    assert _keys_of_the_headset_page([_PageEvent.REFUSE, _PageEvent.STORE]) == {
        'ws': ['old', 'new'],
        'input': 'new',
        'stored': 'new',
    }


@needs_node
@pytest.mark.parametrize('new_key', [_PageEvent.STORE, _PageEvent.FRAGMENT])
def test_a_headset_page_connects_again_with_a_new_key_that_came_before_the_server_refused_its_key(new_key: _PageEvent):
    assert _keys_of_the_headset_page([new_key, _PageEvent.REFUSE]) == {
        'ws': ['old', 'new'],
        'input': 'new',
        'stored': 'new',
    }


@needs_node
def test_a_reload_of_a_headset_page_sends_the_stored_key_and_not_the_key_of_its_first_url():
    events = [_PageEvent.REFUSE, _PageEvent.STORE, _PageEvent.RELOAD]
    assert _keys_of_the_headset_page(events) == {'ws': ['old', 'new', 'new'], 'input': 'new', 'stored': 'new'}


@needs_node
def test_a_paired_headset_page_keeps_its_key_when_another_page_stores_a_key():
    assert _keys_of_the_headset_page([_PageEvent.STORE]) == {'ws': ['old'], 'input': 'old', 'stored': 'new'}


def _server_answers_of_the_headset_page(closes: list[int | None]) -> list[bool]:
    """Whether the server answers the controller socket of the headset page, after the page connects and after each of
    ``closes`` in turn. A close is the close code of the last socket, or ``None`` for an open of the last socket."""
    script = (
        _CORE_JS_STAND_INS
        + """
    const sockets = [];
    globalThis.WebSocket = class {
      static OPEN = 1;
      readyState = 0;
      constructor() { sockets.push(this); }
      addEventListener() {}
    };
    globalThis.window = { location: { protocol: 'http:', host: 'page', hash: '' }, addEventListener() {} };
    globalThis.document = { getElementById: () => null, createElement: () => ({}), querySelector: () => null };
    const storage = { getItem: () => null, setItem() {} };
    Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true });
    Object.defineProperty(globalThis, 'navigator', { value: {}, configurable: true });

    // `core.js` logs each close
    const print = console.log;
    console.log = () => {};

    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const { startXRApp } = await import(coreUrl);
    const app = startXRApp({});
    const answers = [app.serverAnswers];
    for (const code of JSON.parse(input)) {
      const socket = sockets.at(-1);
      if (code === null) {
        socket.readyState = 1;
      } else {
        socket.readyState = 3;
        socket.onclose({ code });
      }
      answers.push(app.serverAnswers);
    }
    print(JSON.stringify(answers));
    """
    )
    return _run_page_module('core.js', script, closes)


@needs_node
def test_the_server_answers_the_headset_page_while_its_socket_is_open_or_after_it_refused_the_key():
    assert _server_answers_of_the_headset_page([None, 1006]) == [False, True, False]
    assert _server_answers_of_the_headset_page([1008]) == [False, True]


@needs_node
def test_the_headset_page_knows_that_another_page_has_control_until_the_service_says_otherwise_or_the_socket_closes():
    script = (
        _CORE_JS_STAND_INS
        + """
    let onMessage, socket;
    globalThis.WebSocket = class {
      constructor() { socket = this; }
      addEventListener(type, listener) { if (type === 'message') onMessage = listener; }
    };
    globalThis.window = { location: { protocol: 'http:', host: 'page', hash: '' }, addEventListener() {} };
    globalThis.document = { getElementById: () => null, createElement: () => ({}), querySelector: () => null };
    const storage = { getItem: () => null, setItem() {} };
    Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true });
    Object.defineProperty(globalThis, 'navigator', { value: {}, configurable: true });
    // The page connects again at once
    globalThis.setTimeout = connect => connect();
    // `core.js` logs each close
    const print = console.log;
    console.log = () => {};

    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const { startXRApp } = await import(coreUrl);
    const app = startXRApp({});
    const seen = [app.isViewer];
    for (const message of JSON.parse(input)) {
      if (message === null) socket.onclose({ code: 1006 });
      else onMessage({ data: JSON.stringify(message) });
      seen.push(app.isViewer);
    }
    print(JSON.stringify(seen));
    """
    )
    viewer, free = {webxr.VIEWER_FIELD: True}, {webxr.VIEWER_FIELD: False}
    # None is a close of the socket
    messages = [viewer, {webxr.BUZZ_FIELD: [webxr.RIGHT]}, free, viewer, None]
    assert _run_page_module('core.js', script, messages) == [False, True, True, False, True, False]


def _video_streams_at_each_close() -> list[str | None]:
    """The stream that the video element of the headset page holds when the page closes each of its video connections.
    The page gets the track of its first connection and then connects again, as it does when the video is lost."""
    script = """
    const { WebRTCVideo } = await import(process.argv[1]);
    const video = { srcObject: null, play: async () => {}, requestVideoFrameCallback() {} };
    const connections = [];
    const heldAtClose = [];
    globalThis.RTCRtpReceiver = {};
    globalThis.MediaStream = class { constructor([track]) { this.id = `stream of ${track.id}`; } };
    globalThis.RTCPeerConnection = class {
      constructor() { this.id = `connection ${connections.push(this)}`; }
      addTransceiver() { return {}; }
      createDataChannel() { return {}; }
      createOffer() { return new Promise(() => {}); }
      close() { heldAtClose.push(video.srcObject?.id ?? null); }
    };
    const rtc = new WebRTCVideo({ isReady: true, iceServers: [], send() {} }, video, { open() {} });
    connections[0].ontrack({ track: { id: connections[0].id } });
    rtc.connect();
    rtc.close();
    console.log(JSON.stringify(heldAtClose));
    """
    return _run_page_module('webrtc-video.js', script, [])


def _ice_servers_of_each_video_connection(video_first: bool) -> list:
    """The ICE servers of each peer connection that the headset page makes for its video on a socket whose service
    sends ICE servers, then an answer. ``video_first`` makes the video before the socket opens, else after the servers
    come."""
    script = (
        _CORE_JS_STAND_INS
        + """
    const { ControllerChannel, SocketSignaling } = await import(coreUrl);
    const { WebRTCVideo } = await import(new URL('webrtc-video.js', coreUrl));
    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const videoFirst = JSON.parse(input);
    const controllerChannel = new ControllerChannel();
    const made = [];
    globalThis.WebSocket = class { static OPEN = 1; readyState = 1; send() {} };
    globalThis.RTCRtpReceiver = {};
    globalThis.RTCPeerConnection = class {
      constructor(configuration) { made.push(configuration?.iceServers); }
      addTransceiver() { return {}; }
      createDataChannel() { return {}; }
      createOffer() { return new Promise(() => {}); }
      setRemoteDescription() { return new Promise(() => {}); }
      close() {}
    };
    const video = { srcObject: null, requestVideoFrameCallback() {} };
    const signaling = new SocketSignaling();
    const socket = new WebSocket();
    signaling.attach(socket);
    const deliver = message => socket.onmessage({ data: JSON.stringify({ webrtc: message }) });
    let rtc = videoFirst ? new WebRTCVideo(signaling, video, controllerChannel) : null;
    made.push('before the servers');
    deliver({ type: 'ice_servers', iceServers: [{ urls: ['turn:turn.example.org:3478'], username: 'u' }] });
    rtc ??= new WebRTCVideo(signaling, video, controllerChannel);
    deliver({ type: 'answer', id: 1, sdp: '' });
    rtc.close();
    console.log(JSON.stringify(made));
    """
    )
    return _run_page_module('core.js', script, video_first)


@needs_node
@pytest.mark.parametrize('video_first', [True, False])
def test_the_headset_page_makes_its_video_connection_only_with_the_ice_servers_that_the_service_sent(video_first: bool):
    servers = [{'urls': ['turn:turn.example.org:3478'], 'username': 'u'}]
    assert _ice_servers_of_each_video_connection(video_first) == ['before the servers', servers]


class _ChannelStep(StrEnum):
    """A step of the controller channel of the newest video connection of the headset page"""

    FRAME = 'frame'  # the page draws a frame, in which it sends a controller message
    OPEN = 'open'  # the channel opens
    CLOSE = 'close'  # the channel closes, as it does when the video connection fails
    BUSY = 'busy'  # a message that the page sent waits in the channel to go out
    FREE = 'free'  # the channel holds no message
    CONNECT = 'connect'  # the page makes a new video connection, as it does when the video is lost


def _controller_channels(steps: list[_ChannelStep]) -> dict:
    """For each ``FRAME`` of ``steps``, the number of the video connection on whose controller channel the headset page
    sent a controller message, ``SOCKET`` for a message on ``/ws``, or ``None``. Also the options of the controller
    channels, and what ``onMessage`` gets for a buzz of the service on the channel of the newest connection.

    ``startXRApp`` in ``core.js`` runs with a fake socket and a fake XR session, and ``WebRTCVideo`` with fake peer
    connections."""
    script = (
        _XR_SESSION_STAND_INS
        + """
    const { ControllerChannel, controllerSample, startXRApp } = await import(coreUrl);
    const { WebRTCVideo } = await import(new URL('webrtc-video.js', coreUrl));
    const channels = [];
    globalThis.RTCRtpReceiver = {};
    globalThis.RTCPeerConnection = class {
      addTransceiver() { return {}; }
      createDataChannel(label, options) {
        const channel = { options, readyState: 'connecting', bufferedAmount: 0, sent: 0, send() { this.sent++; } };
        if (label === 'controllers') channels.push(channel);
        return channel;
      }
      createOffer() { return new Promise(() => {}); }
      close() {}
    };
    const controllerChannel = new ControllerChannel();
    const got = [];
    const right = controllerSample([0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]);
    startXRApp({
      controllerChannel, onMessage: (_, message) => got.push(message), onFrame: () => ({ left: null, right }),
    });
    await globalThis.xrButton.onRequestSession();
    await new Promise(resolve => setTimeout(resolve));
    const video = { srcObject: null, requestVideoFrameCallback() {} };
    const rtc = new WebRTCVideo({ isReady: true, iceServers: [], send() {} }, video, controllerChannel);

    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const view = { transform: { matrix: [] }, projectionMatrix: [] };
    const sentOn = [];
    for (const step of JSON.parse(input)) {
      const newest = channels.at(-1);
      if (step === 'open') newest.readyState = 'open';
      if (step === 'close') newest.readyState = 'closed';
      if (step === 'busy') newest.bufferedAmount = 100;
      if (step === 'free') newest.bufferedAmount = 0;
      if (step === 'connect') rtc.connect();
      if (step !== 'frame') continue;
      const before = channels.map(channel => channel.sent);
      const socketBefore = sent.length;
      nextFrame(0, { session, getViewerPose: () => ({ views: [view] }) });
      const index = channels.findIndex((channel, i) => channel.sent > before[i]);
      sentOn.push(sent.length > socketBefore ? 'socket' : index === -1 ? null : index + 1);
    }
    channels.at(-1).onmessage({ data: JSON.stringify({ buzz: ['right'] }) });
    rtc.close();
    console.log(JSON.stringify({ sentOn, options: channels.map(channel => channel.options), got }));
    """
    )
    return _run_page_module('core.js', script, steps)


# The mark of a controller message that the headset page sent on ``/ws``
SOCKET = 'socket'


@needs_node
def test_the_headset_page_sends_each_controller_message_on_the_open_controller_channel_of_its_newest_video_else_on_ws():
    step = _ChannelStep
    steps = [step.FRAME, step.OPEN, step.FRAME, step.BUSY, step.FRAME, step.FREE, step.FRAME]
    steps += [step.CLOSE, step.FRAME, step.CONNECT, step.FRAME, step.OPEN, step.FRAME]
    unordered = {'ordered': False, 'maxRetransmits': 0}
    # A busy channel drops the message, so the controller messages do not wait behind it on `/ws`
    assert _controller_channels(steps) == {
        'sentOn': [SOCKET, 1, None, 1, SOCKET, SOCKET, 2],
        'options': [unordered, unordered],
        'got': [{webxr.BUZZ_FIELD: [webxr.RIGHT]}],
    }


@needs_node
def test_the_headset_page_takes_the_stream_off_its_video_before_it_closes_the_connection_of_the_stream():
    # The ended track of a closed connection gives the video one black frame, and the plane shows it until the next
    # connection sends a frame. With no stream, the plane keeps the last frame.
    assert _video_streams_at_each_close() == [None, None]


_VIDEO_TIMING = """
    const { WebRTCVideo } = await import(process.argv[1]);
    let show;
    let channel;
    globalThis.RTCRtpReceiver = {};
    globalThis.RTCPeerConnection = class {
      addTransceiver() { return {}; }
      createDataChannel() { return channel = {}; }
      createOffer() { return new Promise(() => {}); }
      close() {}
    };
    const video = { requestVideoFrameCallback(callback) { show = callback; } };
    const rtc = new WebRTCVideo({ isReady: true, iceServers: [], send() {} }, video, { open() {} });
    const timing = rtc.timing;
    const receive = data => channel.onmessage({data: JSON.stringify(data)});
    const samples = [];
    const sample = () => samples.push([timing.shownImage, timing.shownButtonView]);
    const display = ticks => show(0, {presentationTime: performance.now(), rtpTimestamp: (ticks + 175) >>> 0});
    receive({pong: performance.now(), service_ms: 10});
"""


@needs_node
def test_the_video_keeps_the_prompt_on_the_displayed_frame_separate_from_the_camera_image():
    script = (
        _VIDEO_TIMING
        + """
    for (const frame of [650, 3400, 6345, 9100]) {
      receive({frame, rtp: frame + 175, image: 81, button_view: 4});
      display(frame);
    }
    sample();
    receive({frame: 12200, rtp: 12375, image: 81, button_view: 5});
    sample();
    display(12200);
    sample();
    display(15501);
    sample();
    receive({frame: 15501, rtp: 15676, image: 82, button_view: 0});
    sample();
    receive({frame: 18111, rtp: 18286, image: 83});
    display(18111);
    sample();
    rtc.close();
    sample();
    console.log(JSON.stringify(samples));
    """
    )
    assert _run_page_module('webrtc-video.js', script, []) == [
        [81, 4],
        [81, 4],
        [81, 5],
        [None, None],
        [82, 0],
        [83, None],
        [None, None],
    ]


@needs_node
def test_video_timing_cannot_authorize_the_following_frame_when_the_first_stamp_is_lost():
    script = (
        _VIDEO_TIMING
        + """
    // The first stamp is missing. Each message describes the frame after the one on screen.
    for (const frame of [12000, 15000, 18000]) {
      receive({frame, image: frame, button_view: frame === 18000 ? 9 : 8});
      display(frame - 3000);
    }
    sample();
    // An exact stamp may arrive before or after the display. A future approval never applies early.
    receive({frame: 18000, rtp: 18175, image: 99, button_view: 9});
    sample();
    receive({frame: 15000, rtp: 15175, image: 98, button_view: 8});
    sample();
    display(18000);
    sample();
    rtc.close();
    console.log(JSON.stringify(samples));
    """
    )
    assert _run_page_module('webrtc-video.js', script, []) == [[None, None], [None, None], [98, 8], [99, 9]]


def _video_report(selected: str | None) -> VideoReport:
    """The report that the headset page sends on its timing channel when ``getStats`` gives the stats of a video
    that came over a relay, and of two nominated pairs: a direct pair, then a relay pair. ``selected`` names the pair
    that the transport selected, or ``None`` for no transport."""
    script = """
    const { WebRTCVideo } = await import(process.argv[1]);
    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const selected = JSON.parse(input);
    const stats = new Map([
      ['in', { type: 'inbound-rtp', kind: 'video', keyFramesDecoded: 75, freezeCount: 22, totalFreezesDuration: 9.7,
               packetsLost: 168, nackCount: 145, pliCount: 2 }],
      ['direct', { type: 'candidate-pair', id: 'direct', nominated: true, state: 'succeeded',
                   currentRoundTripTime: 0.093, localCandidateId: 'srflx' }],
      ['relay', { type: 'candidate-pair', id: 'relay', nominated: true, state: 'succeeded',
                  currentRoundTripTime: 0.181, localCandidateId: 'turn' }],
      ['srflx', { type: 'local-candidate', id: 'srflx', candidateType: 'srflx' }],
      ['turn', { type: 'local-candidate', id: 'turn', candidateType: 'relay', relayProtocol: 'udp' }],
    ]);
    if (selected !== null) stats.set('transport', { type: 'transport', selectedCandidatePairId: selected });
    const sent = [];
    globalThis.RTCRtpReceiver = {};
    globalThis.RTCPeerConnection = class {
      addTransceiver() { return {}; }
      createDataChannel() { return { readyState: 'open', send: message => sent.push(JSON.parse(message)) }; }
      createOffer() { return new Promise(() => {}); }
      getStats() { return Promise.resolve(stats); }
      close() {}
    };
    const video = { srcObject: null, requestVideoFrameCallback() {} };
    const rtc = new WebRTCVideo({ isReady: true, iceServers: [], send() {} }, video, { open() {} });
    await rtc.timing.report();
    rtc.close();
    console.log(JSON.stringify(sent.at(-1).report));
    """
    return VideoReport.model_validate(_run_page_module('webrtc-video.js', script, selected))


@needs_node
@pytest.mark.parametrize(
    'selected, rtt_ms, path', [('direct', 93, 'srflx'), ('relay', 181, 'relay udp'), (None, None, None)]
)
def test_the_headset_page_reports_the_rtt_and_the_path_of_the_candidate_pair_that_its_transport_selected(
    selected: str | None, rtt_ms: int | None, path: str | None
):
    report = _video_report(selected)
    assert (report.rtt_ms, report.path) == (pytest.approx(rtt_ms), path)


@needs_node
def test_the_headset_page_reports_the_keyframes_and_the_freezes_of_its_video_since_the_connect():
    report = _video_report('relay')
    assert (report.keyframes, report.freezes, report.freeze_ms) == (75, 22, 9700)


def _planes_after_each(steps: list[dict]) -> list[list[dict]]:
    """The place, the size, the three.js layer and the video columns of each shown plane of the video panel of the
    headset page after each of ``steps``. A step is ``{'head': <viewer pose>}`` for a frame, ``{'recenter': True}`` for
    a recenter, or ``{'video': [width, height]}`` for a video of a new size. A step can also carry ``{'origin':
    <name>}``, the reference space of its frame, before the head, and ``{'reset': <name>}``, a reset of that space
    before the frame. Before the head, ``{'stereo': <layout or None>, 'camera': <name>}`` sets the stereo layout of the
    camera (see ``setStereo``), and ``{'tilt': <steps>}`` tilts the stereo panel. After the head, ``{'notice': <text or
    None>}`` shows a notice. ``depth`` is the place of a plane along the normal of the panel, toward the head.

    A step ``{'xr_frame': {'session': <name>, 'three': <name>, 'presenting': <bool>, 'head': <viewer pose>}}`` is a
    frame of the headset page: the frame of the session whose space is ``session``, with a fake three.js that holds the
    space ``three``. The frame gives the head only in the space of its own session."""
    script = """
    const { WebXRVideoPlayer } = await import(process.argv[1]);
    // The player logs its steps; the output is only the panels
    const print = console.log;
    console.log = () => {};
    const vector = (x, y, z) => ({ x, y, z, set(x, y, z) { Object.assign(this, { x, y, z }); } });
    const turn = () => ({ x: 0, y: 0, z: 0, w: 1, set(x, y, z, w) { Object.assign(this, { x, y, z, w }); } });
    class Object3D {
      position = vector(0, 0, 0); quaternion = turn(); scale = vector(1, 1, 1); visible = true; children = [];
      layers = { layer: 0, set(layer) { this.layer = layer; } };
      constructor(geometry, material) { Object.assign(this, { geometry, material }); }
      add(...children) { for (const child of children) { child.parent = this; this.children.push(child); } }
      remove(child) { this.children = this.children.filter(other => other !== child); }
    }
    class Mesh extends Object3D {}
    // The UV x of the corners of a three.js plane: top left, top right, bottom left, bottom right
    const uv = () => ({ count: 4, x: [0, 1, 0, 1], setX(i, x) { this.x[i] = x; } });
    class PlaneGeometry {
      constructor(width, height) { Object.assign(this, { width, height, attributes: { uv: uv() } }); }
      dispose() {}
    }
    const stored = new Map();
    globalThis.localStorage = {
      getItem: key => stored.get(key) ?? null,
      setItem: (key, value) => stored.set(key, value),
    };
    class Part { constructor(parameters) { Object.assign(this, parameters); } dispose() {} }
    class CanvasTexture { constructor(image) { this.image = image; } }
    globalThis.THREE = {
      VideoTexture: Part, ShaderMaterial: Part, MeshBasicMaterial: Part, CanvasTexture, PlaneGeometry, Mesh,
      Group: Object3D,
    };
    const listeners = {};
    const video = { videoWidth: 0, videoHeight: 0, addEventListener(type, listener) { listeners[type] = listener; } };
    const context = { fillRect() {}, fillText() {}, measureText: text => ({ width: 20 * text.length }) };
    const canvas = { getContext: () => context };
    globalThis.document = { createElement: tag => (tag === 'canvas' ? canvas : video) };
    globalThis.RTCRtpReceiver = {};
    const scene = new Object3D();
    const player = new WebXRVideoPlayer();
    await player.init(scene, { isReady: false, iceServers: null, send() {} });

    // The pose and the size in the scene of a mesh
    const multiply = (a, b) => ({
      w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
      x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
      y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
      z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    });
    const rotate = (q, v) => {
      const { x, y, z } = multiply(multiply(q, { w: 0, ...v }), { w: q.w, x: -q.x, y: -q.y, z: -q.z });
      return { x, y, z };
    };
    const inScene = (node) => {
      if (node.parent === scene) return { p: node.position, q: node.quaternion, s: node.scale };
      const up = inScene(node.parent);
      const local = { x: up.s.x * node.position.x, y: up.s.y * node.position.y, z: up.s.z * node.position.z };
      const moved = rotate(up.q, local);
      return {
        p: { x: up.p.x + moved.x, y: up.p.y + moved.y, z: up.p.z + moved.z },
        q: multiply(up.q, node.quaternion),
        s: { x: up.s.x * node.scale.x, y: up.s.y * node.scale.y, z: up.s.z * node.scale.z },
      };
    };
    const shown = (node) => {
      if (!node.visible) return [];
      return [...(node instanceof Mesh ? [node] : []), ...node.children.flatMap(shown)];
    };

    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const spaces = {};
    const space = name => (spaces[name] ??= {
      listeners: {}, addEventListener(type, listener) { this.listeners[type] = listener; },
    });
    const panels = JSON.parse(input).map(step => {
      if (step.reset) space(step.reset).listeners.reset();
      if (step.origin) player.followOrigin(space(step.origin));
      if ('stereo' in step) player.setStereo(step.stereo, step.camera);
      if (step.tilt) player.tilt(step.tilt);
      if (step.head) player.update(step.head);
      if (step.xr_frame) {
        const { session, three, presenting, head } = step.xr_frame;
        const xr = { isPresenting: presenting, getReferenceSpace: () => space(three) };
        const frame = {
          getViewerPose(refSpace) {
            if (refSpace !== space(session)) throw new Error('The space is not of the session of the frame');
            return head;
          },
        };
        player.placeInFrame(xr, frame);
      }
      if (step.recenter) player.recenter();
      if ('notice' in step) player.showNotice(step.notice);
      if (step.video) {
        [video.videoWidth, video.videoHeight] = step.video;
        listeners.resize();
      }
      return shown(scene).map(mesh => {
        const { p, q, s } = inScene(mesh);
        return {
          position: [p.x, p.y, p.z],
          orientation: [q.x, q.y, q.z, q.w],
          width: mesh.geometry.width * s.x,
          height: mesh.geometry.height * s.y,
          layer: mesh.layers.layer,
          columns: mesh.geometry.attributes.uv.x.slice(0, 2),
          depth: mesh.position.z,
        };
      });
    });
    player.dispose();
    print(JSON.stringify(panels));
    """
    return _run_page_module('video-player.js', script, steps)


def _panel_after_each(steps: list[dict]) -> list[dict]:
    """The one shown plane of the video panel of the headset page after each of ``steps``, as ``_planes_after_each``."""
    return [plane for [plane] in _planes_after_each(steps)]


def _head(
    position: tuple[float, float, float],
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    eye_spacing: float | None = None,
) -> dict:
    """A viewer pose at ``position``, turned by ``yaw`` degrees to the left, then by ``pitch`` degrees up, then by
    ``roll`` degrees to the left about the line of view. With no turn it looks along minus z. Its views are a left eye
    and a right eye ``eye_spacing`` meters apart on the right axis of the head, or for ``None`` one view at the head."""
    turn = geom.Rotation.from_rotvec(np.array([0, np.radians(yaw), 0]))
    rotation = turn * geom.Rotation.from_rotvec(np.array([np.radians(pitch), 0, 0]))
    rotation = rotation * geom.Rotation.from_rotvec(np.array([0, 0, np.radians(roll)]))
    x, y, z, w = rotation.as_quat_xyzw
    orientation = {'x': x, 'y': y, 'z': z, 'w': w}

    def view(eye: str, right_m: float) -> dict:
        place = np.asarray(position) + rotation(np.array([right_m, 0.0, 0.0]))
        return {'eye': eye, 'transform': {'position': dict(zip('xyz', place, strict=True)), 'orientation': orientation}}

    views = (
        [view('none', 0.0)] if eye_spacing is None else [view('left', -eye_spacing / 2), view('right', eye_spacing / 2)]
    )
    return {
        'transform': {'position': dict(zip('xyz', position, strict=True)), 'orientation': orientation},
        'views': views,
    }


def _in_front(position: tuple[float, float, float], yaw: float, pitch: float = 0.0, right_m: float = 0.0) -> dict:
    """The place of a panel 2 m along the view of a head at ``position`` that looks ``yaw`` degrees to the left and
    ``pitch`` degrees up, moved ``right_m`` meters to its right. The panel faces the head, with its top edge level."""
    yaw, pitch = np.radians(yaw), np.radians(pitch)
    x, y, z = position
    cy, sy, cp, sp = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    return {
        'position': pytest.approx(
            [
                x - 2 * np.cos(pitch) * np.sin(yaw) + right_m * np.cos(yaw),
                y + 2 * np.sin(pitch),
                z - 2 * np.cos(pitch) * np.cos(yaw) - right_m * np.sin(yaw),
            ],
            abs=1e-9,
        ),
        'orientation': pytest.approx([cy * sp, sy * cp, -sy * sp, cy * cp], abs=1e-9),
    }


def _place(panel: dict) -> dict:
    return {'position': panel['position'], 'orientation': panel['orientation']}


@needs_node
def test_the_visible_prompt_follows_the_rendered_eye_planes_and_disappears_until_recentered():
    script = """
    const {readFileSync} = await import('node:fs');
    const {runInThisContext} = await import('node:vm');
    const url = process.argv[1];
    runInThisContext(readFileSync(new URL('three.min.js', url), 'utf8'));
    const {WebXRVideoPlayer, PANEL_MODE} = await import(url);
    const scene = new THREE.Scene();
    const player = new WebXRVideoPlayer();
    globalThis.document = {createElement: () => new EventTarget()};
    globalThis.setInterval = () => {};
    const log = console.log;
    console.log = () => {};
    await player.init(scene, {}, {});
    console.log = log;
    player.rtc.timing = {shownButtonView: 42};
    Object.assign(player.video, {videoWidth: 960, videoHeight: 240});
    player.fitPlane();
    const eyes = [1, 2].map(layer => {
      const eye = new THREE.PerspectiveCamera(96, 1, 0.1, 10);
      eye.layers.enable(layer);
      eye.position.x = layer === 1 ? -0.032 : 0.032;
      eye.updateMatrixWorld();
      return eye;
    });
    const head = {
      transform: {position: new THREE.Vector3(), orientation: new THREE.Quaternion()},
      views: eyes.map((eye, i) => ({eye: i ? 'right' : 'left', transform: {position: eye.position}}))
    };
    const found = [];
    const check = () => {
      scene.updateMatrixWorld(true);
      found.push(player.displayedPrompt(eyes));
    };
    check();
    player.update(head);
    check();
    player.notice = {visible: true};
    const obscured = player.displayedPrompt(eyes);
    player.notice.visible = false;
    const restored = player.displayedPrompt(eyes);
    player.notice = null;
    player.videoGroup.position.z = 2;
    check();
    player.videoGroup.position.set(0, 2.2, -2);
    check();
    player.recenter();
    check();
    player.update(head);
    check();
    player.setStereo({eyeWidth: 320, eyeHeight: 240, hfovDeg: 90, pitchDeg: 0}, 'stereo');
    player.update(head);
    check();
    eyes.forEach(eye => eye.layers.set(0));
    check();
    eyes[1].layers.enable(2);
    check();
    // Only the top and centre remain in view when the wearer looks above the panel.
    eyes.forEach(eye => {
      eye.rotation.x = THREE.MathUtils.degToRad(38);
      eye.updateMatrixWorld();
    });
    check();
    eyes.forEach(eye => {
      eye.rotation.x = 0;
      eye.updateMatrixWorld();
    });
    check();
    player.mode = PANEL_MODE.HIDDEN;
    player.applyMode();
    check();
    console.log(JSON.stringify([obscured, restored, ...found]));
    """
    assert _run_page_module('video-player.js', script, []) == [
        None,
        42,
        None,
        42,
        None,
        None,
        None,
        42,
        42,
        None,
        42,
        None,
        42,
        None,
    ]


@needs_node
def test_the_headset_panel_moves_in_front_of_the_head_at_a_new_reference_space_and_at_a_reset_of_the_space():
    first, second, third = (0, 1.6, 0), (0.5, 1.5, 0.3), (-0.4, 1.7, 1.0)
    steps = [
        {'origin': 'a', 'head': _head(first)},
        {'origin': 'a', 'head': _head(second, yaw=60)},
        {'reset': 'a', 'origin': 'a', 'head': _head(second, yaw=60)},
        {'origin': 'b', 'head': _head(third, yaw=-45)},
    ]
    places = [_place(panel) for panel in _panel_after_each(steps)]
    assert places == [_in_front(first, 0), _in_front(first, 0), _in_front(second, 60), _in_front(third, -45)]


@needs_node
def test_the_headset_panel_waits_for_three_js_to_present_a_new_session_before_it_moves():
    first, second = (0, 1.6, 0), (0.5, 1.5, 0.3)
    steps = [
        {'xr_frame': {'session': 'a', 'three': 'a', 'presenting': True, 'head': _head(first)}},
        # three.js keeps the space of the earlier session until the space of the new session arrives
        {'xr_frame': {'session': 'b', 'three': 'a', 'presenting': False, 'head': _head(second, yaw=60)}},
        {'xr_frame': {'session': 'b', 'three': 'b', 'presenting': True, 'head': _head(second, yaw=60)}},
    ]
    places = [_place(panel) for panel in _panel_after_each(steps)]
    assert places == [_in_front(first, 0), _in_front(first, 0), _in_front(second, 60)]


@needs_node
def test_the_headset_panel_centre_is_2_m_along_the_view_of_a_head_that_looks_down():
    [panel] = _panel_after_each([{'head': _head((0, 1.6, 0), pitch=-30)}])
    assert panel['position'] == pytest.approx([0, 0.6, -np.sqrt(3)], abs=1e-9)
    assert panel['orientation'] == pytest.approx([np.sin(np.radians(-15)), 0, 0, np.cos(np.radians(-15))], abs=1e-9)


@needs_node
def test_the_headset_panel_keeps_its_place_in_the_room_while_the_head_moves():
    steps = [{'head': _head((0, 1.6, 0), pitch=-30)}, {'head': _head((0.3, 1.5, 0.2), yaw=70, pitch=20)}]
    assert [_place(panel) for panel in _panel_after_each(steps)] == [_in_front((0, 1.6, 0), 0, -30)] * 2


@needs_node
@pytest.mark.parametrize(('yaw', 'pitch'), [(90, -30), (-135, 0), (-45, 40), (30, -90), (30, 90)])
def test_a_recenter_puts_the_headset_panel_on_the_view_of_the_head(yaw: int, pitch: int):
    head = (1.0, 1.2, 0.5)
    steps = [{'head': _head((0, 1.6, 0))}, {'recenter': True}, {'head': _head(head, yaw=yaw, pitch=pitch)}]
    assert _place(_panel_after_each(steps)[-1]) == _in_front(head, yaw, pitch)


@needs_node
def test_the_headset_panel_keeps_its_top_edge_level_for_a_head_that_leans_to_a_side():
    head = (0.2, 1.5, -0.1)
    [panel] = _panel_after_each([{'head': _head(head, yaw=20, pitch=-30, roll=25)}])
    assert _place(panel) == _in_front(head, 20, -30)


@needs_node
@pytest.mark.parametrize('video', [[640, 480], [960, 480]])
def test_the_headset_panel_is_50_degrees_wide_with_the_aspect_of_the_video(video: list[int]):
    head = (0, 1.6, 0)
    [_, panel] = _panel_after_each([{'head': _head(head)}, {'video': video}])
    distance = np.linalg.norm(np.subtract(panel['position'], head))
    assert np.degrees(2 * np.arctan(panel['width'] / 2 / distance)) == pytest.approx(50)
    assert panel['width'] / panel['height'] == pytest.approx(video[0] / video[1])


# The stereo layout of a camera whose eyes are 1280 x 720 px and 90 degrees wide, pitched 30 degrees down
STEREO = {'eyeWidth': 1280, 'eyeHeight': 720, 'hfovDeg': 90, 'pitchDeg': 30}


@needs_node
def test_a_switch_between_mono_cameras_keeps_the_headset_panel_in_its_place():
    head = (0, 1.6, 0)
    steps = [
        {'stereo': None, 'camera': 'top', 'head': _head(head)},
        {'stereo': None, 'camera': 'wrist', 'head': _head(head, yaw=40)},
    ]
    assert [_place(panel) for panel in _panel_after_each(steps)] == [_in_front(head, 0)] * 2


@needs_node
@pytest.mark.parametrize('eye_spacing', [0.064, None])
@pytest.mark.parametrize('roll', [0, 25, 90])
def test_a_stereo_video_shows_each_eye_its_half_with_the_field_of_view_of_the_camera_20_degrees_below_the_horizontal(
    eye_spacing: float | None, roll: float
):
    head = (0, 1.6, 0)
    viewer = _head(head, yaw=30, pitch=10, roll=roll, eye_spacing=eye_spacing)
    steps = [{'video': [2560, 720]}, {'stereo': STEREO, 'camera': 'head', 'head': viewer}]
    left, right = _planes_after_each(steps)[-1]
    assert (left['layer'], left['columns']) == (1, [0, 0.5])
    assert (right['layer'], right['columns']) == (2, [0.5, 1])
    # Each eye plane is moved from the centre of the panel as its eye is from the middle of the eyes, also for a head
    # that leans to a side, so the rays of the two eyes to a pixel and its pair are parallel
    eyes = {view['eye']: np.array([view['transform']['position'][a] for a in 'xyz']) for view in viewer['views']}
    half = (eyes['right'] - eyes['left']) / 2 if eye_spacing is not None else np.zeros(3)
    panel = _in_front(head, 30, -20)
    centre = np.array(panel['position'].expected)
    for plane, sign in ((left, -1), (right, 1)):
        assert plane['orientation'] == panel['orientation']
        assert plane['position'] == pytest.approx((centre + sign * half).tolist(), abs=1e-9)
    for eye in (left, right):
        # 90 degrees wide at 2 m, with the aspect of one eye
        assert (eye['width'], eye['height']) == pytest.approx((4, 2.25))


@needs_node
def test_the_notice_shows_in_front_of_both_eye_planes_for_a_head_that_leans_to_a_side():
    viewer = _head((0, 1.6, 0), pitch=10, roll=90, eye_spacing=0.064)
    steps = [{'video': [2560, 720]}, {'stereo': STEREO, 'camera': 'head', 'head': viewer, 'notice': 'Connection lost'}]
    left, right, notice = _planes_after_each(steps)[-1]
    assert max(left['depth'], right['depth']) > 0.005
    assert notice['depth'] > max(left['depth'], right['depth'])


@needs_node
def test_the_columns_beyond_two_eyes_show_to_both_eyes_beside_the_stereo_panel():
    head = (0, 1.6, 0)
    steps = [{'video': [3000, 720]}, {'stereo': STEREO, 'camera': 'head', 'head': _head(head, eye_spacing=0.064)}]
    left, right, rest = _planes_after_each(steps)[-1]
    assert (left['columns'], right['columns']) == ([0, 1280 / 3000], [1280 / 3000, 2560 / 3000])
    assert (rest['layer'], rest['columns']) == (0, [2560 / 3000, 1])
    assert (rest['width'], rest['height']) == pytest.approx((2.25 * 440 / 720, 2.25))
    centre = np.array(right['position']) + [(4 + rest['width']) / 2, 0, 0]
    assert rest['position'] == pytest.approx(centre.tolist())


@needs_node
def test_a_video_narrower_than_two_eyes_shows_on_one_plane():
    head = (0, 1.6, 0)
    steps = [{'video': [1280, 720]}, {'stereo': STEREO, 'camera': 'head', 'head': _head(head, eye_spacing=0.064)}]
    [plane] = _planes_after_each(steps)[-1]
    assert (plane['layer'], plane['columns']) == (0, [0, 1])
    assert _place(plane) == _in_front(head, 0, -20)


@needs_node
def test_a_stereo_panel_tilts_by_5_degrees_a_step_within_the_camera_pitch_and_keeps_the_tilt_of_each_camera():
    head = (0, 1.6, 0)
    steps = [
        {'video': [2560, 720]},
        {'stereo': STEREO, 'camera': 'head', 'head': _head(head)},
        {'tilt': 1, 'head': _head(head)},
        {'tilt': 3, 'head': _head(head)},
        {'tilt': -7, 'head': _head(head)},
        {'stereo': STEREO, 'camera': 'other', 'head': _head(head)},
        {'stereo': STEREO, 'camera': 'head', 'head': _head(head)},
    ]
    places = [_place(left) for [left, _] in _planes_after_each(steps)[1:]]
    assert places == [_in_front(head, 0, -tilt) for tilt in (20, 25, 30, 0, 20, 0)]


def _notices_after_each(steps: list[str | None]) -> list[dict]:
    """Whether the video panel of the headset page shows its plane, and the lines of the notice in front of the plane or
    ``None`` for no notice, after each of ``steps``. A step is the text of a notice, ``None`` for no notice, or
    ``'cycle'`` for the next panel mode. A character of the notice is 20 px wide."""
    script = """
    const { WebXRVideoPlayer } = await import(process.argv[1]);
    // The player logs its steps; the output is only the notices
    const print = console.log;
    console.log = () => {};
    const vector = () => ({ x: 0, y: 0, z: 0, set(x, y, z) { Object.assign(this, { x, y, z }); } });
    class Object3D {
      position = vector(); scale = vector(); visible = true; children = [];
      layers = { set() {} };
      constructor(geometry, material) { Object.assign(this, { geometry, material }); }
      add(...children) { this.children.push(...children); }
      remove() {}
    }
    class Part { constructor(parameters) { Object.assign(this, parameters); } dispose() {} }
    class CanvasTexture { constructor(image) { this.image = image; } }
    globalThis.THREE = {
      VideoTexture: Part, ShaderMaterial: Part, MeshBasicMaterial: Part, PlaneGeometry: Part, CanvasTexture,
      Mesh: Object3D, Group: Object3D,
    };
    // The lines of the last notice that the player drew
    let lines = [];
    const context = {
      fillRect() { lines = []; },
      measureText: text => ({ width: 20 * text.length }),
      fillText: text => lines.push(text),
    };
    const video = { addEventListener() {} };
    const canvas = { getContext: () => context };
    globalThis.document = { createElement: tag => (tag === 'canvas' ? canvas : video) };
    globalThis.RTCRtpReceiver = {};
    const scene = new Object3D();
    const player = new WebXRVideoPlayer();
    await player.init(scene, { isReady: false, iceServers: null, send() {} });
    const [group] = scene.children;

    let input = '';
    for await (const chunk of process.stdin) input += chunk;
    const notices = JSON.parse(input).map(step => {
      if (step === 'cycle') player.cycleMode();
      else player.showNotice(step);
      const { videoPlane: plane, notice } = player;
      const shown = group.visible && notice?.visible && notice.position.z > plane.position.z;
      return { plane: group.visible && plane.visible, notice: shown ? lines : null };
    });
    player.dispose();
    print(JSON.stringify(notices));
    """
    return _run_page_module('video-player.js', script, steps)


@needs_node
def test_the_headset_panel_shows_a_notice_in_front_of_its_plane_in_each_mode_until_the_notice_ends():
    text = 'No connection to the service. Check the network connection of the headset.'
    lines = ['No connection to the service. Check the network', 'connection of the headset.']
    steps = [text, 'cycle', 'cycle', 'cycle', None, 'cycle']
    assert _notices_after_each(steps) == [
        {'plane': True, 'notice': lines},
        {'plane': True, 'notice': lines},
        {'plane': True, 'notice': lines},
        {'plane': False, 'notice': lines},
        {'plane': False, 'notice': None},
        {'plane': True, 'notice': None},
    ]


@needs_node
def test_the_headset_page_sends_a_missing_controller_while_webxr_emulates_its_position():
    frames = [([False] * 6, pose) for pose in ('pose', 'emulated', 'pose')]
    assert _presses_in_frames(frames) == [[0] * 6, None, [0] * 6]


@needs_node
def test_an_emulated_left_grip_does_not_release_the_camera_button():
    script = """
    const { cameraButtonDown, controllerInFrame } = await import(process.argv[1]);
    const buttons = [0, 0, 0, 0, 0, 1].map(value => ({ value }));
    const left = { handedness: 'left', gripSpace: {}, gamepad: { buttons } };
    const session = { inputSources: [left] };
    const held = [false, true, false].map(emulatedPosition => {
      const frame = { getPose: () => ({ transform: {}, emulatedPosition }) };
      return [controllerInFrame(left, frame, {}, buttons.length) !== null, cameraButtonDown(session)];
    });
    buttons[5].value = 0;
    console.log(JSON.stringify([held, cameraButtonDown(session)]));
    """
    assert _run_page_module('press-count.js', script, []) == [[[True, True], [False, True], [True, True]], False]


@needs_node
def test_the_headset_page_sends_a_press_from_a_frame_with_no_pose_with_the_next_pose():
    # A press while the controller has no pose, and one while the headset has none, each released with a pose
    frames = [
        ([False] * 6, 'pose'),
        ([True] * 6, 'no_grip_pose'),
        ([False] * 6, 'pose'),
        ([True] * 6, 'no_viewer_pose'),
        ([False] * 6, 'pose'),
    ]
    assert _presses_in_frames(frames) == [[0] * 6, None, [1] * 6, 'skipped', [2] * 6]


@needs_node
@pytest.mark.parametrize(('viewer', 'visibility'), [(False, 'visible'), (True, 'visible-blurred'), (True, 'hidden')])
def test_a_quest_press_needs_a_visible_render_before_the_press_and_a_view_at_the_press(viewer: bool, visibility: str):
    frames = [
        {**_frame(pressed=[held] * 6, viewer=visible), 'prompt': prompt, 'visibility': state}
        for held, visible, prompt, state in [
            (True, True, 3, 'visible'),
            (False, True, 4, 'visible'),
            (True, viewer, 5, visibility),
            (False, viewer, 6, visibility),
            (True, True, 7, 'visible'),
            (False, True, 8, 'visible'),
            (True, True, 9, 'visible'),
        ]
    ]
    sent = _page_packets(frames)
    views = []
    for packet in sent:
        if packet is not None:
            _, buttons = webxr.parse_controller_message(packet[1])
            right = buttons[RIGHT]
            assert right is not None and right.press_views is not None
            views.append(right.press_views[Button.B])
    assert views == [None] * (6 if viewer else 4) + [8]


@needs_node
def test_the_headset_page_counts_each_loss_of_a_controller_before_it_chooses_a_path_and_sends_it_in_each_message():
    frames = [
        _frame(left='pose'),
        _frame('no_grip_pose', left='pose', channel=_Channel.BUSY),
        _frame(left='no_grip_pose', channel=_Channel.CLOSED),
        _frame('emulated', left='no_grip_pose'),
        _frame(left='pose'),
        # The viewer alone disappears, then both the viewer and the right hand disappear.
        _frame(left='pose', viewer=False),
        _frame(left='pose'),
        _frame('no_grip_pose', left='pose', viewer=False),
        _frame(left='pose'),
    ]
    sent = [None if packet is None else (packet[0], packet[1][webxr.LOSSES_FIELD]) for packet in _page_packets(frames)]
    assert sent == [
        ('channel', {webxr.LEFT: 0, webxr.RIGHT: 0}),
        None,
        ('socket', {webxr.LEFT: 1, webxr.RIGHT: 1}),
        ('channel', {webxr.LEFT: 1, webxr.RIGHT: 2}),
        ('channel', {webxr.LEFT: 1, webxr.RIGHT: 2}),
        None,
        ('channel', {webxr.LEFT: 1, webxr.RIGHT: 2}),
        None,
        ('channel', {webxr.LEFT: 1, webxr.RIGHT: 3}),
    ]


def _quest_grip(raw_values: list[float]) -> list[float]:
    return [buttons[0] for buttons in _bend_quest_trigger([{'buttons': [v], 'profiles': QUEST_3} for v in raw_values])]


@needs_node
@pytest.mark.parametrize(('raw_value', 'travel'), [(0.114, 0.35), (0.255, 0.5), (0.595, 0.75), (0.766, 0.85)])
def test_the_headset_page_sends_a_quest_trigger_press_linear_in_the_travel_past_the_dead_zone(
    raw_value: float, travel: float
):
    assert _quest_grip([raw_value]) == [pytest.approx((travel - DEAD_ZONE) / (1 - DEAD_ZONE), abs=0.04)]


@needs_node
def test_the_headset_page_sends_a_released_and_a_full_quest_trigger_as_is_and_clamps_values_out_of_range():
    assert _quest_grip([0.0, 1.0, -0.1, 1.2]) == [0.0, 1.0, 0.0, 1.0]


@needs_node
def test_the_headset_page_sends_a_deeper_quest_trigger_as_a_closer_grip():
    grips = _quest_grip([i / 20 for i in range(21)])
    assert all(a < b for a, b in zip(grips, grips[1:], strict=False))


@needs_node
@pytest.mark.parametrize(
    ('case', 'bent'),
    [
        ({'profiles': QUEST_3}, True),
        ({'profiles': ['oculus-touch-v3', 'oculus-touch', 'generic-trigger-squeeze-thumbstick']}, True),
        ({'profiles': ['oculus-touch', 'generic-trigger-squeeze']}, False),
        ({'profiles': ['hp-mixed-reality', 'oculus-touch', 'generic-trigger-squeeze-thumbstick']}, False),
        ({'profiles': ['valve-index']}, False),
        ({'profiles': []}, False),
        ({}, False),
    ],
)
def test_the_headset_page_bends_only_the_trigger_of_a_quest_controller(case: dict[str, list[str]], bent: bool):
    [buttons] = _bend_quest_trigger([{'buttons': [0.255, 0.255, 0.5], **case}])
    trigger = pytest.approx((0.5 - DEAD_ZONE) / (1 - DEAD_ZONE), abs=0.04) if bent else 0.255
    assert buttons == [trigger, 0.255, 0.5]


@needs_node
@pytest.mark.parametrize(('early_b_down', 'hand_back'), [(True, False), (None, False), (False, True)])
def test_a_busy_controller_channel_cannot_turn_a_hold_into_a_tap(early_b_down: bool | None, hand_back: bool):
    frames = []
    for ms, held, channel in (
        (0, False, _Channel.OPEN),
        (10 if early_b_down else 340, early_b_down, _Channel.BUSY),
        (350, True, _Channel.OPEN),
        (450, False, _Channel.OPEN),
    ):
        if held is None:
            continue
        pressed = [False] * 6
        pressed[Button.B] = held
        frames.append({**_frame(channel=channel, pressed=pressed), 'prompt': 7, 'ms': ms})
    controls = ControlMap(0.4)
    headset = HeadsetControls(HEADSET_LAYOUT[RIGHT])
    events = []
    packets = _page_packets(frames)
    if early_b_down is not None:
        assert packets[1] is None
    for frame, packet in zip(frames, packets, strict=True):
        if packet is None:
            continue
        _, buttons = webxr.parse_controller_message(packet[1])
        right = buttons[RIGHT]
        assert right is not None
        events.extend(controls.events(headset.sample(right), frame['ms'] * 1_000_000, hand_back=True))
    assert events == ([Event.HAND_BACK] if hand_back else [])


@needs_node
@pytest.mark.parametrize('start', [10, 350])
def test_the_phone_measures_a_hold_before_the_first_sample_reaches_the_service(start: int):
    script = (
        _PHONE_PAGE
        + """
        Object.assign(state, {
          touch_trial: null, phase: 'running', paused: true, confirm_tap: 'hand_back', button_view: 7
        });
        await poll();
        const view = {transform: {position: {x: 0, y: 1, z: 0}, orientation: {x: 0, y: 0, z: 0, w: 1}}};
        const b = get('btnB');
        const samples = [poseFrame({view}).right];
        now = 350;
        b.onpointerdown({pointerId: 1, timeStamp: START});
        samples.push(poseFrame({view}).right);
        now = 450;
        b.onpointerup({pointerId: 1, type: 'pointerup'});
        samples.push(poseFrame({view}).right);
        console.log(JSON.stringify(samples));
    """.replace('START', str(start))
    )
    controls = ControlMap(0.4)
    headset = HeadsetControls(HEADSET_LAYOUT[RIGHT])
    events = []
    for ms, packet in zip((0, 350, 450), _run_page_module('core.js', script, []), strict=True):
        _, buttons = webxr.parse_controller_message({'controllers': {RIGHT: packet, LEFT: None}})
        right = buttons[RIGHT]
        assert right is not None
        events.extend(controls.events(headset.sample(right), ms * 1_000_000, hand_back=True))
    assert events == ([Event.HAND_BACK] if start == 350 else [])


@needs_node
def test_stalled_presentation_with_live_controller_cannot_authorize_the_previous_prompt():
    script = (
        _VIDEO_TIMING
        + """
    const original = performance.now();
    let elapsed = 0;
    Object.defineProperty(performance, 'now', {value: () => original + elapsed});
    receive({frame: 650, rtp: 825, image: 81, button_view: 4});
    display(650);
    sample();
    elapsed += 2500;
    sample();
    receive({frame: 3400, rtp: 3575, image: 82, button_view: 4});
    sample();
    display(3400);
    sample();
    receive({frame: 225650, rtp: 225825, image: 83, button_view: 4});
    display(225650);
    sample();
    rtc.close();
    console.log(JSON.stringify(samples.map(pair => pair[1])));
    """
    )
    assert _run_page_module('webrtc-video.js', script, []) == [4, None, None, None, 4]
