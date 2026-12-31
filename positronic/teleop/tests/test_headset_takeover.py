import itertools
import json
import math
import threading
import time
import types
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import httpx
import numpy as np
import pytest
from positronic_model_server.websocket_wire import ServedUnixSocket
from websockets.http11 import Request, Response
from websockets.sync import client as ws_client
from websockets.sync.server import ServerConnection, serve

import pimm
from pimm.world import SystemClock
from positronic import geom, keys
from positronic.dagger.hold import StepLimit, SwitchHold
from positronic.drivers import webxr
from positronic.drivers.webxr import RIGHT, STATE_PATH, ControllerButtons, WebXR
from positronic.policy.base import PolicyEnd
from positronic.policy.codecs.metadata import ACTION
from positronic.policy.control import CONTROL_SOURCE, NO_SOURCE
from positronic.policy.dagger import BASE, MANAGER, Dagger
from positronic.policy.executor import Executor
from positronic.policy.keys import END
from positronic.policy.tests.fakes import start_policy
from positronic.teleop import command, protocol, scripted_headset
from positronic.teleop.clutch import OperatorPosition
from positronic.teleop.controls import Control, ControlSample
from positronic.teleop.leader import LinkState
from positronic.teleop.protocol import TeleopInput, session_query
from positronic.teleop.service import (
    HEADSET_LAYOUT,
    Badge,
    Button,
    ControlMap,
    Event,
    HeadsetControls,
    Phase,
    TeleopService,
)
from positronic.teleop.tests.conftest import FOLLOWER_JOINTS, HOLD_SEC, TeleopConnection, _Leader, _SkippingTime
from positronic.teleop.tests.test_headset_page import _Channel, _frame, _page_packets, needs_node
from positronic.teleop.tests.test_service import (
    ARM_COMMANDS,
    BIMANUAL_OBS,
    CAMERA_PERIOD_SEC,
    FRAME_REQUEST,
    HAND,
    LEADER_OBS,
    LEADER_PEDALS,
    LEFT_HAND,
    OBS,
    PAIRED_FRAGMENT,
    PAIRING_KEY,
    _assert_no_commands,
    _buttons,
    _client,
    _drive,
    _drive_until,
    _FakeTime,
    _Grasp,
    _Headset,
    _in_thread,
    _is_move,
    _joints,
    _map,
    _policy,
    _press_a,
    _readied_connection,
    _readied_run,
    _target,
    _until_cleared,
    _until_phase,
    _until_true,
    _with_current_view,
)
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter

# A scripted takeover stops on a press that the page does not show in time. A loaded CI runner can show a press more
# than 1 s late, so a takeover test gives the page 5 s.
SCRIPTED_HEADSET = scripted_headset.drive.override(response_sec=5.0)


@pytest.mark.parametrize(
    'name', ['rate_hz', 'view_fps', 'response_sec', 'min_hold_sec', 'trial_sec', 'circle_sec', 'model_sec']
)
@pytest.mark.parametrize('value', [0.0, -1.0, float('nan'), float('inf')])
def test_a_scripted_headset_rate_or_time_that_is_not_finite_and_positive_is_refused(name: str, value: float):
    with pytest.raises(ValueError, match=f'{name} must be finite and positive'):
        scripted_headset.drive(page='http://127.0.0.1:1', trials=1, **{name: value})


@pytest.mark.parametrize('trials', [0, -1, 1.5])
def test_a_scripted_headset_trial_count_that_is_not_a_positive_integer_is_refused(trials: int | float):
    with pytest.raises(ValueError, match='trials must be a positive integer'):
        scripted_headset.drive(page='http://127.0.0.1:1', trials=trials)


@pytest.mark.parametrize('radius', [-0.01, float('nan'), float('inf')])
def test_a_scripted_headset_radius_that_is_negative_or_not_finite_is_refused(radius: float):
    with pytest.raises(ValueError, match='radius must be finite and nonnegative'):
        scripted_headset.drive(page='http://127.0.0.1:1', trials=1, radius=radius)


@pytest.mark.parametrize('page', ['http://127.0.0.1:1', 'http://127.0.0.1:1/#key=', 'http://127.0.0.1:1/#other=x'])
def test_a_scripted_headset_page_with_no_pairing_key_in_its_fragment_is_refused(page: str):
    with pytest.raises(ValueError, match='page must have the pairing key in its fragment'):
        scripted_headset.drive(page=page, trials=1)


class _PagePassingASampleAtEachPoll:
    """A page of ``service`` that passes the latest sample of the headset to the service only when the page state is
    polled. So the service reads no sample of a press that starts and ends between two polls."""

    def __init__(self, service: TeleopService):
        self._service = service
        self._latest: dict | None = None
        # Keeps the order of the samples that the threads of the page pass
        self._pass_turn = threading.Lock()
        self._server = serve(self._take_samples, '127.0.0.1', 0, process_request=self._answer_state)
        self.url = f'http://127.0.0.1:{self._server.socket.getsockname()[1]}/{PAIRED_FRAGMENT}'
        self._serving = ExitStack()

    def __enter__(self) -> '_PagePassingASampleAtEachPoll':
        self._serving.enter_context(_in_thread(self._server.serve_forever))
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._serving.close()

    def _take_samples(self, connection: ServerConnection) -> None:
        for message in connection:
            self._latest = json.loads(message)

    def _pass_latest(self) -> None:
        with self._pass_turn:  # One sample, in memory
            if self._latest is None:
                return
            positions, buttons = webxr.parse_controller_message(self._latest)
            if self._passes(buttons[webxr.RIGHT]):
                self._service.take_sample(positions, buttons)

    def _answer_state(self, connection: ServerConnection, request: Request) -> Response | None:
        if request.path != STATE_PATH:
            return None
        self._pass_latest()
        state, cameras = self._service.page_snapshot()
        self._answered(state.phase)
        view = command.PageState(
            state.phase,
            state.control,
            cameras.names,
            cameras.live,
            tracked=state.tracked,
            takeover=state.takeover,
            hold_sec=self._service.hold_sec,
            valid_until=state.valid_until,
            paused=state.paused,
            confirm_tap=state.confirm_tap,
            button_view=0 if state.waiting_for_robot else state.button_view,
            waiting_for_robot=state.waiting_for_robot,
        )
        return connection.respond(200, json.dumps(view.to_json()))

    def _passes(self, buttons: ControllerButtons | None) -> bool:
        return True

    def _answered(self, phase: Phase) -> None:
        pass


class _PageMissingTheReleaseAfterComplete(_PagePassingASampleAtEachPoll):
    """A page that passes no sample with B up from the end of a trial until it shows the next trial running. So the
    service reads B down from Complete into the press of Ready of the next trial."""

    def __init__(self, service: TeleopService):
        super().__init__(service)
        self._phase = Phase.IDLE
        # A trial ended, and the page showed no running trial after it: a release of B does not pass.
        self._missing_the_release = False

    def _passes(self, buttons: ControllerButtons | None) -> bool:
        return not (self._missing_the_release and buttons is not None and buttons.values[Button.B] == 0.0)

    def _answered(self, phase: Phase) -> None:
        if self._phase is Phase.RUNNING and phase is not Phase.RUNNING:
            self._missing_the_release = True
        elif phase is Phase.RUNNING:
            self._missing_the_release = False
        self._phase = phase


class _PageLosingTheFirstPressOfA(_PagePassingASampleAtEachPoll):
    """A page that loses the first press of A, as the WebXR driver loses the presses of a stale message: the press
    counts of that sample become the base of the counts that the page passes."""

    def _take_samples(self, connection: ServerConnection) -> None:
        base, lost = None, False
        for message in connection:
            positions, buttons = webxr.parse_controller_message(json.loads(message))
            pose, right = positions[webxr.RIGHT], buttons[webxr.RIGHT]
            assert pose is not None and right is not None, 'the scripted headset tracks its right controller'
            if base is None:
                base = right.presses
            elif not lost and right.presses[Button.A] > base[Button.A]:
                base, lost = right.presses, True
            counted = replace(right, presses=tuple(now - then for now, then in zip(right.presses, base, strict=True)))
            self._latest = webxr.controller_message({webxr.RIGHT: pose}, {webxr.RIGHT: counted})


# A station asks for a frame about every 33 ms. A frame request answers at once, so a loop with no pause only
# competes with the headset for the service.
STATION_FRAME_SEC = 1 / 30


def _frames_until_end(service: TeleopService) -> list[dict]:
    """The elements of the frames of one trial, asked for at the pace of a station, the end element last."""
    elements = [service.next_frame(FRAME_REQUEST)]
    while END not in elements[-1]:
        time.sleep(STATION_FRAME_SEC)
        elements.append(service.next_frame(FRAME_REQUEST))
    return elements


@pytest.mark.timeout(15)
@pytest.mark.parametrize('ended', [True, False])
def test_the_scripted_headset_waits_for_the_first_robot_frame_after_ready(service: TeleopService, ended: bool):
    waiting = command.PageState(Phase.RUNNING, False, waiting_for_robot=True)
    stopped = command.PageState(Phase.ENDED, False)
    states = iter([
        command.PageState(Phase.READY_WAIT, False, button_view=7),
        waiting,
        waiting,
        stopped if ended else command.PageState(Phase.RUNNING, False, button_view=8),
        stopped,
    ])
    presses = []

    def page_state(request: httpx.Request) -> httpx.Response:
        presses.append((hand.buttons[Button.B], hand.buttons[Button.A]))
        return httpx.Response(200, json=next(states).to_json())

    with (
        _PagePassingASampleAtEachPoll(service) as server,
        ws_client.connect(server.url.replace('http:', 'ws:').split('#')[0]) as websocket,
        httpx.Client(base_url='http://localhost', transport=httpx.MockTransport(page_state)) as client,
    ):
        hand = scripted_headset._Hand(websocket, 72, 30, 0.1, 0.02, 8)
        page = scripted_headset._Page(client, hand, strict=False)
        scripted_headset._trial(page, hand, trial_sec=0.1, response_sec=2)
    assert presses == [(0, 0), (1, 0), (0, 0), (0, 0)] + ([] if ended else [(0, 1)])


@pytest.mark.timeout(15)
@pytest.mark.parametrize('change', ['before the hold', 'during the hold', 'never ends'])
def test_the_scripted_headset_completes_with_the_current_prompt_or_stops(monkeypatch: pytest.MonkeyPatch, change: str):
    clock = _FakeTime()
    monkeypatch.setattr(scripted_headset, 'time', clock)
    hand = scripted_headset._Hand(cast(Any, None), 72, 30, 0.1, 0.02, 8)
    state = command.PageState(Phase.READY_WAIT, False, hold_sec=0.2, button_view=1)
    holds: list[int | None] = []

    def page_state(request: httpx.Request) -> httpx.Response:
        nonlocal state
        views = hand._signal.buttons.press_views
        if state.phase is Phase.READY_WAIT and hand.buttons[Button.B]:
            state = replace(state, phase=Phase.RUNNING, button_view=2)
        elif hand.buttons[Button.A]:
            state = replace(state, control=True)
        elif state.control and hand.buttons[Button.B]:
            assert views is not None
            if not holds or holds[-1] != views[Button.B]:
                holds.append(views[Button.B])
            if change == 'during the hold' and state.button_view == 2:
                state = replace(state, button_view=3)
            elif change != 'never ends' and views[Button.B] == state.button_view:
                state = replace(state, phase=Phase.ENDED)
        elif state.control and change == 'before the hold':
            state = replace(state, button_view=3)
        assert clock.now < 60, 'The scripted headset waits with no limit'
        return httpx.Response(200, json=state.to_json())

    with httpx.Client(base_url='http://localhost', transport=httpx.MockTransport(page_state)) as client:
        page = scripted_headset._Page(client, hand, strict=False)
        with pytest.raises(TimeoutError, match='did not end') if change == 'never ends' else nullcontext():
            scripted_headset._trial(page, hand, trial_sec=0.5, response_sec=2)
    assert holds == {'before the hold': [3], 'during the hold': [2, 3], 'never ends': [2]}[change]
    assert not any(hand.buttons)


@pytest.mark.parametrize('confirm_tap', [Event.YES, Event.HAND_BACK, None])
def test_the_scripted_headset_reads_the_action_of_a_tap_as_an_event(confirm_tap: Event | None):
    sent = command.PageState(Phase.RUNNING, True, confirm_tap=confirm_tap)
    hand = scripted_headset._Hand(cast(Any, None), 72, 30, 0.1, 0.02, 8)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=sent.to_json()))
    with httpx.Client(base_url='http://localhost', transport=transport) as client:
        state = scripted_headset._Page(client, hand, strict=False).state()
    assert state.confirm_tap is confirm_tap


@pytest.mark.timeout(30)
def test_the_scripted_headset_holds_each_press_until_a_slow_service_reads_it(service: TeleopService):
    with _PagePassingASampleAtEachPoll(service) as page, ThreadPoolExecutor(max_workers=1) as pool:
        trials = pool.submit(
            scripted_headset.drive, page=page.url, trials=1, min_hold_sec=0.05, trial_sec=1.0, circle_sec=2.0
        )
        service.wait_for_ready(protocol.SessionParams(OperatorPosition.BACK), threading.Event())
        *frames, element = _frames_until_end(service)
        trials.result(timeout=10)
    moves = [frame[ACTION][:3] for frame in frames if ACTION in frame]
    assert element[END] == PolicyEnd.COMPLETE.value
    assert np.ptp(moves, axis=0).max() > 0.01, f'{len(moves)} moves with no motion'


@pytest.mark.timeout(30)
def test_the_scripted_headset_readies_the_next_trial_when_the_service_missed_the_release_of_complete(socket_path: Path):
    service = TeleopService(ServedUnixSocket(socket_path), ready_limit=60.0, silence_limit=1.0, hold_sec=HOLD_SEC)
    with _PageMissingTheReleaseAfterComplete(service) as page, ThreadPoolExecutor(max_workers=1) as pool:
        trials = pool.submit(
            scripted_headset.drive, page=page.url, trials=2, min_hold_sec=0.05, trial_sec=0.5, circle_sec=1.0
        )
        ends = []
        for _ in range(2):
            service.wait_for_ready(protocol.SessionParams(OperatorPosition.BACK), threading.Event())
            ends.append(_frames_until_end(service)[-1][END])
        trials.result(timeout=10)
    assert ends == [PolicyEnd.COMPLETE.value, PolicyEnd.COMPLETE.value]


@pytest.mark.timeout(30)
def test_the_scripted_headset_presses_a_again_when_the_service_lost_its_press_of_a(service: TeleopService):
    with _PageLosingTheFirstPressOfA(service) as page, ThreadPoolExecutor(max_workers=1) as pool:
        trials = pool.submit(
            scripted_headset.drive, page=page.url, trials=1, min_hold_sec=0.05, trial_sec=1.0, circle_sec=2.0
        )
        service.wait_for_ready(protocol.SessionParams(OperatorPosition.BACK), threading.Event())
        frames = [service.next_frame(FRAME_REQUEST)]
        deadline = time.monotonic() + 10.0
        while END not in frames[-1] and time.monotonic() < deadline:
            time.sleep(STATION_FRAME_SEC)
            frames.append(service.next_frame(FRAME_REQUEST))
        # A trial that does not end lets the scripted headset stop.
        service.end_session()
        trials.result(timeout=10)
    moves = [frame[ACTION][:3] for frame in frames[:-1] if ACTION in frame]
    assert frames[-1].get(END) == PolicyEnd.COMPLETE.value
    assert np.ptp(moves, axis=0).max() > 0.01, f'{len(moves)} moves with no motion'


class _PagePassingEachButtonChange(_PagePassingASampleAtEachPoll):
    """A page that also passes each sample that changes a button when it comes. So a slow poll neither misses a tap nor
    makes it longer."""

    def _take_samples(self, connection: ServerConnection) -> None:
        values = None
        for message in connection:
            sample = json.loads(message)
            self._latest = sample
            _, buttons = webxr.parse_controller_message(sample)
            right = buttons[webxr.RIGHT]
            assert right is not None, 'the scripted headset tracks its right controller'
            if right.values != values:
                values = right.values
                self._pass_latest()


class _CompletionPage(_PagePassingEachButtonChange):
    """Save the sample at the last hold, after two takeovers and handbacks."""

    completion: ControllerButtons | None = None

    def _passes(self, buttons: ControllerButtons | None) -> bool:
        if buttons is not None and buttons.presses[Button.A] == 2 and buttons.values[Button.B]:
            self.completion = buttons
        return True


@pytest.mark.timeout(60)
def test_the_scripted_headset_takes_over_from_the_model_and_hands_back_in_each_handoff(
    socket_path: Path, runtime: Executor, caplog: pytest.LogCaptureFixture
):
    service = TeleopService(ServedUnixSocket(socket_path), 60, 60, 5.1, intervention_license='operator-terms')
    policy = Dagger(_Grasp(), _policy(socket_path, takeover=True, cameras=[keys.EXTERIOR_IMAGE]))
    limit = StepLimit(joints=0.05, position=0.02, rotation=0.1, grip=0.2)
    page = _CompletionPage(service)
    with service, page, ThreadPoolExecutor(max_workers=1) as pool:
        # The hand moves for 2 s, so a loaded machine still plays a move in each takeover. It moves on half a circle.
        trials = pool.submit(
            SCRIPTED_HEADSET,
            page=page.url,
            trials=1,
            min_hold_sec=0.05,
            trial_sec=2.0,
            circle_sec=4.0,
            handoffs=2,
            model_sec=0.3,
        )
        run = start_policy(
            runtime, SwitchHold(policy, (keys.ROBOT_COMMAND, keys.TARGET_GRIP), {None: limit}), offered=OBS
        )
        steps, end = _drive(run, 30.0, period_sec=CAMERA_PERIOD_SEC)
        trials.result(timeout=10)
    assert 'Completion unconfirmed' in caplog.text
    # Only Ready counts a B press. The handbacks and final hold cannot answer Yes or ready another trial.
    sample = page.completion
    assert sample is not None and sample.presses[Button.B] == 1
    assert sample.press_views and sample.press_views[Button.B] != sample.press_views[Button.A]
    headset = HeadsetControls(HEADSET_LAYOUT[RIGHT])
    mapping = _map()
    mapping.observe(headset.sample(replace(sample, values=_buttons().values)), 0)
    assert mapping.events(headset.sample(sample), 0, answers=True) == []
    assert mapping.events(headset.sample(sample), 300_000_000) == []
    assert mapping.ready_answer(headset.sample(sample), 400_000_000) is None
    assert end is PolicyEnd.COMPLETE
    selected = (step for step in steps if step.outputs[CONTROL_SOURCE] != NO_SOURCE)
    intervals = [
        (source, list(group)) for source, group in itertools.groupby(selected, lambda s: s.outputs[CONTROL_SOURCE])
    ]
    assert [source for source, _ in intervals] == [BASE, MANAGER, BASE, MANAGER, BASE]
    for source, interval in intervals:
        if source == MANAGER:
            moves = [_target(step).translation for step in interval if _is_move(step)]
            assert moves and np.ptp(moves, axis=0).max() > 0.01


@pytest.mark.timeout(10)
@pytest.mark.parametrize('handoffs', [0, 1])
def test_a_scripted_ready_press_cannot_start_a_replacement_assignment(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], handoffs: int
):
    query = session_query(takeover=bool(handoffs), cameras=[keys.EXTERIOR_IMAGE])
    connect(socket_path, query)
    _until_phase(service, Phase.READY_WAIT)
    press = threading.Event()

    class Replaced(_PagePassingASampleAtEachPoll):
        def _passes(self, buttons: ControllerButtons | None) -> bool:
            if buttons and buttons.presses[Button.B]:
                press.set()
            return True

        def _answer_state(self, connection: ServerConnection, request: Request) -> Response | None:
            response = super()._answer_state(connection, request)
            if response is None or press.is_set():
                return response
            # The checked Ready prompt belongs to a previous assignment. Deliver the press to the current one.
            fields = json.loads(response.body)
            fields['button_view'] -= 1
            return connection.respond(200, json.dumps(fields))

    with Replaced(service) as page, pytest.raises(RuntimeError, match='prompt changed'):
        scripted_headset.drive(page=page.url, trials=1, handoffs=handoffs, response_sec=0.5)
    assert press.is_set()
    assert service.phase is Phase.READY_WAIT


@pytest.mark.timeout(10)
def test_scripted_handoffs_refuse_an_ordinary_trial_before_ready(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connect(socket_path, session_query())
    _until_phase(service, Phase.READY_WAIT)
    with _PagePassingASampleAtEachPoll(service) as page, pytest.raises(RuntimeError, match='single-arm takeover'):
        SCRIPTED_HEADSET(page=page.url, trials=1, handoffs=1)
    assert service.phase is Phase.READY_WAIT
    service.cancel_ready_wait(service.state().button_view)


def test_takeover_feeds_must_be_recent_and_belong_to_this_trial(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], monkeypatch: pytest.MonkeyPatch
):
    query = session_query(takeover=True, cameras=[keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE])
    first = _readied_connection(service, socket_path, connect, query)
    service.take_images({keys.EXTERIOR_IMAGE: OBS[keys.EXTERIOR_IMAGE]})
    assert service.cameras().live == (keys.EXTERIOR_IMAGE,)
    first.close()
    _until_phase(service, Phase.IDLE)
    _readied_connection(service, socket_path, connect, query)
    assert service.cameras().live == ()
    service.take_images({keys.WRIST_IMAGE: OBS[keys.EXTERIOR_IMAGE]})
    assert service.cameras().live == (keys.WRIST_IMAGE,)
    monkeypatch.setattr(TeleopService, 'FEED_SEC', 0.0)
    assert service.cameras().live == ()


@pytest.mark.timeout(10)
def test_a_takeover_with_no_cameras_cannot_use_the_last_trials_camera_at_ready(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    first = _readied_connection(service, socket_path, connect, session_query(cameras=[keys.EXTERIOR_IMAGE]))
    service.take_images({keys.EXTERIOR_IMAGE: OBS[keys.EXTERIOR_IMAGE]})
    first.close()
    _until_phase(service, Phase.IDLE)
    connect(socket_path, session_query(takeover=True))
    _until_phase(service, Phase.READY_WAIT)
    with _PagePassingASampleAtEachPoll(service) as page, pytest.raises(RuntimeError, match='declare its cameras'):
        SCRIPTED_HEADSET(page=page.url, trials=1, handoffs=1)
    assert service.phase is Phase.READY_WAIT
    service.cancel_ready_wait(service.state().button_view)


@pytest.mark.timeout(10)
def test_the_scripted_headset_stops_on_tracking_loss_during_the_final_hold(socket_path: Path):
    class LoseTracking(_PagePassingEachButtonChange):
        def _passes(self, buttons: ControllerButtons | None) -> bool:
            if buttons and buttons.presses[Button.A] == 1 and buttons.values[Button.B] and not service.state().control:
                service.take_sample({webxr.RIGHT: None}, {webxr.RIGHT: None})
                return False
            return True

    # A hold of 1 s allows the longest tap, so a slow machine does not turn the tap into a hold
    service = TeleopService(ServedUnixSocket(socket_path), ready_limit=60.0, silence_limit=60.0, hold_sec=1.0)
    settings = protocol.SessionParams(OperatorPosition.BACK, takeover=True, cameras=(keys.EXTERIOR_IMAGE,))
    with LoseTracking(service) as page, ThreadPoolExecutor(max_workers=1) as pool:
        trial = pool.submit(
            SCRIPTED_HEADSET, page=page.url, trials=1, handoffs=1, model_sec=0.1, trial_sec=0.1, min_hold_sec=0.05
        )
        service.wait_for_ready(settings, threading.Event())
        while not trial.done():
            service.take_images({keys.EXTERIOR_IMAGE: OBS[keys.EXTERIOR_IMAGE]})
            if service.state().tracked:
                service.next_frame(FRAME_REQUEST)
            time.sleep(STATION_FRAME_SEC)
        with pytest.raises(RuntimeError, match='lost tracking'):
            trial.result()


def test_scripted_headset_rejects_a_cached_live_snapshot_when_the_camera_expires(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    monkeypatch: pytest.MonkeyPatch,
    clock: _SkippingTime,
):
    monkeypatch.setattr(scripted_headset, 'time', clock)
    _readied_connection(service, socket_path, connect, session_query(takeover=True, cameras=[keys.EXTERIOR_IMAGE]))
    service.take_images({keys.EXTERIOR_IMAGE: OBS[keys.EXTERIOR_IMAGE]})
    trial, cameras = service.page_snapshot()
    snapshot = command.PageState(
        trial.phase,
        trial.control,
        cameras.names,
        cameras.live,
        tracked=trial.tracked,
        takeover=trial.takeover,
        hold_sec=service.hold_sec,
        valid_until=trial.valid_until,
    ).to_json()
    assert cameras.live == cameras.names and trial.tracked
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=snapshot))
    with (
        _PagePassingASampleAtEachPoll(service) as server,
        ws_client.connect(server.url.replace('http:', 'ws:').split('#')[0]) as websocket,
        httpx.Client(base_url='http://localhost', transport=transport) as client,
    ):
        hand = scripted_headset._Hand(websocket, 72, 30, 0.1, 0.02, 8)
        page = scripted_headset._Page(client, hand, strict=True)
        assert page.state().live
        clock.skip(TeleopService.FEED_SEC)
        with pytest.raises(TimeoutError, match='Expired'):
            page.state()


def test_scripted_headset_refuses_a_late_matching_state(service: TeleopService):
    def delayed(request: httpx.Request) -> httpx.Response:
        time.sleep(0.03)
        return httpx.Response(200, json=command.PageState(Phase.RUNNING, True).to_json())

    with (
        _PagePassingASampleAtEachPoll(service) as server,
        ws_client.connect(server.url.replace('http:', 'ws:').split('#')[0]) as websocket,
        httpx.Client(base_url='http://localhost', transport=httpx.MockTransport(delayed)) as client,
    ):
        hand = scripted_headset._Hand(websocket, 72, 30, 0.1, 0.02, 8)
        page = scripted_headset._Page(client, hand, strict=True)
        with pytest.raises(TimeoutError, match='Late'):
            page.until(lambda state: state.control, within=0.01)


def test_scripted_headset_ends_the_wait_with_no_state_when_a_late_state_does_not_match(service: TeleopService):
    def delayed(request: httpx.Request) -> httpx.Response:
        time.sleep(0.03)
        return httpx.Response(200, json=command.PageState(Phase.RUNNING, False).to_json())

    with (
        _PagePassingASampleAtEachPoll(service) as server,
        ws_client.connect(server.url.replace('http:', 'ws:').split('#')[0]) as websocket,
        httpx.Client(base_url='http://localhost', transport=httpx.MockTransport(delayed)) as client,
    ):
        hand = scripted_headset._Hand(websocket, 72, 30, 0.1, 0.02, 8)
        page = scripted_headset._Page(client, hand, strict=True)
        assert page.until(lambda state: state.control, within=0.01) is None


@pytest.mark.timeout(10)
def test_the_scripted_headset_does_not_wait_for_an_unrelated_future_assignment(socket_path: Path):
    service = TeleopService(ServedUnixSocket(socket_path), 60, 60, HOLD_SEC)
    with _PagePassingASampleAtEachPoll(service) as page, pytest.raises(TimeoutError, match='Ready'):
        scripted_headset.drive(page=page.url, trials=1, handoffs=1, response_sec=0.2)


@pytest.mark.timeout(30)
def test_the_scripted_headset_does_not_take_over_before_the_first_camera_frame(
    service: TeleopService, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(TeleopService, 'FEED_SEC', 0.2)
    with _PagePassingASampleAtEachPoll(service) as page, ThreadPoolExecutor(max_workers=1) as pool:
        trial = pool.submit(SCRIPTED_HEADSET, page=page.url, trials=1, handoffs=1, model_sec=0.2, response_sec=2.0)
        service.wait_for_ready(
            protocol.SessionParams(OperatorPosition.BACK, takeover=True, cameras=(keys.EXTERIOR_IMAGE,)),
            threading.Event(),
        )
        with pytest.raises(TimeoutError, match='camera'):
            trial.result(timeout=20)
        assert not service.state().control


@pytest.mark.timeout(10)
@pytest.mark.parametrize('rate', ['rate_hz', 'view_fps'])
def test_a_script_too_slow_to_hand_back_refuses_the_takeover_before_ready(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], rate: str
):
    connect(socket_path, session_query(takeover=True, cameras=[keys.EXTERIOR_IMAGE]))
    _until_phase(service, Phase.READY_WAIT)
    with _PagePassingASampleAtEachPoll(service) as page, pytest.raises(ValueError, match='short handback tap'):
        SCRIPTED_HEADSET(page=page.url, trials=1, handoffs=1, **{rate: 4})
    assert service.phase is Phase.READY_WAIT


@pytest.mark.timeout(15)
def test_ordinary_timing_cannot_start_the_model_on_a_leader_takeover(
    leader_service: TeleopService, socket_path: Path, connect: Callable[..., Any]
):
    connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
    _until_phase(leader_service, Phase.READY_WAIT)
    bridge = command._Bridge(leader_service)
    sent = RecordingEmitter[dict]()
    bridge.page_state._bind(sent, clock=SystemClock())
    bridge.view._bind(RecordingEmitter[np.ndarray](), clock=SystemClock())
    bridge.controller_positions._bind(ManualCommandReceiver())
    bridge.buttons._bind(ManualCommandReceiver())
    stop = types.SimpleNamespace(value=False)
    next(bridge.run(cast(pimm.SignalReceiver, stop), SystemClock()))
    [(_, state)] = sent.emitted
    assert state['leader_takeover'] is True
    assert state['takeover'] is None and 'paused' not in state

    class LeaderPage(_PagePassingASampleAtEachPoll):
        def _answer_state(self, connection: ServerConnection, request: Request) -> Response | None:
            if request.path == STATE_PATH:
                return connection.respond(200, json.dumps(state))
            return None

    with LeaderPage(leader_service) as page, pytest.raises(RuntimeError, match='ordinary trial'):
        SCRIPTED_HEADSET(page=page.url, trials=1)
    assert leader_service.phase is Phase.READY_WAIT
    leader_service.cancel_ready_wait(leader_service.state().button_view)


@pytest.mark.timeout(15)
@pytest.mark.parametrize('handoffs', [0, 1])
@pytest.mark.parametrize('missing', ['takeover', 'pause', 'prompt', 'invalid_prompt'])
def test_the_script_refuses_incomplete_takeover_controls_before_ready(
    service: TeleopService, handoffs: int, missing: str
):
    ready = command.PageState(
        Phase.READY_WAIT,
        False,
        (keys.EXTERIOR_IMAGE,),
        tracked=True,
        takeover=None if missing == 'takeover' else 1,
        paused=None if missing in ('takeover', 'pause') else False,
        button_view=13,
        hold_sec=1,
        valid_until=time.monotonic() + 10,
    )
    payload = ready.to_json()
    if missing == 'invalid_prompt':
        payload['button_view'] = -1
    elif missing != 'pause':
        # A service may support a pause without knowing which prompt the script saw.
        del payload['button_view']
    pressed = threading.Event()

    class OlderService(_PagePassingASampleAtEachPoll):
        def _take_samples(self, connection: ServerConnection) -> None:
            for message in connection:
                _, buttons = webxr.parse_controller_message(json.loads(message))
                right = buttons[webxr.RIGHT]
                if right and (right.presses[Button.B] or right.values[Button.B]):
                    pressed.set()

        def _answer_state(self, connection: ServerConnection, request: Request) -> Response | None:
            if request.path == STATE_PATH:
                if pressed.is_set():
                    return connection.respond(200, json.dumps(command.PageState(Phase.ENDED, False).to_json()))
                return connection.respond(200, json.dumps(payload))
            return None

    with (
        OlderService(service) as page,
        pytest.raises(RuntimeError, match='support pausing|ordinary trial|before Ready|current prompt'),
    ):
        SCRIPTED_HEADSET(page=page.url, trials=1, handoffs=handoffs)
    assert not pressed.is_set()


@pytest.mark.timeout(10)
def test_the_scripted_headset_waits_a_feed_span_for_the_feeds_and_times_the_model_from_them(service: TeleopService):
    # The feeds go live after both the model interval and the response time of the scripted headset.
    feed_sec, model_sec, response_sec = 0.4, 0.05, 0.2
    cameras = (keys.EXTERIOR_IMAGE,)
    ready_at: float | None = None
    live_at: float | None = None
    takeover_at: float | None = None

    def page_state(request: httpx.Request) -> httpx.Response:
        nonlocal ready_at, live_at, takeover_at
        now = time.monotonic()
        state = command.PageState(
            Phase.READY_WAIT,
            False,
            cameras,
            tracked=True,
            takeover=1,
            hold_sec=HOLD_SEC,
            valid_until=now + 10,
            paused=False,
            button_view=13,
        )
        if ready_at is None and hand.buttons[Button.B]:
            ready_at = now
        if ready_at is not None:
            live = cameras if now >= ready_at + feed_sec else ()
            if live and live_at is None:
                live_at = now
            state = replace(state, phase=Phase.RUNNING, live=live)
        if hand.buttons[Button.A]:
            # The first takeover ends the trial, so the run stops there.
            takeover_at = now
            state = replace(state, phase=Phase.IDLE)
        return httpx.Response(200, json=state.to_json())

    with (
        _PagePassingASampleAtEachPoll(service) as server,
        ws_client.connect(server.url.replace('http:', 'ws:').split('#')[0]) as websocket,
        httpx.Client(base_url='http://localhost', transport=httpx.MockTransport(page_state)) as client,
    ):
        hand = scripted_headset._Hand(websocket, 72, 30, 0.1, 0.02, 8)
        page = scripted_headset._Page(client, hand, strict=True)
        with pytest.raises(RuntimeError, match='The trial stopped'):
            scripted_headset._Takeover(page, hand, response_sec).run(1, model_sec, 0.1)
    assert live_at is not None and takeover_at is not None
    assert takeover_at - live_at >= model_sec


@pytest.mark.parametrize('handoffs', [-1, 1.5, 0.0, False])
def test_a_scripted_headset_handoff_count_that_is_not_a_nonnegative_integer_is_refused(handoffs: int | float):
    with pytest.raises(ValueError, match='handoffs must be a positive integer'):
        scripted_headset.drive(page='http://127.0.0.1:1', trials=1, handoffs=handoffs)


class _HeadsetPages:
    """The headset pages of ``service``, on a ``WebXR`` whose signals its headset bridge reads once in each ``poll``.
    Each signal keeps only its last value."""

    def __init__(self, service: TeleopService, world: pimm.World):
        self._service = service
        self._served = WebXR(port=0, use_https=False, pairing_key=PAIRING_KEY)
        bridge = command._Bridge(service)
        bridge.page_input._bind(ManualCommandReceiver())
        for emitter in (bridge.buzz, bridge.page_state, bridge.view):
            emitter._bind(RecordingEmitter(), clock=SystemClock())
        for emitter, receiver in (
            (self._served.controller_positions, bridge.controller_positions),
            (self._served.buttons, bridge.buttons),
            (bridge.viewer_hold, self._served.viewer_hold),
        ):
            sender, reader = world.local_pipe()
            emitter._bind(sender, clock=SystemClock())
            receiver._bind(reader)
        self._control = webxr._PageControl(self._served, math.inf)
        self._loop = bridge.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), SystemClock())
        self._sent_ms = itertools.count(1.0)

    def connect(self) -> webxr._ControllerStream:
        return webxr._ControllerStream(self._served, self._control)

    def message(self, buttons: ControllerButtons, x: float = 0.0) -> dict:
        """A message of the right controller, ``x`` metres from ``HAND`` along the x axis. The page shows the current
        view of the service."""
        hand = geom.Transform3D(HAND.translation + np.array([x, 0.0, 0.0]), HAND.rotation)
        seen = _with_current_view(self._service, buttons)
        return webxr.controller_message({RIGHT: hand}, {RIGHT: seen}, next(self._sent_ms))

    def poll(self, page: webxr._ControllerStream | None = None, *messages: dict) -> None:
        """Send ``messages`` on the controller channel of ``page``, and let the bridge read the last sample."""
        if page is not None:
            for message in messages:
                page.take_from_channel(json.dumps(message))
        next(self._loop)


@pytest.fixture
def headset_pages(service: TeleopService) -> Iterator[_HeadsetPages]:
    with pimm.World() as world:
        yield _HeadsetPages(service, world)


@pytest.mark.parametrize('release_read', [True, False], ids=['release_read', 'release_overwritten'])
def test_a_page_that_takes_control_drives_no_arm_until_its_own_press_of_a(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    headset_pages: _HeadsetPages,
    release_read: bool,
):
    connection = _readied_connection(service, socket_path, connect)
    pages, first = headset_pages, headset_pages.connect()
    pages.poll(first, pages.message(_buttons()))
    pages.poll(first, pages.message(_buttons(presses={Button.A: 1})))
    assert ACTION in connection.frame(FRAME_REQUEST)
    # Two presses that no frame applied yet
    pages.poll(first, pages.message(_buttons(presses={Button.A: 3})))
    first.close()
    if release_read:
        pages.poll()
    second = pages.connect()
    # The second page holds A and B from before it takes control, half a metre from the hand of the first page
    held = _buttons(a=1.0, b=1.0, presses={Button.A: 8, Button.B: 4})
    pages.poll(second, pages.message(held, x=0.5))
    time.sleep(HOLD_SEC + 0.05)
    pages.poll(second, pages.message(held, x=0.5))
    assert connection.frame(FRAME_REQUEST) == {}
    assert not service.state().control
    off = Badge('Control off: connection lost (A: on)', TeleopService.CONTROL_OFF_COLOUR)
    assert off in service.view_text().lines
    pages.poll(second, pages.message(_buttons(presses={Button.A: 9, Button.B: 4}), x=0.5))
    target = connection.frame(FRAME_REQUEST)[ACTION]
    assert target[:3] == pytest.approx(FRAME_REQUEST[protocol.EE_POSE][:3]), 'control starts where the arm is'
    connection.close()


def test_an_open_page_gets_no_control_when_the_holder_disconnects_in_a_trial_and_the_holder_gets_it_back(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], headset_pages: _HeadsetPages
):
    pages, viewer, holder = headset_pages, headset_pages.connect(), headset_pages.connect()
    connection = _readied_connection(service, socket_path, connect)
    pages.poll(holder, pages.message(_buttons()))
    pages.poll(holder, pages.message(_buttons(presses={Button.A: 1})))
    assert ACTION in connection.frame(FRAME_REQUEST)
    holder.close()
    for count in range(3):
        pages.poll(viewer, pages.message(_buttons(presses={Button.A: count}), x=0.5))
        assert connection.frame(FRAME_REQUEST) == {}
    again = pages.connect()
    pages.poll(again, pages.message(_buttons(presses={Button.A: 1})))
    assert connection.frame(FRAME_REQUEST) == {}, 'control is off after the holder connects again'
    pages.poll(viewer, pages.message(_buttons(presses={Button.A: 4}), x=0.5))
    pages.poll(again, pages.message(_buttons(presses={Button.A: 2})))
    assert ACTION in connection.frame(FRAME_REQUEST)
    connection.close()


@pytest.mark.parametrize('settings', [{}, {'operator_position': None}], ids=['clutch', 'umi'])
@pytest.mark.parametrize('release_read', [True, False], ids=['release_read', 'release_overwritten'])
def test_an_open_page_gets_no_control_when_the_holder_disconnects_before_the_trial_of_its_ready_runs(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    headset_pages: _HeadsetPages,
    settings: dict[str, None],
    release_read: bool,
):
    pages, viewer, holder = headset_pages, headset_pages.connect(), headset_pages.connect()
    connection = connect(socket_path, session_query(**settings))
    _until_phase(service, Phase.READY_WAIT)
    pages.poll(holder, pages.message(_buttons()))
    # The wait for Ready needs the lock to start the trial
    with service._changed:
        pages.poll(holder, pages.message(_buttons(presses={Button.B: 1})))
        assert service.phase is Phase.READY_WAIT
        holder.close()
        if release_read:
            pages.poll()
        pages.poll(viewer, pages.message(_buttons(), x=0.05))
    connection.wait_open()
    for count in range(3):
        pages.poll(viewer, pages.message(_buttons(presses={Button.A: count}), x=0.05 * count))
        assert connection.frame(FRAME_REQUEST) == {}
    connection.close()
    _until_cleared(service)
    pages.poll()
    pages.poll(viewer, pages.message(_buttons()))
    assert service.state().tracked, 'the open page gets control after the trial'


@pytest.mark.parametrize('paused', [False, True], ids=['model', 'paused'])
def test_a_disconnect_of_the_holder_fails_a_takeover_and_the_next_holder_starts_the_next_one_with_a_fresh_ready(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    headset_pages: _HeadsetPages,
    paused: bool,
):
    pages, viewer, holder = headset_pages, headset_pages.connect(), headset_pages.connect()
    connection = connect(socket_path, session_query(takeover=True))
    _until_phase(service, Phase.READY_WAIT)
    pages.poll(holder, pages.message(_buttons()))
    pages.poll(holder, pages.message(_buttons(presses={Button.B: 1})))
    connection.wait_open()
    assert connection.frame(FRAME_REQUEST) == {}
    if paused:
        for count in (1, 2):
            pages.poll(holder, pages.message(_buttons(presses={Button.A: count, Button.B: 1})))
            connection.frame(FRAME_REQUEST)
    assert service.state().paused is paused
    pages.poll(viewer, pages.message(_buttons(presses={Button.B: 2})))
    holder.close()
    pages.poll(viewer, pages.message(_buttons(presses={Button.B: 3})))
    with pytest.raises(RuntimeError, match='Lost tracking of the right controller'):
        connection.frame(FRAME_REQUEST)
    connection.close()
    _until_cleared(service)
    again = connect(socket_path, session_query(takeover=True))
    _until_phase(service, Phase.READY_WAIT)
    pages.poll()
    # The presses of B from before the page took control are no Ready
    pages.poll(viewer, pages.message(_buttons(presses={Button.B: 4})))
    with pytest.raises(TimeoutError):
        again.opening.result(timeout=0.05)
    pages.poll(viewer, pages.message(_buttons(presses={Button.B: 5})))
    again.wait_open()
    assert again.frame(FRAME_REQUEST) == {}


def test_a_trial_after_a_restart_of_the_service_waits_for_a_fresh_ready(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], headset_pages: _HeadsetPages
):
    connection = connect(socket_path)
    _until_phase(service, Phase.READY_WAIT)
    pages, page = headset_pages, headset_pages.connect()
    # The page stayed open over the restart, so it counts on
    for _ in range(2):
        pages.poll(page, pages.message(_buttons(b=1.0, presses={Button.B: 3})))
    with pytest.raises(TimeoutError):
        connection.opening.result(timeout=0.05)
    pages.poll(page, pages.message(_buttons(presses={Button.B: 4})))
    connection.wait_open()
    connection.close()


@needs_node
@pytest.mark.parametrize(('take_over', 'pause'), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize(
    ('lost_buttons', 'pose'), [([False] * 6, 'no_grip_pose'), (None, 'pose'), ([False] * 5, 'pose')]
)
@pytest.mark.parametrize('miss', ['late', 'dropped', 'busy', 'overwritten'])
def test_takeover_fails_on_a_loss_of_tracking_that_no_sample_of_the_service_shows(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    headset_pages: _HeadsetPages,
    take_over: bool,
    pause: bool,
    lost_buttons: list[bool] | None,
    pose: str,
    miss: str,
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    if take_over:
        _press_a(service, connection)
    if pause:
        _press_a(service, connection)
        assert service.state().paused
    # Lose the pose, gamepad or a required button for one frame in each control state.
    loss = _frame(channel=_Channel.BUSY if miss == 'busy' else _Channel.OPEN)
    loss['hands'][RIGHT] = [lost_buttons, pose]
    frames = [_frame(), loss, _frame()]
    tracked, lost, recovered = (None if packet is None else packet[1] for packet in _page_packets(frames))
    assert (lost is None) == (miss == 'busy')
    assert recovered is not None and recovered[webxr.LOSSES_FIELD] == {webxr.LEFT: 0, webxr.RIGHT: 1}
    polls = {
        # The channel is unordered, so the lost frame can come after the next one
        'late': [[tracked], [recovered], [lost]],
        'dropped': [[tracked], [recovered]],
        'busy': [[tracked], [recovered]],
        'overwritten': [[tracked], [lost, recovered]],
    }[miss]
    page = headset_pages.connect()
    for messages in polls:
        headset_pages.poll(page, *messages)
    with pytest.raises(RuntimeError, match='Lost tracking of the right controller'):
        connection.frame(FRAME_REQUEST)


def test_a_delayed_scripted_sample_cannot_turn_a_handback_into_complete(monkeypatch: pytest.MonkeyPatch):
    # The wire delivers two samples from a 50 ms pulse 220 ms apart.
    now = _FakeTime()
    monkeypatch.setattr(scripted_headset, 'time', now)
    messages = []
    released = threading.Event()

    def send(text: str):
        if not released.is_set():
            messages.append(json.loads(text))
        now.sleep(0.025)
        if len(messages) == 3:
            released.set()

    hand = scripted_headset._Hand(cast(Any, types.SimpleNamespace(send=send)), 40, 30, 0.1, 0.02, 8)
    hand.check_tap_rate(0.2)
    hand.press(Button.B, command.PageState(Phase.READY_WAIT, False, button_view=1))
    hand.release()
    hand.tap_hand_back(command.PageState(Phase.RUNNING, True, button_view=2), 0.2)
    with hand:
        assert released.wait(5)
    hand.check()
    controls = ControlMap(0.2)
    headset = HeadsetControls(HEADSET_LAYOUT[RIGHT])
    controls.observe(headset.sample(_buttons(presses={Button.B: 1})), 0)
    events = []
    for at, message in zip((10, 230, 255), messages, strict=True):
        _, buttons = webxr.parse_controller_message(message)
        right = buttons[RIGHT]
        assert right is not None
        events.extend(controls.events(headset.sample(right), at * 1_000_000, hand_back=True))
    assert events == []


class _Pedal(_Headset):
    """A pedal that sends the controls of the right controller every 10 ms, with no pose, as a device with only
    controls (`TeleopService.take_controls`). A is the clutch and B is confirm."""

    def _send(self) -> None:
        controls = HeadsetControls(HEADSET_LAYOUT[webxr.RIGHT])
        while not self._stop.is_set():
            if self.sending:
                self._service.take_controls(controls.sample(self.buttons))
                self.sent += 1
            time.sleep(0.01)


def _ready_from(service: TeleopService, other: _Headset, device: _Headset, ready: str) -> None:
    """Wait for Ready, see the line ``ready``, press confirm on ``other`` and see that it is no Ready, then press
    confirm on ``device``."""
    _until_phase(service, Phase.READY_WAIT, 60)
    assert ready in service.view_text().lines
    other.press(b=1.0)
    time.sleep(0.2)
    assert service.phase is Phase.READY_WAIT, f'{ready} is the only Ready'
    device.press(b=1.0)


@pytest.fixture
def both_service(socket_path: Path, leaders: dict[str | None, _Leader]) -> Iterator[TeleopService]:
    """A service with the headset and the leader arms, whose leaders take their controls from a pedal."""
    with TeleopService(
        ServedUnixSocket(socket_path), 60.0, 60.0, HOLD_SEC, leaders=leaders, leader_control_names=LEADER_PEDALS
    ) as served:
        yield served


def test_a_session_that_names_no_input_drives_with_the_headset_and_the_pedal_does_not_count(
    both_service: TeleopService, socket_path: Path, runtime: Executor
):
    with _Headset(both_service) as headset, _Pedal(both_service) as pedal:
        with _in_thread(_ready_from, both_service, pedal, headset, 'Press B: Ready'):
            run = start_policy(runtime, _policy(socket_path), offered=OBS)
        assert both_service.state().teleop_input is TeleopInput.HEADSET
        pedal.hold(a=1.0)
        _assert_no_commands(both_service, run)
        headset.press(a=1.0)
        _drive_until(run, lambda _: both_service.state().control)
        headset.pose = geom.Transform3D(HAND.translation + np.array([0.0, 0.0, 0.05]), HAND.rotation)
        _drive_until(run, _is_move)
        run.close()


def test_a_session_that_names_the_leaders_drives_with_the_leaders_and_the_headset_does_not_count(
    both_service: TeleopService, leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor
):
    left = keys.LEFT_ARM
    with _Headset(both_service) as headset, _Pedal(both_service) as pedal:
        with _in_thread(_ready_from, both_service, headset, pedal, 'Press the right pedal: Ready'):
            run = start_policy(
                runtime, _policy(socket_path, arms='BIMANUAL', teleop_input='LEADERS'), offered=LEADER_OBS
            )
        assert both_service.state().teleop_input is TeleopInput.LEADERS
        headset.hold(a=1.0)
        leaders[left].joints = FOLLOWER_JOINTS[left]
        _assert_no_commands(both_service, run, LEADER_OBS)
        pedal.hold(a=1.0)
        step = _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        np.testing.assert_allclose(_joints(step, left), FOLLOWER_JOINTS[left])
        run.close()
    _until_cleared(both_service)
    assert both_service.state().teleop_input is TeleopInput.HEADSET


def test_a_pedal_press_in_the_first_sample_of_a_leader_trial_is_ready(
    both_service: TeleopService, socket_path: Path, runtime: Executor
):
    def pedal(confirms: int, views: dict[Control, int | None]) -> ControlSample:
        return ControlSample(frozenset(), {Control.CLUTCH: 0, Control.CONFIRM: confirms}, press_views=views)

    def ready() -> None:
        _until_phase(both_service, Phase.READY_WAIT, 60)
        both_service.take_controls(pedal(1, {Control.CONFIRM: both_service.state().button_view}))

    # The pedal sends while no trial runs, and its next sample after the start of the trial presses confirm
    both_service.take_controls(pedal(0, {}))
    with _in_thread(ready):
        run = start_policy(runtime, _policy(socket_path, arms='BIMANUAL', teleop_input='LEADERS'), offered=LEADER_OBS)
    assert both_service.phase is Phase.RUNNING
    run.close()


def test_a_left_press_in_a_leader_trial_does_not_engage_the_left_arm_in_the_next_headset_trial(
    both_service: TeleopService, socket_path: Path, runtime: Executor
):
    headset = _Headset(both_service)
    with headset, _Pedal(both_service) as pedal:
        run = _readied_run(both_service, pedal, runtime, socket_path, arms='BIMANUAL', teleop_input='LEADERS')
        headset.left_buttons = _buttons(a=1.0)
        headset._samples(3)
        headset.left_buttons = _buttons()
        headset._samples(3)
        # The left controller is out of sight until the next headset trial runs
        headset.left_pose = None
        left, headset._left_buttons = headset.left_buttons, cast(ControllerButtons, None)
        # A trial that answered one frame stays for a client that reconnects
        _drive(run, 0.1, obs=LEADER_OBS)
        run.close()
        _until_cleared(both_service)
        run = _readied_run(both_service, headset, runtime, socket_path, leader_obs=BIMANUAL_OBS, arms='BIMANUAL')
        headset.left_pose, headset._left_buttons = LEFT_HAND, left
        headset._samples(5)
        _drive(run, 0.3, obs=BIMANUAL_OBS)
        assert not both_service.state().control, 'the left press of the leader trial engages no arm'
        run.close()


def test_a_headset_session_never_opens_the_leaders_and_a_leader_session_opens_them_until_the_next_headset_session(
    both_service: TeleopService, leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor
):
    for leader in leaders.values():
        leader.open_fails = ConnectionError('the leader does not answer')
    with _Headset(both_service) as headset:
        run = _readied_run(both_service, headset, runtime, socket_path, leader_obs=OBS)
        # A trial that answered one frame stays for a client that reconnects
        _drive(run, 0.1)
        run.close()
    _until_cleared(both_service)
    assert [leader.opens for leader in leaders.values()] == [0, 0]

    with pytest.raises(RuntimeError, match='the leader does not answer'):
        _client(socket_path, session_query(arms='BIMANUAL', teleop_input='LEADERS')).new_session()
    assert both_service.phase is Phase.IDLE
    for leader in leaders.values():
        leader.open_fails = None
    with _Pedal(both_service) as pedal:
        run = _readied_run(both_service, pedal, runtime, socket_path, arms='BIMANUAL', teleop_input='LEADERS')
        assert [leader.opens for leader in leaders.values()] == [1, 1]
        # A trial that answered one frame stays for a client that reconnects
        _drive(run, 0.1, obs=LEADER_OBS)
        run.close()
    _until_cleared(both_service)
    assert both_service.leader_link is not None and both_service.leader_link.state is LinkState.HELD

    with _Headset(both_service) as headset:
        run = _readied_run(both_service, headset, runtime, socket_path, leader_obs=OBS)
        _until_true(lambda: [(leader.rests, leader.closes) for leader in leaders.values()] == [(1, 1), (1, 1)])
        assert both_service.leader_link.state is LinkState.CLOSED
        run.close()
