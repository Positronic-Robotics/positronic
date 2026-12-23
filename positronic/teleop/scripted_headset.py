"""A scripted headset: it does the trials of ``positronic teleop`` with no person, for a timing run.

It sends a sample of the right controller at the rate of a headset on ``/ws``, as the phone page does, and reads the
phase of the trial from the page state. In each trial it presses Ready, turns control on, moves the hand on a circle,
and holds B for Complete. Start it beside the service and a run with ``--timing=True``:

    uv run --locked python -m positronic.teleop.scripted_headset --page='https://127.0.0.1:5005/#key=<key>' --trials=3

``--page`` is the page URL that the banner of the service prints, with the pairing key in its fragment.
"""

import json
import logging
import math
import ssl
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from urllib.parse import parse_qs, urlencode, urlsplit

import configuronic as cfn
import httpx
import numpy as np
from websockets.sync.client import connect
from websockets.sync.connection import Connection

from pimm.logging import init_logging
from positronic import geom
from positronic.drivers.webxr import (
    CONTROLLER_PATH,
    PAIRING_FIELD,
    RIGHT,
    STATE_PATH,
    ControllerButtons,
    controller_message,
)
from positronic.utils import check_finite_nonnegative, check_finite_positive, check_positive_int

from .command import PageState
from .controls import hand_back_tap_sec
from .service import Button, Event, Phase, TeleopService

logger = logging.getLogger(__name__)

_STATE_POLL_SEC = 0.05


def _buttons(*down: Button) -> tuple[float, ...]:
    return tuple(1.0 if button in down else 0.0 for button in range(max(Button) + 1))


class _Hand:
    """The right controller. A thread sends its pose and its buttons to the page at ``rate_hz``."""

    # The pose before control comes on, in the reference space of the page.
    _REST = geom.Transform3D(np.array([0.0, 1.0, -0.3]), geom.Rotation.identity)

    def __init__(
        self,
        websocket: Connection,
        rate_hz: float,
        view_fps: float,
        min_hold_sec: float,
        radius: float,
        circle_sec: float,
    ):
        self._websocket = websocket
        self._period_sec = 1 / rate_hz
        # The service reads the latest sample once in each period of its view rate. A hold of two periods of the slower
        # rate puts at least one sample of each state of the buttons in a read of the service.
        self._hold_sec = max(min_hold_sec, 2 * self._period_sec, 2 / view_fps)
        self._radius = radius
        self._circle_sec = circle_sec
        self._buttons = ControllerButtons(_buttons(), (0,) * len(_buttons()))
        # Start and duration of the current circle. A delayed poll must not prolong the movement.
        self.motion: tuple[float, float] | None = None
        self._sample_sec = max(self._period_sec, 1 / view_fps)
        self._tap_sec = 0.0
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._send, name='scripted-headset', daemon=True)

    @property
    def buttons(self) -> tuple[float, ...]:
        return self._buttons.values

    @buttons.setter
    def buttons(self, values: tuple[float, ...]) -> None:
        """Set the button values, and count a press of each button that goes down, as the page does."""
        previous = self._buttons
        presses = tuple(
            count + (value > 0.5 and was <= 0.5)
            for count, value, was in zip(previous.presses, values, previous.values, strict=True)
        )
        self._buttons = ControllerButtons(values, presses)

    def check_tap_rate(self, hold_sec: float) -> None:
        """Leave time to send and read both edges before the tap expires."""
        if self._sample_sec >= hand_back_tap_sec(hold_sec) / 2:
            raise ValueError('Raise rate_hz and view_fps so the service can read a short handback tap')

    def tap_hand_back(self, hold_sec: float) -> None:
        """Pulse B with its nonzero count from Ready. A new press could answer Yes."""
        self._tap_sec = hand_back_tap_sec(hold_sec) / 2

    def hold_complete(self) -> None:
        """Hold B without a press. Only a press can answer Yes or ready a later assignment."""
        self._buttons = ControllerButtons(_buttons(Button.B), self._buttons.presses)

    def __enter__(self) -> '_Hand':
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    def _pose(self, now: float) -> geom.Transform3D:
        motion = self.motion
        if motion is None:
            return self._REST
        start, duration = motion
        angle = 2 * math.pi * min(duration, max(0.0, now - start)) / self._circle_sec
        offset = self._radius * np.array([math.cos(angle) - 1, 0.0, math.sin(angle)])
        return geom.Transform3D(self._REST.translation + offset, self._REST.rotation)

    def _send(self) -> None:
        next_send = time.monotonic()
        tap_until = 0.0
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                buttons = self._buttons
                # Start the pulse on its first send. A delayed page poll must not prolong it.
                if self._tap_sec:
                    tap_until, self._tap_sec = now + self._tap_sec, 0.0
                if now < tap_until:
                    buttons = ControllerButtons(_buttons(Button.B), buttons.presses)
                message = controller_message({RIGHT: self._pose(now)}, {RIGHT: buttons})
                self._websocket.send(json.dumps(message))
                next_send += self._period_sec
                now = time.monotonic()
                if next_send < now:
                    # A late send skips the slots that it missed, so the thread sends no burst to catch up.
                    next_send += math.ceil((now - next_send) / self._period_sec) * self._period_sec
                self._stop.wait(next_send - now)
        except Exception as error:
            self._error = error

    def check(self) -> None:
        """Raise when the thread stopped sending."""
        if self._error is not None:
            raise RuntimeError('The scripted headset stopped sending samples') from self._error

    @property
    def hold_sec(self) -> float:
        """The shortest release of a button after a press."""
        return self._hold_sec


class _Page:
    """The page state of the service, which the scripted headset polls."""

    def __init__(self, client: httpx.Client, hand: _Hand, *, strict: bool):
        self._client = client
        self._hand = hand
        self._strict = strict

    def state(self, within: float = math.inf) -> PageState:
        self._hand.check()
        deadline = time.monotonic() + within
        timeout = min(within, 5.0)
        fields = self._client.get(STATE_PATH, timeout=timeout).raise_for_status().json()
        self._hand.check()
        if time.monotonic() > deadline:
            raise TimeoutError('Late headset page state')
        # The page state is empty until the service sends its first one.
        if not fields:
            return PageState(Phase.IDLE, control=False)
        state = PageState(**fields)
        if self._strict and state.takeover is not None and state.tracked:
            # The WebXR process can keep returning its last published state after the service stalls.
            if state.valid_until is None or not time.monotonic() < state.valid_until:
                raise TimeoutError('Expired headset tracking or camera state')
        return replace(state, phase=Phase(state.phase))

    def until(self, condition: Callable[[PageState], bool], within: float = math.inf) -> PageState | None:
        """The first page state that passes ``condition``, or ``None`` when none does within ``within`` seconds."""
        deadline = time.monotonic() + within
        while True:
            remaining = deadline - time.monotonic()
            if self._strict and remaining <= 0:
                return None
            state = self.state()
            remaining = deadline - time.monotonic()
            if condition(state):
                # A state that passes after the deadline does not count in a strict wait.
                if self._strict and remaining < 0:
                    raise TimeoutError('Late headset page state')
                return state
            if remaining <= 0:
                return None
            time.sleep(min(_STATE_POLL_SEC, remaining))


def _press_until(
    page: _Page, hand: _Hand, button: Button, seen: Callable[[PageState], bool], again_after: float = math.inf
) -> PageState:
    """Hold ``button`` until the page state passes ``seen``, then release it for ``hand.hold_sec``. When the page does
    not pass ``seen`` within ``again_after``, release the button and press it again.

    The press lasts until the page shows its effect: a loaded service can read no sample in a hold of fixed length. The
    release makes the next press of the button a new press. A press again recovers a release that the service missed,
    and a press that the WebXR driver dropped because it came late.
    """
    while True:
        logger.info('The scripted headset presses %s', button.name)
        hand.buttons = _buttons(button)
        state = page.until(seen, within=again_after)
        hand.buttons = _buttons()
        if state is not None:
            time.sleep(hand.hold_sec)
            return state
        # The page polls while the button is up, so a late effect of the press still ends the wait.
        if (state := page.until(seen, within=hand.hold_sec)) is not None:
            return state


def _trial(page: _Page, hand: _Hand, trial_sec: float, response_sec: float) -> None:
    def awaits_ready(state: PageState) -> bool:
        if state.leader_takeover or state.takeover is not None or state.paused is not None:
            raise RuntimeError('Expected an ordinary trial. Use --handoffs for a takeover')
        return state.phase is Phase.READY_WAIT

    page.until(awaits_ready)
    # A trial that ends at once after Ready, for example by a short timeout, can end before this poll sees it run.
    ready = _press_until(page, hand, Button.B, lambda state: not awaits_ready(state), response_sec)
    if ready.phase is not Phase.RUNNING:
        logger.warning('The trial ended before the scripted headset saw it run')
        return
    clutch = _press_until(
        page, hand, Button.A, lambda state: state.control or state.phase is not Phase.RUNNING, response_sec
    )
    if clutch.phase is not Phase.RUNNING or not clutch.control:
        logger.warning('The trial ended before the scripted headset turned control on')
        return
    hand.motion = (time.monotonic(), trial_sec)
    if page.until(lambda state: state.phase is not Phase.RUNNING, within=trial_sec) is None:
        hand.hold_complete()
        try:
            page.until(lambda state: state.phase is not Phase.RUNNING)
        finally:
            hand.buttons = _buttons()
        time.sleep(hand.hold_sec)
    hand.motion = None


class _Takeover:
    """One assigned trial. Send each press once. A late second press would undo the first."""

    def __init__(self, page: _Page, hand: _Hand, response_sec: float):
        self._page = page
        self._hand = hand
        self._response_sec = max(response_sec, 2 * hand.hold_sec)

    def _press(self, button: Button, seen: Callable[[PageState], bool]) -> None:
        self._hand.buttons = _buttons(button)
        try:
            state = self._page.until(seen, within=self._response_sec)
        finally:
            self._hand.buttons = _buttons()
        if state is None:
            raise TimeoutError(f'The headset page did not acknowledge {button.name}')
        time.sleep(self._hand.hold_sec)

    def _hand_back(self, hold_sec: float, seen: Callable[[PageState], bool]) -> None:
        self._hand.tap_hand_back(hold_sec)
        time.sleep(min(0.05, hold_sec / 8))
        if self._page.until(seen, within=self._response_sec) is None:
            raise TimeoutError('The headset page did not confirm a handback')
        time.sleep(self._hand.hold_sec)

    def _finish(self, hold_sec: float, model_selected: Callable[[PageState], bool]) -> None:
        def ended(state: PageState) -> bool:
            if state.phase is not Phase.RUNNING:
                return True
            if not model_selected(state):
                raise RuntimeError('Control changed during the completion hold')
            return False

        self._hand.hold_complete()
        try:
            if self._page.until(ended, within=hold_sec + self._response_sec) is None:
                raise TimeoutError('The trial did not end during the completion hold')
        finally:
            self._hand.buttons = _buttons()
        logger.warning('Trial stopped. Completion unconfirmed. Check the recorded policy end, sources and verdict.')

    def _monitor(self, selected: Callable[[PageState], bool], seconds: float) -> None:
        """Keep checking the selected source. Allow the full response time on the last read."""
        until = time.monotonic() + seconds
        while True:
            if not selected(self._page.state(self._response_sec)):
                raise RuntimeError('Control changed during a scripted interval')
            remaining = until - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(_STATE_POLL_SEC, remaining))

    def run(self, count: int, model_sec: float, trial_sec: float) -> None:
        ready = self._page.until(
            lambda state: state.phase is Phase.READY_WAIT and state.tracked, within=self._response_sec
        )
        if ready is None:
            raise TimeoutError('Start the scripted handoffs while the station waits for Ready')
        if ready.takeover is None or ready.hold_sec is None:
            raise RuntimeError('The service must show a single-arm takeover before Ready')
        if ready.paused is None:
            raise RuntimeError('The service must support pausing a correction before scripted handoffs')
        if not ready.cameras:
            raise RuntimeError('The trial must declare its cameras before Ready')
        self._hand.check_tap_rate(ready.hold_sec)

        def has_views(state: PageState) -> bool:
            if state.phase is not Phase.RUNNING or state.takeover != ready.takeover or not state.tracked:
                raise RuntimeError('The trial stopped, changed or lost tracking')
            return state.cameras == ready.cameras and state.live == ready.cameras

        def selected(state: PageState, operator: bool) -> bool:
            if not has_views(state):
                raise RuntimeError('The trial lost a camera feed')
            if state.paused is not False or state.confirm_tap == Event.YES:
                raise RuntimeError('The scripted trial paused, needs approval or lost its takeover controls')
            return state.control == operator

        self._press(Button.B, lambda state: state.phase is not Phase.READY_WAIT)
        # A takeover feed counts as live for FEED_SEC after an image, so the first image gets as long. The page then
        # shows it within the response time.
        if self._page.until(has_views, within=TeleopService.FEED_SEC + self._response_sec) is None:
            raise TimeoutError('The trial did not show all camera feeds')
        for _ in range(count):
            self._monitor(lambda state: selected(state, False), model_sec)
            self._press(Button.A, lambda state: selected(state, True))
            if not selected(self._page.state(self._response_sec), True):
                raise RuntimeError('Control returned to the model before the hand moved')
            self._hand.motion = (time.monotonic(), trial_sec)
            self._monitor(lambda state: selected(state, True), trial_sec)
            self._hand_back(ready.hold_sec, lambda state: selected(state, False))
            self._hand.motion = None
        self._monitor(lambda state: selected(state, False), model_sec)
        self._finish(ready.hold_sec, lambda state: selected(state, False))


_WEBSOCKET_SCHEMES = {'http': 'ws', 'https': 'wss'}


@cfn.config(
    rate_hz=72.0,
    view_fps=30.0,
    response_sec=1.0,
    min_hold_sec=0.2,
    trial_sec=20.0,
    radius=0.05,
    circle_sec=4.0,
    handoffs=0,
    model_sec=5.0,
)
def drive(
    page: str,
    trials: int,
    rate_hz: float,
    view_fps: float,
    response_sec: float,
    min_hold_sec: float,
    trial_sec: float,
    radius: float,
    circle_sec: float,
    handoffs: int,
    model_sec: float,
) -> None:
    """Do ``trials`` trials on the page of ``positronic teleop`` at the URL ``page``, which has the pairing key in its
    fragment. Each trial moves the hand for ``trial_sec`` on a circle of ``radius``, once each ``circle_sec``.
    ``view_fps`` is the ``--webxr.video_fps`` of the service. ``response_sec`` is the longest time that the page takes
    to show the effect of a press. Keep it above twice the ``--webxr.stale_limit`` of the service, so a press that the
    service counts shows before the next press. A loaded machine needs a longer one.
    ``min_hold_sec`` is the shortest release of a button after a press; a loaded machine needs a longer one.
    With ``handoffs`` above zero, start at Ready. Allow ``model_sec`` for the model before each takeover and
    after the last handback, and the operator drives for ``trial_sec`` in each takeover. The first model interval starts
    when the page shows all camera feeds.

    The page of the service has a self-signed certificate, so the scripted headset does not check it.
    """
    check_positive_int(trials, 'trials')
    if type(handoffs) is not int or handoffs != 0:
        check_positive_int(handoffs, 'handoffs')
    if handoffs and trials != 1:
        raise ValueError('Run scripted handoffs for one assigned trial at a time')
    for name, value in (
        ('rate_hz', rate_hz),
        ('view_fps', view_fps),
        ('response_sec', response_sec),
        ('min_hold_sec', min_hold_sec),
        ('trial_sec', trial_sec),
        ('circle_sec', circle_sec),
        ('model_sec', model_sec),
    ):
        check_finite_positive(value, name)
    check_finite_nonnegative(radius, 'radius')
    url = urlsplit(page)
    if handoffs and url.hostname not in ('localhost', '127.0.0.1', '::1'):
        raise ValueError('Scripted handoffs require the local service and its monotonic clock')
    key = parse_qs(url.fragment).get(PAIRING_FIELD, [''])[-1]
    if not key:
        raise ValueError(f'page must have the pairing key in its fragment, #{PAIRING_FIELD}=<key>, got {page!r}')
    url = url._replace(fragment='')
    tls = ssl.create_default_context()
    tls.check_hostname = False
    tls.verify_mode = ssl.CERT_NONE
    controller_url = url._replace(
        scheme=_WEBSOCKET_SCHEMES[url.scheme], path=CONTROLLER_PATH, query=urlencode({PAIRING_FIELD: key})
    ).geturl()
    with (
        # `connect` refuses a TLS context for a ws URL.
        connect(controller_url, ssl=tls if url.scheme == 'https' else None) as websocket,
        httpx.Client(base_url=url.geturl(), verify=tls) as client,
        _Hand(websocket, rate_hz, view_fps, min_hold_sec, radius, circle_sec) as hand,
    ):
        for trial in range(trials):
            view = _Page(client, hand, strict=bool(handoffs))
            if handoffs:
                _Takeover(view, hand, response_sec).run(handoffs, model_sec, trial_sec)
            else:
                _trial(view, hand, trial_sec, response_sec)
                logger.info('The scripted headset did trial %d of %d', trial + 1, trials)


if __name__ == '__main__':
    init_logging()
    cfn.cli(drive)
