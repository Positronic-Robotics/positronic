"""A person in the headset of the teleop service, for the DAgger tests of a takeover session. It gives each sample to
the service in the process, in place of the headset page."""

import threading
import time
from collections.abc import Callable
from enum import Enum

import numpy as np

from positronic import geom
from positronic.drivers.webxr import LEFT, RIGHT, ControllerButtons
from positronic.teleop.service import Button, Phase, TeleopService


class _Waited(Enum):
    """How a wait of the headset ended."""

    MET = 'met'
    # The headset stopped, or the time ran out
    ENDED = 'ended'


class Headset:
    """A person in the headset: Ready at each trial, then Take over once the policy drives, then control of the right
    arm on, and the right hand 5 cm up. With ``hand_back_sec``, Hand back that long after control comes on. It sends
    both controllers at 100 Hz."""

    def __init__(self, service: TeleopService, hand_back_sec: float | None = None):
        self._service = service
        self._hand_back_sec = hand_back_sec
        self._presses = [0] * (max(Button) + 1)
        self._hand = geom.Transform3D(np.array([0.1, -0.2, 1.0]), geom.Rotation.identity)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._act, daemon=True)
        self.takeovers = 0
        self.hand_backs = 0

    def _sample(self) -> None:
        buttons = ControllerButtons((0.0,) * len(self._presses), tuple(self._presses))
        poses = {LEFT: geom.Transform3D(np.array([-0.1, -0.2, 1.0])), RIGHT: self._hand}
        self._service.take_sample(poses, {LEFT: buttons, RIGHT: buttons})

    def _send_until(self, condition: Callable[[], bool], seconds: float) -> _Waited:
        """Send samples until ``condition`` holds, the headset stops, or ``seconds`` pass."""
        deadline = time.monotonic() + seconds
        while not condition():
            if self._stop.is_set() or time.monotonic() > deadline:
                return _Waited.ENDED
            self._sample()
            time.sleep(0.01)
        return _Waited.MET

    def _send_for(self, seconds: float) -> None:
        self._send_until(lambda: False, seconds)

    def _press(self, button: Button) -> None:
        self._presses[button] += 1
        self._send_for(0.05)

    def _shows(self, line: str) -> Callable[[], bool]:
        return lambda: line in self._service.view_text().lines

    def _act(self) -> None:
        while not self._stop.is_set():
            if self._send_until(lambda: self._service.phase is Phase.READY_WAIT, 60.0) is _Waited.ENDED:
                return
            self._press(Button.B)
            if self._send_until(self._shows('The policy drives'), 10.0) is _Waited.ENDED:
                return
            self._send_for(0.3)
            self._press(Button.B)
            if self._send_until(self._shows('You drive'), 10.0) is _Waited.ENDED:
                return
            self.takeovers += 1
            self._press(Button.A)
            self._hand = geom.Transform3D(self._hand.translation + np.array([0.0, 0.0, 0.05]), self._hand.rotation)
            if self._hand_back_sec is not None:
                self._send_for(self._hand_back_sec)
                self._press(Button.STICK)
                if self._send_until(self._shows('The policy drives'), 10.0) is _Waited.ENDED:
                    return
                self.hand_backs += 1
            self._send_until(lambda: self._service.phase is not Phase.RUNNING, 30.0)

    def __enter__(self) -> 'Headset':
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
