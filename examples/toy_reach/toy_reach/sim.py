"""A point arm on a table: it moves its tip towards the last target at a capped speed, and sees one marker."""

from typing import Any

import numpy as np

import pimm
from positronic.eval import keys as eval_keys
from toy_reach import keys


class PointArm(pimm.ControlSystem):
    """The simulated device. It reads the world clock and never sets it."""

    def __init__(self, speed: float, tolerance: float, step_s: float):
        self._speed = speed
        self._tolerance = tolerance
        self._step_s = step_s
        self.position = pimm.ControlSystemEmitter[np.ndarray](self)
        self.marker = pimm.ControlSystemEmitter[np.ndarray](self)
        self.done = pimm.ControlSystemEmitter[dict](self)
        self.target = pimm.ControlSystemReceiver[np.ndarray](self)
        self.scene = pimm.calls.ControlSystemHandler[dict[str, Any], None](self)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock):
        position = np.zeros(2)
        marker = np.zeros(2)
        target = position
        last = clock.now()
        while not should_stop.value:
            for call in self.scene.incoming():
                position = np.asarray(call.request[keys.SCENE_START], dtype=float)
                marker = np.asarray(call.request[keys.SCENE_MARKER], dtype=float)
                target = position
                self.position.emit(position)
                self.marker.emit(marker)
                call.set_result(None)
            message = self.target.read()
            if message is not None and message.updated:
                target = np.asarray(message.data, dtype=float)
            now = clock.now()
            offset = target - position
            reach = self._speed * (now - last)
            distance = float(np.linalg.norm(offset))
            position = target if distance <= reach else position + offset * (reach / distance)
            last = now
            self.position.emit(position)
            if np.linalg.norm(marker - position) <= self._tolerance:
                self.done.emit({eval_keys.SUCCESS: True})
            yield pimm.Sleep(self._step_s)
