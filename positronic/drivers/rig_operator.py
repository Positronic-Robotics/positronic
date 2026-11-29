import logging
from typing import Any

import pimm
from positronic.drivers.keyboard import KeyboardControl
from positronic.eval import keys as eval_keys

logger = logging.getLogger(__name__)


class RigOperatorKeys(KeyboardControl):
    """The keys of the rig operator, the person who resets the scene of a real rig.

    ``scene`` is the ``eval_keys.SCENE`` prepare handler: it answers a call when the rig operator presses
    ``ready_key``. ``done`` is the done signal of ``wire_embodiment``: ``success_key`` and ``failure_key`` end the
    episode with ``eval_keys.SUCCESS`` true and false.
    """

    def __init__(self, ready_key: str = 'r', success_key: str = 's', failure_key: str = 'f'):
        if len({ready_key, success_key, failure_key}) != 3:
            raise ValueError('The ready, success and failure keys must be distinct')
        super().__init__()
        self.ready_key = ready_key
        self.success_key = success_key
        self.failure_key = failure_key
        self.scene = pimm.calls.ControlSystemHandler[Any, None](self)
        self.done = pimm.ControlSystemEmitter[dict[str, Any]](self)
        self._scene_call: pimm.calls.Call[Any, None] | None = None

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock):
        try:
            yield from super().run(should_stop, clock)
        finally:
            if self._scene_call is not None:
                self._scene_call.set_exception(pimm.calls.HandlerStopped())
                self._scene_call = None

    def _each_round(self, key: str | None) -> None:
        super()._each_round(key)
        if self._scene_call is None and (call := next(self.scene.incoming(), None)) is not None:
            self._scene_call = call
            logger.info(f'Set the scene {call.request!r}, then press [{self.ready_key}]')
        if key == self.ready_key:
            if self._scene_call is None:
                logger.warning(f'[{self.ready_key}] does nothing: no scene waits to be set')
            else:
                self._scene_call.set_result(None)
                self._scene_call = None
                logger.info(f'Scene ready. Press [{self.success_key}] for success or [{self.failure_key}] for failure')
        elif key in (self.success_key, self.failure_key):
            success = key == self.success_key
            self.done.emit({eval_keys.SUCCESS: success})
            logger.info(f'Sent [{key}]: {"success" if success else "failure"}')
