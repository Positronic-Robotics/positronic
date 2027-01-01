"""Finds a PhysX scene that can simulate no more.

PhysX only reports such a failure, for example when the memory of the GPU runs out while it steps. Isaac Lab steps the
scene again, and reads the poses that the broken scene leaves.
"""

from collections.abc import Collection
from typing import Any


class PhysxErrors:
    """Keeps the first error of PhysX's error event stream after which PhysX does not simulate.

    ``fatal_events`` holds the types of the events that always mean this. PhysX says it in the text of any other event,
    and the stream also carries errors that harm no scene.
    """

    _ERROR = 'errorString'
    _CANNOT_CONTINUE = 'Simulation cannot continue'

    def __init__(self, stream: Any, fatal_events: Collection[int]):
        self._failure: str | None = None
        self._fatal_events = fatal_events
        self._stream = stream
        # A subscription to push would call Python on the PhysX thread that fails, while the main thread holds the GIL
        # and waits for that thread. It ends when nothing refers to it.
        self._subscription = stream.create_subscription_to_pop(self._on_error)

    def failure(self) -> str | None:
        """Why PhysX simulates no more, or None. Call it on the main thread, between two steps."""
        self._stream.pump()
        return self._failure

    def _on_error(self, event: Any) -> None:
        text = str(event.payload[self._ERROR])
        if self._failure is None and (event.type in self._fatal_events or self._CANNOT_CONTINUE in text):
            self._failure = text
