"""Finds a PhysX scene that can simulate no more, and ends the env server of that scene.

PhysX only reports such a failure, for example when the memory of the GPU runs out while it steps. Isaac Lab steps the
scene again, and reads the poses that the broken scene leaves.
"""

import os
import sys
import traceback
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from typing import Any

if __package__:
    from .server import EnvLost
else:
    from server import EnvLost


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

    @classmethod
    def of_isaac_sim(cls) -> 'PhysxErrors':
        """The errors of the PhysX in the running Isaac app, which these imports need."""
        import omni.physx  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        from omni.physx.bindings._physx import ErrorEvent  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        return cls(
            omni.physx.get_physx_interface().get_error_event_stream(),
            fatal_events={int(ErrorEvent.PHYSX_CUDA_ERROR), int(ErrorEvent.PHYSX_TOO_MANY_ERRORS)},
        )

    def failure(self) -> str | None:
        """Why PhysX simulates no more, or None. Call it on the main thread, between two steps."""
        self._stream.pump()
        return self._failure

    def _on_error(self, event: Any) -> None:
        text = str(event.payload[self._ERROR])
        if self._failure is None and (event.type in self._fatal_events or self._CANNOT_CONTINUE in text):
            self._failure = text


@contextmanager
def exit_when_env_lost() -> Iterator[None]:
    """End the process with status 1 at an ``EnvLost``. A normal exit closes the Isaac app, which does not end after
    PhysX lost the GPU."""
    try:
        yield
    except EnvLost:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
