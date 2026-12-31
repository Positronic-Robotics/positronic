"""Finds a PhysX scene that can simulate no more, and ends the env server of that scene.

PhysX only reports such a failure, for example when the memory of the GPU runs out while it steps. Isaac Lab steps the
scene again, and reads the poses that the broken scene leaves.
"""

import os
import sys
import traceback
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from typing import Any

if __package__:
    from .server import EnvLost, EnvProtocol
else:
    from server import EnvLost, EnvProtocol


class PhysxErrors:
    """Keeps the first error of PhysX's error event stream after which PhysX does not simulate.

    ``fatal_events`` holds the types of the events that always mean this. PhysX says it in the text of any other event,
    and the stream also carries errors that harm no scene. The step in which the memory of the GPU runs out reports only
    CUDA errors, and it already gives wrong poses.
    """

    _ERROR = 'errorString'
    _FATAL_TEXTS = ('Simulation cannot continue', 'CUDA error')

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
        fatal = event.type in self._fatal_events or any(fatal_text in text for fatal_text in self._FATAL_TEXTS)
        if self._failure is None and fatal:
            self._failure = text


class PhysxEnv(EnvProtocol):
    """``env``, whose reset or step raises ``EnvLost`` when PhysX can simulate no more after it.

    ``physics_failure`` gives why, or None (``PhysxErrors.failure``).
    """

    def __init__(self, env: EnvProtocol, physics_failure: Callable[[], str | None]):
        self._env = env
        self._physics_failure = physics_failure

    @contextmanager
    def _lost_with_physx(self) -> Iterator[None]:
        try:
            yield
        finally:  # The broken scene can also be the cause of an exception of the env.
            if (failure := self._physics_failure()) is not None:
                raise EnvLost(f'PhysX stopped: {failure}')

    def tasks(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        return self._env.tasks(spec)

    @property
    def num_slots(self) -> int:
        return self._env.num_slots

    def reset(self, token: Any, draws: dict[int, Any], slots: int | None = None) -> dict[str, Any]:
        with self._lost_with_physx():
            return self._env.reset(token, draws, slots)

    def reset_slot(self, token: Any, draw: Any, slot: int) -> dict[str, Any]:
        with self._lost_with_physx():
            return self._env.reset_slot(token, draw, slot)

    def step(self, actions: dict[int, dict[str, Any]]) -> dict[str, Any]:
        with self._lost_with_physx():
            return self._env.step(actions)

    def close(self) -> None:
        self._env.close()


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
