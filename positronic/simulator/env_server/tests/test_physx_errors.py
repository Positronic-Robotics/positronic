"""The errors that end a PhysX scene, on a stand-in for PhysX's error event stream."""

import subprocess
import sys
from collections.abc import Callable
from types import SimpleNamespace

import pytest

from positronic.simulator.env_server import physx_errors, server
from positronic.simulator.env_server.physx_errors import PhysxErrors

_ERROR, _FATAL = 1, 2


class _Stream:
    """An event stream that keeps each event until a pump gives it to the subscriber."""

    def __init__(self):
        self._events: list[SimpleNamespace] = []

    def create_subscription_to_pop(self, on_event: Callable[[SimpleNamespace], None]) -> object:
        self._on_event = on_event
        return object()

    def push(self, kind: int, text: str) -> None:
        self._events.append(SimpleNamespace(type=kind, payload={'errorString': text}))

    def pump(self) -> None:
        while self._events:
            self._on_event(self._events.pop(0))


@pytest.mark.parametrize(
    ('kind', 'text'),
    [
        (_ERROR, 'PhysX error: Scene state is corrupted. Simulation cannot continue!'),
        (_ERROR, 'PhysX error: PhysX Internal CUDA error. Simulation cannot continue! Error code 700!'),
        (_FATAL, 'Cuda context manager error, simulation will be stopped'),
    ],
)
def test_the_first_error_that_ends_the_simulation_stays(kind: int, text: str):
    stream = _Stream()
    errors = PhysxErrors(stream, {_FATAL})

    stream.push(kind, text)
    stream.push(_FATAL, 'a later error')

    assert errors.failure() == text


def test_an_error_that_harms_no_scene_is_not_fatal():
    stream = _Stream()
    errors = PhysxErrors(stream, {_FATAL})

    stream.push(_ERROR, 'PhysX error: Non-GPU-compatible convex mesh is not able to collide with particle system.')

    assert errors.failure() is None


_LOSE_THE_ENV = f"""
import threading
from {physx_errors.__name__} import exit_when_env_lost
from {server.__name__} import EnvLost

threading.Thread(target=threading.Event().wait).start()  # holds a normal exit open, as the Isaac app does
with exit_when_env_lost():
    raise EnvLost('PhysX stopped')
"""


@pytest.mark.timeout(60.0)
def test_a_lost_env_ends_a_process_that_a_normal_exit_does_not_end():
    ended = subprocess.run([sys.executable, '-c', _LOSE_THE_ENV], capture_output=True, text=True, timeout=50.0)

    assert ended.returncode == 1
    assert 'EnvLost: PhysX stopped' in ended.stderr
