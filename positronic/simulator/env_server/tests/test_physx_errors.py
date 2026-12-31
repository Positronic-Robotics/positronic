"""The errors that end a PhysX scene, on a stand-in for PhysX's error event stream."""

import subprocess
import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from positronic.simulator.env_server import physx_errors, server
from positronic.simulator.env_server.physx_errors import PhysxEnv, PhysxErrors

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
        (_ERROR, 'PhysX error: getRigidDynamicData: CUDA error, code 2'),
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


_FAILURE = 'Scene state is corrupted. Simulation cannot continue!'


class _Scene(server.EnvProtocol):
    """An env that answers what it is asked, raises on ``raise``, and stops its PhysX on ``stop``."""

    def __init__(self):
        self.failure: str | None = None

    def tasks(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        return [spec]

    def _answer(self, asked: str) -> dict[str, Any]:
        if 'stop' in asked:
            self.failure = _FAILURE
        if 'raise' in asked:
            raise ValueError('no such scene')
        return {'asked': asked}

    def reset(self, token: Any, draws: dict[int, Any], slots: int | None = None) -> dict[str, Any]:
        return self._answer(token)

    def reset_slot(self, token: Any, draw: Any, slot: int) -> dict[str, Any]:
        return self._answer(token)

    def step(self, actions: dict[int, Any]) -> dict[str, Any]:
        return self._answer(actions[0])

    def close(self) -> None:
        pass


@pytest.fixture(
    params=[
        lambda env, asked: env.reset(asked, {0: None}, 2),
        lambda env, asked: env.reset_slot(asked, None, 0),
        lambda env, asked: env.step({0: asked}),
    ],
    ids=['reset', 'reset_slot', 'step'],
)
def ask(request: pytest.FixtureRequest) -> Callable[[str], dict[str, Any]]:
    """Asks one call of a ``PhysxEnv`` over a ``_Scene``."""
    scene = _Scene()
    env = PhysxEnv(scene, lambda: scene.failure)
    return lambda asked: request.param(env, asked)


@pytest.mark.parametrize('asked', ['stop', 'stop and raise'])
def test_an_env_is_lost_in_the_call_in_which_physx_stops(ask: Callable[[str], dict[str, Any]], asked: str):
    """An error of the env does not hide the loss, because the broken scene can be its cause."""
    assert ask('go on') == {'asked': 'go on'}

    with pytest.raises(server.EnvLost, match=_FAILURE):
        ask(asked)


def test_an_error_of_an_env_whose_physx_runs_stays_its_own(ask: Callable[[str], dict[str, Any]]):
    with pytest.raises(ValueError, match='no such scene'):
        ask('raise')
