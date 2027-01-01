"""How ``serve.py`` imports the robot that ``--robot`` names as ``module:Class``.

``serve.py`` runs in RoboLab's interpreter, and its import of ``env`` launches the Isaac app. Here stub ``env`` and
``server`` modules stand in for the env server's modules.
"""

import importlib.util
import sys
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from positronic.simulator.env_server import physx_errors
from positronic.simulator.env_server.server import EnvLost


class _RobolabEnv:
    """Stands in for ``env.RobolabEnv``."""

    def __init__(self, max_envs: int):
        pass

    def step(self, actions: dict[int, Any]) -> dict[int, Any]:
        return actions


_ROBOT_MODULE = """
from env import RobolabEnv


class ArmEnv(RobolabEnv):
    pass


class NotAnEnv:
    pass
"""


_ARGS = SimpleNamespace(robot='arm_env:ArmEnv', max_envs=2, host='localhost', port=1, join_deadline=1.0)


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[ModuleType]:
    """``serve.py``, with the module ``arm_env`` of a robot on the path."""
    stub_env = SimpleNamespace(
        RobolabEnv=_RobolabEnv,
        args=_ARGS,
        parser=None,
        simulation_app=SimpleNamespace(close=lambda: None),
        telemetry=SimpleNamespace(bind_from_env=nullcontext),
    )
    monkeypatch.setitem(sys.modules, 'env', stub_env)
    monkeypatch.setitem(sys.modules, 'physx_errors', physx_errors)
    monkeypatch.setitem(sys.modules, 'server', SimpleNamespace(EnvServer=None))
    (tmp_path / 'arm_env.py').write_text(_ROBOT_MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = importlib.util.spec_from_file_location('robolab_serve', Path(__file__).parents[1] / 'serve.py')
    assert spec is not None and spec.loader is not None
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)
    yield serve
    sys.modules.pop('arm_env', None)


@pytest.fixture
def robot_env(serve: ModuleType) -> Callable[[str], type]:
    return serve._robot_env


def test_a_robot_is_the_robolab_env_subclass_that_its_name_names(robot_env):
    env_class = robot_env('arm_env:ArmEnv')

    assert env_class.__name__ == 'ArmEnv'
    assert issubclass(env_class, _RobolabEnv)


@pytest.mark.parametrize('name', ['arm_env', 'arm_env:', ':ArmEnv'])
def test_a_robot_name_that_is_not_module_and_class_is_refused(robot_env, name):
    with pytest.raises(ValueError, match='module:Class'):
        robot_env(name)


def test_a_robot_name_whose_module_has_no_such_class_is_refused(robot_env):
    with pytest.raises(AttributeError, match='MissingEnv'):
        robot_env('arm_env:MissingEnv')


def test_a_class_that_is_no_robolab_env_subclass_is_refused(robot_env):
    with pytest.raises(TypeError, match='no RobolabEnv subclass'):
        robot_env('arm_env:NotAnEnv')


def test_the_served_env_is_lost_when_physx_can_simulate_no_more(serve: ModuleType, monkeypatch: pytest.MonkeyPatch):
    failures: list[str] = []
    errors = SimpleNamespace(failure=lambda: next(iter(failures), None))
    monkeypatch.setattr(physx_errors.PhysxErrors, 'of_isaac_sim', lambda: errors)
    served: list[Any] = []

    def env_server(env: Any, *_args: Any, **_kwargs: Any) -> SimpleNamespace:
        served.append(env)
        return SimpleNamespace(serve_forever=lambda: None)

    monkeypatch.setattr(serve, 'EnvServer', env_server)
    serve.main()
    (env,) = served
    assert env.step({0: 'action'}) == {0: 'action'}
    failures.append('Simulation cannot continue!')

    with pytest.raises(EnvLost, match='Simulation cannot continue!'):
        env.step({0: 'action'})
