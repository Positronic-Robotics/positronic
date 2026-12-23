"""How ``serve.py`` imports the robot that ``--robot`` names as ``module:Class``.

``serve.py`` runs in RoboLab's interpreter, and its import of ``env`` launches the Isaac app. Here stub ``env`` and
``server`` modules stand in for the env server's modules.
"""

import importlib.util
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest


class _RobolabEnv:
    """Stands in for ``env.RobolabEnv``."""


_ROBOT_MODULE = """
from env import RobolabEnv


class ArmEnv(RobolabEnv):
    pass


class NotAnEnv:
    pass
"""


@pytest.fixture
def robot_env(monkeypatch, tmp_path) -> Iterator[Callable[[str], type]]:
    """``serve._robot_env``, with the module ``arm_env`` of a robot on the path."""
    stub_env = SimpleNamespace(RobolabEnv=_RobolabEnv, args=None, parser=None, simulation_app=None, telemetry=None)
    monkeypatch.setitem(sys.modules, 'env', stub_env)
    monkeypatch.setitem(sys.modules, 'server', SimpleNamespace(EnvServer=None))
    (tmp_path / 'arm_env.py').write_text(_ROBOT_MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = importlib.util.spec_from_file_location('robolab_serve', Path(__file__).parents[1] / 'serve.py')
    assert spec is not None and spec.loader is not None
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)
    yield serve._robot_env
    sys.modules.pop('arm_env', None)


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
