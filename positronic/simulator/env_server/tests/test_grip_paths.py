"""How each simulator adapter and each gripper driver maps positronic's grip to the opening that it commands.

A simulator reads a grip as the rig does only when both command the same opening for it. Each path here turns a grip
into the opening of its own command, from 0 (closed) to 1 (open). The server modules load as their own interpreters
load them, with stand-ins for the simulator packages, so the tests start no simulator.

Two simulators close a hand fully or open it fully, whatever the grip between: RoboLab's DROID and LIBERO's Panda. The
threshold is in the package behind the adapter, so their tests hold the adapter to a grip that it passes on in full.
"""

import builtins
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pimm
from pimm.tests.testing import Passive
from positronic.drivers.gripper import robotiq
from positronic.drivers.gripper.aperture import flip_grip
from positronic.drivers.utils import Moves, MoveStatus, grip_setpoint
from positronic.simulator.env_server import protocol
from positronic.simulator.libero import keys as libero_keys
from positronic.simulator.mujoco.sim import MujocoSim
from positronic.simulator.robolab import launcher as robolab_launcher
from positronic.tests.testing_coutils import ManualCommandReceiver

_SIMULATOR_DIR = Path(__file__).parents[2]
_APERTURE_DIR = _SIMULATOR_DIR.parent / 'drivers' / 'gripper'
_STOOD_IN = ('abc_sim', 'carb', 'isaaclab', 'libero', 'molmo_spaces', 'pxr', 'robolab', 'robosuite', 'torch')
_HOLD = {protocol.COMMAND_TYPE: protocol.HOLD}
_ARMS = ('left', 'right')

_LEVELS = np.linspace(0.0, 1.0, 201)
_SWEEP = [*_LEVELS, *_LEVELS[::-1]]
# The Robotiq takes its position in whole counts, so its command can stand one count from the grip.
_ONE_COUNT = 1 / 255

GripPath = Callable[[float], list[float]]
"""The opening of each hand, from 0 (closed) to 1 (open), that a path commands for a grip."""
ServerModule = Callable[..., types.ModuleType]
"""Loads a module of a simulator folder by its name."""


class _StandInType(type):
    def __getattr__(cls, name: str) -> Any:
        if name.startswith('__'):
            raise AttributeError(name)
        return _StandIn


class _StandIn(metaclass=_StandInType):
    """A class of a simulator package. An instance holds the fields it was made with."""

    def __init__(self, *args: Any, **fields: Any):
        for name, value in fields.items():
            setattr(self, name, value)


class _Tensor(np.ndarray):
    """The part of ``torch.Tensor`` that the action code uses."""

    def cpu(self) -> '_Tensor':
        return self

    def numpy(self) -> np.ndarray:
        return np.asarray(self)


def _zeros(*shape: int, **_options: Any) -> _Tensor:
    return np.zeros(shape, dtype=np.float32).view(_Tensor)


def _as_tensor(values: Any, **_options: Any) -> _Tensor:
    return np.asarray(values, dtype=np.float32).view(_Tensor)


_STAND_IN_NAMES: dict[str, dict[str, Any]] = {
    'isaaclab.utils': {'configclass': lambda cls: cls},
    'torch': {'zeros': _zeros, 'as_tensor': _as_tensor, 'Tensor': _Tensor},
}


class _StandInPackages(importlib.abc.Loader):
    """Finds each module of the ``_STOOD_IN`` packages as a module of stand-in classes."""

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        if name.partition('.')[0] in _STOOD_IN:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        def stand_in(name: str) -> Any:
            if name.startswith('__'):
                raise AttributeError(name)
            return _StandIn

        module.__dict__.update({'__getattr__': stand_in, **_STAND_IN_NAMES.get(module.__name__, {})})


def _is_server_module(module: types.ModuleType) -> bool:
    """Whether ``module`` is one that an env server imports by its bare name."""
    path = getattr(module, '__file__', None)
    return path is not None and Path(path).parent.is_relative_to(_SIMULATOR_DIR.parent)


@pytest.fixture
def server_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[ServerModule]:
    """Loads a module of a simulator folder as the interpreter of its env server does."""
    before = dict(sys.modules)
    for name in [name for name in before if name.partition('.')[0] in _STOOD_IN]:
        del sys.modules[name]
    monkeypatch.setattr(sys, 'meta_path', [_StandInPackages(), *sys.meta_path])
    monkeypatch.setattr(sys, 'argv', ['env.py'])
    # LIBERO's server replaces ``input`` and makes its config directory at import.
    monkeypatch.setattr(builtins, 'input', builtins.input)
    monkeypatch.setenv(libero_keys.CONFIG_PATH_ENV, str(tmp_path / 'libero'))

    def load(simulator: str, name: str, **stubs: types.ModuleType) -> types.ModuleType:
        for folder in (_APERTURE_DIR, _SIMULATOR_DIR / 'env_server', _SIMULATOR_DIR / simulator):
            monkeypatch.syspath_prepend(folder)
        sys.modules.update(stubs)
        return importlib.import_module(name)

    yield load
    for name, module in list(sys.modules.items()):
        root = name.partition('.')[0]
        bare = root != 'positronic' and _is_server_module(module)
        if name not in before and (bare or root in _STOOD_IN or name in ('env', 'mujoco.cgl', 'mujoco.cgl.cgl')):
            del sys.modules[name]
    sys.modules.update(before)


def _two_arm_action(grip: float) -> dict[str, Any]:
    return {
        protocol.arm_channel(channel, arm): value
        for arm in _ARMS
        for channel, value in ((protocol.ROBOT_COMMAND, _HOLD), (protocol.TARGET_GRIP, grip))
    }


def _robolab_env_module() -> types.ModuleType:
    module = types.ModuleType('env')
    module.__dict__.update(RobolabEnv=object, args=types.SimpleNamespace(task_lib=None))
    return module


@pytest.fixture
def yam_robolab(server_module: ServerModule) -> GripPath:
    module = server_module('robolab', 'yam_env', env=_robolab_env_module())
    spec, terms = sys.modules['yam_spec'], sys.modules['yam_robolab'].YamJointPositionActionCfg
    env = module.YamEnv.__new__(module.YamEnv)
    env._num_envs, env._env = 1, types.SimpleNamespace(device='cpu')
    env._grip = _zeros(1, len(_ARMS))
    env._measured_q = lambda: _zeros(1, len(_ARMS) * len(spec.ARM_JOINTS))

    def openings(grip: float) -> list[float]:
        (values,) = env._action({0: _two_arm_action(grip)})
        hands = []
        for arm, value in zip(_ARMS, values.reshape(len(_ARMS), -1)[:, -1], strict=True):
            term = getattr(terms, f'{arm}_gripper')
            finger = term.offset + term.scale * float(value)
            hands.append((finger - spec.FINGER_CLOSED) / (spec.FINGER_OPEN - spec.FINGER_CLOSED))
        return hands

    return openings


@pytest.fixture
def yam_molmo_spaces(server_module: ServerModule) -> GripPath:
    module = server_module('molmo_spaces', 'yam_env')
    env = module.MolmoSpacesYamEnv.__new__(module.MolmoSpacesYamEnv)
    env._grips = np.zeros(len(_ARMS), dtype=np.float32)
    env._arm_q = lambda side: np.zeros(6)

    def openings(grip: float) -> list[float]:
        action, _ = env._molmo_action(_two_arm_action(grip))
        return [float(action[f'{arm}_gripper'][0]) / module.FINGER_OPEN for arm in _ARMS]

    return openings


@pytest.fixture
def droid_molmo_spaces(server_module: ServerModule) -> GripPath:
    module = server_module('molmo_spaces', 'env')
    mapping = sys.modules['mapping']
    env = module.MolmoSpacesEnv.__new__(module.MolmoSpacesEnv)
    env._grip, env._hook = 0.0, sys.modules['env_hook'].EnvHook()
    env._measured_arm_q = lambda: np.zeros(7, dtype=np.float32)

    def openings(grip: float) -> list[float]:
        action, _ = env._molmo_action(protocol.single_arm_action(_HOLD, grip))
        return [1.0 - float(action[mapping.MOLMO_GRIPPER_GROUP][0]) / mapping.ROBOTIQ_CLOSED]

    return openings


@pytest.fixture
def yam_abc(server_module: ServerModule) -> GripPath:
    module = server_module('amazon_abc', 'env')
    env = module.AbcEnv.__new__(module.AbcEnv)
    env._arms = [types.SimpleNamespace(name=arm) for arm in _ARMS]
    env._sync_sites = lambda: None
    env._measured_q = lambda arm: np.zeros(6)
    env._measured_grips = [0.0 for _ in _ARMS]

    def openings(grip: float) -> list[float]:
        hands = env._joint_action(_two_arm_action(grip)).reshape(len(_ARMS), -1)[:, -1].tolist()
        env._measured_grips = [1.0 - opening for opening in hands]  # the hands reach their command
        return hands

    return openings


@pytest.fixture
def panda_mujoco() -> GripPath:
    sim = MujocoSim('positronic/assets/mujoco/franka_table.xml', loaders=())
    actuator = sim._gripper_actuator
    closed, opened = sim.model.actuator(actuator).ctrlrange

    def openings(grip: float) -> list[float]:
        sim._apply_grip(grip)
        return [(sim.data.actuator(actuator).ctrl.item() - closed) / (opened - closed)]

    return openings


def _driver_grip(grip: float) -> float | None:
    """The grip that a driver loop sends its fingers for a streamed ``grip``, or None when it sends nothing."""
    requests = ManualCommandReceiver()
    requests.push(grip)
    handler = pimm.calls.ControlSystemHandler[float, MoveStatus](Passive())
    return grip_setpoint(Moves[float](handler, requests), grip=0.0, now=0.0)


@pytest.fixture
def yam_driver() -> GripPath:
    sent = [1.0]

    def openings(grip: float) -> list[float]:
        if (target := _driver_grip(grip)) is not None:
            sent[:] = [flip_grip(target)]
        return list(sent)

    return openings


@pytest.fixture
def robotiq_driver() -> GripPath:
    sent = [1.0]

    def write_registers(address: int, values: list[int], device_id: int) -> types.SimpleNamespace:
        sent[:] = [1.0 - (values[1] & 0xFF) / 255]
        return types.SimpleNamespace(isError=lambda: False)

    gripper = robotiq._Gripper.__new__(robotiq._Gripper)
    gripper._client = types.SimpleNamespace(write_registers=write_registers)

    def openings(grip: float) -> list[float]:
        if (target := _driver_grip(grip)) is not None:
            gripper.go_to(target, speed=255, force=0)
        return list(sent)

    return openings


_HOLDS_A_GRIP_THAT_IS_NOT_FINITE = [
    'yam_robolab',
    'yam_molmo_spaces',
    'droid_molmo_spaces',
    'yam_abc',
    'yam_driver',
    'robotiq_driver',
]
# TODO: `MujocoSim` sends a grip that is not finite to its actuator. Hold the last grip there, as the other paths do.
_PROPORTIONAL = [*_HOLDS_A_GRIP_THAT_IS_NOT_FINITE, 'panda_mujoco']


@pytest.mark.parametrize('path', _PROPORTIONAL)
def test_each_hand_opens_in_proportion_to_the_grip(path: str, request: pytest.FixtureRequest):
    openings: GripPath = request.getfixturevalue(path)

    commanded = np.array([openings(float(grip)) for grip in _SWEEP])

    expected = np.broadcast_to(1.0 - np.array(_SWEEP)[:, None], commanded.shape)
    np.testing.assert_allclose(commanded, expected, rtol=0, atol=_ONE_COUNT + 1e-6)


@pytest.mark.parametrize('path', _HOLDS_A_GRIP_THAT_IS_NOT_FINITE)
@pytest.mark.parametrize('grip', [np.nan, np.inf, -np.inf])
def test_each_hand_keeps_its_last_opening_on_a_grip_that_is_not_finite(
    path: str, grip: float, request: pytest.FixtureRequest
):
    openings: GripPath = request.getfixturevalue(path)
    last = openings(0.25)

    np.testing.assert_allclose(openings(grip), last, rtol=0, atol=1e-6)


def test_droid_robolab_passes_the_grip_in_full_to_the_binary_gripper_of_robolab(server_module: ServerModule):
    # RoboLab's `BinaryJointPositionZeroToOneAction` closes the hand above 0.5 and opens it at or below 0.5.
    # Read it again at a new pin: a proportional term there moves this path to `_PROPORTIONAL`.
    assert robolab_launcher._ROBOLAB_COMMIT == 'dc3383888b7279b4256312268a35a5f9046c44d3'
    module = server_module('robolab', 'droid_env', env=_robolab_env_module())
    env = module.DroidEnv.__new__(module.DroidEnv)
    env._num_envs, env._env = 1, types.SimpleNamespace(device='cpu')
    env._grip = _zeros(1)
    env._joint_targets = lambda commands: _zeros(1, 7)

    sent = [float(env._action({0: protocol.single_arm_action(_HOLD, float(grip))})[0, 7]) for grip in _SWEEP]

    np.testing.assert_allclose(sent, _SWEEP, rtol=0, atol=1e-6)


def test_panda_libero_passes_the_grip_in_full_to_the_binary_gripper_of_robosuite(server_module: ServerModule):
    # robosuite's `PandaGripper.format_action` takes only the sign of its action: the hand closes above grip 0.5 and
    # opens below it. Read it again at a new pin: a proportional gripper there moves this path to `_PROPORTIONAL`.
    assert '"robosuite==1.4.1"' in (_SIMULATOR_DIR / 'libero' / 'env.py').read_text()
    module = server_module('libero', 'env')
    env = module.LiberoEnv()
    sent: list[float] = []

    def step(action: list[float]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        sent.append(action[-1])
        return {}, 0.0, False, {}

    limits = {'input_min': -np.ones(6), 'input_max': np.ones(6), 'output_min': -np.ones(6), 'output_max': np.ones(6)}
    robot = types.SimpleNamespace(controller=types.SimpleNamespace(**limits))
    env._env = types.SimpleNamespace(step=step, env=types.SimpleNamespace(robots=[robot]))
    env._control_mode = 'ee'
    env._cur_q = lambda: np.zeros(7)
    env._observe = lambda raw: {}

    for grip in _SWEEP:
        env.step({0: protocol.single_arm_action(_HOLD, float(grip))})

    np.testing.assert_allclose(sent, 2.0 * np.array(_SWEEP) - 1.0, rtol=0, atol=1e-6)
