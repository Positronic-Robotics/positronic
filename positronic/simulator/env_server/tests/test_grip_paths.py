"""How the RoboLab, MolmoSpaces and LIBERO adapters map positronic's grip to the opening that it commands.

A simulator reads a grip as the rig does only when both command the same opening for it. Each path here turns a grip
into the opening of its own command, from 0 (closed) to 1 (open). The server modules load as their own interpreters
load them, with stand-ins for the simulator packages, so the tests start no simulator.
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

from positronic.simulator.env_server import protocol
from positronic.simulator.libero import keys as libero_keys
from positronic.simulator.robolab import launcher as robolab_launcher

_SIMULATOR_DIR = Path(__file__).parents[2]
_APERTURE_DIR = _SIMULATOR_DIR.parent / 'drivers' / 'gripper'
_ARM_MODULES_DIR = _SIMULATOR_DIR.parent / 'drivers' / 'roboarm' / 'standalone'
_STOOD_IN = ('carb', 'isaaclab', 'libero', 'molmo_spaces', 'pxr', 'robolab', 'robosuite', 'torch')
_HOLD = {protocol.COMMAND_TYPE: protocol.HOLD}
_ARMS = ('left', 'right')

_LEVELS = np.linspace(0.0, 1.0, 201)
_SWEEP = [*_LEVELS, *_LEVELS[::-1]]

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


class _JointPositionAction:
    """The part of Isaac Lab's ``JointPositionAction`` that a subclass uses, over an asset that records its targets."""

    def __init__(self, cfg: Any, env: Any):
        self.cfg, self.num_envs, self.device = cfg, env.num_envs, 'cpu'
        self._asset, self._joint_ids = env.asset, [0]
        self.processed_actions = np.zeros((env.num_envs, 1))

    def reset(self, env_ids: Any = None) -> None:
        pass


class _FingerAsset:
    """One finger joint per env, which stays at ``joint_pos``."""

    def __init__(self, joint_pos: list[float]):
        self.data = types.SimpleNamespace(joint_pos=np.array(joint_pos)[:, None])
        self.targets: list[np.ndarray] = []

    def set_joint_position_target(self, target: np.ndarray, joint_ids: list[int]) -> None:
        assert joint_ids == [0]
        self.targets.append(target[:, 0].copy())


_STAND_IN_NAMES: dict[str, dict[str, Any]] = {
    'isaaclab.utils': {'configclass': lambda cls: cls},
    'isaaclab.envs.mdp': {'JointPositionAction': _JointPositionAction},
    'robolab.core.utils.isaaclab_compat': {'as_torch': np.asarray},
    'torch': {
        'zeros': _zeros,
        'as_tensor': _as_tensor,
        'Tensor': _Tensor,
        'bool': bool,
        'ones': lambda *shape, dtype, device: np.ones(shape, dtype=dtype),
        'where': np.where,
    },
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
        for folder in (_APERTURE_DIR, _ARM_MODULES_DIR, _SIMULATOR_DIR / 'env_server', _SIMULATOR_DIR / simulator):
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
    spec = sys.modules['yam_spec']
    terms = sys.modules['yam_robolab'].actions_cfg(spec.YAMBOX)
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
def panda_libero(server_module: ServerModule) -> GripPath:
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

    def openings(grip: float) -> list[float]:
        env.step({0: protocol.single_arm_action(_HOLD, grip)})
        return [(1.0 - sent[-1]) / 2.0]  # robosuite opens at -1 and closes at 1

    return openings


@pytest.mark.parametrize('path', ['yam_robolab', 'yam_molmo_spaces'])
def test_each_hand_opens_in_proportion_to_the_grip(path: str, request: pytest.FixtureRequest):
    openings: GripPath = request.getfixturevalue(path)

    commanded = np.array([openings(float(grip)) for grip in _SWEEP])

    expected = np.broadcast_to(1.0 - np.array(_SWEEP)[:, None], commanded.shape)
    np.testing.assert_allclose(commanded, expected, rtol=0, atol=1e-6)


def test_a_rig_finger_target_closes_at_the_ramp_and_a_reset_restarts_only_its_env(server_module: ServerModule):
    server_module('robolab', 'yam_env', env=_robolab_env_module())
    spec, robot = sys.modules['yam_spec'], sys.modules['yam_robolab']
    cfg = robot.actions_cfg(spec.YAMBOX).left_gripper
    measured = np.array([spec.FINGER_OPEN, (spec.FINGER_OPEN + spec.FINGER_CLOSED) / 2])
    asset = _FingerAsset(list(measured))
    action = cfg.class_type(cfg, types.SimpleNamespace(num_envs=2, asset=asset, physics_dt=0.01))
    action.processed_actions = np.full((2, 1), spec.FINGER_CLOSED)
    step = cfg.ramp.close * 0.01

    for _ in range(3):
        action.apply_actions()
    action.reset([1])
    action.apply_actions()

    travel = measured - np.array(asset.targets)
    np.testing.assert_allclose(travel, step * np.array([[1, 1], [2, 2], [3, 3], [4, 1]]), atol=1e-12)


def test_the_arms_and_the_abc_fingers_take_plain_joint_targets(server_module: ServerModule):
    server_module('robolab', 'yam_env', env=_robolab_env_module())
    spec, robot = sys.modules['yam_spec'], sys.modules['yam_robolab']
    ramped = {
        (station, name)
        for station in ('YAMBOX', 'ABC')
        for name, _ in spec.ACTION_TERMS
        if isinstance(getattr(robot.actions_cfg(getattr(spec, station)), name), robot.RampedJointPositionActionCfg)
    }

    assert ramped == {('YAMBOX', 'left_gripper'), ('YAMBOX', 'right_gripper')}


@pytest.mark.parametrize('path', ['yam_robolab', 'yam_molmo_spaces', 'panda_libero'])
@pytest.mark.parametrize('grip', [np.nan, np.inf, -np.inf])
def test_each_hand_keeps_its_last_opening_on_a_grip_that_is_not_finite(
    path: str, grip: float, request: pytest.FixtureRequest
):
    openings: GripPath = request.getfixturevalue(path)
    last = openings(0.25)

    np.testing.assert_allclose(openings(grip), last, rtol=0, atol=1e-6)


def test_droid_robolab_passes_the_grip_in_full_to_the_binary_gripper_of_robolab(server_module: ServerModule):
    # RoboLab's `BinaryJointPositionZeroToOneAction` closes the hand above 0.5 and opens it at or below 0.5.
    # Read it again at a new pin: a proportional term there makes this path proportional.
    assert robolab_launcher._ROBOLAB_COMMIT == 'dc3383888b7279b4256312268a35a5f9046c44d3'
    module = server_module('robolab', 'droid_env', env=_robolab_env_module())
    env = module.DroidEnv.__new__(module.DroidEnv)
    env._num_envs, env._env = 1, types.SimpleNamespace(device='cpu')
    env._grip = _zeros(1)
    env._joint_targets = lambda commands: _zeros(1, 7)
    env._motion_guard = sys.modules['motion_guard'].MotionGuard(1, sys.modules['fr3_motion'].FR3_LIMITS)

    sent = [float(env._action({0: protocol.single_arm_action(_HOLD, float(grip))})[0, 7]) for grip in _SWEEP]

    np.testing.assert_allclose(sent, _SWEEP, rtol=0, atol=1e-6)


def test_panda_libero_passes_the_grip_in_full_to_the_binary_gripper_of_robosuite(panda_libero: GripPath):
    # robosuite's `PandaGripper.format_action` takes only the sign of its action: the hand closes above grip 0.5 and
    # opens below it. Read it again at a new pin: a proportional gripper there makes this path proportional.
    assert '"robosuite==1.4.1"' in (_SIMULATOR_DIR / 'libero' / 'env.py').read_text()

    commanded = [panda_libero(float(grip))[0] for grip in _SWEEP]

    np.testing.assert_allclose(commanded, 1.0 - np.array(_SWEEP), rtol=0, atol=1e-6)
