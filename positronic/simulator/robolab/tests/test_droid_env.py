"""How the RoboLab DROID env turns each slot's wire command into joint targets, with stubs for Isaac Lab and RoboLab.

The env runs in RoboLab's interpreter. Here it loads as that interpreter loads it, so the test needs torch.
"""

import importlib.util
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip('torch')

_ROBOLAB_DIR = Path(__file__).parents[1]
_SERVER_DIR = _ROBOLAB_DIR.parent / 'env_server'
_ARM_MODULES_DIR = _ROBOLAB_DIR.parents[1] / 'drivers' / 'roboarm' / 'standalone'
_JOINTS = 7


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stub(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: Any) -> None:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)


class _RobolabEnv:
    """The base of ``DroidEnv``, with the faults of the arm state in ``_state_faults``."""

    _state_faults: list[str | None]

    def _arm_faults(self) -> list[str | None]:
        return list(self._state_faults)


@pytest.fixture
def droid(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """``droid_env`` loaded with the env server's modules, and stubs for Isaac Lab, RoboLab and ``env``."""
    monkeypatch.setitem(sys.modules, 'motion_guard', _load('motion_guard', _ARM_MODULES_DIR / 'motion_guard.py'))
    for name in ('protocol', 'arm_action', 'fr3_motion', 'motion_fault'):
        monkeypatch.setitem(sys.modules, name, _load(name, _SERVER_DIR / f'{name}.py'))
    for name in ('keys', 'pose_ik', 'task_catalog'):
        monkeypatch.setitem(sys.modules, name, _load(name, _ROBOLAB_DIR / f'{name}.py'))
    _stub(monkeypatch, 'env', RobolabEnv=_RobolabEnv, args=types.SimpleNamespace(task_lib=None))
    for name in ('isaaclab', 'isaaclab.utils', 'robolab', 'robolab.registrations', 'robolab.robots'):
        _stub(monkeypatch, name)
    pose_ops = ('matrix_from_quat', 'quat_from_matrix', 'quat_inv', 'quat_mul', 'subtract_frame_transforms')
    _stub(monkeypatch, 'isaaclab.utils.math', **dict.fromkeys(pose_ops))
    _stub(monkeypatch, 'robolab.registrations.droid', camera_presets=None)
    _stub(monkeypatch, 'robolab.registrations.droid.auto_env_registrations_jointpos', auto_register_droid_envs=None)
    _stub(monkeypatch, 'robolab.robots.droid', EEF_OFFSET_ROT=None, DroidCfg=None)
    _stub(monkeypatch, 'robolab.core.utils.isaaclab_compat', as_torch=torch.as_tensor, quat_wxyz_to_isaaclab=None)
    return _load('droid_env', _ROBOLAB_DIR / 'droid_env.py')


_MEASURED = torch.linspace(-0.6, 0.6, _JOINTS).reshape(1, _JOINTS)


@pytest.fixture
def env(droid: types.ModuleType) -> Any:
    """A one-slot ``DroidEnv`` that measures ``_MEASURED``, built without the Isaac app."""
    env = droid.DroidEnv.__new__(droid.DroidEnv)
    env._env = types.SimpleNamespace(device='cpu')
    env._num_envs = 1
    env._joint_ids = list(range(_JOINTS))
    env._faults = [None]
    env._grip = torch.zeros(1)
    env._measured_q = lambda: _MEASURED.clone()
    # Isaac Lab 3 gives an array that is no Torch tensor, so the env must convert it.
    env._robot = types.SimpleNamespace(data=types.SimpleNamespace(joint_vel=np.zeros((1, _JOINTS), np.float32)))
    env._state_faults = [None]
    env._far_past_limit_solves = [0]
    env._motion_guard = sys.modules['motion_guard'].MotionGuard(1, sys.modules['fr3_motion'].FR3_LIMITS)
    env._eef_pose = lambda: (torch.zeros(1, 3), torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    return env


def _joint_pos(values: Any) -> dict[str, Any]:
    protocol = sys.modules['protocol']
    return {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: np.asarray(values)}


def _joint_delta(values: Any) -> dict[str, Any]:
    protocol = sys.modules['protocol']
    return {protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: np.asarray(values)}


@pytest.mark.parametrize(
    'command',
    [
        lambda: _joint_pos([0.5]),
        lambda: _joint_pos(np.zeros(3)),
        lambda: _joint_pos(np.full(_JOINTS, np.nan)),
        lambda: _joint_delta([0.1]),
        lambda: _joint_delta(np.zeros(_JOINTS + 1)),
    ],
    ids=['one value', 'too few values', 'not finite', 'delta of one value', 'delta too wide'],
)
def test_a_slot_holds_its_measured_joints_on_a_command_the_rig_refuses_and_a_warning_names_it(
    env: Any, command: Callable[[], dict[str, Any]], caplog: pytest.LogCaptureFixture
):
    targets = env._joint_targets({0: command()})

    torch.testing.assert_close(targets, _MEASURED)
    (record,) = caplog.records
    assert 'slot 0 holds' in record.getMessage()


def test_a_joint_target_of_the_arm_width_passes_through(env: Any, caplog: pytest.LogCaptureFixture):
    q = np.linspace(0.1, 0.7, _JOINTS)

    targets = env._joint_targets({0: _joint_pos(q)})

    torch.testing.assert_close(targets, torch.as_tensor(q, dtype=torch.float32).reshape(1, _JOINTS))
    assert caplog.records == []


def test_a_slot_keeps_its_last_grip_when_the_wire_grip_is_not_finite(env: Any):
    protocol = sys.modules['protocol']
    hold = {protocol.COMMAND_TYPE: protocol.HOLD}

    env._action({0: protocol.single_arm_action(hold, 1.0)})
    action = env._action({0: protocol.single_arm_action(hold, float('nan'))})

    assert action[0, 7].item() == 1.0


def _jump(env: Any, jumps: int) -> None:
    """Step ``env`` with a target at the measured joints, then ``jumps`` targets that jump 0.5 rad on joint 0."""
    protocol = sys.modules['protocol']
    for step in range(jumps + 1):
        q = _MEASURED[0].numpy() + np.eye(_JOINTS)[0] * 0.5 * (step % 2)
        env._action({0: protocol.single_arm_action(_joint_pos(q), 0.0)})


def test_a_slot_faults_at_its_second_target_jump_and_its_next_episode_starts_with_none(env: Any):
    protocol = sys.modules['protocol']

    _jump(env, 1)
    assert env._arm_faults() == [None]
    _jump(env, 1)
    assert env._arm_faults() == [protocol.FAULT_TARGET_JUMPS]
    env._end_episode([0])
    assert env._arm_faults() == [None]


def test_a_fault_of_the_arm_state_comes_before_a_fault_of_its_motion(env: Any):
    protocol = sys.modules['protocol']
    env._state_faults = [protocol.FAULT_NONFINITE_ARM]

    _jump(env, 2)

    assert env._arm_faults() == [protocol.FAULT_NONFINITE_ARM]
