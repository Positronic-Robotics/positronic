"""MolmoSpaces step frame and privileged task-metrics checks without MolmoSpaces asset packs."""

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from positronic.simulator.env_server import protocol
from positronic.simulator.molmo_spaces import mapping

_MOLMO_DIR = Path(__file__).parents[1]
_SERVER_DIR = _MOLMO_DIR.parent / 'env_server'


def _load_molmo_env_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import ``molmo_spaces/env.py`` with lightweight module stubs for the optional ``molmo_spaces`` package."""
    for path in (str(_MOLMO_DIR), str(_SERVER_DIR)):
        if path not in sys.path:
            monkeypatch.syspath_prepend(path)

    def _stub(name: str, **attrs: Any) -> types.ModuleType:
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    _stub('molmo_spaces')
    _stub('molmo_spaces.configs')
    _stub('molmo_spaces.configs.camera_configs', FrankaDroidCameraSystem=object, FrankaOmniPurposeCameraSystem=object)
    _stub('molmo_spaces.configs.policy_configs', DummyPolicyConfig=object)
    _stub('molmo_spaces.configs.robot_configs', ActionNoiseConfig=object, FrankaRobotConfig=object)
    _stub('molmo_spaces.env')
    _stub(
        'molmo_spaces.env.object_manager',
        ObjectManager=types.SimpleNamespace(objects_on_receptacle=lambda *args, **kwargs: []),
    )
    _stub('molmo_spaces.evaluation')
    _stub('molmo_spaces.evaluation.json_eval_runner')
    _stub(
        'molmo_spaces.evaluation.benchmark_schema',
        RobotMountedCameraSpec=object,
        load_all_episodes=lambda *args, **kwargs: [],
    )
    _stub('molmo_spaces.evaluation.configs')
    _stub('molmo_spaces.evaluation.configs.evaluation_configs', JsonBenchmarkEvalConfig=object)
    _stub('molmo_spaces.evaluation.eval_main', determine_task_horizon=lambda *args, **kwargs: 10.0)
    _stub('molmo_spaces.tasks')
    _stub('molmo_spaces.tasks.json_eval_task_sampler', JsonEvalTaskSampler=object)
    _stub('molmo_spaces.tasks.opening_tasks', OpeningTask=object)
    _stub('molmo_spaces.tasks.pick_and_place_next_to_task', PickAndPlaceNextToTask=object)
    _stub('molmo_spaces.tasks.pick_and_place_task', PickAndPlaceTask=object)
    _stub('molmo_spaces.tasks.pick_task', PickTask=object)
    _stub('molmo_spaces.utils', mujoco_scene_utils=types.SimpleNamespace())

    spec = importlib.util.spec_from_file_location('_molmo_env_under_test', _MOLMO_DIR / 'env.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_molmo_step_preserves_native_reward_terminated_and_truncated_alongside_judge_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    molmo_env = _load_molmo_env_module(monkeypatch)
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody/></mujoco>')
    data = mujoco.MjData(model)

    class _MoveGroup:
        joint_pos = np.zeros(7, dtype=np.float32)
        joint_vel = np.zeros(7, dtype=np.float32)
        leaf_frame_to_root = np.eye(4, dtype=np.float64)

    class _RobotView:
        mj_data = data

        def get_move_group(self, name: str) -> _MoveGroup:
            return _MoveGroup()

    class _Task:
        def step(self, action: dict[str, Any]) -> tuple[Any, Any, Any, Any, Any]:
            obs = [{mapping.MOLMO_OBS_QPOS: {mapping.MOLMO_GRIPPER_GROUP: np.array([0.0], dtype=np.float32)}}]
            rewards = np.array([0.42], dtype=np.float32)
            term = np.array([True])
            trunc = np.array([False])
            infos = [{'distance': 0.05}]
            return obs, rewards, term, trunc, infos

    class _Judge:
        def step(self, info: dict[str, Any]) -> Any:
            return types.SimpleNamespace(done=False, success=False, metrics={'profile_hit': 0.0})

    class _Hook:
        def grip_actuator(self, grip: float) -> float:
            return grip

        def grip(self, qpos: np.ndarray) -> float:
            return 0.0

    env = object.__new__(molmo_env.MolmoSpacesEnv)
    env._task = _Task()
    env._robot_view = _RobotView()
    env._judge = _Judge()
    env._hook = _Hook()
    env._camera_names = []
    env._control_dt = 0.05

    frame = env.step({0: protocol.single_arm_action({protocol.COMMAND_TYPE: protocol.HOLD}, 0.0)})
    (slot,) = frame[protocol.SLOTS]

    assert slot[protocol.FRAME_DONE] is False
    assert slot[protocol.FRAME_SUCCESS] is False
    assert slot[protocol.FRAME_REWARD] == pytest.approx(0.42)
    assert slot[protocol.FRAME_TERMINATED] is True
    assert slot[protocol.FRAME_TRUNCATED] is False
    metrics = slot[protocol.FRAME_OBS][mapping.OBS_TASK_METRICS]
    assert metrics[f'.{mapping.TASK_METRIC_REWARD}'] == pytest.approx(0.42)
    assert bool(metrics[f'.{mapping.TASK_METRIC_TERMINATED}']) is True
    assert bool(metrics[f'.{mapping.TASK_METRIC_TRUNCATED}']) is False
