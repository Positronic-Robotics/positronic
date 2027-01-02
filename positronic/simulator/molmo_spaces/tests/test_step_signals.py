"""MolmoSpaces reset, step frame and privileged task-metrics checks without MolmoSpaces asset packs."""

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
_ARM_MODULES_DIR = _MOLMO_DIR.parents[1] / 'drivers' / 'roboarm' / 'standalone'


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def molmo_env_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Load ``molmo_spaces/env.py`` with isolated helper modules registered via ``monkeypatch``."""

    def _stub(name: str, **attrs: Any) -> types.ModuleType:
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    # Pre-register mujoco.cgl stub via monkeypatch so _install_cgl_noop_stub() does not leak into sys.modules.
    cgl = _stub('mujoco.cgl.cgl', CGLLockContext=lambda *a, **k: None, CGLUnlockContext=lambda *a, **k: None)
    _stub('mujoco.cgl', cgl=cgl)

    # Register every isolated helper module via monkeypatch so none leak across tests.
    monkeypatch.setitem(sys.modules, 'motion_guard', _load('motion_guard', _ARM_MODULES_DIR / 'motion_guard.py'))
    for name in ('protocol', 'arm_action', 'fr3_motion', 'motion_fault', 'mujoco_state', 'server'):
        monkeypatch.setitem(sys.modules, name, _load(name, _SERVER_DIR / f'{name}.py'))
    for name in ('mapping', 'env_hook', 'success_profile'):
        monkeypatch.setitem(sys.modules, name, _load(name, _MOLMO_DIR / f'{name}.py'))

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
    _stub(
        'molmo_spaces.evaluation.configs.evaluation_configs',
        JsonBenchmarkEvalConfig=type('JsonBenchmarkEvalConfig', (), {'policy_dt_ms': 100.0}),
    )
    _stub('molmo_spaces.evaluation.eval_main', determine_task_horizon=lambda *args, **kwargs: 10.0)
    _stub('molmo_spaces.tasks')
    _stub('molmo_spaces.tasks.json_eval_task_sampler', JsonEvalTaskSampler=object)
    _stub('molmo_spaces.tasks.opening_tasks', OpeningTask=object)
    _stub('molmo_spaces.tasks.pick_and_place_next_to_task', PickAndPlaceNextToTask=object)
    _stub('molmo_spaces.tasks.pick_task', PickTask=object)
    _stub('molmo_spaces.tasks.pick_and_place_task', PickAndPlaceTask=object)
    _stub('molmo_spaces.utils', mujoco_scene_utils=types.SimpleNamespace())

    module = _load('_molmo_env_under_test', _MOLMO_DIR / 'env.py')
    monkeypatch.setitem(sys.modules, '_molmo_env_under_test', module)
    return module


# A DROID home pose, where the FR3 speed limit of each joint is not zero.
_HOME = np.array([0.0, -0.628, 0.0, -2.513, 0.0, 1.885, 0.0], dtype=np.float32)


def _make_step_env(
    molmo_env_module: Any, *, rewards: Any, term: Any, trunc: Any, first_success: int | None = None
) -> Any:
    """A stepped env whose judge finds a success from the step ``first_success`` on, counted from 0."""
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody/></mujoco>')
    data = mujoco.MjData(model)

    class _MoveGroup:
        joint_pos = _HOME.copy()
        joint_vel = np.zeros(7, dtype=np.float32)
        leaf_frame_to_root = np.eye(4, dtype=np.float64)

    arm = _MoveGroup()

    class _RobotView:
        mj_data = data

        def get_move_group(self, name: str) -> _MoveGroup:
            return arm

    class _Task:
        def __init__(self) -> None:
            self.actions: list[dict[str, Any]] = []

        def step(self, action: dict[str, Any]) -> tuple[Any, Any, Any, Any, Any]:
            self.actions.append(action)
            obs = [{mapping.MOLMO_OBS_QPOS: {mapping.MOLMO_GRIPPER_GROUP: np.array([0.0], dtype=np.float32)}}]
            return obs, rewards, term, trunc, [{'distance': 0.05}]

    class _Judge:
        steps = 0

        def step(self, info: dict[str, Any]) -> Any:
            success = first_success is not None and self.steps >= first_success
            self.steps += 1
            return types.SimpleNamespace(done=False, success=success, metrics={'profile_hit': 0.0})

    class _Hook:
        def grip_actuator(self, grip: float) -> float:
            return grip

        def grip(self, qpos: np.ndarray) -> float:
            return 0.0

    env = object.__new__(molmo_env_module.MolmoSpacesEnv)
    env._task = _Task()
    env._robot_view = _RobotView()
    env._judge = _Judge()
    env._hook = _Hook()
    env._camera_names = []
    env._control_dt = 0.05
    env._grip = 0.0
    env._motion_guard = molmo_env_module.motion_guard.MotionGuard(1, molmo_env_module.fr3_motion.FR3_LIMITS)
    env._fault = None
    env._succeeded = False
    return env


class _TaskSampled(Exception):
    """Ends a reset where it samples the task of its episode, which needs the asset packs."""


@pytest.mark.parametrize(('seed', 'built_seed'), [(7, 7), (None, 2)], ids=['trial_seed', 'episode_seed'])
def test_molmo_reset_builds_the_episode_and_the_seed_of_its_draw(
    molmo_env_module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seed: int | None, built_seed: int
) -> None:
    built = []

    class _Sampler:
        def __init__(self, cfg: Any, episode: Any) -> None:
            self._seed = cfg.seed

        def sample_task(self, house_index: int) -> None:
            built.append((house_index, self._seed))
            raise _TaskSampled

    episodes = [types.SimpleNamespace(house_index=house, scene_dataset='scenes') for house in (10, 11, 12)]
    monkeypatch.setattr(molmo_env_module, 'load_all_episodes', lambda path: episodes)
    monkeypatch.setattr(molmo_env_module, 'JsonEvalTaskSampler', _Sampler)
    bench = mapping.BenchmarkPath('suite', 'scenes', 'config', 'benchmark')
    bench.under(tmp_path).mkdir(parents=True)
    (bench.under(tmp_path) / mapping.MOLMO_BENCHMARK_MANIFEST).touch()
    env = molmo_env_module.MolmoSpacesEnv(tmp_path, {})

    with pytest.raises(_TaskSampled):
        env.reset(
            {**bench._asdict(), mapping.WITH_RIGHT_SHOULDER: False},
            {0: {mapping.DRAW_EPISODE_INDEX: 2, mapping.DRAW_SEED: seed}},
        )

    assert built == [(12, built_seed)]


@pytest.mark.parametrize(
    ('rewards', 'term', 'trunc', 'expected_reward', 'expected_term', 'expected_trunc'),
    [
        (np.array([0.42], dtype=np.float32), np.array([True]), np.array([False]), 0.42, True, False),
        (0.15, False, True, 0.15, False, True),
    ],
    ids=['array_terminal', 'scalar_cutoff'],
)
def test_molmo_step_preserves_native_reward_terminated_and_truncated_alongside_judge_verdict(
    molmo_env_module: Any,
    rewards: Any,
    term: Any,
    trunc: Any,
    expected_reward: float,
    expected_term: bool,
    expected_trunc: bool,
) -> None:
    env = _make_step_env(molmo_env_module, rewards=rewards, term=term, trunc=trunc)

    frame = env.step({0: protocol.single_arm_action({protocol.COMMAND_TYPE: protocol.HOLD}, 0.0)})
    (slot,) = frame[protocol.SLOTS]

    assert slot[protocol.FRAME_DONE] is False
    assert slot[protocol.FRAME_SUCCESS] is False
    assert slot[protocol.FRAME_REWARD] == pytest.approx(expected_reward)
    assert slot[protocol.FRAME_TERMINATED] is expected_term
    assert slot[protocol.FRAME_TRUNCATED] is expected_trunc
    metrics = slot[protocol.FRAME_OBS][mapping.OBS_TASK_METRICS]
    assert metrics[f'.{mapping.TASK_METRIC_REWARD}'] == pytest.approx(expected_reward)
    assert bool(metrics[f'.{mapping.TASK_METRIC_TERMINATED}']) is expected_term
    assert bool(metrics[f'.{mapping.TASK_METRIC_TRUNCATED}']) is expected_trunc


def test_molmo_step_opens_the_hand_in_proportion_to_the_wire_grip(molmo_env_module: Any) -> None:
    env = _make_step_env(molmo_env_module, rewards=0.0, term=False, trunc=False)
    env._hook = sys.modules['env_hook'].EnvHook()
    hold = {protocol.COMMAND_TYPE: protocol.HOLD}
    levels = np.linspace(0.0, 1.0, 101)
    sweep = np.concatenate([levels, levels[::-1]])

    for grip in sweep:
        env.step({0: protocol.single_arm_action(hold, float(grip))})

    commanded = [action[mapping.MOLMO_GRIPPER_GROUP][0] for action in env._task.actions]
    np.testing.assert_allclose(commanded, sweep * mapping.ROBOTIQ_CLOSED, rtol=0, atol=1e-4)  # of 255


def test_molmo_step_keeps_the_last_grip_when_the_wire_grip_is_not_finite(molmo_env_module: Any) -> None:
    env = _make_step_env(molmo_env_module, rewards=0.0, term=False, trunc=False)
    hold = {protocol.COMMAND_TYPE: protocol.HOLD}

    env.step({0: protocol.single_arm_action(hold, 1.0)})
    env.step({0: protocol.single_arm_action(hold, float('nan'))})

    assert env._task.actions[-1][mapping.MOLMO_GRIPPER_GROUP].tolist() == [1.0]


def test_molmo_reset_task_metrics_omits_step_end_flags_and_handles_scalar_reward(molmo_env_module: Any) -> None:
    metrics = molmo_env_module.MolmoSpacesEnv._task_metrics(0.0, [{'distance': 0.2}], {'profile_hit': 0.0})

    assert metrics[f'.{mapping.TASK_METRIC_REWARD}'] == pytest.approx(0.0)
    assert f'.{mapping.TASK_METRIC_TERMINATED}' not in metrics
    assert f'.{mapping.TASK_METRIC_TRUNCATED}' not in metrics


def _joint_pos(values: Any) -> dict[str, Any]:
    return protocol.single_arm_action(
        {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: np.asarray(values)}, 0.0
    )


def _jerky(env: Any) -> list[dict[str, Any]]:
    """The slots of the frames of a home target, then two targets that jump 0.5 rad on joint 0."""
    frames = []
    for jump in (0.0, 0.5, 0.0):
        frames.append(env.step({0: _joint_pos(_HOME + np.eye(7, dtype=np.float32)[0] * jump)})[protocol.SLOTS][0])
    return frames


def test_molmo_step_ends_the_episode_as_a_failure_at_the_second_target_jump(molmo_env_module: Any) -> None:
    env = _make_step_env(molmo_env_module, rewards=0.0, term=False, trunc=False)

    first, second, third = _jerky(env)

    assert not first[protocol.FRAME_DONE] and not second[protocol.FRAME_DONE]
    assert protocol.FRAME_FAULT not in second
    assert third[protocol.FRAME_DONE] is True
    assert third[protocol.FRAME_SUCCESS] is False
    assert third[protocol.FRAME_FAULT] == protocol.FAULT_TARGET_JUMPS


def test_molmo_step_keeps_a_success_of_an_earlier_step_at_a_motion_fault(molmo_env_module: Any) -> None:
    env = _make_step_env(molmo_env_module, rewards=0.0, term=False, trunc=False, first_success=1)

    *_, last = _jerky(env)

    assert last[protocol.FRAME_DONE] is True
    assert last[protocol.FRAME_SUCCESS] is True
    assert protocol.FRAME_FAULT not in last


def test_molmo_step_ends_the_episode_at_a_joint_speed_near_the_fr3_limit(molmo_env_module: Any) -> None:
    env = _make_step_env(molmo_env_module, rewards=0.0, term=False, trunc=False)
    hold = protocol.single_arm_action({protocol.COMMAND_TYPE: protocol.HOLD}, 0.0)
    arm = env._robot_view.get_move_group('arm')

    arm.joint_vel = np.array([2.5, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    (slot,) = env.step({0: hold})[protocol.SLOTS]

    assert slot[protocol.FRAME_DONE] is True
    assert slot[protocol.FRAME_SUCCESS] is False
    assert slot[protocol.FRAME_FAULT] == protocol.FAULT_JOINT_SPEED
