"""How the RoboDojo env drives RoboDojo's ``EvalEnv``, checked on a stand-in ``EvalEnv`` with no Isaac."""

from collections.abc import Callable, Collection
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from positronic import telemetry as positronic_telemetry
from positronic.simulator.env_server import protocol, telemetry
from positronic.simulator.robodojo import keys
from positronic.simulator.robodojo.robodojo_env import RobodojoEnv

_JOINTS = 6
_GRIPPER_LOW, _GRIPPER_HIGH = -0.01, 0.044
_INSTRUCTION = 'Stack the three bowls together.'
_CAMERA = 'cam_head'
_STEP_LIMIT = 3


class _Unstable(Exception):
    pass


def _robot(arm: str, *, robot_type: str = 'target', sign: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        type=robot_type,
        arm_name=f'{arm}_arm',
        gripper_name=f'{arm}_ee',
        arm_joint_indices=list(range(_JOINTS)),
        gripper_joint_indices=[_JOINTS, _JOINTS + 1],
        gripper_scale=[_GRIPPER_LOW, _GRIPPER_HIGH],
        gripper_move={'sign': sign, 'mimic': ['joint8', 1, 0]},
    )


class _Tensor(np.ndarray):
    """Stands in for an Isaac Lab tensor on the GPU."""

    def cpu(self) -> np.ndarray:
        return np.asarray(self)


class _RobotManager:
    @staticmethod
    def _tensor(values: Any) -> _Tensor:
        return np.asarray(values, dtype=np.float32).view(_Tensor)

    @classmethod
    def _articulation(cls) -> SimpleNamespace:
        limits = np.tile([-3.0, 3.0], (1, _JOINTS + 2, 1))
        return SimpleNamespace(
            joint_pos=cls._tensor(np.zeros((1, _JOINTS + 2))),
            joint_vel=cls._tensor(np.zeros((1, _JOINTS + 2))),
            joint_pos_limits=cls._tensor(limits),
        )

    def __init__(self, robots: list[SimpleNamespace]):
        self.robot_list = robots
        self.robot_key = [SimpleNamespace(data=self._articulation()) for _ in robots]

    @staticmethod
    def process_name(name: str) -> str:
        return f'{name}_joint_state'

    def get_real_endpose(self, robot: SimpleNamespace, env_idx_list: list[int], is_relative: bool) -> dict:
        assert is_relative
        return {0: np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])}

    def data(self, robot: SimpleNamespace) -> SimpleNamespace:
        return self.robot_key[self.robot_list.index(robot)].data


class _EvalEnv:
    """Stands in for RoboDojo's ``EvalEnv``: each action lands its joint and gripper targets at once."""

    def __init__(
        self,
        task: str,
        layout_set: int,
        *,
        unstable: set[int],
        succeed_at: int | None,
        unstable_at: int | None,
        robots: list[SimpleNamespace],
    ):
        self.task, self.layout_set = task, layout_set
        self.unstable, self.succeed_at, self.unstable_at = unstable, succeed_at, unstable_at
        self.robot_manager = _RobotManager(robots)
        self.obs_manager = SimpleNamespace(collect_interval=10.0)
        self.dt = 0.004
        self.step_lim = _STEP_LIMIT
        self.sim: object | None = None
        self.calls: list[str] = []
        self.actions: list[dict] = []

    def close(self) -> None:
        assert self.sim is not None, 'RoboDojo closes only a launched scene'
        self.calls.append('close')
        self.sim = None

    def reset(self, seed: list[int]) -> None:
        self.calls.append('reset')
        self.sim = object()
        self.end_flag, self.success, self.count = [False], [True], 0
        self.unstable_envs: set[int] = set()
        if seed[0] in self.unstable:
            self.end_flag, self.success = [True], [False]
            raise _Unstable

    def run_reward(self) -> None:
        self.calls.append('run_reward')

    def get_score(self) -> None:
        self.calls.append('get_score')

    def get_obs_batch(self, env_idx_list: list[int]) -> list[dict]:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        return [{'vision': {_CAMERA: {'color': frame}}, 'instruction': _INSTRUCTION, 'env_idx': 0}]

    def take_action_batch(self, actions: list[dict], env_idx_list: list[int]) -> None:
        (action,) = actions
        self.actions.append(action)
        if self.end_flag[0]:
            return
        self.count += 1
        manager = self.robot_manager
        for robot in manager.robot_list:
            joints = manager.data(robot).joint_pos
            joints[0, :_JOINTS] = action[manager.process_name(robot.arm_name)]
            (opening,) = action[manager.process_name(robot.gripper_name)]
            if robot.gripper_move['sign'] != 1:
                opening = 1.0 - opening
            joints[0, _JOINTS] = opening * (_GRIPPER_HIGH - _GRIPPER_LOW) + _GRIPPER_LOW
        if self.count == self.unstable_at:
            # RoboDojo's ``mark_env_unstable``.
            self.end_flag, self.success = [True], [False]
            self.unstable_envs.add(0)
        elif self.count == self.succeed_at:
            self.end_flag = [True]
        elif self.count >= self.step_lim:
            self.end_flag, self.success = [True], [False]


_MakeEnv = Callable[..., tuple[RobodojoEnv, list[_EvalEnv]]]


@pytest.fixture
def make_env() -> _MakeEnv:
    """A ``RobodojoEnv`` over stand-in ``EvalEnv`` objects, and the list of the ``EvalEnv`` objects that it built."""

    def make(
        *,
        unstable: Collection[int] = (),
        succeed_at: int | None = None,
        unstable_at: int | None = None,
        env_class: type[_EvalEnv] = _EvalEnv,
        robots: list[SimpleNamespace] | None = None,
    ):
        built: list[_EvalEnv] = []

        def build(task: str, layout_set: int) -> _EvalEnv:
            arms = robots if robots is not None else [_robot('left'), _robot('right')]
            native = env_class(
                task, layout_set, unstable=set(unstable), succeed_at=succeed_at, unstable_at=unstable_at, robots=arms
            )
            built.append(native)
            return native

        return RobodojoEnv(Path('/robodojo'), build, _Unstable), built

    return make


def _token(task: str = 'stack_bowls', layout_set: int = 0) -> dict[str, Any]:
    return {keys.TOKEN_TASK: task, keys.TOKEN_LAYOUT_SET: layout_set}


def _draws(layout: int = 0) -> dict[int, Any]:
    return {0: {keys.DRAW_LAYOUT: layout}}


def _joint_action(q: np.ndarray, grip: float) -> dict[str, Any]:
    action: dict[str, Any] = {}
    for arm in keys.ARMS:
        action[protocol.arm_channel(protocol.ROBOT_COMMAND, arm)] = {
            protocol.COMMAND_TYPE: protocol.JOINT_POS,
            protocol.COMMAND_JOINT_POS: q,
        }
        action[protocol.arm_channel(protocol.TARGET_GRIP, arm)] = grip
    return action


def _slot(frame: dict[str, Any]) -> dict[str, Any]:
    (slot,) = frame[protocol.SLOTS]
    return slot


def test_a_reset_answers_the_instruction_the_layout_draws_and_the_control_period(make_env: _MakeEnv):
    env, _ = make_env()

    frame = env.reset(_token(), _draws())

    assert _slot(frame)[protocol.FRAME_GOAL] == _INSTRUCTION
    assert frame[protocol.FRAME_CONTROL_DT] == pytest.approx(0.04)


def test_an_observation_holds_each_arms_state_and_each_camera_frame(make_env: _MakeEnv):
    env, _ = make_env()

    obs = _slot(env.reset(_token(), _draws()))[protocol.FRAME_OBS]

    for arm in keys.ARMS:
        assert obs[protocol.arm_channel(protocol.OBS_JOINT_POS, arm)].shape == (_JOINTS,)
        assert obs[protocol.arm_channel(protocol.OBS_JOINT_VEL, arm)].shape == (_JOINTS,)
        np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_EEF_POS, arm)], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_EEF_QUAT, arm)], [1.0, 0.0, 0.0, 0.0])
    assert obs[_CAMERA].shape == (480, 640, 3)


def test_a_reset_reads_the_layout_of_the_draw_and_starts_the_task_as_robodojo_does(make_env: _MakeEnv):
    env, built = make_env()

    env.reset(_token(), _draws(7))

    assert built[0].calls == ['reset', 'run_reward', 'get_score']


class _Interact(_EvalEnv):
    interact = True

    def query_support_arm_traj(self, env_idx: int) -> None:
        self.calls.append(f'query_support_arm_traj {env_idx}')


def test_a_task_with_a_support_arm_plans_it_before_the_first_action(make_env: _MakeEnv):
    env, built = make_env(env_class=_Interact)

    env.reset(_token(), _draws())

    assert built[0].calls[-1] == 'query_support_arm_traj 0'


def test_each_episode_starts_on_a_new_scene_as_robodojo_eval_does(make_env: _MakeEnv):
    env, built = make_env()

    env.reset(_token(), _draws())
    env.reset(_token(), _draws(1))

    assert built[0].calls.count('close') == 1
    assert len(built) == 1


def test_another_task_or_layout_set_gets_its_own_eval_env(make_env: _MakeEnv):
    env, built = make_env()

    env.reset(_token(), _draws())
    env.reset(_token(layout_set=1), _draws())
    env.reset(_token(task='stack_blocks', layout_set=1), _draws())

    assert [(native.task, native.layout_set) for native in built] == [
        ('stack_bowls', 0),
        ('stack_bowls', 1),
        ('stack_blocks', 1),
    ]
    assert built[0].sim is None and built[1].sim is None


def test_a_joint_command_and_a_grip_become_robodojos_joint_action(make_env: _MakeEnv):
    env, built = make_env()
    env.reset(_token(), _draws())
    q = np.linspace(0.1, 0.6, _JOINTS)

    env.step({0: _joint_action(q, 1.0)})

    (action,) = built[0].actions
    np.testing.assert_allclose(action['left_arm_joint_state'], q, rtol=1e-6)
    np.testing.assert_allclose(action['right_arm_joint_state'], q, rtol=1e-6)
    # A grip of 1 closes the gripper, and RoboDojo closes it at a gripper command of 0.
    np.testing.assert_allclose(action['left_ee_joint_state'], [0.0])


def test_a_hold_command_holds_the_measured_joints(make_env: _MakeEnv):
    env, built = make_env()
    env.reset(_token(), _draws())
    hold = {protocol.COMMAND_TYPE: protocol.HOLD}
    action = {**_joint_action(np.zeros(_JOINTS), 0.0), protocol.arm_channel(protocol.ROBOT_COMMAND, 'left'): hold}

    env.step({0: action})

    np.testing.assert_allclose(built[0].actions[0]['left_arm_joint_state'], np.zeros(_JOINTS))


@pytest.mark.parametrize('grip', [np.nan, np.inf, -np.inf])
def test_an_arm_keeps_its_last_grip_on_a_grip_that_is_not_finite(make_env: _MakeEnv, grip: float):
    env, built = make_env()
    env.reset(_token(), _draws())

    env.step({0: _joint_action(np.zeros(_JOINTS), 0.25)})
    env.step({0: _joint_action(np.zeros(_JOINTS), grip)})

    np.testing.assert_allclose(built[0].actions[-1]['left_ee_joint_state'], [0.75])
    np.testing.assert_allclose(built[0].actions[-1]['right_ee_joint_state'], [0.75])


def test_a_new_episode_starts_with_open_grippers(make_env: _MakeEnv):
    env, built = make_env()
    env.reset(_token(), _draws())
    env.step({0: _joint_action(np.zeros(_JOINTS), 1.0)})

    env.reset(_token(), _draws(1))
    env.step({0: _joint_action(np.zeros(_JOINTS), np.nan)})

    np.testing.assert_allclose(built[0].actions[-1]['left_ee_joint_state'], [1.0])


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize(('grip', 'closure'), [(0.0, 0.0), (1.0, 1.0), (0.25, 0.25)])
def test_the_grip_is_the_measured_closure_of_the_gripper(make_env: _MakeEnv, sign: int, grip: float, closure: float):
    env, _ = make_env(robots=[_robot('left', sign=sign), _robot('right', sign=sign)])
    env.reset(_token(), _draws())

    obs = _slot(env.step({0: _joint_action(np.zeros(_JOINTS), grip)}))[protocol.FRAME_OBS]

    for arm in keys.ARMS:
        assert obs[protocol.arm_channel(protocol.OBS_GRIP, arm)] == pytest.approx(closure, abs=1e-5)


def test_only_the_arms_that_the_policy_drives_are_on_the_wire(make_env: _MakeEnv):
    robots = [_robot('left'), _robot('right'), _robot('support', robot_type='support')]
    env, _ = make_env(robots=robots)

    obs = _slot(env.reset(_token(), _draws()))[protocol.FRAME_OBS]

    assert protocol.arm_channel(protocol.OBS_JOINT_POS, 'support') not in obs


def test_the_episode_ends_at_the_step_limit_with_no_success(make_env: _MakeEnv):
    env, _ = make_env()
    env.reset(_token(), _draws())

    results = [_slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)})) for _ in range(_STEP_LIMIT)]

    assert [result[protocol.FRAME_DONE] for result in results] == [False, False, True]
    assert not results[-1][protocol.FRAME_SUCCESS]
    assert protocol.FRAME_FAULT not in results[-1]


def test_the_episode_ends_with_success_at_robodojos_verdict(make_env: _MakeEnv):
    env, _ = make_env(succeed_at=2)
    env.reset(_token(), _draws())

    results = [_slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)})) for _ in range(2)]

    assert [(result[protocol.FRAME_DONE], result[protocol.FRAME_SUCCESS]) for result in results] == [
        (False, False),
        (True, True),
    ]


def test_an_unstable_layout_ends_its_episode_at_the_first_step_with_a_fault(make_env: _MakeEnv):
    env, built = make_env(unstable={3})

    frame = env.reset(_token(), _draws(3))
    result = _slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)}))

    assert protocol.FRAME_OBS in _slot(frame)
    assert result[protocol.FRAME_DONE] and not result[protocol.FRAME_SUCCESS]
    assert result[protocol.FRAME_FAULT] == keys.FAULT_UNSTABLE_LAYOUT
    assert built[0].actions == []
    assert 'run_reward' not in built[0].calls


def test_an_episode_that_robodojo_marks_unstable_after_a_step_ends_with_a_fault(make_env: _MakeEnv):
    env, _ = make_env(unstable_at=2)
    env.reset(_token(), _draws())

    results = [_slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)})) for _ in range(2)]

    assert not results[0][protocol.FRAME_DONE]
    assert results[1][protocol.FRAME_DONE] and not results[1][protocol.FRAME_SUCCESS]
    assert results[1][protocol.FRAME_FAULT] == keys.FAULT_UNSTABLE_LAYOUT


def test_the_next_layout_after_an_unstable_one_runs_its_episode(make_env: _MakeEnv):
    env, _ = make_env(unstable={3})
    env.reset(_token(), _draws(3))
    env.reset(_token(), _draws(4))

    result = _slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)}))

    assert not result[protocol.FRAME_DONE]


def test_an_arm_state_that_is_not_finite_ends_the_episode_with_a_fault(make_env: _MakeEnv):
    env, _ = make_env()
    env.reset(_token(), _draws())

    result = _slot(env.step({0: _joint_action(np.full(_JOINTS, 1e9), 0.0)}))

    assert result[protocol.FRAME_DONE] and not result[protocol.FRAME_SUCCESS]
    assert result[protocol.FRAME_FAULT] == protocol.FAULT_ARM_OUT_OF_RANGE


@pytest.mark.parametrize('kind', [protocol.CARTESIAN, protocol.CARTESIAN_DELTA])
def test_a_cartesian_command_is_refused(make_env: _MakeEnv, kind: str):
    env, _ = make_env()
    env.reset(_token(), _draws())
    action = _joint_action(np.zeros(_JOINTS), 0.0)
    pose = np.concatenate([np.zeros(3), np.eye(3).reshape(-1)])
    action[protocol.arm_channel(protocol.ROBOT_COMMAND, 'left')] = {
        protocol.COMMAND_TYPE: kind,
        protocol.COMMAND_POSE: pose,
        protocol.COMMAND_DELTA: pose,
    }

    with pytest.raises(ValueError, match='joint and hold commands only'):
        env.step({0: action})


def test_an_action_on_a_channel_the_robot_has_not_is_refused(make_env: _MakeEnv):
    env, _ = make_env()
    env.reset(_token(), _draws())
    action = {**_joint_action(np.zeros(_JOINTS), 0.0), protocol.ROBOT_COMMAND: {protocol.COMMAND_TYPE: protocol.HOLD}}

    with pytest.raises(ValueError, match='no action channels'):
        env.step({0: action})


def test_close_releases_a_launched_scene_and_no_other(make_env: _MakeEnv):
    env, built = make_env()
    env.close()
    env.reset(_token(), _draws())

    env.close()

    assert built[0].calls[-1] == 'close'


def test_a_reset_and_a_step_each_write_their_span_under_timing(make_env: _MakeEnv, tmp_path: Path):
    env, _ = make_env()

    with telemetry.bind(tmp_path, 'run'):
        env.reset(_token(), _draws())
        env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)})

    spans = positronic_telemetry.read_spans(tmp_path / f'{telemetry.ENV_PROCESS}{telemetry.SPANS_SUFFIX}')
    assert [span.name for span in spans] == [telemetry.SPAN_ENV_RESET, telemetry.SPAN_ENV_STEP]
