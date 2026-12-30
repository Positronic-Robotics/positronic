"""How the RoboDojo env drives RoboDojo's ``EvalEnv``, checked on a stand-in ``EvalEnv`` with no Isaac."""

from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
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


def _pose_key(arm: str) -> str:
    """RoboDojo's key of the pose target of an arm in its pose action."""
    return keys.POSE_TARGET.format(arm=arm)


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


# Where the scene puts the env, and the root of each arm in the env frame.
_ENV_ORIGIN = np.array([4.0, -2.0, 0.0])
_ROOT_QUAT = [0.7071, 0.0, 0.0, 0.7071]
_ROOTS = {
    'left_arm': np.array([0.0, 0.3, 0.75]),
    'right_arm': np.array([0.0, -0.3, 0.75]),
    'support_arm': np.array([0.5, 0.0, 0.75]),
}


class _Tensor(np.ndarray):
    """Stands in for an Isaac Lab tensor on the GPU."""

    def cpu(self) -> np.ndarray:
        return np.asarray(self)


class _RobotManager:
    @staticmethod
    def _tensor(values: Any) -> _Tensor:
        return np.asarray(values, dtype=np.float32).view(_Tensor)

    @classmethod
    def _articulation(cls, root: np.ndarray) -> SimpleNamespace:
        limits = np.tile([-3.0, 3.0], (1, _JOINTS + 2, 1))
        return SimpleNamespace(
            joint_pos=cls._tensor(np.zeros((1, _JOINTS + 2))),
            joint_vel=cls._tensor(np.zeros((1, _JOINTS + 2))),
            joint_pos_limits=cls._tensor(limits),
            root_link_pose_w=cls._tensor([[*(root + _ENV_ORIGIN), *_ROOT_QUAT]]),
        )

    def __init__(self, robots: list[SimpleNamespace]):
        self.robot_list = robots
        self.robot_key = [SimpleNamespace(data=self._articulation(_ROOTS[robot.arm_name])) for robot in robots]
        self.scene = SimpleNamespace(env_origins=self._tensor([_ENV_ORIGIN]))
        self.ik_targets: list[np.ndarray] = []

    @staticmethod
    def process_name(name: str) -> str:
        return f'{name}_joint_state'

    def get_real_endpose(self, robot: SimpleNamespace, env_idx_list: list[int], is_relative: bool) -> dict:
        assert is_relative
        return {0: np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])}

    def data(self, robot: SimpleNamespace) -> SimpleNamespace:
        return self.robot_key[self.robot_list.index(robot)].data

    def solve_ik(self, target_pose: Any, env_idx: int, robot: SimpleNamespace) -> dict[str, Any]:
        """A stand-in for RoboDojo's IK: the first three joints at the target position, and no solution past 1 m."""
        assert env_idx == 0
        self.ik_targets.append(np.asarray(target_pose))
        if np.linalg.norm(target_pose[:3]) > 1.0:
            return {'status': 'Fail'}
        return {'status': 'Success', 'joint_value': np.array([*target_pose[:3], 0.0, 0.0, 0.0])}


_Objects = dict[str, list[dict[str, str]]]


class _LayoutManager:
    """Stands in for RoboDojo's ``LayoutManager``: an object at x = its index, and no pose for a fluid."""

    def __init__(self, objects: _Objects):
        self.object_records_by_type = {kind: SimpleNamespace(layout_records_by_env=[r]) for kind, r in objects.items()}
        self._fluids = {record['inst_name'] for record in objects.get('Fluid', [])}
        self._index = {record['inst_name']: i for i, record in enumerate(sum(objects.values(), []))}

    def get_instance_pose(self, env_idx: int, inst_name: str) -> tuple[Any, Any]:
        assert env_idx == 0
        if inst_name in self._fluids:
            return None, None
        return np.array([self._index[inst_name], 0.5, 0.8], dtype=np.float32), np.array([1.0, 0.0, 0.0, 0.0])


class _RewardManager:
    """Stands in for RoboDojo's ``RewardManager`` after its reset: no check, no query and a process score of 0."""

    def __init__(self):
        self.check_list, self.trigger_check_list, self.final_check_list = [[]], [[]], [[]]
        self.query_list, self.trigger_query_list = [[]], [[]]
        self.score = 0.0

    def get_score(self) -> list[float]:
        return [self.score]


class _EvalEnv:
    """Stands in for RoboDojo's ``EvalEnv``: each action lands its joint and gripper targets at once. A pose action
    lands the joints that RoboDojo's IK solves, and an arm whose pose has no solution keeps its joints.

    The task has two check stages and one query. Each action passes a stage, adds 15 to the process score, and counts
    the query once.
    """

    def __init__(
        self,
        task: str,
        layout_set: int,
        *,
        unstable: Mapping[int, int],
        succeed_at: int | None,
        unstable_at: int | None,
        robots: list[SimpleNamespace],
        objects: _Objects,
    ):
        self.task, self.layout_set = task, layout_set
        # The count of resets that each layout still fails.
        self.unstable, self.succeed_at, self.unstable_at = dict(unstable), succeed_at, unstable_at
        self.robot_manager = _RobotManager(robots)
        self.scene_manager = SimpleNamespace(layout_manager=_LayoutManager(objects))
        self.reward_manager = _RewardManager()
        self.commands: dict[str, list[float]] = {}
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
        self.reward_manager, self.commands = _RewardManager(), {}
        if self.unstable.get(seed[0], 0) > 0:
            self.unstable[seed[0]] -= 1
            self.end_flag, self.success = [True], [False]
            raise _Unstable
        # The robot's initial state: each gripper open.
        manager = self.robot_manager
        self.commands = {manager.process_name(robot.gripper_name): [1.0] for robot in manager.robot_list}

    def run_reward(self) -> None:
        self.calls.append('run_reward')
        self.reward_manager.check_list = [[['stage 0 checks'], ['stage 1 checks']]]
        self.reward_manager.query_list = [[[['query checks'], 1, 0]]]

    def get_score(self) -> None:
        self.calls.append('get_score')

    def get_obs_batch(self, env_idx_list: list[int]) -> list[dict]:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        return [
            {
                'vision': {_CAMERA: {'color': frame}},
                'action': dict(self.commands),
                'instruction': _INSTRUCTION,
                'env_idx': 0,
            }
        ]

    def take_action_batch(self, actions: list[dict], env_idx_list: list[int]) -> None:
        (action,) = actions
        self.actions.append(action)
        if self.end_flag[0]:
            return
        self.count += 1
        manager = self.robot_manager
        for robot in manager.robot_list:
            joints = manager.data(robot).joint_pos
            pose = action.get(_pose_key(robot.arm_name.split('_')[0]))
            if pose is None:
                joints[0, :_JOINTS] = action[manager.process_name(robot.arm_name)]
            elif (result := manager.solve_ik(target_pose=pose, env_idx=0, robot=robot))['status'] == 'Success':
                joints[0, :_JOINTS] = result['joint_value']
            (opening,) = action[manager.process_name(robot.gripper_name)]
            if robot.gripper_move['sign'] != 1:
                opening = 1.0 - opening
            joints[0, _JOINTS] = opening * (_GRIPPER_HIGH - _GRIPPER_LOW) + _GRIPPER_LOW
            self.commands[manager.process_name(robot.gripper_name)] = list(
                action[manager.process_name(robot.gripper_name)]
            )
        rewards = self.reward_manager
        if rewards.check_list[0]:
            rewards.check_list[0].pop(0)
            rewards.score += 15.0
        for query in rewards.query_list[0]:
            query[2] += 1
        if self.count == self.unstable_at:
            # RoboDojo's ``mark_env_unstable``.
            self.end_flag, self.success = [True], [False]
            self.unstable_envs.add(0)
        elif self.count == self.succeed_at:
            self.end_flag = [True]
        elif self.count >= self.step_lim:
            self.end_flag, self.success = [True], [False]


# RoboDojo's layout records of each object type: two labelled bowls, a piece of clutter with no label, and a fluid.
_OBJECTS: _Objects = {
    'Rigid': [
        {'label': 'bowl0', 'inst_name': 'bowl_10_1'},
        {'label': 'bowl1', 'inst_name': 'bowl_10_2'},
        {'inst_name': 'pen_3_3'},
    ],
    'Fluid': [{'label': 'water', 'inst_name': 'water_0_4'}],
}

_MakeEnv = Callable[..., tuple[RobodojoEnv, list[_EvalEnv]]]


@pytest.fixture
def make_env() -> _MakeEnv:
    """A ``RobodojoEnv`` over stand-in ``EvalEnv`` objects, and the list of the ``EvalEnv`` objects that it built."""

    def make(
        *,
        unstable: Mapping[int, int] = MappingProxyType({}),
        succeed_at: int | None = None,
        unstable_at: int | None = None,
        env_class: type[_EvalEnv] = _EvalEnv,
        robots: list[SimpleNamespace] | None = None,
        objects: _Objects = _OBJECTS,
    ):
        built: list[_EvalEnv] = []

        def build(task: str, layout_set: int) -> _EvalEnv:
            arms = robots if robots is not None else [_robot('left'), _robot('right')]
            native = env_class(
                task,
                layout_set,
                unstable=unstable,
                succeed_at=succeed_at,
                unstable_at=unstable_at,
                robots=arms,
                objects=objects,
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


def test_a_reset_records_the_root_of_each_arm_in_the_env_frame_as_its_mount(make_env: _MakeEnv):
    env, _ = make_env(robots=[_robot('left'), _robot('right'), _robot('support', robot_type='support')])

    mounts = env.reset(_token(), _draws())[protocol.FRAME_ROBOT_META][protocol.MOUNTS]

    assert mounts.keys() == {'robot_state.left.q', 'robot_state.right.q'}
    np.testing.assert_allclose(mounts['robot_state.left.q'], [0.0, 0.3, 0.75, *_ROOT_QUAT], atol=1e-6)
    np.testing.assert_allclose(mounts['robot_state.right.q'], [0.0, -0.3, 0.75, *_ROOT_QUAT], atol=1e-6)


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


def test_a_layout_that_is_unstable_in_each_attempt_ends_its_episode_at_the_first_step_with_a_fault(make_env: _MakeEnv):
    env, built = make_env(unstable={3: 3})

    frame = env.reset(_token(), _draws(3))
    result = _slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)}))

    assert protocol.FRAME_OBS in _slot(frame)
    assert result[protocol.FRAME_DONE] and not result[protocol.FRAME_SUCCESS]
    assert result[protocol.FRAME_FAULT] == keys.FAULT_UNSTABLE_LAYOUT
    assert result[keys.LAYOUT_ATTEMPTS] == 3
    assert built[0].actions == []
    assert 'run_reward' not in built[0].calls


def test_a_layout_that_fails_the_stability_check_is_reset_again_until_it_passes(make_env: _MakeEnv):
    env, built = make_env(unstable={3: 2})

    env.reset(_token(), _draws(3))
    result = _slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)}))

    assert not result[protocol.FRAME_DONE]
    assert protocol.FRAME_FAULT not in result
    assert result[keys.LAYOUT_ATTEMPTS] == 3
    assert len(built[0].actions) == 1
    assert [call for call in built[0].calls if call in ('reset', 'close')] == [
        'reset',
        'close',
        'reset',
        'close',
        'reset',
    ]


def test_each_episode_counts_its_own_attempts(make_env: _MakeEnv):
    env, _ = make_env(unstable={3: 3})
    counts = []

    for layout in (3, 4):
        env.reset(_token(), _draws(layout))
        counts.append(_slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)}))[keys.LAYOUT_ATTEMPTS])

    assert counts == [3, 1]


def test_an_episode_that_robodojo_marks_unstable_after_a_step_ends_with_a_fault(make_env: _MakeEnv):
    env, _ = make_env(unstable_at=2)
    env.reset(_token(), _draws())

    results = [_slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)})) for _ in range(2)]

    assert not results[0][protocol.FRAME_DONE]
    assert results[1][protocol.FRAME_DONE] and not results[1][protocol.FRAME_SUCCESS]
    assert results[1][protocol.FRAME_FAULT] == keys.FAULT_UNSTABLE_LAYOUT


def test_the_next_layout_after_an_unstable_one_runs_its_episode(make_env: _MakeEnv):
    env, _ = make_env(unstable={3: 3})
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


# +90 deg about z, as a rotation matrix and as RoboDojo's quaternion [qw, qx, qy, qz].
_TURN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
_TURN_QUAT = [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]


def _pose_command(position: Any, rotation: np.ndarray = _TURN, kind: str = protocol.CARTESIAN) -> dict[str, Any]:
    field = protocol.COMMAND_POSE if kind == protocol.CARTESIAN else protocol.COMMAND_DELTA
    return {protocol.COMMAND_TYPE: kind, field: np.concatenate([position, rotation.reshape(-1)])}


def _with_command(action: dict[str, Any], arm: str, command: dict[str, Any]) -> dict[str, Any]:
    return {**action, protocol.arm_channel(protocol.ROBOT_COMMAND, arm): command}


def test_a_pose_command_on_each_arm_becomes_robodojos_pose_action(make_env: _MakeEnv):
    env, built = make_env()
    env.reset(_token(), _draws())
    action = _with_command(_joint_action(np.zeros(_JOINTS), 1.0), 'left', _pose_command([0.4, 0.1, 0.2]))
    action = _with_command(action, 'right', _pose_command([0.5, -0.1, 0.3]))

    env.step({0: action})

    (native,) = built[0].actions
    assert native.keys() == {_pose_key('left'), _pose_key('right'), 'left_ee_joint_state', 'right_ee_joint_state'}
    np.testing.assert_allclose(native[_pose_key('left')], [0.4, 0.1, 0.2, *_TURN_QUAT], atol=1e-9)
    np.testing.assert_allclose(native[_pose_key('right')], [0.5, -0.1, 0.3, *_TURN_QUAT], atol=1e-9)
    np.testing.assert_allclose(native['left_ee_joint_state'], [0.0])


def test_a_pose_delta_moves_link_6_from_its_measured_pose(make_env: _MakeEnv):
    env, built = make_env()
    env.reset(_token(), _draws())
    delta = _pose_command([0.0, 0.0, 0.05], kind=protocol.CARTESIAN_DELTA)
    action = _with_command(_with_command(_joint_action(np.zeros(_JOINTS), 0.0), 'left', delta), 'right', delta)

    env.step({0: action})

    # The stand-in measures link 6 of each arm at [0.1, 0.2, 0.3] with no rotation.
    np.testing.assert_allclose(built[0].actions[0][_pose_key('left')], [0.1, 0.2, 0.35, *_TURN_QUAT], atol=1e-9)


def test_a_pose_beside_a_joint_command_becomes_the_joints_that_robodojos_ik_solves(make_env: _MakeEnv):
    env, built = make_env()
    env.reset(_token(), _draws())
    q = np.linspace(0.1, 0.6, _JOINTS)

    env.step({0: _with_command(_joint_action(q, 0.0), 'left', _pose_command([0.4, 0.1, 0.2]))})

    (native,) = built[0].actions
    assert _pose_key('left') not in native
    np.testing.assert_allclose(native['left_arm_joint_state'], [0.4, 0.1, 0.2, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(native['right_arm_joint_state'], q, rtol=1e-6)
    np.testing.assert_allclose(built[0].robot_manager.ik_targets[0], [0.4, 0.1, 0.2, *_TURN_QUAT], atol=1e-9)


def test_a_pose_beside_a_joint_command_with_no_ik_solution_holds_the_measured_joints_and_logs(
    make_env: _MakeEnv, caplog: pytest.LogCaptureFixture
):
    env, built = make_env()
    env.reset(_token(), _draws())
    q = np.linspace(0.1, 0.6, _JOINTS)

    env.step({0: _with_command(_joint_action(q, 0.0), 'left', _pose_command([2.0, 0.0, 0.0]))})

    np.testing.assert_allclose(built[0].actions[0]['left_arm_joint_state'], np.zeros(_JOINTS))
    assert 'no IK solution' in caplog.text


def test_a_pose_with_no_ik_solution_in_the_pose_action_keeps_the_arm_and_logs(
    make_env: _MakeEnv, caplog: pytest.LogCaptureFixture
):
    env, built = make_env()
    env.reset(_token(), _draws())
    action = _with_command(_joint_action(np.zeros(_JOINTS), 0.0), 'left', _pose_command([2.0, 0.0, 0.0]))
    action = _with_command(action, 'right', _pose_command([0.4, 0.1, 0.2]))

    obs = _slot(env.step({0: action}))[protocol.FRAME_OBS]

    assert _pose_key('left') in built[0].actions[0]
    np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_JOINT_POS, 'left')], np.zeros(_JOINTS))
    np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_JOINT_POS, 'right')], [0.4, 0.1, 0.2, 0, 0, 0])
    assert 'RoboDojo IK has no solution for the left_arm' in caplog.text


def test_a_pose_that_is_not_finite_holds_its_arm_in_a_joint_action(make_env: _MakeEnv):
    env, built = make_env()
    env.reset(_token(), _draws())
    action = _with_command(_joint_action(np.zeros(_JOINTS), 0.0), 'left', _pose_command([np.nan, 0.0, 0.0]))
    action = _with_command(action, 'right', _pose_command([0.4, 0.1, 0.2]))

    env.step({0: action})

    (native,) = built[0].actions
    np.testing.assert_allclose(native['left_arm_joint_state'], np.zeros(_JOINTS))
    np.testing.assert_allclose(native['right_arm_joint_state'], [0.4, 0.1, 0.2, 0.0, 0.0, 0.0])


def test_an_action_on_a_channel_the_robot_has_not_is_refused(make_env: _MakeEnv):
    env, _ = make_env()
    env.reset(_token(), _draws())
    action = {**_joint_action(np.zeros(_JOINTS), 0.0), protocol.ROBOT_COMMAND: {protocol.COMMAND_TYPE: protocol.HOLD}}

    with pytest.raises(ValueError, match='no action channels'):
        env.step({0: action})


def test_each_frame_records_the_pose_of_each_object_under_its_label_in_the_layout(make_env: _MakeEnv):
    env, _ = make_env()
    env.reset(_token(), _draws())

    poses = _slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)}))[protocol.FRAME_OBS][keys.OBJECT_POSE]

    np.testing.assert_allclose(poses['.bowl0'], [0.0, 0.5, 0.8, 1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(poses['.bowl1'], [1.0, 0.5, 0.8, 1.0, 0.0, 0.0, 0.0])
    assert poses['.bowl0'].dtype == np.float32


def test_an_object_with_no_label_records_under_robodojos_instance_name_and_a_fluid_records_no_pose(make_env: _MakeEnv):
    env, _ = make_env()

    poses = _slot(env.reset(_token(), _draws()))[protocol.FRAME_OBS][keys.OBJECT_POSE]

    assert poses.keys() == {'.bowl0', '.bowl1', '.pen_3_3'}


def test_two_objects_of_one_name_are_refused(make_env: _MakeEnv):
    twins = {'Rigid': [{'label': 'bowl', 'inst_name': 'bowl_10_1'}, {'label': 'bowl', 'inst_name': 'bowl_10_2'}]}
    env, _ = make_env(objects=twins)

    with pytest.raises(ValueError, match="two objects of the layout have the name 'bowl'"):
        env.reset(_token(), _draws())


def _checks(obs: dict[str, Any]) -> dict[str, Any]:
    return {name: np.asarray(value).tolist() for name, value in obs[keys.CHECKS].items()}


def test_each_frame_records_robodojos_counters_of_the_checks_of_the_task(make_env: _MakeEnv):
    env, _ = make_env()

    reset = _slot(env.reset(_token(), _draws()))[protocol.FRAME_OBS]
    step = _slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)}))[protocol.FRAME_OBS]

    counters = {
        f'.{keys.CHECKS_TRIGGER_LEFT}': 0,
        f'.{keys.CHECKS_FINAL_LEFT}': 0,
        f'.{keys.CHECKS_QUERY_TARGETS}': [1],
    }
    assert _checks(reset) == {**counters, f'.{keys.CHECKS_LEFT}': 2, f'.{keys.CHECKS_QUERY_COUNTS}': [0]}
    assert _checks(step) == {**counters, f'.{keys.CHECKS_LEFT}': 1, f'.{keys.CHECKS_QUERY_COUNTS}': [1]}


def test_a_triggered_query_records_its_count_and_its_target(make_env: _MakeEnv):
    class _Triggered(_EvalEnv):
        def run_reward(self) -> None:
            super().run_reward()
            self.reward_manager.trigger_query_list = [[(['condition'], ['query checks'], 'level', False, 2, 0)]]

    env, _ = make_env(env_class=_Triggered)

    checks = _checks(_slot(env.reset(_token(), _draws()))[protocol.FRAME_OBS])

    assert checks[f'.{keys.CHECKS_TRIGGER_QUERY_COUNTS}'] == [0]
    assert checks[f'.{keys.CHECKS_TRIGGER_QUERY_TARGETS}'] == [2]


def test_each_frame_records_robodojos_process_score(make_env: _MakeEnv):
    env, _ = make_env()

    reset = _slot(env.reset(_token(), _draws()))[protocol.FRAME_OBS]
    step = _slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)}))[protocol.FRAME_OBS]

    assert (reset[keys.PROCESS_SCORE], step[keys.PROCESS_SCORE]) == (0.0, 15.0)


def test_each_frame_records_the_last_gripper_command_of_each_arm_with_1_for_open(make_env: _MakeEnv):
    env, _ = make_env()

    reset = _slot(env.reset(_token(), _draws()))[protocol.FRAME_OBS]
    step = _slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.25)}))[protocol.FRAME_OBS]

    assert reset[keys.COMMANDED_GRIP] == {'.left': 1.0, '.right': 1.0}
    assert step[keys.COMMANDED_GRIP] == {'.left': 0.75, '.right': 0.75}


def test_a_layout_that_fails_the_stability_check_records_no_gripper_command(make_env: _MakeEnv):
    env, _ = make_env(unstable={3: 3})

    obs = _slot(env.reset(_token(), _draws(3)))[protocol.FRAME_OBS]

    assert obs[keys.COMMANDED_GRIP] == {}
    assert obs[keys.PROCESS_SCORE] == 0.0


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
