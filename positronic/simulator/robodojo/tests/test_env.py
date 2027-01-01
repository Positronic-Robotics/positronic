"""How the RoboDojo env drives RoboDojo's ``EvalEnv``, checked on a stand-in ``EvalEnv`` with no Isaac."""

from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from positronic import telemetry as positronic_telemetry
from positronic.simulator.env_server import protocol, telemetry
from positronic.simulator.env_server.server import EnvLost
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
    def _articulation(cls, root: np.ndarray, origins: np.ndarray) -> SimpleNamespace:
        num_envs = len(origins)
        return SimpleNamespace(
            joint_pos=cls._tensor(np.zeros((num_envs, _JOINTS + 2))),
            joint_vel=cls._tensor(np.zeros((num_envs, _JOINTS + 2))),
            joint_pos_limits=cls._tensor(np.tile([-3.0, 3.0], (num_envs, _JOINTS + 2, 1))),
            root_link_pose_w=cls._tensor([[*(root + origin), *_ROOT_QUAT] for origin in origins]),
        )

    def __init__(self, robots: list[SimpleNamespace], num_envs: int):
        self.num_envs = num_envs
        self.robot_list = robots
        origins = np.array([(slot + 1) * _ENV_ORIGIN for slot in range(num_envs)])
        self.robot_key = [SimpleNamespace(data=self._articulation(_ROOTS[robot.arm_name], origins)) for robot in robots]
        self.scene = SimpleNamespace(env_origins=self._tensor(origins))
        self.ik_targets: list[np.ndarray] = []

    @staticmethod
    def process_name(name: str) -> str:
        return f'{name}_joint_state'

    def get_real_endpose(self, robot: SimpleNamespace, env_idx_list: list[int], is_relative: bool) -> dict:
        assert is_relative
        # Link 6 of slot 1 is 0.1 m above that of slot 0, and so on.
        return {slot: np.array([0.1, 0.2, 0.3 + 0.1 * slot, 1.0, 0.0, 0.0, 0.0]) for slot in env_idx_list}

    def data(self, robot: SimpleNamespace) -> SimpleNamespace:
        return self.robot_key[self.robot_list.index(robot)].data

    def solve_ik(self, target_pose: Any, env_idx: int, robot: SimpleNamespace) -> dict[str, Any]:
        """A stand-in for RoboDojo's IK: the first three joints at the target position, and no solution past 1 m."""
        assert env_idx in range(self.num_envs)
        self.ik_targets.append(np.asarray(target_pose))
        if np.linalg.norm(target_pose[:3]) > 1.0:
            return {'status': 'Fail'}
        return {'status': 'Success', 'joint_value': np.array([*target_pose[:3], 0.0, 0.0, 0.0])}


_Objects = dict[str, list[dict[str, str]]]


class _LayoutManager:
    """Stands in for RoboDojo's ``LayoutManager``: an object at x = its index and z = its slot, and no pose for
    a fluid."""

    def __init__(self, objects: _Objects, num_envs: int):
        self.object_records_by_type = {
            kind: SimpleNamespace(layout_records_by_env=[records] * num_envs) for kind, records in objects.items()
        }
        self._fluids = {record['inst_name'] for record in objects.get('Fluid', [])}
        self._index = {record['inst_name']: i for i, record in enumerate(sum(objects.values(), []))}

    def get_instance_pose(self, env_idx: int, inst_name: str) -> tuple[Any, Any]:
        if inst_name in self._fluids:
            return None, None
        position = np.array([self._index[inst_name], 0.5, env_idx], dtype=np.float32)
        return position, np.array([1.0, 0.0, 0.0, 0.0])


class _RewardManager:
    """Stands in for RoboDojo's ``RewardManager`` after its reset: no check, no query and a process score of 0."""

    def __init__(self, num_envs: int):
        self.check_list, self.trigger_check_list, self.final_check_list = ([[] for _ in range(num_envs)] for _ in 'abc')
        self.query_list, self.trigger_query_list = ([[] for _ in range(num_envs)] for _ in 'ab')
        self.scores = [0.0] * num_envs

    def get_score(self) -> list[float]:
        return self.scores


class _SeedManager:
    """Stands in for RoboDojo's ``SeedManager``: one layout file per number, from 0."""

    _LAYOUT_COUNT = 50

    def get_seed_scene_info(self, seed: int) -> dict[str, Any]:
        if seed not in range(self._LAYOUT_COUNT):
            raise ValueError(f'Seed {seed} not found in seed list.')
        return {'layout': int(seed)}


class _EvalEnv:
    """Stands in for RoboDojo's ``EvalEnv``: each action lands its joint and gripper targets at once. A pose action
    lands the joints that RoboDojo's IK solves, and an arm whose pose has no solution keeps its joints.

    The task has two check stages and one query. Each action passes a stage, adds 15 to the process score, and counts
    the query once. ``unstable`` holds the layouts that fail the stability check. ``succeed_at`` and ``unstable_at``
    give, by layout, the action at which the episode succeeds or becomes unstable.
    """

    def __init__(
        self,
        task: str,
        layout_set: int,
        num_envs: int,
        *,
        unstable: Mapping[int, int],
        succeed_at: dict[int, int],
        unstable_at: dict[int, int],
        robots: list[SimpleNamespace],
        objects: _Objects,
    ):
        self.task, self.layout_set, self.num_envs = task, layout_set, num_envs
        # The count of resets that each layout still fails.
        self.unstable, self.succeed_at, self.unstable_at = dict(unstable), succeed_at, unstable_at
        self.robot_manager = _RobotManager(robots, num_envs)
        self.scene_manager = SimpleNamespace(layout_manager=_LayoutManager(objects, num_envs))
        self.seed_manager = _SeedManager()
        self.reward_manager = _RewardManager(num_envs)
        self.commands: list[dict[str, list[float]]] = [{} for _ in range(num_envs)]
        self.obs_manager = SimpleNamespace(collect_interval=10.0)
        self.dt = 0.004
        self.step_lim = _STEP_LIMIT
        self.sim: object | None = None
        self.calls: list[str] = []
        self.actions: list[dict] = []
        self.acted: list[list[int]] = []

    def close(self) -> None:
        assert self.sim is not None, 'RoboDojo closes only a launched scene'
        self.calls.append('close')
        self.sim = None

    def reset(self, seed: list[int | None]) -> None:
        self.calls.append('reset')
        self.sim = object()
        assert len(seed) == self.num_envs
        # RoboDojo loads the first layout in a slot with no seed, and ends the slot.
        first = next(s for s in seed if s is not None)
        seeds = [s if s is not None else first for s in seed]
        self.layouts = [self.seed_manager.get_seed_scene_info(s)['layout'] for s in seeds]
        self.env_seeds = [int(s) for s in seeds]
        self.end_flag = [s is None for s in seed]
        self.success = [s is not None for s in seed]
        self.counts = [0] * self.num_envs
        self.unstable_envs: set[int] = set()
        self.reward_manager = _RewardManager(self.num_envs)
        self.commands = [{} for _ in range(self.num_envs)]
        for slot, layout in enumerate(self.layouts):
            if self.unstable.get(layout, 0) > 0 and not self.end_flag[slot]:
                self.unstable[layout] -= 1
                self._mark_unstable(slot)
        if all(self.end_flag):
            raise _Unstable
        # The robot's initial state: each gripper open.
        manager = self.robot_manager
        for commands in self.commands:
            commands.update({manager.process_name(robot.gripper_name): [1.0] for robot in manager.robot_list})

    def _mark_unstable(self, slot: int) -> None:
        self.end_flag[slot], self.success[slot] = True, False
        self.unstable_envs.add(slot)

    def run_reward(self) -> None:
        self.calls.append('run_reward')
        self.reward_manager.check_list = [[['stage 0 checks'], ['stage 1 checks']] for _ in range(self.num_envs)]
        self.reward_manager.query_list = [[[['query checks'], 1, 0]] for _ in range(self.num_envs)]

    def get_score(self) -> None:
        self.calls.append('get_score')

    def get_obs_batch(self, env_idx_list: list[int]) -> list[dict]:
        return [
            {
                'vision': {_CAMERA: {'color': np.full((480, 640, 3), self.layouts[slot], dtype=np.uint8)}},
                'action': dict(self.commands[slot]),
                'instruction': _INSTRUCTION if self.layouts[slot] == 0 else f'{_INSTRUCTION} {self.layouts[slot]}',
                'env_idx': slot,
            }
            for slot in env_idx_list
        ]

    def take_action_batch(self, actions_list: list[dict], env_idx_list: list[int]) -> None:
        for action in actions_list:
            for name, value in action.items():
                if not np.isfinite(value).all():
                    raise ValueError(f'{name} must contain only finite values')
        self.acted.append(list(env_idx_list))
        for action, slot in zip(actions_list, env_idx_list, strict=True):
            self.actions.append(action)
            if not self.end_flag[slot]:
                self._act(action, slot)

    def _act(self, action: dict, slot: int) -> None:
        self.counts[slot] += 1
        manager = self.robot_manager
        for robot in manager.robot_list:
            joints = manager.data(robot).joint_pos
            pose = action.get(_pose_key(robot.arm_name.split('_')[0]))
            if pose is None:
                joints[slot, :_JOINTS] = action[manager.process_name(robot.arm_name)]
            elif (result := manager.solve_ik(target_pose=pose, env_idx=slot, robot=robot))['status'] == 'Success':
                joints[slot, :_JOINTS] = result['joint_value']
            command = action[manager.process_name(robot.gripper_name)]
            (opening,) = command
            if robot.gripper_move['sign'] != 1:
                opening = 1.0 - opening
            joints[slot, _JOINTS] = opening * (_GRIPPER_HIGH - _GRIPPER_LOW) + _GRIPPER_LOW
            self.commands[slot][manager.process_name(robot.gripper_name)] = list(command)
        rewards = self.reward_manager
        if rewards.check_list[slot]:
            rewards.check_list[slot].pop(0)
            rewards.scores[slot] += 15.0
        for query in rewards.query_list[slot]:
            query[2] += 1
        layout, count = self.layouts[slot], self.counts[slot]
        if count == self.unstable_at.get(layout):
            self._mark_unstable(slot)
        elif count == self.succeed_at.get(layout):
            self.end_flag[slot] = True
        elif count >= self.step_lim:
            self.end_flag[slot], self.success[slot] = True, False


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
        succeed_at: dict[int, int] | None = None,
        unstable_at: dict[int, int] | None = None,
        max_envs: int = 1,
        env_class: type[_EvalEnv] = _EvalEnv,
        robots: list[SimpleNamespace] | None = None,
        objects: _Objects = _OBJECTS,
        physics_failure: Callable[[], str | None] = lambda: None,
    ):
        built: list[_EvalEnv] = []

        def build(task: str, layout_set: int, num_envs: int) -> _EvalEnv:
            arms = robots if robots is not None else [_robot('left'), _robot('right')]
            native = env_class(
                task,
                layout_set,
                num_envs,
                unstable=unstable,
                succeed_at=succeed_at or {},
                unstable_at=unstable_at or {},
                robots=arms,
                objects=objects,
            )
            built.append(native)
            return native

        return RobodojoEnv(Path('/robodojo'), build, _Unstable, physics_failure, max_envs), built

    return make


def _token(task: str = 'stack_bowls', layout_set: int = 0) -> dict[str, Any]:
    return {keys.TOKEN_TASK: task, keys.TOKEN_LAYOUT_SET: layout_set}


def _draws(layout: int = 0, seed: int = 0, attempt: int = 1, max_attempts: int = 3) -> dict[int, Any]:
    attempts = {keys.DRAW_ATTEMPT: attempt, keys.DRAW_MAX_ATTEMPTS: max_attempts}
    return {0: {keys.DRAW_LAYOUT: layout, keys.DRAW_SEED: seed, **attempts}}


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


@pytest.mark.parametrize('seed', [7, 1007])
def test_an_episode_takes_its_layout_file_and_its_seed_from_the_draw(make_env: _MakeEnv, seed: int):
    env, built = make_env()

    env.reset(_token(), _draws(7, seed))

    assert (built[0].layouts, built[0].env_seeds) == ([7], [seed])


def test_a_reset_starts_the_task_as_robodojo_does(make_env: _MakeEnv):
    env, built = make_env()

    env.reset(_token(), _draws())

    assert built[0].calls == ['reset', 'run_reward', 'get_score']


_PHYSICS_FAILURE = 'Scene state is corrupted. Simulation cannot continue!'


def test_a_reset_after_which_physx_cannot_simulate_loses_the_env(make_env: _MakeEnv):
    """An unstable layout gets no other reset, because the broken scene can be why it is unstable."""
    env, built = make_env(physics_failure=lambda: _PHYSICS_FAILURE, unstable={0: 1})

    with pytest.raises(EnvLost, match=_PHYSICS_FAILURE):
        env.reset(_token(), _draws())

    assert built[0].calls == ['reset']


def test_a_step_after_which_physx_cannot_simulate_loses_the_env(make_env: _MakeEnv):
    failures: list[str] = []
    env, _ = make_env(physics_failure=lambda: next(iter(failures), None), succeed_at={0: 2})
    env.reset(_token(), _draws())
    env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)})
    failures.append(_PHYSICS_FAILURE)

    with pytest.raises(EnvLost, match=_PHYSICS_FAILURE):
        env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)})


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
    env, _ = make_env(succeed_at={0: 2})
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


def test_each_episode_counts_its_own_attempts(make_env: _MakeEnv):
    env, _ = make_env(unstable={3: 3})
    counts = []

    for layout in (3, 4):
        env.reset(_token(), _draws(layout))
        counts.append(_slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)}))[keys.LAYOUT_ATTEMPTS])

    assert counts == [3, 1]


def test_an_episode_that_robodojo_marks_unstable_after_a_step_ends_with_a_fault(make_env: _MakeEnv):
    env, _ = make_env(unstable_at={0: 2})
    env.reset(_token(), _draws())

    results = [_slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)})) for _ in range(2)]

    assert not results[0][protocol.FRAME_DONE]
    assert results[1][protocol.FRAME_DONE] and not results[1][protocol.FRAME_SUCCESS]
    assert results[1][protocol.FRAME_FAULT] == keys.FAULT_UNSTABLE_LAYOUT


@pytest.mark.parametrize(('unstable', 'ends'), [(1, False), (2, True)])
def test_a_reset_counts_on_from_the_attempt_of_its_draw(make_env: _MakeEnv, unstable: int, ends: bool):
    env, _ = make_env(unstable={3: unstable})

    env.reset(_token(), _draws(3, attempt=2))
    result = _slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)}))

    assert result[protocol.FRAME_DONE] is ends
    assert result[keys.LAYOUT_ATTEMPTS] == 3


@pytest.mark.parametrize(('max_attempts', 'ends'), [(1, True), (2, False)])
def test_a_reset_uses_no_more_attempts_than_its_draw_allows(make_env: _MakeEnv, max_attempts: int, ends: bool):
    env, _ = make_env(unstable={3: 1})

    env.reset(_token(), _draws(3, max_attempts=max_attempts))
    result = _slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)}))

    assert result[protocol.FRAME_DONE] is ends
    assert result[keys.LAYOUT_ATTEMPTS] == max_attempts


def test_an_episode_that_turns_unstable_reports_the_attempt_of_its_draw(make_env: _MakeEnv):
    env, _ = make_env(unstable_at={0: 1})
    env.reset(_token(), _draws(attempt=2))

    result = _slot(env.step({0: _joint_action(np.zeros(_JOINTS), 0.0)}))

    assert result[protocol.FRAME_FAULT] == keys.FAULT_UNSTABLE_LAYOUT
    assert result[keys.LAYOUT_ATTEMPTS] == 2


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

    np.testing.assert_allclose(poses['.bowl0'], [0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(poses['.bowl1'], [1.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0])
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


def test_a_layout_that_fails_the_stability_check_gives_the_measured_opening_as_the_gripper_command(make_env: _MakeEnv):
    env, _ = make_env(unstable={3: 3})

    obs = _slot(env.reset(_token(), _draws(3)))[protocol.FRAME_OBS]

    for arm in keys.ARMS:
        measured = obs[protocol.arm_channel(protocol.OBS_GRIP, arm)]
        assert obs[keys.COMMANDED_GRIP][f'.{arm}'] == pytest.approx(1.0 - measured)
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


def _batch_draws(*layouts: int) -> dict[int, Any]:
    """The draw of each slot: its layout, and a seed 1000 above the layout."""
    return {slot: _draws(layout, 1000 + layout)[0] for slot, layout in enumerate(layouts)}


def test_each_slot_of_a_batch_runs_its_own_layout_with_its_own_seed(make_env: _MakeEnv):
    env, built = make_env(max_envs=3)

    slots = env.reset(_token(), _batch_draws(4, 0, 2), slots=3)[protocol.SLOTS]

    assert env.num_slots == 3
    assert (built[0].layouts, built[0].env_seeds) == ([4, 0, 2], [1004, 1000, 1002])
    assert [slot[protocol.FRAME_GOAL] for slot in slots] == [f'{_INSTRUCTION} 4', _INSTRUCTION, f'{_INSTRUCTION} 2']
    assert [slot[protocol.FRAME_OBS][_CAMERA].max() for slot in slots] == [4, 0, 2]


def test_two_slots_with_one_seed_run_their_own_layouts(make_env: _MakeEnv):
    env, built = make_env(max_envs=2)

    env.reset(_token(), {0: _draws(3, 9)[0], 1: _draws(5, 9)[0]}, slots=2)

    assert (built[0].layouts, built[0].env_seeds) == ([3, 5], [9, 9])


def test_each_slot_of_a_batch_takes_its_own_action_and_observes_its_own_state(make_env: _MakeEnv):
    env, _ = make_env(max_envs=2)
    env.reset(_token(), _batch_draws(0, 1), slots=2)
    actions = {0: _joint_action(np.full(_JOINTS, 0.1), 1.0), 1: _joint_action(np.full(_JOINTS, 0.2), 0.0)}

    observations = [slot[protocol.FRAME_OBS] for slot in env.step(actions)[protocol.SLOTS]]

    for slot, obs in enumerate(observations):
        np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_JOINT_POS, 'left')], 0.1 * (slot + 1))
        np.testing.assert_allclose(
            obs[protocol.arm_channel(protocol.OBS_EEF_POS, 'left')], [0.1, 0.2, 0.3 + 0.1 * slot]
        )
        assert obs[protocol.arm_channel(protocol.OBS_GRIP, 'left')] == pytest.approx(1.0 - slot, abs=1e-5)
        assert obs[keys.OBJECT_POSE]['.bowl0'][2] == slot
        assert obs[keys.COMMANDED_GRIP]['.left'] == slot


def test_the_mounts_of_a_batch_are_in_the_frame_of_each_slot(make_env: _MakeEnv):
    env, _ = make_env(max_envs=2)

    mounts = env.reset(_token(), _batch_draws(0, 1), slots=2)[protocol.FRAME_ROBOT_META][protocol.MOUNTS]

    np.testing.assert_allclose(mounts['robot_state.left.q'], [0.0, 0.3, 0.75, *_ROOT_QUAT], atol=1e-6)


def test_a_pose_delta_moves_the_arm_of_its_slot_from_the_pose_of_that_slot(make_env: _MakeEnv):
    env, built = make_env(max_envs=2)
    env.reset(_token(), _batch_draws(0, 1), slots=2)
    delta = _pose_command([0.0, 0.0, 0.05], kind=protocol.CARTESIAN_DELTA)
    move = _with_command(_with_command(_joint_action(np.zeros(_JOINTS), 0.0), 'left', delta), 'right', delta)

    env.step({0: move, 1: move})

    assert [action[_pose_key('left')][2] for action in built[0].actions] == pytest.approx([0.35, 0.45])


def _hold_still(*slots: int) -> dict[int, Any]:
    return {slot: _joint_action(np.zeros(_JOINTS), 0.0) for slot in slots}


def test_a_slot_that_ends_repeats_its_last_frame_while_the_others_go_on(make_env: _MakeEnv):
    env, built = make_env(succeed_at={1: 1}, max_envs=2)
    env.reset(_token(), _batch_draws(0, 1), slots=2)

    first = env.step(_hold_still(0, 1))[protocol.SLOTS]
    second = env.step(_hold_still(0))[protocol.SLOTS]

    assert [slot[protocol.FRAME_DONE] for slot in first] == [False, True]
    assert [slot[protocol.FRAME_DONE] for slot in second] == [False, True]
    assert second[1][protocol.FRAME_SUCCESS] and protocol.FRAME_FAULT not in second[1]
    assert [slot[protocol.FRAME_OBS][keys.PROCESS_SCORE] for slot in second] == [30.0, 15.0]
    assert built[0].acted == [[0, 1], [0]]


def test_an_action_for_a_slot_that_ended_does_not_reach_robodojo(make_env: _MakeEnv):
    env, built = make_env(succeed_at={1: 1}, max_envs=2)
    env.reset(_token(), _batch_draws(0, 1), slots=2)

    for _ in range(2):
        env.step(_hold_still(0, 1))

    assert built[0].acted == [[0, 1], [0]]


def test_one_unstable_layout_of_a_batch_ends_its_slot_alone(make_env: _MakeEnv):
    env, built = make_env(unstable={3: 3}, max_envs=2, env_class=_Interact)

    env.reset(_token(), _batch_draws(3, 4), slots=2)
    slots = env.step(_hold_still(0, 1))[protocol.SLOTS]

    assert slots[0][protocol.FRAME_DONE] and slots[0][protocol.FRAME_FAULT] == keys.FAULT_UNSTABLE_LAYOUT
    assert not slots[1][protocol.FRAME_DONE] and protocol.FRAME_FAULT not in slots[1]
    assert built[0].acted == [[1]]
    assert [call for call in built[0].calls if call.startswith('query')] == ['query_support_arm_traj 1']


def test_a_batch_is_reset_again_for_one_unstable_layout_and_each_slot_counts_its_own_attempts(make_env: _MakeEnv):
    env, built = make_env(unstable={3: 1}, max_envs=2)

    env.reset(_token(), _batch_draws(3, 4), slots=2)
    slots = env.step(_hold_still(0, 1))[protocol.SLOTS]

    assert [slot[protocol.FRAME_DONE] for slot in slots] == [False, False]
    assert [slot[keys.LAYOUT_ATTEMPTS] for slot in slots] == [2, 1]
    assert built[0].acted == [[0, 1]]


def test_the_slot_with_the_fewest_attempts_left_limits_the_resets_of_its_batch(make_env: _MakeEnv):
    env, _ = make_env(unstable={3: 3, 4: 3}, max_envs=2)

    env.reset(_token(), {0: _draws(3, attempt=2)[0], 1: _draws(4)[0]}, slots=2)
    slots = env.step(_hold_still(0, 1))[protocol.SLOTS]

    assert [slot[protocol.FRAME_FAULT] for slot in slots] == [keys.FAULT_UNSTABLE_LAYOUT] * 2
    assert [slot[keys.LAYOUT_ATTEMPTS] for slot in slots] == [3, 2]


def test_a_batch_with_no_stable_layout_ends_each_slot_with_a_fault(make_env: _MakeEnv):
    env, built = make_env(unstable={3: 3, 4: 3}, max_envs=2)

    env.reset(_token(), _batch_draws(3, 4), slots=2)
    slots = env.step(_hold_still(0, 1))[protocol.SLOTS]

    assert [slot[protocol.FRAME_FAULT] for slot in slots] == [keys.FAULT_UNSTABLE_LAYOUT] * 2
    assert built[0].acted == []


@pytest.mark.parametrize('broken', [1e9, np.nan])
def test_an_arm_fault_ends_its_slot_alone_with_the_last_observation(make_env: _MakeEnv, broken: float):
    class _Broken(_EvalEnv):
        def _act(self, action: dict, slot: int) -> None:
            super()._act(action, slot)
            if slot == 1:
                self.robot_manager.robot_key[0].data.joint_pos[slot, 0] = broken

        def get_obs_batch(self, env_idx_list: list[int]) -> list[dict]:
            # RoboDojo fails on a pose that is not finite.
            for slot in env_idx_list:
                assert np.isfinite(self.robot_manager.robot_key[0].data.joint_pos[slot]).all()
            return super().get_obs_batch(env_idx_list)

    env, built = make_env(env_class=_Broken, max_envs=2)
    env.reset(_token(), _batch_draws(0, 1), slots=2)

    faults = [env.step(_hold_still(0, 1))[protocol.SLOTS] for _ in range(2)][-1]

    fault = protocol.FAULT_NONFINITE_ARM if np.isnan(broken) else protocol.FAULT_ARM_OUT_OF_RANGE
    assert faults[1][protocol.FRAME_DONE] and not faults[1][protocol.FRAME_SUCCESS]
    assert faults[1][protocol.FRAME_FAULT] == fault
    np.testing.assert_allclose(faults[1][protocol.FRAME_OBS][protocol.arm_channel(protocol.OBS_JOINT_POS, 'left')], 0.0)
    assert not faults[0][protocol.FRAME_DONE]
    assert built[0].acted == [[0, 1], [0]]


def test_a_slot_that_no_client_drives_ends_at_once_with_no_fault(make_env: _MakeEnv):
    env, built = make_env(max_envs=3)
    draws = _batch_draws(5, 6)

    env.reset(_token(), {0: draws[0], 2: draws[1]}, slots=3)
    slots = env.step(_hold_still(0, 2))[protocol.SLOTS]

    assert [slot[protocol.FRAME_DONE] for slot in slots] == [False, True, False]
    assert protocol.FRAME_FAULT not in slots[1] and not slots[1][protocol.FRAME_SUCCESS]
    assert built[0].acted == [[0, 2]]


def test_a_batch_of_another_size_gets_its_own_eval_env(make_env: _MakeEnv):
    env, built = make_env(max_envs=3)

    env.reset(_token(), _batch_draws(0, 1, 2), slots=3)
    env.reset(_token(), _batch_draws(3, 4), slots=2)
    env.reset(_token(), _batch_draws(5, 6), slots=2)

    assert [native.num_envs for native in built] == [3, 2]
    assert built[0].sim is None


def test_a_reset_with_no_batch_size_builds_every_slot(make_env: _MakeEnv):
    env, built = make_env(max_envs=3)

    env.reset(_token(), _batch_draws(0))

    assert built[0].num_envs == 3


@pytest.mark.parametrize('slots', [0, 3])
def test_a_batch_that_the_server_cannot_step_is_refused(make_env: _MakeEnv, slots: int):
    env, built = make_env(max_envs=2)

    with pytest.raises(ValueError, match='this server steps 1 to 2'):
        env.reset(_token(), _batch_draws(0), slots=slots)
    assert built == []


def test_a_batch_of_make_toast_that_crashes_isaac_sim_is_refused(make_env: _MakeEnv):
    env, built = make_env(max_envs=10)
    token = _token('make_toast')

    with pytest.raises(ValueError, match='at most 5 episodes of make_toast'):
        env.reset(token, _batch_draws(0), slots=6)
    assert built == []
    env.reset(token, _batch_draws(0), slots=5)
    assert built[0].num_envs == 5


def test_an_arm_keeps_its_last_grip_on_a_grip_that_is_not_finite_and_the_batch_goes_on(make_env: _MakeEnv):
    env, built = make_env(max_envs=2)
    env.reset(_token(), _batch_draws(0, 1), slots=2)
    zeros = np.zeros(_JOINTS)

    env.step({0: _joint_action(zeros, 0.75), 1: _joint_action(zeros, np.nan)})
    env.step({0: _joint_action(zeros, np.nan), 1: _joint_action(zeros, 0.5)})

    # RoboDojo opens a gripper at a command of 1, and an episode starts with open grippers.
    grips = [action['left_ee_joint_state'][0] for action in built[0].actions]
    assert grips == [0.25, 1.0, 0.25, 0.5]
