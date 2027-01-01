"""The frames the ABC env server answers, checked against a stand-in for ``abc_sim`` in positronic's interpreter."""

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from positronic import geom
from positronic.eval import keys as eval_keys
from positronic.eval import mount_pose
from positronic.simulator.amazon_abc import mapping
from positronic.simulator.amazon_abc.adapter import CAMERAS, AbcAdapter
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.tests.mujoco_chain import hinge_chain_xml

_ABC_DIR = Path(__file__).parents[1]
_SERVER_DIR = _ABC_DIR.parent / 'env_server'
_APERTURE_PATH = _ABC_DIR.parents[1] / 'drivers' / 'gripper' / 'aperture.py'
_TIMESTEP, _DECIMATION = 0.002, 17
_PROMPT = 'put the plastic bottles in the bin'
_TOKEN = {
    mapping.TOKEN_TASK: 'put_plastic_bottles_in_bin',
    mapping.TOKEN_CAMERA_HEIGHT: 4,
    mapping.TOKEN_CAMERA_WIDTH: 6,
    mapping.TOKEN_CAMERA_VIEW: mapping.CameraView.ZED_X.value,
    mapping.TOKEN_EPISODE_STEPS: 3540,
}
_DRAWS = {0: {mapping.DRAW_SEED: 0}}


_SCENE = (
    f'<mujoco><compiler angle="radian"/><option timestep="{_TIMESTEP}"/><worldbody>'
    f'{hinge_chain_xml("left", 0.3, mapping.ARM_JOINTS)}{hinge_chain_xml("right", -0.3, mapping.ARM_JOINTS)}'
    '<body name="gate" pos="0.1 0.05 1.6" quat="0.9 0.1 0.3 0.2"><camera name="top" quat="0 1 0 0" fovy="58"/></body>'
    '<body name="left_wrist" pos="0.4 0.3 1.2"><camera name="left" quat="0 1 0 0" fovy="58"/></body>'
    '<body name="right_wrist" pos="0.4 -0.3 1.2"><camera name="right" pos="0.01 0 0" quat="0 1 0 0" fovy="58"/></body>'
    '</worldbody></mujoco>'
)


class _FakeScene:
    """The part of ABC's gym env that the server drives, with the verdict a test sets."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(_SCENE)
        self.data = mujoco.MjData(self.model)
        self._control_decimation = _DECIMATION
        self.robot_names = list(mapping.ARMS)
        self.terminate_on_success = False
        self.max_episode_steps: int | None = None
        self.task: str | None = None
        self.reward = 0.0
        self.terminated: bool | None = None
        self.truncated = False
        # None stands for a task that ships no evaluator, which ABC reports as no metrics at all.
        self.task_eval: dict[str, Any] | None = {mapping.ABC_EVAL_EVER_SUCCESS: False}
        self.prompt = _PROMPT
        # Whether a step of a scored task omits its metrics, as a broken ABC would.
        self.drops_step_metrics = False
        self.actions: list[np.ndarray] = []
        # How many builds raise as ABC's unseeded build-time draw raises when it cannot lay out a scene.
        self.failed_layouts = 0
        self.builds = 0
        self.seeds: list[int | None] = []  # the seed of each reset
        # How many observations were rendered after a reset, as a moved camera needs.
        self.renders = 0
        # The gripper width ABC reports per arm, in i2rt's aperture (1 open).
        self.apertures = dict.fromkeys(mapping.ARMS, 0.0)

    def forget_arm_state(self) -> None:
        pass

    def reset(self, seed: int | None = None, randomize: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
        self.seeds.append(seed)
        return self._obs(), {}

    def get_obs(self) -> dict[str, Any]:
        self.renders += 1
        return self._obs()

    def evaluate_task(self) -> Any:
        if self.task_eval is None:
            return None
        return types.SimpleNamespace(to_info=lambda squeeze: {'num_bottles_in_bin': 0})

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.actions.append(action)
        # ABC's own step: it ends a trial at its first success when the server asks it to.
        if self.task_eval is None or self.drops_step_metrics:
            terminated = bool(self.terminated) if self.terminated is not None else False
            return self._obs(), self.reward, terminated, self.truncated, {}
        terminated = (
            self.terminated
            if self.terminated is not None
            else (self.terminate_on_success and self.task_eval[mapping.ABC_EVAL_EVER_SUCCESS])
        )
        return self._obs(), self.reward, terminated, self.truncated, {mapping.ABC_INFO_TASK_EVAL: self.task_eval}

    def close(self) -> None:
        pass

    def _obs(self) -> dict[str, Any]:
        images = {camera: np.zeros((3, 4, 6), dtype=np.uint8) for camera in CAMERAS.values()}
        return {
            mapping.ABC_OBS_STATE: np.concatenate([
                np.append(np.zeros(mapping.ARM_JOINTS), self.apertures[arm]) for arm in self.robot_names
            ]),
            mapping.ABC_OBS_IMAGES: images,
            mapping.ABC_OBS_PROMPT: self.prompt,
        }


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def scene() -> _FakeScene:
    return _FakeScene()


@pytest.fixture
def env(monkeypatch, scene: _FakeScene) -> Any:
    """An ``AbcEnv`` loaded as the server's interpreter loads it, with ``abc_sim`` answering ``scene``."""
    abc_sim = types.ModuleType('abc_sim')
    task = types.SimpleNamespace(name=_TOKEN[mapping.TOKEN_TASK], env_task='bottles', prompt=_PROMPT)

    def make_env(
        task: str, terminate_on_success: bool = False, max_episode_steps: int | None = None, **_: Any
    ) -> _FakeScene:
        scene.builds += 1
        if scene.failed_layouts > 0:
            scene.failed_layouts -= 1
            raise RuntimeError('put_relative could not place non-overlapping objects')
        scene.task = task
        scene.terminate_on_success = terminate_on_success
        scene.max_episode_steps = max_episode_steps
        return scene

    abc_sim.__dict__.update(get_task_spec=lambda name: task, list_task_specs=lambda: [task], make_env=make_env)
    monkeypatch.setitem(sys.modules, 'abc_sim', abc_sim)
    for name in ('protocol', 'arm_action', 'dls_ik', 'mujoco_ik', 'mujoco_state', 'server'):
        monkeypatch.setitem(sys.modules, name, _load(name, _SERVER_DIR / f'{name}.py'))
    monkeypatch.setitem(sys.modules, 'mapping', _load('mapping', _ABC_DIR / 'mapping.py'))
    monkeypatch.setitem(sys.modules, 'aperture', _load('aperture', _APERTURE_PATH))
    monkeypatch.setitem(sys.modules, 'camera_fit', _load('camera_fit', _ABC_DIR / 'camera_fit.py'))
    module = _load('abc_env', _ABC_DIR / 'env.py')
    monkeypatch.setitem(sys.modules, 'abc_env', module)
    return module.AbcEnv()


def _zed_x_fit() -> Any:
    """The ZED-X fit of the ``camera_fit`` module that the ``env`` fixture loads."""
    return sys.modules['camera_fit'].ZED_X_FIT


def _camera(scene: _FakeScene, name: str) -> tuple[np.ndarray, np.ndarray, float]:
    camera = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    rotation = scene.data.cam_xmat[camera].reshape(3, 3).copy()
    return scene.data.cam_xpos[camera].copy(), rotation, scene.model.cam_fovy[camera]


def _camera_ids(scene: _FakeScene) -> list[tuple[str, int]]:
    return [(n, mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, n)) for n in ('top', 'left', 'right')]


def _hold_both() -> dict[str, Any]:
    action: dict[str, Any] = {}
    for arm in mapping.ARMS:
        action[protocol.arm_channel(protocol.ROBOT_COMMAND, arm)] = {protocol.COMMAND_TYPE: protocol.HOLD}
        action[protocol.arm_channel(protocol.TARGET_GRIP, arm)] = 0.0
    return action


def test_a_reset_answers_one_slot_beside_the_scene_meta_and_the_control_period(env):
    frame = env.reset(_TOKEN, _DRAWS)

    assert set(frame) == {protocol.SLOTS, protocol.FRAME_META, protocol.FRAME_ROBOT_META, protocol.FRAME_CONTROL_DT}
    (slot,) = frame[protocol.SLOTS]
    assert protocol.arm_channel(protocol.OBS_JOINT_POS, 'right') in slot[protocol.FRAME_OBS]
    assert frame[protocol.FRAME_META] == {mapping.META_TASK: _PROMPT}
    assert frame[protocol.FRAME_CONTROL_DT] == pytest.approx(_TIMESTEP * _DECIMATION)
    assert slot[protocol.FRAME_GOAL] == _PROMPT
    assert env.reset(_TOKEN, _DRAWS)[protocol.SLOTS][0][protocol.FRAME_GOAL] == _PROMPT


def test_the_listing_states_each_tasks_prompt_as_its_instruction(env):
    assert env.tasks({}) == [{mapping.TASK_NAME: _TOKEN[mapping.TOKEN_TASK], protocol.TASK_INSTRUCTION: _PROMPT}]


def test_a_reset_that_draws_another_prompt_reports_it_as_the_goal(env, scene):
    scene.prompt = 'put all red objects in the bin'

    (slot,) = env.reset(_TOKEN, _DRAWS)[protocol.SLOTS]

    assert slot[protocol.FRAME_GOAL] == 'put all red objects in the bin'


def test_the_d405_view_keeps_abcs_own_cameras(env, scene):
    stock = {name: (scene.model.cam_pos[c].copy(), scene.model.cam_quat[c].copy()) for name, c in _camera_ids(scene)}
    env.reset({**_TOKEN, mapping.TOKEN_CAMERA_VIEW: mapping.CameraView.D405.value}, _DRAWS)

    for name, c in _camera_ids(scene):
        np.testing.assert_array_equal(scene.model.cam_pos[c], stock[name][0])
        np.testing.assert_array_equal(scene.model.cam_quat[c], stock[name][1])
        assert scene.model.cam_fovy[c] == 58


@pytest.mark.parametrize(('extent', 'near'), [(3.0, 0.042), (4.2, 0.042), (5.0, 0.05)])
def test_a_reset_moves_the_near_clip_plane_out_and_renders_the_frame_again(
    env: Any, scene: _FakeScene, extent: float, near: float
):
    scene.model.stat.extent = extent
    env.reset({**_TOKEN, mapping.TOKEN_CAMERA_VIEW: mapping.CameraView.D405.value}, _DRAWS)

    assert scene.model.vis.map.znear * scene.model.stat.extent == pytest.approx(near)
    assert scene.renders == 1


def test_the_zed_x_view_places_the_top_camera_from_the_arm_mounts_and_renders_the_frame_again(env, scene):
    frame = env.reset(_TOKEN, _DRAWS)

    top = _zed_x_fit().top
    position, rotation, fovy = _camera(scene, 'top')
    # The fake scene's arm mounts stand at y = +-0.3 on the world axes, so their midpoint is the origin.
    np.testing.assert_allclose(position, top.offset, atol=1e-9)
    forward = -rotation[:, 2]
    assert np.degrees(np.arcsin(-forward[2])) == pytest.approx(top.pitch_deg, abs=1e-6)
    assert np.degrees(np.arctan2(forward[1], forward[0])) == pytest.approx(top.yaw_deg, abs=1e-6)
    assert fovy == top.fovy_deg
    assert scene.renders == 1
    assert frame[protocol.SLOTS]


def test_each_mount_is_where_the_bundled_yam_model_stands_under_its_abc_arm(env):
    mounts = env.reset(_TOKEN, _DRAWS)[protocol.FRAME_ROBOT_META][protocol.MOUNTS]

    # The fake scene's arm bases stand at y = +-0.3 on the world axes.
    for arm, y in (('left', 0.3), ('right', -0.3)):
        signal = protocol.arm_channel(protocol.ROBOT_STATE, arm) + protocol.JOINTS_SUFFIX
        assert mount_pose(mounts[signal]) == geom.Transform3D(np.array([0.0, y, 0.0]) + mapping.BUNDLED_YAM_BASE)


def test_each_mount_carries_the_rotation_of_its_abc_arm_base(env, scene):
    # A quarter turn about x also turns the offset of the bundled base, which is along z.
    quarter_turn = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0]
    scene.model.body_quat[scene.model.body('right_base').id] = quarter_turn

    mounts = env.reset(_TOKEN, _DRAWS)[protocol.FRAME_ROBOT_META][protocol.MOUNTS]

    base_body = geom.Transform3D(np.array([0.0, -0.3, 0.0]), geom.Rotation.from_quat(quarter_turn))
    bundled_base = base_body * geom.Transform3D(np.array(mapping.BUNDLED_YAM_BASE))
    right = protocol.arm_channel(protocol.ROBOT_STATE, 'right') + protocol.JOINTS_SUFFIX
    assert mount_pose(mounts[right]) == bundled_base


def test_the_zed_x_view_turns_each_wrist_camera_from_abcs_pose_and_keeps_it_on_its_body(env, scene):
    mujoco.mj_kinematics(scene.model, scene.data)
    mujoco.mj_camlight(scene.model, scene.data)
    stock = {arm: _camera(scene, arm) for arm in ('left', 'right')}
    env.reset(_TOKEN, _DRAWS)

    for arm, wrist in _zed_x_fit().wrists.items():
        position, rotation, fovy = _camera(scene, arm)
        stock_position, stock_rotation, _ = stock[arm]
        np.testing.assert_allclose(stock_rotation.T @ (position - stock_position), wrist.offset, atol=1e-9)
        # Turns about the camera's own x, then y, then z axes: MuJoCo's 'xyz' Euler sequence.
        quat, turn = np.empty(4), np.empty(9)
        mujoco.mju_euler2Quat(quat, np.radians(wrist.rotation_deg), 'xyz')
        mujoco.mju_quat2Mat(turn, quat)
        np.testing.assert_allclose(stock_rotation.T @ rotation, turn.reshape(3, 3), atol=1e-9)
        assert fovy == wrist.fovy_deg


def test_a_reset_refuses_a_scene_whose_control_period_is_not_the_one_the_eval_converts_its_timeout_at(env, scene):
    scene._control_decimation = _DECIMATION + 1

    with pytest.raises(RuntimeError, match='steps every 0.036'):
        env.reset(_TOKEN, _DRAWS)


def test_a_reset_refuses_an_unknown_camera_view(env):
    with pytest.raises(ValueError, match='is not a valid CameraView'):
        env.reset({**_TOKEN, mapping.TOKEN_CAMERA_VIEW: 'brunello'}, _DRAWS)


_EVER_SUCCESS, _EVER_FAILED = mapping.ABC_EVAL_EVER_SUCCESS, mapping.ABC_EVAL_EVER_FAILED


# Each kind of ABC evaluator, with the metrics it reports at the pin:
# - most tasks latch `ever_success` at their first success;
# - ball_tray_balancing reports `ever_failed`, and `ever_success` as `not ever_failed`;
# - count_into_opaque_box reports `ever_failed` as always false, and `ever_success` as the count at that step.
@pytest.mark.parametrize(
    ('task_eval', 'truncated', 'done', 'success'),
    [
        ({_EVER_SUCCESS: False}, False, False, False),
        ({_EVER_SUCCESS: True}, False, True, True),
        ({_EVER_SUCCESS: False}, True, True, False),
        ({_EVER_SUCCESS: True, _EVER_FAILED: False}, False, False, True),
        ({_EVER_SUCCESS: True, _EVER_FAILED: False}, True, True, True),
        ({_EVER_SUCCESS: False, _EVER_FAILED: True}, False, True, False),
        ({_EVER_SUCCESS: False, _EVER_FAILED: False}, False, False, False),
        ({_EVER_SUCCESS: True, _EVER_FAILED: False}, False, False, True),
        ({_EVER_SUCCESS: True, _EVER_FAILED: False}, True, True, True),
        ({_EVER_SUCCESS: False, _EVER_FAILED: False}, True, True, False),
    ],
    ids=[
        'running',
        'succeeded',
        'out_of_time',
        'ball_still_held',
        'ball_held_to_the_limit',
        'ball_dropped',
        'count_wrong_while_running',
        'count_right_while_running',
        'count_right_at_the_limit',
        'count_wrong_at_the_limit',
    ],
)
def test_a_step_ends_the_trial_and_gives_its_verdict_as_abcs_own_eval_does(
    env, scene, task_eval: dict[str, bool], truncated: bool, done: bool, success: bool
):
    env.reset(_TOKEN, _DRAWS)
    scene.task_eval, scene.truncated = task_eval, truncated

    frame = env.step({0: _hold_both()})

    assert set(frame) == {protocol.SLOTS, protocol.FRAME_CONTROL_DT}
    (slot,) = frame[protocol.SLOTS]
    assert set(slot) == {
        protocol.FRAME_OBS,
        protocol.FRAME_DONE,
        protocol.FRAME_SUCCESS,
        protocol.FRAME_REWARD,
        protocol.FRAME_TERMINATED,
        protocol.FRAME_TRUNCATED,
    }
    assert (slot[protocol.FRAME_DONE], slot[protocol.FRAME_SUCCESS]) == (done, success)


def test_the_env_is_built_for_the_task_so_abc_attaches_that_tasks_evaluator(env, scene):
    env.reset(_TOKEN, _DRAWS)

    # Several tasks share one scene (`env_task`): ABC picks the evaluator and the prompt by the task name.
    assert scene.task == _TOKEN[mapping.TOKEN_TASK]


def test_a_build_whose_unseeded_layout_fails_is_built_again(env, scene):
    scene.failed_layouts = 1

    frame = env.reset(_TOKEN, _DRAWS)

    # The seeded reset draws the trial's scene, so the scene the failed build drew was never the trial's.
    assert (scene.builds, len(frame[protocol.SLOTS])) == (2, 1)


def test_a_build_that_keeps_failing_raises_after_a_bounded_number_of_tries(env, scene):
    scene.failed_layouts = 100

    with pytest.raises(RuntimeError, match='could not place'):
        env.reset(_TOKEN, _DRAWS)
    assert scene.builds < 100


def test_abc_truncates_a_trial_at_the_steps_the_token_names(env, scene):
    env.reset({**_TOKEN, mapping.TOKEN_EPISODE_STEPS: 50}, _DRAWS)

    assert scene.max_episode_steps == 50


def test_the_draw_seeds_the_scene_that_the_token_built(env: Any, scene: _FakeScene):
    for seed in (3, 4, None):
        env.reset(_TOKEN, {0: {mapping.DRAW_SEED: seed}})

    assert (scene.builds, scene.seeds) == (1, [3, 4, None])


def test_a_token_with_other_episode_steps_builds_the_env_again(env, scene):
    env.reset(_TOKEN, _DRAWS)
    env.reset({**_TOKEN, mapping.TOKEN_EPISODE_STEPS: 50}, _DRAWS)

    assert (scene.builds, scene.max_episode_steps) == (2, 50)


def test_a_scene_hook_changes_each_built_env_once_before_its_reset(env, scene):
    hooked = []
    hooked_env = type(env)(lambda built: hooked.append((built, scene.builds)))
    scene.failed_layouts = 1

    hooked_env.reset(_TOKEN, _DRAWS)
    hooked_env.reset(_TOKEN, {0: {mapping.DRAW_SEED: 3}})
    hooked_env.reset({**_TOKEN, mapping.TOKEN_EPISODE_STEPS: 50}, _DRAWS)

    # The failed build is not hooked; a reset of the built env is not hooked again; a new build is.
    assert hooked == [(scene, 2), (scene, 3)]


def test_a_scene_hook_file_is_loaded_with_its_keyword_arguments(env, tmp_path):
    hook_file = tmp_path / 'layout.py'
    hook_file.write_text('def install(env, bin_kind):\n    env.bin_kind = bin_kind\n')
    built = types.SimpleNamespace()

    try:
        sys.modules['abc_env'].load_scene_hook(f'{hook_file}:install', {'bin_kind': 'rig_bin'})(built)
    finally:
        sys.modules.pop('layout', None)

    assert built.bin_kind == 'rig_bin'


def test_a_scene_hook_file_with_a_dataclass_of_postponed_annotations_loads(env, tmp_path):
    hook_file = tmp_path / 'layout_dataclass.py'
    hook_file.write_text(
        'from __future__ import annotations\n'
        'import dataclasses\n\n'
        '@dataclasses.dataclass\n'
        'class Bin:\n    kind: str\n\n'
        'def install(env, bin_kind):\n    env.bin = Bin(bin_kind)\n'
    )
    built = types.SimpleNamespace()

    try:
        sys.modules['abc_env'].load_scene_hook(f'{hook_file}:install', {'bin_kind': 'rig_bin'})(built)
    finally:
        sys.modules.pop('layout_dataclass', None)

    assert built.bin.kind == 'rig_bin'


def test_a_scene_hook_file_that_fails_to_load_can_load_after_a_fix(env, tmp_path):
    hook_file = tmp_path / 'layout_broken.py'
    hook_file.write_text('raise RuntimeError("broken")\n')
    with pytest.raises(RuntimeError, match='broken'):
        sys.modules['abc_env'].load_scene_hook(f'{hook_file}:install', {})
    hook_file.write_text('def install(env):\n    env.fixed = True\n')
    built = types.SimpleNamespace()

    try:
        sys.modules['abc_env'].load_scene_hook(f'{hook_file}:install', {})(built)
    finally:
        sys.modules.pop('layout_broken', None)

    assert built.fixed


def test_a_scene_hook_file_with_the_name_of_a_loaded_module_is_refused(env, tmp_path):
    hook_file = tmp_path / 'json.py'
    hook_file.write_text('def install(env):\n    pass\n')

    with pytest.raises(ValueError, match='rename it'):
        sys.modules['abc_env'].load_scene_hook(f'{hook_file}:install', {})


def test_a_scene_hook_without_a_python_file_is_refused(env):
    with pytest.raises(ValueError, match='<file>.py:<function>'):
        sys.modules['abc_env'].load_scene_hook('standing.install', {})


@pytest.mark.parametrize(('truncated', 'done'), [(False, False), (True, True)], ids=['running', 'at_the_horizon'])
def test_a_task_without_an_evaluator_runs_to_abcs_horizon_and_never_succeeds(env, scene, truncated: bool, done: bool):
    scene.task_eval = None
    env.reset(_TOKEN, _DRAWS)
    scene.truncated = truncated

    (slot,) = env.step({0: _hold_both()})[protocol.SLOTS]

    assert (slot[protocol.FRAME_DONE], slot[protocol.FRAME_SUCCESS]) == (done, False)


def test_a_step_of_a_scored_task_that_reports_no_metrics_raises(env, scene):
    env.reset(_TOKEN, _DRAWS)
    scene.drops_step_metrics = True

    # Run to its horizon, it would record a failure that hides the broken evaluator.
    with pytest.raises(RuntimeError, match='no task metrics'):
        env.step({0: _hold_both()})


def test_a_count_task_is_decided_by_its_count_at_the_limit_and_not_by_an_earlier_right_count(env, scene):
    env.reset(_TOKEN, _DRAWS)
    adapter = AbcAdapter(CAMERAS)
    scene.task_eval = {_EVER_SUCCESS: True, _EVER_FAILED: False}
    assert adapter.terminal(protocol.slot_frame(env.step({0: _hold_both()}), 0)) is None

    scene.task_eval, scene.truncated = {_EVER_SUCCESS: False, _EVER_FAILED: False}, True
    result = protocol.slot_frame(env.step({0: _hold_both()}), 0)

    assert adapter.terminal(result) == {eval_keys.SUCCESS: False}


def test_a_step_of_a_scored_task_whose_metrics_carry_no_verdict_raises(env, scene):
    env.reset(_TOKEN, _DRAWS)
    scene.task_eval = {'num_bottles_in_bin': 0}

    # ABC's own eval reads the verdict by its key; a default would record a failure that hides the broken evaluator.
    with pytest.raises(KeyError, match=_EVER_SUCCESS):
        env.step({0: _hold_both()})


def test_a_step_reports_the_prompt_the_task_moved_to_as_the_goal_once(env, scene):
    env.reset(_TOKEN, _DRAWS)
    scene.prompt = 'find the red mug'

    moved = protocol.slot_frame(env.step({0: _hold_both()}), 0)
    kept = protocol.slot_frame(env.step({0: _hold_both()}), 0)

    assert moved[protocol.FRAME_GOAL] == 'find the red mug'
    assert protocol.FRAME_GOAL not in kept


def test_the_client_reads_the_envs_own_verdict_from_its_slot(env, scene):
    env.reset(_TOKEN, _DRAWS)
    scene.task_eval = {_EVER_SUCCESS: True}

    result = protocol.slot_frame(env.step({0: _hold_both()}), 0)

    assert AbcAdapter(CAMERAS).terminal(result) == {eval_keys.SUCCESS: True}


def test_a_pose_out_of_reach_holds_that_arm_and_moves_the_other(env, scene):
    env.reset(_TOKEN, _DRAWS)
    action = _hold_both()
    far = np.concatenate([[10.0, 0.0, 0.0], np.eye(3).reshape(-1)])
    action[protocol.arm_channel(protocol.ROBOT_COMMAND, 'left')] = {
        protocol.COMMAND_TYPE: protocol.CARTESIAN,
        protocol.COMMAND_POSE: far,
    }
    target = np.full(mapping.ARM_JOINTS, 0.2)
    action[protocol.arm_channel(protocol.ROBOT_COMMAND, 'right')] = {
        protocol.COMMAND_TYPE: protocol.JOINT_POS,
        protocol.COMMAND_JOINT_POS: target,
    }

    env.step({0: action})

    left, right = np.split(scene.actions[-1], len(mapping.ARMS))
    np.testing.assert_allclose(left[: mapping.ARM_JOINTS], np.zeros(mapping.ARM_JOINTS))
    np.testing.assert_allclose(right[: mapping.ARM_JOINTS], target)


def test_a_pose_in_reach_moves_the_arm_to_it(env, scene):
    env.reset(_TOKEN, _DRAWS)
    site = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_SITE, mapping.CONTROL_SITE.format(arm='left'))
    scene.data.qpos[: mapping.ARM_JOINTS] = 0.3
    mujoco.mj_kinematics(scene.model, scene.data)
    pose = np.concatenate([scene.data.site_xpos[site], scene.data.site_xmat[site]])
    scene.data.qpos[: mapping.ARM_JOINTS] = 0.25
    action = _hold_both()
    action[protocol.arm_channel(protocol.ROBOT_COMMAND, 'left')] = {
        protocol.COMMAND_TYPE: protocol.CARTESIAN,
        protocol.COMMAND_POSE: pose,
    }

    env.step({0: action})

    left, _right = np.split(scene.actions[-1], len(mapping.ARMS))
    np.testing.assert_allclose(left[: mapping.ARM_JOINTS], np.full(mapping.ARM_JOINTS, 0.3), atol=1e-2)


def _left_command(command: dict[str, Any], grip: float = 0.0) -> dict[str, Any]:
    action = _hold_both()
    action[protocol.arm_channel(protocol.ROBOT_COMMAND, 'left')] = command
    action[protocol.arm_channel(protocol.TARGET_GRIP, 'left')] = grip
    return action


def _joint_position(joints: np.ndarray) -> dict:
    return {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: joints}


def _joint_delta(delta: np.ndarray) -> dict:
    return {protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: delta}


@pytest.mark.parametrize(
    'command',
    [
        _joint_position(np.full(mapping.ARM_JOINTS, np.nan)),
        _joint_position(np.full(mapping.ARM_JOINTS, np.inf)),
        _joint_position(np.zeros(mapping.ARM_JOINTS - 1)),
        _joint_delta(np.full(mapping.ARM_JOINTS, np.nan)),
        _joint_delta(np.zeros(mapping.ARM_JOINTS - 1)),
    ],
    ids=['nan', 'infinite', 'too_few_joints', 'delta_nan', 'delta_too_few_joints'],
)
def test_a_joint_command_that_is_no_finite_pose_of_the_arm_holds_that_arm(env, scene, command: dict):
    env.reset(_TOKEN, _DRAWS)
    scene.data.qpos[: mapping.ARM_JOINTS] = 0.25
    action = _left_command(command)
    target = np.full(mapping.ARM_JOINTS, 0.2)
    action[protocol.arm_channel(protocol.ROBOT_COMMAND, 'right')] = {
        protocol.COMMAND_TYPE: protocol.JOINT_POS,
        protocol.COMMAND_JOINT_POS: target,
    }

    env.step({0: action})

    left, right = np.split(scene.actions[-1], len(mapping.ARMS))
    np.testing.assert_allclose(left[: mapping.ARM_JOINTS], np.full(mapping.ARM_JOINTS, 0.25))
    np.testing.assert_allclose(right[: mapping.ARM_JOINTS], target)


def test_a_finite_joint_target_at_the_joint_limit_is_stepped(env, scene):
    env.reset(_TOKEN, _DRAWS)
    limit = np.full(mapping.ARM_JOINTS, 3.0)

    env.step({0: _left_command({protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: limit})})

    left, _right = np.split(scene.actions[-1], len(mapping.ARMS))
    np.testing.assert_allclose(left[: mapping.ARM_JOINTS], limit)


def test_each_gripper_opens_in_proportion_to_its_grip_target(env: Any, scene: _FakeScene):
    env.reset(_TOKEN, _DRAWS)
    levels = np.linspace(0.0, 1.0, 101)
    sweep = np.concatenate([levels, levels[::-1]])
    hold = {protocol.COMMAND_TYPE: protocol.HOLD}

    opened = []
    for grip in sweep:
        env.step({
            0: {
                protocol.arm_channel(channel, arm): value
                for arm in mapping.ARMS
                for channel, value in ((protocol.ROBOT_COMMAND, hold), (protocol.TARGET_GRIP, float(grip)))
            }
        })
        opened.append([hand[-1] for hand in np.split(scene.actions[-1], len(mapping.ARMS))])

    np.testing.assert_allclose(opened, np.stack([1.0 - sweep] * len(mapping.ARMS), axis=1), rtol=0, atol=1e-6)


def test_a_grip_target_that_is_not_finite_holds_the_grippers_measured_width(env, scene):
    scene.apertures = {'left': 0.6, 'right': 0.1}
    env.reset(_TOKEN, _DRAWS)

    env.step({0: _left_command({protocol.COMMAND_TYPE: protocol.HOLD}, grip=np.nan)})

    left, right = np.split(scene.actions[-1], len(mapping.ARMS))
    # i2rt's aperture: the grip target 0.0 of the right arm is a fully open gripper.
    assert (left[-1], right[-1]) == (pytest.approx(0.6), pytest.approx(1.0))


def test_a_step_preserves_native_reward_terminated_and_truncated_separately_from_verdict(
    env: Any, scene: _FakeScene
) -> None:
    env.reset(_TOKEN, _DRAWS)
    scene.reward = 0.75
    scene.terminated = True
    scene.truncated = False
    scene.task_eval = {_EVER_SUCCESS: False}

    (slot,) = env.step({0: _hold_both()})[protocol.SLOTS]

    assert slot[protocol.FRAME_REWARD] == pytest.approx(0.75)
    assert slot[protocol.FRAME_TERMINATED] is True
    assert slot[protocol.FRAME_TRUNCATED] is False
    recorded = slot[protocol.FRAME_OBS][mapping.OBS_TASK_EVAL]
    assert '.reward' not in recorded
    assert recorded[f'.{mapping.TASK_EVAL_NATIVE_REWARD}'] == pytest.approx(0.75)
    assert bool(recorded[f'.{mapping.TASK_EVAL_NATIVE_TERMINATED}']) is True
    assert bool(recorded[f'.{mapping.TASK_EVAL_NATIVE_TRUNCATED}']) is False


def test_a_step_keeps_the_task_evaluators_own_reward_separate_from_native_step_reward(
    env: Any, scene: _FakeScene
) -> None:
    env.reset(_TOKEN, _DRAWS)
    scene.reward = 0.25
    scene.terminated = False
    scene.truncated = True
    scene.task_eval = {_EVER_SUCCESS: False, 'reward': 1.5}

    (slot,) = env.step({0: _hold_both()})[protocol.SLOTS]

    assert slot[protocol.FRAME_REWARD] == pytest.approx(0.25)
    assert slot[protocol.FRAME_TERMINATED] is False
    assert slot[protocol.FRAME_TRUNCATED] is True
    recorded = slot[protocol.FRAME_OBS][mapping.OBS_TASK_EVAL]
    assert recorded['.reward'] == pytest.approx(1.5)
    assert recorded[f'.{mapping.TASK_EVAL_NATIVE_REWARD}'] == pytest.approx(0.25)
    assert bool(recorded[f'.{mapping.TASK_EVAL_NATIVE_TERMINATED}']) is False
    assert bool(recorded[f'.{mapping.TASK_EVAL_NATIVE_TRUNCATED}']) is True


def test_an_unscored_task_records_native_step_signals_without_synthesizing_task_eval_reward(
    env: Any, scene: _FakeScene
) -> None:
    scene.task_eval = None
    env.reset(_TOKEN, _DRAWS)
    scene.reward = -0.1
    scene.terminated = False
    scene.truncated = True

    (slot,) = env.step({0: _hold_both()})[protocol.SLOTS]

    assert slot[protocol.FRAME_REWARD] == pytest.approx(-0.1)
    assert slot[protocol.FRAME_TERMINATED] is False
    assert slot[protocol.FRAME_TRUNCATED] is True
    recorded = slot[protocol.FRAME_OBS][mapping.OBS_TASK_EVAL]
    assert '.reward' not in recorded
    assert recorded[f'.{mapping.TASK_EVAL_NATIVE_REWARD}'] == pytest.approx(-0.1)
    assert bool(recorded[f'.{mapping.TASK_EVAL_NATIVE_TRUNCATED}']) is True
