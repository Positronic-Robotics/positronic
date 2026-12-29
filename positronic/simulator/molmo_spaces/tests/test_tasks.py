"""MolmoSpaces trial construction and evaluation through the policy harness."""

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pos3
import pytest
from eval_vocabulary.episode import MOLMO_REWARD_SIGNAL, MOLMO_TASK_METRICS_SIGNAL

from positronic import keys
from positronic.cfg.eval.sim import molmo as molmo_cfg
from positronic.cfg.eval.sim.molmo import _TIMEOUT_MARGIN_SEC, benchmarks
from positronic.cli.eval.run import main
from positronic.dataset import Episode
from positronic.dataset.local_dataset import LocalDataset
from positronic.drivers.roboarm.command import JointPosition
from positronic.eval import keys as eval_keys
from positronic.policy.tests.test_harness import StubPolicy
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.proxy import EnvTask, RemoteEnvControlSystem
from positronic.simulator.env_server.server import EnvProtocol
from positronic.simulator.env_server.tests.conftest import serve_env
from positronic.simulator.molmo_spaces import keys as molmo_keys
from positronic.simulator.molmo_spaces import mapping
from positronic.simulator.molmo_spaces.adapter import ShoulderSide, benchmark_params, camera_dict
from positronic.simulator.molmo_spaces.success_profile import SuccessProfile
from positronic.simulator.molmo_spaces.tests.make_fixture import build_payload

_PICK = {
    molmo_keys.SUITE: 'molmospaces-bench-v1',
    molmo_keys.SCENE_DATASET: 'procthor-10k',
    molmo_keys.TASK_CONFIG: 'FrankaPickDroidMiniBench',
    molmo_keys.BENCHMARK: 'pick_20251231',
}
_PLACE = {**_PICK, molmo_keys.TASK_CONFIG: 'FrankaPickandPlaceDroidMiniBench', molmo_keys.BENCHMARK: 'pnp_20260111'}
_PICK_HORIZON_SEC = 30.0
_PLACE_HORIZON_SEC = 60.0


@pytest.fixture
def asked(monkeypatch) -> list[Any]:
    """Specs sent to the proxy, which returns one episode from each of two benchmarks."""
    specs: list[Any] = []

    def tasks(self, selection: Any) -> list[EnvTask]:
        specs.append(selection)
        return [
            EnvTask(
                'put the banana in the bowl',
                {
                    **_PICK,
                    eval_keys.TASK: 'put the banana in the bowl',
                    molmo_keys.EPISODE_INDEX: 0,
                    molmo_keys.TASK_HORIZON: _PICK_HORIZON_SEC,
                },
            ),
            EnvTask(
                'put the mug on the shelf',
                {
                    **_PLACE,
                    eval_keys.TASK: 'put the mug on the shelf',
                    molmo_keys.EPISODE_INDEX: 0,
                    molmo_keys.TASK_HORIZON: _PLACE_HORIZON_SEC,
                },
            ),
        ]

    monkeypatch.setattr(RemoteEnvControlSystem, 'tasks', tasks)
    return specs


def test_the_env_answers_which_episodes_the_sweep_runs(asked):
    ev = benchmarks.override(trial_count=2).instantiate()
    assert asked == []

    trials = list(ev.tasks())

    assert asked == [{mapping.WITH_RIGHT_SHOULDER: True}]
    scenes = [trial.prepare_args[eval_keys.SCENE] for trial in trials]
    assert [scene[molmo_keys.TASK_CONFIG] for scene in scenes] == [
        'FrankaPickDroidMiniBench',
        'FrankaPickDroidMiniBench',
        'FrankaPickandPlaceDroidMiniBench',
        'FrankaPickandPlaceDroidMiniBench',
    ]
    assert all(eval_keys.SEED not in scene for scene in scenes)
    assert [trial.meta[eval_keys.TRIAL_INDEX] for trial in trials] == [0, 1, 2, 3]
    assert trials[0].meta[molmo_keys.BENCHMARK] == 'pick_20251231'
    assert [trial.instruction for trial in trials] == ['put the banana in the bowl'] * 2 + [
        'put the mug on the shelf'
    ] * 2


def test_the_benchmark_dimensions_and_the_episode_selection_ride_the_spec(asked):
    ev = benchmarks.override(suite='molmospaces-bench-v2', task_config=['A', 'B'], episodes=[0, 1]).instantiate()
    ev.tasks()
    assert asked == [
        {
            'suite': 'molmospaces-bench-v2',
            'task_config': ['A', 'B'],
            mapping.SELECT_EPISODES: [0, 1],
            mapping.WITH_RIGHT_SHOULDER: True,
        }
    ]


def test_a_horizon_override_rides_the_spec_and_no_override_sends_none(asked):
    benchmarks.override(horizon_sec=120.0).instantiate().tasks()
    benchmarks.instantiate().tasks()
    assert asked == [
        {mapping.SELECT_HORIZON_SEC: 120.0, mapping.WITH_RIGHT_SHOULDER: True},
        {mapping.WITH_RIGHT_SHOULDER: True},
    ]


@pytest.mark.parametrize('horizon_sec', [0.0, -1.0, float('nan'), float('inf')])
def test_an_invalid_horizon_override_is_refused(horizon_sec):
    with pytest.raises(ValueError, match='horizon_sec must be finite and positive'):
        benchmarks.override(horizon_sec=horizon_sec).instantiate()


def test_the_collection_config_asks_the_pick_mini_benchmark_for_a_two_minute_horizon(asked):
    molmo_cfg.pick_mini_collect.instantiate().tasks()
    assert asked == [
        {
            'suite': 'molmospaces-bench-v2',
            'scene_dataset': 'procthor-10k',
            'task_config': 'FrankaPickDroidMiniBench',
            'benchmark': 'FrankaPickDroidMiniBench_json_benchmark_20251231',
            mapping.SELECT_HORIZON_SEC: 120.0,
            mapping.WITH_RIGHT_SHOULDER: True,
        }
    ]
    assert molmo_cfg.pick_mini_collect.kwargs['with_object_image_points'] is False


def _listing_of(selection: dict[str, Any]) -> list[EnvTask]:
    """What the env lists for a selection of one benchmark and pinned episodes."""
    bench = benchmark_params(
        mapping.BenchmarkPath(**{field: selection[field] for field in mapping.BenchmarkPath._fields})
    )
    return [
        EnvTask(
            f'pick it, episode {i}',
            {
                **bench,
                eval_keys.TASK: 'pick it',
                molmo_keys.EPISODE_INDEX: i,
                molmo_keys.TASK_HORIZON: _PICK_HORIZON_SEC,
            },
        )
        for i in selection[mapping.SELECT_EPISODES]
    ]


def test_episode_paths_list_each_benchmark_once_and_run_the_pins_in_their_order(monkeypatch):
    specs: list[dict[str, Any]] = []
    monkeypatch.setattr(
        RemoteEnvControlSystem, 'tasks', lambda self, selection: specs.append(selection) or _listing_of(selection)
    )
    pick = 'molmospaces-bench-v1/procthor-10k/FrankaPickDroidMiniBench/pick_20251231'
    hard = 'molmospaces-bench-v1/holodeck-objaverse/FrankaPickHardBench/hard_20260206'
    paths = [f'{pick}/11', f'{hard}/0', f'{pick}/49', f'{hard}/295']

    trials = benchmarks.override(episode_paths=paths, trial_count=2).instantiate().tasks()

    assert [s[mapping.SELECT_EPISODES] for s in specs] == [[11, 49], [0, 295]]
    assert [mapping.BenchmarkPath(*(s[f] for f in mapping.BenchmarkPath._fields)).scene_dataset for s in specs] == [
        'procthor-10k',
        'holodeck-objaverse',
    ]
    scenes = [trial.prepare_args[eval_keys.SCENE] for trial in trials]
    assert [(scene[molmo_keys.SCENE_DATASET], scene[molmo_keys.EPISODE_INDEX]) for scene in scenes] == [
        ('procthor-10k', 11),
        ('procthor-10k', 11),
        ('holodeck-objaverse', 0),
        ('holodeck-objaverse', 0),
        ('procthor-10k', 49),
        ('procthor-10k', 49),
        ('holodeck-objaverse', 295),
        ('holodeck-objaverse', 295),
    ]
    assert [trial.instruction for trial in trials[::2]] == [f'pick it, episode {i}' for i in (11, 0, 49, 295)]


def test_episode_paths_carry_the_horizon_override(monkeypatch):
    specs: list[dict[str, Any]] = []
    monkeypatch.setattr(
        RemoteEnvControlSystem, 'tasks', lambda self, selection: specs.append(selection) or _listing_of(selection)
    )
    path = 'molmospaces-bench-v1/procthor-10k/FrankaPickDroidMiniBench/pick_20251231/11'

    benchmarks.override(episode_paths=[path], horizon_sec=120.0).instantiate().tasks()
    benchmarks.override(episode_paths=[path]).instantiate().tasks()

    assert [s.get(mapping.SELECT_HORIZON_SEC) for s in specs] == [120.0, None]


@pytest.mark.parametrize('bound', [{'suite': 'molmospaces-bench-v1'}, {'episodes': [0]}, {'task_config': 'A'}])
def test_episode_paths_refuse_a_benchmark_dimension_or_episodes_beside_them(asked, bound):
    path = 'molmospaces-bench-v1/procthor-10k/FrankaPickDroidMiniBench/pick_20251231/11'
    with pytest.raises(ValueError, match=f'--eval.{next(iter(bound))} must be unset'):
        benchmarks.override(episode_paths=[path], **bound).instantiate()
    assert asked == []


@pytest.mark.parametrize('path', ['procthor-10k/FrankaPickDroidMiniBench/pick_20251231/11', 'a/b/c/d/x', 'a/b/c/d'])
def test_a_malformed_episode_path_is_refused(asked, path):
    with pytest.raises(ValueError):
        benchmarks.override(episode_paths=[path]).instantiate()
    assert asked == []


def test_an_empty_episode_path_list_is_refused(asked):
    with pytest.raises(ValueError, match='--eval.episode_paths must name at least one episode'):
        benchmarks.override(episode_paths=[]).instantiate()
    assert asked == []


def test_an_explicit_seed_sweeps_each_episode(asked):
    ev = benchmarks.override(seed=5, trial_count=2).instantiate()
    scenes = [trial.prepare_args[eval_keys.SCENE] for trial in ev.tasks()]
    assert [scene[eval_keys.SEED] for scene in scenes] == [5, 6, 5, 6]


def _exterior_sides(ev) -> list:
    return [trial.meta[molmo_keys.EXTERIOR_SIDES] for trial in ev.tasks()]


@pytest.mark.parametrize('seed', [None, 3])
def test_every_trial_of_a_run_shares_one_exterior_order(asked, seed):
    ev = benchmarks.override(seed=seed, trial_count=2).instantiate()
    sides = _exterior_sides(ev)
    assert len(sides) == 4 and all(s == sides[0] for s in sides)
    assert sorted(sides[0]) == [side.value for side in ShoulderSide]
    assert {keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2} <= ev.embodiment.observations.keys()


def test_an_explicit_seed_fixes_the_exterior_order_and_seeds_draw_both_orders(asked):
    orders = {seed: _exterior_sides(benchmarks.override(seed=seed).instantiate())[0] for seed in range(16)}
    assert all(_exterior_sides(benchmarks.override(seed=seed).instantiate())[0] == orders[seed] for seed in orders)
    assert {tuple(order) for order in orders.values()} == {tuple(ShoulderSide), tuple(reversed(ShoulderSide))}


def test_a_run_without_the_right_shoulder_serves_the_left_shoulder_alone_and_keeps_every_episode(asked):
    ev = benchmarks.override(with_right_shoulder=False, seed=3).instantiate()
    assert _exterior_sides(ev) == [[ShoulderSide.LEFT.value]] * 2
    assert asked[-1] == {mapping.WITH_RIGHT_SHOULDER: False}
    assert keys.EXTERIOR_IMAGE in ev.embodiment.observations.keys()
    assert keys.EXTERIOR_IMAGE_2 not in ev.embodiment.observations.keys()


def test_a_non_positive_trial_count_is_refused():
    with pytest.raises(ValueError, match='trial_count'):
        benchmarks.override(trial_count=0).instantiate()


@pytest.mark.parametrize('timeout', [0.0, -1.0, float('nan'), float('inf'), -float('inf')])
def test_invalid_timeout_fails_before_discovering_tasks(asked, timeout):
    with pytest.raises(ValueError, match='timeout must be finite and positive'):
        benchmarks.override(timeout=timeout).instantiate()
    assert asked == []


def test_timeout_defaults_to_each_benchmark_horizon_plus_a_margin(asked, caplog):
    with caplog.at_level(logging.WARNING):
        trials = list(benchmarks.instantiate().tasks())
    expected = [_PICK_HORIZON_SEC + _TIMEOUT_MARGIN_SEC, _PLACE_HORIZON_SEC + _TIMEOUT_MARGIN_SEC]
    assert [trial.timeout_sec for trial in trials] == expected
    assert not caplog.records


def test_an_explicit_timeout_replaces_the_backstop_and_warns(asked, caplog):
    with caplog.at_level(logging.WARNING):
        short = benchmarks.override(timeout=20.0).instantiate().tasks()
        long = benchmarks.override(timeout=999.0).instantiate().tasks()
    assert [trial.timeout_sec for trial in short] == [20.0, 20.0]
    assert [trial.timeout_sec for trial in long] == [999.0, 999.0]
    assert len(caplog.records) == 2


def _hook_record(request: dict[str, Any]) -> str | None:
    """The record of the hook file that a selection or a reset token names, as the server states it."""
    hook_file = mapping.HookFile.of(request)
    return hook_file.record if hook_file is not None else None


class _MolmoObservationEnv(EnvProtocol):
    BENCHMARK = mapping.BenchmarkPath(
        'molmospaces-bench-v1', 'procthor-10k', 'FrankaPickDroidMiniBench', 'pick_20251231'
    )
    INSTRUCTION = 'Hold the arm still'
    # The scene meta of a reset, which the policy never gets: the listing gives each task its instruction.
    RESET_TASK = 'the text of the reset meta'
    CONTROL_DT = 0.1
    HORIZON_STEPS = 5

    def __init__(self, done_after: int | None):
        self._done_after = done_after
        self.selections = []
        self.tokens = []
        self.draws = []
        self.actions = []
        self.observation = {
            **build_payload(),
            mapping.OBS_SIM_STATE: np.arange(10, dtype=np.float64),
            mapping.OBS_TASK_METRICS: protocol.numeric_signals({
                mapping.TASK_METRIC_REWARD: 0.25,
                'success': False,
                'receptacle_pos_displacement': [0.0, 0.01, 0.0],
            }),
        }

    def tasks(self, spec):
        self.selections.append(spec)
        return [
            {
                **self.BENCHMARK._asdict(),
                mapping.DRAW_EPISODE_INDEX: 3,
                mapping.TASK_NAME: self.INSTRUCTION,
                protocol.TASK_INSTRUCTION: self.INSTRUCTION,
                mapping.TASK_HORIZON_SEC: self.HORIZON_STEPS * self.CONTROL_DT,
                mapping.TASK_ENV_HOOK: _hook_record(spec),
            }
        ]

    def reset(self, token: Any, draws: dict[int, Any], slots: int | None = None) -> dict[str, Any]:
        self.tokens.append(token)
        self.draws.append(draws)
        self.actions.clear()
        return {
            protocol.SLOTS: [{protocol.FRAME_OBS: self.observation}],
            protocol.FRAME_META: {
                mapping.META_TASK: self.RESET_TASK,
                mapping.META_SUCCESS_PROFILE: token[mapping.TOKEN_SUCCESS_PROFILE],
                mapping.META_ENV_HOOK: _hook_record(token),
            },
            protocol.FRAME_ROBOT_META: {},
            protocol.FRAME_CONTROL_DT: self.CONTROL_DT,
        }

    def step(self, actions):
        (action,) = actions.values()  # this env serves one slot
        self.actions.append(action)
        return {
            protocol.SLOTS: [
                {
                    protocol.FRAME_OBS: self.observation,
                    protocol.FRAME_DONE: self._done_after is not None and len(self.actions) >= self._done_after,
                    protocol.FRAME_SUCCESS: False,
                }
            ],
            protocol.FRAME_CONTROL_DT: self.CONTROL_DT,
        }

    def close(self):
        pass


@pytest.mark.timeout(60.0)
@pytest.mark.parametrize(('done_after', 'timeout', 'seed'), [(5, None, 7), (None, 0.3, None)])
def test_molmo_eval_carries_observations_commands_and_trial_results(monkeypatch, tmp_path, done_after, timeout, seed):
    env = _MolmoObservationEnv(done_after)
    joints = env.observation[protocol.OBS_JOINT_POS]
    policy = StubPolicy(command=JointPosition(joints), target_grip=0.0)
    with serve_env(env) as address, pos3.mirror():
        monkeypatch.setattr(molmo_cfg, 'serve_molmo_spaces', lambda hook_root: nullcontext(address))
        ev = benchmarks.override(**env.BENCHMARK._asdict(), episodes=3, seed=seed, timeout=timeout).instantiate()
        main(policy=policy, evals=[ev], output_dir=tmp_path)

    assert env.selections == [
        {**env.BENCHMARK._asdict(), mapping.SELECT_EPISODES: 3, mapping.WITH_RIGHT_SHOULDER: True}
    ]
    assert env.tokens == [
        {
            **env.BENCHMARK._asdict(),
            mapping.WITH_RIGHT_SHOULDER: True,
            mapping.WITH_OBJECT_IMAGE_POINTS: True,
            mapping.TOKEN_SUCCESS_PROFILE: SuccessProfile.MOLMO_NATIVE.value,
        }
    ]
    assert env.draws == [{0: {mapping.DRAW_EPISODE_INDEX: 3, mapping.DRAW_SEED: seed}}]
    assert policy.observations
    last_obs = policy.observations[-1]
    assert last_obs[keys.TASK] == env.INSTRUCTION
    np.testing.assert_array_equal(last_obs[keys.JOINTS], joints)
    assert last_obs[keys.GRIP] == env.observation[protocol.OBS_GRIP]
    dataset = LocalDataset(tmp_path)
    assert len(dataset) == 1
    episode = dataset[0]
    assert isinstance(episode, Episode)
    for logical, candidates in camera_dict([
        ShoulderSide(s) for s in episode.static[molmo_keys.EXTERIOR_SIDES]
    ]).items():
        np.testing.assert_array_equal(last_obs[logical], env.observation[candidates[-1]])
    wires = [protocol.single_arm(action) for action in env.actions]
    commands = [w for w in wires if w[protocol.ROBOT_COMMAND][protocol.COMMAND_TYPE] == protocol.JOINT_POS]
    assert commands, 'the policy command never reached the environment'
    for wire in commands:
        np.testing.assert_array_equal(wire[protocol.ROBOT_COMMAND][protocol.COMMAND_JOINT_POS], joints)
        assert wire[protocol.TARGET_GRIP] == 0.0

    assert episode.static[eval_keys.TERMINATED] is (done_after is not None)
    if done_after is not None:
        assert episode.static[eval_keys.SUCCESS] is False
        assert len(env.actions) == done_after
    else:
        assert eval_keys.SUCCESS not in episode.static
    recorded = {keys.JOINTS, keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2, mapping.OBS_SIM_STATE}
    assert recorded <= episode.signals.keys()
    assert {v for v, _ in episode.signals[MOLMO_REWARD_SIGNAL]} == {0.25}
    assert not any(v for v, _ in episode.signals[f'{MOLMO_TASK_METRICS_SIGNAL}.success'])
    displacement, _ = episode.signals[f'{MOLMO_TASK_METRICS_SIGNAL}.receptacle_pos_displacement'][0]
    np.testing.assert_array_equal(displacement, [0.0, 0.01, 0.0])


@pytest.mark.timeout(60.0)
def test_an_eval_without_the_object_image_points_asks_each_reset_to_drop_them(monkeypatch, tmp_path):
    env = _MolmoObservationEnv(done_after=2)
    policy = StubPolicy(command=JointPosition(env.observation[protocol.OBS_JOINT_POS]), target_grip=0.0)
    with serve_env(env) as address, pos3.mirror():
        monkeypatch.setattr(molmo_cfg, 'serve_molmo_spaces', lambda hook_root: nullcontext(address))
        ev = benchmarks.override(**env.BENCHMARK._asdict(), episodes=3, with_object_image_points=False).instantiate()
        main(policy=policy, evals=[ev], output_dir=tmp_path)

    assert [token[mapping.WITH_OBJECT_IMAGE_POINTS] for token in env.tokens] == [False]


@pytest.mark.timeout(60.0)
def test_an_eval_asks_each_reset_for_its_success_profile_and_records_it(monkeypatch, tmp_path):
    env = _MolmoObservationEnv(done_after=2)
    policy = StubPolicy(command=JointPosition(env.observation[protocol.OBS_JOINT_POS]), target_grip=0.0)
    with serve_env(env) as address, pos3.mirror():
        monkeypatch.setattr(molmo_cfg, 'serve_molmo_spaces', lambda hook_root: nullcontext(address))
        ev = benchmarks.override(**env.BENCHMARK._asdict(), episodes=3, success_profile='strict_v1').instantiate()
        main(policy=policy, evals=[ev], output_dir=tmp_path)

    assert [token[mapping.TOKEN_SUCCESS_PROFILE] for token in env.tokens] == [SuccessProfile.STRICT_V1.value]
    assert LocalDataset(tmp_path)[0].static[molmo_keys.SUCCESS_PROFILE] == SuccessProfile.STRICT_V1.value


def test_an_eval_refuses_a_success_profile_that_it_does_not_know():
    with pytest.raises(ValueError, match='strict_v0'):
        benchmarks.override(success_profile='strict_v0').instantiate()


def _no_launch(hook_root):
    raise AssertionError('the eval launched an env server')


@pytest.mark.timeout(60.0)
def test_an_eval_with_an_env_server_dials_it_and_launches_none(monkeypatch, tmp_path):
    env = _MolmoObservationEnv(done_after=2)
    policy = StubPolicy(command=JointPosition(env.observation[protocol.OBS_JOINT_POS]), target_grip=0.0)
    monkeypatch.setattr(molmo_cfg, 'serve_molmo_spaces', _no_launch)
    with serve_env(env) as (host, port), pos3.mirror():
        ev = benchmarks.override(**env.BENCHMARK._asdict(), episodes=3, env_server=f'{host}:{port}').instantiate()
        main(policy=policy, evals=[ev], output_dir=tmp_path)

    assert len(env.tokens) == 1
    assert len(env.actions) == 2
    assert LocalDataset(tmp_path)[0].static[molmo_keys.ENV_HOOK] is None


@pytest.mark.timeout(60.0)
def test_an_eval_with_a_hook_names_it_in_each_selection_and_reset_token_of_a_dialed_server_and_records_it(
    monkeypatch, tmp_path
):
    hook = tmp_path / 'site_hook.py'
    hook.write_text('HOOK = None\n')
    hook_file = mapping.HookFile.read(hook)
    env = _MolmoObservationEnv(done_after=2)
    policy = StubPolicy(command=JointPosition(env.observation[protocol.OBS_JOINT_POS]), target_grip=0.0)
    monkeypatch.setattr(molmo_cfg, 'serve_molmo_spaces', _no_launch)
    with serve_env(env) as (host, port), pos3.mirror():
        ev = benchmarks.override(
            **env.BENCHMARK._asdict(), episodes=3, env_hook=str(hook), env_server=f'{host}:{port}'
        ).instantiate()
        main(policy=policy, evals=[ev], output_dir=tmp_path / 'run')

    assert [mapping.HookFile.of(selection) for selection in env.selections] == [hook_file]
    assert [mapping.HookFile.of(token) for token in env.tokens] == [hook_file]
    assert LocalDataset(tmp_path / 'run')[0].static[molmo_keys.ENV_HOOK] == hook_file.record


@pytest.mark.timeout(60.0)
def test_an_eval_with_a_hook_launches_its_server_with_the_directory_of_the_hook_as_its_hook_root(monkeypatch, tmp_path):
    hook = tmp_path / 'hooks' / 'site_hook.py'
    hook.parent.mkdir()
    hook.write_text('HOOK = None\n')
    hook_roots: list[Path | None] = []
    env = _MolmoObservationEnv(done_after=2)
    policy = StubPolicy(command=JointPosition(env.observation[protocol.OBS_JOINT_POS]), target_grip=0.0)
    with serve_env(env) as address, pos3.mirror():
        monkeypatch.setattr(
            molmo_cfg, 'serve_molmo_spaces', lambda hook_root: hook_roots.append(hook_root) or nullcontext(address)
        )
        ev = benchmarks.override(**env.BENCHMARK._asdict(), episodes=3, env_hook=str(hook)).instantiate()
        main(policy=policy, evals=[ev], output_dir=tmp_path / 'run')

    assert hook_roots == [hook.parent.resolve()]


@pytest.mark.parametrize('env_server', ['localhost', 'localhost:port', ':8765'])
def test_an_env_server_without_a_host_and_a_port_is_refused(env_server):
    with pytest.raises(ValueError, match='--eval.env_server is host:port'):
        benchmarks.override(env_server=env_server).instantiate()


# An episode camera that the policy sees in place of the default camera of its image key.
_EPISODE_CAMERA = 'exo_camera_2'


@pytest.mark.timeout(60.0)
def test_an_episode_camera_serves_that_camera_under_its_image_key_and_the_trial_records_it(monkeypatch, tmp_path):
    env = _MolmoObservationEnv(done_after=2)
    env.observation[_EPISODE_CAMERA] = np.full_like(env.observation[mapping.RIGHT_SHOULDER_CAMERA], 7)
    policy = StubPolicy(command=JointPosition(env.observation[protocol.OBS_JOINT_POS]), target_grip=0.0)
    episode_cameras = {keys.EXTERIOR_IMAGE_2: _EPISODE_CAMERA}
    with serve_env(env) as address, pos3.mirror():
        monkeypatch.setattr(molmo_cfg, 'serve_molmo_spaces', lambda hook_root: nullcontext(address))
        ev = benchmarks.override(
            **env.BENCHMARK._asdict(), episodes=3, with_right_shoulder=False, episode_cameras=episode_cameras
        ).instantiate()
        main(policy=policy, evals=[ev], output_dir=tmp_path)

    last_obs = policy.observations[-1]
    np.testing.assert_array_equal(last_obs[keys.EXTERIOR_IMAGE_2], env.observation[_EPISODE_CAMERA])
    np.testing.assert_array_equal(last_obs[keys.EXTERIOR_IMAGE], env.observation[mapping.LEFT_SHOULDER_CAMERAS[-1]])
    assert [token[mapping.WITH_RIGHT_SHOULDER] for token in env.tokens] == [False]
    static = LocalDataset(tmp_path)[0].static
    assert static[molmo_keys.EPISODE_CAMERAS] == episode_cameras
    assert static[molmo_keys.EXTERIOR_SIDES] == [ShoulderSide.LEFT.value]
    assert static[molmo_keys.ENV_HOOK] is None


def test_an_episode_camera_in_place_of_the_first_exterior_records_no_exterior_sides(asked):
    episode_cameras = {keys.EXTERIOR_IMAGE: _EPISODE_CAMERA}
    ev = benchmarks.override(with_right_shoulder=False, episode_cameras=episode_cameras).instantiate()
    for trial in ev.tasks():
        assert molmo_keys.EXTERIOR_SIDES not in trial.meta
        assert trial.meta[molmo_keys.EPISODE_CAMERAS] == episode_cameras


def test_an_episode_camera_for_a_drawn_exterior_is_refused():
    with pytest.raises(ValueError, match='set with_right_shoulder=False'):
        benchmarks.override(episode_cameras={keys.EXTERIOR_IMAGE_2: _EPISODE_CAMERA}).instantiate()


@pytest.mark.parametrize('camera', [mapping.RIGHT_SHOULDER_CAMERA, *mapping.LEFT_SHOULDER_CAMERAS])
def test_an_episode_camera_that_is_a_shoulder_camera_is_refused(camera):
    with pytest.raises(ValueError, match='shoulder camera'):
        benchmarks.override(with_right_shoulder=False, episode_cameras={keys.EXTERIOR_IMAGE_2: camera}).instantiate()


def test_an_episode_camera_for_a_key_other_than_the_wrist_and_the_exteriors_is_refused():
    with pytest.raises(ValueError, match='not one of'):
        benchmarks.override(episode_cameras={'image.top': _EPISODE_CAMERA}).instantiate()


def test_the_listing_of_an_eval_with_a_hook_names_the_hook_file_with_the_digest_of_its_bytes(asked, tmp_path):
    hook = tmp_path / 'hook.py'
    hook.write_text('HOOK = None\n')

    benchmarks.override(env_hook=str(hook)).instantiate().tasks()

    (selection,) = asked
    assert mapping.HookFile.of(selection) == mapping.HookFile.read(hook)


_PICK_PATH = 'molmospaces-bench-v1/procthor-10k/FrankaPickDroidMiniBench/pick_20251231'
_HARD_PATH = 'molmospaces-bench-v1/holodeck-objaverse/FrankaPickHardBench/hard_20260206'
# The settings of an episode set that sees an episode camera in place of the right shoulder camera.
_EPISODE_CAMERA_SET = {
    'with_right_shoulder': False,
    'episode_cameras': {keys.EXTERIOR_IMAGE_2: _EPISODE_CAMERA},
    'with_object_image_points': False,
    'success_profile': SuccessProfile.STRICT_V1.value,
}


def test_episode_sets_list_each_set_under_its_settings_and_run_the_sets_in_order(monkeypatch):
    specs: list[dict[str, Any]] = []
    monkeypatch.setattr(
        RemoteEnvControlSystem, 'tasks', lambda self, selection: specs.append(selection) or _listing_of(selection)
    )
    sets = [
        {'episode_paths': [f'{_PICK_PATH}/11', f'{_HARD_PATH}/0']},
        {'episode_paths': [f'{_PICK_PATH}/49'], **_EPISODE_CAMERA_SET},
    ]

    ev = benchmarks.override(episode_sets=sets, success_profile='molmo_native_tail_v1', seed=3).instantiate()
    trials = ev.tasks()

    assert [(s[mapping.SELECT_EPISODES], s[mapping.WITH_RIGHT_SHOULDER]) for s in specs] == [
        ([11], True),
        ([0], True),
        ([49], False),
    ]
    scenes = [trial.prepare_args[eval_keys.SCENE] for trial in trials]
    assert [scene[molmo_keys.EPISODE_INDEX] for scene in scenes] == [11, 0, 49]
    assert [scene[molmo_keys.SUCCESS_PROFILE] for scene in scenes] == ['molmo_native_tail_v1'] * 2 + ['strict_v1']
    assert [scene[molmo_keys.WITH_RIGHT_SHOULDER] for scene in scenes] == [True, True, False]
    assert [scene[molmo_keys.WITH_OBJECT_IMAGE_POINTS] for scene in scenes] == [True, True, False]
    assert [scene[molmo_keys.EPISODE_CAMERAS] for scene in scenes] == [{}, {}, {keys.EXTERIOR_IMAGE_2: _EPISODE_CAMERA}]
    assert scenes[0][molmo_keys.EXTERIOR_SIDES] == scenes[1][molmo_keys.EXTERIOR_SIDES]
    assert scenes[2][molmo_keys.EXTERIOR_SIDES] == [ShoulderSide.LEFT.value]
    assert ev.embodiment.observations.keys() >= {keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2}


@pytest.mark.timeout(60.0)
def test_one_eval_resets_each_episode_set_under_its_hook_cameras_and_profile(monkeypatch, tmp_path):
    hook = tmp_path / 'site_hook.py'
    hook.write_text('HOOK = None\n')
    hook_file = mapping.HookFile.read(hook)
    env = _MolmoObservationEnv(done_after=2)
    env.observation[_EPISODE_CAMERA] = np.full_like(env.observation[mapping.RIGHT_SHOULDER_CAMERA], 7)
    policy = StubPolicy(command=JointPosition(env.observation[protocol.OBS_JOINT_POS]), target_grip=0.0)
    episode = f'{env.BENCHMARK.relative}/3'
    sets = [{'episode_paths': [episode], 'env_hook': str(hook), **_EPISODE_CAMERA_SET}, {'episode_paths': [episode]}]
    monkeypatch.setattr(molmo_cfg, 'serve_molmo_spaces', _no_launch)
    with serve_env(env) as (host, port), pos3.mirror():
        ev = benchmarks.override(episode_sets=sets, env_server=f'{host}:{port}').instantiate()
        main(policy=policy, evals=[ev], output_dir=tmp_path / 'run')

    assert [mapping.HookFile.of(selection) for selection in env.selections] == [hook_file, None]
    settings = (mapping.WITH_RIGHT_SHOULDER, mapping.WITH_OBJECT_IMAGE_POINTS, mapping.TOKEN_SUCCESS_PROFILE)
    assert [[token[key] for key in settings] for token in env.tokens] == [
        [False, False, SuccessProfile.STRICT_V1.value],
        [True, True, SuccessProfile.MOLMO_NATIVE.value],
    ]
    assert [mapping.HookFile.of(token) for token in env.tokens] == [hook_file, None]
    np.testing.assert_array_equal(policy.observations[0][keys.EXTERIOR_IMAGE_2], env.observation[_EPISODE_CAMERA])
    statics = [episode.static for episode in LocalDataset(tmp_path / 'run')]
    assert [static[molmo_keys.ENV_HOOK] for static in statics] == [hook_file.record, None]
    assert [static[molmo_keys.WITH_RIGHT_SHOULDER] for static in statics] == [False, True]


@pytest.mark.parametrize(
    'bound', [{'episode_paths': [f'{_PICK_PATH}/11']}, {'suite': 'molmospaces-bench-v1'}, {'episodes': [0]}]
)
def test_episode_sets_refuse_episode_paths_a_benchmark_dimension_or_episodes_beside_them(asked, bound):
    with pytest.raises(ValueError, match=f'--eval.{next(iter(bound))} must be unset'):
        benchmarks.override(episode_sets=[{'episode_paths': [f'{_PICK_PATH}/49']}], **bound).instantiate()
    assert asked == []


@pytest.mark.parametrize(
    ('sets', 'match'),
    [
        ([], 'must hold at least one set'),
        ([{'env_hook': None}], r'episode_sets\[0\].episode_paths must name at least one episode'),
        ([{'episode_paths': [f'{_PICK_PATH}/11'], 'seed': 3}], "not \\['seed'\\]"),
        (
            [
                {'episode_paths': [f'{_PICK_PATH}/11']},
                {'episode_paths': [f'{_PICK_PATH}/49'], 'with_right_shoulder': False},
            ],
            'other image keys',
        ),
        ([{'episode_paths': [f'{_PICK_PATH}/11'], 'success_profile': 'strict_v0'}], 'strict_v0'),
    ],
)
def test_a_malformed_episode_set_is_refused(asked, sets, match):
    with pytest.raises(ValueError, match=match):
        benchmarks.override(episode_sets=sets).instantiate()
    assert asked == []


def test_episode_sets_with_hook_files_in_two_directories_need_a_dialed_server(asked, tmp_path):
    hooks = [tmp_path / 'a' / 'hook_a.py', tmp_path / 'b' / 'hook_b.py']
    for hook in hooks:
        hook.parent.mkdir()
        hook.write_text('HOOK = None\n')
    sets = [{'episode_paths': [f'{_PICK_PATH}/{i}'], 'env_hook': str(hook)} for i, hook in enumerate(hooks)]
    with pytest.raises(ValueError, match='dial a server'):
        benchmarks.override(episode_sets=sets).instantiate()
    benchmarks.override(episode_sets=sets, env_server='localhost:8765').instantiate()
