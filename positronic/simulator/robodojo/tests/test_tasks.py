"""Which trials a RoboDojo eval runs and which of them RoboDojo scores: the adapter maps the env's records, the config
sweeps the layouts of each, and the score of a task is over its first stable layouts.

The env server's task listing is a stand-in, since a real listing needs RoboDojo's checkout; ``e2e.py`` lists the
real benchmark.
"""

import importlib
import json
import runpy
import subprocess
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import configuronic as cfn
import numpy as np
import pos3
import pytest
from eval_vocabulary.episode import (
    ROBODOJO_CHECKS_SIGNAL,
    ROBODOJO_COMMANDED_GRIP_SIGNAL,
    ROBODOJO_LAYOUT,
    ROBODOJO_LAYOUT_ATTEMPTS,
    ROBODOJO_LAYOUT_SET,
    ROBODOJO_MAX_LAYOUT_ATTEMPTS,
    ROBODOJO_OBJECT_POSE_SIGNAL,
    ROBODOJO_PROCESS_SCORE_SIGNAL,
    ROBODOJO_UNSTABLE_LAYOUT_FAULT,
)

import pimm
from positronic import keys
from positronic.cfg.eval.sim import robodojo as robodojo_cfg
from positronic.cli.eval.run import main
from positronic.dataset.local_dataset import LocalDataset
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, bundled_arx_x5_model
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.proxy import RemoteEnvControlSystem
from positronic.simulator.env_server.server import EnvProtocol
from positronic.simulator.env_server.tests.conftest import serve_env
from positronic.simulator.robodojo import keys as robodojo_keys
from positronic.simulator.robodojo import launcher
from positronic.simulator.robodojo.adapter import CAMERAS, RobodojoAdapter
from positronic.simulator.robodojo.tests import parity, parity_record
from positronic.simulator.robodojo.tests.parity import (
    DemoPolicy,
    EpisodeResult,
    compare,
    read_native,
    read_positronic,
    scored,
)
from positronic.tests.testing_coutils import drive_scheduler


def _record(name: str, instruction: str, *, step_limit: int, eval_nums: int) -> dict[str, Any]:
    return {
        robodojo_keys.RECORD_NAME: name,
        protocol.TASK_INSTRUCTION: instruction,
        robodojo_keys.RECORD_STEP_LIMIT: step_limit,
        robodojo_keys.RECORD_EVAL_NUMS: eval_nums,
        robodojo_keys.RECORD_DIMENSION: 'generalization',
        robodojo_keys.RECORD_CONTROL_DT: 0.04,
    }


# The text of a task record whose layout gives the text of each trial.
_GENERAL_TEXT = 'Stack the blocks.'


class _Listing:
    """The env server's task listing: two tasks of different step limits and episode counts for every spec."""

    def __init__(self) -> None:
        self.asked: list[dict[str, Any]] = []

    def tasks(self, selection: dict[str, Any]) -> list[dict[str, Any]]:
        self.asked.append(selection)
        return [
            _record('stack_bowls', 'Stack the three bowls together.', step_limit=800, eval_nums=3),
            _record('stack_blocks_by_language', _GENERAL_TEXT, step_limit=400, eval_nums=2),
        ]


@pytest.fixture
def listing(monkeypatch: pytest.MonkeyPatch) -> _Listing:
    """The listing that the proxy reads through the real adapter."""
    fake = _Listing()
    monkeypatch.setattr(RemoteEnvControlSystem, '_connect', lambda self: fake)
    return fake


def _layouts(trials: list) -> list[tuple[str, int, int]]:
    scenes = [trial.prepare_args[eval_keys.SCENE] for trial in trials]
    return [(s[eval_keys.TASK], s[ROBODOJO_LAYOUT_SET], s[ROBODOJO_LAYOUT]) for s in scenes]


def test_the_benchmark_runs_the_episodes_of_robodojos_own_eval_on_layout_set_0(listing: _Listing):
    ev = robodojo_cfg.benchmark.instantiate()
    assert listing.asked == []

    trials = list(ev.tasks())

    assert listing.asked == [{}]
    assert _layouts(trials) == [
        ('stack_bowls', 0, 0),
        ('stack_bowls', 0, 1),
        ('stack_bowls', 0, 2),
        ('stack_blocks_by_language', 0, 0),
        ('stack_blocks_by_language', 0, 1),
    ]
    assert [trial.meta[eval_keys.TRIAL_INDEX] for trial in trials] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    ('config', 'dimension'),
    [
        (robodojo_cfg.generalization, 'generalization'),
        (robodojo_cfg.memory, 'memory'),
        (robodojo_cfg.precision, 'precision'),
        (robodojo_cfg.long_horizon, 'long-horizon'),
        (robodojo_cfg.open, 'open'),
    ],
)
def test_a_dimension_eval_asks_the_env_for_the_tasks_of_its_dimension(
    listing: _Listing, config: cfn.Config, dimension: str
):
    list(config.instantiate().tasks())

    assert listing.asked == [{robodojo_keys.SELECT_DIMENSION: dimension}]


@pytest.mark.parametrize(
    ('config', 'task'), [(robodojo_cfg.stack_bowls, 'stack_bowls'), (robodojo_cfg.stack_blocks, 'stack_blocks')]
)
def test_a_smoke_runs_one_episode_on_the_first_layout_of_each_task_it_names(
    listing: _Listing, config: cfn.Config, task: str
):
    trials = list(config.instantiate().tasks())

    assert listing.asked == [{robodojo_keys.SELECT_TASK: task}]
    assert _layouts(trials) == [('stack_bowls', 0, 0), ('stack_blocks_by_language', 0, 0)]


def test_a_trial_count_runs_that_many_layouts_of_each_task_from_the_first(listing: _Listing):
    trials = list(robodojo_cfg.benchmark.override(trial_count=4).instantiate().tasks())

    assert [layout for _, _, layout in _layouts(trials)] == [0, 1, 2, 3, 0, 1, 2, 3]


@pytest.mark.parametrize(('layout_set', 'layouts'), [(0, [*range(29), 30]), (1, [*range(30)])])
def test_an_eval_leaves_out_the_unstable_layouts_of_its_task_in_its_layout_set(
    monkeypatch: pytest.MonkeyPatch, listing: _Listing, layout_set: int, layouts: list[int]
):
    record = _record('general_pickup', 'Pick up the object.', step_limit=200, eval_nums=30)
    monkeypatch.setattr(listing, 'tasks', lambda selection: [record])

    trials = list(robodojo_cfg.benchmark.override(layout_set=layout_set).instantiate().tasks())

    assert [layout for _, _, layout in _layouts(trials)] == layouts


def test_a_list_of_layout_sets_runs_every_task_on_each_set_one_set_after_another(listing: _Listing):
    trials = list(robodojo_cfg.benchmark.override(layout_set=[2, 0], seed=500, trial_count=1).instantiate().tasks())

    assert listing.asked == [{}]
    assert _layouts(trials) == [
        ('stack_bowls', 2, 0),
        ('stack_blocks_by_language', 2, 0),
        ('stack_bowls', 0, 0),
        ('stack_blocks_by_language', 0, 0),
    ]
    assert _seed_offsets(trials) == [500] * 4
    assert [trial.meta[eval_keys.TRIAL_INDEX] for trial in trials] == [0, 1, 2, 3]


def test_an_eval_with_no_layout_set_is_refused():
    with pytest.raises(ValueError, match='no layout set'):
        robodojo_cfg.benchmark.override(layout_set=[]).instantiate()


def test_the_trials_of_one_task_share_a_token_and_draw_their_own_layouts_and_seeds(listing: _Listing):
    trials = list(robodojo_cfg.benchmark.override(layout_set=2, seed=500, trial_count=2).instantiate().tasks())
    adapter = RobodojoAdapter(CAMERAS)
    scenes = [trial.prepare_args[eval_keys.SCENE] for trial in trials]

    first, second, other, _ = [adapter.reset_token(scene) for scene in scenes]
    assert first == {robodojo_keys.TOKEN_TASK: 'stack_bowls', robodojo_keys.TOKEN_LAYOUT_SET: 2}
    assert first == second != other
    drawn = {ROBODOJO_LAYOUT, eval_keys.SEED}
    assert adapter.reset_token({k: v for k, v in scenes[0].items() if k not in drawn}) == first
    attempts = {robodojo_keys.DRAW_ATTEMPT: 1, robodojo_keys.DRAW_MAX_ATTEMPTS: ROBODOJO_MAX_LAYOUT_ATTEMPTS}
    draws = [adapter.reset_draw(scene) for scene in scenes[:2]]
    assert draws == [
        {robodojo_keys.DRAW_LAYOUT: 0, robodojo_keys.DRAW_SEED: 500, **attempts},
        {robodojo_keys.DRAW_LAYOUT: 1, robodojo_keys.DRAW_SEED: 501, **attempts},
    ]


def _seed_offsets(trials: list) -> list[int]:
    """The seed of each trial less the number of its layout."""
    return [trial.meta[eval_keys.SEED] - trial.meta[ROBODOJO_LAYOUT] for trial in trials]


@pytest.mark.parametrize('seed', [0, 500])
def test_the_seed_of_a_trial_is_the_seed_of_the_run_plus_the_layout_number(listing: _Listing, seed: int):
    trials = list(robodojo_cfg.benchmark.override(seed=seed).instantiate().tasks())

    assert _seed_offsets(trials) == [seed] * len(trials)


def test_a_run_with_no_seed_draws_one_for_all_its_trials(listing: _Listing):
    runs = [_seed_offsets(list(robodojo_cfg.benchmark.instantiate().tasks())) for _ in range(5)]

    assert all(len(set(offsets)) == 1 for offsets in runs)
    assert len({offsets[0] for offsets in runs}) > 1


def test_each_trial_records_its_task_its_layout_its_step_limit_and_the_episodes_of_robodojos_eval(listing: _Listing):
    (first, *_) = robodojo_cfg.benchmark.instantiate().tasks()

    assert first.meta[eval_keys.TASK] == 'stack_bowls'
    assert first.meta[ROBODOJO_LAYOUT_SET] == 0
    assert first.meta[ROBODOJO_LAYOUT] == 0
    assert first.meta[robodojo_keys.STEP_LIMIT] == 800
    assert first.meta[robodojo_keys.EVAL_NUMS] == 3


def test_each_trial_ends_10_s_after_the_step_limit_of_its_task(listing: _Listing):
    trials = list(robodojo_cfg.stack_bowls.instantiate().tasks())

    assert [trial.timeout_sec for trial in trials] == pytest.approx([800 * 0.04 + 10.0, 400 * 0.04 + 10.0])


def test_a_pinned_timeout_is_the_deadline_of_every_trial(listing: _Listing):
    trials = list(robodojo_cfg.stack_bowls.override(timeout=12.0).instantiate().tasks())

    assert [trial.timeout_sec for trial in trials] == [12.0, 12.0]


@pytest.mark.parametrize('arg', ['timeout', 'trial_count'])
@pytest.mark.parametrize('value', [0, -1, float('inf'), float('nan')])
def test_a_timeout_and_a_trial_count_must_be_finite_and_positive(arg: str, value: float):
    with pytest.raises(ValueError, match=f'--eval.{arg} must be finite and positive'):
        robodojo_cfg.benchmark.override(**{arg: value}).instantiate()


def test_a_trial_lists_the_text_of_its_task_record(listing: _Listing):
    trials = list(robodojo_cfg.benchmark.instantiate().tasks())

    assert [trial.instruction for trial in trials] == ['Stack the three bowls together.'] * 3 + [_GENERAL_TEXT] * 2


_LAYOUT_TEXT = 'Stack the red block on the blue block.'
# The privileged fields of each observation of the served env.
_PRIVILEGED = {
    robodojo_keys.OBJECT_POSE: {'.block_0': np.array([0.1, 0.2, 0.8, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)},
    robodojo_keys.CHECKS: {f'.{robodojo_keys.CHECKS_LEFT}': np.int64(2)},
    robodojo_keys.PROCESS_SCORE: np.float32(15.0),
}
_COMMANDED_GRIP = {'.left': np.float32(1.0), '.right': np.float32(0.25)}


class _ServedEnv(EnvProtocol):
    """An env server with one task: its reset draws the text of the layout, and its episode ends at the step limit.
    The first ``unstable`` attempts of each layout end with the fault of an unstable layout. The first reset of the env
    uses ``failed_resets`` attempts before the one that its episode runs."""

    _STEP_LIMIT = 2

    def __init__(self) -> None:
        self.unstable = 0
        self.failed_resets = 0

    def tasks(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        return [_record('stack_blocks_by_language', _GENERAL_TEXT, step_limit=self._STEP_LIMIT, eval_nums=1)]

    @staticmethod
    def _raw_obs() -> dict[str, Any]:
        obs: dict[str, Any] = {}
        for arm in robodojo_keys.ARMS:
            obs.update({
                protocol.arm_channel(protocol.OBS_JOINT_POS, arm): np.zeros(6, dtype=np.float32),
                protocol.arm_channel(protocol.OBS_JOINT_VEL, arm): np.zeros(6, dtype=np.float32),
                protocol.arm_channel(protocol.OBS_EEF_POS, arm): np.zeros(3, dtype=np.float32),
                protocol.arm_channel(protocol.OBS_EEF_QUAT, arm): np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                protocol.arm_channel(protocol.OBS_GRIP, arm): np.float32(0.0),
            })
        for camera in CAMERAS.values():
            obs[camera] = np.zeros((4, 6, 3), dtype=np.uint8)
        return {**obs, **_PRIVILEGED, robodojo_keys.COMMANDED_GRIP: _COMMANDED_GRIP}

    def reset(self, token: Any, draws: dict[int, Any], slots: int | None = None) -> dict[str, Any]:
        self._steps = 0
        self._attempt = next(iter(draws.values()))[robodojo_keys.DRAW_ATTEMPT] + self.failed_resets
        self.failed_resets = 0
        slot = {protocol.FRAME_OBS: self._raw_obs(), protocol.FRAME_GOAL: _LAYOUT_TEXT}
        return {
            protocol.SLOTS: [slot],
            protocol.FRAME_META: {},
            protocol.FRAME_ROBOT_META: {},
            protocol.FRAME_CONTROL_DT: 0.04,
        }

    def step(self, actions: dict[int, dict[str, Any]]) -> dict[str, Any]:
        self._steps += 1
        done = self._steps >= self._STEP_LIMIT
        slot = {
            protocol.FRAME_OBS: self._raw_obs(),
            protocol.FRAME_DONE: done,
            protocol.FRAME_SUCCESS: False,
            robodojo_keys.LAYOUT_ATTEMPTS: self._attempt,
        }
        if done and self._attempt <= self.unstable:
            slot[protocol.FRAME_FAULT] = robodojo_keys.FAULT_UNSTABLE_LAYOUT
        return {protocol.SLOTS: [slot], protocol.FRAME_CONTROL_DT: 0.04}

    def close(self) -> None:
        pass


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> Iterator[_ServedEnv]:
    """The eval's env server: a ``_ServedEnv`` on a local port in place of a RoboDojo process."""
    env = _ServedEnv()
    with serve_env(env) as address:
        monkeypatch.setattr(robodojo_cfg, 'serve_robodojo', lambda: nullcontext(address))
        yield env


@pytest.mark.timeout(60.0)
def test_the_reset_gives_the_text_of_its_layout_and_the_env_ends_the_trial_with_its_verdict(served: _ServedEnv):
    ev = robodojo_cfg.stack_bowls.instantiate()
    (trial,) = ev.tasks()
    assert trial.instruction == _GENERAL_TEXT
    assert ev.instruction is not None and ev.done is not None
    with pimm.World(virtual_time=True) as world:
        instruction = world.pair(ev.instruction)
        done = world.pair(ev.done)
        scheduler = world.start(list(ev.embodiment.control_systems))
        (proxy,) = ev.embodiment.control_systems

        proxy.reset(trial.prepare_args[eval_keys.SCENE])
        assert instruction.value == _LAYOUT_TEXT
        drive_scheduler(scheduler, steps=10)

        assert done.value == {eval_keys.SUCCESS: False, ROBODOJO_LAYOUT_ATTEMPTS: 1}


@pytest.fixture
def no_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    def launch() -> None:
        raise AssertionError('an eval that names an env server launched one of its own')

    monkeypatch.setattr(robodojo_cfg, 'serve_robodojo', launch)


def test_an_eval_with_an_env_server_drives_that_server_and_launches_none(no_launch: None):
    with serve_env(_ServedEnv()) as (host, port):
        trials = robodojo_cfg.stack_blocks.override(env_server=f'{host}:{port}').instantiate().tasks()

    assert _layouts(list(trials)) == [('stack_blocks_by_language', 0, 0)]


@pytest.mark.parametrize('env_server', ['localhost', 'localhost:port', ':8765'])
def test_an_env_server_without_a_host_and_a_port_is_refused(env_server: str):
    with pytest.raises(ValueError, match='--eval.env_server is host:port'):
        robodojo_cfg.benchmark.override(env_server=env_server).instantiate()


class _SharedEnv(_ServedEnv):
    """``_ServedEnv`` with four slots, which keeps the draws and the slot count of each reset."""

    def __init__(self):
        super().__init__()
        self.resets: list[tuple[dict[int, Any], int | None]] = []

    @property
    def num_slots(self) -> int:
        return 4

    def reset(self, token: Any, draws: dict[int, Any], slots: int | None = None) -> dict[str, Any]:
        self.resets.append((draws, slots))
        frame = super().reset(token, draws, slots)
        return {**frame, protocol.SLOTS: frame[protocol.SLOTS] * (slots or self.num_slots)}


@pytest.mark.timeout(60.0)
def test_the_evals_of_a_batch_share_one_reset_of_the_env_server_with_the_draw_of_each(no_launch: None):
    env, seeds = _SharedEnv(), [100, 200]

    with serve_env(env) as (host, port), ThreadPoolExecutor(len(seeds)) as pool:

        def reset_first_trial(seed: int) -> None:
            shared = {'env_server': f'{host}:{port}', 'batch_size': len(seeds)}
            ev = robodojo_cfg.stack_blocks.override(seed=seed, **shared).instantiate()
            (trial,) = ev.tasks()
            (proxy,) = ev.embodiment.control_systems
            proxy.reset(trial.prepare_args[eval_keys.SCENE])

        list(pool.map(reset_first_trial, seeds))

    ((draws, slots),) = env.resets
    assert slots == 2
    assert sorted(draw[robodojo_keys.DRAW_SEED] for draw in draws.values()) == seeds


def test_the_eval_records_the_privileged_signals_that_the_env_sends():
    ev = robodojo_cfg.benchmark.instantiate()
    (proxy,) = ev.embodiment.control_systems

    assert ev.privileged.keys() == _PRIVILEGED.keys()
    assert all(ev.privileged[name] is proxy.privileged[name] for name in _PRIVILEGED)


@pytest.mark.timeout(60.0)
def test_the_privileged_signals_reach_the_eval_from_the_served_env(served: _ServedEnv):
    ev = robodojo_cfg.stack_bowls.instantiate()
    (trial,) = ev.tasks()
    with pimm.World(virtual_time=True) as world:
        privileged = {name: world.pair(emitter) for name, emitter in ev.privileged.items()}
        world.start(list(ev.embodiment.control_systems))
        (proxy,) = ev.embodiment.control_systems

        proxy.reset(trial.prepare_args[eval_keys.SCENE])

        np.testing.assert_allclose(
            privileged[robodojo_keys.OBJECT_POSE].value['.block_0'], _PRIVILEGED[robodojo_keys.OBJECT_POSE]['.block_0']
        )
        assert privileged[robodojo_keys.CHECKS].value == {f'.{robodojo_keys.CHECKS_LEFT}': 2}
        assert privileged[robodojo_keys.PROCESS_SCORE].value == 15.0


@pytest.mark.timeout(60.0)
def test_the_policy_gets_the_gripper_command_that_robodojo_applied_to_each_arm(served: _ServedEnv):
    ev = robodojo_cfg.stack_bowls.instantiate()
    (trial,) = ev.tasks()
    observation = ev.embodiment.observations[robodojo_keys.COMMANDED_GRIP]
    with pimm.World(virtual_time=True) as world:
        commanded_grip = world.pair(observation.source)
        world.start(list(ev.embodiment.control_systems))
        (proxy,) = ev.embodiment.control_systems

        proxy.reset(trial.prepare_args[eval_keys.SCENE])

        assert commanded_grip.value == _COMMANDED_GRIP
    assert set(observation.suffixes) == _COMMANDED_GRIP.keys()


def test_an_episode_records_the_names_that_a_scorer_reads():
    signals = {ROBODOJO_PROCESS_SCORE_SIGNAL, ROBODOJO_CHECKS_SIGNAL, ROBODOJO_OBJECT_POSE_SIGNAL}

    privileged = robodojo_cfg.benchmark.instantiate().privileged

    assert privileged.keys() == signals
    assert robodojo_keys.COMMANDED_GRIP == ROBODOJO_COMMANDED_GRIP_SIGNAL
    assert robodojo_keys.FAULT_UNSTABLE_LAYOUT == ROBODOJO_UNSTABLE_LAYOUT_FAULT


def test_the_embodiment_drives_both_arms_with_a_grip_each_and_reads_the_three_cameras():
    embodiment = robodojo_cfg.benchmark.instantiate().embodiment

    assert set(embodiment.commands) == {
        *(keys.arm_channel(keys.ROBOT_COMMAND, arm) for arm in robodojo_keys.ARMS),
        *(keys.arm_channel(keys.TARGET_GRIP, arm) for arm in robodojo_keys.ARMS),
    }
    assert set(CAMERAS) <= set(embodiment.observations)
    assert embodiment.simulated


def test_the_embodiment_carries_the_x5_model_and_states_each_pose_signal_at_the_gripper():
    static_meta = robodojo_cfg.benchmark.instantiate().embodiment.static_meta

    assert static_meta[roboarm_keys.URDF] == bundled_arx_x5_model()[roboarm_keys.URDF]
    frames = ee_frames(static_meta)
    pose_signals = {
        *(f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}' for arm in robodojo_keys.ARMS),
        *(f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.POSE_SUFFIX}' for arm in robodojo_keys.ARMS),
    }
    assert set(static_meta[eval_keys.POSE_SIGNALS]) == pose_signals
    assert frames == dict.fromkeys(pose_signals, EEFrame(site=GRIPPER_SITE))


def test_robodojo_scores_the_first_layouts_of_a_task_with_no_unstable_fault():
    episodes = [
        EpisodeResult(4, unstable=False),
        EpisodeResult(0, unstable=True),
        EpisodeResult(1, unstable=False),
        EpisodeResult(2, unstable=True),
        EpisodeResult(3, unstable=False),
    ]

    assert [episode.layout for episode in scored(episodes, 2)] == [1, 3]


@pytest.mark.timeout(60.0)
def test_a_recorded_episode_gives_the_verdict_the_score_and_the_actions_of_robodojos_eval(
    served: _ServedEnv, tmp_path: Path
):
    with pos3.mirror():
        main(policy=DemoPolicy(), evals=[robodojo_cfg.stack_bowls.instantiate()], output_dir=str(tmp_path))

    (episode,) = read_positronic(tmp_path)
    assert (episode.layout, episode.unstable, episode.success) == (0, False, False)
    assert episode.actions == _ServedEnv._STEP_LIMIT
    # A failed episode scores its process score / 100.
    assert episode.score == pytest.approx(0.15)
    np.testing.assert_allclose(episode.object_pose['.block_0'], _PRIVILEGED[robodojo_keys.OBJECT_POSE]['.block_0'])


@pytest.mark.timeout(60.0)
def test_a_layout_that_needed_a_second_attempt_is_unstable_for_the_parity_check(served: _ServedEnv, tmp_path: Path):
    served.unstable = 1
    with pos3.mirror():
        main(policy=DemoPolicy(), evals=[robodojo_cfg.stack_bowls.instantiate()], output_dir=str(tmp_path))

    (episode,) = read_positronic(tmp_path)
    assert (episode.layout, episode.unstable) == (0, True)


@pytest.mark.timeout(60.0)
def test_the_policy_gets_the_text_of_its_layout_and_never_the_general_text_of_the_task(
    served: _ServedEnv, tmp_path: Path
):
    with pos3.mirror():
        main(policy=DemoPolicy(), evals=[robodojo_cfg.stack_bowls.instantiate()], output_dir=str(tmp_path))

    (episode,) = LocalDataset(tmp_path)
    assert {text for text, _ in episode.signals[eval_keys.INSTRUCTION]} == {_LAYOUT_TEXT}


_UNSTABLE = robodojo_keys.FAULT_UNSTABLE_LAYOUT


@pytest.mark.timeout(60.0)
@pytest.mark.parametrize(
    ('unstable', 'episodes'),
    [(0, [(1, None)]), (1, [(1, _UNSTABLE), (2, None)]), (9, [(1, _UNSTABLE), (2, _UNSTABLE), (3, _UNSTABLE)])],
)
def test_an_eval_runs_a_layout_again_while_its_episode_ends_unstable_up_to_3_attempts(
    served: _ServedEnv, tmp_path: Path, unstable: int, episodes: list[tuple[int, str | None]]
):
    served.unstable = unstable
    ev = robodojo_cfg.stack_bowls.override(trial_count=2, seed=500).instantiate()
    with pos3.mirror():
        main(policy=DemoPolicy(), evals=[ev], output_dir=str(tmp_path))

    statics = [episode.static for episode in LocalDataset(tmp_path)]
    assert [
        (s[ROBODOJO_LAYOUT], s[eval_keys.SEED], s[eval_keys.TRIAL_INDEX], s[ROBODOJO_LAYOUT_ATTEMPTS]) for s in statics
    ] == [(layout, 500 + layout, layout, attempts) for layout in (0, 1) for attempts, _ in episodes]
    assert [s.get(eval_keys.FAULT) for s in statics] == [fault for _, fault in episodes] * 2


@pytest.mark.timeout(60.0)
def test_the_resets_of_an_unstable_episode_leave_fewer_attempts_for_its_layout(served: _ServedEnv, tmp_path: Path):
    served.unstable, served.failed_resets = 9, 1
    with pos3.mirror():
        main(policy=DemoPolicy(), evals=[robodojo_cfg.stack_bowls.instantiate()], output_dir=str(tmp_path))

    statics = [episode.static for episode in LocalDataset(tmp_path)]
    assert [s[ROBODOJO_LAYOUT_ATTEMPTS] for s in statics] == [2, 3]
    assert [s[eval_keys.FAULT] for s in statics] == [_UNSTABLE] * 2


@pytest.mark.timeout(60.0)
def test_a_driver_that_lists_the_trials_first_gets_each_one_once_after_an_unstable_episode(listing: _Listing):
    ev = robodojo_cfg.benchmark.instantiate()
    (proxy,) = ev.embodiment.control_systems
    once = _layouts(list(ev.tasks()))
    proxy.adapter.terminal({
        protocol.FRAME_DONE: True,
        protocol.FRAME_SUCCESS: False,
        protocol.FRAME_FAULT: robodojo_keys.FAULT_UNSTABLE_LAYOUT,
        robodojo_keys.LAYOUT_ATTEMPTS: 1,
    })

    assert _layouts(list(ev.tasks())) == once


@pytest.mark.timeout(60.0)
def test_the_demo_policy_sends_zero_joints_and_a_closed_gripper_to_each_arm(served: _ServedEnv, tmp_path: Path):
    with pos3.mirror():
        main(policy=DemoPolicy(), evals=[robodojo_cfg.stack_bowls.instantiate()], output_dir=str(tmp_path))

    signals = LocalDataset(tmp_path)[0].signals
    for arm in robodojo_keys.ARMS:
        joints = signals[f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.JOINT_TARGETS_SUFFIX}']
        grips = signals[keys.arm_channel(keys.TARGET_GRIP, arm)]
        assert all(np.array_equal(value, np.zeros(6)) for value, _ in joints)
        assert [value for value, _ in grips] == [1.0] * len(grips)


def test_the_native_record_gives_each_episode_and_the_eval_result_gives_its_score(tmp_path: Path):
    record, result = tmp_path / 'native.jsonl', tmp_path / '_result.json'
    lines = [
        {parity_record.LAYOUT: 0, parity_record.UNSTABLE: True},
        {
            parity_record.LAYOUT: 1,
            parity_record.UNSTABLE: False,
            parity_record.ACTIONS: 200,
            parity_record.SUCCESS: False,
            parity_record.OBJECT_POSE: {'.cube0': [0.1, 0.2, 0.8, 1.0, 0.0, 0.0, 0.0]},
        },
    ]
    record.write_text(''.join(json.dumps(line) + '\n' for line in lines))
    # RoboDojo's result file: its details by episode index, with the layout and the score of each episode.
    result.write_text(json.dumps({'details': {'0': {'layout_id': 1, 'success': False, 'score': 0.15}}}))

    unstable, episode = read_native(record, result)

    assert (unstable.layout, unstable.unstable) == (0, True)
    assert (episode.layout, episode.unstable, episode.success, episode.actions) == (1, False, False, 200)
    assert episode.score == 0.15


def _episode(layout: int, *, success: bool = False, actions: int = 200, score: float = 0.0, z: float = 0.8):
    pose = np.array([0.1, 0.2, z, 1.0, 0.0, 0.0, 0.0])
    return EpisodeResult(layout, False, success, actions, score, {'.cube0': pose})


@pytest.mark.parametrize(
    ('ours', 'difference'),
    [
        (_episode(1, success=True, score=1.0), 'success'),
        (_episode(1, actions=150), 'actions'),
        (_episode(1, score=0.15), 'score'),
        (_episode(1, z=0.9), 'from its native pose'),
        (EpisodeResult(1, unstable=True), 'unstable'),
    ],
)
def test_the_parity_check_reports_each_difference_of_an_episode(ours: EpisodeResult, difference: str):
    native = [EpisodeResult(0, unstable=True), _episode(1)]

    assert list(compare(native, native, 1, 0.01, 0.05)) == []
    (line, *_) = compare(native, [EpisodeResult(0, unstable=True), ours], 1, 0.01, 0.05)
    assert difference in line


def test_the_parity_check_accepts_a_sweep_that_leaves_an_unstable_layout_out():
    native = [EpisodeResult(0, unstable=True), _episode(1)]

    assert list(compare(native, [_episode(1)], 1, 0.01, 0.05)) == []
    assert list(compare(native, [EpisodeResult(0, unstable=True)], 1, 0.01, 0.05)) != []


class _Spawned(Exception):
    """The command that a parity side gives to ``subprocess.run``, which the test stops there."""

    def __init__(self, command: list[str], kwargs: dict[str, Any]):
        super().__init__(command)
        self.command, self.kwargs = command, kwargs


def _stop_at(monkeypatch: pytest.MonkeyPatch, call: int) -> None:
    """Make the ``call``-th ``subprocess.run`` raise ``_Spawned`` with its command, and the ones before it pass."""
    calls = iter(range(call))

    def run(command: list[str], **kwargs: Any):
        if next(calls) == call - 1:
            raise _Spawned(command, kwargs)

    monkeypatch.setattr(subprocess, 'run', run)


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_the_positronic_side_names_an_importable_policy_when_the_check_runs_as_a_script(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _stop_at(monkeypatch, 1)
    # ``python -m`` runs the module under another name than its import name.
    run_positronic = runpy.run_module(parity.__name__, run_name='__as_a_script__')['run_positronic']

    with pytest.raises(_Spawned) as spawned:
        run_positronic('stack_bowls', 0, 1, tmp_path)

    (policy,) = [arg.removeprefix('--policy=@') for arg in spawned.value.command if arg.startswith('--policy=@')]
    module, name = policy.rsplit('.', 1)
    assert getattr(importlib.import_module(module), name) is parity.demo_policy


def test_the_native_side_gives_the_eval_an_absolute_record_path_for_a_relative_work_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(launcher, 'ensure_robodojo', lambda: Path('python'))
    monkeypatch.setattr(launcher, 'ROBODOJO_SRC', tmp_path / 'robodojo')
    monkeypatch.setattr(parity, '_policy_server', lambda *_: nullcontext(('localhost', 1)))
    # The first call fetches XPolicyLab; the second runs the eval in the RoboDojo checkout.
    _stop_at(monkeypatch, 2)

    with pytest.raises(_Spawned) as spawned:
        parity.run_native('stack_bowls', 0, 1, Path('work'))

    assert spawned.value.kwargs['env'][parity_record.RECORD_ENV] == str(tmp_path / 'work' / 'native.jsonl')
