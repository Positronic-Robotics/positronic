"""Which trials a RoboDojo eval runs: the adapter maps the env's records, and the config sweeps the layouts of each.

The env server's task listing is a stand-in, since a real listing needs RoboDojo's checkout; ``e2e.py`` lists the
real benchmark.
"""

from collections.abc import Iterator
from contextlib import nullcontext
from typing import Any

import configuronic as cfn
import numpy as np
import pytest
from eval_vocabulary.episode import (
    ROBODOJO_CHECKS_SIGNAL,
    ROBODOJO_COMMANDED_GRIP_SIGNAL,
    ROBODOJO_OBJECT_POSE_SIGNAL,
    ROBODOJO_PROCESS_SCORE_SIGNAL,
    ROBODOJO_UNSTABLE_LAYOUT_FAULT,
)

import pimm
from positronic import keys
from positronic.cfg.eval.sim import robodojo as robodojo_cfg
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, bundled_arx_x5_model
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.proxy import RemoteEnvControlSystem
from positronic.simulator.env_server.server import EnvProtocol
from positronic.simulator.env_server.tests.conftest import serve_env
from positronic.simulator.robodojo import keys as robodojo_keys
from positronic.simulator.robodojo.adapter import CAMERAS, RobodojoAdapter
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


class _Listing:
    """The env server's task listing: two tasks of different step limits and episode counts for every spec."""

    def __init__(self) -> None:
        self.asked: list[dict[str, Any]] = []

    def tasks(self, selection: dict[str, Any]) -> list[dict[str, Any]]:
        self.asked.append(selection)
        return [
            _record('stack_bowls', 'Stack the three bowls together.', step_limit=800, eval_nums=3),
            _record('stack_blocks_by_language', '', step_limit=400, eval_nums=2),
        ]


@pytest.fixture
def listing(monkeypatch: pytest.MonkeyPatch) -> _Listing:
    """The listing that the proxy reads through the real adapter."""
    fake = _Listing()
    monkeypatch.setattr(RemoteEnvControlSystem, '_connect', lambda self: fake)
    return fake


def _layouts(trials: list) -> list[tuple[str, int, int]]:
    scenes = [trial.prepare_args[eval_keys.SCENE] for trial in trials]
    return [(s[eval_keys.TASK], s[robodojo_keys.LAYOUT_SET], s[robodojo_keys.LAYOUT]) for s in scenes]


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


def test_the_trials_of_one_task_share_a_token_and_draw_their_own_layouts(listing: _Listing):
    trials = list(robodojo_cfg.benchmark.override(layout_set=2, trial_count=2).instantiate().tasks())
    adapter = RobodojoAdapter(CAMERAS)
    scenes = [trial.prepare_args[eval_keys.SCENE] for trial in trials]

    first, second, other, _ = [adapter.reset_token(scene) for scene in scenes]
    assert first == {robodojo_keys.TOKEN_TASK: 'stack_bowls', robodojo_keys.TOKEN_LAYOUT_SET: 2}
    assert first == second != other
    assert adapter.reset_token({k: v for k, v in scenes[0].items() if k != robodojo_keys.LAYOUT}) == first
    draws = [adapter.reset_draw(scene) for scene in scenes[:2]]
    assert draws == [{robodojo_keys.DRAW_LAYOUT: 0}, {robodojo_keys.DRAW_LAYOUT: 1}]


def test_each_trial_records_its_task_its_layout_and_its_step_limit(listing: _Listing):
    (first, *_) = robodojo_cfg.benchmark.instantiate().tasks()

    assert first.meta[eval_keys.TASK] == 'stack_bowls'
    assert first.meta[robodojo_keys.LAYOUT_SET] == 0
    assert first.meta[robodojo_keys.LAYOUT] == 0
    assert first.meta[robodojo_keys.STEP_LIMIT] == 800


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


def test_a_trial_lists_the_first_text_of_its_task(listing: _Listing):
    trials = list(robodojo_cfg.benchmark.instantiate().tasks())

    assert [trial.instruction for trial in trials] == ['Stack the three bowls together.'] * 3 + [''] * 2


_LAYOUT_TEXT = 'Stack the red block on the blue block.'
# The privileged fields of each observation of the served env.
_PRIVILEGED = {
    robodojo_keys.OBJECT_POSE: {'.block_0': np.array([0.1, 0.2, 0.8, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)},
    robodojo_keys.CHECKS: {f'.{robodojo_keys.CHECKS_LEFT}': np.int64(2)},
    robodojo_keys.PROCESS_SCORE: np.float32(15.0),
    robodojo_keys.COMMANDED_GRIP: {'.left': np.float32(1.0), '.right': np.float32(0.25)},
}


class _ServedEnv(EnvProtocol):
    """An env server with one task: its reset draws the text of the layout, and its episode ends at the step limit."""

    _STEP_LIMIT = 2

    def tasks(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        return [_record('stack_blocks_by_language', '', step_limit=self._STEP_LIMIT, eval_nums=1)]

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
        return {**obs, **_PRIVILEGED}

    def reset(self, token: Any, draws: dict[int, Any], slots: int | None = None) -> dict[str, Any]:
        self._steps = 0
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
        slot = {protocol.FRAME_OBS: self._raw_obs(), protocol.FRAME_DONE: done, protocol.FRAME_SUCCESS: False}
        return {protocol.SLOTS: [slot], protocol.FRAME_CONTROL_DT: 0.04}

    def close(self) -> None:
        pass


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The eval's env server: a ``_ServedEnv`` on a local port in place of a RoboDojo process."""
    with serve_env(_ServedEnv()) as address:
        monkeypatch.setattr(robodojo_cfg, 'serve_robodojo', lambda: nullcontext(address))
        yield


@pytest.mark.timeout(60.0)
def test_the_reset_gives_the_text_of_its_layout_and_the_env_ends_the_trial_with_its_verdict(served: None):
    ev = robodojo_cfg.stack_bowls.instantiate()
    (trial,) = ev.tasks()
    assert trial.instruction == ''
    assert ev.instruction is not None and ev.done is not None
    with pimm.World(virtual_time=True) as world:
        instruction = world.pair(ev.instruction)
        done = world.pair(ev.done)
        scheduler = world.start(list(ev.embodiment.control_systems))
        (proxy,) = ev.embodiment.control_systems

        proxy.reset(trial.prepare_args[eval_keys.SCENE])
        assert instruction.value == _LAYOUT_TEXT
        drive_scheduler(scheduler, steps=10)

        assert done.value == {eval_keys.SUCCESS: False}


def test_the_eval_records_the_privileged_signals_that_the_env_sends():
    ev = robodojo_cfg.benchmark.instantiate()
    (proxy,) = ev.embodiment.control_systems

    assert ev.privileged.keys() == _PRIVILEGED.keys()
    assert all(ev.privileged[name] is proxy.privileged[name] for name in _PRIVILEGED)


@pytest.mark.timeout(60.0)
def test_the_privileged_signals_reach_the_eval_from_the_served_env(served: None):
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
        assert privileged[robodojo_keys.COMMANDED_GRIP].value == {'.left': 1.0, '.right': 0.25}


def test_an_episode_records_the_names_that_a_scorer_reads():
    signals = {ROBODOJO_PROCESS_SCORE_SIGNAL, ROBODOJO_CHECKS_SIGNAL, ROBODOJO_OBJECT_POSE_SIGNAL}

    privileged = robodojo_cfg.benchmark.instantiate().privileged

    assert privileged.keys() == signals | {ROBODOJO_COMMANDED_GRIP_SIGNAL}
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
