"""Which trials a RoboDojo eval runs: the adapter maps the env's records, and the config sweeps the layouts of each.

The env server's task listing is a stand-in, since a real listing needs RoboDojo's checkout; ``e2e.py`` lists the
real benchmark.
"""

from typing import Any

import pytest

from positronic import keys
from positronic.cfg.eval.sim import robodojo as robodojo_cfg
from positronic.drivers.roboarm.ik import ee_frames
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.proxy import RemoteEnvControlSystem
from positronic.simulator.robodojo import keys as robodojo_keys
from positronic.simulator.robodojo.adapter import CAMERAS, RobodojoAdapter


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


def _record(name: str, instruction: str, *, step_limit: int, eval_nums: int) -> dict[str, Any]:
    return {
        robodojo_keys.RECORD_NAME: name,
        protocol.TASK_INSTRUCTION: instruction,
        robodojo_keys.RECORD_STEP_LIMIT: step_limit,
        robodojo_keys.RECORD_EVAL_NUMS: eval_nums,
        robodojo_keys.RECORD_DIMENSION: 'generalization',
        robodojo_keys.RECORD_CONTROL_DT: 0.04,
    }


@pytest.fixture
def listing(monkeypatch) -> _Listing:
    """The listing that the proxy reads through the real adapter."""
    fake = _Listing()
    monkeypatch.setattr(RemoteEnvControlSystem, '_connect', lambda self: fake)
    return fake


def _layouts(trials: list) -> list[tuple[str, int, int]]:
    scenes = [trial.prepare_args[eval_keys.SCENE] for trial in trials]
    return [(s[eval_keys.TASK], s[robodojo_keys.LAYOUT_SET], s[robodojo_keys.LAYOUT]) for s in scenes]


def test_the_benchmark_runs_the_episodes_of_robodojos_own_eval_on_layout_set_0(listing):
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
def test_a_dimension_eval_asks_the_env_for_the_tasks_of_its_dimension(listing, config, dimension):
    list(config.instantiate().tasks())

    assert listing.asked == [{robodojo_keys.SELECT_DIMENSION: dimension}]


@pytest.mark.parametrize(
    ('config', 'task'), [(robodojo_cfg.stack_bowls, 'stack_bowls'), (robodojo_cfg.stack_blocks, 'stack_blocks')]
)
def test_a_smoke_runs_one_episode_on_the_first_layout_of_each_task_it_names(listing, config, task):
    trials = list(config.instantiate().tasks())

    assert listing.asked == [{robodojo_keys.SELECT_TASK: task}]
    assert _layouts(trials) == [('stack_bowls', 0, 0), ('stack_blocks_by_language', 0, 0)]


def test_a_trial_count_runs_that_many_layouts_of_each_task_from_the_first(listing):
    trials = list(robodojo_cfg.benchmark.override(trial_count=4).instantiate().tasks())

    assert [layout for _, _, layout in _layouts(trials)] == [0, 1, 2, 3, 0, 1, 2, 3]


def test_the_reset_token_names_the_layout_set_and_the_layout_of_each_trial(listing):
    trials = list(robodojo_cfg.stack_bowls.override(layout_set=2).instantiate().tasks())
    adapter = RobodojoAdapter(CAMERAS)

    tokens = [adapter.reset_token(trial.prepare_args[eval_keys.SCENE]) for trial in trials]

    assert tokens[0] == {
        robodojo_keys.TOKEN_TASK: 'stack_bowls',
        robodojo_keys.TOKEN_LAYOUT_SET: 2,
        robodojo_keys.TOKEN_LAYOUT: 0,
    }


def test_each_trial_records_its_task_its_layout_and_its_step_limit(listing):
    (first, *_) = robodojo_cfg.benchmark.instantiate().tasks()

    assert first.meta[eval_keys.TASK] == 'stack_bowls'
    assert first.meta[robodojo_keys.LAYOUT_SET] == 0
    assert first.meta[robodojo_keys.LAYOUT] == 0
    assert first.meta[robodojo_keys.STEP_LIMIT] == 800


def test_each_trial_ends_10_s_after_the_step_limit_of_its_task(listing):
    trials = list(robodojo_cfg.stack_bowls.instantiate().tasks())

    assert [trial.timeout_sec for trial in trials] == pytest.approx([800 * 0.04 + 10.0, 400 * 0.04 + 10.0])


def test_a_pinned_timeout_is_the_deadline_of_every_trial(listing):
    trials = list(robodojo_cfg.stack_bowls.override(timeout=12.0).instantiate().tasks())

    assert [trial.timeout_sec for trial in trials] == [12.0, 12.0]


@pytest.mark.parametrize('arg', ['timeout', 'trial_count'])
@pytest.mark.parametrize('value', [0, -1, float('inf'), float('nan')])
def test_a_timeout_and_a_trial_count_must_be_finite_and_positive(arg, value):
    with pytest.raises(ValueError, match=f'--eval.{arg} must be finite and positive'):
        robodojo_cfg.benchmark.override(**{arg: value}).instantiate()


def test_a_trial_lists_the_first_text_of_its_task_and_the_reset_gives_the_text_of_its_layout(listing):
    ev = robodojo_cfg.benchmark.instantiate()
    (proxy,) = ev.embodiment.control_systems

    trials = list(ev.tasks())

    assert [trial.instruction for trial in trials] == ['Stack the three bowls together.'] * 3 + [''] * 2
    assert ev.instruction is proxy.instruction


def test_the_eval_ends_a_trial_at_the_verdict_of_the_env():
    ev = robodojo_cfg.benchmark.instantiate()
    (proxy,) = ev.embodiment.control_systems

    assert ev.done is proxy.done


def test_the_embodiment_drives_both_arms_with_a_grip_each_and_reads_the_three_cameras():
    embodiment = robodojo_cfg.benchmark.instantiate().embodiment

    assert set(embodiment.commands) == {
        *(keys.arm_channel(keys.ROBOT_COMMAND, arm) for arm in robodojo_keys.ARMS),
        *(keys.arm_channel(keys.TARGET_GRIP, arm) for arm in robodojo_keys.ARMS),
    }
    assert set(CAMERAS) <= set(embodiment.observations)
    assert embodiment.simulated


def test_the_embodiment_states_no_pose_frame_so_it_runs_only_joint_policies():
    static_meta = robodojo_cfg.benchmark.instantiate().embodiment.static_meta

    assert static_meta[eval_keys.POSE_SIGNALS] == []
    assert ee_frames(static_meta) == {}
