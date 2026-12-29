"""Which tasks an ABC eval runs, and how each arm's signals map onto the canonical contract."""

import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
import pytest
from eval_vocabulary.episode import ABC_REWARD_SIGNAL
from positronic_evals.evals import ABC_CONFIG, PUBLIC_EVALS, EvalRef, public_eval

import pimm
from positronic import geom, keys
from positronic.cfg.eval.sim import amazon_abc as abc_cfg
from positronic.dataset.serializers import expand_suffixed
from positronic.drivers.roboarm import command as roboarm_command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.models import GRIPPER_SITE, YAM_GRASP_SITE_FRAME
from positronic.eval import keys as eval_keys
from positronic.simulator.amazon_abc import keys as abc_keys
from positronic.simulator.amazon_abc import mapping
from positronic.simulator.amazon_abc.adapter import CAMERAS, AbcAdapter
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.proxy import EnvTask, RemoteEnvControlSystem


@pytest.fixture
def asked(monkeypatch) -> list[Any]:
    """The specs the eval sends the proxy."""
    specs: list[Any] = []

    def tasks(self, spec: dict[str, Any]) -> list[EnvTask]:
        specs.append(spec)
        return [
            EnvTask('put the plastic bottles in the bin', {eval_keys.TASK: 'put_plastic_bottles_in_bin'}),
            EnvTask('turn the mug right side up', {eval_keys.TASK: 'turn_mug_right_side_up'}),
        ]

    monkeypatch.setattr(RemoteEnvControlSystem, 'tasks', tasks)
    return specs


def test_the_adapter_names_a_task_the_way_the_reset_token_does():
    adapter = AbcAdapter(CAMERAS)

    params = adapter.task_params([{mapping.TASK_NAME: 'put_plastic_bottles_in_bin'}])

    assert params == [{eval_keys.TASK: 'put_plastic_bottles_in_bin'}]
    trial = {
        **params[0],
        abc_keys.CAMERA_HEIGHT: 168,
        abc_keys.CAMERA_WIDTH: 224,
        abc_keys.CAMERA_VIEW: mapping.CameraView.D405.value,
        abc_keys.EPISODE_STEPS: 50,
        eval_keys.SEED: 7,
    }
    assert adapter.reset_token(trial) == {
        mapping.TOKEN_TASK: 'put_plastic_bottles_in_bin',
        mapping.TOKEN_CAMERA_HEIGHT: 168,
        mapping.TOKEN_CAMERA_WIDTH: 224,
        mapping.TOKEN_CAMERA_VIEW: mapping.CameraView.D405.value,
        mapping.TOKEN_EPISODE_STEPS: 50,
    }
    assert adapter.reset_draw(trial) == {mapping.DRAW_SEED: 7}


def test_the_trials_of_one_task_share_a_token_and_draw_their_own_seeds(asked: list[Any]):
    trials = abc_cfg.put_bottles.override(trial_count=2, seed=3).instantiate().tasks()
    adapter = AbcAdapter(CAMERAS)
    scenes = [trial.prepare_args[eval_keys.SCENE] for trial in trials]

    first, second, other, _ = [adapter.reset_token(scene) for scene in scenes]
    assert first == second != other
    assert adapter.reset_token({k: v for k, v in scenes[0].items() if k != eval_keys.SEED}) == first
    assert [adapter.reset_draw(scene) for scene in scenes[:2]] == [{mapping.DRAW_SEED: 3}, {mapping.DRAW_SEED: 4}]


def test_the_env_answers_which_tasks_the_sweep_runs(asked):
    ev = abc_cfg.put_bottles.override(trial_count=2, seed=3).instantiate()
    assert asked == []

    trials = ev.tasks()

    assert asked == [{mapping.SELECT_TASKS: 'put_plastic_bottles_in_bin'}]
    assert len(trials) == 4  # two tasks the stub answers with, two trials each
    scene = trials[0].prepare_args[eval_keys.SCENE]
    assert scene[eval_keys.TASK] == 'put_plastic_bottles_in_bin'
    assert (scene[abc_keys.CAMERA_HEIGHT], scene[abc_keys.CAMERA_WIDTH]) == (260, 416)
    assert scene[abc_keys.CAMERA_VIEW] == mapping.CameraView.ZED_X.value
    assert [t.meta[eval_keys.SEED] for t in trials] == [3, 4, 3, 4]
    assert [t.instruction for t in trials] == ['put the plastic bottles in the bin'] * 2 + [
        'turn the mug right side up'
    ] * 2


def test_the_default_timeout_runs_a_trial_for_the_steps_of_abcs_own_eval(asked):
    (trial, *_) = abc_cfg.put_bottles.instantiate().tasks()

    # 236 chunks of 15 actions, as ABC's sim eval runs; a maintenance task succeeds only when ABC truncates there.
    assert trial.prepare_args[eval_keys.SCENE][abc_keys.EPISODE_STEPS] == 3540


def test_a_longer_timeout_runs_a_trial_for_more_steps_that_end_before_it(asked):
    (trial, *_) = abc_cfg.put_bottles.override(timeout=480).instantiate().tasks()

    steps = trial.prepare_args[eval_keys.SCENE][abc_keys.EPISODE_STEPS]
    assert steps == 14116
    assert (steps + 1) * mapping.ABC_CONTROL_DT <= 480 < (steps + 2) * mapping.ABC_CONTROL_DT


@pytest.mark.parametrize('periods', [121, 237])
def test_a_timeout_of_whole_periods_whose_quotient_falls_below_the_whole_ends_one_action_before_it(periods):
    # periods * ABC_CONTROL_DT / ABC_CONTROL_DT is just below periods in floating point for these counts.
    assert mapping.episode_steps(periods * mapping.ABC_CONTROL_DT) == periods - 1


def test_no_timeout_runs_a_trial_for_the_steps_of_abcs_own_eval_with_no_deadline(asked):
    (trial, *_) = abc_cfg.put_bottles.override(timeout=None).instantiate().tasks()

    assert trial.prepare_args[eval_keys.SCENE][abc_keys.EPISODE_STEPS] == mapping.ABC_EVAL_STEPS
    assert trial.timeout_sec is None


@pytest.mark.parametrize('timeout', [0, -1, float('inf'), float('nan')])
def test_the_config_refuses_a_timeout_that_is_not_finite_and_positive(timeout):
    with pytest.raises(ValueError, match='--eval.timeout must be finite and positive'):
        abc_cfg.put_bottles.override(timeout=timeout).instantiate()


def test_the_config_refuses_a_timeout_with_no_action_before_it():
    with pytest.raises(ValueError, match='leaves no ABC action'):
        abc_cfg.put_bottles.override(timeout=0.05).instantiate()


def test_the_config_refuses_an_unknown_camera_view():
    with pytest.raises(ValueError, match='is not a valid CameraView'):
        abc_cfg.put_bottles.override(camera_view='brunello').instantiate()


def test_an_unbound_task_lets_the_env_offer_its_whole_catalogue(asked):
    abc_cfg.all_tasks.instantiate().tasks()

    assert asked == [{}]


def _frame(**overrides: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {mapping.OBS_SIM_STATE: np.zeros(4), mapping.OBS_TASK_EVAL: {}}
    for index, arm in enumerate(mapping.ARMS):
        raw.update({
            protocol.arm_channel(protocol.OBS_JOINT_POS, arm): np.full(mapping.ARM_JOINTS, float(index)),
            protocol.arm_channel(protocol.OBS_JOINT_VEL, arm): np.zeros(mapping.ARM_JOINTS),
            protocol.arm_channel(protocol.OBS_EEF_POS, arm): np.array([0.1, 0.2 * index, 0.3]),
            protocol.arm_channel(protocol.OBS_EEF_QUAT, arm): np.array([1.0, 0.0, 0.0, 0.0]),
            protocol.arm_channel(protocol.OBS_GRIP, arm): np.float32(0.25 * index),
        })
    for camera in CAMERAS.values():
        raw[camera] = np.zeros((3, 4, 6), dtype=np.uint8)
    return {**raw, **overrides}


def test_every_arm_reports_its_own_state_and_grip():
    obs = AbcAdapter(CAMERAS).observations(_frame())

    assert set(obs) == {
        *(keys.arm_channel(keys.ROBOT_STATE, arm) for arm in mapping.ARMS),
        *(keys.arm_channel(keys.GRIP, arm) for arm in mapping.ARMS),
        *CAMERAS,
    }
    right = obs[keys.arm_channel(keys.ROBOT_STATE, 'right')]
    assert np.array_equal(right.q, np.ones(mapping.ARM_JOINTS, dtype=np.float32))
    grasp_site = geom.Transform3D(np.array([0.1, 0.2, 0.3]), geom.Rotation.identity)
    assert right.ee_pose.translation == pytest.approx((grasp_site * YAM_GRASP_SITE_FRAME.inv).translation)
    assert obs[keys.arm_channel(keys.GRIP, 'right')] == pytest.approx(0.25)


def test_a_camera_arrives_as_height_width_channels():
    obs = AbcAdapter(CAMERAS).observations(_frame())

    assert obs[keys.WRIST_LEFT_IMAGE].array.shape == (4, 6, 3)


def test_the_privileged_channel_carries_the_physics_state_and_the_task_metrics():
    metrics = {'.reward': np.float64(0.5), '.num_bottles_in_bin': np.int64(1)}

    privileged = AbcAdapter(CAMERAS).privileged(_frame(**{mapping.OBS_TASK_EVAL: metrics}))

    assert set(privileged) == {mapping.OBS_SIM_STATE, mapping.OBS_TASK_EVAL}
    assert privileged[mapping.OBS_TASK_EVAL] == metrics


def test_the_eval_records_abcs_reward_under_the_signal_that_the_abc_labeler_reads():
    ev = abc_cfg.put_bottles.instantiate()
    metrics = protocol.numeric_signals({'reward': 0.5, 'num_bottles_in_bin': 1})

    recorded = {signal for name in ev.privileged for signal, _ in expand_suffixed(name, metrics)}

    assert ABC_REWARD_SIGNAL in recorded


PUBLIC_ABC_EVALS = [name for name in PUBLIC_EVALS if public_eval(name).config == ABC_CONFIG]


@pytest.fixture
def listed_as_named(monkeypatch):
    """ABC lists each task that a spec names, with no ABC process."""

    def tasks(self, spec: dict[str, Any]) -> list[EnvTask]:
        return [EnvTask(task, {eval_keys.TASK: task}) for task in spec[mapping.SELECT_TASKS]]

    monkeypatch.setattr(RemoteEnvControlSystem, 'tasks', tasks)


@pytest.mark.parametrize('name', PUBLIC_ABC_EVALS)
def test_a_public_abc_eval_pins_the_trials_that_its_arguments_run(listed_as_named, name: EvalRef):
    definition = public_eval(name)

    trials = abc_cfg.all_tasks.override(**definition.args).instantiate().tasks()

    pinned = [(task.name, trial) for task in definition.tasks for trial in task.trials]
    assert [(t.meta[eval_keys.TASK], {eval_keys.SEED: t.meta[eval_keys.SEED]}) for t in trials] == pinned


@pytest.mark.parametrize('name', PUBLIC_ABC_EVALS)
def test_a_public_abc_eval_runs_each_trial_for_the_steps_of_abcs_own_eval(listed_as_named, name: EvalRef):
    trials = abc_cfg.all_tasks.override(**public_eval(name).args).instantiate().tasks()

    assert {t.prepare_args[eval_keys.SCENE][abc_keys.EPISODE_STEPS] for t in trials} == {mapping.ABC_EVAL_STEPS}


def test_the_terminal_carries_the_envs_own_verdict():
    adapter = AbcAdapter(CAMERAS)

    running = {protocol.FRAME_DONE: False, protocol.FRAME_SUCCESS: False}
    assert adapter.terminal(running) is None
    assert adapter.terminal({protocol.FRAME_DONE: True, protocol.FRAME_SUCCESS: True}) == {eval_keys.SUCCESS: True}
    assert adapter.terminal({protocol.FRAME_DONE: True, protocol.FRAME_SUCCESS: False}) == {eval_keys.SUCCESS: False}


def test_the_embodiment_takes_a_command_and_a_grip_per_arm():
    ev = abc_cfg.put_bottles.instantiate()

    assert set(ev.embodiment.commands) == {
        *(keys.arm_channel(keys.ROBOT_COMMAND, arm) for arm in mapping.ARMS),
        *(keys.arm_channel(keys.TARGET_GRIP, arm) for arm in mapping.ARMS),
    }
    assert ev.embodiment.simulated


def test_the_embodiment_states_each_pose_at_the_site_of_the_yam_model_it_carries():
    static_meta = abc_cfg.put_bottles.instantiate().embodiment.static_meta
    links = {link.get('name') for link in ET.fromstring(static_meta[roboarm_keys.URDF]).iter('link')}

    sites = {frame.site for frame in ee_frames(static_meta).values()}

    assert sites == {GRIPPER_SITE}
    assert sites <= links


def test_an_arm_holds_its_last_command_and_the_other_arm_is_untouched():
    adapter = AbcAdapter(CAMERAS)
    left = keys.arm_channel(keys.ROBOT_COMMAND, 'left')
    right = keys.arm_channel(keys.ROBOT_COMMAND, 'right')
    pose = geom.Transform3D(np.array([0.4, 0.1, 0.3]))

    action = adapter.action({left: pimm.Message(roboarm_command.CartesianPosition(pose)), right: None})
    assert action[left][protocol.COMMAND_TYPE] == protocol.CARTESIAN
    assert action[right][protocol.COMMAND_TYPE] == protocol.HOLD

    held = adapter.action({left: None, right: None})
    assert held[left][protocol.COMMAND_TYPE] == protocol.CARTESIAN


@pytest.mark.parametrize(
    'selection, names',
    [(None, None), ('put_plastic_bottles_in_bin', ['put_plastic_bottles_in_bin']), (('a', 'b'), ['a', 'b'])],
)
def test_a_selection_names_one_task_several_or_every_task(selection, names):
    assert mapping.task_names(selection) == names
