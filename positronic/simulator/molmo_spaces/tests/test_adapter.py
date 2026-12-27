"""MolmoAdapter checks using synthetic observations; no MolmoSpaces installation is required."""

from pathlib import Path

import numpy as np
import pytest

import pimm
from positronic import geom, keys
from positronic.drivers.roboarm import RobotStatus
from positronic.drivers.roboarm import command as roboarm_command
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol
from positronic.simulator.molmo_spaces import keys as molmo_keys
from positronic.simulator.molmo_spaces import mapping
from positronic.simulator.molmo_spaces.adapter import (
    SHOULDER_CAMERAS,
    WRIST_CAMERAS,
    MolmoAdapter,
    ShoulderSide,
    benchmark_params,
    trial_benchmark,
)
from positronic.simulator.molmo_spaces.success_profile import SuccessProfile

FIXTURE = Path(__file__).parent / 'droid_obs.npz'
_LEFT_FIRST = (ShoulderSide.LEFT, ShoulderSide.RIGHT)


def _payload() -> dict:
    with np.load(FIXTURE) as npz:
        return dict(npz)


_BENCH = mapping.BenchmarkPath('molmospaces-bench-v1', 'procthor-10k', 'FrankaPickDroidMiniBench', 'pick_20251231')
_BENCH_PARAMS = {
    molmo_keys.SUITE: 'molmospaces-bench-v1',
    molmo_keys.SCENE_DATASET: 'procthor-10k',
    molmo_keys.TASK_CONFIG: 'FrankaPickDroidMiniBench',
    molmo_keys.BENCHMARK: 'pick_20251231',
}


def _trial(exterior_sides=_LEFT_FIRST, **settings) -> dict:
    """The params of a trial of episode 3 as the eval config gives them, with ``settings`` in place of its own."""
    return {
        **_BENCH_PARAMS,
        molmo_keys.EPISODE_INDEX: 3,
        molmo_keys.EXTERIOR_SIDES: [side.value for side in exterior_sides],
        molmo_keys.EPISODE_CAMERAS: {},
        molmo_keys.WITH_RIGHT_SHOULDER: ShoulderSide.RIGHT in exterior_sides,
        molmo_keys.WITH_OBJECT_IMAGE_POINTS: True,
        molmo_keys.SUCCESS_PROFILE: SuccessProfile.MOLMO_NATIVE.value,
        molmo_keys.ENV_HOOK: None,
        **settings,
    }


def _adapter(exterior_sides=_LEFT_FIRST) -> MolmoAdapter:
    adapter = MolmoAdapter()
    adapter.reset_token(_trial(exterior_sides))
    return adapter


def test_observations_assemble_robot_state():
    payload = _payload()
    obs = _adapter().observations(payload)
    state = obs[keys.ROBOT_STATE]
    assert np.allclose(state.q, payload[protocol.OBS_JOINT_POS])
    assert np.allclose(state.dq, payload[protocol.OBS_JOINT_VEL])
    assert obs[keys.GRIP] == 0.5


_GRASP_POSE = geom.Transform3D(np.array([0.4, 0.1, 0.3]), geom.Rotation.from_euler([0.1, 0.2, 0.3]))
_ROTMAT = geom.Rotation.Representation.ROTATION_MATRIX


def _with_grasp_pose(payload: dict, pose: geom.Transform3D) -> dict:
    return {**payload, protocol.OBS_EEF_POS: pose.translation, protocol.OBS_EEF_QUAT: pose.rotation.as_quat}


def test_the_hand_pose_is_reported_at_the_grasp_site():
    """The env measures at the 2F-85 grip point, which is ``GRIPPER_SITE`` of the FR3 model the embodiment ships."""
    reported = _adapter().observations(_with_grasp_pose(_payload(), _GRASP_POSE))[keys.ROBOT_STATE].ee_pose
    np.testing.assert_allclose(reported.as_vector(_ROTMAT), _GRASP_POSE.as_vector(_ROTMAT), atol=1e-9)


def test_a_delta_reaches_the_env_as_a_delta_at_its_grasp_site():
    adapter = _adapter()
    adapter.observations(_with_grasp_pose(_payload(), _GRASP_POSE))
    delta = roboarm_command.CartesianDelta(
        geom.Transform3D(np.array([0.01, -0.02, 0.03]), geom.Rotation.from_euler([0.0, 0.0, 0.2]))
    )
    wire = adapter.action({keys.ROBOT_COMMAND: pimm.Message(delta)})[keys.ROBOT_COMMAND]
    assert wire[protocol.COMMAND_TYPE] == protocol.CARTESIAN_DELTA


def test_a_reported_hand_pose_commanded_back_reaches_the_env_at_its_grasp_site():
    adapter = _adapter()
    reported = adapter.observations(_with_grasp_pose(_payload(), _GRASP_POSE))[keys.ROBOT_STATE].ee_pose
    wire = adapter.action({keys.ROBOT_COMMAND: pimm.Message(roboarm_command.CartesianPosition(reported))})
    np.testing.assert_allclose(
        wire[keys.ROBOT_COMMAND][protocol.COMMAND_POSE], _GRASP_POSE.as_vector(_ROTMAT), atol=1e-9
    )


@pytest.mark.parametrize('arm_error, status', [(True, RobotStatus.ERROR), (False, RobotStatus.AVAILABLE)])
def test_the_arm_error_sets_the_robot_status(arm_error, status):
    payload = _payload()
    payload[protocol.OBS_ARM_ERROR] = arm_error
    assert _adapter().observations(payload)[keys.ROBOT_STATE].status is status


_WRIST_NEW, _WRIST_OLD = WRIST_CAMERAS
_EXTERIOR_OLD = mapping.LEFT_SHOULDER_CAMERAS[-1]


def test_observations_camera_passthrough_no_swap():
    payload = _payload()
    obs = _adapter().observations(payload)
    assert np.array_equal(obs[keys.WRIST_IMAGE].array, payload[_WRIST_OLD])
    assert np.array_equal(obs[keys.EXTERIOR_IMAGE].array, payload[_EXTERIOR_OLD])
    # Fixture colours identify the cameras independently of their keys.
    wrist_mean = obs[keys.WRIST_IMAGE].array.reshape(-1, 3).mean(axis=0)
    exterior_mean = obs[keys.EXTERIOR_IMAGE].array.reshape(-1, 3).mean(axis=0)
    assert wrist_mean[0] > wrist_mean[1]
    assert exterior_mean[1] > exterior_mean[0]


# The fixture's dominant colour channel per shoulder: the left camera is green, the right one blue.
_SHOULDER_CHANNEL = {ShoulderSide.LEFT: 1, ShoulderSide.RIGHT: 2}


@pytest.mark.parametrize('exterior_sides', [_LEFT_FIRST, _LEFT_FIRST[::-1]])
def test_a_one_exterior_benchmark_fills_both_exterior_slots_in_the_drawn_order(exterior_sides):
    payload = _payload()
    obs = _adapter(exterior_sides).observations(payload)
    for logical, side in zip((keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2), exterior_sides, strict=True):
        np.testing.assert_array_equal(obs[logical].array, payload[SHOULDER_CAMERAS[side][-1]])
        assert obs[logical].array.reshape(-1, 3).mean(axis=0).argmax() == _SHOULDER_CHANNEL[side]


def test_one_exterior_side_fills_image_exterior_alone():
    payload = _payload()
    obs = _adapter([ShoulderSide.LEFT]).observations(payload)
    np.testing.assert_array_equal(obs[keys.EXTERIOR_IMAGE].array, payload[_EXTERIOR_OLD])
    assert keys.EXTERIOR_IMAGE_2 not in obs


def test_observations_prefer_the_first_camera_name_the_benchmark_carries():
    payload = _payload()
    payload[_WRIST_NEW] = payload.pop(_WRIST_OLD)
    obs = _adapter().observations(payload)
    assert np.array_equal(obs[keys.WRIST_IMAGE].array, payload[_WRIST_NEW])
    payload[_WRIST_OLD] = np.zeros_like(payload[_WRIST_NEW])
    obs = _adapter().observations(payload)
    assert np.array_equal(obs[keys.WRIST_IMAGE].array, payload[_WRIST_NEW])


def test_observations_before_a_reset_token_are_refused():
    with pytest.raises(RuntimeError, match='after a reset token'):
        MolmoAdapter().observations(_payload())


def test_observations_fail_on_the_last_camera_name_when_none_is_present():
    payload = _payload()
    del payload[_WRIST_OLD]
    with pytest.raises(KeyError, match=_WRIST_OLD):
        _adapter().observations(payload)


def test_terminal_reports_success_only_when_done():
    adapter = _adapter()
    done_ok = {protocol.FRAME_DONE: True, protocol.FRAME_SUCCESS: True}
    done_fail = {protocol.FRAME_DONE: True, protocol.FRAME_SUCCESS: False}
    running = {protocol.FRAME_DONE: False, protocol.FRAME_SUCCESS: False}
    assert adapter.terminal(done_ok) == {eval_keys.SUCCESS: True}
    assert adapter.terminal(done_fail) == {eval_keys.SUCCESS: False}
    assert adapter.terminal(running) is None


def test_terminal_reports_the_fault_that_ended_the_episode_beside_the_verdict():
    faulted = {
        protocol.FRAME_DONE: True,
        protocol.FRAME_SUCCESS: False,
        protocol.FRAME_FAULT: protocol.FAULT_JOINT_SPEED,
    }
    assert _adapter().terminal(faulted) == {eval_keys.SUCCESS: False, eval_keys.FAULT: protocol.FAULT_JOINT_SPEED}


def test_the_trial_params_name_each_benchmark_component_under_its_own_key():
    assert benchmark_params(_BENCH) == _BENCH_PARAMS
    assert trial_benchmark(_BENCH_PARAMS) == _BENCH


def test_task_params_name_an_episode_the_way_the_reset_token_reads_it():
    adapter = _adapter()
    record = {
        **_BENCH._asdict(),
        mapping.TASK_NAME: 'put the banana in the bowl',
        mapping.TOKEN_EPISODE_INDEX: 4,
        mapping.TASK_HORIZON_SEC: 30.0,
        mapping.TASK_ENV_HOOK: 'site_hook.py@sha256:ab12',
    }
    assert adapter.task_params([record]) == [
        {
            **_BENCH_PARAMS,
            eval_keys.TASK: 'put the banana in the bowl',
            molmo_keys.EPISODE_INDEX: 4,
            molmo_keys.TASK_HORIZON: 30.0,
        }
    ]
    assert adapter.reset_token({**_trial(), **adapter.task_params([record])[0]})[mapping.TOKEN_EPISODE_INDEX] == 4


def test_a_horizon_override_rides_from_the_record_to_the_reset_token():
    adapter = _adapter()
    record = {
        **_BENCH._asdict(),
        mapping.TASK_NAME: 'put the banana in the bowl',
        mapping.TOKEN_EPISODE_INDEX: 3,
        mapping.TASK_HORIZON_SEC: 120.0,
        mapping.TASK_HORIZON_OVERRIDE_SEC: 120.0,
        mapping.TASK_ENV_HOOK: None,
    }
    [params] = adapter.task_params([record])
    assert params[molmo_keys.TASK_HORIZON] == params[molmo_keys.TASK_HORIZON_OVERRIDE] == 120.0
    assert adapter.reset_token({**_trial(), **params})[mapping.TOKEN_HORIZON_SEC] == 120.0


def test_no_horizon_override_keeps_the_record_and_the_token_free_of_one():
    adapter = _adapter()
    record = {
        **_BENCH._asdict(),
        mapping.TASK_NAME: 'put the banana in the bowl',
        mapping.TOKEN_EPISODE_INDEX: 3,
        mapping.TASK_HORIZON_SEC: 30.0,
        mapping.TASK_HORIZON_OVERRIDE_SEC: None,
        mapping.TASK_ENV_HOOK: None,
    }
    [params] = adapter.task_params([record])
    assert molmo_keys.TASK_HORIZON_OVERRIDE not in params
    assert mapping.TOKEN_HORIZON_SEC not in adapter.reset_token({**_trial(), **params})


def test_reset_token_carries_benchmark_episode_and_seed():
    adapter = _adapter()
    expected = {
        **_BENCH._asdict(),
        mapping.TOKEN_EPISODE_INDEX: 3,
        mapping.TOKEN_SEED: 7,
        mapping.WITH_RIGHT_SHOULDER: True,
        mapping.WITH_OBJECT_IMAGE_POINTS: True,
        mapping.TOKEN_SUCCESS_PROFILE: SuccessProfile.MOLMO_NATIVE.value,
    }
    assert adapter.reset_token({**_trial(), eval_keys.SEED: 7}) == expected
    assert adapter.reset_token({**_trial(), molmo_keys.EPISODE_INDEX: 2}) == {
        **_BENCH._asdict(),
        mapping.TOKEN_EPISODE_INDEX: 2,
        mapping.TOKEN_SEED: None,
        mapping.WITH_RIGHT_SHOULDER: True,
        mapping.WITH_OBJECT_IMAGE_POINTS: True,
        mapping.TOKEN_SUCCESS_PROFILE: SuccessProfile.MOLMO_NATIVE.value,
    }


def test_reset_token_carries_the_success_profile_of_the_trial():
    params = _trial(**{molmo_keys.SUCCESS_PROFILE: SuccessProfile.STRICT_V1.value})
    assert _adapter().reset_token(params)[mapping.TOKEN_SUCCESS_PROFILE] == SuccessProfile.STRICT_V1.value


def _reset_frame(meta: dict) -> dict:
    return {protocol.FRAME_META: {mapping.META_TASK: 'open the drawer', **meta}}


@pytest.mark.parametrize(
    ('asked', 'stated'),
    [
        (SuccessProfile.STRICT_V1, {mapping.META_SUCCESS_PROFILE: SuccessProfile.MOLMO_NATIVE.value}),
        (SuccessProfile.MOLMO_NATIVE, {mapping.META_SUCCESS_PROFILE: SuccessProfile.STRICT_V1.value}),
        # A server that predates success profiles states none.
        (SuccessProfile.STRICT_V1, {}),
        (SuccessProfile.MOLMO_NATIVE, {}),
    ],
)
def test_a_reset_that_states_another_profile_or_none_is_refused(asked, stated):
    with pytest.raises(RuntimeError, match=asked.value):
        _adapter().check_reset({molmo_keys.SUCCESS_PROFILE: asked.value}, _reset_frame(stated))


@pytest.mark.parametrize('profile', list(SuccessProfile))
def test_a_reset_that_states_the_profile_of_the_trial_is_accepted_beside_fields_it_does_not_know(profile):
    frame = _reset_frame({mapping.META_SUCCESS_PROFILE: profile.value, 'a_later_field': 1})
    _adapter().check_reset({molmo_keys.SUCCESS_PROFILE: profile.value, molmo_keys.ENV_HOOK: None}, frame)


_HOOK_FILE = mapping.HookFile(Path('/hooks/site_hook.py'), 'ab12')
_HOOKED = {molmo_keys.ENV_HOOK: _HOOK_FILE.record}


def test_reset_token_names_the_hook_file_and_its_digest_only_when_the_trial_has_a_hook():
    adapter = MolmoAdapter([_HOOK_FILE])
    assert mapping.HookFile.of(adapter.reset_token(_trial(**_HOOKED))) == _HOOK_FILE
    assert mapping.HookFile.of(adapter.reset_token(_trial())) is None


@pytest.mark.parametrize(
    ('asked', 'ran'),
    [
        (_HOOKED, None),  # A server that takes no hook from the token states none.
        (_HOOKED, 'site_hook.py@sha256:cd34'),
        ({}, _HOOK_FILE.record),
    ],
)
def test_a_reset_under_another_hook_than_the_trial_asks_is_refused(asked, ran):
    frame = _reset_frame({mapping.META_SUCCESS_PROFILE: SuccessProfile.MOLMO_NATIVE.value, mapping.META_ENV_HOOK: ran})
    with pytest.raises(RuntimeError, match='env hook'):
        MolmoAdapter([_HOOK_FILE]).check_reset(_trial(**asked), frame)


def test_a_reset_under_the_hook_that_the_trial_asks_is_accepted():
    frame = _reset_frame({
        mapping.META_SUCCESS_PROFILE: SuccessProfile.MOLMO_NATIVE.value,
        mapping.META_ENV_HOOK: 'site_hook.py@sha256:ab12',
    })
    MolmoAdapter([_HOOK_FILE]).check_reset(_trial(**_HOOKED), frame)


@pytest.mark.parametrize('with_right_shoulder', [False, True])
def test_reset_token_asks_for_the_right_shoulder_as_the_trial_states(with_right_shoulder):
    params = _trial(**{molmo_keys.WITH_RIGHT_SHOULDER: with_right_shoulder})
    assert MolmoAdapter().reset_token(params)[mapping.WITH_RIGHT_SHOULDER] is with_right_shoulder


def test_reset_token_drops_the_object_image_points_only_when_the_trial_asks():
    params = _trial(**{molmo_keys.WITH_OBJECT_IMAGE_POINTS: False})
    assert MolmoAdapter().reset_token(params)[mapping.WITH_OBJECT_IMAGE_POINTS] is False
    assert MolmoAdapter().reset_token(_trial())[mapping.WITH_OBJECT_IMAGE_POINTS] is True


# An episode camera that the policy sees in place of the default camera of its image key.
_EPISODE_CAMERA = 'exo_camera_2'


def test_one_adapter_serves_each_trial_under_the_settings_of_that_trial():
    payload = _payload()
    payload[_EPISODE_CAMERA] = np.full_like(payload[mapping.RIGHT_SHOULDER_CAMERA], 7)
    adapter = MolmoAdapter([_HOOK_FILE])
    hooked = _trial(
        [ShoulderSide.LEFT],
        **{
            molmo_keys.EPISODE_CAMERAS: {keys.EXTERIOR_IMAGE_2: _EPISODE_CAMERA},
            molmo_keys.WITH_OBJECT_IMAGE_POINTS: False,
            molmo_keys.SUCCESS_PROFILE: SuccessProfile.MOLMO_NATIVE_TAIL_V1.value,
            **_HOOKED,
        },
    )
    strict = _trial(_LEFT_FIRST[::-1], **{molmo_keys.SUCCESS_PROFILE: SuccessProfile.STRICT_V1.value})

    hooked_token = adapter.reset_token(hooked)
    hooked_obs = adapter.observations(payload)
    strict_token = adapter.reset_token(strict)
    strict_obs = adapter.observations(payload)

    assert mapping.HookFile.of(hooked_token) == _HOOK_FILE
    assert mapping.HookFile.of(strict_token) is None
    settings = (mapping.WITH_RIGHT_SHOULDER, mapping.WITH_OBJECT_IMAGE_POINTS, mapping.TOKEN_SUCCESS_PROFILE)
    assert [hooked_token[key] for key in settings] == [False, False, SuccessProfile.MOLMO_NATIVE_TAIL_V1.value]
    assert [strict_token[key] for key in settings] == [True, True, SuccessProfile.STRICT_V1.value]
    np.testing.assert_array_equal(hooked_obs[keys.EXTERIOR_IMAGE].array, payload[_EXTERIOR_OLD])
    np.testing.assert_array_equal(hooked_obs[keys.EXTERIOR_IMAGE_2].array, payload[_EPISODE_CAMERA])
    np.testing.assert_array_equal(strict_obs[keys.EXTERIOR_IMAGE].array, payload[mapping.RIGHT_SHOULDER_CAMERA])
    np.testing.assert_array_equal(strict_obs[keys.EXTERIOR_IMAGE_2].array, payload[_EXTERIOR_OLD])


def test_the_privileged_channel_carries_the_physics_state_and_the_task_metrics():
    state = np.arange(10, dtype=np.float64)
    metrics = {'.reward': np.float64(0.5), '.success': np.False_}
    raw = {**_payload(), mapping.OBS_SIM_STATE: state, mapping.OBS_TASK_METRICS: metrics}

    privileged = _adapter().privileged(raw)

    assert set(privileged) == {mapping.OBS_SIM_STATE, mapping.OBS_TASK_METRICS}
    assert privileged[mapping.OBS_SIM_STATE] is state
    assert privileged[mapping.OBS_TASK_METRICS] == metrics
