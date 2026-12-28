import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from positronic_model_server.spec import ARGS, SEQ, resolve_params
from positronic_model_server.store_profile import (
    POS3_PROFILES_FILE_ENV,
    STORE_ACCESS_KEY_ID_ENV,
    STORE_ENDPOINT_ENV,
    STORE_PROFILES_FILE_ENV,
    STORE_SECRET_ACCESS_KEY_ENV,
)

from positronic.policy import keys as policy_keys
from positronic.policy import spec
from positronic.policy.codecs.metadata import MODEL_SETTINGS_PATH
from positronic.policy.processors import RequestTiming, RTCSchedule
from positronic.vendors.gr00t import serving as gr00t
from positronic.vendors.gr00t.serving import keys, server
from positronic.vendors.gr00t.serving import settings as model_settings


@pytest.mark.parametrize(('step', 'expected'), [(None, '010000'), (5000, '005000')])
def test_checkpoint_selection_preserves_padded_directory_names(tmp_path, step, expected):
    for suffix in ('005000', '010000'):
        checkpoint = tmp_path / f'checkpoint-{suffix}'
        checkpoint.mkdir()
        (checkpoint / gr00t.CONFIG_FILENAME).write_text('{}')
    path, metadata = server.resolve_checkpoint(str(tmp_path), step)
    assert path == tmp_path / f'checkpoint-{expected}'
    assert metadata[policy_keys.CHECKPOINT_ID] == str(int(expected))
    _, direct_metadata = server.resolve_checkpoint(str(path))
    assert direct_metadata == metadata


def test_single_checkpoint_and_missing_steps(tmp_path):
    (tmp_path / gr00t.CONFIG_FILENAME).write_text('{}')
    path, _ = server.resolve_checkpoint(str(tmp_path))
    assert path == tmp_path
    with pytest.raises(ValueError, match='not a checkpoint'):
        server.resolve_checkpoint(str(tmp_path), 5)
    (tmp_path / gr00t.CONFIG_FILENAME).unlink()
    (tmp_path / 'checkpoint-5').mkdir()
    with pytest.raises(ValueError, match='Checkpoint not found'):
        server.resolve_checkpoint(str(tmp_path), 6)


def test_s3_selection_downloads_only_the_selected_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(server.pos3, 'ls', lambda source, recursive: [f'{source}/checkpoint-005000/'])
    download = Mock(return_value=tmp_path)
    monkeypatch.setattr(server.pos3, 'download', download)
    path, metadata = server.resolve_checkpoint('s3://bucket/experiment', 5000)
    assert path == tmp_path
    assert metadata[policy_keys.CHECKPOINT_PATH] == 's3://bucket/experiment/checkpoint-005000'
    download.assert_called_once_with('s3://bucket/experiment/checkpoint-005000', exclude=[gr00t.OPTIMIZER_FILENAME])


def test_standalone_checkpoint_metadata_contract():
    assert model_settings.MODEL_SETTINGS_PATH == MODEL_SETTINGS_PATH
    assert keys.PLAN == policy_keys.PLAN
    for name in (
        'CHECKPOINT_ID',
        'CHECKPOINT_PATH',
        'EXPERIMENT_NAME',
        'TYPE',
        'JPEG_QUALITY',
        'COMPRESS_IMAGES',
        'CALL_ID',
        'CALL_TIMINGS',
        'ELAPSED_SEC',
    ):
        assert getattr(keys, name) == getattr(policy_keys, name)


@pytest.mark.parametrize(
    'field',
    [
        model_settings.IMAGE_SIZE,
        model_settings.EE_FRAMES,
        model_settings.ROTATION_OFFSET,
        model_settings.ACTION_FPS,
        model_settings.IMAGE_MAPPINGS,
    ],
)
def test_conflicting_checkpoint_settings_fail_before_native_loading(tmp_path, field):
    settings = model_settings.droid()
    recorded = model_settings.droid_three_cameras() if field == model_settings.IMAGE_MAPPINGS else settings.copy()
    if field != model_settings.IMAGE_MAPPINGS:
        recorded[field] = None
    destination = tmp_path / MODEL_SETTINGS_PATH
    destination.parent.mkdir()
    destination.write_text(json.dumps(recorded))
    (tmp_path / gr00t.CONFIG_FILENAME).write_text('{}')
    with pytest.raises(ValueError, match=field):
        server.load_model(str(tmp_path), settings)


def test_a_checkpoint_that_records_its_frame_as_one_vector_is_refused(tmp_path):
    settings = model_settings.droid()
    recorded = {key: value for key, value in settings.items() if key != model_settings.EE_FRAMES}
    # rules-allow: hardcoded-keys — the key a checkpoint recorded before ``ee_frames``, which no code writes now
    recorded['ee_frame'] = [0.0, 0.0, -0.1033999994, 0.9238795325107985, 0.0, 0.0, 0.3826834323662685]
    destination = tmp_path / MODEL_SETTINGS_PATH
    destination.parent.mkdir()
    destination.write_text(json.dumps(recorded))
    with pytest.raises(ValueError, match=model_settings.EE_FRAMES):
        model_settings.validate(settings, tmp_path)


def test_checkpoint_without_settings_and_deployment_only_differences(tmp_path):
    settings = model_settings.droid()
    model_settings.validate(settings, tmp_path)
    destination = tmp_path / MODEL_SETTINGS_PATH
    destination.parent.mkdir()
    destination.write_text(json.dumps(settings))
    settings[model_settings.IMAGE_MAPPINGS][gr00t.WRIST_IMAGE] = 'another-camera'
    settings[model_settings.OBSERVATION_KEYS][gr00t.TASK] = 'another-instruction'
    settings[model_settings.CONTROL_MODE] = {'type': 'joint_position'}
    model_settings.validate(settings, tmp_path)


@pytest.fixture
def native_policy():
    settings = model_settings.droid()
    modalities = {
        gr00t.VIDEO: SimpleNamespace(modality_keys=list(settings[model_settings.IMAGE_MAPPINGS]), delta_indices=[0]),
        gr00t.STATE: SimpleNamespace(modality_keys=list(gr00t.STATE_DIMS), delta_indices=[0]),
        gr00t.LANGUAGE: SimpleNamespace(modality_keys=[gr00t.TASK], delta_indices=[0]),
        gr00t.ACTION: SimpleNamespace(modality_keys=list(gr00t.STATE_DIMS), delta_indices=list(range(40))),
    }
    policy = Mock()
    policy.get_modality_config.return_value = modalities
    policy.get_action.return_value = (
        {name: np.zeros((1, 40, size), dtype=np.float32) for name, size in gr00t.STATE_DIMS.items()},
        {},
    )
    return policy


@pytest.mark.parametrize(
    ('modality', 'attribute', 'value'),
    [
        (gr00t.VIDEO, 'modality_keys', [gr00t.EXTERIOR_IMAGE, gr00t.EXTERIOR_IMAGE_2, gr00t.WRIST_IMAGE]),
        (gr00t.STATE, 'delta_indices', [-1, 0]),
        (gr00t.LANGUAGE, 'modality_keys', []),
        (gr00t.ACTION, 'delta_indices', [0, 2]),
        (gr00t.ACTION, 'modality_keys', [gr00t.EE_POSE, gr00t.GRIP]),
    ],
)
def test_incompatible_checkpoint_layout_fails_before_warmup(native_policy, modality, attribute, value):
    setattr(native_policy.get_modality_config.return_value[modality], attribute, value)
    with pytest.raises(ValueError, match='Checkpoint'):
        server.Gr00tModel(native_policy, model_settings.droid(), {})
    native_policy.get_action.assert_not_called()


def test_invalid_native_action_shape_fails_startup(native_policy):
    native_policy.get_action.return_value[0][gr00t.JOINT_POSITION] = np.zeros((1, 40, 6))
    with pytest.raises(ValueError, match='shape'):
        server.Gr00tModel(native_policy, model_settings.droid(), {})


def test_standalone_server_imports_without_positronic_or_native_model():
    script = """
import importlib.abc
import sys

class ForbiddenImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'positronic', 'pimm', 'gr00t', 'torch'}:
            raise AssertionError(f'Standalone adapter imports {fullname}')

sys.meta_path.insert(0, ForbiddenImports())
sys.path.insert(0, sys.argv[1])
from serving import server
sys.argv = ['gr00t_serving.server', 'droid', '--help']
server.main()
"""
    subprocess.run([sys.executable, '-I', '-c', script, str(Path(server.__file__).parents[1])], check=True)


def test_standalone_server_writes_the_store_profile_from_the_environment(tmp_path):
    # The GR00T runtime has no positronic, so its own entry point must write the profile `store`.
    script = """
import importlib.abc
import sys

class ForbiddenImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'positronic', 'pimm', 'gr00t', 'torch'}:
            raise AssertionError(f'Standalone adapter imports {fullname}')

sys.meta_path.insert(0, ForbiddenImports())
sys.path.insert(0, sys.argv[1])
from serving import server
sys.argv = ['gr00t_serving.server', 'droid', '--help']
try:
    server.main()
except SystemExit:
    pass
from pos3.profiles import _resolve_profile
print(_resolve_profile('store').endpoint)
"""
    store_env = {
        STORE_ENDPOINT_ENV: 'https://store.example.com',
        STORE_ACCESS_KEY_ID_ENV: 'TESTKEYID0000000000A',
        STORE_SECRET_ACCESS_KEY_ENV: 'test-secret',
    }
    outside = (POS3_PROFILES_FILE_ENV, STORE_PROFILES_FILE_ENV)
    env = {k: v for k, v in os.environ.items() if k not in outside} | store_env | {'TMPDIR': str(tmp_path)}
    result = subprocess.run(
        [sys.executable, '-I', '-c', script, str(Path(server.__file__).parents[1])],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert result.stdout.splitlines()[-1] == store_env[STORE_ENDPOINT_ENV]


@pytest.fixture
def model(native_policy):
    return server.Gr00tModel(native_policy, model_settings.droid(), {})


def test_sessions_keep_their_own_parameters_and_share_native_weights(model):
    first = model.prepare_session(resolve_params(model.parameters, {keys.FPS: 10}))
    second = model.prepare_session(resolve_params(model.parameters, {keys.FPS: 20}))
    first_description = json.dumps(first.client_stack)
    assert first.client_stack != second.client_stack
    observation = {gr00t.LANGUAGE: {gr00t.TASK: [['pick']]}}
    result = first.infer(observation)
    assert result is model._policy.get_action.return_value
    model._policy.get_action.assert_called_with(observation)
    assert json.dumps(first.client_stack) == first_description
    assert model.parameters[keys.FPS] == 15
    model._policy.reset.assert_called_once()


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        (keys.FPS, 0),
        (keys.FPS, True),
        (keys.FPS, float('inf')),
        (keys.HORIZON_SEC, -1),
        (keys.JPEG_QUALITY, 101),
        (keys.JPEG_QUALITY, False),
        (keys.COMPRESS_IMAGES, 'yes'),
        (model_settings.IMAGE_MAPPINGS, {}),
        (keys.INFERENCE_LEAD, -0.1),
        (keys.INFERENCE_LEAD, float('inf')),
        (keys.INFERENCE_LEAD, True),
        (keys.INFERENCE_LEAD, '0.25'),
    ],
)
def test_invalid_session_controls_fail_before_ready(model, name, value):
    with pytest.raises(ValueError):
        model.prepare_session({**model.parameters, name: value})


def _schedule_args(session):
    return spec.from_spec(json.loads(json.dumps(session.client_stack))).to_spec()[SEQ][1][ARGS]


def test_session_inference_lead_requests_before_the_chunk_ends(model):
    assert model.parameters[keys.INFERENCE_LEAD] == 0.0
    default = _schedule_args(model.prepare_session(resolve_params(model.parameters, {})))
    assert default[RTCSchedule.LATENCY_ESTIMATE_ARG] == 0.0
    session = model.prepare_session(resolve_params(model.parameters, {keys.INFERENCE_LEAD: 0.25}))
    args = _schedule_args(session)
    assert args['request_timing'] == RequestTiming.before_end().to_spec()
    assert args[RTCSchedule.LATENCY_ESTIMATE_ARG] == 0.25


@pytest.fixture
def rtc_settings():
    return {keys.RTC.CALL_AFTER_SEC: 0.5, keys.RTC.BLEND_SEC: 0.5, keys.RTC.MAX_DELAY_SEC: 1.0, keys.RTC.RAMP_RATE: 5.0}


def _rtc_request(actions, *, chunk_offset=0.0, observation_offset=0.0, call_id=0, timings=()):
    return {
        keys.RTC.FIELD: {
            gr00t.ACTION: actions,
            keys.RTC.CHUNK_OFFSET_SEC: chunk_offset,
            keys.RTC.OBSERVATION_OFFSET_SEC: observation_offset,
            keys.CALL_ID: call_id,
            keys.CALL_TIMINGS: list(timings),
        }
    }


def _targets(count):
    return [{gr00t.JOINT_POSITION: np.full(7, (i + 1) / 4), gr00t.GRIP: np.array([float(i % 2)])} for i in range(count)]


def test_rtc_uses_cached_poses_and_client_targets_for_frozen_and_blended_actions(native_policy, rtc_settings):
    session = server.Gr00tSession(native_policy, {}, rtc_settings, fps=10)
    previous = native_policy.get_action.return_value[0]
    for values in previous.values():
        values[:] = np.arange(40)[None, :, None]
    session.infer(_rtc_request([]))
    targets = _targets(8)
    session.infer(
        _rtc_request(
            targets, chunk_offset=0.5, observation_offset=-0.02, timings=[{keys.CALL_ID: 0, keys.ELAPSED_SEC: 0.1}]
        )
    )
    options = native_policy.get_action.call_args.kwargs['options']
    assert options[keys.RTC.FROZEN_STEPS] == 1
    assert options[keys.RTC.OVERLAP_STEPS] == options[keys.RTC.ACTION_HORIZON] == 6
    assert options[keys.RTC.NATIVE_RAMP_RATE] == 5.0
    actions = options[gr00t.ACTION]
    np.testing.assert_array_equal(actions[gr00t.EE_POSE][:6, 0], np.arange(5, 11))
    np.testing.assert_array_equal(actions[gr00t.JOINT_POSITION][:6, 0], np.arange(1, 7) / 4)
    np.testing.assert_array_equal(actions[gr00t.GRIP][:6, 0], [0, 1, 0, 1, 0, 1])
    assert all(values.shape == (40, gr00t.STATE_DIMS[name]) for name, values in actions.items())
    np.testing.assert_array_equal(previous[gr00t.JOINT_POSITION][0, :2, 0], [0, 1])
    assert keys.RTC.FIELD not in native_policy.get_action.call_args.args[0]


def test_rtc_cache_is_session_local_and_copies_model_buffers(native_policy, rtc_settings):
    first = server.Gr00tSession(native_policy, {}, rtc_settings, fps=10)
    second = server.Gr00tSession(native_policy, {}, rtc_settings, fps=10)
    first.infer(_rtc_request([]))
    native_policy.get_action.return_value[0][gr00t.EE_POSE][:] = 99
    request = _rtc_request(_targets(1))
    with pytest.raises(ValueError, match='preceding prediction'):
        second.infer(request)
    first.infer(request)
    assert not native_policy.get_action.call_args.kwargs['options'][gr00t.ACTION][gr00t.EE_POSE].any()
    first.close()
    assert first._previous_poses is None


@pytest.mark.parametrize(('latency', 'frozen'), [(0.0, 0), (0.1, 1), (0.11, 2), (0.4, 2)])
def test_rtc_freezes_from_latency_and_limits_overlap_to_available_actions(native_policy, rtc_settings, latency, frozen):
    session = server.Gr00tSession(native_policy, {}, rtc_settings, fps=10)
    session.infer(_rtc_request([]))
    session.infer(_rtc_request(_targets(2), chunk_offset=3.8, timings=[{keys.CALL_ID: 0, keys.ELAPSED_SEC: latency}]))
    options = native_policy.get_action.call_args.kwargs['options']
    assert options[keys.RTC.FROZEN_STEPS] == frozen
    assert options[keys.RTC.OVERLAP_STEPS] == 2


def test_rtc_estimates_from_batched_timings_and_expires_old_samples(native_policy, rtc_settings):
    session = server.Gr00tSession(native_policy, {}, rtc_settings, fps=10)
    session.infer(_rtc_request([], timings=[{keys.CALL_ID: 0, keys.ELAPSED_SEC: 0.8}]))
    session.infer(_rtc_request(_targets(20)))
    assert native_policy.get_action.call_args.kwargs['options'][keys.RTC.FROZEN_STEPS] == 8
    session.infer(_rtc_request(_targets(20), timings=[{keys.CALL_ID: i, keys.ELAPSED_SEC: 0.1} for i in range(1, 5)]))
    assert native_policy.get_action.call_args.kwargs['options'][keys.RTC.FROZEN_STEPS] == 8
    session.infer(_rtc_request(_targets(20), timings=[{keys.CALL_ID: 5, keys.ELAPSED_SEC: 0.2}]))
    assert native_policy.get_action.call_args.kwargs['options'][keys.RTC.FROZEN_STEPS] == 2


def test_rtc_caps_server_estimate_and_keeps_history_session_local(native_policy, rtc_settings):
    settings = {**rtc_settings, keys.RTC.MAX_DELAY_SEC: 0.3}
    first = server.Gr00tSession(native_policy, {}, settings, fps=10)
    second = server.Gr00tSession(native_policy, {}, settings, fps=10)
    first.infer(_rtc_request([], timings=[{keys.CALL_ID: 0, keys.ELAPSED_SEC: 2.0}]))
    first.infer(_rtc_request(_targets(20)))
    assert native_policy.get_action.call_args.kwargs['options'][keys.RTC.FROZEN_STEPS] == 3
    second.infer(_rtc_request([]))
    second.infer(_rtc_request(_targets(20)))
    assert native_policy.get_action.call_args.kwargs['options'][keys.RTC.FROZEN_STEPS] == 0


@pytest.mark.parametrize(
    ('fps', 'blend_sec', 'expected_frozen', 'expected_overlap'), [(10, 0.2, 1, 3), (20, 0.3, 2, 8)]
)
def test_rtc_uses_session_rate_and_blend_settings(
    native_policy, rtc_settings, fps, blend_sec, expected_frozen, expected_overlap
):
    session = server.Gr00tSession(native_policy, {}, {**rtc_settings, keys.RTC.BLEND_SEC: blend_sec}, fps=fps)
    session.infer(_rtc_request([]))
    session.infer(_rtc_request(_targets(10), timings=[{keys.CALL_ID: 0, keys.ELAPSED_SEC: 0.1}]))
    options = native_policy.get_action.call_args.kwargs['options']
    assert options[keys.RTC.FROZEN_STEPS] == expected_frozen
    assert options[keys.RTC.OVERLAP_STEPS] == expected_overlap


def test_rtc_aligns_actions_to_the_observation_using_seconds(native_policy, rtc_settings):
    session = server.Gr00tSession(native_policy, {}, rtc_settings, fps=10)
    native_policy.get_action.return_value[0][gr00t.EE_POSE][:] = np.arange(40)[None, :, None]
    session.infer(_rtc_request([]))
    session.infer(
        _rtc_request(
            _targets(8), chunk_offset=0.3, observation_offset=-0.22, timings=[{keys.CALL_ID: 0, keys.ELAPSED_SEC: 0.1}]
        )
    )
    actions = native_policy.get_action.call_args.kwargs['options'][gr00t.ACTION]
    np.testing.assert_array_equal(actions[gr00t.EE_POSE][:6, 0], np.arange(5, 11))
    np.testing.assert_array_equal(actions[gr00t.JOINT_POSITION][:6, 0], np.arange(3, 9) / 4)


@pytest.mark.parametrize('latency', [None, True, -0.1, float('nan'), float('inf')])
def test_rtc_rejects_invalid_latency_before_native_inference(native_policy, rtc_settings, latency):
    session = server.Gr00tSession(native_policy, {}, rtc_settings, fps=10)
    with pytest.raises(ValueError, match=keys.ELAPSED_SEC):
        session.infer(_rtc_request([], timings=[{keys.CALL_ID: 0, keys.ELAPSED_SEC: latency}]))
    native_policy.get_action.assert_not_called()


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        (keys.RTC.CHUNK_OFFSET_SEC, True),
        (keys.RTC.CHUNK_OFFSET_SEC, -1),
        (keys.RTC.CHUNK_OFFSET_SEC, float('nan')),
        (keys.RTC.OBSERVATION_OFFSET_SEC, float('inf')),
        (keys.RTC.OBSERVATION_OFFSET_SEC, True),
        (gr00t.ACTION, {}),
        (gr00t.ACTION, [None]),
    ],
)
def test_rtc_rejects_invalid_context_before_native_inference(native_policy, rtc_settings, name, value):
    session = server.Gr00tSession(native_policy, {}, rtc_settings, fps=10)
    request = _rtc_request([])
    request[keys.RTC.FIELD][name] = value
    with pytest.raises(ValueError):
        session.infer(request)
    native_policy.get_action.assert_not_called()


@pytest.mark.parametrize('offset', [0.05, 4.0])
def test_rtc_rejects_unavailable_cache_offsets(native_policy, rtc_settings, offset):
    session = server.Gr00tSession(native_policy, {}, rtc_settings, fps=10)
    session.infer(_rtc_request([]))
    with pytest.raises(ValueError, match='preceding prediction'):
        session.infer(_rtc_request(_targets(1), chunk_offset=offset))


@pytest.mark.parametrize('offset', [0.0, -1.0])
def test_rtc_empty_or_elapsed_plan_uses_an_unconditioned_prediction(native_policy, rtc_settings, offset):
    session = server.Gr00tSession(native_policy, {}, rtc_settings, fps=10)
    session.infer(_rtc_request([]))
    session.infer(_rtc_request([] if offset == 0 else _targets(2), observation_offset=offset))
    assert native_policy.get_action.call_args.kwargs['options'] is None


def test_ordinary_session_refuses_rtc_instead_of_ignoring_it(native_policy):
    session = server.Gr00tSession(native_policy, {}, fps=10)
    with pytest.raises(ValueError, match='does not enable RTC'):
        session.infer(_rtc_request([]))
    native_policy.get_action.assert_not_called()


def test_rtc_launch_warms_native_overlap_before_sessions_are_ready(native_policy, rtc_settings):
    model = server.Gr00tModel(native_policy, model_settings.droid(), {}, rtc=rtc_settings, horizon_sec=None)
    assert any(call.kwargs.get('options') for call in native_policy.get_action.call_args_list)
    session = model.prepare_session(resolve_params(model.parameters, {}))
    assert session._previous_poses is None
    schedule = spec.from_spec(json.loads(json.dumps(session.client_stack))).to_spec()[SEQ][1]
    assert schedule[ARGS][RTCSchedule.LATENCY_ESTIMATE_ARG] == 0.0
    session.infer(_rtc_request([]))
    session.infer(_rtc_request(_targets(8), call_id=1))
    assert native_policy.get_action.call_args.kwargs['options'][keys.RTC.FROZEN_STEPS] == 0


def test_rtc_stack_rejects_clients_without_trajectory_scheduling(native_policy, rtc_settings, monkeypatch):
    model = server.Gr00tModel(native_policy, model_settings.droid(), {}, rtc=rtc_settings, horizon_sec=None)
    session = model.prepare_session(resolve_params(model.parameters, {}))
    monkeypatch.delitem(spec.COMPONENTS, RTCSchedule.WIRE_NAME)
    with pytest.raises(ValueError, match="Unknown local-stack entry 'inference_schedule'"):
        spec.from_spec(json.loads(json.dumps(session.client_stack)))


def test_rtc_refuses_an_inference_lead(native_policy, rtc_settings):
    model = server.Gr00tModel(native_policy, model_settings.droid(), {}, rtc=rtc_settings, horizon_sec=None)
    with pytest.raises(ValueError, match='call_after_sec'):
        model.prepare_session(resolve_params(model.parameters, {keys.INFERENCE_LEAD: 0.25}))


def test_ordinary_launch_refuses_enabling_an_unwarmed_rtc_path(model, rtc_settings):
    with pytest.raises(ValueError, match='warmed RTC'):
        model.prepare_session({**model.parameters, keys.RTC.FIELD: rtc_settings})


def test_rtc_rejects_conflicting_execution_horizon(native_policy, rtc_settings):
    with pytest.raises(ValueError, match='horizon_sec=None'):
        server.Gr00tModel(native_policy, model_settings.droid(), {}, rtc=rtc_settings, horizon_sec=1.0)
