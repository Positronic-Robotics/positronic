import base64
import http.client
import json
import ssl
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from dream import pacing as dream_pacing
from shared.faceblur import FaceBlurrer, _self_check_frame

import pimm
from positronic import keys
from positronic.eval import InferenceCharge
from positronic.offboard.client import InferenceClient
from positronic.policy import keys as policy_keys
from positronic.policy.codecs import ACTION, EncodeVideo
from positronic.policy.executor import Executor, WaitStatus
from positronic.policy.needs import stated_needs
from positronic.policy.remote import RemotePolicy
from positronic.policy.tests.fakes import start_policy
from positronic.vendors import dream
from positronic.vendors.dream import codecs, server
from positronic.vendors.dream.limits import ChunkLimits, YamChunkLimiter
from positronic.vendors.dream.stream import CAMERAS

from .fake_gateway import ROWS, FakeGateway, hold

# The rows that a chunk keeps in DreamAPI's async mode, which every test call starts in.
KEPT = dream_pacing.EXECUTION_HORIZON
CONFIG = {'checkpoint': 'dreamlabs/dream-1-beta', 'timeout_ms': 5000, 'strict': False, '_record': False}
POSE = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]


def _rows(chunk):
    return np.asarray([
        np.concatenate([row[keys.arm_channel(ACTION, arm)] for arm in keys.BIMANUAL_ARMS]) for row in chunk
    ])


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    fake = FakeGateway()
    monkeypatch.setenv('DREAM_GATEWAY_URL', fake.url)
    monkeypatch.setenv('DREAM_API_KEY', 'dl_test_key')
    # The real credentials file of this machine must not reach the tests.
    monkeypatch.setenv('DREAM_CREDENTIALS', str(tmp_path / 'no-credentials'))
    yield fake
    fake.close()


@pytest.fixture(scope='module')
def blurrer() -> FaceBlurrer:
    return FaceBlurrer()


@pytest.fixture
def model(gateway, blurrer, tmp_path):
    limiter = YamChunkLimiter(ChunkLimits(), dream.FPS)
    built = server.DreamModel(
        CONFIG, limiter, blurrer, tmp_path, retry_deadline_s=30.0, session_idle_s=60.0, meta={'type': 'dream'}
    )
    yield built
    built.close()


def _request(frames: int = 3, replan: bool = False, ahead: int = 0) -> dict:
    observation = {dream.PROMPT: 'fold the towel', **dream.STATION_ROBOT}
    for slot in dream.ARM_SLOTS.values():
        observation[dream.JOINT_POS.format(slot=slot)] = POSE
        observation[dream.GRIPPER_POS.format(slot=slot)] = [1.0]
    return {
        dream.OBSERVATION: observation,
        dream.FRAMES: {
            dream.FRAME_WINDOW.format(camera=camera): np.full((frames, height, width, 3), 120, np.uint8)
            for camera, (width, height) in dream.SENT_FRAME_SIZES.items()
        },
        policy_keys.SAMPLE_INDEX: frames - 1,
        policy_keys.REPLAN_NOW: replan,
        dream.ROWS_AHEAD: ahead,
    }


def _record(tmp_path, session_id: str) -> dict:
    return json.loads((tmp_path / f'{session_id}.json').read_text())


def test_a_call_answers_one_action_per_row_left_arm_first(model, gateway):
    actions = model(_request(), session_id='a')

    assert len(actions) == KEPT
    for arm in keys.BIMANUAL_ARMS:
        np.testing.assert_allclose(actions[0][keys.arm_channel(ACTION, arm)], POSE + [1.0])


def test_a_call_sends_every_frame_of_its_windows_with_the_station_observation(model, gateway):
    model(_request(frames=3), session_id='a')

    observation = gateway.calls[-1]['body']['observation']
    assert len(observation['image_window.top']) == 3
    assert observation['state.arm_l.joint_pos'] == POSE and observation['robot.arm'] == 'yam'
    assert gateway.calls[-1]['headers']['Authorization'] == 'Bearer dl_test_key'


@pytest.mark.parametrize('frames', [5, codecs.WINDOW_FRAMES])
def test_the_window_of_a_later_call_holds_only_the_frames_of_that_call(model, gateway, frames):
    model(_request(frames=3), session_id='a')
    model(_request(frames=frames), session_id='a')

    assert len(gateway.calls[-1]['body']['observation']['image_window.top']) == frames


def test_the_first_call_of_a_session_sends_the_canary_in_a_session_of_its_own(model, gateway, tmp_path):
    model(_request(), session_id='a')
    model(_request(), session_id='a')
    model.end_session('a')

    canary, first, second = gateway.calls
    assert canary['body']['session_id'] is None and canary['body']['observation'][dream.PROMPT] != 'fold the towel'
    assert first['body']['session_id'] is None and second['body']['session_id'] is not None
    record = _record(tmp_path, 'a')
    assert len(record['canary']['hash']) == 16 and record['canary']['trace_id'].startswith('trace-')


def test_the_canary_hash_is_the_same_for_the_same_model(model, gateway, tmp_path):
    for session_id in ('a', 'b'):
        model(_request(), session_id=session_id)
        model.end_session(session_id)

    assert _record(tmp_path, 'a')['canary']['hash'] == _record(tmp_path, 'b')['canary']['hash']


def test_the_session_record_holds_the_trace_id_and_timing_of_each_call(model, gateway, tmp_path):
    model(_request(), session_id='a')
    model(_request(), session_id='a')
    model.end_session('a')

    calls = _record(tmp_path, 'a')['calls']
    # The first call is the canary's.
    assert [call['trace_id'] for call in calls] == [call['trace_id'] for call in gateway.calls[1:]]
    assert all(call['rows'] == KEPT and call['gateway_ms'] == 5 for call in calls)
    assert _record(tmp_path, 'a')['type'] == 'dream'


def test_a_retryable_refusal_is_sent_again(model, gateway):
    model(_request(), session_id='a')
    gateway.statuses.append({'code': 'DA-2000', 'reason': 'rate_limited', 'retry_after_s': 0.01})

    actions = model(_request(), session_id='a')

    assert len(actions) == KEPT and gateway.calls[-2]['body']['session_id'] is not None


def test_a_call_in_a_session_that_expired_is_sent_again_in_the_new_session(model, gateway, tmp_path):
    model(_request(), session_id='a')
    gateway.statuses.append({'code': 'DA-0001', 'reason': 'expired'})

    actions = model(_request(), session_id='a')
    model.end_session('a')

    expired, sent_again = gateway.calls[-2:]
    assert len(actions) == KEPT and sent_again['body']['session_id'] != expired['body']['session_id']
    assert _record(tmp_path, 'a')['expired'] == 1


def _close_idle_connections(monkeypatch, times: int) -> None:
    """The next ``times`` requests find their keep-alive connection closed, as TLS reports a gateway that closed it."""
    left = [times]
    request = http.client.HTTPConnection.request

    def closed(self, *args, **kwargs):
        if left[0] > 0:
            left[0] -= 1
            raise ssl.SSLEOFError(8, 'EOF occurred in violation of protocol')
        return request(self, *args, **kwargs)

    monkeypatch.setattr(http.client.HTTPConnection, 'request', closed)


def test_a_call_on_a_connection_the_gateway_closed_is_sent_again_on_a_new_one(model, gateway, monkeypatch):
    model(_request(), session_id='a')
    calls = len(gateway.calls)
    _close_idle_connections(monkeypatch, times=1)

    actions = model(_request(), session_id='a')

    assert len(actions) == KEPT and len(gateway.calls) == calls + 1
    assert gateway.calls[-1]['body']['session_id'] is not None


def test_a_call_whose_new_connection_also_fails_raises(model, gateway, monkeypatch):
    model(_request(), session_id='a')
    _close_idle_connections(monkeypatch, times=2)

    with pytest.raises(server.dream_client.DreamProtocolError):
        model(_request(), session_id='a')


def test_a_call_on_a_closed_connection_is_not_sent_again_when_a_whole_call_does_not_fit(model, gateway, monkeypatch):
    model(_request(), session_id='a')
    calls = len(gateway.calls)
    # The call timeout is 5 s, so no call sent now ends inside a 3 s deadline.
    model._retry_deadline_s = 3.0
    _close_idle_connections(monkeypatch, times=1)

    with pytest.raises(server.dream_client.DreamProtocolError):
        model(_request(), session_id='a')
    assert len(gateway.calls) == calls


def test_a_call_may_find_its_connection_closed_again_after_a_wait_that_dreamapi_asked_for(model, gateway, monkeypatch):
    model(_request(), session_id='a')
    calls = len(gateway.calls)
    gateway.statuses.append({'code': 'DA-2000', 'reason': 'rate_limited', 'retry_after_s': 0.01})
    _close_idle_connections(monkeypatch, times=1)
    sleep = server.time.sleep

    def wait_then_close(seconds):
        sleep(seconds)
        _close_idle_connections(monkeypatch, times=1)

    monkeypatch.setattr(server, 'time', types.SimpleNamespace(monotonic=time.monotonic, sleep=wait_then_close))

    actions = model(_request(), session_id='a')

    # The refusal and the answer reach the gateway; the two calls on closed connections do not.
    assert len(actions) == KEPT and len(gateway.calls) == calls + 2


def test_a_call_after_an_idle_gap_starts_a_new_session(model, gateway, tmp_path, monkeypatch):
    model(_request(), session_id='a')
    clock = time.monotonic() + 61.0
    monkeypatch.setattr(server, 'time', types.SimpleNamespace(monotonic=lambda: clock, sleep=time.sleep))

    model(_request(), session_id='a')
    model.end_session('a')

    first, second = gateway.calls[-2:]
    assert first['body']['session_id'] is None and second['body']['session_id'] is None
    assert _record(tmp_path, 'a')['renewed'] == 1


def test_the_session_keeps_each_chunk_as_answered_and_as_limited(gateway, model, tmp_path):
    def far(observation):
        return {name: (np.asarray(rows) + [1.5, 0, 0, 0, 0, 0, 0]).tolist() for name, rows in hold(observation).items()}

    gateway.chunk = far
    model(_request(), session_id='a')
    model.end_session('a')

    with np.load(tmp_path / 'a.npz') as npz:
        chunks = dict(npz)
    assert chunks['answered'].shape == chunks['limited'].shape == (1, ROWS, 14)
    assert chunks['answered'][0, 0, 0] == pytest.approx(1.5) and chunks['limited'][0, 0, 0] < 1.0


def _far(observation):
    return {name: (np.asarray(rows) + [1.5, 0, 0, 0, 0, 0, 0]).tolist() for name, rows in hold(observation).items()}


def test_a_chunk_drops_the_rows_that_the_client_plays_before_it_and_keeps_the_execution_horizon(
    gateway, model, tmp_path
):
    gateway.chunk = _far
    first = _rows(model(_request(), session_id='a'))
    second = _rows(model(_request(ahead=10), session_id='a'))
    model.end_session('a')

    assert len(first) == KEPT and len(second) == KEPT
    calls = _record(tmp_path, 'a')['calls']
    assert [call['dropped'] for call in calls] == [0, 10] and {call['mode'] for call in calls} == {dream_pacing.ASYNC}
    with np.load(tmp_path / 'a.npz') as npz:
        limited = npz['limited']
    assert np.isnan(limited[1, :10]).all() and np.isnan(limited[1, 10 + KEPT :]).all()
    np.testing.assert_array_equal(limited[1, 10 : 10 + KEPT], second)


def test_a_chunk_keeps_its_last_row_when_every_row_is_ahead(gateway, model):
    model(_request(), session_id='a')

    assert len(model(_request(ahead=ROWS), session_id='a')) == 1


def test_a_chunk_in_sync_mode_keeps_every_row_after_the_dropped_ones(gateway, model, monkeypatch):
    monkeypatch.setattr(server.dream_client.DreamClient, 'mode', property(lambda client: dream_pacing.SYNC))
    model(_request(), session_id='a')

    assert len(model(_request(ahead=10), session_id='a')) == ROWS - 10


def test_a_chunk_starts_its_limits_from_the_last_row_sent(gateway, model):
    gateway.chunk = _far
    first = _rows(model(_request(), session_id='a'))
    # The arm is still at the start, but the client plays the rest of the first chunk before the second one.
    second = _rows(model(_request(ahead=20), session_id='a'))

    assert first[-1, 0] > 0.5
    assert np.abs(second[0, :6] - first[-1, :6]).max() < 0.1


def test_a_replan_drops_no_row_and_starts_its_limits_from_the_measured_state(gateway, model):
    gateway.chunk = _far
    model(_request(), session_id='a')

    replan = _rows(model(_request(replan=True, ahead=20), session_id='a'))

    assert len(replan) == KEPT
    assert replan[0, 0] == pytest.approx(0.5 / dream.FPS)


def test_a_refusal_that_is_not_retryable_raises(model, gateway):
    model(_request(), session_id='a')
    gateway.statuses.append({'code': 'DA-4000', 'reason': 'malformed', 'detail': 'bad'})

    with pytest.raises(server.dream_client.DreamServerError):
        model(_request(), session_id='a')


def test_a_retryable_refusal_that_asks_to_wait_past_the_deadline_raises_at_once(model, gateway):
    model(_request(), session_id='a')
    gateway.statuses.append({'code': 'DA-2000', 'reason': 'rate_limited', 'retry_after_s': 60.0})
    calls = len(gateway.calls)

    with pytest.raises(server.dream_client.DreamServerError):
        model(_request(), session_id='a')
    assert len(gateway.calls) == calls + 1


def test_a_call_that_timed_out_goes_again_only_while_a_whole_call_fits_before_the_deadline(model, monkeypatch):
    model(_request(), session_id='a')
    clock = [0.0]
    monkeypatch.setattr(server, 'time', types.SimpleNamespace(monotonic=lambda: clock[0], sleep=time.sleep))
    model._retry_deadline_s = 12.0
    calls = []

    def timed_out():
        calls.append(clock[0])
        clock[0] += 5.0
        raise server.dream_client.DreamTimeout('no answer')

    monkeypatch.setattr(model._sessions['a'].client, 'get_action', timed_out)

    with pytest.raises(server.dream_client.DreamTimeout):
        model(_request(), session_id='a')
    # The call timeout is 5 s: a third call, sent at 10 s, would end past the deadline at 12 s.
    assert calls == [0.0, 5.0]


def test_a_chunk_past_the_limits_is_limited(gateway, model):
    def far(observation):
        chunks = hold(observation)
        return {name: (np.asarray(rows) + [1.5, 0, 0, 0, 0, 0, -1.0]).tolist() for name, rows in chunks.items()}

    gateway.chunk = far

    actions = _rows(model(_request(), session_id='a'))

    # The ramp holds each joint to 0.5 rad/s for the first 2 s, and the gripper closes by 0.05 per row.
    np.testing.assert_allclose(actions[0, [0, 6]], [0.5 / dream.FPS, 0.95])
    assert actions[:, 0].max() < 1.5


def test_a_replan_starts_the_ramp_again(gateway, model, tmp_path):
    def far(observation):
        chunks = hold(observation)
        return {name: (np.asarray(rows) + [1.5, 0, 0, 0, 0, 0, 0]).tolist() for name, rows in chunks.items()}

    gateway.chunk = far
    model(_request(), session_id='a')
    after_whole = _rows(model(_request(), session_id='a'))
    replan = _rows(model(_request(replan=True), session_id='a'))
    model.end_session('a')

    assert after_whole[0, 0] > 1.1 * 0.5 / dream.FPS
    assert replan[0, 0] == pytest.approx(0.5 / dream.FPS)
    assert _record(tmp_path, 'a')['replans'] == 1


def test_every_face_is_blurred_before_a_frame_leaves_the_server(model, gateway):
    # The detector finds the drawn face only at its own size.
    original = cv2.copyMakeBorder(_self_check_frame(), 0, 0, 120, 120, cv2.BORDER_REPLICATE)
    request = _request(frames=1)
    window = dream.FRAME_WINDOW.format(camera=dream.TOP_CAMERA)
    request[dream.FRAMES][window] = np.stack([cv2.cvtColor(original, cv2.COLOR_BGR2RGB)])

    model(request, session_id='a')

    sent = gateway.calls[-1]['body']['observation'][window][0]
    received = cv2.imdecode(np.frombuffer(base64.b64decode(sent), np.uint8), cv2.IMREAD_COLOR)
    # The eyes at (288, 170) and (352, 170) are dark pupils in the original, and blurred in what was sent.
    assert np.abs(received.astype(int) - original.astype(int))[150:190, 270:370].mean() > 20


def test_warm_up_asks_again_until_the_model_answers(gateway):
    gateway.statuses.extend([{'code': 'DA-2000', 'reason': 'pool_warming', 'retry_after_s': 0.01}] * 2)

    server._wait_until_warm(CONFIG, deadline_s=30.0)

    assert len(gateway.calls) == 3


def test_warm_up_raises_when_the_model_asks_to_wait_past_the_deadline(gateway):
    gateway.statuses.append({'code': 'DA-2000', 'reason': 'pool_warming', 'retry_after_s': 60.0})

    with pytest.raises(server.dream_client.DreamServerError):
        server._wait_until_warm(CONFIG, deadline_s=30.0)
    assert len(gateway.calls) == 1


def test_warm_up_asks_again_on_a_new_connection_when_the_gateway_closed_the_idle_one(gateway, monkeypatch):
    gateway.statuses.append({'code': 'DA-2000', 'reason': 'pool_warming', 'retry_after_s': 0.01})
    sleep = server.time.sleep

    def wait_then_close(seconds):
        sleep(seconds)
        _close_idle_connections(monkeypatch, times=1)

    monkeypatch.setattr(server, 'time', types.SimpleNamespace(monotonic=time.monotonic, sleep=wait_then_close))

    server._wait_until_warm(CONFIG, deadline_s=30.0)

    assert len(gateway.calls) == 2


def test_warm_up_asks_again_in_the_new_session_when_its_session_expired(gateway):
    gateway.statuses.extend([
        {'code': 'DA-2000', 'reason': 'pool_warming', 'retry_after_s': 0.01},
        {'code': 'DA-0001', 'reason': 'expired'},
    ])

    server._wait_until_warm(CONFIG, deadline_s=30.0)

    assert len(gateway.calls) == 3
    assert gateway.calls[-1]['body']['session_id'] != gateway.calls[-2]['body']['session_id']


def test_warm_up_asks_again_after_a_call_that_timed_out(gateway, monkeypatch):
    get_action = server.dream_client.DreamClient.get_action
    timed_out = [False]

    def first_times_out(self):
        if not timed_out[0]:
            timed_out[0] = True
            raise server.dream_client.DreamTimeout('no answer')
        return get_action(self)

    monkeypatch.setattr(server.dream_client.DreamClient, 'get_action', first_times_out)

    server._wait_until_warm(CONFIG, deadline_s=30.0)

    assert len(gateway.calls) == 1


def test_a_sessions_dir_under_the_home_directory_is_expanded(gateway, tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.chdir(tmp_path)

    built = server.dream_model.override(sessions_dir='~/records', timeout_ms=5000).instantiate()
    built.close()

    assert (tmp_path / 'records').is_dir() and not (tmp_path / '~').exists()


def test_the_pipeline_streams_at_five_hz_and_replans_on_error():
    deployment = server.pipeline.instantiate()
    layers = {layer['name']: layer['args'] for layer in deployment.local.to_spec()['seq'] if 'name' in layer}
    assert layers['periodic']['fps'] == 5
    assert deployment.compress_images is True
    assert set(stated_needs(deployment.meta()).observations) == set(CAMERAS)
    assert layers['trajectory_player']['replan_on_error'] is True


def _sample(level: int) -> dict:
    view = np.full((24, 32, 3), level, np.uint8)
    sample = dict.fromkeys((keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE), view)
    for arm in keys.BIMANUAL_ARMS:
        sample[keys.arm_channel(keys.ROBOT_STATE, arm) + keys.JOINTS_SUFFIX] = np.array(POSE)
        sample[keys.arm_channel(keys.GRIP, arm)] = 0.0
    return sample


class _UploadLog(server.DreamVideoModel):
    """A `DreamVideoModel` that keeps the sample index of each upload that it took, and of each upload that started a
    prediction that the client then polled for."""

    def __init__(self, predictor: server.Model):
        super().__init__(predictor)
        self.indices: list[int] = []
        self.started: list[int] = []
        self.polled: list[int] = []

    def __call__(self, obs, *, session_id):
        reply = super().__call__(obs, session_id=session_id)
        if obs.get(dream.READ_PREDICTION):
            self.polled.append(self.started[-1])
        else:
            self.indices.append(obs[policy_keys.SAMPLE_INDEX])
            if obs[dream.START_PREDICTION]:
                self.started.append(obs[policy_keys.SAMPLE_INDEX])
        return reply

    def took(self, index: int) -> bool:
        """Whether the server took the upload of ``index``, and the client polled for the prediction that it started."""
        return index in self.indices and (index not in self.started or index in self.polled)


def _send_until_uploaded(run, video: _UploadLog, sample: dict, index: int) -> list[dict]:
    """The commands of each step, as `run` sends `sample` at each tick until `video` took the upload of `index`."""
    # The stream skips a sample while the upload before it runs. A robot sends the sample again at the next tick.
    # The client polls only after it knows that the server took the upload that starts a prediction. Before that, it
    # skips the next sample, and nothing wakes the stream to send it again at the same sampling time.
    deadline = time.monotonic() + 5
    commands = []
    while True:
        commands.append(run.send(sample).commands)
        if video.took(index):
            return commands
        assert time.monotonic() < deadline
        time.sleep(1 / dream.FPS)


def test_periodic_camera_history_and_commands_round_trip_through_the_dream_sdk(
    start_server, model, gateway, tmp_path, statics
):
    predicting, release = threading.Event(), threading.Event()
    observations = []

    def predict(observation):
        if observation[dream.PROMPT].isdigit():
            observations.append(observation)
            if len(observations) == 1:
                predicting.set()
                assert release.wait(10)
        return hold(observation)

    gateway.chunk = predict
    video = _UploadLog(model)
    served = start_server(video, server.pipeline)
    wire, address = served.ws()
    clock = [0]
    runtime = Executor(lambda: clock[0], simulated=False, charge=InferenceCharge.WALL)
    run = start_policy(runtime, RemotePolicy(wire.NAME, address), offered=(*_sample(0), keys.TASK))
    session_id = statics[policy_keys.SESSION_ID]
    cameras = (keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE)
    commands = []
    try:
        deadline = time.monotonic() + 20
        tick = 0
        while len(observations) < 2 or not commands:
            assert time.monotonic() < deadline
            clock[0] = tick * 50_000_000
            index = tick // 4
            sample = _sample(0)
            sample[keys.TASK] = str(index)
            for camera, name in enumerate(cameras):
                sample[name] = np.full_like(sample[name], 10 * (index % 12) + 50 * camera)
            commands.extend(filter(None, _send_until_uploaded(run, video, sample, index)))
            if tick == 0:
                assert predicting.wait(10)
            time.sleep(1 / dream.FPS)
            if tick == 40:
                assert not commands
                release.set()
            tick += 1
    finally:
        release.set()
        run.close()
        runtime.close()

    first, second = observations[:2]
    assert first[dream.PROMPT] == '0'
    last = int(second[dream.PROMPT])
    assert last >= 10
    for camera, name in enumerate(dream.CAMERAS):
        field = dream.FRAME_WINDOW.format(camera=name)
        assert len(first[field]) == 1
        expected = [10 * (index % 12) + 50 * camera for index in range(last - 8, last + 1)]
        frames = [
            cv2.imdecode(np.frombuffer(base64.b64decode(jpeg), np.uint8), cv2.IMREAD_COLOR) for jpeg in second[field]
        ]
        assert all(frame.shape == (*reversed(dream.SENT_FRAME_SIZES[name]), 3) for frame in frames)
        np.testing.assert_allclose([frame.mean() for frame in frames], expected, atol=3)
    for arm in keys.BIMANUAL_ARMS:
        joints = commands[0][keys.arm_channel(keys.ROBOT_COMMAND, arm)]
        np.testing.assert_allclose(joints.positions, POSE)
        assert commands[0][keys.arm_channel(keys.TARGET_GRIP, arm)] == pytest.approx(0.0)
    assert len(_record(tmp_path, session_id)['calls']) >= 2


@pytest.mark.parametrize('missed_sample', [None, 5])
def test_video_keeps_arriving_while_dream_predicts_and_a_replan_discards_the_stale_chunk(
    start_server, missed_sample, statics
):
    started, release = threading.Event(), threading.Event()
    requests = []

    def predict(window, *, session_id):
        requests.append(window)
        if len(requests) == 1:
            started.set()
            assert release.wait(5)
        return [{keys.arm_channel(ACTION, arm): np.full(7, len(requests), dtype=float) for arm in keys.BIMANUAL_ARMS}]

    predictor = Mock(spec=server.Model, side_effect=predict)
    video = _UploadLog(predictor)
    deployment = server.pipeline.instantiate()
    predictor.meta.return_value = {}
    served = start_server(video, deployment)
    wire, address = served.ws()
    clock = [0]
    runtime = Executor(lambda: clock[0], simulated=False, charge=InferenceCharge.WALL)
    run = start_policy(runtime, RemotePolicy(wire.NAME, address), offered=(*_sample(0), policy_keys.REPLAN_NOW))
    session_id = statics[policy_keys.SESSION_ID]
    try:
        for index in range(13):
            if index == missed_sample:
                continue
            clock[0] = index * 200_000_000
            sample = {**_sample(index * 10), policy_keys.REPLAN_NOW: index == 4}
            assert not any(_send_until_uploaded(run, video, sample, index))
            if index == 0:
                assert started.wait(5)
        release.set()
        deadline = time.monotonic() + 5
        while not (actions := run.send(_sample(120)).commands):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        joints = actions[keys.arm_channel(keys.ROBOT_COMMAND, keys.LEFT_ARM)].positions
        np.testing.assert_array_equal(joints, np.full(6, 2))
        first, second = requests
        assert second[policy_keys.REPLAN_NOW]
        expected = [10 * (index - 1 if index == missed_sample else index) for index in range(4, 13)]
        for name in first[dream.FRAMES]:
            assert len(first[dream.FRAMES][name]) == 1
            levels = [frame.mean() for frame in second[dream.FRAMES][name]]
            np.testing.assert_allclose(levels, expected, atol=3)
    finally:
        release.set()
        run.close()
        runtime.close()
    predictor.end_session.assert_called_once_with(session_id)


def test_the_head_camera_reaches_dream_with_the_detail_of_the_size_that_it_plans_on(start_server):
    uploads = []

    class Uploads(server.DreamVideoModel):
        def __call__(self, obs, *, session_id):
            if not obs.get(dream.READ_PREDICTION):
                uploads.append(obs[dream.FRAMES])
            return super().__call__(obs, session_id=session_id)

    predictor = Mock(spec=server.Model, return_value=[])
    predictor.meta.return_value = {}
    wire, address = start_server(Uploads(predictor), server.pipeline).ws()
    sample = _sample(0)
    stripes = np.zeros((600, 960, 3), np.uint8)
    stripes[:, np.arange(960) // 3 % 2 == 1] = 255
    sample.update(dict.fromkeys(CAMERAS, stripes))
    runtime = Executor(lambda: 0, simulated=False, charge=InferenceCharge.WALL)
    run = start_policy(runtime, RemotePolicy(wire.NAME, address), offered=sample)
    try:
        deadline = time.monotonic() + 5
        while not uploads:
            assert time.monotonic() < deadline
            run.send(sample)
            time.sleep(0.01)
    finally:
        run.close()
        runtime.close()

    head = uploads[0][dream.FRAME_WINDOW.format(camera=dream.TOP_CAMERA)]
    sent = codecs.prepare_frame(head, crop_to_aspect=True, size=dream.HEAD_FRAME_SIZE)
    original = codecs.prepare_frame(stripes, crop_to_aspect=True, size=dream.HEAD_FRAME_SIZE)
    # Stripes of 3 pixels of a 960-pixel view are gone from a 320-pixel copy.
    assert np.ptp(original[180].astype(int), axis=0).min() > 100
    assert np.abs(sent.astype(int) - original.astype(int)).mean() < 20


def test_another_session_can_upload_while_a_closing_session_finishes_its_prediction(start_server, monkeypatch):
    predicting, closing, release = threading.Event(), threading.Event(), threading.Event()

    def predict(window, *, session_id):
        predicting.set()
        assert release.wait(10)
        return []

    predictor = Mock(spec=server.DreamModel, side_effect=predict)
    predictor.meta.return_value = {}
    model = server.DreamVideoModel(predictor)
    end_session = model.end_session

    def notify_close(session_id):
        closing.set()
        return end_session(session_id)

    monkeypatch.setattr(model, 'end_session', notify_close)
    served = start_server(model, server.pipeline)
    client = InferenceClient(*served.ws(), infer_timeout=5)
    first, other = client.new_session(), client.new_session()
    paths = [[key] for key in (keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE)]
    view = _sample(0)
    view.update({policy_keys.SAMPLE_INDEX: 0, dream.HEAD_VIEW: view[keys.EXTERIOR_IMAGE]})
    sample = EncodeVideo(paths, bitrate=500_000, fps=5).encode(view)

    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            assert first.infer({**sample, dream.START_PREDICTION: True}) is None
            assert predicting.wait(5)
            closed = worker.submit(first.close)
            assert closing.wait(5)
            assert other.infer(sample) is None
            assert not closed.done()
        finally:
            release.set()
            other.close()
        closed.result(timeout=5)
    predictor.end_session.assert_any_call(first.session_id)


@pytest.mark.parametrize('charge', [InferenceCharge.ZERO, InferenceCharge.SERVER])
def test_simulation_holds_until_dream_answers_without_another_camera_sample(start_server, charge):
    started, release = threading.Event(), threading.Event()

    def predict(obs, *, session_id):
        started.set()
        assert release.wait(5)
        return [{keys.arm_channel(ACTION, arm): np.ones(7) for arm in keys.BIMANUAL_ARMS}]

    predictor = Mock(spec=server.Model, side_effect=predict)
    predictor.meta.return_value = {}
    wire, address = start_server(server.DreamVideoModel(predictor), server.pipeline).ws()
    clock = [0]
    runtime = Executor(lambda: clock[0], simulated=True, charge=charge)
    run = start_policy(runtime, RemotePolicy(wire.NAME, address), offered=_sample(0))
    try:
        step = run.send(_sample(0))
        assert not step.commands
        assert started.wait(5)
        assert runtime.wait(timeout_sec=0.15).status is WaitStatus.TIMED_OUT
        release.set()
        result = runtime.wait(timeout_sec=5)
        if charge is InferenceCharge.SERVER:
            assert result.status is WaitStatus.CAN_ADVANCE
            clock[0] = 100_000_000
            assert not run.send(_sample(0)).commands
            clock[0] = 1_000_000_000
        else:
            assert result.status is WaitStatus.ANSWERS_READY
            assert result.wakes(step.wake)
        actions = run.send(_sample(0)).commands
        assert keys.arm_channel(keys.ROBOT_COMMAND, keys.LEFT_ARM) in actions
    finally:
        release.set()
        run.close()
        runtime.close()


@pytest.mark.parametrize('charge', [InferenceCharge.ZERO, InferenceCharge.SERVER])
def test_the_arm_plays_each_chunk_on_time_with_no_stop_between_chunks(charge):
    latency_ns, period_ns = 950_000_000, round(1e9 / dream.FPS)
    obs = _sample(0)
    with pimm.World(virtual_time=True) as world:
        runtime = Executor(world.clock.now_ns, simulated=True, charge=charge)
        chunk = []

        def upload(request):
            nonlocal chunk
            if request.get(dream.READ_PREDICTION):
                return chunk
            if request.get(dream.START_PREDICTION):
                observed_ns = request[policy_keys.OBS_TIME_NS]
                ahead = request[dream.ROWS_AHEAD]
                rows = range(ahead, min(ROWS, ahead + KEPT))
                chunk = [{ACTION: observed_ns + row * period_ns} for row in rows]
                chunk[0][dream.PREDICTION_SECONDS] = latency_ns / 1e9
            return None

        run = start_policy(runtime, server.pipeline.instantiate().local, upload, offered=obs)
        played = []
        try:
            for tick in range(600):
                world.clock.advance_to_ns(tick * period_ns)
                played.append((tick * period_ns, run.send(obs).commands.get(ACTION)))
                runtime.wait(timeout_sec=5)
        finally:
            run.close()
            runtime.close()

    first = next(index for index, (_, planned) in enumerate(played) if planned is not None)
    moving = [(now, planned) for now, planned in played[first:] if planned is not None]
    planned = [planned for _, planned in moving]
    assert planned == sorted(planned)
    # The first chunk starts when it comes, from an arm that held still. A later one starts on time.
    assert max(now - planned for now, planned in moving[KEPT:]) <= period_ns
    assert len(moving) / len(played[first:]) > 0.95
