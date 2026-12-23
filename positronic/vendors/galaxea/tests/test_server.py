import threading
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import msgpack
import numpy as np
import pytest
from positronic_model_server.serialization import deserialize
from websockets.sync.server import serve

from positronic import keys
from positronic.offboard.tests.deployment_snapshot import check_snapshots, snapshot, textured_frame
from positronic.policy import keys as policy_keys
from positronic.vendors.galaxea import codecs, protocol, server


@dataclass
class Backend:
    url: str = ''
    requests: list = field(default_factory=list)
    entered: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)
    metadata: dict = field(default_factory=lambda: {protocol.PROTOCOL: protocol.FULL_CHUNK_V1})
    response: dict = field(
        default_factory=lambda: protocol.chunk_response({
            protocol.RIGHT_ARM: np.arange(32 * 7).reshape(32, 7),
            protocol.RIGHT_GRIPPER: np.zeros((32, 1)),
        })
    )

    def start(self):
        pass

    def stop(self):
        pass

    def handle(self, connection):
        connection.send(msgpack.packb(self.metadata))
        for message in connection:
            self.requests.append(deserialize(message))
            self.entered.set()
            assert self.release.wait(5)
            connection.send(msgpack.packb(self.response))


@pytest.fixture
def backend():
    backend = Backend()
    backend.release.set()
    with serve(backend.handle, '127.0.0.1', 0) as websocket_server:
        backend.url = f'ws://127.0.0.1:{websocket_server.socket.getsockname()[1]}'
        thread = threading.Thread(target=websocket_server.serve_forever)
        thread.start()
        try:
            yield backend
        finally:
            backend.release.set()
            websocket_server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


def test_live_adapter_returns_full_chunk_and_converts_grip(backend):
    codec = codecs.droid()
    model = server.GalaxeaModel(backend, 5, {})
    infer = codec.wrap(partial(model, session_id='episode'))
    obs = {
        keys.JOINTS: np.zeros(7),
        keys.GRIP: 0.3,
        keys.EXTERIOR_IMAGE: np.zeros((2, 3, 3), dtype=np.uint8),
        keys.WRIST_IMAGE: np.zeros((2, 3, 3), dtype=np.uint8),
        keys.TASK: 'pick towel',
    }
    try:
        actions = infer(obs)
        assert len(actions) == 32
        np.testing.assert_array_equal(actions[15][keys.ROBOT_COMMAND].positions, np.arange(105, 112))
        assert all(step[keys.TARGET_GRIP] == 1 for step in actions)
        assert len(backend.requests) == 1
        np.testing.assert_allclose(backend.requests[0][protocol.STATE][protocol.RIGHT_GRIPPER], [0.7])
    finally:
        model.end_session('episode')
        model.close()


def test_stock_step_server_is_rejected(backend):
    backend.metadata = {'action_steps': 16}
    model = server.GalaxeaModel(backend, 5, {})
    with pytest.raises(ValueError, match='full-chunk backend'):
        model({}, session_id='episode')


@pytest.mark.parametrize('response', [{protocol.ERROR: 'missing arm'}, {protocol.ACTIONS: []}, {protocol.ACTIONS: [0]}])
def test_backend_errors_surface(backend, response):
    backend.response = response
    model = server.GalaxeaModel(backend, 5, {})
    try:
        with pytest.raises((RuntimeError, ValueError)):
            model({}, session_id='episode')
    finally:
        model.end_session('episode')
        model.close()


def test_ending_one_session_preserves_another_connection(backend):
    model = server.GalaxeaModel(backend, 5, {})
    try:
        model({}, session_id='first')
        model({}, session_id='second')
        second = model._connections['second']
        model.end_session('first')
        assert model._connections == {'second': second}
        assert len(model({}, session_id='second')) == 32
    finally:
        model.close()


def test_inference_timeout_closes_connection():
    class Connection:
        closed = False

        def send(self, data):
            pass

        def recv(self, timeout):
            raise TimeoutError('late response')

        def close(self):
            self.closed = True

    connection = Connection()
    with pytest.raises(TimeoutError):
        model = server.GalaxeaModel(Mock(), 1, {})
        model._connections['episode'] = connection
        model({}, session_id='episode')
    assert connection.closed


def test_vendor_codec_stays_on_server_side():
    pipeline = server.pipeline()
    local, remote_half = pipeline.local, pipeline.codec
    assert remote_half is not None
    assert 'DroidCodec' not in str(local.to_spec())
    assert (
        remote_half.encode({
            keys.JOINTS: np.zeros(7),
            keys.GRIP: 0,
            keys.EXTERIOR_IMAGE: np.zeros((1, 1, 3), dtype=np.uint8),
            keys.WRIST_IMAGE: np.zeros((1, 1, 3), dtype=np.uint8),
            keys.TASK: '',
        })[protocol.STATE][protocol.RIGHT_GRIPPER]
        == 1
    )


def test_model_load_failure_stops_child(monkeypatch):
    backend = Mock()
    backend.start.side_effect = RuntimeError('model failed to load')
    monkeypatch.setattr(server, '_BackendProcess', Mock(return_value=backend))
    with pytest.raises(RuntimeError, match='model failed to load'):
        server.galaxea_model()
    backend.stop.assert_called_once()


def test_loaded_policy_metadata_and_cleanup(tmp_path, monkeypatch):
    backend = Mock()
    monkeypatch.setattr(server, '_BackendProcess', Mock(return_value=backend))
    monkeypatch.setattr(server, 'warmup', Mock())
    checkpoint = tmp_path / 'model_state_dict.pt'
    policy = server.galaxea_model(checkpoint_path=str(checkpoint))
    assert policy.meta()[policy_keys.CHECKPOINT_PATH] == str(checkpoint)
    backend.start.assert_called_once_with()
    backend.stop.assert_not_called()
    policy.close()
    backend.stop.assert_called_once()


def test_the_load_runs_one_warm_inference_through_the_backend(backend, monkeypatch):
    monkeypatch.setattr(server, '_BackendProcess', Mock(return_value=backend))
    policy = server.galaxea_model()
    try:
        assert len(backend.requests) == 1
        assert backend.requests[0][protocol.EMBODIMENT_TYPE] == protocol.DROID_FRANKA
        assert len(backend.requests[0][protocol.STATE][protocol.RIGHT_ARM]) == protocol.RIGHT_ARM_WIDTH
        assert policy._connections == {}, 'the warm left its session open'
    finally:
        policy.close()


def test_a_warm_the_backend_refuses_fails_the_load_and_stops_the_child(backend, monkeypatch):
    backend.response = {protocol.ERROR: 'the model refused the observation'}
    backend.stop = Mock()
    monkeypatch.setattr(server, '_BackendProcess', Mock(return_value=backend))
    with pytest.raises(RuntimeError, match='refused the observation'):
        server.galaxea_model()
    backend.stop.assert_called_once()


def test_subprocess_preserves_venv_and_checkpoint_symlinks(tmp_path, monkeypatch):
    executable = tmp_path / 'python'
    executable.touch()
    interpreter = tmp_path / '.venv/bin/python'
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(executable)
    weights = tmp_path / 'blob'
    weights.touch()
    checkpoint = tmp_path / 'model_state_dict.pt'
    checkpoint.symlink_to(weights)
    popen = Mock()
    monkeypatch.setattr(server, 'subprocess', SimpleNamespace(Popen=popen))
    monkeypatch.setattr(server, 'wait_for_subprocess_ready', Mock())
    backend = server._BackendProcess(tmp_path, checkpoint, 'cuda', 0)
    backend.start()
    command = popen.call_args.args[0]
    assert command[0] == str(interpreter)
    assert command[command.index('--checkpoint') + 1] == str(checkpoint)
    assert popen.call_args.kwargs['cwd'] == tmp_path
    assert popen.call_args.kwargs['env'][server.VIRTUAL_ENV] == str(tmp_path / '.venv')
    backend.stop()
    popen.return_value.terminate.assert_called_once()
    popen.return_value.wait.assert_called_once_with(timeout=10)


def test_each_command_and_session_query_keeps_the_model_input_the_commands_and_the_metadata():
    sessions = {
        **{name: (name, {}) for name in server.COMMANDS},
        'every_setting': (
            'droid',
            {
                'codec.fps': 10,
                'codec.exterior_camera': keys.EXTERIOR_IMAGE_2,
                'codec.wrist_camera': keys.WRIST_LEFT_IMAGE,
                'codec.joint_key': 'other_joints',
                'codec.task_key': 'other_task',
                'execution_steps': 8,
            },
        ),
    }
    rng = np.random.default_rng(0)
    cameras = (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2, keys.WRIST_IMAGE, keys.WRIST_LEFT_IMAGE)
    obs = {
        keys.JOINTS: rng.uniform(-1, 1, 7),
        'other_joints': rng.uniform(-1, 1, 7),
        keys.GRIP: rng.uniform(),
        **{name: textured_frame(6, 9, seed) for seed, name in enumerate(cameras)},
        keys.TASK: 'pick up the towel',
        'other_task': 'fold the towel',
    }
    # The gripper is out of range, closed past the threshold, and partly open.
    output = [
        {protocol.RIGHT_ARM: rng.uniform(-1, 1, 7).tolist(), protocol.RIGHT_GRIPPER: [aperture]}
        for aperture in (-0.2, 1.3, 0.1, 0.437)
    ]

    check_snapshots(
        Path(__file__).with_name('deployments.json'),
        {
            name: snapshot(
                server.COMMANDS[command].kwargs['pipeline'].override_data(**query).instantiate(), obs, output
            )
            for name, (command, query) in sessions.items()
        },
    )
