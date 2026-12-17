"""Spirit client recipe, session settings and thin-server transport."""

import subprocess
import sys
import threading
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from positronic_model_server import serialization, server_wire, websocket_wire
from positronic_model_server.protocol import AUTH_HEADER, bearer
from positronic_model_server.server import ModelServer
from positronic_wire import websocket, wire

from positronic import geom
from positronic import keys as obs_keys
from positronic.cfg.hardware.roboarm import DROID_IMPEDANCE
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.models import DROID_EE_FRAME, GRIPPER_SITE, EEFrame
from positronic.offboard.client import InferenceClient
from positronic.policy import keys as policy_keys
from positronic.policy import spec
from positronic.vendors.spirit.serving import keys, recipe, server

_QUAT = geom.Rotation.Representation.QUAT
GRIP_POSE = np.array([0.5, -0.1, 0.3, 0.0, 1.0, 0.0, 0.0])


class NativePolicy:
    """Answers each call with the observed flange pose, moved along x by 1 cm per step, and a closed grip."""

    def __init__(self, chunk_size=16):
        self.chunk_size = chunk_size
        self.calls = []

    def predict(self, observation):
        self.calls.append(observation)
        pose = np.asarray(observation[keys.EE_POSE], dtype=np.float32)
        actions = np.tile(np.concatenate([pose, [1.0]]), (self.chunk_size, 1)).astype(np.float32)
        actions[:, 0] += 0.01 * np.arange(self.chunk_size)
        return actions

    def close(self):
        pass


def model(native=None):
    return server.SpiritModel(
        NativePolicy() if native is None else native, metadata={}, image_mappings=recipe.droid_cameras()
    )


def observation():
    return {
        obs_keys.EE_POSE: GRIP_POSE.astype(np.float32),
        obs_keys.GRIP: 0.25,
        obs_keys.TASK: 'Put the marker in the mug.',
        obs_keys.WRIST_IMAGE: np.full((720, 1280, 3), 20, np.uint8),
        obs_keys.EXTERIOR_IMAGE: np.full((720, 1280, 3), 60, np.uint8),
        obs_keys.EXTERIOR_IMAGE_2: np.full((720, 1280, 3), 100, np.uint8),
    }


def test_standalone_names_match_client_contract():
    for name in ('EE_POSE', 'GRIP', 'TASK', 'WRIST_IMAGE', 'EXTERIOR_IMAGE', 'EXTERIOR_IMAGE_2', 'ROBOT_COMMAND'):
        assert getattr(keys, name) == getattr(obs_keys, name)
    assert keys.TARGET_EE_POSE == obs_keys.TARGET_EE_POSE
    assert keys.TARGET_GRIP == obs_keys.TARGET_GRIP
    assert keys.GRIPPER_SITE == GRIPPER_SITE
    for name in ('ACTION_FPS', 'TYPE', 'CHECKPOINT_ID', 'JPEG_QUALITY', 'COMPRESS_IMAGES'):
        assert getattr(keys, name) == getattr(policy_keys, name)


def test_droid_control_mode():
    assert recipe.DROID_CONTROL_MODE == command.to_wire(DROID_IMPEDANCE)


def test_droid_frame():
    np.testing.assert_allclose(recipe.DROID_FRAME, DROID_EE_FRAME.as_vector(_QUAT))


def test_recipe_sends_flange_pose_and_views_and_returns_grip_point_targets():
    native = NativePolicy()
    served = model(native)
    session = served.prepare_session(served.parameters)
    stack = spec.from_spec(session.client_stack)
    codec = spec.from_spec(recipe.inference(recipe.droid_cameras()))
    encoded = serialization.deserialise(serialization.serialise(codec.encode(observation())))

    flange = geom.Transform3D.from_vector(GRIP_POSE, _QUAT) * DROID_EE_FRAME
    np.testing.assert_allclose(encoded[keys.EE_POSE], flange.as_vector(_QUAT), atol=1e-6)
    assert encoded[keys.GRIP] == 0.25
    assert encoded[keys.TASK] == 'Put the marker in the mug.'
    for name, value in ((keys.CAM_HIGH, 60), (keys.CAM_LEFT_WRIST, 20), (keys.CAM_RIGHT_WRIST, 100)):
        assert encoded[name].shape == (240, 320, 3)
        assert np.all(encoded[name] == value)
    frames = ee_frames(stack.meta())
    for name in (obs_keys.EE_POSE, obs_keys.TARGET_EE_POSE):
        assert frames[name] == EEFrame(site=GRIPPER_SITE, offset=DROID_EE_FRAME)

    result = codec.decode(session.infer(encoded))
    assert len(result) == 16
    for step in (0, 5):
        target = result[step][obs_keys.ROBOT_COMMAND]
        assert isinstance(target, command.CartesianPosition)
        assert target.mode == command.from_wire(recipe.DROID_CONTROL_MODE)
        moved = geom.Transform3D(np.array([0.01 * step, 0.0, 0.0])) * flange * DROID_EE_FRAME.inv
        np.testing.assert_allclose(target.pose.as_vector(_QUAT), moved.as_vector(_QUAT), atol=1e-6)
        assert result[step][obs_keys.TARGET_GRIP] == 1.0


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('horizon_sec', 0),
        ('horizon_sec', 'long'),
        ('jpeg_quality', 101),
        ('compress_images', 1),
        ('image_mappings', {}),
        ('image_mappings', {keys.CAM_HIGH: keys.EXTERIOR_IMAGE}),
    ],
)
def test_invalid_session_settings_fail(name, value):
    served = model()
    with pytest.raises(ValueError):
        served.prepare_session({**served.parameters, name: value})


def test_thin_server_round_trip():
    native = NativePolicy()
    served = ModelServer(lambda: model(native), auth_token='test-token')
    transport = websocket_wire.WebsocketWire(server_wire.ServedHostPort('127.0.0.1', 0))
    ready = threading.Event()
    thread = threading.Thread(target=served.serve, args=([transport], ready.set), daemon=True)
    thread.start()
    try:
        assert ready.wait(10)
        address = wire.HostPortAddress('127.0.0.1', transport.served_address.port, wire.SESSION_PATH, '')
        client = InferenceClient(websocket.WebsocketClientWire(), address, headers={AUTH_HEADER: bearer('test-token')})
        with closing(client.new_session()) as session:
            codec = spec.from_spec(recipe.inference(recipe.droid_cameras()))
            actions = codec.decode(session.infer(codec.encode(observation())))
            assert len(actions) == 16
            assert actions[4][obs_keys.TARGET_GRIP] == 1.0
    finally:
        served.shutdown()
        thread.join(10)
        assert not thread.is_alive()


def test_standalone_cli_imports_without_positronic_or_spirit():
    script = """
import importlib.abc
import sys
class ForbiddenImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'positronic', 'pimm', 'inference', 'frankarobot', 'model', 'torch'}:
            raise AssertionError(f'Standalone adapter imports {fullname}')
sys.meta_path.insert(0, ForbiddenImports())
sys.path.insert(0, sys.argv[1])
from serving import server
sys.argv = ['spirit_serving.server', 'droid', '--help']
server.main()
"""
    subprocess.run([sys.executable, '-I', '-c', script, str(Path(server.__file__).parents[1])], check=True)
