"""The env server answers from an isolated interpreter whose packages a simulator's own venv pins."""

import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from websockets.sync.client import connect

from positronic import keys
from positronic.simulator.env_server import protocol, wire_values
from positronic.simulator.env_server.client import EnvConnection
from positronic.simulator.env_server.launcher import (
    PYTHONPATH_ENV,
    _await_bind,
    free_port,
    mujoco_server_env,
    terminate,
)
from positronic.simulator.mujoco_env import env as mujoco_env
from positronic.simulator.mujoco_env import launcher as mujoco_launcher
from positronic.simulator.mujoco_env import mujoco_spec, scene
from positronic.simulator.mujoco_env.launcher import SERVER_PATH, serve_mujoco, server_command
from positronic.simulator.mujoco_env.tests.fakes import FAKE
from positronic.simulator.robot_spec import arm_channels, load
from positronic.simulator.robot_spec.spec import DATA_SUFFIX, SpecError

_ENV_SERVER_DIR = Path(__file__).parents[1]

# The websockets that RoboLab's Isaac Lab venv resolves to.
_OLDEST_WEBSOCKETS = '12.0'

# Lists one task; each observation is the step count, and each episode ends at its second step.
_SERVE_ONE_TASK = """
import sys
import numpy as np
from protocol import FRAME_CONTROL_DT, FRAME_DONE, FRAME_META, FRAME_OBS, FRAME_ROBOT_META, SLOTS, TASK_INSTRUCTION
from server import EnvProtocol, EnvServer

class OneTask(EnvProtocol):
    def tasks(self, spec):
        return [{'name': 'idle', TASK_INSTRUCTION: 'wait'}]
    def reset(self, token, slots=None):
        self.steps = 0
        return {SLOTS: [{FRAME_OBS: 0}], FRAME_META: {}, FRAME_ROBOT_META: {}, FRAME_CONTROL_DT: 0.1}
    def step(self, actions):
        self.steps += 1
        slot = {FRAME_OBS: self.steps, FRAME_DONE: self.steps >= 2}
        return {SLOTS: [slot], FRAME_CONTROL_DT: 0.1}
    def close(self):
        pass

EnvServer(OneTask(), 'localhost', int(sys.argv[1])).serve_forever()
"""


@pytest.fixture
def uv() -> str:
    found = shutil.which('uv')
    assert found is not None, 'uv is not on PATH, and this test builds its interpreter with it'
    return found


# On a cold host the isolated `uv` environment installs its packages before the server binds.
BIND_DEADLINE_S = 300.0

# Longer than the bind deadline, so a slow start fails on that deadline and the test body still runs.
pytestmark = pytest.mark.timeout(BIND_DEADLINE_S + 60)


@pytest.fixture
def oldest_websockets_server_port(uv: str) -> Iterator[int]:
    """The port of an env server that runs on the oldest websockets that a simulator's venv carries."""
    port = free_port()
    command = [
        uv,
        'run',
        '--no-project',
        '--isolated',
        '--python',
        '3.11',
        '--with',
        f'websockets=={_OLDEST_WEBSOCKETS}',
        '--with',
        'msgpack',
        '--with',
        'numpy',
        'python',
        '-c',
        _SERVE_ONE_TASK,
        str(port),
    ]
    env = {**os.environ, PYTHONPATH_ENV: str(_ENV_SERVER_DIR)}
    server = subprocess.Popen(command, env=env)
    try:
        _await_bind(server, 'localhost', port, deadline=BIND_DEADLINE_S)
        yield port
    finally:
        terminate(server)


def test_a_server_on_the_oldest_websockets_answers_a_request(oldest_websockets_server_port):
    conn = EnvConnection('localhost', oldest_websockets_server_port)
    try:
        assert conn.tasks({}) == [{'name': 'idle', protocol.TASK_INSTRUCTION: 'wait'}]
    finally:
        conn.close()


def test_a_server_on_the_oldest_websockets_runs_an_episode_to_its_end(oldest_websockets_server_port):
    conn = EnvConnection('localhost', oldest_websockets_server_port)
    try:
        frames = [conn.reset(None), conn.step({}), conn.step({})]
    finally:
        conn.close()

    assert [frame[protocol.FRAME_OBS] for frame in frames] == [0, 1, 2]
    assert [frame.get(protocol.FRAME_DONE) for frame in frames] == [None, False, True]


def test_a_server_on_the_oldest_websockets_frees_the_slot_of_a_client_that_drops(oldest_websockets_server_port):
    """The client closes its socket with no close request, so only the server's own handling frees the slot."""
    with connect(f'ws://localhost:{oldest_websockets_server_port}/', compression=None) as dropped:
        dropped.send(protocol.encode({protocol.CMD: protocol.Command.RESET.value, protocol.TOKEN: None}))
        dropped.recv(timeout=10.0)

    deadline = time.monotonic() + 10.0
    while True:
        remaining = max(deadline - time.monotonic(), 0.0)
        conn = EnvConnection('localhost', oldest_websockets_server_port, connect_deadline=remaining)
        try:
            frame = conn.reset(None)
            break
        except RuntimeError:
            # The server frees the dropped slot after its handler returns, so a reset can still find it taken.
            if time.monotonic() >= deadline:
                raise
        finally:
            conn.close()
        time.sleep(0.1)

    assert frame[protocol.FRAME_OBS] == 0


# Opens a GL context with the backend that the server takes.
_OPENS_GL = 'import mujoco; mujoco.GLContext(8, 8).free()'


def _server_gl_opens() -> bool:
    probe = subprocess.run([sys.executable, '-c', _OPENS_GL], env=mujoco_server_env([]), capture_output=True)
    return probe.returncode == 0


# CI installs EGL on Linux, so there a server that cannot render fails its test. CGL needs an accelerated pixel format,
# which a Mac with no GPU, such as a GitHub macOS runner, does not give.
_RENDERS = pytest.mark.skipif(
    sys.platform == 'darwin' and not _server_gl_opens(), reason='the GL backend of the server opens no context here'
)


# Whether the interpreter of the server can import positronic.
_FINDS_POSITRONIC = "import importlib.util; print(importlib.util.find_spec('positronic') is not None)"


@_RENDERS
def test_the_mujoco_env_server_runs_a_spec_in_an_interpreter_without_positronic(uv, tmp_path):
    with serve_mujoco(FAKE) as (host, port):
        conn = EnvConnection(host, port)
        try:
            tasks = conn.tasks({})
            reset = conn.reset({protocol.TOKEN_TASK: 'lift_cube', mujoco_env.TOKEN_SEED: 3})
            step = conn.step({'target_grip.left': 1.0})
        finally:
            conn.close()

    assert [task[mujoco_env.TASK_NAME] for task in tasks] == list(scene.TASKS)
    expected = {'joint_pos.left', 'joint_pos.right', keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE}
    assert expected <= set(reset[protocol.FRAME_OBS])
    assert reset[protocol.FRAME_OBS][keys.EXTERIOR_IMAGE].shape == (48, 64, 3)
    assert step[protocol.FRAME_DONE] is False
    command = server_command(FAKE, 'localhost', 0)
    script = command.index(str(Path(mujoco_env.__file__)))
    isolated = subprocess.run(
        [*command[:script], '-c', _FINDS_POSITRONIC],
        env=mujoco_server_env(SERVER_PATH),
        cwd=tmp_path,  # `-c` puts the current directory on the path, and the server script does not
        capture_output=True,
        text=True,
        check=True,
    )
    assert isolated.stdout.strip() == 'False'


_ROOT = Path(__file__).resolve().parents[4]


@_RENDERS
@pytest.mark.parametrize('path', sorted((_ROOT / 'specs').glob(f'*/*{DATA_SUFFIX}')), ids=lambda path: path.parent.name)
def test_the_mujoco_env_server_serves_each_spec_file_of_the_repository(uv, path):
    spec = load(path)
    extras = wire_values.camera_extras(spec, mujoco_spec.ENGINE, None, mujoco_env.FIXED_LINKS)
    fixed = wire_values.fixed_cameras(spec, mujoco_spec.ENGINE, None, mujoco_env.FIXED_LINKS)
    with serve_mujoco(path) as (host, port):
        conn = EnvConnection(host, port)
        try:
            reset = conn.reset({
                protocol.TOKEN_TASK: 'lift_cube',
                mujoco_env.TOKEN_SEED: 3,
                protocol.TOKEN_EXTRAS: extras,
            })
            step = conn.step({arm.grip: 1.0 for arm in arm_channels(spec)})
        finally:
            conn.close()

    for frame in (reset, step):
        obs = frame[protocol.FRAME_OBS]
        images = {key for key in obs if key.startswith(protocol.IMAGE_PREFIX)}
        # An image of each camera, with the depth and the pose that the token asks for, and no other. The DROID spec has
        # no camera, so it serves no image: no source in positronic gives the values of the DROID cameras.
        assert images == {camera.wire for camera in spec.cameras.values()} | set(extras)
        for camera in spec.cameras.values():
            assert obs[camera.wire].shape == (camera.size[1], camera.size[0], 3)
            assert obs[camera.wire + protocol.DEPTH_SUFFIX].shape == (camera.size[1], camera.size[0])
            assert obs[camera.wire + protocol.DEPTH_SUFFIX].dtype == np.uint16
            if camera.wire not in fixed:
                assert obs[camera.wire + protocol.POSE_SUFFIX].shape == (7,)
    robot_meta = reset[protocol.FRAME_ROBOT_META]
    for camera in spec.cameras.values():
        assert robot_meta[camera.wire + protocol.INTRINSICS_SUFFIX] == camera.intrinsics.model_dump()
    assert {key for key in robot_meta if key.endswith(protocol.POSE_SUFFIX)} == {
        wire + protocol.POSE_SUFFIX for wire in fixed
    }
    for wire in fixed:
        assert np.shape(robot_meta[wire + protocol.POSE_SUFFIX]) == (7,)
    joints = {protocol.arm_channel(protocol.OBS_JOINT_POS, arm.channel_arm) for arm in arm_channels(spec)}
    assert joints <= set(step[protocol.FRAME_OBS])
    assert step[protocol.FRAME_DONE] is False


def test_the_mujoco_launch_refuses_a_spec_with_a_broken_mujoco_entry_before_it_spawns(tmp_path, monkeypatch):
    spawns = []
    monkeypatch.setattr(
        mujoco_launcher, 'subprocess', SimpleNamespace(Popen=lambda *args, **kwargs: spawns.append(args))
    )
    path = tmp_path / 'broken.robot.yaml'
    path.write_text(FAKE.read_text().replace('      target_grip.right: {actuator: fingers}\n', ''))

    with pytest.raises(SpecError) as error:
        serve_mujoco(path)

    assert error.value.problems == [
        "models.mujoco.commands['target_grip.right']: mujoco needs actuator for a grip command"
    ]
    assert spawns == []
