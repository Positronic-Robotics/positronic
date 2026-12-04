import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pos3
import pytest
from eval_vocabulary.episode import PolicyEnd
from websockets.exceptions import ConnectionClosedError
from websockets.frames import OP_PING
from websockets.sync.client import connect as websocket_connect
from websockets.sync.server import serve as websocket_serve

import pimm
from pimm.time import EMITTED_WORLD
from positronic import geom, keys
from positronic.cfg.eval import number_trials
from positronic.cfg.eval.sim import libero as libero_cfg
from positronic.cfg.eval.sim import positronic as native_cfg
from positronic.cfg.eval.sim import robolab as robolab_cfg
from positronic.cli.eval.run import main
from positronic.dataset import Episode
from positronic.dataset.image16 import Image16Signal
from positronic.dataset.local_dataset import DiskEpisode, LocalDataset, LocalDatasetWriter
from positronic.dataset.serializers import Serializers
from positronic.drivers.roboarm import command as roboarm_command
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.models import GRIPPER_SITE
from positronic.eval import InferenceCharge, Task
from positronic.eval import keys as eval_keys
from positronic.policy import Policy, Step
from positronic.policy.harness import Harness, Rollout
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.policy.sequential import Sequential
from positronic.policy.tests.test_harness import StubPolicy
from positronic.simulator.env_server import launcher, protocol
from positronic.simulator.env_server.adapter import EnvAdapter, WireCommandAdapter, _in_env_control_frame, _wire_command
from positronic.simulator.env_server.arm_observations import arm_observations
from positronic.simulator.env_server.client import _CLOSE_ACK_TIMEOUT, EnvConnection
from positronic.simulator.env_server.launcher import free_port, serve_subprocess
from positronic.simulator.env_server.proxy import EnvTask, RemoteEnvControlSystem, remote_embodiment
from positronic.simulator.env_server.server import EnvProtocol
from positronic.simulator.env_server.tests.conftest import serve_env
from positronic.simulator.env_server.tests.mujoco_env import (
    CAMERAS,
    SCENE_NAME,
    STACK_CUBES_INSTRUCTION,
    make_mujoco_env,
    remote_stack_cubes_eval,
)
from positronic.simulator.mujoco.sim import SCENE_XML, SIM_STATE, SIM_STATE_INTEGRATION
from positronic.simulator.mujoco_env import env as spec_env
from positronic.simulator.mujoco_env import mujoco_spec, scene
from positronic.simulator.mujoco_env.adapter import MujocoAdapter
from positronic.simulator.mujoco_env.tests import fakes
from positronic.simulator.mujoco_env.tests.fakes import FAKE, ONE_ARM, fake_env
from positronic.simulator.robolab.adapter import RobolabDroidAdapter
from positronic.simulator.robot_spec import engine_value, load
from positronic.tests.testing_coutils import drive_scheduler
from positronic.wire import wire_embodiment


class FakeRenderer:
    """Stand-in for ``mj.Renderer`` so the server (in a thread here) never touches a GL context."""

    def __init__(self, _model, *, height, width, max_geom=10000, font_scale=None):
        self.height = height
        self.width = width

    def update_scene(self, _data, camera=None):
        pass

    def render(self, out=None):
        if out is not None:
            out[:] = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            return None
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _fake_renderer(monkeypatch):
    monkeypatch.setenv('MUJOCO_GL', 'egl')
    monkeypatch.setattr('positronic.simulator.mujoco.sim.mj.Renderer', FakeRenderer)


def _assert_obs_equal(a: dict, b: dict) -> None:
    for key in ('q', 'dq', 'ee_pos', 'ee_quat'):
        np.testing.assert_array_equal(a[key], b[key])
    assert a['status'] == b['status']
    assert a['grip'] == b['grip']
    assert a['cameras'].keys() == b['cameras'].keys()
    for name in a['cameras']:
        np.testing.assert_array_equal(a['cameras'][name], b['cameras'][name])
    assert a[SIM_STATE].keys() == b[SIM_STATE].keys()
    for key in a[SIM_STATE]:
        np.testing.assert_array_equal(a[SIM_STATE][key], b[SIM_STATE][key])


@pytest.mark.timeout(30.0)
def test_serve_subprocess_reports_a_server_that_dies_before_binding():
    def spawn(host, port):
        return subprocess.Popen([sys.executable, '-c', 'raise SystemExit(3)'])

    with pytest.raises(RuntimeError, match='status 3'), serve_subprocess(spawn, 'localhost'):
        pass


# Binds its port once it reads a line on stdin, then listens until it is terminated.
_LISTEN_SCRIPT = (
    'import socket,sys,time\nsys.stdin.readline()\ns=socket.socket()\ns.bind(("localhost",int(sys.argv[1])))\n'
    's.listen()\ntime.sleep(30)'
)


def _spawn_unbound(host, port):
    return subprocess.Popen([sys.executable, '-c', _LISTEN_SCRIPT, str(port)], stdin=subprocess.PIPE, text=True)


def _let_bind(proc: subprocess.Popen) -> None:
    assert proc.stdin is not None
    proc.stdin.write('\n')
    proc.stdin.flush()


def _listening_spawn(host, port):
    proc = _spawn_unbound(host, port)
    _let_bind(proc)
    return proc


@pytest.mark.timeout(30.0)
def test_serve_subprocess_yields_once_the_port_accepts():
    with serve_subprocess(_listening_spawn, 'localhost') as (host, port):
        with socket.create_connection((host, port), timeout=1.0):
            pass


@pytest.mark.timeout(30.0)
def test_serve_subprocess_never_gives_the_port_of_a_server_that_has_not_bound_yet(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, '_PORT_LOCKS', tmp_path)
    starting: list[tuple[int, subprocess.Popen]] = []
    spawned, finished = threading.Event(), threading.Event()

    def spawn_unbound(host, port):
        proc = _spawn_unbound(host, port)
        starting.append((port, proc))
        spawned.set()
        return proc

    def first_launcher():
        with serve_subprocess(spawn_unbound, 'localhost'):
            finished.wait()

    first = threading.Thread(target=first_launcher, daemon=True)
    first.start()
    assert spawned.wait(10.0)
    first_port, first_server = starting[0]
    try:
        # The kernel gives the same free port again, as it can while the first server is still in its imports.
        given = iter([first_port])
        monkeypatch.setattr(launcher, 'free_port', lambda: next(given, None) or free_port())
        with serve_subprocess(_listening_spawn, 'localhost') as (_, port):
            assert port != first_port
    finally:
        finished.set()
        _let_bind(first_server)
        first.join(10.0)


@pytest.mark.timeout(30.0)
def test_serve_subprocess_gives_again_the_port_of_a_launcher_that_exited(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, '_PORT_LOCKS', tmp_path)
    port = free_port()
    monkeypatch.setattr(launcher, 'free_port', lambda: port)
    for _ in range(2):
        with serve_subprocess(_listening_spawn, 'localhost') as (_, given):
            assert given == port


@pytest.mark.timeout(60.0)
def test_transport_is_transparent(env_server):
    """The same seed and actions must yield identical raw observations in-process and over the socket."""
    host, port = env_server
    seed = 7

    direct = make_mujoco_env(list(CAMERAS.values()))
    direct_reset = protocol.slot_frame(direct.reset(seed), 0)
    base = np.asarray(direct_reset[protocol.FRAME_OBS]['q'])
    actions = [
        protocol.single_arm_action(
            {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: base + 0.03 * i}, 0.2 * (i % 2)
        )
        for i in range(1, 6)
    ]
    direct_steps = [protocol.slot_frame(direct.step({0: action}), 0) for action in actions]
    direct.close()

    conn = EnvConnection(host, port)
    socket_reset = conn.reset(seed)
    socket_steps = [conn.step(action) for action in actions]
    conn.close()

    assert direct_reset[protocol.FRAME_CONTROL_DT] == socket_reset[protocol.FRAME_CONTROL_DT]
    _assert_obs_equal(direct_reset[protocol.FRAME_OBS], socket_reset[protocol.FRAME_OBS])
    for direct_step, socket_step in zip(direct_steps, socket_steps, strict=True):
        _assert_obs_equal(direct_step[protocol.FRAME_OBS], socket_step[protocol.FRAME_OBS])
        assert direct_step[protocol.FRAME_DONE] == socket_step[protocol.FRAME_DONE]
        assert direct_step[protocol.FRAME_CONTROL_DT] == socket_step[protocol.FRAME_CONTROL_DT]


@pytest.mark.timeout(60.0)
def test_the_env_answers_its_own_task_list(env_server):
    """Unknown task specifications must reach the environment and return its errors."""
    host, port = env_server
    conn = EnvConnection(host, port)
    listed = [{'name': SCENE_NAME, protocol.TASK_INSTRUCTION: STACK_CUBES_INSTRUCTION}]
    assert conn.tasks({}) == listed
    assert conn.tasks({'task': SCENE_NAME}) == listed
    with pytest.raises(RuntimeError, match='nosuchscene'):
        conn.tasks({'task': 'nosuchscene'})
    conn.close()


def _assert_spec_obs_equal(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], dict):
            _assert_spec_obs_equal(a[key], b[key])
        else:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)


@pytest.mark.timeout(60.0)
def test_the_spec_env_gives_the_same_frames_in_process_and_over_the_socket(spec_env_server):
    host, port = spec_env_server
    token = {protocol.TOKEN_TASK: 'stack_cubes', spec_env.TOKEN_SEED: 7}
    command, grip = (keys.arm_channel(channel, keys.LEFT_ARM) for channel in (keys.ROBOT_COMMAND, keys.TARGET_GRIP))

    direct = fake_env()
    direct_reset = protocol.slot_frame(direct.reset(token), 0)
    base = np.asarray(direct_reset[protocol.FRAME_OBS][protocol.arm_channel(protocol.OBS_JOINT_POS, keys.LEFT_ARM)])
    actions = [
        {
            command: {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: base + 0.03 * i},
            grip: 0.2 * i,
        }
        for i in range(1, 6)
    ]
    direct_steps = [protocol.slot_frame(direct.step({0: action}), 0) for action in actions]
    direct.close()

    conn = EnvConnection(host, port)
    socket_reset = conn.reset(token)
    socket_steps = [conn.step(action) for action in actions]
    conn.close()

    assert direct_reset[protocol.FRAME_CONTROL_DT] == socket_reset[protocol.FRAME_CONTROL_DT]
    _assert_spec_obs_equal(direct_reset[protocol.FRAME_OBS], socket_reset[protocol.FRAME_OBS])
    for direct_step, socket_step in zip(direct_steps, socket_steps, strict=True):
        _assert_spec_obs_equal(direct_step[protocol.FRAME_OBS], socket_step[protocol.FRAME_OBS])
        assert direct_step[protocol.FRAME_DONE] == socket_step[protocol.FRAME_DONE]


@pytest.mark.timeout(60.0)
def test_the_spec_env_answers_its_own_task_list(spec_env_server):
    host, port = spec_env_server
    conn = EnvConnection(host, port)
    listed = [
        {spec_env.TASK_NAME: name, protocol.TASK_INSTRUCTION: task.instruction} for name, task in scene.TASKS.items()
    ]
    assert conn.tasks({}) == listed
    assert conn.tasks({spec_env.SELECT_TASKS: 'lift_cube'}) == listed[:1]
    with pytest.raises(RuntimeError, match='nosuchscene'):
        conn.tasks({spec_env.SELECT_TASKS: 'nosuchscene'})
    conn.close()


@contextmanager
def _mute_server():
    """Hold the socket open without answering requests, simulating a peer stuck in teardown."""
    host, port = 'localhost', free_port()
    release = threading.Event()

    def handler(connection):
        for _ in connection:
            release.wait(timeout=60.0)

    server = websocket_serve(handler, host, port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield host, port
    finally:
        release.set()
        server.shutdown()
        thread.join(timeout=5.0)


@pytest.mark.timeout(60.0)
def test_close_gives_up_on_a_peer_that_never_answers():
    with _mute_server() as (host, port):
        conn = EnvConnection(host, port)
        started = time.monotonic()
        conn.close()
        assert time.monotonic() - started < _CLOSE_ACK_TIMEOUT + 10.0


@pytest.mark.timeout(60.0)
def test_a_connection_negotiates_no_deflate_with_a_server_that_offers_it():
    """A stock websockets server offers permessage-deflate, and the env connection still opens uncompressed."""
    negotiated = []

    def handler(connection):
        negotiated.append(connection.protocol.extensions)
        for raw in connection:
            if protocol.Command(protocol.decode(raw)[protocol.CMD]) is protocol.Command.CLOSE:
                connection.send(protocol.encode({protocol.OK: True}))
                return

    host, port = 'localhost', free_port()
    with websocket_serve(handler, host, port) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        EnvConnection(host, port).close()
        server.shutdown()
    assert negotiated == [[]]


@pytest.mark.timeout(60.0)
def test_the_env_server_negotiates_no_deflate_with_a_client_that_offers_it():
    """A stock websockets client offers permessage-deflate, and the env server still answers uncompressed."""
    with serve_env(_CountdownEnv()) as (host, port), websocket_connect(f'ws://{host}:{port}/') as ws:
        assert ws.protocol.extensions == []


@contextmanager
def _serve_without_heartbeat(monkeypatch, answer_after: float | None):
    """Serve with PING frames dropped, answering each request after ``answer_after`` seconds (``None``: never).

    Yields the address and the list the dropped pings land in.
    """
    monkeypatch.setattr(
        'positronic.simulator.env_server.client.connect',
        partial(websocket_connect, ping_interval=0.01),  # EnvConnection states the ping timeout itself
    )
    ignored_pings = []
    release = threading.Event()

    def handler(connection):
        receive_frame = connection.protocol.recv_frame

        def ignore_ping(frame):
            if frame.opcode == OP_PING:
                ignored_pings.append(frame)
            else:
                receive_frame(frame)

        monkeypatch.setattr(connection.protocol, 'recv_frame', ignore_ping)
        for raw in connection:
            if protocol.Command(protocol.decode(raw)[protocol.CMD]) is protocol.Command.CLOSE:
                connection.send(protocol.encode({protocol.OK: True}))
                return
            if release.wait(timeout=answer_after):
                return
            connection.send(protocol.encode({protocol.FRAME_OBS: {'ready': True}}))

    host, port = 'localhost', free_port()
    with websocket_serve(handler, host, port) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield host, port, ignored_pings
        finally:
            release.set()
            server.shutdown()
            thread.join(timeout=2.0)


@pytest.fixture
def server_without_heartbeat(monkeypatch):
    with _serve_without_heartbeat(monkeypatch, answer_after=0.2) as served:
        yield served


@pytest.fixture
def mute_server_without_heartbeat(monkeypatch):
    """A request stays pending until the keepalive closes the connection: no answer can end it first."""
    with _serve_without_heartbeat(monkeypatch, answer_after=None) as served:
        yield served


@pytest.mark.timeout(10.0)
def test_scene_reset_survives_delayed_heartbeat_replies(server_without_heartbeat):
    host, port, ignored_pings = server_without_heartbeat
    conn = EnvConnection(host, port)
    try:
        assert conn.reset({}) == {protocol.FRAME_OBS: {'ready': True}}
        assert ignored_pings
    finally:
        conn.close()


@pytest.mark.timeout(10.0)
@pytest.mark.parametrize('command', [EnvConnection.tasks, EnvConnection.reset, EnvConnection.step])
def test_unanswered_heartbeat_closes_pending_requests(mute_server_without_heartbeat, command):
    host, port, ignored_pings = mute_server_without_heartbeat
    conn = EnvConnection(host, port, ping_timeout=0.02)
    try:
        with pytest.raises(ConnectionClosedError, match='keepalive ping timeout'):
            command(conn, {})
        assert ignored_pings
        with pytest.raises(ConnectionClosedError):
            conn.step({})
    finally:
        conn.close()


_HOLD = protocol.single_arm_action({protocol.COMMAND_TYPE: protocol.HOLD}, 0.0)


def _settle(env, action: dict, steps: int) -> np.ndarray:
    """Apply the action once, hold for ``steps`` ticks, and return the settled end-effector position."""
    out = protocol.slot_frame(env.step({0: action}), 0)
    for _ in range(steps):
        out = protocol.slot_frame(env.step({0: _HOLD}), 0)
    return np.asarray(out[protocol.FRAME_OBS]['ee_pos'])


class _CommandOnlyAdapter(WireCommandAdapter):
    """A ``WireCommandAdapter`` with only the command side."""

    def _reset_token(self, params: dict) -> None:
        return None

    def task_params(self, records):
        return []

    def observations(self, raw_obs):
        return {}

    def privileged(self, raw_obs):
        return {}

    def terminal(self, result):
        return None


def _two_arm_adapter() -> _CommandOnlyAdapter:
    return _CommandOnlyAdapter(dict.fromkeys(keys.BIMANUAL_ARMS, geom.Transform3D.identity))


class _ArmsAdapter(_CommandOnlyAdapter):
    """A ``_CommandOnlyAdapter`` that observes the arm state and the grip of each of its arms."""

    def observations(self, raw_obs):
        return arm_observations(raw_obs, self.arms, self.grip_arms, self._measure)


def _held(**channels) -> dict[str, pimm.Message | None]:
    """Command messages keyed by channel; ``None`` is a channel with nothing new."""
    return {name: (None if value is None else pimm.Message(value)) for name, value in channels.items()}


class TestChannelMapAction:
    """The action is a map from each command channel the adapter is handed to that channel's payload."""

    # rules-allow: hardcoded-keys — an assertion built with ``keys.arm_channel`` would test the derivation with itself

    def test_one_arm_maps_its_command_and_grip_channels(self):
        adapter = _CommandOnlyAdapter()
        action = adapter.action(_held(robot_command=roboarm_command.JointPosition(np.zeros(7)), target_grip=0.4))
        assert set(action) == {keys.ROBOT_COMMAND, keys.TARGET_GRIP}
        assert action[keys.ROBOT_COMMAND][protocol.COMMAND_TYPE] == protocol.JOINT_POS
        assert action[keys.TARGET_GRIP] == 0.4

    def test_each_channel_keys_the_map_by_its_own_name(self):
        adapter = _two_arm_adapter()
        commands = _held(**{
            'robot_command.left': roboarm_command.JointPosition(np.zeros(6)),
            'target_grip.left': 0.25,
            'robot_command.right': roboarm_command.CartesianPosition(geom.Transform3D.identity),
            'target_grip.right': 0.75,
        })
        action = adapter.action(commands)
        assert action['robot_command.left'][protocol.COMMAND_TYPE] == protocol.JOINT_POS
        assert action['target_grip.left'] == 0.25
        assert action['robot_command.right'][protocol.COMMAND_TYPE] == protocol.CARTESIAN
        assert action['target_grip.right'] == 0.75

    def test_a_channel_with_nothing_new_holds_open(self):
        adapter = _two_arm_adapter()
        commands = _held(**{
            'robot_command.left': roboarm_command.JointPosition(np.zeros(6)),
            'robot_command.right': None,
            'target_grip.right': None,
        })
        action = adapter.action(commands)
        assert action['robot_command.left'][protocol.COMMAND_TYPE] == protocol.JOINT_POS
        assert action['robot_command.right'][protocol.COMMAND_TYPE] == protocol.HOLD
        assert action['target_grip.right'] == 0.0

    def test_a_vector_on_a_non_robot_channel_passes_through(self):
        adapter = _CommandOnlyAdapter()
        action = adapter.action(_held(**{'hand_command.left': np.arange(16.0)}))
        np.testing.assert_array_equal(action['hand_command.left'], np.arange(16.0))

    def test_a_cartesian_delta_fires_once_on_its_own_channel_only(self):
        adapter = _two_arm_adapter()
        commands = _held(**{
            'robot_command.left': roboarm_command.CartesianDelta(geom.Transform3D(np.array([0.0, 0.0, 0.01]))),
            'robot_command.right': roboarm_command.JointPosition(np.zeros(6)),
        })
        action = adapter.action(commands)
        assert action['robot_command.left'][protocol.COMMAND_TYPE] == protocol.CARTESIAN_DELTA
        assert action['robot_command.right'][protocol.COMMAND_TYPE] == protocol.JOINT_POS
        action = adapter.action(_held(**{'robot_command.left': None, 'robot_command.right': None}))
        assert action['robot_command.left'][protocol.COMMAND_TYPE] == protocol.HOLD
        assert action['robot_command.right'][protocol.COMMAND_TYPE] == protocol.JOINT_POS


class TestSingleArm:
    """``single_arm`` is how a single-arm env reads the channel map it can act on."""

    def test_the_wire_names_mirror_the_positronic_keys(self):
        assert protocol.ROBOT_COMMAND == keys.ROBOT_COMMAND
        assert protocol.TARGET_GRIP == keys.TARGET_GRIP
        assert protocol.IMAGE_PREFIX == keys.IMAGE_PREFIX
        for arm in (keys.LEFT_ARM, None):
            assert protocol.arm_channel(protocol.ROBOT_COMMAND, arm) == keys.arm_channel(keys.ROBOT_COMMAND, arm)
        assert protocol.ROBOT_STATE == keys.ROBOT_STATE
        assert protocol.JOINTS_SUFFIX == keys.JOINTS_SUFFIX
        assert protocol.MOUNTS == eval_keys.MOUNTS
        assert protocol.DEPTH_SUFFIX == keys.DEPTH_SUFFIX
        assert protocol.INTRINSICS_SUFFIX == keys.INTRINSICS_SUFFIX
        assert protocol.POSE_SUFFIX == keys.POSE_SUFFIX
        assert protocol.CAMERA_EXTRA_SUFFIXES == keys.CAMERA_EXTRA_SUFFIXES

    def test_it_returns_the_two_channels(self):
        action = protocol.single_arm(protocol.single_arm_action({protocol.COMMAND_TYPE: protocol.HOLD}, 0.5))
        assert action[protocol.ROBOT_COMMAND][protocol.COMMAND_TYPE] == protocol.HOLD
        assert action[protocol.TARGET_GRIP] == 0.5

    def test_it_refuses_a_channel_a_single_arm_env_cannot_drive(self):
        two_armed = _two_arm_adapter().action(
            _held(**{
                'robot_command.left': roboarm_command.JointPosition(np.zeros(6)),
                'robot_command.right': roboarm_command.JointPosition(np.zeros(6)),
            })
        )
        with pytest.raises(ValueError, match='cannot act on channels'):
            protocol.single_arm(two_armed)


class _CameraExtrasAdapter(_CommandOnlyAdapter):
    """A ``_CommandOnlyAdapter`` that states ``camera_extras``."""

    def __init__(self, camera_extras):
        super().__init__()
        self._camera_extras = tuple(camera_extras)

    @property
    def camera_extras(self):
        return self._camera_extras


class TestRemoteEmbodimentChannels:
    """The embodiment names one set of channels per arm, and reports their signals as its static meta."""

    def _embodiment(self, arms: tuple[str | None, ...], grip_arms: tuple[str | None, ...] | None = None):
        adapter = _CommandOnlyAdapter(dict.fromkeys(arms, geom.Transform3D()), grip_arms)
        proxy = RemoteEnvControlSystem(adapter, nullcontext(('localhost', 0)))
        return remote_embodiment(proxy, {keys.EXTERIOR_IMAGE: 'cam'}, descriptor='remote.test')

    def test_each_pose_signal_sits_at_the_gripper_site(self):
        frames = ee_frames(self._embodiment(('left', 'right')).static_meta)

        assert len(frames) == 4
        assert {frame.site for frame in frames.values()} == {GRIPPER_SITE}

    def test_one_unnamed_arm_keeps_the_bare_names(self):
        embodiment = self._embodiment((None,))
        assert set(embodiment.commands) == {keys.ROBOT_COMMAND, keys.TARGET_GRIP}
        assert set(embodiment.observations) == {keys.ROBOT_STATE, keys.GRIP, keys.EXTERIOR_IMAGE}
        assert embodiment.static_meta[eval_keys.JOINT_SIGNALS] == [keys.JOINTS]
        assert embodiment.static_meta[eval_keys.POSE_SIGNALS] == [keys.EE_POSE, keys.TARGET_EE_POSE]

    def test_named_arms_suffix_every_channel_and_signal(self):
        embodiment = self._embodiment(('left', 'right'))
        assert set(embodiment.commands) == {
            'robot_command.left',
            'robot_command.right',
            'target_grip.left',
            'target_grip.right',
        }
        assert set(embodiment.observations) == {
            'robot_state.left',
            'robot_state.right',
            'grip.left',
            'grip.right',
            keys.EXTERIOR_IMAGE,
        }
        assert embodiment.static_meta[eval_keys.JOINT_SIGNALS] == ['robot_state.left.q', 'robot_state.right.q']
        assert embodiment.static_meta[eval_keys.POSE_SIGNALS] == [
            'robot_state.left.ee_pose',
            'robot_state.right.ee_pose',
            'robot_command.left.pose',
            'robot_command.right.pose',
        ]

    def test_an_arm_not_in_the_grip_arms_of_the_adapter_has_no_grip_observation_and_no_grip_command(self):
        embodiment = self._embodiment(('left', 'right'), grip_arms=('left',))
        assert set(embodiment.commands) == {'robot_command.left', 'robot_command.right', 'target_grip.left'}
        assert set(embodiment.observations) == {
            'robot_state.left',
            'robot_state.right',
            'grip.left',
            keys.EXTERIOR_IMAGE,
        }

    def test_the_embodiment_observes_the_depth_of_a_camera_as_an_image_and_its_pose_as_it_is(self):
        depth, pose = keys.EXTERIOR_IMAGE + keys.DEPTH_SUFFIX, keys.WRIST_IMAGE + keys.POSE_SUFFIX
        proxy = RemoteEnvControlSystem(_CameraExtrasAdapter((depth, pose)), nullcontext(('localhost', 0)))

        observations = remote_embodiment(proxy, {keys.EXTERIOR_IMAGE: 'cam'}, descriptor='remote.test').observations

        assert observations[depth].serializer is Serializers.camera_images
        assert observations[pose].serializer is None
        assert observations[depth].source is proxy.observations[depth]

    def test_an_adapter_with_no_extras_gives_the_embodiment_no_extra_observation(self):
        observations = self._embodiment((None,)).observations

        assert [key for key in observations if key.startswith(keys.IMAGE_PREFIX)] == [keys.EXTERIOR_IMAGE]

    @pytest.mark.parametrize('suffix', [keys.INTRINSICS_SUFFIX, '.normals'])
    def test_an_adapter_extra_that_a_camera_does_not_send_each_step_is_refused(self, suffix):
        adapter = _CameraExtrasAdapter((keys.EXTERIOR_IMAGE + suffix,))
        proxy = RemoteEnvControlSystem(adapter, nullcontext(('localhost', 0)))

        with pytest.raises(ValueError, match=f"'image.exterior{suffix}' is not a key that a camera sends beside its"):
            remote_embodiment(proxy, {keys.EXTERIOR_IMAGE: 'cam'}, descriptor='remote.test')

    def test_an_adapter_with_a_grip_arm_that_is_not_an_arm_is_refused(self):
        with pytest.raises(
            ValueError, match=r"grip_arms names \['middle'\], which are not in the arms \['left', 'right'\]"
        ):
            _CommandOnlyAdapter(dict.fromkeys(('left', 'right'), geom.Transform3D()), ('middle',))


def test_a_pinned_control_mode_rides_the_wire():
    """Control modes must pass through for the environment to interpret."""
    mode = roboarm_command.Impedance(kq=(40.0,) * 7, kqd=(4.0,) * 7, kx=(750.0,) * 6, kxd=(37.0,) * 6)
    wired = _wire_command(roboarm_command.JointPosition(np.zeros(7), mode=mode))
    assert wired[protocol.COMMAND_MODE] == roboarm_command.to_wire(mode)
    assert protocol.COMMAND_MODE not in _wire_command(roboarm_command.JointPosition(np.zeros(7)))


class TestEnvControlFrame:
    """Commands must target the frame the environment measures, even when it differs from the default."""

    frame = geom.Transform3D(np.array([0.0, 0.0, 0.1]), geom.Rotation.from_euler([0.0, 0.0, np.pi / 2]))
    measured = geom.Transform3D(np.array([0.5, 0.0, 0.4]), geom.Rotation.from_euler([np.pi, 0.1, 0.0]))
    rotmat = geom.Rotation.Representation.ROTATION_MATRIX

    def test_an_absolute_pose_arrives_in_the_env_frame(self):
        pose = geom.Transform3D(np.array([0.4, 0.1, 0.3]), geom.Rotation.from_euler([0.1, 0.2, 0.3]))
        wired = _wire_command(_in_env_control_frame(roboarm_command.CartesianPosition(pose), self.frame, None))
        np.testing.assert_allclose(wired[protocol.COMMAND_POSE], (pose * self.frame).as_vector(self.rotmat), atol=1e-12)

    def test_a_delta_already_in_the_env_frame_wires_bare(self):
        delta = geom.Transform3D(np.array([0.0, 0.0, 0.04]), geom.Rotation.identity)
        cmd = roboarm_command.CartesianDelta(delta, frame=self.frame)
        wired = _wire_command(_in_env_control_frame(cmd, self.frame, None))
        np.testing.assert_allclose(wired[protocol.COMMAND_DELTA], delta.as_vector(self.rotmat), atol=1e-12)

    def test_a_command_re_expressed_for_the_env_keeps_its_mode(self):
        mode = roboarm_command.Impedance(kq=(40.0,) * 7, kqd=(4.0,) * 7, kx=(750.0,) * 6, kxd=(37.0,) * 6)
        pose = geom.Transform3D(np.array([0.4, 0.1, 0.3]), geom.Rotation.identity)
        moved = _in_env_control_frame(roboarm_command.CartesianPosition(pose, mode=mode), self.frame, None)
        assert moved.mode == mode
        delta = _in_env_control_frame(roboarm_command.CartesianDelta(pose, mode=mode), self.frame, self.measured)
        assert delta.mode == mode

    def test_a_delta_outside_the_env_frame_is_refused_on_the_wire(self):
        """A delta needs the measured pose in its own frame, which the wire does not supply."""
        delta = geom.Transform3D(np.array([0.0, 0.0, 0.04]), geom.Rotation.identity)
        with pytest.raises(ValueError, match='control frame'):
            _wire_command(roboarm_command.CartesianDelta(delta, frame=self.frame))

    def test_a_delta_at_default_arrives_as_the_target_it_composes_at_the_measured_pose(self):
        delta = geom.Transform3D(np.array([0.01, -0.02, 0.03]), geom.Rotation.from_euler([0.0, 0.0, 0.2]))
        cmd = roboarm_command.CartesianDelta(delta)
        wired = _wire_command(_in_env_control_frame(cmd, self.frame, self.measured))
        expected = cmd.apply(self.measured * self.frame.inv) * self.frame
        assert wired[protocol.COMMAND_TYPE] == protocol.CARTESIAN
        np.testing.assert_allclose(wired[protocol.COMMAND_POSE], expected.as_vector(self.rotmat), atol=1e-12)

    def test_a_delta_at_default_before_any_measurement_is_refused(self):
        delta = geom.Transform3D(np.array([0.0, 0.0, 0.04]), geom.Rotation.identity)
        with pytest.raises(ValueError, match='measured pose'):
            _in_env_control_frame(roboarm_command.CartesianDelta(delta), self.frame, None)

    def test_a_one_arm_adapter_composes_a_delta_at_the_pose_its_observation_measured(self):
        adapter = RobolabDroidAdapter(camera_dict={})
        eef = geom.Transform3D(np.array([0.4, 0.1, 0.3]), geom.Rotation.from_euler([0.1, 0.2, 0.3]))
        adapter.observations({
            protocol.OBS_EEF_POS: eef.translation,
            protocol.OBS_EEF_QUAT: eef.rotation.as_quat,
            protocol.OBS_JOINT_POS: np.zeros(7),
            protocol.OBS_JOINT_VEL: np.zeros(7),
            protocol.OBS_GRIP: 0.0,
        })
        delta = geom.Transform3D(np.array([0.01, -0.02, 0.03]), geom.Rotation.from_euler([0.0, 0.0, 0.2]))
        cmd = roboarm_command.CartesianDelta(delta)

        wired = adapter.action({keys.ROBOT_COMMAND: pimm.Message(cmd)})[keys.ROBOT_COMMAND]

        expected = cmd.apply(eef * adapter.control_frame().inv) * adapter.control_frame()
        assert wired[protocol.COMMAND_TYPE] == protocol.CARTESIAN
        np.testing.assert_allclose(wired[protocol.COMMAND_POSE], expected.as_vector(self.rotmat), atol=1e-12)

    def test_robolab_reports_and_drives_the_same_frame(self):
        adapter = RobolabDroidAdapter(camera_dict={})
        eef = geom.Transform3D(np.array([0.4, 0.1, 0.3]), geom.Rotation.from_euler([0.1, 0.2, 0.3]))
        raw = {
            protocol.OBS_EEF_POS: eef.translation,
            protocol.OBS_EEF_QUAT: eef.rotation.as_quat,
            protocol.OBS_JOINT_POS: np.zeros(7),
            protocol.OBS_JOINT_VEL: np.zeros(7),
            protocol.OBS_GRIP: 0.0,
        }
        reported = adapter.observations(raw)[keys.ROBOT_STATE].ee_pose
        commanded = _in_env_control_frame(
            roboarm_command.CartesianPosition(reported), adapter.control_frame(), None
        ).pose
        np.testing.assert_allclose(commanded.as_vector(self.rotmat), eef.as_vector(self.rotmat), atol=1e-6)

    def _two_arms(self) -> _ArmsAdapter:
        """A two-arm adapter whose right arm has a control frame other than the left's."""
        right = geom.Transform3D(np.array([0.02, -0.03, 0.05]), geom.Rotation.from_euler([0.3, 0.0, -0.4]))
        return _ArmsAdapter({keys.LEFT_ARM: self.frame, keys.RIGHT_ARM: right})

    @staticmethod
    def _raw_arms(eef: dict[str, geom.Transform3D]) -> dict:
        raw = {}
        for arm, pose in eef.items():
            raw.update({
                protocol.arm_channel(protocol.OBS_EEF_POS, arm): pose.translation,
                protocol.arm_channel(protocol.OBS_EEF_QUAT, arm): pose.rotation.as_quat,
                protocol.arm_channel(protocol.OBS_JOINT_POS, arm): np.zeros(6),
                protocol.arm_channel(protocol.OBS_JOINT_VEL, arm): np.zeros(6),
                protocol.arm_channel(protocol.OBS_GRIP, arm): 0.0,
            })
        return raw

    def test_each_arm_composes_a_delta_at_the_pose_its_observation_measured_in_its_own_frame(self):
        adapter = self._two_arms()
        eef = {
            keys.LEFT_ARM: geom.Transform3D(np.array([0.4, 0.1, 0.3]), geom.Rotation.from_euler([0.1, 0.2, 0.3])),
            keys.RIGHT_ARM: geom.Transform3D(np.array([0.4, -0.2, 0.3]), geom.Rotation.from_euler([0.2, -0.1, 0.0])),
        }
        adapter.observations(self._raw_arms(eef))
        delta = geom.Transform3D(np.array([0.01, -0.02, 0.03]), geom.Rotation.from_euler([0.0, 0.0, 0.2]))
        cmd = roboarm_command.CartesianDelta(delta)
        channels = {arm: keys.arm_channel(keys.ROBOT_COMMAND, arm) for arm in keys.BIMANUAL_ARMS}

        action = adapter.action({channel: pimm.Message(cmd) for channel in channels.values()})

        assert not np.allclose(
            adapter.control_frame(keys.LEFT_ARM).as_matrix, adapter.control_frame(keys.RIGHT_ARM).as_matrix
        )
        for arm, channel in channels.items():
            frame = adapter.control_frame(arm)
            expected = cmd.apply(eef[arm] * frame.inv) * frame
            assert action[channel][protocol.COMMAND_TYPE] == protocol.CARTESIAN
            np.testing.assert_allclose(
                action[channel][protocol.COMMAND_POSE], expected.as_vector(self.rotmat), atol=1e-12
            )

    def test_each_arm_reports_and_drives_the_same_frame(self):
        adapter = self._two_arms()
        eef = geom.Transform3D(np.array([0.4, 0.1, 0.3]), geom.Rotation.from_euler([0.1, 0.2, 0.3]))
        obs = adapter.observations(self._raw_arms(dict.fromkeys(keys.BIMANUAL_ARMS, eef)))
        for arm in keys.BIMANUAL_ARMS:
            reported = obs[keys.arm_channel(keys.ROBOT_STATE, arm)].ee_pose
            commanded = _in_env_control_frame(
                roboarm_command.CartesianPosition(reported), adapter.control_frame(arm), None
            ).pose
            np.testing.assert_allclose(commanded.as_vector(self.rotmat), eef.as_vector(self.rotmat), atol=1e-6)

    def test_the_control_frame_of_an_arm_the_adapter_does_not_have_is_refused(self):
        with pytest.raises(
            ValueError, match=r"command channel 'robot_command.left'; the arms are None \(the arm of a one-arm robot\)"
        ):
            _CommandOnlyAdapter().control_frame(keys.LEFT_ARM)

    def _spec_raw_obs(self, eef: geom.Transform3D) -> dict:
        """A raw observation of the fake two-arm spec with ``eef`` as the pose of each arm."""
        cameras = {
            camera.wire: np.zeros((*reversed(camera.size), 3), np.uint8) for camera in load(FAKE).cameras.values()
        }
        return {**self._raw_arms(dict.fromkeys(keys.BIMANUAL_ARMS, eef)), **cameras}

    def test_a_spec_adapter_composes_a_delta_at_the_pose_its_observation_measured(self):
        adapter = MujocoAdapter(load(FAKE))
        eef = geom.Transform3D(np.array([0.4, 0.1, 0.3]), geom.Rotation.from_euler([0.1, 0.2, 0.3]))
        adapter.observations(self._spec_raw_obs(eef))
        delta = geom.Transform3D(np.array([0.01, -0.02, 0.03]), geom.Rotation.from_euler([0.0, 0.0, 0.2]))
        cmd = roboarm_command.CartesianDelta(delta)
        channel = keys.arm_channel(keys.ROBOT_COMMAND, keys.LEFT_ARM)

        wired = adapter.action({channel: pimm.Message(cmd)})[channel]

        frame = adapter.control_frame(keys.LEFT_ARM)
        assert not np.allclose(frame.as_matrix, np.eye(4)), 'the left arm of the fake spec has a control frame'
        expected = cmd.apply(eef * frame.inv) * frame
        assert wired[protocol.COMMAND_TYPE] == protocol.CARTESIAN
        np.testing.assert_allclose(wired[protocol.COMMAND_POSE], expected.as_vector(self.rotmat), atol=1e-12)

    def test_the_spec_adapter_reports_and_drives_the_same_frame(self):
        adapter = MujocoAdapter(load(FAKE))
        eef = geom.Transform3D(np.array([0.4, 0.1, 0.3]), geom.Rotation.from_euler([0.1, 0.2, 0.3]))
        obs = adapter.observations(self._spec_raw_obs(eef))
        for arm in keys.BIMANUAL_ARMS:
            reported = obs[keys.arm_channel(keys.ROBOT_STATE, arm)].ee_pose
            commanded = _in_env_control_frame(
                roboarm_command.CartesianPosition(reported), adapter.control_frame(arm), None
            ).pose
            np.testing.assert_allclose(commanded.as_vector(self.rotmat), eef.as_vector(self.rotmat), atol=1e-6)


class _ObservesThreeSteps(Policy):
    """Command nothing, and end after three observations."""

    def __init__(self):
        self.observations = []

    def run(self, runtime):
        self.observations.append((yield))
        while len(self.observations) < 3:
            self.observations.append((yield Step({}, runtime.time_ns + 20_000_000)))
        return PolicyEnd.COMPLETE


def _record_on_the_spec_env(name: Path, policy: Policy, tmp_path, camera_extras: tuple[str, ...] = ()):
    """The answer of one episode of ``policy`` on the MuJoCo env server of the spec ``name``, with the camera extras
    ``camera_extras``, recorded in ``tmp_path``."""
    spec = load(name)
    with serve_env(fake_env(name)) as address, pimm.World(virtual_time=True) as world:
        proxy = RemoteEnvControlSystem(MujocoAdapter(spec, camera_extras), nullcontext(address))
        cameras = {camera.wire: camera.wire for camera in spec.cameras.values()}
        embodiment = remote_embodiment(proxy, cameras, descriptor=engine_value(spec.descriptor, mujoco_spec.ENGINE))
        harness = Harness(embodiment)
        wire_embodiment(world, harness, embodiment)
        perform = world.pair(harness.perform_task)
        loop = world.start([harness, proxy])
        scene_args = {eval_keys.SCENE: {eval_keys.TASK: 'lift_cube', eval_keys.SEED: 3}}
        task = Task(scene.TASKS['lift_cube'].instruction, None, prepare_args=scene_args)
        answer = perform(Rollout(task, policy, LocalDatasetWriter(tmp_path)))
        try:
            for _ in range(1000):
                next(loop)
                if answer.done():
                    break
        finally:
            world.request_stop()
            list(loop)
    return answer


@pytest.mark.timeout(60.0)
def test_a_run_on_an_arm_with_no_grip_command_completes_with_no_grip_in_the_observations_or_the_record(tmp_path):
    policy = _ObservesThreeSteps()
    answer = _record_on_the_spec_env(ONE_ARM, policy, tmp_path)

    def grip_keys(names):
        return [name for name in names if name.split('.')[0] == keys.GRIP]

    assert answer.result()[eval_keys.TERMINATED] is True
    assert len(policy.observations) == 3
    for obs in policy.observations:
        assert keys.JOINTS in obs
        assert grip_keys(obs) == []
    episode = LocalDataset(tmp_path)[0]
    assert keys.JOINTS in episode.keys()
    assert grip_keys(episode.keys()) == []


@pytest.mark.timeout(60.0)
def test_the_record_keeps_the_depth_and_a_moving_pose_as_signals_and_the_intrinsics_and_a_fixed_pose_as_static_items(
    fake_renderer, tmp_path
):
    spec, policy = load(FAKE), _ObservesThreeSteps()
    exterior, wrist = spec.cameras['top_cam'], spec.cameras['left_wrist_cam']
    depth, pose = exterior.wire + keys.DEPTH_SUFFIX, wrist.wire + keys.POSE_SUFFIX
    expected_mm = np.full(tuple(reversed(exterior.size)), round(fakes.FakeRenderer.DEPTH_M * 1000), np.uint16)

    assert _record_on_the_spec_env(FAKE, policy, tmp_path, (depth, pose)).result()[eval_keys.TERMINATED] is True

    for obs in policy.observations:
        np.testing.assert_array_equal(obs[depth], expected_mm)
        assert obs[pose].shape == (7,)
    episode = LocalDataset(tmp_path)[0]
    assert isinstance(episode, DiskEpisode)
    assert isinstance(episode[depth], Image16Signal)
    assert len(episode[depth]) >= len(policy.observations)
    for image in episode[depth].values():
        np.testing.assert_array_equal(image, expected_mm)
    recorded = list(episode[pose].values())
    assert len(recorded) >= len(policy.observations)
    assert all(isinstance(value, np.ndarray) and value.shape == (7,) for value in recorded)
    np.testing.assert_array_equal(recorded[0], policy.observations[0][pose])
    for camera in (exterior, wrist):
        assert episode.static[camera.wire + keys.INTRINSICS_SUFFIX] == camera.intrinsics.model_dump()
    # top_cam is fixed, 1 m above root, with the axes of the world on the wire.
    fixed_pose = exterior.wire + keys.POSE_SUFFIX
    recorded_fixed = geom.Transform3D.from_vector(
        np.array(episode.static[fixed_pose]), geom.Rotation.Representation.QUAT
    )
    assert recorded_fixed == geom.Transform3D(np.array([0.3, 0.0, 1.2]), geom.Rotation.identity)
    assert fixed_pose not in episode.signals
    assert wrist.wire + keys.INTRINSICS_SUFFIX not in episode.signals


@pytest.mark.timeout(60.0)
def test_cartesian_delta_matches_absolute_target():
    """A one-shot delta must settle at the composed absolute target without accumulating on idle ticks.

    Comparing both paths cancels their shared actuator steady-state offset.
    """
    rotmat = geom.Rotation.Representation.ROTATION_MATRIX
    seed, settle = 11, 300
    lift = np.array([0.0, 0.0, 0.04])

    abs_env = make_mujoco_env(list(CAMERAS.values()))
    reset = protocol.slot_frame(abs_env.reset(seed), 0)
    ee0 = np.asarray(reset[protocol.FRAME_OBS]['ee_pos'])
    target = geom.Transform3D(ee0 + lift, geom.Rotation.from_quat(reset[protocol.FRAME_OBS]['ee_quat']))
    absolute = protocol.single_arm_action(
        {protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: target.as_vector(rotmat)}, 0.0
    )
    ee_abs = _settle(abs_env, absolute, settle)
    abs_env.close()

    delta_env = make_mujoco_env(list(CAMERAS.values()))
    delta_env.reset(seed)
    delta = geom.Transform3D(lift, geom.Rotation.identity)
    delta_action = protocol.single_arm_action(
        {protocol.COMMAND_TYPE: protocol.CARTESIAN_DELTA, protocol.COMMAND_DELTA: delta.as_vector(rotmat)}, 0.0
    )
    ee_delta = _settle(delta_env, delta_action, settle)
    ee_idle = _settle(delta_env, _HOLD, 50)  # the delta already fired; idling must not re-compose it
    delta_env.close()

    assert ee_delta[2] > ee0[2] + 0.01, 'the delta did not lift the arm'
    np.testing.assert_allclose(ee_delta, ee_abs, atol=1e-4)
    np.testing.assert_allclose(ee_idle, ee_delta, atol=1e-3)


_COUNTDOWN = 'countdown'


class _CountdownEnv(EnvProtocol):
    """Observe step counts starting at zero on reset; ``done_after=None`` never terminates."""

    def __init__(self, done_after: int | None = None, control_dt: float = 0.1):
        self._done_after = done_after
        self._control_dt = control_dt
        self._steps = 0

    def tasks(self, spec):
        selection = spec.get('task', _COUNTDOWN)
        names = [selection] if isinstance(selection, str) else list(selection)
        if any(name != _COUNTDOWN for name in names):
            raise ValueError(f'_CountdownEnv serves {_COUNTDOWN!r}, not {names}')
        return [{'name': name, protocol.TASK_INSTRUCTION: f'count down from {name}'} for name in names]

    def reset(self, token, slots=None):
        self._steps = 0
        meta = {'task': _COUNTDOWN}
        return {
            protocol.SLOTS: [{protocol.FRAME_OBS: {'q': np.full(7, self._steps, dtype=np.float64)}}],
            protocol.FRAME_META: meta,
            protocol.FRAME_ROBOT_META: {},
            protocol.FRAME_CONTROL_DT: self._control_dt,
        }

    def step(self, actions):
        self._steps += 1
        done = self._done_after is not None and self._steps >= self._done_after
        return {
            protocol.SLOTS: [
                {protocol.FRAME_OBS: {'q': np.full(7, self._steps, dtype=np.float64)}, protocol.FRAME_DONE: done}
            ],
            protocol.FRAME_CONTROL_DT: self._control_dt,
        }

    def close(self):
        pass


class _CountdownAdapter(EnvAdapter):
    @property
    def arms(self) -> tuple[str | None, ...]:
        return ()

    @property
    def grip_arms(self) -> tuple[str | None, ...]:
        return ()

    def task_params(self, records):
        return [{eval_keys.TASK: record['name']} for record in records]

    def reset_token(self, params):
        return params.get(eval_keys.SEED)

    def action(self, commands):
        return {}

    def observations(self, raw_obs):
        return {'value': raw_obs['q']}

    def privileged(self, raw_obs):
        return {}

    def terminal(self, result):
        return {eval_keys.SUCCESS: True} if result[protocol.FRAME_DONE] else None


@pytest.mark.timeout(60.0)
def test_the_proxy_connects_on_a_tasks_call_before_any_reset():
    """Task listing must start the server and leave the connection usable for reset."""
    with serve_env(_CountdownEnv()) as (host, port), pimm.World(virtual_time=True) as world:
        proxy = RemoteEnvControlSystem(_CountdownAdapter(), nullcontext((host, port)))
        obs_rx = world.pair(proxy.observations['value'])
        world.start([proxy])

        assert proxy.tasks({'task': _COUNTDOWN}) == [
            EnvTask(f'count down from {_COUNTDOWN}', {eval_keys.TASK: _COUNTDOWN})
        ]

        proxy.reset({eval_keys.SEED: 0})
        np.testing.assert_array_equal(obs_rx.value, np.zeros(7))


@pytest.mark.timeout(60.0)
def test_a_selection_naming_no_task_is_refused():
    """Reject empty task selections so zero-trial runs cannot appear successful."""
    with serve_env(_CountdownEnv()) as (host, port):
        proxy = RemoteEnvControlSystem(_CountdownAdapter(), nullcontext((host, port)))
        with pytest.raises(ValueError, match='no task'):
            proxy.tasks({'task': []})


@pytest.mark.timeout(60.0)
def test_a_refused_listing_stops_the_server_it_started():
    """Listing can fail before the scheduler starts, so cleanup cannot depend on its teardown."""
    with serve_env(_CountdownEnv()) as address:
        stopped = False

        @contextmanager
        def serve():
            nonlocal stopped
            try:
                yield address
            finally:
                stopped = True

        proxy = RemoteEnvControlSystem(_CountdownAdapter(), serve())
        with pytest.raises(RuntimeError, match='nosuchtask'):
            proxy.tasks({'task': 'nosuchtask'})
        assert stopped, 'the server stayed up with nobody left to stop it'


@pytest.mark.timeout(60.0)
def test_proxy_publishes_the_reset_frame_then_free_runs():
    """Reset must publish step zero and clear termination; active ticks advance physics without commands."""
    with serve_env(_CountdownEnv()) as (host, port), pimm.World(virtual_time=True) as world:
        proxy = RemoteEnvControlSystem(_CountdownAdapter(), nullcontext((host, port)))
        obs_rx = world.pair(proxy.observations['value'])
        done_rx = world.pair(proxy.done)

        scheduler = world.start([proxy])
        drive_scheduler(scheduler, steps=2)  # inactive: the proxy paces time without an env

        proxy.reset({eval_keys.SEED: 0})
        np.testing.assert_array_equal(obs_rx.read().data, np.zeros(7))
        assert done_rx.read().data == {}

        drive_scheduler(scheduler, steps=3)  # free-run: the env steps even with no command delivered
        assert obs_rx.read().data[0] >= 1


class _RefusingAdapter(_CountdownAdapter):
    def check_reset(self, params, frame):
        raise ValueError(f'the env answered seed {params.get(eval_keys.SEED)} with another judge')


@pytest.mark.timeout(60.0)
def test_a_reset_answer_that_the_adapter_refuses_fails_the_reset_and_publishes_nothing():
    with serve_env(_CountdownEnv()) as (host, port), pimm.World(virtual_time=True) as world:
        proxy = RemoteEnvControlSystem(_RefusingAdapter(), nullcontext((host, port)))
        obs_rx = world.pair(proxy.observations['value'])
        world.start([proxy])

        with pytest.raises(ValueError, match='another judge'):
            proxy.reset({eval_keys.SEED: 0})
        assert obs_rx.read() is None


class _RefusingSeedOneAdapter(_CountdownAdapter):
    def check_reset(self, params, frame):
        if params.get(eval_keys.SEED) == 1:
            raise ValueError('the env answered seed 1 with another judge')


@pytest.mark.timeout(60.0)
def test_a_refused_reset_during_a_live_trial_leaves_the_proxy_stepping_nothing():
    env = _CountdownEnv()
    with serve_env(env) as (host, port), pimm.World(virtual_time=True) as world:
        proxy = RemoteEnvControlSystem(_RefusingSeedOneAdapter(), nullcontext((host, port)))
        scheduler = world.start([proxy])

        proxy.reset({eval_keys.SEED: 0})
        drive_scheduler(scheduler, steps=3)
        assert env._steps >= 1

        with pytest.raises(ValueError, match='another judge'):
            proxy.reset({eval_keys.SEED: 1})
        drive_scheduler(scheduler, steps=3)
        assert env._steps == 0, 'the proxy stepped the scene of the refused reset'


@pytest.mark.timeout(60.0)
def test_an_env_that_keeps_the_listed_instruction_publishes_no_goal():
    with serve_env(_CountdownEnv()) as (host, port), pimm.World(virtual_time=True) as world:
        proxy = RemoteEnvControlSystem(_CountdownAdapter(), nullcontext((host, port)))
        goal_rx = world.pair(proxy.instruction)
        scheduler = world.start([proxy])

        proxy.reset({eval_keys.SEED: 0})
        drive_scheduler(scheduler, steps=4)
        assert goal_rx.read() is None


class _GoalPerStepEnv(_CountdownEnv):
    """Draws the goal ``reset`` at the reset and moves it to ``step <n>`` at each step, as a task with several
    targets in turn does."""

    def __init__(self):
        super().__init__()
        self.goals: list[str] = []

    def reset(self, token, slots=None):
        frame = super().reset(token)
        self.goals = ['reset']
        frame[protocol.SLOTS][0][protocol.FRAME_GOAL] = self.goals[-1]
        return frame

    def step(self, actions):
        frame = super().step(actions)
        self.goals.append(f'step {self._steps}')
        frame[protocol.SLOTS][0][protocol.FRAME_GOAL] = self.goals[-1]
        return frame


@pytest.mark.timeout(60.0)
def test_each_goal_the_env_reports_reaches_the_goal_signal():
    env = _GoalPerStepEnv()
    with serve_env(env) as (host, port), pimm.World(virtual_time=True) as world:
        proxy = RemoteEnvControlSystem(_CountdownAdapter(), nullcontext((host, port)))
        goal_rx = world.pair(proxy.instruction)
        scheduler = world.start([proxy])

        proxy.reset({eval_keys.SEED: 0})
        assert goal_rx.value == 'reset'
        drive_scheduler(scheduler, steps=4)
        assert len(env.goals) > 1
        assert goal_rx.value == env.goals[-1]


def test_the_canonical_contract_is_exactly_what_a_client_can_emit():
    pose = geom.Transform3D(np.zeros(3), geom.Rotation.identity)
    commands = [
        roboarm_command.CartesianPosition(pose),
        roboarm_command.CartesianDelta(pose),
        roboarm_command.JointPosition(np.zeros(7)),
        roboarm_command.JointDelta(np.zeros(7)),
        None,
    ]
    tags = {_wire_command(command)[protocol.COMMAND_TYPE] for command in commands}
    assert tags == set(protocol.CANONICAL_COMMAND_TYPES)


def test_every_sim_reports_an_arm_under_the_shared_wire_names():
    names = (
        protocol.OBS_JOINT_POS,
        protocol.OBS_JOINT_VEL,
        protocol.OBS_EEF_POS,
        protocol.OBS_EEF_QUAT,
        protocol.OBS_GRIP,
    )
    assert names == ('joint_pos', 'joint_vel', 'eef_pos', 'eef_quat', 'grip')


def test_the_task_metrics_keep_every_numeric_entry_as_a_suffixed_signal():
    signals = protocol.numeric_signals({
        'reward': 0.5,
        'success': False,
        'num_bottles_in_bin': 1,
        'bottle_in_bin_mask': [True, False, False],
    })

    assert signals['.reward'] == 0.5
    assert signals['.success'] == np.False_
    assert signals['.num_bottles_in_bin'] == 1
    assert np.array_equal(signals['.bottle_in_bin_mask'], [True, False, False])


def test_a_task_metric_with_rows_arrives_flat():
    signals = protocol.numeric_signals({'bottle_center_offsets': [[0.0, 0.0, 0.1], [0.0, 0.0, 0.2]]})

    assert np.array_equal(signals['.bottle_center_offsets'], [0.0, 0.0, 0.1, 0.0, 0.0, 0.2])


def test_the_task_metrics_drop_names_and_empty_lists():
    signals = protocol.numeric_signals({'bottles_in_bin': ['bottle_0'], 'bottle_names': [], 'reward': 1.0})

    assert set(signals) == {'.reward'}


@pytest.mark.timeout(60.0)
def test_remote_eval_runs_to_timeout_without_done(env_server, tmp_path):
    """A timed-out trial must record canonical signals without reporting termination or success."""
    host, port = env_server
    with pos3.mirror():
        ev = remote_stack_cubes_eval(host, port, camera_dict=CAMERAS)
        trial = number_trials([(replace(next(iter(ev.tasks())), timeout_sec=0.1), {eval_keys.SEED: 100})])[0]
        policy = StubPolicy(command=roboarm_command.JointPosition(np.zeros(7)), target_grip=0.0)
        main(policy=policy, evals=[replace(ev, tasks=partial(iter, [trial]))], output_dir=str(tmp_path))

    ds = LocalDataset(tmp_path)
    assert len(ds) == 1
    episode = ds[0]
    assert isinstance(episode, Episode)
    assert episode.static[eval_keys.TERMINATED] is False
    assert eval_keys.SUCCESS not in episode.static
    assert episode.static[eval_keys.UNIVERSE] == 'sim'
    assert episode.static[eval_keys.EMBODIMENT] == 'remote.mujoco.franka'
    assert episode.static[SCENE_XML].startswith('<mujoco')
    signals = episode.signals
    assert keys.EXTERIOR_IMAGE in signals
    assert keys.TARGET_JOINTS in signals
    assert SIM_STATE_INTEGRATION in signals


@pytest.mark.parametrize(
    'eval_cfg', [libero_cfg.spatial, robolab_cfg.benchmark, native_cfg.stack_cubes], ids=['libero', 'robolab', 'mujoco']
)
def test_every_sim_eval_publishes_the_shared_camera_keys(eval_cfg):
    """Shared camera names let the same policy codec serve different simulators."""
    observations = eval_cfg.instantiate().embodiment.observations
    assert {keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE} <= set(observations)


class _JointposChunks(Policy):
    """Encode ``chunk * 100 + step`` in grip values to identify executed actions in recordings."""

    def __init__(self, command: roboarm_command.CommandType, chunk_len: int, fps: float):
        self.command = command
        self.chunk_len = chunk_len
        self.fps = fps
        self.chunks = 0

    def run(self, runtime):
        return (
            yield from Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(self.fps)).run(
                runtime, self.infer
            )
        )

    def infer(self, obs):
        self.chunks += 1
        return [
            {keys.ROBOT_COMMAND: self.command, keys.TARGET_GRIP: self.chunks * 100.0 + i} for i in range(self.chunk_len)
        ]


@pytest.mark.timeout(60.0)
def test_full_chunk_executes_between_replans(env_server, tmp_path):
    """Every chunk action must execute, with a full control period for the final action.

    Replans must stay ``chunk_len`` control periods apart.
    """
    host, port = env_server
    control_dt = 0.02  # Policy cadence; the simulator integrates at a faster physics rate.

    chunk_len = 5
    raw = _JointposChunks(roboarm_command.JointPosition(np.zeros(7)), chunk_len, fps=1.0 / control_dt)
    policy = raw
    with pos3.mirror():
        ev = remote_stack_cubes_eval(host, port, camera_dict=CAMERAS)
        task = replace(next(iter(ev.tasks())), timeout_sec=20 * control_dt, inference_charge=InferenceCharge.NONE)
        trial = number_trials([(task, {eval_keys.SEED: 100})])[0]
        main(policy=policy, evals=[replace(ev, tasks=partial(iter, [trial]))], output_dir=str(tmp_path))

    grip = LocalDataset(tmp_path)[0].signals['target_grip']
    executed = [(float(value), ts[EMITTED_WORLD]) for value, ts in grip]
    values = [v for v, _ in executed]  # every sample is a chunk action: nothing else commands this channel
    complete_chunks = raw.chunks - 1  # the deadline cuts the last chunk short
    assert complete_chunks >= 2
    expected = [c * 100.0 + i for c in range(1, complete_chunks + 1) for i in range(chunk_len)]
    assert values[: len(expected)] == expected

    starts = [ts for v, ts in executed if v % 100 == 0]
    period_ns = chunk_len * control_dt * 1e9
    for earlier, later in zip(starts, starts[1:], strict=False):
        assert later - earlier == pytest.approx(period_ns, abs=period_ns / (2 * chunk_len))


@pytest.mark.timeout(60.0)
@pytest.mark.parametrize(
    'message',
    [
        {protocol.CMD: 'bogus'},
        {
            protocol.CMD: protocol.Command.STEP.value,
            protocol.ACTION: protocol.single_arm_action({protocol.COMMAND_TYPE: 'bogus'}, 0.0),
        },
    ],
)
def test_server_failure_crosses_as_error_frame(env_server, message):
    """Rejected commands must reach the client as errors while leaving the connection usable."""
    host, port = env_server
    conn = EnvConnection(host, port)
    conn.reset(7)
    with pytest.raises(RuntimeError, match='bogus'):
        conn._request(message)
    joints = {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: np.zeros(7)}
    assert protocol.FRAME_OBS in conn.step(protocol.single_arm_action(joints, 0.0))
    conn.close()
