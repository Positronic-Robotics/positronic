import threading
import time
from typing import Any

import numpy as np
import pytest
from positronic_wire.websocket import WebsocketClientWire

from pimm.time import EMITTED_WORLD, RECEIVED_WORLD
from positronic import geom, keys
from positronic.dataset.episode import EpisodeContainer
from positronic.dataset.tests.utils import DummySignal
from positronic.dataset.vector import RECORDED_TIME
from positronic.drivers.camera import BASELINE, CAMERA_MATRIX, CAMERAS
from positronic.drivers.recording import HARNESS_WORLD
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, ee_frames_entry
from positronic.eval import keys as eval_keys
from positronic.offboard.replay_episode import NOT_RECORDED, play
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import Policy, PolicyCommandError, RemotePolicy, Sample
from positronic.policy import keys as policy_keys
from positronic.policy.base import (
    Answer,
    At,
    Capabilities,
    Obs,
    OnAnswer,
    PolicyEnd,
    PolicyGenerator,
    QueueFull,
    Runtime,
    Signature,
    Step,
    UnmetNeeds,
)
from positronic.policy.keys import OBS
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.policy.sequential import Sequential

TIMES_NS = [round(i * 0.1e9) for i in range(31)]
CHUNK = 3
FPS = 10


def _episode(
    timeline: str = HARNESS_WORLD, signals: dict[str, DummySignal] | None = None, static: dict[str, Any] | None = None
) -> EpisodeContainer:
    """A 3 s episode at 10 Hz: each joint holds ``t``, the pose is at ``t`` in x, and the recorded target is ``-t``.

    Each of ``signals`` adds a signal or takes the place of one. Each of ``static`` adds a static entry.
    """
    seconds = np.array(TIMES_NS) / 1e9

    def signal(values: list[Any]) -> DummySignal:
        return DummySignal(TIMES_NS, values, timelines=(timeline,))

    return EpisodeContainer({
        keys.JOINTS: signal([np.full(7, t) for t in seconds]),
        keys.EE_POSE: signal([np.array([t, 0, 0, 1, 0, 0, 0]) for t in seconds]),
        keys.GRIP: signal([0.5] * len(TIMES_NS)),
        keys.TARGET_JOINTS: signal([np.full(7, -t) for t in seconds]),
        keys.TARGET_GRIP: signal([1.0] * len(TIMES_NS)),
        **(signals or {}),
        **(static or {}),
        keys.TASK: 'Put the cup in the bowl',
        eval_keys.EMBODIMENT: 'test.franka',
        **ee_frames_entry({keys.EE_POSE: EEFrame(site=GRIPPER_SITE), keys.TARGET_EE_POSE: EEFrame(site=GRIPPER_SITE)}),
    })


class _Hold(Model):
    """Answers a chunk of joint targets equal to the joints it sees, and keeps each observation."""

    def __init__(self, extra: dict[str, Any] | None = None):
        self.seen: list[Obs] = []
        self._extra = extra or {}

    def __call__(self, obs: Obs, *, session_id: str) -> list[dict[str, Any]]:
        self.seen.append(obs)
        target = {keys.ROBOT_COMMAND: command.JointPosition(obs[keys.JOINTS]), keys.TARGET_GRIP: 1.0, **self._extra}
        return [target] * CHUNK

    def meta(self) -> dict[str, Any]:
        return {}


def _served(start_server, model: Model) -> RemotePolicy:
    served = start_server(model, PolicyDeployment(Sequential(TrajectoryPlayer(), ChunkedSchedule(fps=FPS))))
    return RemotePolicy(WebsocketClientWire.NAME, served.ws()[1])


@pytest.mark.parametrize('timeline', [HARNESS_WORLD, RECEIVED_WORLD, RECORDED_TIME])
def test_one_call_gets_the_recorded_observation_at_its_start_and_plays_its_chunk(start_server, timeline):
    model = _Hold()
    lines: list[str] = []

    assert play(_episode(timeline), _served(start_server, model), start_sec=1.0, calls=1, out=lines.append) == 1

    seen = model.seen[0]
    assert not seen.keys() & set(OBS.TIME_KEYS)
    np.testing.assert_allclose(seen[keys.JOINTS], np.full(7, 1.0))
    assert seen[keys.TASK] == 'Put the cup in the bowl'
    assert seen[keys.DESCRIPTOR] == 'test.franka'
    assert keys.EE_POSE not in seen
    assert sum(' robot_command = JointPosition' in line for line in lines) == CHUNK
    assert any(line.startswith('   1.000 s  recorded robot_command.joints = ') for line in lines)


@pytest.mark.parametrize('channel', ['unknown', keys.arm_channel(keys.TARGET_GRIP, keys.LEFT_ARM)])
def test_a_command_on_a_channel_the_episode_does_not_record_prints_with_a_mark(start_server, channel):
    lines: list[str] = []

    assert play(_episode(), _served(start_server, _Hold(extra={channel: 1.0})), calls=1, out=lines.append) == 1

    assert sum(line.endswith(f' s  {channel} = 1.0  {NOT_RECORDED}') for line in lines) == CHUNK
    assert sum(line.endswith(f' s  {keys.TARGET_GRIP} = 1.0') for line in lines) == CHUNK


class _Local(Policy):
    """A local policy that states ``frames``, answers ``commands`` and keeps the first three observations it gets.

    Each step submits ``calls`` calls that each read, 0.1 s after they start, whether the run is still open. A call
    that the runtime refuses, it skips.
    """

    def __init__(
        self, frames: dict[str, EEFrame] | None = None, commands: dict[str, Any] | None = None, calls: int = 0
    ):
        self.seen: list[Obs] = []
        self.open_in_calls: list[bool] = []
        self._frames = frames or {}
        self._commands = commands or {}
        self._calls = calls
        self._call_started = threading.Event()
        self._open = False

    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        self._open = True
        try:
            obs = yield Signature(optional=capabilities.observations, ee_frames=self._frames)
            while len(self.seen) < 3:
                self.seen.append(obs)
                for _ in range(self._calls):
                    try:
                        runtime.submit(self._read_open)
                    except QueueFull:
                        break
                    assert self._call_started.wait(5)
                obs = yield Step(self._commands, At(obs[OBS.TIME_NS] + round(1e9 / FPS)))
            return PolicyEnd.COMPLETE
        finally:
            self._open = False

    def _read_open(self) -> None:
        self._call_started.set()
        time.sleep(0.1)
        self.open_in_calls.append(self._open)


def test_a_policy_that_states_the_frame_of_the_pose_gets_the_pose():
    policy = _Local(frames={keys.EE_POSE: EEFrame(site=GRIPPER_SITE)})

    play(_episode(), policy, out=lambda _: None)

    assert [obs[OBS.TIME_NS] for obs in policy.seen] == TIMES_NS[:3]
    assert [obs[OBS.TICK] for obs in policy.seen] == [0, 1, 2]
    np.testing.assert_allclose(policy.seen[2][keys.EE_POSE], [0.2, 0, 0, 1, 0, 0, 0])


BOX = {
    roboarm_keys.BOUNDS_HASH: 'deadbeefdeadbeef',
    roboarm_keys.BOUNDS_BASE_POSE: np.eye(4).tolist(),
    roboarm_keys.BOUNDS_SIDES: [
        {
            roboarm_keys.SIDE_NAME: 'desk',
            roboarm_keys.SIDE_KIND: 'surface',
            roboarm_keys.SIDE_NORMAL: [0.0, 0.0, 1.0],
            roboarm_keys.SIDE_OFFSET: -0.015,
            roboarm_keys.SIDE_PAD_ALLOWANCE: 0.004,
            roboarm_keys.SIDE_RIGID_ALLOWANCE: -0.01,
        }
    ],
}


def test_the_replay_of_an_episode_with_a_box_gives_the_policy_the_box_of_its_static_meta():
    policy = _Local()

    play(_episode(static={roboarm_keys.WORKSPACE_BOUNDS: {keys.JOINTS: BOX}}), policy, out=lambda _: None)

    assert [obs[roboarm_keys.WORKSPACE_BOUNDS] for obs in policy.seen] == [{keys.JOINTS: BOX}] * 3


def test_the_replay_of_an_episode_with_no_box_gives_the_policy_no_box():
    policy = _Local()

    play(_episode(), policy, out=lambda _: None)

    assert [roboarm_keys.WORKSPACE_BOUNDS in obs for obs in policy.seen] == [False] * 3


def test_the_replay_gives_the_policy_the_meta_of_each_camera_of_its_static_meta_under_its_camera_meta_key():
    policy = _Local()
    meta = {
        keys.EXTERIOR_IMAGE: {
            CAMERA_MATRIX: [[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]],
            BASELINE: 0.12,
        },
        keys.WRIST_IMAGE: {BASELINE: 0.063},
    }

    play(_episode(static={CAMERAS: meta}), policy, out=lambda _: None)

    assert [
        {name: obs[keys.camera_meta_of(name)] for name in meta if keys.camera_meta_of(name) in obs}
        for obs in policy.seen
    ] == [meta] * 3


def test_a_policy_that_states_another_site_than_the_recording_raises():
    with pytest.raises(ValueError, match='site the rig does not report'):
        play(_episode(), _Local(frames={keys.EE_POSE: EEFrame(site='other_site')}), out=lambda _: None)


def test_a_pose_command_whose_frame_the_policy_does_not_state_raises():
    policy = _Local(commands={keys.ROBOT_COMMAND: command.CartesianPosition(geom.Transform3D())})

    with pytest.raises(PolicyCommandError, match='states no'):
        play(_episode(), policy, out=lambda _: None)


def test_a_call_open_when_the_play_stops_ends_before_the_run_closes():
    policy = _Local(calls=2)

    assert play(_episode(), policy, calls=1, out=lambda _: None) == 0

    assert policy.open_in_calls == [True]


class _Prefetches(Policy):
    """A policy that submits its next call in the step that reads an answer, as a schedule with a full lead does.

    It counts the calls that the runtime takes. With ``skips_refused``, it skips a call that the runtime refuses, as a
    schedule does.
    """

    def __init__(self, skips_refused: bool = True):
        self.submitted = 0
        self._skips_refused = skips_refused

    def meta(self) -> dict[str, Any]:
        return {}

    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        answer: Answer[None] | None = None
        obs = yield
        while True:
            if answer is None or answer.done():
                if answer is not None:
                    answer.result()
                try:
                    answer = runtime.submit(lambda: None)
                    self.submitted += 1
                except QueueFull:
                    if not self._skips_refused:
                        raise
                    answer = None
            obs = yield Step({}, At(obs[OBS.TIME_NS] + round(1e9 / FPS)))


def test_a_policy_that_prefetches_past_the_call_limit_submits_no_extra_call():
    policy = _Prefetches()

    assert play(_episode(), policy, calls=1, out=lambda _: None) == 1

    assert policy.submitted == 1


def test_a_policy_that_raises_on_a_refused_call_stops_the_play():
    policy = _Prefetches(skips_refused=False)

    assert play(_episode(), policy, calls=1, out=lambda _: None) == 1

    assert policy.submitted == 1


class _SubmitsAsItStarts(Policy):
    """A policy that submits ``calls`` calls as it starts, before its first observation, and skips no refused call."""

    def __init__(self, calls: int):
        self.submitted = 0
        self._calls = calls

    def meta(self) -> dict[str, Any]:
        return {}

    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        for _ in range(self._calls):
            runtime.submit(lambda: None)
            self.submitted += 1
        obs = yield
        while True:
            obs = yield Step({}, At(obs[OBS.TIME_NS] + round(1e9 / FPS)))


@pytest.mark.parametrize('calls', [0, 1])
def test_a_policy_that_submits_past_the_call_limit_as_it_starts_stops_the_play(calls):
    policy = _SubmitsAsItStarts(calls + 1)

    assert play(_episode(), policy, calls=calls, out=lambda _: None) == 0

    assert policy.submitted == calls


def test_a_negative_call_limit_raises():
    with pytest.raises(ValueError, match='calls'):
        play(_episode(), _SubmitsAsItStarts(0), calls=-1, out=lambda _: None)


def test_a_start_before_the_first_observation_raises():
    policy = _KeepsEachStep()

    with pytest.raises(ValueError, match='start_sec'):
        play(_episode(), policy, start_sec=-1.0, out=lambda _: None)

    assert policy.seen == []


class _FailsToStart(Policy):
    """A policy that submits a call as it starts, and then raises before its first observation."""

    def __init__(self):
        self.call_ended = threading.Event()
        self._call_started = threading.Event()

    def meta(self) -> dict[str, Any]:
        return {}

    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        runtime.submit(self._call)
        assert self._call_started.wait(5)
        raise RuntimeError('the policy fails to start')
        yield

    def _call(self) -> None:
        self._call_started.set()
        time.sleep(0.1)
        self.call_ended.set()


def test_a_call_of_a_policy_that_fails_to_start_ends_before_the_play_raises():
    policy = _FailsToStart()

    with pytest.raises(RuntimeError, match='fails to start'):
        play(_episode(), policy, out=lambda _: None)

    assert policy.call_ended.is_set()


def test_replay_counts_unrequested_answers_without_advancing_the_policy_early():
    seen = []

    class Waiting(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield
            answer = runtime.submit(lambda: 42)
            obs = yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))
            seen.append((obs[OBS.TIME_NS], answer.done()))
            obs = yield Step({}, OnAnswer(answer))
            seen.append((obs[OBS.TIME_NS], answer.done()))
            assert answer.result() == 42
            return PolicyEnd.COMPLETE

    assert play(_episode(), Waiting(), out=lambda _: None) == 1
    assert seen == [(100_000_000, True), (100_000_000, True)]


class _AsksToResumeLate(Policy):
    """A policy that asks to resume 2 s after each observation, and keeps the joints it sees."""

    def __init__(self):
        self.seen_joints: list[float] = []

    def meta(self) -> dict[str, Any]:
        return {}

    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        obs = yield
        while True:
            self.seen_joints.append(float(obs[keys.JOINTS][0]))
            obs = yield Step({}, At(obs[OBS.TIME_NS] + round(2e9)))


def test_a_late_resume_reads_the_episode_at_most_one_second_apart():
    policy = _AsksToResumeLate()

    play(_episode(), policy, out=lambda _: None)

    np.testing.assert_allclose(policy.seen_joints, [0.0, 1.0, 2.0, 3.0])


class _ReturnsNone(Policy):
    """A policy whose run returns ``None`` in place of a ``PolicyEnd`` after its first observation."""

    def meta(self) -> dict[str, Any]:
        return {}

    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        obs = yield
        obs = yield Step({}, At(obs[OBS.TIME_NS] + round(1e9 / FPS)))
        not_an_end: Any = None
        return not_an_end


def test_a_run_that_returns_no_policy_end_raises():
    with pytest.raises(ValueError, match='not a PolicyEnd'):
        play(_episode(), _ReturnsNone(), out=lambda _: None)


class _KeepsEachStep(Policy):
    """Keep the joints, grip and observation keys once per second."""

    def __init__(self):
        self.seen: list[tuple[float, float]] = []
        self.names: list[set[str]] = []

    def meta(self) -> dict[str, Any]:
        return {}

    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        self.offered = capabilities.observations
        obs = yield
        while True:
            self.seen.append((float(obs[keys.JOINTS][0]), float(obs[keys.GRIP])))
            self.names.append(set(obs))
            obs = yield Step({}, At(obs[OBS.TIME_NS] + round(1e9)))


def test_a_stream_that_stops_early_keeps_its_last_value_until_the_episode_ends():
    grip_to_1_sec = DummySignal(TIMES_NS[:11], [t / 1e9 for t in TIMES_NS[:11]], timelines=(HARNESS_WORLD,))
    policy = _KeepsEachStep()

    play(_episode(signals={keys.GRIP: grip_to_1_sec}), policy, out=lambda _: None)

    assert policy.seen == [(0.0, 0.0), (1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]


def _frames(times_ns: list[int]) -> DummySignal:
    return DummySignal(times_ns, [np.zeros((2, 2, 3), dtype=np.uint8)] * len(times_ns), timelines=(HARNESS_WORLD,))


def test_replay_selects_by_harness_time_but_keeps_emission_and_receipt_of_each_delivery():
    grip = DummySignal(
        [[0, 0, 0], [15, 23, 150_000_000]], [0.2, 0.8], timelines=(EMITTED_WORLD, RECEIVED_WORLD, HARNESS_WORLD)
    )
    policy = _Local()
    play(_episode(signals={keys.GRIP: grip}), policy, out=lambda _: None)
    assert [obs[keys.GRIP] for obs in policy.seen] == [Sample(0.2, 0, 0), Sample(0.2, 0, 0), Sample(0.8, 15, 23)]
    assert all(not isinstance(obs[keys.JOINTS], Sample) for obs in policy.seen)


def test_replay_on_receipt_time_does_not_invent_an_emission():
    policy = _Local()
    play(_episode(RECEIVED_WORLD), policy, out=lambda _: None)
    assert [obs[keys.GRIP] for obs in policy.seen] == [Sample(0.5, None, t) for t in TIMES_NS[:3]]


def test_replay_on_recording_time_does_not_mix_world_timestamps_into_the_episode_clock():
    grip = DummySignal([[0, 100, 200]], [0.5], timelines=(RECORDED_TIME, EMITTED_WORLD, RECEIVED_WORLD))
    policy = _Local()
    play(_episode(RECORDED_TIME, signals={keys.GRIP: grip}), policy, out=lambda _: None)
    assert [obs[keys.GRIP] for obs in policy.seen] == [0.5] * 3


def _depth(times_ns: list[int]) -> DummySignal:
    return DummySignal(times_ns, [np.zeros((2, 2), dtype=np.uint16)] * len(times_ns), timelines=(HARNESS_WORLD,))


def test_a_recording_only_camera_stays_out_of_the_replay_and_does_not_move_its_start_or_its_ticks():
    late = [round(0.7e9), round(1.1e9)]
    camera = keys.EXTERIOR_IMAGE_2
    ep = _episode(
        signals={
            keys.WRIST_IMAGE: _frames([0, round(1.5e9)]),
            camera: _frames(late),
            keys.camera_output(camera, keys.DEPTH): _depth(late),
        },
        static={
            f'{policy_keys.PRIVILEGED_FAULTS}.{camera}': 0,
            CAMERAS: {keys.WRIST_IMAGE: {BASELINE: 0.063}, camera: {BASELINE: 0.05}},
        },
    )
    ticks, policy = _KeepsEachStep(), _Local()

    play(ep, ticks, out=lambda _: None)
    play(ep, policy, out=lambda _: None)

    assert {keys.WRIST_IMAGE, keys.camera_meta_of(keys.WRIST_IMAGE), keys.GRIP, *OBS.TIME_KEYS} <= ticks.offered
    assert not {camera, keys.camera_meta_of(camera), keys.camera_output(camera, keys.DEPTH)} & ticks.offered
    assert [joints for joints, _ in ticks.seen] == [0, 1, 2, 3]
    np.testing.assert_allclose(policy.seen[0][keys.JOINTS], np.zeros(7))
    assert keys.WRIST_IMAGE in policy.seen[0]
    assert keys.camera_meta_of(keys.WRIST_IMAGE) in policy.seen[0]
    assert not [name for obs in policy.seen for name in obs if camera in name or name == keys.camera_meta_of(camera)]


def test_a_recording_only_depth_leaves_the_image_of_its_camera_in_the_replay():
    depth = keys.camera_output(keys.WRIST_IMAGE, keys.DEPTH)
    ep = _episode(
        signals={keys.WRIST_IMAGE: _frames([0]), depth: _depth([0])},
        static={f'{policy_keys.PRIVILEGED_FAULTS}.{depth}': 0},
    )
    policy = _KeepsEachStep()

    play(ep, policy, out=lambda _: None)

    assert all(keys.WRIST_IMAGE in names and depth not in names for names in policy.names)


# The depth key of a camera in the form that some recorded episodes hold.
RECORDED_DEPTH = 'depth.wrist'


def test_an_episode_with_a_depth_key_outside_its_camera_plays_without_the_depth():
    policy = _KeepsEachStep()

    play(_episode(signals={keys.WRIST_IMAGE: _frames([0]), RECORDED_DEPTH: _depth([0])}), policy, out=lambda _: None)

    assert all(keys.WRIST_IMAGE in names and RECORDED_DEPTH not in names for names in policy.names)


def test_declared_inputs_are_checked_after_pose_withholding_in_replay():
    seen = []

    class Inspect(Policy):
        def __init__(self, name: str):
            self.name = name

        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield Signature(required=(self.name,), optional=(keys.TASK, keys.WRIST_IMAGE))
            seen.append(set(obs))
            return PolicyEnd.COMPLETE

    play(_episode(), Inspect(keys.JOINTS))
    with pytest.raises(UnmetNeeds, match=keys.EE_POSE):
        play(_episode(), Inspect(keys.EE_POSE))
    assert seen == [{keys.JOINTS, keys.TASK}]
