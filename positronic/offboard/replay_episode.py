"""Play the observations of a recorded episode to a policy server, and print the commands that come back.

The client stack that the server declares runs as on a rig, on the episode's clock, which stops while a call is open.
Each command prints beside the command that the episode recorded at the same time.

Usage
    uv run python -m positronic.offboard.replay_episode --dataset.path=<dataset> \
        --policy.address.host=<host> --policy.address.port=8000
    ... --start_sec=10 --calls=1            # one call on the observation 10 s into the episode
    ... --end_sec=20                        # stop 20 s into the episode
    ... --episode=3                         # the fourth episode of the dataset
    ... --policy=@positronic.cfg.policy.authed_remote --policy.wire=websocket_tls --policy.address.port=443
                                            # sends the token in AUTH_TOKEN as a bearer token
"""

import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Executor as WorkerExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, ParamSpec, Self, TypeVar

import configuronic as cfn
import numpy as np
import pos3

import positronic.cfg.ds
import positronic.cfg.policy
from pimm.logging import init_logging
from pimm.time import EMITTED_WORLD, RECEIVED_WORLD
from positronic import keys
from positronic.dataset import Dataset, Episode
from positronic.dataset.time import Time
from positronic.dataset.vector import RECORDED_TIME
from positronic.drivers.camera import CAMERAS
from positronic.drivers.recording import HARNESS_WORLD
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.keys import WORKSPACE_BOUNDS
from positronic.drivers.roboarm.models import EEFrame
from positronic.eval import InferenceCharge
from positronic.eval import keys as eval_keys
from positronic.policy import Policy, Sample
from positronic.policy import keys as policy_keys
from positronic.policy.base import Answer, Capabilities, PolicyRun, QueueFull, Step, select
from positronic.policy.executor import Executor, WaitStatus
from positronic.policy.harness import next_wake, policy_end, refuse_unstated_pose_commands, stated_pose_signals

TIMELINES = (HARNESS_WORLD, RECEIVED_WORLD, RECORDED_TIME)
"""The timelines to play an episode on, in order of preference. An older recording carries only the later ones."""
WAIT_SEC = 0.1
NOT_RECORDED = '(the episode records no command on this channel)'

P = ParamSpec('P')
T = TypeVar('T')


@dataclass
class _Rig:
    """What the rig of an episode takes from a policy and sends it, as the harness decides it for that policy."""

    sent: list[str]
    """The observations sent: a pose only where the policy states its frame at the site the rig reports it at."""
    recorded: list[str]
    """The recorded commands to print beside the policy's."""
    channels: frozenset[str]
    """The command channels the episode records. A command on another channel prints with ``NOT_RECORDED``."""
    stated_poses: frozenset[str]
    """The pose signals whose frame the policy states. A pose command names only their channels."""

    @classmethod
    def of(cls, ep: Episode, timeline: str, observed: list[str], declared: Mapping[str, EEFrame]) -> Self:
        rig_frames = ee_frames(ep.static)
        stated = stated_pose_signals(declared, rig_frames)
        # A recording can state no frame for a pose, so the suffix also marks a pose.
        poses = rig_frames.keys() | {name for name in observed if name.endswith(keys.EE_POSE_SUFFIX)}
        return cls(
            sent=sorted(name for name in observed if name not in poses - stated),
            recorded=sorted(
                name
                for name, signal in ep.signals.items()
                if keys.command_channel(name) is not None
                and not keys.is_control_mode(name)
                and timeline in signal.timelines
            ),
            channels=frozenset(channel for name in ep.signals if (channel := keys.command_channel(name)) is not None),
            stated_poses=stated,
        )


def _is_recording_only(ep: Episode, name: str) -> bool:
    """Whether the harness recorded the signal ``name`` from a privileged input, which it does not give to the policy.

    The statics name each privileged input. An output that came in the frame of its camera has the name of the camera
    there.
    """
    return any(f'{policy_keys.PRIVILEGED_FAULTS}.{source}' in ep.static for source in (name, keys.camera_of(name)))


@dataclass
class _Recording:
    """An episode read on one timeline, and the sink that each line of the play goes to."""

    ep: Episode
    timeline: str
    first_ns: int
    out: Callable[[str], None]

    def samples(self, names: list[str], time_ns: int) -> dict[str, tuple[Any, Time]]:
        """The last sample of each signal in ``names`` at ``time_ns``, with all its recorded timestamps.

        A signal with no sample by then is absent.
        """
        at = Time(**{self.timeline: time_ns})
        samples = {}
        for name in names:
            try:
                value, stamp = self.ep.signals[name].time[at]
            except KeyError:
                continue
            samples[name] = value, stamp
        return samples

    def at(self, names: list[str], time_ns: int) -> dict[str, Any]:
        """The value of each signal in ``names`` at ``time_ns``, for each signal that has a sample by then."""
        return {name: value for name, (value, _) in self.samples(names, time_ns).items()}

    def instruction(self, time_ns: int) -> str:
        """The instruction the policy got at ``time_ns``, or the episode's task where the episode records none."""
        signal = self.ep.signals.get(eval_keys.INSTRUCTION)
        names = [eval_keys.INSTRUCTION] if signal is not None and self.timeline in signal.timelines else []
        return str(self.at(names, time_ns).get(eval_keys.INSTRUCTION, self.ep.static[keys.TASK]))

    def say(self, time_ns: int, line: str) -> None:
        self.out(f'{(time_ns - self.first_ns) / 1e9:8.3f} s  {line}')

    def capabilities(self, observed: list[str]) -> Capabilities:
        names = {*observed, keys.TASK, keys.DESCRIPTOR, *policy_keys.OBS.TIME_KEYS}
        if self.ep.static.get(WORKSPACE_BOUNDS) is not None:
            names.add(WORKSPACE_BOUNDS)
        for image in self.ep.static.get(CAMERAS, {}):
            if not _is_recording_only(self.ep, image):
                names.add(keys.camera_meta_of(image))
        return Capabilities(frozenset(names))

    def step(self, runtime: Executor, run: PolicyRun, rig: _Rig, time_ns: int) -> Step | None:
        """Send the observation at ``time_ns`` to ``run``, and write each command it returns beside the recorded ones.

        Return ``None`` when the policy ends the run. Raise as the harness does: ``ValueError`` for a run that returns
        another value than a ``PolicyEnd``, and ``PolicyCommandError`` for a pose command whose frame the policy does
        not state.
        """
        obs: dict[str, Any] = {}
        for name, (value, stamp) in self.samples(rig.sent, time_ns).items():
            # Recording time need not share a clock with the world timestamps.
            if self.timeline != RECORDED_TIME:
                emitted_ns, received_ns = stamp.get(EMITTED_WORLD), stamp.get(RECEIVED_WORLD)
                if emitted_ns is not None or received_ns is not None:
                    value = Sample(value, emitted_ns, received_ns)
            obs[name] = value
        obs[keys.TASK] = self.instruction(time_ns)
        obs[keys.DESCRIPTOR] = self.ep.static.get(eval_keys.EMBODIMENT, '')
        if (bounds := self.ep.static.get(WORKSPACE_BOUNDS)) is not None:
            obs[WORKSPACE_BOUNDS] = bounds
        for image, meta in self.ep.static.get(CAMERAS, {}).items():
            if not _is_recording_only(self.ep, image):
                obs[keys.camera_meta_of(image)] = meta
        try:
            obs.update(runtime.start_resumption())
            step = run.send(select(obs, run.signature))
        except StopIteration as end:
            self.say(time_ns, f'the policy ended the run: {policy_end(end)}')
            return None
        assert step is not None, 'a policy must yield a Step for each observation'
        refuse_unstated_pose_commands(step.commands, rig.stated_poses)
        if step.commands:
            for name, value in step.commands.items():
                self.say(time_ns, f'{name} = {value}' if name in rig.channels else f'{name} = {value}  {NOT_RECORDED}')
            for name, value in self.at(rig.recorded, time_ns).items():
                self.say(time_ns, f'recorded {name} = {value}')
        return step


class _LimitedExecutor(Executor):
    """An ``Executor`` that refuses each call past the first ``calls`` with ``QueueFull``, as a full runtime does."""

    def __init__(self, clock: Callable[[], int], calls: int | None) -> None:
        super().__init__(clock, simulated=True, charge=InferenceCharge.ZERO)
        self._calls_left = calls
        self.refused = False

    def _submit_on(
        self, workers: WorkerExecutor, limit: int, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Answer[T]:
        if self._calls_left == 0:
            self.refused = True
            raise QueueFull('The replay made all the calls that it may make')
        answer = super()._submit_on(workers, limit, function, *args, **kwargs)
        if self._calls_left is not None:
            self._calls_left -= 1
        return answer


@contextmanager
def _started(runtime: Executor, policy: Policy, capabilities: Capabilities) -> Iterator[PolicyRun]:
    """Start ``policy`` on ``runtime``. On exit, drain the runtime and then close the run, as the harness does.

    The runtime closes also when the policy fails to start, so a call that the policy submitted ends.
    """
    run = None
    try:
        run = PolicyRun(policy.run(runtime, capabilities))
        yield run
    finally:
        runtime.close()
        if run is not None:
            run.close()


def _play_steps(
    recording: _Recording, runtime: _LimitedExecutor, run: PolicyRun, rig: _Rig, now: list[int], stop_ns: int
) -> int:
    """Step ``run`` on the clock ``now`` until ``stop_ns``, the end of the run or the call limit, and return the calls
    answered."""
    answered = 0
    while now[0] <= stop_ns:
        called_ns = time.monotonic_ns()
        try:
            step = recording.step(runtime, run, rig, now[0])
        except QueueFull:
            if not runtime.refused:
                raise
            break
        if step is None or runtime.refused:
            break
        while True:
            result = runtime.wait(WAIT_SEC)
            if result.completed:
                answered += len(result.completed)
                recording.say(now[0], f'call {answered} answered in {(time.monotonic_ns() - called_ns) / 1e6:.0f} ms')
            if result.wakes(step.wake):
                break
            if result.status is WaitStatus.CAN_ADVANCE:
                due_ns = next_wake(now[0], step.wake).at_ns
                if due_ns is None:
                    return answered
                now[0] = due_ns
                break
    return answered


def play(
    ep: Episode,
    policy: Policy,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    calls: int | None = None,
    out: Callable[[str], None] = print,
) -> int:
    """Play ``ep`` from ``start_sec`` to ``end_sec`` to ``policy``, write each line to ``out``, and return the calls.

    Each observation keeps its last value until the last observation of the episode, as on a rig. The client submits
    not more than ``calls`` calls, and the play stops when the client asks for one more, also as the policy starts.
    Raise ``ValueError`` for a negative ``start_sec`` or ``calls``. Raise as the harness does: ``ValueError`` for a
    policy that states a pose frame the rig does not report or a run that returns another value than a ``PolicyEnd``,
    and ``PolicyCommandError`` for a pose command whose frame the policy does not state.
    """
    if start_sec < 0:
        raise ValueError(f'start_sec must be 0 or more, not {start_sec}: every observation has a value only from 0')
    if calls is not None and calls < 0:
        raise ValueError(f'calls must be 0 or more, not {calls}')
    observed = [name for name in ep.signals if keys.is_observation(name) and not _is_recording_only(ep, name)]
    timeline = next((t for t in TIMELINES if all(t in ep.signals[name].timelines for name in observed)), None)
    if not observed or timeline is None:
        raise ValueError(f'The episode has no observation on one of the timelines {TIMELINES}')
    first_ns = max(ep.signals[name].bounds(timeline).start for name in observed)
    last_ns = max(ep.signals[name].bounds(timeline).finish for name in observed)
    stop_ns = last_ns if end_sec is None else min(last_ns, first_ns + round(end_sec * 1e9))
    now = [first_ns + round(start_sec * 1e9)]
    recording = _Recording(ep, timeline, first_ns, out)
    out(f'Episode of {(last_ns - first_ns) / 1e9:.1f} s on {timeline}: {recording.instruction(now[0])!r}')

    runtime = _LimitedExecutor(lambda: now[0], calls)
    answered = 0
    try:
        with _started(runtime, policy, recording.capabilities(observed)) as run:
            frames = run.signature.ee_frames if run.signature is not None else {}
            rig = _Rig.of(ep, timeline, observed, frames)
            out(f'Observations offered: {rig.sent}')
            answered = _play_steps(recording, runtime, run, rig, now, stop_ns)
    except QueueFull:
        if not runtime.refused:
            raise
    out(f'{answered} calls answered')
    return answered


@cfn.config(
    dataset=positronic.cfg.ds.local_all,
    policy=positronic.cfg.policy.remote,
    episode=0,
    start_sec=0.0,
    end_sec=None,
    calls=None,
)
def replay(
    dataset: Dataset, policy: Policy, episode: int, start_sec: float, end_sec: float | None, calls: int | None
) -> None:
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    play(dataset[episode], policy, start_sec, end_sec, calls)


if __name__ == '__main__':
    with pos3.mirror():
        init_logging()
        cfn.cli(replay)
