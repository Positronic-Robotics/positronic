"""The processors that a served policy's stack puts around its model: end on a field, move the call tag, hold the
latest commands."""

from collections.abc import Callable, Sequence
from typing import Any

from positronic_model_server.spec import ARGS, NAME, VERSION

from positronic_policy.base import Answer, Commands, Obs, Policy, PolicyEnd, PolicyRun, Runtime, Step
from positronic_policy.keys import ACTION_FPS, CALL, END
from positronic_policy.utils import OverlayMapping, check_finite_positive


class EndOnField(Policy):
    """End the run when a step of the inner run carries the reserved field ``END``.

    An end-only step returns its ``PolicyEnd`` immediately. If there are other commands or outputs, the run yields
    them first. A schedule can drop the element that holds ``END`` before it plays, so a model that ends puts
    ``END``, with the same value, on every element of every later answer.
    """

    WIRE_NAME = 'end_on_field'
    WIRE_VERSION = 1

    def run(self, runtime: Runtime, inner: PolicyRun) -> PolicyRun:
        obs = yield
        while True:
            try:
                step = inner.send(obs)
            except StopIteration as stop:
                return stop.value
            if step is not None and END in step.commands:
                commands = dict(step.commands)
                end = PolicyEnd(commands.pop(END))
                if commands or step.outputs:
                    yield Step(commands, runtime.time_ns, outputs=step.outputs)
                return end
            obs = yield step

    def to_spec(self) -> dict[str, Any]:
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION}


class CallTag(Policy):
    """Move the reserved field ``CALL`` of each step of the inner run from its commands to its outputs.

    A served policy sends the call tag of each step in its answer, and the harness records outputs. Put it outside
    ``HoldLatestCommands``, whose steps carry no outputs.
    """

    WIRE_NAME = 'call_tag'
    WIRE_VERSION = 1

    def run(self, runtime: Runtime, inner: PolicyRun) -> PolicyRun:
        obs = yield
        while True:
            try:
                step = inner.send(obs)
            except StopIteration as stop:
                return stop.value
            if step is not None and CALL in step.commands:
                commands = dict(step.commands)
                tag = commands.pop(CALL)
                step = Step(commands, step.resume_at_ns, {**step.outputs, CALL: tag})
            obs = yield step

    def to_spec(self) -> dict[str, Any]:
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION}


class HoldLatestCommands(Policy):
    """Poll for one set of commands at a time and emit it until the next reply replaces it.

    An empty command mapping releases all commands. With ``obs_time_key``, each poll observes its time under that key,
    in nanoseconds.
    """

    WIRE_NAME = 'hold_latest_commands'
    WIRE_VERSION = 2
    UNSTAMPED_VERSION = 1

    def __init__(self, fps: float, *, obs_time_key: str | None = None) -> None:
        check_finite_positive(fps, 'fps')
        self._period_ns = max(1, round(1e9 / fps))
        self._obs_time_key = obs_time_key

    def run(self, runtime: Runtime, infer: Callable[[Obs], Sequence[Commands]]) -> PolicyRun:
        latest: Commands = {}
        pending: Answer[Sequence[Commands]] | None = None
        next_poll_ns = runtime.time_ns
        obs = yield
        try:
            while True:
                now_ns = runtime.time_ns
                if pending is not None and pending.done():
                    (latest,) = pending.result()
                    pending = None
                if now_ns >= next_poll_ns:
                    if pending is None and END not in latest:
                        pending = runtime.submit(infer, self._stamped(obs, now_ns))
                    next_poll_ns = now_ns + self._period_ns
                obs = yield Step(latest, next_poll_ns)
        finally:
            if pending is not None:
                pending.cancel()

    def _stamped(self, obs: Obs, now_ns: int) -> Obs:
        """``obs`` with the time of the poll under ``obs_time_key``, when it is set."""
        return obs if self._obs_time_key is None else OverlayMapping(obs, add={self._obs_time_key: now_ns})

    def meta(self) -> dict[str, Any]:
        return {ACTION_FPS: 1e9 / self._period_ns}

    def to_spec(self) -> dict[str, Any]:
        args: dict[str, Any] = {'fps': 1e9 / self._period_ns}
        if self._obs_time_key is None:
            return {NAME: self.WIRE_NAME, VERSION: self.UNSTAMPED_VERSION, ARGS: args}
        args['obs_time_key'] = self._obs_time_key
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: args}
