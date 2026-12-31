"""Fakes for the `policy` interfaces, for tests that drive a runtime on a virtual clock."""

from collections.abc import Iterable
from typing import Any

import pimm
from positronic.policy.base import (
    Answer,
    Capabilities,
    NotAnswered,
    Policy,
    PolicyGenerator,
    PolicyRun,
    Processor,
    Runtime,
    prepare,
    select,
)
from positronic.policy.executor import Executor
from positronic.policy.keys import OBS
from positronic.utils.lazy import OverlayMapping


def start_policy(
    runtime: Executor, policy: Policy, /, *args: Any, offered: Iterable[str] = (), **kwargs: Any
) -> PolicyRun:
    """Drive an outer policy with sensor inputs, stamping each decision as the harness does."""

    def drive() -> PolicyGenerator:
        assert isinstance(policy, Processor)
        with prepare(policy.run(runtime, Capabilities(frozenset((*OBS.TIME_KEYS, *offered))), *args, **kwargs)) as run:
            obs = yield run.signature
            while True:
                obs = OverlayMapping(obs, add=runtime.start_resumption())
                try:
                    step = run.send(select(obs, run.signature))
                except StopIteration as end:
                    return end.value
                assert step is not None
                obs = yield step

    return PolicyRun(drive())


class DueAnswer(Answer):
    """An `Answer` that is done once `clock` reaches `due_ns`."""

    def __init__(self, clock: pimm.Clock, value: Any, due_ns: int):
        self._clock, self._value, self._due_ns = clock, value, due_ns
        self._elapsed_sec = (due_ns - clock.now_ns()) / 1e9

    @property
    def elapsed_sec(self):
        if not self.done():
            raise NotAnswered()
        return self._elapsed_sec

    @property
    def execution_sec(self):
        return self.elapsed_sec

    def done(self):
        return self._clock.now_ns() >= self._due_ns

    def result(self):
        return self._value


class ScriptedPolicy(Policy):
    """Answer each observation with the scripted step, ending when the script ends."""

    def __init__(self, send: Any):
        self.send = send

    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        obs = yield
        while True:
            try:
                step = self.send(obs)
            except StopIteration as end:
                return end.value
            obs = yield step
