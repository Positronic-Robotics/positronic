"""Fakes for the `policy` interfaces, for tests that drive a runtime on a virtual clock."""

from typing import Any

import pimm
from positronic.policy.base import Answer, NotAnswered, Policy, PolicyGenerator, PolicyRun, Processor, prepare
from positronic.policy.codecs import Codec
from positronic.policy.executor import Executor
from positronic.utils.lazy import OverlayMapping


def start_policy(runtime: Executor, policy: Policy | Codec, /, *args: Any, **kwargs: Any) -> PolicyRun:
    """Drive an outer policy with sensor inputs, stamping each decision as the harness does."""

    def drive() -> PolicyGenerator:
        assert isinstance(policy, Processor)
        with prepare(policy.run(runtime, *args, **kwargs)) as run:
            obs = yield run.signature
            while True:
                obs = OverlayMapping(obs, add=runtime.start_tick())
                try:
                    step = run.send(obs)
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
