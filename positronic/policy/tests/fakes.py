"""Fakes for the `policy` interfaces, for tests that drive a runtime on a virtual clock."""

from collections.abc import Generator
from typing import Any, cast

import pimm
from positronic.policy.base import Answer, NotAnswered, Obs, Policy, PolicyEnd, PolicyRun, Processor, Step
from positronic.policy.codecs import Codec
from positronic.policy.executor import Executor
from positronic.utils.lazy import OverlayMapping


def start_policy(
    runtime: Executor, policy: Policy | Codec, /, *args: Any, **kwargs: Any
) -> Generator[Step, Obs, PolicyEnd]:
    """Drive an outer policy with sensor inputs, stamping each decision as the harness does."""

    def drive() -> PolicyRun:
        assert isinstance(policy, Processor)
        run = runtime.start(policy, *args, **kwargs)
        try:
            obs = yield
            while True:
                obs = OverlayMapping(obs, add=runtime.start_tick(runtime.observed_ns))
                try:
                    step = run.send(obs)
                except StopIteration as end:
                    return end.value
                assert step is not None
                obs = yield step
        finally:
            run.close()

    driver = drive()
    next(driver)
    return cast(Generator[Step, Obs, PolicyEnd], driver)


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
