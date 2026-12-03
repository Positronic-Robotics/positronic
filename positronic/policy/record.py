"""A policy that drops the step outputs that the user does not keep."""

from collections.abc import Iterable
from fnmatch import fnmatchcase
from typing import Any

from positronic.policy.base import Obs, Policy, PolicyRun, Runtime, Step
from positronic.policy.control import CONTROL

# The metadata entry that holds the keep patterns of a ``Record``.
KEEP = 'record.keep'


class Record(Policy):
    """Run ``policy`` and keep each output whose name matches a pattern in ``keep``, and each output under ``CONTROL``.

    A pattern is an ``fnmatch`` pattern of an output name without the ``policy.`` prefix of the recording.
    """

    def __init__(self, policy: Policy, keep: Iterable[str] = ('*',)):
        self._policy = policy
        self._keep = tuple(keep)

    def meta(self) -> dict[str, Any]:
        return {**self._policy.meta(), KEEP: list(self._keep)}

    @property
    def ordered(self) -> bool:
        return self._policy.ordered

    def _kept(self, name: str) -> bool:
        return name.startswith(f'{CONTROL}.') or any(fnmatchcase(name, pattern) for pattern in self._keep)

    def run(self, runtime: Runtime) -> PolicyRun:
        run = runtime.start(self._policy)
        try:
            obs: Obs = yield
            while True:
                try:
                    step = run.send(obs)
                except StopIteration as end:
                    return end.value
                if step is None:
                    raise TypeError('A policy must yield a Step for each observation')
                outputs = {name: value for name, value in step.outputs.items() if self._kept(name)}
                obs = yield Step(step.commands, step.resume_at_ns, outputs)
        finally:
            run.close()
