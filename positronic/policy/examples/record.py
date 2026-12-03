"""Keep one output of a selector and drop the shadow of the base.

    uv run --locked python positronic/policy/examples/record.py

A scripted base and a scripted manager run in ``Dagger``. ``Record`` keeps ``base.confidence`` and each
``control.*`` output, and drops the other outputs. The script prints the outputs of each step.
"""

from contextlib import closing

from positronic.eval import InferenceCharge
from positronic.policy.base import Policy, Runtime, Step
from positronic.policy.dagger import Dagger
from positronic.policy.executor import Executor
from positronic.policy.record import Record

CONFIDENCE = 'confidence'


class Scripted(Policy):
    """Give ``steps``, one for each observation."""

    def __init__(self, *steps: Step):
        self._steps = steps

    def run(self, runtime: Runtime):
        yield
        for step in self._steps:  # noqa: UP028 - the iterator of a tuple has no `send`
            yield step


def main() -> list[Step]:
    base = Scripted(Step({'joint': 0.0}, 10, {CONFIDENCE: 0.9}), Step({'joint': 0.1}, 10, {CONFIDENCE: 0.2}))
    manager = Scripted(Step({}, 10), Step({'joint': 1.0}, 10, {'button': 'b'}))
    policy = Record(Dagger(base, manager), keep=(f'{Dagger.Role.BASE}.{CONFIDENCE}',))
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)) as runtime:
        with closing(runtime.start(policy)) as run:
            steps = [run.send({}) for _ in range(2)]
    for step in steps:
        print(step.commands, step.outputs)
    return steps


if __name__ == '__main__':
    main()
