"""A new selector from a pick rule. The manager drives a step when the base is unsure.

uv run --locked python positronic/policy/examples/confidence_gate.py
"""

from collections.abc import Mapping
from contextlib import closing

from positronic.eval import InferenceCharge
from positronic.policy.base import At, Capabilities, Policy, PolicyEnd, Step, prepare
from positronic.policy.control import CONTROL_SOURCE
from positronic.policy.dagger import BASE, MANAGER
from positronic.policy.executor import Executor
from positronic.policy.selector import PickRule, Role, Selector, Source

CONFIDENCE = 'confidence'


def confidence_gate(threshold: float) -> PickRule:
    """The manager drives a step when it sends commands and the base is not sure or has ended."""

    def pick(steps: Mapping[str, Step]) -> str:
        unsure = BASE not in steps or steps[BASE].outputs.get(CONFIDENCE, 1.0) < threshold
        return MANAGER if unsure and steps[MANAGER].commands else BASE

    return pick


class Scripted(Policy):
    """Give ``steps``, one for each observation."""

    def __init__(self, *steps: Step):
        self._steps = steps

    def run(self, runtime, capabilities: Capabilities):
        yield
        for step in self._steps:  # noqa: UP028
            yield step
        return PolicyEnd.COMPLETE


def main() -> list[Step]:
    base = Scripted(
        *(Step({'joint': joint}, At(10), {CONFIDENCE: c}) for joint, c in ((0.0, 0.9), (0.1, 0.2), (0.2, 0.3)))
    )
    manager = Scripted(Step({'joint': 1.0}, At(10)), Step({'joint': 1.1}, At(10)), Step({}, At(10)))
    gate = Selector(Source(BASE, Role.DRIVER, base), Source(MANAGER, Role.HELPER, manager), pick=confidence_gate(0.5))
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(gate.run(runtime, Capabilities())) as run:
            steps = [run.send(runtime.start_resumption()) for _ in range(3)]
    for step in steps:
        print(step.outputs[CONTROL_SOURCE], dict(step.commands))
    return steps


if __name__ == '__main__':
    main()
