"""A blend: the rig gets a mix of the base and the manager on a step where the manager sends commands.

The first blend gives each policy half. The second gives the manager more when the base is less confident.

uv run --locked python positronic/policy/examples/blend.py
"""

from collections.abc import Callable
from contextlib import closing

from positronic.eval import InferenceCharge
from positronic.policy.base import Policy, PolicyEnd, Step
from positronic.policy.control import CONTROL_SOURCE, CONTROL_USES, CONTROL_WEIGHT
from positronic.policy.dagger import Blend
from positronic.policy.executor import Executor

CONFIDENCE = 'confidence'


class Scripted(Policy):
    """Give ``steps``, one for each observation."""

    def __init__(self, *steps: Step):
        self._steps = steps

    def run(self, runtime):
        yield
        for step in self._steps:  # noqa: UP028
            yield step
        return PolicyEnd.COMPLETE


def doubt(base: Step) -> float:
    """The share of the manager: one minus the confidence of the base."""
    return 1.0 - base.outputs[CONFIDENCE]


def play(weight: float | Callable[[Step], float], base: Scripted, manager: Scripted) -> list[Step | None]:
    blend = Blend(base, manager, weight=weight)
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)) as runtime:
        with closing(blend.run(runtime)) as run:
            next(run)
            steps = [run.send(runtime.start_tick()) for _ in range(3)]
    for step in steps:
        assert step is not None
        record = [step.outputs[name] for name in (CONTROL_SOURCE, CONTROL_USES, CONTROL_WEIGHT)]
        print(*record, dict(step.commands))
    return steps


def main() -> list[Step | None]:
    base = Scripted(Step({'joint': 0.0}, 10), Step({'joint': 1.0}, 10), Step({'joint': 2.0}, 10))
    manager = Scripted(Step({}, 10), Step({'joint': 2.0}, 10), Step({}, 10))
    return play(0.5, base, manager)


def by_confidence() -> list[Step | None]:
    base = Scripted(*(Step({'joint': 1.0}, 10, {CONFIDENCE: c}) for c in (0.5, 0.75, 0.25)))
    manager = Scripted(Step({}, 10), Step({'joint': 2.0}, 10), Step({'joint': 2.0}, 10))
    return play(doubt, base, manager)


if __name__ == '__main__':
    main()
    by_confidence()
