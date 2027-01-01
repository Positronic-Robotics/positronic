"""Run the same open-loop program with and without shadow predictions during an intervention.

uv run --locked python positronic/policy/examples/pause.py

Each call of the program gives its next waypoint. The person drives the second and the third step. With the pause,
the program drives on from its second waypoint at the hand back. Without the pause, its clock moves while the person
drives, and the hand back goes to its fourth waypoint.
"""

from contextlib import closing

from positronic.eval import InferenceCharge
from positronic.policy.base import At, Capabilities, Policy, PolicyEnd, PolicyGenerator, Runtime, Step, prepare
from positronic.policy.control import CONTROL_SOURCE
from positronic.policy.dagger import Dagger
from positronic.policy.executor import Executor


class Scripted(Policy):
    """Give one step per call."""

    def __init__(self, *steps: Step):
        self._steps = steps

    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        yield
        for step in self._steps:  # noqa: UP028
            yield step
        return PolicyEnd.COMPLETE


def run(policy: Dagger) -> list[Step]:
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(policy.run(runtime, Capabilities())) as rollout:
            return [rollout.send(runtime.start_resumption()) for _ in range(4)]


def main() -> dict[str, list[Step]]:
    program = Scripted(*(Step({'joint': joint}, At(10)) for joint in range(1, 6)))
    person = Scripted(Step({}, At(10)), Step({'grip': 1}, At(10)), Step({'grip': 2}, At(10)), Step({}, At(10)))
    runs = {'pause': run(Dagger(program, person, shadow_base=False)), 'no pause': run(Dagger(program, person))}
    for name, steps in runs.items():
        print(name)
        for step in steps:
            print(' ', step.outputs[CONTROL_SOURCE], dict(step.commands), dict(step.outputs))
    return runs


if __name__ == '__main__':
    main()
