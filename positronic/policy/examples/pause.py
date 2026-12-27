"""An open-loop program states the pause, so the loop does not call it while the person drives.

uv run --locked python positronic/policy/examples/pause.py

Each call of the program gives its next waypoint. The person drives the second and the third step. With the pause,
the program drives on from its second waypoint at the hand back. Without the pause, its clock moves while the person
drives, and the hand back goes to its fourth waypoint.
"""

from contextlib import closing

from positronic.eval import InferenceCharge
from positronic.policy.base import Policy, PolicyEnd, Step
from positronic.policy.control import CONTROL_SOURCE
from positronic.policy.dagger import Dagger
from positronic.policy.executor import Executor
from positronic.policy.needs import Needs, needs_entry


class Scripted(Policy):
    """Give ``steps``, one for each call, and state ``needs``."""

    def __init__(self, *steps: Step, needs: Needs):
        self._steps, self._needs = steps, needs

    def meta(self):
        return needs_entry(self._needs)

    def run(self, runtime):
        yield
        for step in self._steps:  # noqa: UP028
            yield step
        return PolicyEnd.COMPLETE


def run(pause: bool) -> list[Step | None]:
    program = Scripted(
        *(Step({'joint': joint}, 10) for joint in range(1, 6)), needs=Needs(pause_while_not_driving=pause)
    )
    person = Scripted(Step({}, 10), Step({'grip': 1}, 10), Step({'grip': 2}, 10), Step({}, 10), needs=Needs())
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)) as runtime:
        with closing(Dagger(program, person).run(runtime)) as rollout:
            next(rollout)
            return [rollout.send(runtime.start_tick()) for _ in range(4)]


def main() -> dict[str, list[Step | None]]:
    runs = {'pause': run(pause=True), 'no pause': run(pause=False)}
    for name, steps in runs.items():
        print(name)
        for step in steps:
            assert step is not None
            print(' ', step.outputs[CONTROL_SOURCE], dict(step.commands), dict(step.outputs))
    return runs


if __name__ == '__main__':
    main()
