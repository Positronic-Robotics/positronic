"""A base sees who drove the last step. A person takes over for two steps and hands back.

uv run --locked python positronic/policy/examples/who_drives.py
"""

from contextlib import closing

from positronic.eval import InferenceCharge
from positronic.policy.base import Policy, PolicyEnd, Step
from positronic.policy.control import CONTROL_LAST_SOURCE
from positronic.policy.dagger import Dagger
from positronic.policy.executor import Executor


class Base(Policy):
    """Send one joint command for each observation, and print the source that drove the last step."""

    def __init__(self):
        self.seen: list[str | None] = []

    def run(self, runtime):
        obs = yield
        while True:
            self.seen.append(obs.get(CONTROL_LAST_SOURCE))
            print(f'step {len(self.seen)}: the last step came from {self.seen[-1] or "no source"}')
            obs = yield Step({'joint': 0.1 * len(self.seen)}, 10)


class Person(Policy):
    """Send ``commands``, one for each observation. A step with no commands does not take over."""

    def __init__(self, *commands: dict[str, float]):
        self._commands = commands

    def run(self, runtime):
        yield
        for commands in self._commands:
            yield Step(commands, 10)
        return PolicyEnd.COMPLETE


def main() -> list[str | None]:
    base = Base()
    commands = ({}, {'joint': 1.0}, {'joint': 1.1}, {}, {})
    person = Person(*commands)
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)) as runtime:
        with closing(runtime.start(Dagger(base, person))) as run:
            for _ in commands:
                run.send({})
    return base.seen


if __name__ == '__main__':
    main()
