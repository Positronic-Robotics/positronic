"""Whole-robot selection between a base policy and an intervening manager."""

from collections.abc import Callable, Mapping
from typing import Any

from attr import evolve

from positronic import telemetry
from positronic.policy.base import Policy, PolicyRun, Runtime, Step
from positronic.policy.needs import stated_needs
from positronic.policy.selector import Mix, Role, Selector, Source

BASE = 'base'
MANAGER = 'manager'
# The field of a manager command that marks a step where the manager holds the robot at its last target and makes no
# correction. Its record is the output `manager.hold`.
HOLD = 'hold'


class _HoldMark(Policy):
    """Run ``manager``, and move the ``HOLD`` field of its commands to its outputs."""

    def __init__(self, manager: Policy):
        self._manager = manager

    def meta(self) -> dict[str, Any]:
        return self._manager.meta()

    @telemetry.instrument(profile=telemetry.Level.STEP)
    def run(self, runtime: Runtime) -> PolicyRun:
        run = self._manager.run(runtime)
        try:
            obs = yield next(run)
            while True:
                try:
                    step = run.send(obs)
                except StopIteration as end:
                    return end.value
                if step is not None and HOLD in step.commands:
                    commands = dict(step.commands)
                    outputs = {**step.outputs, HOLD: True} if commands.pop(HOLD) else step.outputs
                    step = evolve(step, commands=commands, outputs=outputs)
                obs = yield step
        finally:
            run.close()


class Dagger(Selector):
    """A selector of a ``base`` driver and a ``manager`` helper. The manager drives a step when it sends commands. A
    manager command with ``HOLD`` true marks a step where the manager only holds the robot: the record keeps the mark as
    the output ``manager.hold``, and that step is no correction."""

    TYPE = 'dagger'

    def __init__(self, base: Policy, manager: Policy):
        if stated_needs(manager.meta()).pause_while_not_driving:
            raise ValueError('The manager picks who drives with its commands, so it must not pause')
        super().__init__(
            Source(BASE, Role.DRIVER, base),
            Source(MANAGER, Role.HELPER, _HoldMark(manager)),
            pick=lambda steps: MANAGER if steps[MANAGER].commands else BASE,
        )


class Blend(Selector):
    """A selector of a ``base`` driver and a ``manager`` helper.

    The rig gets the mix by ``weight``, the share of the manager, on a step where the manager sends commands. It gets
    the base alone on the other steps. After the base ends, the manager drives alone until it sends no commands.
    ``weight`` is a number, or a function of the base's step, for example of its confidence output.
    """

    TYPE = 'blend'

    def __init__(self, base: Policy, manager: Policy, weight: float | Callable[[Step], float] = 0.5):
        if any(stated_needs(source.meta()).pause_while_not_driving for source in (base, manager)):
            raise ValueError('The rule of a blend reads the steps of the base and the manager, so they must not pause')
        mixed, alone = Mix(BASE, MANAGER, 0.0 if callable(weight) else weight), Mix(BASE, MANAGER, 0.0)

        def pick(steps: Mapping[str, Step]) -> str | Mix:
            if BASE not in steps:
                return MANAGER if steps[MANAGER].commands else BASE
            if not steps[MANAGER].commands:
                return alone
            return Mix(BASE, MANAGER, weight(steps[BASE])) if callable(weight) else mixed

        super().__init__(Source(BASE, Role.DRIVER, base), Source(MANAGER, Role.HELPER, manager), pick=pick)
