"""Whole-robot selection between a base policy and an intervening manager."""

from collections.abc import Callable, Mapping

from positronic.policy.base import Policy, Step
from positronic.policy.selector import Mix, Role, Selector, Source

BASE = 'base'
MANAGER = 'manager'


class Dagger(Selector):
    """Select the manager when it sends commands and the base otherwise.

    By default the base keeps running during an intervention and its commands are recorded as shadow predictions.
    Set ``shadow_base=False`` to leave the base suspended until handback.
    """

    TYPE = 'dagger'

    def __init__(self, base: Policy, manager: Policy, *, shadow_base: bool = True):
        super().__init__(
            Source(BASE, Role.DRIVER, base, shadow=shadow_base),
            Source(MANAGER, Role.HELPER, manager),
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
        mixed, alone = Mix(BASE, MANAGER, 0.0 if callable(weight) else weight), Mix(BASE, MANAGER, 0.0)

        def pick(steps: Mapping[str, Step]) -> str | Mix:
            if BASE not in steps:
                return MANAGER if steps[MANAGER].commands else BASE
            if not steps[MANAGER].commands:
                return alone
            return Mix(BASE, MANAGER, weight(steps[BASE])) if callable(weight) else mixed

        super().__init__(Source(BASE, Role.DRIVER, base), Source(MANAGER, Role.HELPER, manager), pick=pick)
