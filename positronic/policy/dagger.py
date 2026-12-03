"""Whole-robot selection between a base policy and an intervening manager."""

from collections.abc import Mapping

from positronic.policy.base import Policy, Step
from positronic.policy.selector import Mix, Role, Selector, Source

BASE = 'base'
MANAGER = 'manager'


class Dagger(Selector):
    """A selector of a ``base`` driver and a ``manager`` helper. The manager drives a step when it sends commands."""

    TYPE = 'dagger'

    def __init__(self, base: Policy, manager: Policy):
        super().__init__(
            Source(BASE, Role.DRIVER, base),
            Source(MANAGER, Role.HELPER, manager),
            pick=lambda steps: MANAGER if steps[MANAGER].commands else BASE,
        )


class Blend(Selector):
    """A selector of a ``base`` driver and a ``manager`` helper.

    The rig gets the mix by ``weight``, the share of the manager, on a step where the manager sends commands. It gets
    the base alone on the other steps. After the base ends, the manager drives alone until it sends no commands.
    """

    TYPE = 'blend'

    def __init__(self, base: Policy, manager: Policy, weight: float = 0.5):
        mixed, alone = Mix(BASE, MANAGER, weight), Mix(BASE, MANAGER, 0.0)

        def pick(steps: Mapping[str, Step]) -> str | Mix:
            if BASE not in steps:
                return MANAGER if steps[MANAGER].commands else BASE
            return mixed if steps[MANAGER].commands else alone

        super().__init__(Source(BASE, Role.DRIVER, base), Source(MANAGER, Role.HELPER, manager), pick=pick)
