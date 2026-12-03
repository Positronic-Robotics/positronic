"""Whole-robot selection between a base policy and an intervening manager."""

from positronic.policy.base import Policy
from positronic.policy.selector import Role, Selector, Source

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
