"""Mix the commands of two policies by a weight, and a selector that gives the rig the mix."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from positronic.drivers.roboarm.command import CartesianDelta, CommandType, JointDelta, interpolate_commands
from positronic.policy.base import Commands, Policy, Step
from positronic.policy.dagger import BASE, MANAGER
from positronic.policy.selector import Role, Selector, Source


def _refuse_unmixable(channel: str, base: Commands, manager: Commands) -> None:
    values = [commands[channel] for commands in (base, manager) if channel in commands]
    if any(isinstance(value, JointDelta | CartesianDelta) for value in values):
        raise ValueError(f'Channel {channel!r} has a delta command, and a delta cannot be mixed')
    if any(isinstance(value, CommandType) for value in values) and len({type(value) for value in values}) > 1:
        raise ValueError(f'Channel {channel!r} has two command types: {[type(value).__name__ for value in values]}')


def mix(base: Commands, manager: Commands, weight: float) -> dict[str, Any]:
    """The rig's commands, where ``weight`` is the manager's share, from 0 to 1."""
    if not 0 <= weight <= 1:
        raise ValueError(f'The manager weight {weight} is not in [0, 1]')
    for channel in base.keys() | manager.keys():
        _refuse_unmixable(channel, base, manager)
    if weight == 0:
        return dict(base)
    if weight == 1:
        return dict(manager)
    return {**manager, **interpolate_commands(base, manager, weight)}


@dataclass(frozen=True)
class Mix:
    """A pick rule's answer: the rig gets ``mix`` of the commands of ``first`` and ``second``.

    ``weight`` is the share of ``second``, from 0 to 1.
    """

    first: str
    second: str
    weight: float

    def __post_init__(self):
        if not 0 <= self.weight <= 1:
            raise ValueError(f'The weight {self.weight} is not in [0, 1]')

    @property
    def uses(self) -> tuple[str, ...]:
        """The sources that have a share of the rig's commands."""
        return tuple(name for name, share in ((self.first, 1 - self.weight), (self.second, self.weight)) if share)

    def commands(self, steps: Mapping[str, Step]) -> dict[str, Any]:
        return mix(steps[self.first].commands, steps[self.second].commands, self.weight)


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
