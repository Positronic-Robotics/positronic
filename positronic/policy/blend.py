"""Mix the commands of two policies by a weight."""

from typing import Any

from positronic.drivers.roboarm.command import CartesianDelta, CommandType, JointDelta, interpolate_commands
from positronic.policy.base import Commands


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
