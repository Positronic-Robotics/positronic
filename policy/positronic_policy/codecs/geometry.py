"""The check that a policy states the frame of each pose it commands."""

from collections.abc import Collection

from positronic_policy.base import Commands
from positronic_policy.command import CartesianDelta, CartesianPosition
from positronic_policy.signal_keys import EE_FRAMES, POSE_SUFFIX

from .base import PolicyCommandError


def refuse_unstated_pose_commands(commands: Commands, stated_poses: Collection[str]) -> None:
    """Raise when ``commands`` holds a pose command on a channel whose pose signal is not in ``stated_poses``."""
    unstated = sorted(
        name
        for name, command in commands.items()
        if isinstance(command, CartesianPosition | CartesianDelta) and f'{name}{POSE_SUFFIX}' not in stated_poses
    )
    if unstated:
        raise PolicyCommandError(
            f'The policy sends a pose command on {unstated}, and states no {EE_FRAMES} entry for the pose of that '
            'channel. State the frame of each pose that the policy reads or commands.'
        )
