"""The outputs that a selector records about the control of each step.

A selector picks one of its roles at each step. It records the role as ``CONTROL_SOURCE``, the outputs of each role
under the role's name, and the commands of a role that did not drive under ``SHADOW``.
"""

from collections.abc import Mapping
from typing import Any

from positronic.dataset.serializers import Serializers, expand_suffixed

# The role that the selector picked at this step. The command samples at this step are that role's commands.
# It is none when a layer gave the rig other commands. A step with a source and no command sample means that the
# role sent nothing.
CONTROL_SOURCE = 'control.source'
# The runtime metadata f'{CONTROL_END}.{role}' holds the ``PolicyEnd`` of the role that ended the run.
CONTROL_END = 'control.end'
SHADOW = 'shadow'


def role_outputs(role: str, outputs: Mapping[str, Any]) -> dict[str, Any]:
    return {f'{role}.{name}': value for name, value in outputs.items()}


def shadow_values(role: str, commands: Mapping[str, Any]) -> dict[str, Any]:
    """The plain values of the commands of a role that did not drive, as f'{SHADOW}.<role>.<channel><suffix>'."""
    return {
        name: value
        for channel, command in commands.items()
        for name, value in expand_suffixed(f'{SHADOW}.{role}.{channel}', Serializers.command(command))
    }
