"""The outputs that a selector records about the control of each step.

A selector picks one of its named sources at each step. It records the name as ``CONTROL_SOURCE``, the outputs of each
source under its name, and the commands of a source that did not drive under ``SHADOW``.
"""

from collections.abc import Mapping
from typing import Any

from positronic.dataset.serializers import Serializers, expand_suffixed

CONTROL = 'control'
# The source that the selector picked at this step. The command samples at this step are that source's commands.
# It is none when a layer gave the rig other commands. A step with a source and no command sample means that the
# source sent nothing.
CONTROL_SOURCE = f'{CONTROL}.source'
# The runtime metadata f'{CONTROL_END}.{source}' holds the ``PolicyEnd`` of the source that ended the run.
CONTROL_END = f'{CONTROL}.end'
SHADOW = 'shadow'


def source_outputs(source: str, outputs: Mapping[str, Any]) -> dict[str, Any]:
    return {f'{source}.{name}': value for name, value in outputs.items()}


def shadow_values(source: str, commands: Mapping[str, Any]) -> dict[str, Any]:
    """The plain values of the commands of a source that did not drive, as f'{SHADOW}.<source>.<channel><suffix>'."""
    return {
        name: value
        for channel, command in commands.items()
        for name, value in expand_suffixed(f'{SHADOW}.{source}.{channel}', Serializers.command(command))
    }
