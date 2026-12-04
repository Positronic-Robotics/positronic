"""The outputs that a selector records about the control of each step.

A selector picks one of its named sources at each step, or a mix of two. It records the name, or ``MIX``, as
``CONTROL_SOURCE``, the outputs of each source under its name, and the commands of a source that did not drive under
``SHADOW``. Each source observes the state of the help request of a driver.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from positronic.dataset.serializers import Serializers, expand_suffixed

CONTROL = 'control'
# The source that the selector picked at this step. The command samples at this step are that source's commands.
# It is ``NO_SOURCE`` when the selector or a layer gave the rig other commands. A step with a source and no command
# sample means that the source sent nothing. It is MIX when the command samples mix the commands of the sources in
# CONTROL_USES.
CONTROL_SOURCE = f'{CONTROL}.source'
MIX = 'mix'
# The source of a step at which the selector or a layer, such as a hold, gave the rig other commands than those of the
# picked source.
NO_SOURCE = 'none'
# The JSON list of the sources that have a share of the command samples, on each step that a pick rule mixes.
CONTROL_USES = f'{CONTROL}.uses'
# The share of the second source of the mix in the command samples, on each step that a pick rule mixes.
CONTROL_WEIGHT = f'{CONTROL}.weight'
# The JSON of the ``Help`` that starts to wait at this step.
CONTROL_HELP = f'{CONTROL}.help'
# The JSON of the ``HelpResult`` that ends the request at this step.
CONTROL_HELP_ANSWER = f'{CONTROL}.help_answer'
# The runtime metadata f'{CONTROL_END}.{source}' holds the ``PolicyEnd`` of the source that ended the run.
CONTROL_END = f'{CONTROL}.end'
# The observation key that holds the JSON of the ``Help`` that waits. It is absent while no request waits.
CONTROL_WAITING_HELP = f'{CONTROL}.waiting_help'
# The observation key that holds the JSON of the last ``HelpResult``. It is absent before the first result.
CONTROL_LAST_HELP_ANSWER = f'{CONTROL}.last_help_answer'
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


def mix_values(uses: Sequence[str], weight: float) -> dict[str, Any]:
    return {CONTROL_USES: json.dumps(list(uses)), CONTROL_WEIGHT: weight}
