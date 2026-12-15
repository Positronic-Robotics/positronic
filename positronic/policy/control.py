"""The outputs that a selector records about the control of each step, and their reader.

A selector picks one of its named sources at each step, or a mix of two. It records the name, or ``MIX``, as
``CONTROL_SOURCE``, the outputs of each source under its name, and the commands of a source that did not drive under
``SHADOW``. Each source observes the state of the help request of a driver. ``step_sources`` reads the source of
each step of a record by its ``harness.step``, and ``step_events`` reads the events of each step::

    sources = step_sources(episode)
    sources[k]  # 'base', 'manager' or 'none'
    step_events(episode)[k]  # (Event(kind='hold', source='manager', cause='...'),) or ()
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, TypeAdapter

from positronic.dataset.episode import META_UID, Episode
from positronic.dataset.serializers import Serializers, expand_suffixed
from positronic.drivers.recording import HARNESS_STEP
from positronic.policy.keys import OUTPUT_PREFIX

CONTROL = 'control'
# The source that the selector picked at this step. The command samples at this step are that source's commands.
# It is ``NO_SOURCE`` when the selector or a layer gave the rig other commands or no command. A step with a source and
# no command sample means that the source sent nothing. It is MIX when the command samples mix the commands of the
# sources in CONTROL_USES.
CONTROL_SOURCE = f'{CONTROL}.source'
MIX = 'mix'
# The source of a step at which the selector or a layer gave the rig other commands than those of the picked source,
# or no command, as a hold does.
NO_SOURCE = 'none'
# The JSON list of the sources that have a share of the command samples, on each step that a pick rule mixes.
CONTROL_USES = f'{CONTROL}.uses'
# The share of the second source of the mix in the command samples, on each step that a pick rule mixes.
CONTROL_WEIGHT = f'{CONTROL}.weight'
# The events of a step, as a JSON list of ``Event``. A step with no event has no sample.
CONTROL_EVENT = f'{CONTROL}.event'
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
# The observation key, for each arm by ``arm_channel``, that holds the grip command that the rig got last, or the
# measured grip before the first one. A ``SwitchHold`` adds it, so a teleoperator that takes over keeps the grip.
CONTROL_GRIP = f'{CONTROL}.grip'
SHADOW = 'shadow'


class Event(BaseModel):
    """A fact about the control of a step that its source does not show: a ``hold`` of the commands of ``source``."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    kind: Literal['hold']
    source: str
    cause: str


_EVENTS = TypeAdapter(tuple[Event, ...])


def encode_events(events: Sequence[Event]) -> str:
    return _EVENTS.dump_json(tuple(events)).decode()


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


def step_sources(episode: Episode) -> tuple[str, ...]:
    """The source of each step of ``episode``, by its ``harness.step``. A record with no source has no steps."""
    name = f'{OUTPUT_PREFIX}{CONTROL_SOURCE}'
    if name not in episode:
        return ()
    signal = episode[name]
    if HARNESS_STEP not in signal.timelines:
        raise ValueError(
            f'The record {episode.meta.get(META_UID)} has no step numbers on {HARNESS_STEP}: a harness wrote it before '
            'it numbered the steps. Leave the record out, or record it again'
        )
    steps = np.asarray(signal.timestamps(HARNESS_STEP))
    if wrong := np.flatnonzero(steps != np.arange(len(steps))).tolist():
        raise ValueError(
            f'In the record {episode.meta.get(META_UID)}, {name} has not one sample at {HARNESS_STEP}={wrong[0]}'
        )
    return tuple(signal.values())


def step_events(episode: Episode) -> tuple[tuple[Event, ...], ...]:
    """The events of each step of ``episode``, by its ``harness.step``. A record with no source has no steps."""
    events: list[tuple[Event, ...]] = [()] * len(step_sources(episode))
    if (name := f'{OUTPUT_PREFIX}{CONTROL_EVENT}') in episode:
        recorded = episode[name]
        for step, text in zip(recorded.timestamps(HARNESS_STEP), recorded.values(), strict=True):
            events[step] = _EVENTS.validate_json(text)
    return tuple(events)
