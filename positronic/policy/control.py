"""The outputs that a selector records about the control of each step, and their reader.

A selector picks one of its named sources at each step, or a mix of two. It records the name, or ``MIX``, as
``CONTROL_SOURCE``, the outputs of each source under its name, and the commands of a source that did not drive under
``SHADOW``. ``control_steps`` reads the source and the events of each step of a record by its ``harness.step``::

    steps = control_steps(episode)
    steps.source[k]  # 'base', 'manager' or 'none'
    steps.events[k]  # (Event(kind='hold', role='manager', cause='...'),) or ()
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, TypeAdapter

from positronic.dataset.episode import META_UID, Episode
from positronic.dataset.serializers import Serializers, expand_suffixed
from positronic.drivers.recording import HARNESS_STEP
from positronic.policy.keys import OUTPUT_PREFIX

CONTROL = 'control'
# The source that the selector picked at this step. The command samples at this step are that source's commands.
# It is ``NO_SOURCE`` when a layer gave the rig other commands. A step with a source and no command sample means that
# the source sent nothing. It is MIX when the command samples mix the commands of the sources in CONTROL_USES.
CONTROL_SOURCE = f'{CONTROL}.source'
MIX = 'mix'
# The source of a step at which a layer, such as a hold, gave the rig other commands than those of the picked source.
NO_SOURCE = 'none'
# The JSON list of the sources that have a share of the command samples, on each step that a pick rule mixes.
CONTROL_USES = f'{CONTROL}.uses'
# The share of the second source of the mix in the command samples, on each step that a pick rule mixes.
CONTROL_WEIGHT = f'{CONTROL}.weight'
# The events of a step, as a JSON list of ``Event``. A step with no event has no sample.
CONTROL_EVENT = f'{CONTROL}.event'
# The runtime metadata f'{CONTROL_END}.{source}' holds the ``PolicyEnd`` of the source that ended the run.
CONTROL_END = f'{CONTROL}.end'
SHADOW = 'shadow'


class Event(BaseModel):
    """A fact about the control of a step that its source does not show: a ``hold`` of the commands of the source
    ``role``."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    kind: Literal['hold']
    role: str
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


@dataclass(frozen=True)
class ControlSteps:
    """The source and the events of each step of a record, by its ``harness.step``."""

    source: tuple[str, ...]
    events: tuple[tuple[Event, ...], ...]


def control_steps(episode: Episode) -> ControlSteps:
    """The control of each step of ``episode``. A record with no source has no steps."""
    name = f'{OUTPUT_PREFIX}{CONTROL_SOURCE}'
    if name not in episode:
        return ControlSteps((), ())
    signal = episode[name]
    if HARNESS_STEP not in signal.timelines:
        raise ValueError(
            f'The record {episode.meta.get(META_UID)} has no step numbers on {HARNESS_STEP}: a harness wrote it before '
            'it numbered the steps. Leave the record out of the round, or record it again'
        )
    steps = np.asarray(signal.timestamps(HARNESS_STEP))
    if wrong := np.flatnonzero(steps != np.arange(len(steps))).tolist():
        raise ValueError(
            f'In the record {episode.meta.get(META_UID)}, {name} has not one sample at {HARNESS_STEP}={wrong[0]}'
        )
    events: list[tuple[Event, ...]] = [()] * len(steps)
    if (event_name := f'{OUTPUT_PREFIX}{CONTROL_EVENT}') in episode:
        recorded = episode[event_name]
        for step, text in zip(recorded.timestamps(HARNESS_STEP), recorded.values(), strict=True):
            events[step] = _EVENTS.validate_json(text)
    return ControlSteps(tuple(signal.values()), tuple(events))
