"""The outputs that a selector records about the control of each step, and their reader.

A selector picks one of its roles at each step. It records the role as ``CONTROL_SOURCE``, the outputs of each role
under the role's name, and the commands of a role that did not drive under ``SHADOW``. ``control_steps`` reads the
source and the events of each step of a record by its ``harness.step``::

    steps = control_steps(episode)
    steps.source[k]  # 'base', 'manager' or 'none'
    steps.events[k]  # (Event(kind='hold', role='manager', cause='...'),) or ()
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, TypeAdapter

from positronic.dataset.episode import META_UID, Episode
from positronic.dataset.serializers import Serializers, expand_suffixed
from positronic.drivers.recording import HARNESS_STEP
from positronic.policy.keys import OUTPUT_PREFIX

# The role that the selector picked at this step. The command samples at this step are that role's commands.
# It is ``NO_SOURCE`` when a layer gave the rig other commands. A step with a source and no command sample means that
# the role sent nothing.
CONTROL_SOURCE = 'control.source'
# The source of a step at which a layer, such as a hold, gave the rig other commands than those of the picked role.
NO_SOURCE = 'none'
# The events of a step, as a JSON list of ``Event``. A step with no event has no sample.
CONTROL_EVENT = 'control.event'
# The runtime metadata f'{CONTROL_END}.{role}' holds the ``PolicyEnd`` of the role that ended the run.
CONTROL_END = 'control.end'
SHADOW = 'shadow'


class Event(BaseModel):
    """A fact about the control of a step that its source does not show: a ``hold`` of the commands of ``role``."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    kind: Literal['hold']
    role: str
    cause: str


_EVENTS = TypeAdapter(tuple[Event, ...])


def encode_events(events: Sequence[Event]) -> str:
    return _EVENTS.dump_json(tuple(events)).decode()


def role_outputs(role: str, outputs: Mapping[str, Any]) -> dict[str, Any]:
    return {f'{role}.{name}': value for name, value in outputs.items()}


def shadow_values(role: str, commands: Mapping[str, Any]) -> dict[str, Any]:
    """The plain values of the commands of a role that did not drive, as f'{SHADOW}.<role>.<channel><suffix>'."""
    return {
        name: value
        for channel, command in commands.items()
        for name, value in expand_suffixed(f'{SHADOW}.{role}.{channel}', Serializers.command(command))
    }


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
