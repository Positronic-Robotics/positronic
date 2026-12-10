"""The outputs that a selector records about the control of each step, and their reader.

A selector picks one of its named sources at each step, or a mix of two. It records the name, or ``MIX``, as
``CONTROL_SOURCE``, the outputs of each source under its name, and the commands of a source that did not drive under
``SHADOW``. Each source observes whether the selector has a helper, and the state of the help request of a driver.
The names live in ``positronic_policy.control``, and this module re-exports them. ``step_sources`` reads the source of
each step of a record by its ``harness.step``::

    sources = step_sources(episode)
    sources[k]  # 'base' or 'manager'
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from positronic_policy.control import CONTROL as CONTROL
from positronic_policy.control import CONTROL_END as CONTROL_END
from positronic_policy.control import CONTROL_HAS_HELPER as CONTROL_HAS_HELPER
from positronic_policy.control import CONTROL_HELP as CONTROL_HELP
from positronic_policy.control import CONTROL_HELP_ANSWER as CONTROL_HELP_ANSWER
from positronic_policy.control import CONTROL_LAST_HELP_ANSWER as CONTROL_LAST_HELP_ANSWER
from positronic_policy.control import CONTROL_SOURCE as CONTROL_SOURCE
from positronic_policy.control import CONTROL_USES as CONTROL_USES
from positronic_policy.control import CONTROL_WAITING_HELP as CONTROL_WAITING_HELP
from positronic_policy.control import CONTROL_WEIGHT as CONTROL_WEIGHT
from positronic_policy.control import MIX as MIX
from positronic_policy.control import NO_SOURCE as NO_SOURCE
from positronic_policy.control import SHADOW as SHADOW
from positronic_policy.control import source_outputs as source_outputs

from positronic.dataset.episode import META_UID, Episode
from positronic.dataset.serializers import Serializers, expand_suffixed
from positronic.drivers.recording import HARNESS_STEP
from positronic.policy.keys import OUTPUT_PREFIX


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
