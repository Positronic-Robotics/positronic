"""Records of a ``Dagger`` on a one-arm rig, as the harness writes them, for the tests of the reader, the license rule
and the training data."""

from collections.abc import Mapping, Sequence
from itertools import groupby
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from pimm import Time
from positronic import keys
from positronic.dagger.license import LicenseRule
from positronic.dataset.episode import Episode
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.dataset.signal import Signal
from positronic.drivers.recording import HARNESS_STEP, HARNESS_WALL, HARNESS_WORLD
from positronic.eval import keys as eval_keys
from positronic.policy.control import CONTROL_EVENT, CONTROL_SOURCE, Event, encode_events, step_sources
from positronic.policy.dagger import BASE, MANAGER
from positronic.policy.keys import LICENSE, OUTPUT_PREFIX, POLICY_META

ARM = keys.ROBOT_COMMAND
GRIP = keys.TARGET_GRIP
STATE = keys.JOINTS
# The observation names of the rig. The record has ``robot_state.q`` for the observation ``robot_state``.
OBSERVATIONS = [keys.ROBOT_STATE]
# Signals of the record that are not observations of the rig: the ground truth of the simulator.
GROUND_TRUTH = ['sim_state', 'gt_state.objects.cube.pose']
SOURCE = f'{OUTPUT_PREFIX}{CONTROL_SOURCE}'
# The owner of a step: the policy of the round, the base, or the teleoperator, the manager.
POLICY = BASE
TELEOPERATOR = MANAGER
PERIOD_NS = 20_000_000
ALLOWED = 'apache-2.0'
RULE = LicenseRule({ALLOWED})
# The licenses of the policy and the teleoperator, which the rule allows.
LICENSED = {f'{POLICY_META}.{POLICY}.{LICENSE}': ALLOWED, f'{POLICY_META}.{TELEOPERATOR}.{LICENSE}': ALLOWED}


def _at(ns: int, step: int) -> Time:
    """The time ``ns`` on the world clock at step ``step``. The wall clock moves at each step, also when the world clock
    does not."""
    return Time(**{HARNESS_WORLD: ns, HARNESS_WALL: ns + 7 + step, HARNESS_STEP: step})


def write_record(
    root: Path,
    steps: Sequence[str],
    *,
    grip_missing_at: int | None = None,
    rig: bool = False,
    repeated_at: int | None = None,
    static: Mapping[str, Any] = LICENSED,
    instructions: Mapping[int, str] = MappingProxyType({0: 'lift the cube'}),
    events: Mapping[int, Event] | None = None,
) -> Episode:
    """The record whose step ``i`` has the source ``steps[i]``, with the static items ``static``, as the harness
    writes it from the outputs of a ``Dagger``, added to the dataset at ``root``. Step ``i`` is at
    ``(i + 1) * PERIOD_NS``. Its observation and ground truth are ``[i]``, and its command is ``[10 + i]`` with the grip
    ``i``. Step ``grip_missing_at`` sends no grip. Step ``repeated_at`` is at the time of the step before it. Step ``i``
    in ``instructions`` records its instruction, and the static ``task`` is the last of them. Step ``i`` in ``events``
    records its event.

    On the virtual clock, each sample of a step has the time of the step. On a ``rig``, the harness reads the
    observation between the step before and the step, and the source, the command and the grip have later times in that
    order."""
    read, command, grip = (-PERIOD_NS // 2, 1_000, 2_000) if rig else (0, 0, 0)
    with LocalDatasetWriter(root) as dataset, dataset.new_episode() as episode:
        last = {keys.TASK: instructions[max(instructions)]} if instructions else {}
        for name, value in {**last, **static}.items():
            episode.set_static(name, value)
        for i, owner in enumerate(steps):
            ns = (i if i == repeated_at else i + 1) * PERIOD_NS
            for name in [STATE, *GROUND_TRUTH]:
                episode.append(name, np.array([float(i)]), _at(ns + read, i))
            if i in instructions:
                episode.append(eval_keys.INSTRUCTION, instructions[i], _at(ns + read, i))
            episode.append(SOURCE, str(owner), _at(ns, i))
            if events is not None and i in events:
                episode.append(f'{OUTPUT_PREFIX}{CONTROL_EVENT}', encode_events([events[i]]), _at(ns, i))
            episode.append(ARM, np.array([10.0 + i]), _at(ns + command, i))
            if i != grip_missing_at:
                episode.append(GRIP, float(i), _at(ns + grip, i))
    return LocalDataset(root)[-1]


def values(signal: Signal) -> list[float]:
    """The first number of each value of ``signal``."""
    return [float(value[0]) for value in signal.values()]


def step_numbers(signal: Signal) -> list[int]:
    """The step number of each sample of ``signal``."""
    return list(signal.timestamps(HARNESS_STEP))


def owners(record: Episode) -> list[str]:
    """The source of each run of steps of ``record`` that have one source."""
    return [source for source, _ in groupby(step_sources(record))]
