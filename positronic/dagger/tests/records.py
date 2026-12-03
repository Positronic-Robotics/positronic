"""Records of a ``Dagger`` on a one-arm rig, as the harness writes them, for the tests of the reader, the license rule
and the training data."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pimm import Time
from positronic import keys
from positronic.dagger.license import RECORDED_ACTIVE_POLICY, SOURCE_META, LicenseRule
from positronic.dagger.reader import RECORDED_HOLD
from positronic.dataset.episode import Episode
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.dataset.signal import Signal
from positronic.drivers.recording import HARNESS_STEP, HARNESS_WALL, HARNESS_WORLD
from positronic.eval import keys as eval_keys
from positronic.policy.dagger import Dagger
from positronic.policy.keys import LICENSE

ARM = keys.ROBOT_COMMAND
GRIP = keys.TARGET_GRIP
STATE = keys.JOINTS
# The observation names of the rig. The record has ``robot_state.q`` for the observation ``robot_state``.
OBSERVATIONS = [keys.ROBOT_STATE]
# Signals of the record that are not observations of the rig: the ground truth of the simulator.
GROUND_TRUTH = ['sim_state', 'gt_state.objects.cube.pose']
# The owner of a step: the policy of the round, the base, or the teleoperator, the manager.
POLICY = Dagger.Role.BASE
TELEOPERATOR = Dagger.Role.MANAGER
PERIOD_NS = 20_000_000
ALLOWED = 'apache-2.0'
RULE = LicenseRule({ALLOWED})
# The licenses of the policy and the teleoperator, which the rule allows.
LICENSED = {f'{SOURCE_META[POLICY]}.{LICENSE}': ALLOWED, f'{SOURCE_META[TELEOPERATOR]}.{LICENSE}': ALLOWED}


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
    instructions: Mapping[int, str] | None = None,
    holds: Mapping[int, bool] | None = None,
) -> Episode:
    """The record whose step ``i`` the owner ``steps[i]`` drives, with the static items ``static``, as the harness
    writes it from the outputs of a ``Dagger``, added to the dataset at ``root``. Step ``i`` is at
    ``(i + 1) * PERIOD_NS``. Its observation and ground truth are ``[i]``, and its command is ``[10 + i]`` with the grip
    ``i``. Step ``grip_missing_at`` sends no grip. Step ``repeated_at`` is at the time of the step before it. Step ``i``
    in ``instructions`` records its instruction, and step ``i`` in ``holds`` records the start or the end of a hold.

    On the virtual clock, each sample of a step has the time of the step. On a ``rig``, the harness reads the
    observation between the step before and the step, and the owner, the command and the grip have later times in that
    order."""
    read, command, grip = (-PERIOD_NS // 2, 1_000, 2_000) if rig else (0, 0, 0)
    recorded: str | None = None
    with LocalDatasetWriter(root) as dataset, dataset.new_episode() as episode:
        for name, value in {keys.TASK: 'lift the cube', **static}.items():
            episode.set_static(name, value)
        for i, owner in enumerate(steps):
            ns = (i if i == repeated_at else i + 1) * PERIOD_NS
            for name in [STATE, *GROUND_TRUTH]:
                episode.append(name, np.array([float(i)]), _at(ns + read, i))
            if instructions is not None and i in instructions:
                episode.append(eval_keys.INSTRUCTION, instructions[i], _at(ns + read, i))
            if recorded != owner:
                episode.append(RECORDED_ACTIVE_POLICY, str(owner), _at(ns, i))
                recorded = owner
            if holds is not None and i in holds:
                episode.append(RECORDED_HOLD, holds[i], _at(ns, i))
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
