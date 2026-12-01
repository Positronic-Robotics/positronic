from collections.abc import Callable
from functools import partial
from typing import Any

import configuronic as cfn
import numpy as np

from positronic.cfg.embodiment import droid
from positronic.cfg.eval import load_reference_image
from positronic.cfg.eval.real.tasks import BATTERIES_TASK, SCISSORS_TASK, SPOONS_TASK, TOWELS_TASK, UNIFIED_TASK
from positronic.cfg.hardware.roboarm import FRANKA_JOINTS_SPREAD, FRANKA_NOMINAL_JOINTS
from positronic.drivers.roboarm import command
from positronic.eval import Eval, Task
from positronic.eval import keys as eval_keys


def _droid_trial(
    instruction: str,
    timeout: float | None,
    meta: dict[str, Any] | None = None,
    *,
    reference_image: np.ndarray | None = None,
) -> Task:
    """One droid trial. A person fills the tote before the trial, so the trial asks for no scene."""
    # The arm's own controller homes it. DROID's impedance gains run the home in the software torque loop, and a
    # home after a policy episode then stops on the power limit reflex.
    start_pose = command.sampled_joints(FRANKA_NOMINAL_JOINTS, FRANKA_JOINTS_SPREAD)
    return Task(
        instruction=instruction,
        reference_image=reference_image,
        timeout_sec=timeout,
        prepare_args={eval_keys.ARM: start_pose, eval_keys.GRIPPER: 0.0},
        meta=meta or {},
    )


@cfn.config(instruction=UNIFIED_TASK, timeout=None)
def attended_trials(instruction: str, timeout: float | None, reference_image: str | None = None) -> Callable[[], Task]:
    """The trials an attended droid run gets, one per press. Without a ``timeout`` the operator ends
    the episode."""
    return partial(_droid_trial, instruction, timeout, reference_image=load_reference_image(reference_image))


def _planned_trials(instruction: str, timeout: float | None, trial_count: int) -> list[Task]:
    return [
        _droid_trial(instruction, timeout, {eval_keys.TRIAL_INDEX: trial, eval_keys.TRIAL_COUNT: trial_count})
        for trial in range(trial_count)
    ]


@cfn.config(embodiment=droid, timeout=180, trial_count=1)
def _droid_pick_place(embodiment, instruction, timeout, trial_count):
    """A real droid tote pick-and-place eval: the embodiment is the physical Franka, the task carries the instruction.

    The outcome is the operator's annotation, since real has no ground-truth source to compute one from.
    """
    return Eval(embodiment, partial(_planned_trials, instruction, timeout, trial_count))


pick_place = _droid_pick_place.override(instruction=UNIFIED_TASK)
pick_place_towels = _droid_pick_place.override(instruction=TOWELS_TASK)
pick_place_spoons = _droid_pick_place.override(instruction=SPOONS_TASK)
pick_place_scissors = _droid_pick_place.override(instruction=SCISSORS_TASK)
pick_place_batteries = _droid_pick_place.override(instruction=BATTERIES_TASK)
