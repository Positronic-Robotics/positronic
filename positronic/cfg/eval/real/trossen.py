from functools import partial

import configuronic as cfn
import numpy as np

from positronic.cfg.embodiment import trossen, trossen_bimanual
from positronic.cfg.eval.real.bimanual import bimanual_trials
from positronic.cfg.hardware.roboarm import TROSSEN_NOMINAL_JOINTS
from positronic.drivers.roboarm import command
from positronic.eval import Eval, Task
from positronic.eval import keys as eval_keys


def _trials(instruction: str, timeout: float | None, trial_count: int) -> list[Task]:
    """Each trial moves the arm to the nominal pose and opens the gripper. A person sets the scene."""
    start = {eval_keys.ARM: command.JointPosition(np.asarray(TROSSEN_NOMINAL_JOINTS)), eval_keys.GRIPPER: 0.0}
    return [
        Task(
            instruction=instruction,
            timeout_sec=timeout,
            prepare_args=start,
            meta={eval_keys.TRIAL_INDEX: trial, eval_keys.TRIAL_COUNT: trial_count},
        )
        for trial in range(trial_count)
    ]


@cfn.config(embodiment=trossen, instruction='pick up the roll of tape', timeout=60, trial_count=1)
def single(embodiment, instruction: str, timeout: float | None, trial_count: int):
    """A real Trossen WidowX AI eval: the operator sets the scene and annotates the outcome."""
    return Eval(embodiment, partial(_trials, instruction, timeout, trial_count))


@cfn.config(embodiment=trossen_bimanual, instruction='pick up the roll of tape', timeout=60, trial_count=1)
def bimanual(embodiment, instruction: str, timeout: float | None, trial_count: int):
    """A real bimanual Trossen WidowX AI eval: the operator sets the scene and annotates the outcome."""
    return Eval(embodiment, partial(bimanual_trials, TROSSEN_NOMINAL_JOINTS, instruction, timeout, trial_count))
