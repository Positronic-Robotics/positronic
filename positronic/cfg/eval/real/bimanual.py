from collections.abc import Sequence

import numpy as np

from positronic import keys
from positronic.drivers.roboarm import command
from positronic.eval import Task
from positronic.eval import keys as eval_keys


def bimanual_trials(
    nominal_joints: Sequence[float], instruction: str, timeout: float | None, trial_count: int
) -> list[Task]:
    """Each trial moves both arms to ``nominal_joints`` with the grippers open. A person sets the scene."""
    start = {
        **{
            keys.arm_channel(eval_keys.ARM, side): command.JointPosition(np.asarray(nominal_joints))
            for side in keys.BIMANUAL_ARMS
        },
        **{keys.arm_channel(eval_keys.GRIPPER, side): 0.0 for side in keys.BIMANUAL_ARMS},
    }
    return [
        Task(
            instruction=instruction,
            timeout_sec=timeout,
            prepare_args=start,
            meta={eval_keys.TRIAL_INDEX: trial, eval_keys.TRIAL_COUNT: trial_count},
        )
        for trial in range(trial_count)
    ]
