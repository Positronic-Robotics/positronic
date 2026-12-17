from functools import partial

import configuronic as cfn

from positronic.cfg.embodiment import yam_bimanual
from positronic.cfg.eval.real.bimanual import bimanual_trials
from positronic.cfg.hardware.roboarm import YAM_NOMINAL_JOINTS
from positronic.eval import Eval


@cfn.config(embodiment=yam_bimanual, instruction='put the plastic bottles in the bin', timeout=60, trial_count=1)
def bimanual(embodiment, instruction: str, timeout: float | None, trial_count: int):
    """A real bimanual YAM eval: the operator sets the scene and annotates the outcome."""
    return Eval(embodiment, partial(bimanual_trials, YAM_NOMINAL_JOINTS, instruction, timeout, trial_count))
