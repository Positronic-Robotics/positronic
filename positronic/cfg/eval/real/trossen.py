from functools import partial

import configuronic as cfn

from positronic.cfg.embodiment import trossen
from positronic.cfg.eval.real.bimanual import bimanual_trials
from positronic.cfg.hardware.roboarm import TROSSEN_NOMINAL_JOINTS
from positronic.eval import Eval


@cfn.config(embodiment=trossen, instruction='pick up the roll of tape', timeout=60, trial_count=1)
def bimanual(embodiment, instruction: str, timeout: float | None, trial_count: int):
    """A real bimanual Trossen WidowX AI eval: the operator sets the scene and annotates the outcome."""
    return Eval(embodiment, partial(bimanual_trials, TROSSEN_NOMINAL_JOINTS, instruction, timeout, trial_count))
