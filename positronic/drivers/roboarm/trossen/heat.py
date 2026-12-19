from dataclasses import dataclass
from typing import ClassVar

from .. import heat
from ..models import TROSSEN_JOINT_NAMES


@dataclass(frozen=True)
class HeatLimits(heat.HeatLimits):  # NOLINT(dup_struct): a subclass of heat.HeatLimits that sets the Trossen levels
    """The motor temperatures in C at which the Trossen driver parks the arm at rest and sets it idle, and opens it
    again.

    Each motor reads the temperature of its rotor, and of its driver, which is the MOSFET stage (``mos``). Past a limit
    of its own, the controller sets the arm idle with ``joint_overheated``, and an idle arm away from rest falls.
    Trossen does not publish that limit, so these levels are a conservative guess that a test on the arm must check.
    """

    MOTORS: ClassVar[tuple[str, ...]] = (*TROSSEN_JOINT_NAMES, 'gripper')
    rotor_stop_c: float = 80.0
    mos_stop_c: float = 80.0
    resume_c: float = 60.0


DEFAULT_HEAT_LIMITS = HeatLimits()
