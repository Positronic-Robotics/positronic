from dataclasses import dataclass
from typing import ClassVar

from .. import heat
from ..heat import Heat, MotorReading, Sensor
from ..models import YAM_JOINT_NAMES

__all__ = ['DEFAULT_HEAT_LIMITS', 'MOTORS', 'Heat', 'HeatLimits', 'MotorReading', 'Sensor']

# The motors of a YAM chain, in the order of its temperature readings
MOTORS = (*YAM_JOINT_NAMES, 'gripper')


@dataclass(frozen=True)
class HeatLimits(heat.HeatLimits):  # NOLINT(dup_struct): a subclass of heat.HeatLimits that sets the YAM levels
    """The motor temperatures in C at which the driver parks the arm and powers it off, and opens it again.

    Each DM motor reads a MOS temperature, of its MOSFETs, and a rotor temperature, of its coil. At a cutoff the motor
    leaves enable mode, so its torque goes to zero and the arm falls: a YAM arm has no brakes. The MOS cutoff is 120 C.
    The rotor cutoff is the ``OT_Value`` register of the motor, and the vendor advises 100 C at most. Each stop level is
    below its cutoff, so that the arm parks before a motor cuts out. The park can heat a rotor by 11 C, so the rotor
    stop level is more than 11 C below 100 C.

    After the arm stops hot, the driver keeps each ready call for ``recheck_s`` with the chain closed, so that the
    motors stay off while they cool. Then it opens the chain and reads them again.
    """

    MOTORS: ClassVar[tuple[str, ...]] = MOTORS
    rotor_stop_c: float = 85.0
    mos_stop_c: float = 110.0
    resume_c: float = 60.0


DEFAULT_HEAT_LIMITS = HeatLimits()
