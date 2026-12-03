"""The robot seam: the robot spec, its loader and its check.

A robot spec lives outside the ``positronic`` package. positronic loads it only by its name: a data file that ends in
``.robot.yaml``, or an import path ``module:attr``.
"""

from positronic.simulator.robot_spec.spec import (
    Arm,
    Camera,
    Command,
    CommandKind,
    ControlFrame,
    DataSpec,
    Engine,
    SpecError,
    arm_channels,
    engine_value,
    grip_arms,
)
from positronic.simulator.robot_spec.spec_source import check, load
