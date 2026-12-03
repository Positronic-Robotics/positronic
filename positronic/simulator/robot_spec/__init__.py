"""The robot seam: the robot spec, its load and its check.

A robot spec is a file that ends in ``.robot.yaml``, outside the ``positronic`` package. positronic loads it by its
path.
"""

from positronic.simulator.robot_spec.spec import (
    Arm,
    Camera,
    Command,
    CommandKind,
    ControlFrame,
    DataSpec,
    Engine,
    Intrinsics,
    SpecError,
    arm_channels,
    check,
    engine_value,
    grip_arms,
    load,
)
