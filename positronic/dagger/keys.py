"""The names of a DAgger record: its control signals, its shadow actions and the press fields of a teleoperator."""

# The value of a missing license: a source that states no license, or that states the license `none`.
NO_LICENSE = 'none'

# The output of the control record of a ``Takeover``.
CONTROL_SOURCE = 'control.source'
# A ``Takeover`` outputs each shadow action of a source as f'{SHADOW}.{name}.{channel}'.
SHADOW = 'shadow'
# The observation key that a ``Takeover`` adds to the observation of its teleoperator: a ``ControlObservation`` as plain
# data.
CONTROL = 'control'
# The observation that a ``Takeover`` adds to the observation of its teleoperator for each arm, by ``keys.arm_channel``:
# the grip command that the rig got last, or the measured grip before the first one. So a teleoperator that takes over
# during a grasp keeps the grip that the policy commanded.
CONTROL_GRIP = 'control.grip'
# The press fields of an element of the teleoperator, beside its commands. A press field holds the time of the last
# press, or ``None`` before the first press, so a new value is a new press.
PRESS_TAKE_OVER = 'take_over'
PRESS_HAND_BACK = 'hand_back'
PRESS_FIELDS = frozenset({PRESS_TAKE_OVER, PRESS_HAND_BACK})
