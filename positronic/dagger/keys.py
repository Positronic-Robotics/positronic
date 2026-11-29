"""The names of a DAgger record: its sources, its control signals, its shadow actions and the fields of a helper."""

# The sources of a ``Takeover``: the policy, and the helper that can take over from it.
POLICY = 'policy'
TELEOPERATOR = 'teleoperator'
# The value of a missing license: a source that states no license, or that states the license `none`.
NO_LICENSE = 'none'

# The signals of the control record of a ``Takeover``.
CONTROL_SOURCE = 'control.source'
CONTROL_USES = 'control.uses'
CONTROL_EVENT = 'control.event'
# The record keeps each shadow action of a source as f'{SHADOW}.{name}.{channel}'.
SHADOW = 'shadow'
# The observation key that a ``Takeover`` adds to the observation of its helper: a ``ControlObservation`` as plain
# data.
CONTROL = 'control'
# The observation that a ``Takeover`` adds to the observation of its helper for each arm, by ``keys.arm_channel``: the
# grip command that the rig got last, or the measured grip before the first one. So a helper that takes over during a
# grasp keeps the grip that the policy commanded.
CONTROL_GRIP = 'control.grip'
# The press fields of an element of the helper, beside its commands. A press field holds the time of the last press,
# or ``None`` before the first press, so a new value is a new press.
HELPER_TAKE_OVER = 'take_over'
HELPER_HAND_BACK = 'hand_back'
HELPER_FIELDS = frozenset({HELPER_TAKE_OVER, HELPER_HAND_BACK})
