"""The names of a DAgger run: a missing license, and the observation that a ``SwitchHold`` adds."""

# The value of a missing license: a source that states no license, or that states the license `none`.
NO_LICENSE = 'none'

# The observation that a ``SwitchHold`` adds to the observation of its policy for each arm, by ``keys.arm_channel``:
# the grip command that the rig got last, or the measured grip before the first one. So a teleoperator that takes over
# during a grasp keeps the grip that the policy commanded.
CONTROL_GRIP = 'control.grip'
