"""The names of a DAgger run: a missing license, and the output that a ``SwitchHold`` adds."""

# The value of a missing license: a source that states no license, or that states the license `none`.
NO_LICENSE = 'none'

# The output that a ``SwitchHold`` adds at each step at which the rig starts or stops to hold the commands that it got
# last: true while it holds. The rig then gets no command of the owner that ``dagger.active_policy`` names.
HOLD = 'dagger.hold'
