# Mix two sets of commands

`mix(base, manager, weight)` in [`blend.py`](../blend.py) gives the commands that the rig gets when a selector mixes
two policies. `weight` is the share of the manager, from 0 to 1. The rules come from the note on blended DAgger
(#1526).

```python
from positronic.policy.blend import mix

commands = mix(base_step.commands, manager_step.commands, 0.5)
```

[`examples/mix.py`](../examples/mix.py) mixes two poses at the weights 0, 0.5 and 1 and prints them:

```bash
uv run --locked python positronic/policy/examples/mix.py
```

## What `mix` does

- At the weight 0, the rig gets the commands of the base, and nothing else. At the weight 1, the rig gets the commands
  of the manager, and nothing else. So a channel that only the manager sends gets no command at the weight 0.
- Between 0 and 1, a channel that both policies send gets the mix, as `interpolate_commands` gives it. A pose moves
  its position on a straight line and its rotation on the shortest arc. A joint target and a number move on a straight
  line. A value that has no mix, for example a `bool`, keeps the command of the base.
- Between 0 and 1, a channel that only one policy sends keeps the command of that policy.

## What `mix` refuses

`mix` raises `ValueError` at each weight for these inputs:

- A delta command (`JointDelta`, `CartesianDelta`) on a channel. A delta moves the arm one time from the measured
  pose, so a mix of two deltas has no clear target.
- Two command types on one channel, for example a joint target from the base and a pose from the manager. The two
  commands are not in one action space.
- A weight that is not in the range 0 to 1.

## The record of a mixed step

A selector that mixes records a step with a weight between 0 and 1 in this way. `policy.control.source` is `mix`.
`policy.control.uses` is the list of the roles that the step mixes. `policy.control.weight` is the share of the manager.
The source `none` means a hold: a layer such as `SwitchHold` replaced the commands. So a mixed step never records
`none`. At the weight 0 or 1, the source names the one role that drives. `mix` does not write the record.

TODO: the blend selector (plan PR 10) builds this rule.
