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

- A delta command (`JointDelta`, `CartesianDelta`) on a channel. A delta moves the arm one time from the pose it
  starts at, so a mix of two deltas has no clear target.
- Two command types on one channel, for example a joint target from the base and a pose from the manager. The two
  commands are not in one action space.
- A weight that is not in the range 0 to 1.

## The blend selector

`Blend(base, manager, weight=0.5)` in [`dagger.py`](../dagger.py) is a selector with the two sources of `Dagger`. On a
step where the manager sends commands, the rig gets the mix by `weight`. On the other steps, the rig gets the base
alone. The end of the manager ends the run at once. After the end of the base, the manager drives alone, and the run
ends at the first step where the manager sends no commands.

A pick rule gives a mix as `Mix(first, second, weight)` from [`selector.py`](../selector.py), where `weight` is the
share of `second`. The rule gives only the names and the weight. The selector loop calls `mix` on the commands of the
two named sources, so the record always agrees with the commands of the rig. The loop calls `mix` at each weight, so a
delta fails on its first step, also while the manager sends nothing. A source with no share can have ended or paused.

[`examples/blend.py`](../examples/blend.py) runs a blend for three steps. The manager sends commands on the second step
only:

```bash
uv run --locked python positronic/policy/examples/blend.py
```

The configuration `positronic.cfg.policy.blend` is for a simulator only. A released clutch holds the last target of
the manager, and the mix of that target with the base moves the arm.

## A weight from the confidence of the base

`weight` can be a function of the step of the base. Then the blend calls it on each step where the manager sends
commands, and the result is the share of the manager on that step. For example, the manager gets more of the mix when
the base is less confident:

```python
def doubt(base: Step) -> float:
    return 1.0 - base.outputs['confidence']

Blend(model, teleop, weight=doubt)
```

The function names the output that it reads. A result outside the range 0 to 1 fails the step. `control.weight`
records the share that the rig got on each step. The second blend of [`examples/blend.py`](../examples/blend.py) runs
this rule.

## The record of a mixed step

Each step of a `Mix` answer records these values:

| Output | Value |
| --- | --- |
| `policy.control.source` | `mix` when the weight is between 0 and 1. At the weight 0 or 1, the name of the one source that the rig got whole. |
| `policy.control.uses` | The JSON list of the sources that have a share of the commands, for example `["base", "manager"]`. |
| `policy.control.weight` | The share of the second source. |
| `policy.shadow.<source>.*` | The commands of each source that is not the source of the step. A mixed step records the commands of the two sources. |

`Blend` gives a `Mix` on each step before the end of the base, also at the weight 0. So each of these steps records
the weight. After the end of the base, a step records only the source.

The source `none` means a hold: a layer such as `SwitchHold` replaced the commands. So a mixed step never records
`none`. It does not record `base`, because the rig did not get the commands of the base. A selector refuses a source
with the name `mix`.
