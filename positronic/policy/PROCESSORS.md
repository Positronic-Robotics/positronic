# Policy processor guide

Use this guide to choose and configure processors and interpret their recorded outputs. Each section
covers one processor or a family of related processors. Keep processor-specific options, examples and
edge cases here. The [Policy API](DESIGN.md) explains the shared contract for preparing, advancing
and composing runs.

## Selectors

A selector chooses whose commands drive the robot on each step. Use [DAgger](#dagger) to switch
between a model and an operator, [Blend](#blend) to mix their commands, or a
[custom pick rule](#custom-pick-rules) for other choices.

The selector prepares every source, including sources that can pause. If the base requires a wrist
image and the rig lacks one, the run fails before the operator can drive. Each source receives its
own selection of observations and sees only poses for which it declared a frame.

### DAgger

`Dagger(base, manager)` gives the manager control of the whole robot whenever it sends a command.
Otherwise the base drives. If the manager commands just the gripper, the arm receives no new target.
To keep control between replies, the teleop client uses `HoldLatestCommands` to emit a command on
every step, including early wakeups.

Choose what the base does during an intervention:

- **Keep running** (default). Both policies advance. Either can request the next call by time or answer. The selector
  records the base's commands as shadow predictions. The base can use a trajectory predicted
  during the intervention when the operator hands back control.
- **Pause** (`Dagger(base, manager, shadow_base=False)`). Only the manager advances and requests
  the next call. On handback the same base generator resumes with a fresh observation. Time passes
  and outstanding work can finish during the pause.

In [pause.py](examples/pause.py) a person drives steps two and three. On handback the base issues
its second waypoint if it paused, or its fourth if it kept running in shadow.

`--policy=.dagger` defaults to a remote model and the local teleop service. Use
`--policy.base.address.host` to select a model host and `--policy.manager` to select a different manager.

### Blend

`Blend(base, manager, weight=0.5)` runs both policies. When the manager sends commands, `weight`
is its share of the mix, from 0 (base only) to 1 (manager only). When the manager sends nothing,
the base drives alone.

**Use `positronic.cfg.policy.blend` only in simulation.** Releasing the clutch holds the manager's
last target. Mixing that target with the base's commands can still move the arm.

The weight can also be a function of the base's `Step`. For example, give the manager a larger
share when the model reports lower confidence:

```python
from positronic.policy import Step
from positronic.policy.dagger import Blend


def doubt(base: Step) -> float:
    return 1.0 - base.outputs['confidence']


policy = Blend(model, teleop, weight=doubt)
```

[blend.py](examples/blend.py) runs both versions. The [command mixing rules](docs/blend.md) apply
even at weights 0 and 1. In particular, a delta command fails even when the manager sends nothing.

### Custom pick rules

Pass named `Source` objects and a `pick` function to [`Selector(*sources, pick=...)`](selector.py).
By default the selector advances each live source, then calls `pick` with a mapping from source names
to steps. Return a name to select one source or `Mix(first, second, weight)` to give `second` a share
of the commands. [confidence_gate.py](examples/confidence_gate.py) shows how to switch based on
the model's confidence.

With `Source(name, role, policy, shadow=False)`, `pick` sees no step from that source. It can still
select the source by name or give it a nonzero share of a mix. Only then does the selector advance
it. A pending [help request](docs/help.md) can keep a driver paused until handback or the step after an answer.

Within each group of calls, helpers run before drivers. A helper finishing ends the rollout
immediately. When a driver finishes, the selector stops calling it and ends the rollout on the
first step when no helper drives. In both `Dagger` and `Blend`, the manager is a helper and the
base is a driver. If the base finishes during an intervention, the manager can drive until handback.

### Recorded outputs

Use [`step_sources`](control.py) to label each command with the source that drove its step.
For a DAgger `episode` with shadow predictions on a single-valued command `channel`:

```python
from positronic.policy.control import step_sources

sources = step_sources(episode)
labels = [sources[k] for k in episode[channel].timestamps('harness.step')]
base_shadow = list(episode[f'policy.shadow.base.{channel}'].values())
ends = {name: end for name, end in episode.static.items() if name.startswith('inference.policy.control.end.')}
```

[step_sources.py](examples/step_sources.py) prints the source of each step in a four-step run.
`step_sources` returns an empty tuple if the recording has no source signal. Otherwise it requires
one source sample per `harness.step`, numbered from zero.

| Recorded signal | Meaning |
|---|---|
| `policy.control.source` | The selected name, `mix` if two sources contributed, or `none` during a hold. |
| `policy.control.uses` | JSON list of the sources with a nonzero share in a `Mix`. |
| `policy.control.weight` | The second source's share in a `Mix`, including 0 and 1. |
| `policy.control.event` | JSON list of events on a step with an event. A `hold` names the source and the reason. |
| `policy.<source>.<name>` | A step output from that source. |
| `policy.shadow.<source>.<channel><suffix>` | Commands from a source that did not drive alone, with the same signal suffixes as the rig's commands. |

A step with two contributors records both sets of original commands as shadows. `Blend` records a
weight of zero when the base drives alone while both policies are live. After the base ends, the
manager drives without a mix. A named source with no command sample sent nothing. By contrast,
`none` can mean that [SwitchHold](../dagger/hold.py) withheld the selected commands.

The episode stores each source's session metadata under `inference.policy.<source>` and the final
`PolicyEnd` under `inference.policy.control.end.<source>` for the source that ended the rollout.
