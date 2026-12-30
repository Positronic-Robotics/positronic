# What a policy needs

A run declares its inputs at the first yield. It can choose them after opening a session, in the same scope
that handles observations:

```python
from positronic import keys
from positronic.policy import Capabilities, Policy, PolicyEnd, PolicyGenerator, Runtime, Signature


class Inspect(Policy):
    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        obs = yield Signature(required=(keys.WRIST_IMAGE,), optional=(keys.TASK,))
        print(obs[keys.WRIST_IMAGE], obs.get(keys.TASK))
        return PolicyEnd.COMPLETE
```

A signature describes everything the run may consume. Include the [decision time and tick](../DESIGN.md)
if the run reads them. A parent may withhold optional inputs.

`required` and `optional` accept iterables of names and store them as frozen sets. A name in both is
required. A run can choose names before it receives any values. For example, to accept every primary camera:

```python
cameras = {name for name in capabilities.observations if keys.is_camera(name)}
obs = yield Signature(optional=cameras)
```

A bare `obs = yield` leaves input selection to the caller. `obs = yield Signature()` asks for nothing.

## The pause

The parent decides when to advance a child. `Dagger(base, manager)` advances both policies and records the
commands of the one that does not drive as its shadow. `Dagger(base, manager, shadow_base=False)` leaves the
base suspended during intervention. It resumes the same generator with a fresh observation on handback.

[`examples/pause.py`](../examples/pause.py) runs the same waypoint program twice. A person drives steps two and
three. With `shadow_base=False`, the program gives its second waypoint on handback. With the default, it gives
its fourth, and the recording has the second and third as shadow commands.

```bash
uv run --locked python positronic/policy/examples/pause.py
uv run --locked pytest positronic/policy/examples/tests/test_pause_example.py
```

A custom selector chooses per source with `Source(name, role, policy, shadow=False)`. The pick rule sees the
steps of the shadowed sources only. It can still select any source by name or give it a share of a `Mix`.
The selector advances an unshadowed source only if selected. While a [help request](help.md) holds the rig,
it skips unshadowed drivers until handback or the step after an answer.

`Dagger` always needs the manager's commands to choose who drives. `Blend` needs both steps.

Suspension stops calls, not elapsed time or outstanding work. A trajectory player may need to replan from the
measured state on handback. In either shadowing mode, `SwitchHold` checks commands after selection. Withholding
a command does not suspend the selected source.

## The check

`signature.resolve(offered)` checks names without reading any values. The harness and replay resolve the
outer run against each snapshot after adding the clock and withholding poses whose frames the policy did
not state. A missing required input raises `UnmetNeeds` before the policy receives that observation:

```
This run does not give what the policy needs.
  observation image.wrist: the run gives no image.wrist
The run gives the observations: descriptor, grip, image.exterior, robot_state.ee_pose, task
```

## The check in a run

A parent resolves each child in the child's names and translates its dependencies to its own inputs.
`Sequential` lets each parent prepare its child. A codec that renames a field requests its source;
`Periodic` supplies the sample index itself. A bare `run.send(obs)` does not perform input selection for
you. Resolving names does not change which sensors the harness samples or what it records.

A function has no run signature. In `Sequential(schedule, codec)`, `codec.wrap(infer)` runs inside the
submitted call. A missing input known only to that codec is detected during encoding, not preparation.
In `Sequential(codec, schedule)`, the codec runs as a processor and declares its inputs at preparation.

### Published servers

The published `needs` entry in server and client stack metadata is a minimum, **not** an exhaustive list
of inputs. `RemotePolicy` translates it to a run signature when the session opens. The server may still
consume other state fields. Invalid entries raise `PolicyCommandError`. A client accepts `"helpers": []`
and `"pause_while_not_driving": false` in legacy metadata but rejects active requirements it cannot enforce.

Each output of a camera travels on ask (`keys.travels_on_ask`), for example a depth image or a right stereo view. So
does the meta of a camera, `camera_meta.<camera>`. The declared stack, and so the server, gets an output or a meta only
where those needs name its key. The key of a camera does not ask
for its outputs. Where those needs name a camera (`keys.is_camera`), each camera travels on ask too:

| The needs name | Of the cameras and their outputs, the server gets |
|---|---|
| no camera and no output | every camera, and no output |
| `image.exterior` | `image.exterior` |
| `image.exterior.depth` | every camera, and `image.exterior.depth` |
| `image.exterior.right` | every camera, and `image.exterior.right` |
| `image.exterior` and `image.exterior.right` | `image.exterior` and `image.exterior.right` |

[Signals of a camera](../../CAMERA_OUTPUTS.md) gives the keys of the outputs. `image_observation` states the cameras
that it reads as needs, so a server whose codec or client stack holds it gets only those cameras. The `encode_depth`
codec states the depth keys that it reads, so a stack that holds it names them. A codec that reads another camera or an
output must state it too, with `observations_entry`.

## The check in a selector

A selector merges the requirements of all sources, including a suspended base. During preparation it
rejects a source that requires a pose whose frame only a sibling declared. Each source receives only
the poses for which it declared frames. A source that leaves its inputs unspecified may receive the
whole offer without widening the inputs of a sibling.

## The example

[`examples/needs.py`](../examples/needs.py) states that a policy needs a wrist camera. The rig sends no wrist
camera, so the script prints the error of [the check](#the-check):

```bash
uv run --locked python positronic/policy/examples/needs.py
uv run --locked pytest positronic/policy/examples/tests/test_needs_example.py
uv run --locked pytest positronic/policy/tests/test_selector.py -k need
```
