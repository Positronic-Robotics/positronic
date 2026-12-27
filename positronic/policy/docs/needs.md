# What a policy needs

A policy states what it needs from a run in `meta()`, in the same way that it states its pose frames. The statement
is a `Needs` value from `positronic/policy/needs.py`:

```python
from positronic import keys
from positronic.policy.needs import Needs, needs_entry


def meta(self):
    return needs_entry(Needs(observations=(keys.WRIST_IMAGE, keys.TASK)))
```

- `observations`: the keys that each observation must hold.
- `pause_while_not_driving`: the policy cannot run in the background. This is a restriction, not a way to
  configure a selector. For example, phone touch control integrates motion while the clutch is down and cannot
  act as a background manager.

A policy with no `needs` entry needs nothing, and the default `Needs()` states the same.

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

The selector rejects shadowing a policy that requires `pause_while_not_driving`, whether the policy states it
in `meta()` or at startup. `Dagger` always needs the manager's commands to choose who drives. `Blend` needs
both steps. Neither can suspend those inputs.

Suspension stops calls, not elapsed time or outstanding work. A trajectory player may need to replan from the
measured state on handback. In either shadowing mode, `SwitchHold` checks commands after selection. Withholding
a command does not suspend the selected source.

## The check

`check(needs, observations)` raises one `UnmetNeeds` error naming each missing observation:

```
This run does not give what the policy needs.
  observation image.wrist: the run gives no image.wrist
The run gives the observations: descriptor, grip, image.exterior, robot_state.ee_pose, task
```

## The check in a run

A policy that learns its needs only as it starts writes its `needs` entry with `runtime.set_metadata` once,
before its first yield. Only one run on a runtime may write `needs`: a second write replaces the first.
`RemotePolicy` writes the needs that its server and the declared client stack state, as one entry, when its session
opens. A client fails with `PolicyCommandError` on a server `needs` entry that it cannot read.
The client accepts `"helpers": []` in published server and stack metadata, but rejects a nonempty list rather than
ignore a requirement. Every other join raises pydantic's `ValidationError` on a `needs` value that `Needs` does not accept.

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

The harness joins the needs of `policy.meta()` and the needs that the policy writes, after the policy starts, where
it reads the pose frames. It checks the keys of the first observation before it gives that observation to the
policy. If an observation is missing, the run stops before the first command and raises `UnmetNeeds`:

```
This run does not give what the policy needs.
  observation image.wrist: the run gives no image.wrist
  observation robot_state.ee_pose: the run gives no robot_state.ee_pose
The run gives the observations: descriptor, robot_state.dq, robot_state.q, robot_state.status
```

A `Sequential` joins the needs of its components: each observation once, and the pause when any
component states it. The harness, a selector, a server and codecs composed with `|` or `&` join two statements in the
same way.

The harness leaves out each pose whose frame the policy does not state, so a policy that needs `robot_state.ee_pose`
must also state its frame.

Each run of a policy does the check, for example one simulator trial. Replace `<config>` with the config of your
policy:

```bash
uv run --locked positronic eval run --eval=.sim.libero.object --policy=<config> --eval.trial_count=1
uv run --locked pytest positronic/policy/tests/test_harness.py -k needs
```

## The check in a selector

A selector keeps the `meta()` of each source under the name of the source, so the `needs` entry of a source is not
at the top. The needs of a source include the needs that its run writes as it starts. The selector checks each source
before calling any of them, using the first observation without the poses whose frame that source does not state.
It raises one `UnmetNeeds` error naming each missing observation and its source:

```
This run does not give what the sources of the selector need.
  model: observation robot_state.ee_pose: the run gives no robot_state.ee_pose
  model: observation image.wrist: the run gives no image.wrist
  person: observation grip: the run gives no grip
The run gives the observations: robot_state.ee_pose, task
```

## The example

[`examples/needs.py`](../examples/needs.py) states that a policy needs a wrist camera. The rig sends no wrist
camera, so the script prints the error of [the check](#the-check):

```bash
uv run --locked python positronic/policy/examples/needs.py
uv run --locked pytest positronic/policy/examples/tests/test_needs_example.py
uv run --locked pytest positronic/policy/tests/test_selector.py -k need
```
