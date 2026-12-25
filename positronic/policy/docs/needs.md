# What a policy needs

A policy states what it needs from a run in `meta()`, in the same way that it states its pose frames. The statement
is a `Needs` value from `positronic/policy/needs.py`:

```python
from positronic import keys
from positronic.policy.needs import Needs, needs_entry


def meta(self):
    return needs_entry(Needs(observations=(keys.WRIST_IMAGE, keys.TASK), helpers=('manager',)))
```

- `observations`: the keys that each observation must hold.
- `helpers`: the roles that the run must fill. A `manager` is a role that can drive, such as a person.
- `pause_while_not_driving`: do not call the policy on a step that it does not drive. [The pause](#the-pause) tells
  which policy sets it.

A policy with no `needs` entry needs nothing, and the default `Needs()` states the same. A policy states only its
own needs. A policy that combines other policies reads their needs, and does not set them.

## The pause

A selector runs a base and a manager, and on each step one of them drives. By default, the selector calls each
policy on each step. The record then keeps the commands of the policy that does not drive, as its shadow.

An open-loop program, such as the ASPIRE bridge, sets `pause_while_not_driving=True`. Each call moves the clock of
the program and judges its open move. If the selector calls the program while a person moves the arm, a move of the
program can end as stopped or timed out. With the pause, the selector does not call the program while it does not
drive, and the record has no shadow of the program on those steps. "No shadow" does not mean that the program agreed.

A model states nothing and keeps the default. The loop calls it on each step and records its shadow.

### The loop

On each step the loop does these operations in this sequence:

1. It calls each helper, then each driver that does not pause.
2. It gives the steps of those sources to the pick rule.
3. If the rule picks a source that pauses, or a `Mix` that gives such a source a share, the loop calls that source
   with the observation of this step.

So a source that pauses gets a fresh observation when it drives, and it gets no call on a step that it does not
drive. A source drives a mixed step when it has a share of the commands. At a hand back it continues from the call
where it stopped.

While a help request holds the rig, the loop does not do operation 3 on a step that only drivers drive (see
[`help.md`](help.md)). The rig gets no commands on that step, so a call would use up a move of the program.

A pick rule does not get a step for a source that pauses. It can return the name of that source, or a `Mix` that
gives it a share. The rule of `Dagger` reads the commands of the manager on each step, so `Dagger` refuses a manager
that pauses. The rule of `Blend` reads the steps of the base and the manager, so `Blend` refuses a base or a manager
that pauses.

[`examples/pause.py`](../examples/pause.py) runs a program in `Dagger`, with a person who drives the second and the
third step. With the pause, the program drives its second waypoint at the hand back. Without the pause, it drives its
fourth waypoint, and the record has its shadow on the steps of the person:

```bash
uv run --locked python positronic/policy/examples/pause.py
uv run --locked pytest positronic/policy/examples/tests/test_pause_example.py
```

### Limits

The pause stops the calls. It does not change what the program has in progress. A program that plays a chunk must
plan its open move again from the measured state at the hand back, so that no part of an old chunk goes to the arm.

A selector reads the pause only from `meta()` ([The check in a run](#the-check-in-a-run)). It
raises `ValueError` as it starts when the run of a source writes the pause and the `meta()` of the source does not
state it. A local wrapper around a remote source, such as `Metadata(needs_entry(Needs(pause_while_not_driving=True)))`
in a `Sequential`, states the pause.

## The check

`check(needs, observations, helpers)` compares the needs with what a run gives. It raises one `UnmetNeeds` error
that names each missing item:

```
This run does not give what the policy needs.
  observation image.wrist: the run gives no image.wrist
The run gives the observations: descriptor, grip, image.exterior, robot_state.ee_pose, task
The run gives the helpers: none
```

## The check in a run

A policy that learns its needs only as it starts writes its `needs` entry with `runtime.set_metadata` once,
before its first yield. Only one run on a runtime may write `needs`: a second write replaces the first.
`RemotePolicy` writes the needs that its server and the declared client stack state, as one entry, when its session
opens. A client fails with `PolicyCommandError` on a server `needs` entry that it cannot read.
Every other join raises pydantic's `ValidationError` on a `needs` value that `Needs` does not accept.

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
policy. The harness has no helpers, so a policy that needs a helper fails when it runs alone. The run stops before
the first command, and the call to perform the task raises `UnmetNeeds`:

```
This run does not give what the policy needs.
  observation image.wrist: the run gives no image.wrist
  observation robot_state.ee_pose: the run gives no robot_state.ee_pose
  helper manager: the run has no manager
The run gives the observations: descriptor, robot_state.dq, robot_state.q, robot_state.status
The run gives the helpers: none
```

A `Sequential` joins the needs of its components: each observation and helper once, and the pause when any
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
itself, on the first observation, before it calls any source:

- A source gets the observation without the poses whose frame it does not state.
- A source gets as its helpers the names of the other sources with the helper role. A helper can need another
  helper of the same selector. A source is never its own helper, and a driver never meets the need of a helper.

In `Dagger`, the base gets the helper `manager`, so a base that needs a manager starts. The selector raises one
`UnmetNeeds` error with each missing item of each source, before the first command. Each item names its source:

```
This run does not give what the sources of the selector need.
  model: observation robot_state.ee_pose: the run gives no robot_state.ee_pose
  model: observation image.wrist: the run gives no image.wrist
  model: helper coach: the run has no coach
  person: helper person: the run has no person
The run gives the observations: robot_state.ee_pose, task
The selector gives the helpers: person
```

## The example

[`examples/needs.py`](../examples/needs.py) states that a policy needs a wrist camera. The rig sends no wrist
camera, so the script prints the error of [the check](#the-check). Then a base that needs a manager runs alone and
fails, and it starts in `Dagger`:

```bash
uv run --locked python positronic/policy/examples/needs.py
uv run --locked pytest positronic/policy/examples/tests/test_needs_example.py
uv run --locked pytest positronic/policy/tests/test_selector.py -k need
```
