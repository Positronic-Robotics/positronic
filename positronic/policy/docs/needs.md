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

The harness reads the `needs` entry of `policy.meta()` after the policy starts, where it reads the pose frames. It
checks the keys of the first observation before it gives that observation to the policy. The harness has no
helpers, so a policy that needs a helper fails when it runs alone. The run stops before the first command, and the
call to perform the task raises `UnmetNeeds`:

```
This run does not give what the policy needs.
  observation image.wrist: the run gives no image.wrist
  observation robot_state.ee_pose: the run gives no robot_state.ee_pose
  helper manager: the run has no manager
The run gives the observations: descriptor, robot_state.dq, robot_state.q, robot_state.status
The run gives the helpers: none
```

In a `Sequential`, at most one component states needs. The sequence keeps that entry whole, and it refuses a second
one.

The harness leaves out each pose whose frame the policy does not state, so a policy that needs `robot_state.ee_pose`
must also state its frame. A remote run writes the metadata of its server under `server`, so the harness does not
check the needs of a server.

Each run of a policy does the check, for example one simulator trial. Replace `<config>` with the config of your
policy:

```bash
uv run --locked positronic eval run --eval=.sim.libero.object --policy=<config> --eval.trial_count=1
uv run --locked pytest positronic/policy/tests/test_harness.py -k needs
```

## The check in a selector

A selector keeps the `meta()` of each source under the name of the source, so the `needs` entry of a source is not
at the top. The selector checks each source itself, on the first observation, before it calls any source:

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
