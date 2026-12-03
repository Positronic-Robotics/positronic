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

TODO: Make each selector obey `pause_while_not_driving`.

## The check

`check(needs, observations, helpers)` compares the needs with what a run gives. It raises one `UnmetNeeds` error
that names each missing item:

```
This run does not give what the policy needs.
  observation image.wrist: the run gives no image.wrist
The run gives the observations: descriptor, grip, image.exterior, robot_state.ee_pose, task
The run gives the helpers: none
```

In a `Sequential`, at most one component states needs. The sequence keeps that entry whole, and it refuses a second
one.

## The example

[`examples/needs.py`](../examples/needs.py) states that a policy needs a wrist camera. The rig sends no wrist
camera, so the script prints the error above:

```bash
uv run --locked python positronic/policy/examples/needs.py
uv run --locked pytest positronic/policy/examples/tests/test_needs_example.py
```
