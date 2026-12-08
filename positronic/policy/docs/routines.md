# Routines: a policy made of calls

A policy whose `run` is a generator can run other policies as calls, wait for a function that it submits, and ask a
question. `positronic/policy/routines.py` holds these routines. `Sequential` is different: it nests processors, and
each outer one decides when it runs the inner one.

```python
from positronic.policy.base import Policy, PolicyEnd, PolicyRun, Runtime
from positronic.policy.needs import Needs
from positronic.policy.routines import OperatorControl, ask, joined_meta, run_policy, wait_for


class PickCube(Policy):
    def __init__(self, *, locate, move_to: Policy, grasp: Policy, check) -> None:
        self.locate, self.move_to, self.grasp, self.check = locate, move_to, grasp, check
        self.finish = OperatorControl()

    def meta(self):
        return joined_meta(Needs(), move_to=self.move_to, grasp=self.grasp, check=self.check)

    def run(self, runtime: Runtime) -> PolicyRun:
        obs = yield
        cube, obs = yield from wait_for(runtime, runtime.submit(self.locate, obs), obs)
        if cube is None:
            return PolicyEnd.GIVE_UP
        end, obs = yield from run_policy(runtime, self.move_to, obs, cube, name='move_to')
        if end is not PolicyEnd.COMPLETE:
            return end
        _, obs = yield from run_policy(runtime, self.grasp, obs, name='grasp', instruction='grasp the red cube')
        held, obs = yield from ask(runtime, 'Is the cube in the gripper?', obs, by=self.check, name='check')
        if held is None:
            return PolicyEnd.GIVE_UP
        if not held:
            done, obs = yield from run_policy(runtime, self.finish, obs, name='finish', instruction='Finish the grasp')
            if done is not True:
                return PolicyEnd.GIVE_UP
        return PolicyEnd.COMPLETE
```

The policy starts with `obs = yield`. It runs `run_policy`, `wait_for` and `ask` with `yield from`. Each returns its
result and the observation that it ended on. No step has answered that observation yet, so the next routine takes it as
its first input. The caller bounds a call that may not end, such as `grasp=Sequential(WithTimeout(5), model)`.
`positronic/policy/examples/ask_for_help.py` runs a policy that moves and asks in this way.

## The module

- `run_policy(runtime, policy, obs, *args, name=None, instruction=None, **kwargs)` runs `policy` with `args` and
  `kwargs` until it ends, closes it, and returns what it returned. A `Policy` returns a `PolicyEnd`, and another
  processor returns its own result, such as a pose. `instruction` replaces the task that the call observes (`task`).
- `wait_for(runtime, answer, obs)` holds the rig until a submitted function answers, and returns what it returned.
- `ask(runtime, question, obs, *, by=None, name=None)` returns `True` for yes, `False` for no, or `None` for no answer.
  `by` takes the question as its one argument, and is `OperatorAnswer()` when not given. Its result `None` or
  `GIVE_UP` gives `None`, and any other result that is not a `bool` raises `TypeError`.
- `OperatorControl()` asks the operator to take control, with the task as the reason. After each hand back, it asks
  `Done? <task>`. Yes returns `True`, and no asks the operator to take control again. No answer, or a takeover that
  ends without a hand back, returns `None`. It raises `ValueError` when the call observes no task, so run it with
  `instruction`.
- `WithTimeout(seconds)` limits the inner run, as `Sequential(WithTimeout(seconds), policy)`, and returns its result.
  After the limit, only the help request of a step passes on, with a withdraw once it waits. The first step that holds
  no request ends the inner run: `WithTimeout` withdraws the request that still waits and returns `GIVE_UP`.
- `joined_meta(own, **calls)` is the `meta()` of a policy made of calls.

## The operator

The operator is the helper of a selector, such as the manager of a `Dagger`. `OperatorAnswer` and `OperatorControl`
ask it with a [Help](help.md) request. `OperatorAnswer` sends one of kind `APPROVE`. `OperatorControl` sends one of
kind `TAKEOVER`, and one of kind `APPROVE` after each hand back.

Before each request, each one sends one step with no request, so it can ask the same thing two times. Then it sends
the request on each step until the result arrives in `control.last_help_answer`. The rig holds while the request
waits. A selector gives the result, so the caller runs as a driver of one, such as the base of a `Dagger`.

A selector with a helper sets `control.has_helper` to `True` for every source. When the observation has no such key or
it is `False`, both return `None` at once and send no request. So the same policy runs with an operator under a
`Dagger`, and with none under a plain run.

Under `WithTimeout`, a withdraw ends nothing while the operator drives, so the operator drives on to the hand back.
After the limit, the step with no request before the `Done?` question ends the inner run, and `WithTimeout` returns
`GIVE_UP`.

## Names and records

`run_policy` records a call under its name. The name defaults to the class name of the policy in snake case: a
`MoveTo` policy runs as `move_to`. Give a name when the class does not say what the policy is, such as a policy from
the config, or a `Sequential` around a learned grasp.

Each step of a call carries the call tag, the output `call`: the name and the number of the call by its caller, such as
`grasp#2` for the second call of `grasp`. A call inside a call joins the two with `/`, such as `pick#1/grasp#2`. The
harness records it as `policy.call`, or `policy.base.call` for the base of a `Dagger`. The other outputs and the
metadata of the call go under `<name>.`. Its submitted functions run on its own workers, which close when the call ends.
A call that ends with no step, such as an answer from a vision model that is ready at once, leaves no record.

## The needs of the calls

`joined_meta` joins `own`, the needs of the policy itself, with the needs of each call, as
[What a policy needs](needs.md) says. It joins the pose frames of the calls under `ee_frames`, and two calls must give
one pose signal the same frame. It keeps the `meta()` of each call under its keyword. Use the name of the call in
`run_policy` as its keyword, so that the metadata and the step outputs of a call have one name.

`run_policy` checks a call at its first observation, which must hold each key that the call needs and each observed
pose whose frame it states. A pose command must use a channel whose frame the call states. The caller must state those
frames. `joined_meta` skips a frame that a call states as it starts: state it in the caller's `meta()`.

## Limits

- `WithTimeout` counts episode time, so it also counts the steps on which a selector pauses the policy
  (`pause_while_not_driving`). A policy that states `pause_while_not_driving` does not run while the rig holds, so
  its `WithTimeout` does not withdraw: the request waits for the operator.
- Two drivers that send the same request cannot tell their results apart.
- A helper that runs `OperatorAnswer` never ends, even under `WithTimeout`: the selector takes requests only from
  drivers.
- `run_policy` does not check the helpers or the pause that a call states as it starts.
- After the operator takes control with no request, `run_policy` does not ask the policy to plan again. The selector
  gives a policy no sign that the operator drove without a request.
- A remote policy opens its session on the step that starts it. The step that ends a call waits for the functions of
  the call that still run, and for a remote policy, for the close of its session.
