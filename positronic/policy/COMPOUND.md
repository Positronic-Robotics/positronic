# Compound policies: the e-stop test

Status: proposal. Nothing in this document is implemented yet.

A compound policy is one policy made from several runs. `Dagger` (`positronic/policy/dagger.py`,
Positronic-Robotics/positronic#1500) is the first one. It selects the base or the manager for the whole robot at each
call, and it records the owner in `dagger.active_policy`. This document adds one thing that `Dagger` does not give: a
test that proves that no stale command reaches the robot after an e-stop.

Read [DESIGN.md](DESIGN.md) first. This document uses its terms: processor, run, `Step`, runtime, schedule.

A manager type with a blender, declared needs, a general record call and a silence rule are not in this design. They
wait for a second compound policy that needs them, for example blended DAgger, ASPIRE on the rig or a failsafe.

## When a run does not answer in time

`Dagger` and its configured runs already give a result for each late answer. This design adds no rule.

| Late run | Owner | Result |
|---|---|---|
| Manager | manager | `HoldLatestCommands` in the teleop client emits the latest commands again, so the manager keeps the robot. |
| Manager | any | An answer that does not come ends the rollout with a `TimeoutError` after `infer_timeout` (10 s for `cfg.policy.teleop`). |
| Base | base | The robot holds its last target. An answer that does not come ends the rollout with a `TimeoutError` after 180 s (`DEFAULT_INFER_TIMEOUT`). |
| Base | manager | No change: the manager drives. |

- DESIGN.md states the contract: a manager that keeps control between answers emits its commands on each step.
- A headset that sends no data makes the teleop service turn the arm off. The service then answers on time with no
  commands, and `Dagger` gives the robot to the base. A rule in `Dagger` cannot see this case, because the answer is
  on time.
- A silence rule helps only a manager that emits empty steps while it waits. No configured manager does this.

## After an e-stop, no stale command reaches the robot

The harness gives this guarantee for one policy run (`Harness` docstring and `_rollout` in `harness.py`). After the
harness reads a `DeviceFault` of the kind `FaultKind.E_STOP`, it does not call the policy and it emits no command.
`Dagger` keeps the guarantee because of its structure:

- `Dagger` has no pimm emitter. A command reaches a driver only as a command of the `Step` that the outermost run
  yields to the harness.
- A held target, a pending answer and the saved end of the base live in run state. They come out only when the
  harness calls the run. After an e-stop the harness does not call it.
- The teleop session is a remote policy, so its commands take the same path.
- `Dagger` closes both runs when the harness closes it. The next episode starts new runs, so no plan or held target
  crosses into the next episode.

A structural test checks that `dagger.py` imports nothing from `pimm` and nothing from `positronic.drivers` that
emits. The test goes into `positronic/policy/tests/test_harness.py`, beside
`test_an_e_stop_ends_the_episode_with_its_record_and_the_rig_gets_no_command_and_no_move_back_after_it`. It uses the
same harness fixture and the same `ESTOP` fault:

1. The policy is a `Dagger`. Its manager is a `HoldLatestCommands` run that sends commands at the scripted ticks. The
   base has a `DueAnswer` from `positronic/policy/tests/fakes.py` that answers after the e-stop.
2. The e-stop comes on an observation signal at a scripted tick.
3. The test checks that no command channel has a message with an emission time after the read of the e-stop.
4. It checks that no run got a call after that read: each fake counts its calls.
5. It checks that the late answer of the base is never read.

The test runs the same script with the e-stop at each tick of the episode. So the e-stop comes in each state of
`Dagger`: base drives, manager drives, manager holds while its answer is pending, handback, and base ended and waits
for handback.

## The brief and its sections

| Constraint | Where |
|---|---|
| What happens when a policy does not answer in time | [When a run does not answer in time](#when-a-run-does-not-answer-in-time): `Dagger` and `infer_timeout` |
| No stale command after an e-stop, and the test that proves it | [After an e-stop](#after-an-e-stop-no-stale-command-reaches-the-robot) |
| A manager only selects or delegates | `Dagger`: manager commands take the whole robot, an empty step delegates to the base |
| The record shows which policy led | `Dagger`: `dagger.active_policy` at each change of owner |
| Blending, declared needs, ASPIRE | Not in this design. They wait for a second user |
