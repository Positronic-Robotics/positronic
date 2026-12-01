# Compound policies: silence rule and e-stop test

Status: proposal. Nothing in this document is implemented yet.

A compound policy is one policy made from several runs. `Dagger` (`positronic/policy/dagger.py`,
Positronic-Robotics/positronic#1500) is the first one. It selects the base or the manager for the whole robot at each
call, and it records the owner in `dagger.active_policy`. This document adds two things that `Dagger` does not give:

- a rule for a run that does not answer in time;
- a test that proves that no stale command reaches the robot after an e-stop.

Read [DESIGN.md](DESIGN.md) first. This document uses its terms: processor, run, `Step`, runtime, schedule.

A manager type with a blender, declared needs and a general record call are not in this design. They wait for a
second compound policy that needs them, for example blended DAgger or ASPIRE on the rig.

## When a run is silent

A run is silent when it gave no step with commands for longer than its limit. A remote run answers through its
schedule. When an answer is late, the schedule yields steps with no commands, so the time since the last answer
grows.

`Dagger` reads an empty manager step as "hand back to the base". So a late manager answer gives the robot back to
the model in the middle of an intervention, and the record shows a handback that the person did not make. A late
base answer while the base drives emits nothing, and the robot holds its last target with no limit.

```python
class OnSilence(StrEnum):
    HOLD = 'hold'  # emit no command; the driver keeps its last target
    STOP = 'stop'  # end the rollout with PolicyEnd.GIVE_UP


@dataclass(frozen=True)
class Silence:
    limit_sec: float
    action: OnSilence = OnSilence.HOLD
    stop_after_sec: float | None = None  # a HOLD that lasts this long becomes STOP
```

`Dagger(base, manager, silence={PolicyRole.MANAGER: Silence(...), PolicyRole.BASE: Silence(...)})` takes one rule
for each role. A role with no rule has no limit, which is the behaviour of `Dagger` now.

| Silent role | Owner | Result |
|---|---|---|
| Manager | manager | The manager keeps the robot. `HOLD` emits no command. `STOP` ends the rollout. No handback. |
| Manager | base | No change: the base drives. |
| Base | base | `HOLD` emits no command. `STOP` ends the rollout. |
| Base | manager | No change: the manager drives. At handback the rule of the base applies. |

- The manager hands back only with an empty step that comes inside its limit. A manager with a limit must send a
  step at least once in each limit, also while it does not intervene.
- A run that raises ends the rollout with the error, as now. A silence rule never hides an error.
- A rollout that ends by silence records `dagger.silent` with the role, so the record shows the cause.
- A fallback policy is not in this design. A failsafe that gives the robot to a safe policy is the next user that
  needs it.

The tests go into `positronic/policy/tests/test_dagger.py`. They use `DueAnswer` from
`positronic/policy/tests/fakes.py` for runs that stop their answers at a given time, and a fake runtime clock:

- a late manager answer during an intervention does not hand the robot back to the base;
- a manager that is silent past `stop_after_sec` ends the rollout with `GIVE_UP` and records `dagger.silent`;
- a base that is silent while it drives emits no command, then ends the rollout after `stop_after_sec`;
- with no rule, `Dagger` behaves as now.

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

1. The policy is a `Dagger`. The manager sends commands at the scripted ticks. The base has a `DueAnswer` that
   answers after the e-stop.
2. The e-stop comes on an observation signal at a scripted tick.
3. The test checks that no command channel has a message with an emission time after the read of the e-stop.
4. It checks that no run got a call after that read: each fake counts its calls.
5. It checks that the late answer of the base is never read.

The test runs the same script with the e-stop at each tick of the episode. So the e-stop comes in each state of
`Dagger`: base drives, manager drives, handback, base ended and waits for handback, and silent hold.

## The brief and its sections

| Constraint | Where |
|---|---|
| What happens when a policy does not answer in time | [When a run is silent](#when-a-run-is-silent) |
| No stale command after an e-stop, and the test that proves it | [After an e-stop](#after-an-e-stop-no-stale-command-reaches-the-robot) |
| A manager only selects or delegates | `Dagger`: manager commands take the whole robot, an empty step delegates to the base |
| The record shows which policy led | `Dagger`: `dagger.active_policy` at each change of owner |
| Blending, declared needs, ASPIRE | Not in this design. They wait for a second user |
