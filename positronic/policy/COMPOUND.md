# Compound policies: manager, blender, silence rules

Status: proposal. Nothing in this document is implemented yet.

A compound policy is one policy made from several policies. DAgger, blended DAgger, ASPIRE, teleop with a
clutch and a failsafe watchdog are compound policies. This document designs a small set of primitives for them.
With these primitives, a user adds a compound policy in their own package and changes no Positronic core file.

Read [DESIGN.md](DESIGN.md) first. This document uses its terms: processor, run, `Step`, runtime, codec.

## The problem

Each compound policy that we added changed core code, or it put the composition where the record cannot see it.

- **DAgger** (`dagger/integration`, Positronic-Robotics/positronic#1426). `Takeover` in `positronic/dagger/takeover.py`
  wraps the model and the teleoperator. Its state machine `_Control` holds the driver and a handover hold. To work,
  the branch changes `harness.py` (+84 lines: it records `Step.outputs` and adds `harness.step`), `base.py`,
  `remote.py` and `sequential.py` (`Processor.real_time`), `policy/codecs` (`FieldCommands`), `policy/keys.py`,
  `eval/keys.py` and the teleop service (+137/-34 lines: take-over and hand-back presses). It has no rule for a
  silent policy, no blend and no failover.
- **ASPIRE** (Positronic-Robotics/positronic#1284, Positronic-Robotics/positronic#1287). The program runs inside the
  model server and sequences its moves there. Core does not change except `offboard/spec.py` and
  `offboard/server.py` for session parameters. But the episode record sees one policy. The record cannot show
  which part of the program drove the robot at a step, or when a move ended by a timeout.

So each new case writes its own takeover logic, its own record keys and its own rule for a late answer. The
next case copies the nearest example. These primitives give that example one correct shape.

## Terms

- **Executor.** A policy that makes commands for the robot. It does not know that another policy can take
  control. A model, a scripted move and a teleop session can each be an executor.
- **Manager.** A run that decides which source leads. It sends a **decision**, not commands for a blend.
- **Lead.** The source whose commands go to the robot at a step: one executor, or the manager.
- **Blender.** A processor that makes the emitted step from the decision and the steps of the runs.
- **Silence.** A run is silent when it gave no answer for longer than its limit.

## Primitives

All primitives are in one new module, `positronic/policy/compound.py`. The one change outside it is the record
API in [Record which policy led](#record-which-policy-led).

### `Managed`: one manager, named executors

```python
class Managed(Policy):
    def __init__(
        self,
        manager: Manager,
        executors: Mapping[str, Policy],
        *,
        blender: Blender = Switch(),
        silence: Silence = Silence(),
        idle: Mapping[str, Idle] = {},
        name: str = 'lead',
    ): ...
```

`Managed` is a `Policy`. It goes into a `Sequential`, a config or another `Managed` like any other policy. For one
observation, it does these steps in this sequence:

1. It sends the observation to each live executor run. Each executor sees the fields that it declares.
2. It sends the observation to the manager. If the manager declares `View.EXECUTORS`, its input also has the steps
   of step 1.
3. It applies the [silence rules](#when-a-run-is-silent) to the manager and to the executors.
4. It sends the decision and the steps to the blender. The blender returns the step to emit.
5. It records the lead and the commands of each executor that does not lead.
6. It yields the step of the blender. The wake-up time is the earliest wake-up time of all live runs.

An executor that does not lead still runs by default (`Idle.RUN`). DAgger needs this: the commands of the model
during a takeover are the labels to train on. `Idle.RESTART` closes the executor run when it loses the lead and
starts a new run when it gets the lead. A safe policy that must start from the current state uses it.

`Managed` owns the runs that it starts and closes them when it closes. It returns the `PolicyEnd` of the lead
when the lead returns. It returns the `PolicyEnd` of the manager when the manager returns.

### The manager and its decision

The manager selects or delegates. It does not mix commands. Its output is one of two types:

```python
@dataclass(frozen=True)
class Delegate:
    """The named executor leads."""
    to: str = EXECUTOR


@dataclass(frozen=True)
class Override:
    """The manager leads with these commands."""
    commands: Commands


Decision = Delegate | Override


@dataclass
class ManagerStep:
    decision: Decision
    resume_at_ns: int
    # The runtime time of the observation that the decision answers.
    decided_ns: int


Manager = Processor[Obs, ManagerStep, PolicyEnd]
```

`EXECUTOR = 'executor'` is the name of the executor when there is only one.

`Override` carries the commands of the manager, for example the hand pose of a teleoperator. It does not carry
a weight. A blend is the job of the blender. So "the manager decides who leads" and "the blender decides how the
robot gets from one lead to the next" stay in two places, and a test drives each one alone.

A manager stops the episode when it returns a `PolicyEnd`, as any policy does. A watchdog that must stop the robot
returns `PolicyEnd.GIVE_UP`. The harness then calls no run again.

Two adapters make a manager from a policy that exists today:

- `LeadOnField(policy)` reads the reserved command field `LEAD` of each step of `policy`. `LEAD: True` is
  `Override` with the other commands, and `LEAD: False` is `Delegate()`. It is the pattern of `EndOnField` and
  `END`. A remote manager, such as the teleop service, sends `LEAD` in each reply.
- A local manager, such as a watchdog, is a `Manager` that a user writes directly.

An executor cannot take the lead. It can ask for it: it puts a value in `Step.outputs`, for example
`outputs={'help': True}`. A manager that declares `View.EXECUTORS` reads the value and decides. This is how a
policy asks a person for help.

### The blender

```python
@dataclass(frozen=True)
class BlendInput:
    obs: Obs
    decision: Decision
    # The step of each live run at this call, by run name. `MANAGER` holds the commands of an `Override`.
    steps: Mapping[str, Step]


Blender = Processor[BlendInput, Step, None]
```

A blender is a processor, so it gets a runtime, keeps its state in its run, reads the clock and gets timing spans
like other processors. It sees no policy. So a unit test drives a blender run with fake `BlendInput` values and
fake steps, and checks the steps that come out.

Three blenders cover the cases of the brief:

| Blender | What it emits | Used by |
|---|---|---|
| `Switch()` | The step of the lead. | Failsafe, plain DAgger, failover |
| `Handover(step_limits)` | The step of the lead. After a change of lead, it holds the last target until the target of the new lead is within `step_limits` of the measured state. | DAgger on a rig. It is `_Control` of the DAgger branch, without the decision. |
| `Mix(beta)` | For each pose or joint channel, `beta` times the target of the manager plus `1 - beta` times the target of the executor. With `Delegate`, the step of the executor. | Blended DAgger |

A test-time ensemble is also a blender: a `Managed` with a manager that always delegates, several executors and a
blender that averages their steps.

### Declared needs

```python
class View(Enum):
    EXECUTORS = 'executors'  # the steps of the executors at this call
    EMITTED = 'emitted'      # the last commands that `Managed` emitted, by channel


@dataclass(frozen=True)
class Needs:
    observations: frozenset[str] | None  # None: every field
    commands: frozenset[str]             # the channels that the run may emit
    views: frozenset[View] = frozenset()


@runtime_checkable
class Declares(Protocol):
    def needs(self) -> Needs: ...


class Declared(Policy):
    """`policy` with the needs `needs`. It wraps a policy that does not declare, such as a `RemotePolicy`."""
    def __init__(self, policy: Processor, needs: Needs): ...
```

`Managed` enforces each declaration structurally:

- A run gets an observation view with only the fields that it declares. Other fields are not in the mapping.
- The manager input has the key `EXECUTOR_STEPS` only if the manager declares `View.EXECUTORS`. It has the key
  `EMITTED` only if it declares `View.EMITTED`. A manager that does not declare a view cannot read it.
- A step with a channel that its run did not declare raises `PolicyCommandError`, as the harness does for a channel
  that the embodiment does not take.
- At start, `Managed` checks that each `Delegate.to` names an executor, and that the channels of the manager are
  channels of the executors.

The manager must declare its needs. An executor that does not declare gets every field and may emit any channel.
So a policy of today is an executor with no change.

`Managed.field_use(field)` is `FieldUse.merged` over the runs that read the field, so the arrival rewrite in
`arrival.py` still applies.

### When a run is silent

A run is silent when the time since its last answer is more than its limit:

- for a manager, the answer time is `ManagerStep.decided_ns`;
- for an executor, the answer time is the last call at which its step had commands.

A remote run in Positronic answers through its schedule. When an answer is late, the schedule yields steps with
no commands, so the age grows. A run that raises is also silent from that call on, and the record gets the
error.

```python
class OnSilence(Enum):
    HOLD = 'hold'          # emit no command; the driver keeps its last target
    FALLBACK = 'fallback'  # the executor `Silence.fallback` leads until the silent run answers again
    STOP = 'stop'          # return PolicyEnd.GIVE_UP


@dataclass(frozen=True)
class Silence:
    limit_sec: Mapping[str, float] = {}           # by run name; a run with no entry has no limit
    manager: OnSilence = OnSilence.STOP
    executors: OnSilence = OnSilence.HOLD
    fallback: str | None = None
    stop_after_sec: float | None = None            # a HOLD or a FALLBACK that lasts this long becomes STOP
```

| Silent run | Its state | Rule | Default |
|---|---|---|---|
| Manager | any | `Silence.manager` | `STOP`. A supervisor that does not answer leaves the robot with no supervisor. |
| Executor | leads | `Silence.executors` | `HOLD` |
| Executor | does not lead | none: it does not drive the robot | The record gets the silence. |
| Run that raised | leads | the rule of its role | If no rule applies, `Managed` raises the error. It never continues in silence. |

`Failover` is not a new class. It is a `Managed` with the manager `SilenceWatch`, which delegates to `primary` and
changes to `fallback` while `primary` is silent:

```python
failover = Managed(
    SilenceWatch(primary='model', fallback='safe', limit_sec=0.3),
    {'model': model, 'safe': safe_policy},
)
```

A test of the silence rules uses fake runs that stop their answers at a given time, and a fake runtime clock.
`positronic/policy/tests/fakes.py` has `DueAnswer` for this.

### Record which policy led

The record must show which run led at each step. Today a run has one record call: `runtime.set_metadata(name,
value)`, which keeps one value per episode. `Step.outputs` does not help: the outer processor takes the outputs of
the inner run, and only the outputs of the outermost run reach the harness. The DAgger branch records
`Step.outputs` in the harness for this reason, and its keys `control.source` and `shadow.*` are its own.

This design adds one method to `Runtime`. It is the general extension of the policy record API that
[DESIGN.md](DESIGN.md#recording-and-logging) has as a TODO ("per-call records ... and custom values"):

```python
class Runtime(ABC):
    @abstractmethod
    def record(self, name: str, value: Any, *, like: str | None = None) -> None:
        """Add `value` to the episode signal `name` at the time of this call.

        `like` names a command channel of the embodiment. The harness writes `value` with the serializer of that
        channel.
        """
```

- Any run at any depth calls it. The `Executor` keeps the values of the call. The harness writes them after it
  emits the commands of the call, with `harness.world` and `harness.wall`, as it writes commands.
- A name that is the name of a harness signal raises an error at the first write.
- `Managed` writes `policy.<name>` (`policy.lead` by default) with the name of the lead, at the first call and at
  each change. A nested `Managed` has its own `name`, so two levels do not write one signal.
- `Managed` writes `policy.shadow.<executor>.<channel>` with `like=<channel>` for each executor that does not lead.
- A watchdog writes the cause of a trip, for example `runtime.record('policy.trip', 'force')`.
- A remote run cannot record values of the server yet. That stays in the TODO of DESIGN.md.

The keys `LEAD`, `EXECUTOR`, `MANAGER`, `EXECUTOR_STEPS`, `EMITTED` and the prefixes `policy.` and
`policy.shadow.` are constants in `compound.py`.

## After an e-stop, no stale command reaches the robot

The harness already gives this guarantee for one policy run (`Harness` docstring and `_rollout` in `harness.py`).
After the harness reads a `DeviceFault` of the kind `FaultKind.E_STOP`, it does not call the policy and it emits no
command. A compound policy keeps the guarantee because of its structure, not by an agreement:

- No primitive has a pimm emitter. A command reaches a driver only as a command of the `Step` that the outermost
  run yields to the harness. A structural test checks that `compound.py` imports nothing from `pimm` and nothing
  from `positronic.drivers`, as `test_vendor_boundary.py` checks the vendor imports.
- A held target, a pending answer and the plan of an idle executor live in run state. They come out only when the
  harness calls the run. After an e-stop the harness does not call it.
- The teleop session is a `RemotePolicy`, so its commands take the same path.
- `Managed` closes every run that it started when the harness closes it. The next episode starts new runs, so no
  plan or held target crosses into the next episode.

The test goes into `positronic/policy/tests/test_harness.py`, beside
`test_an_e_stop_ends_the_episode_with_its_record_and_the_rig_gets_no_command_and_no_move_back_after_it`. It uses the
same harness fixture and the same `ESTOP` fault:

1. The policy is a `Managed` with a manager that sends `Override` with commands at each call, an executor with a
   `DueAnswer` that answers after the e-stop, and the blender `Handover`, which holds an old target.
2. The e-stop comes on an observation signal at a scripted tick.
3. The test checks that no command channel has a message with an emission time after the read of the e-stop.
4. It checks that no run of the `Managed` got a call after that read: each fake counts its calls.
5. It checks that the late answer of the executor is never read.

A second test runs the same script with the e-stop at each tick of the episode, so the e-stop comes in each state
of the `Managed`: delegate, override, handover hold, fallback.

## Worked example: DAgger

A person watches the model drive. When the person presses the clutch, the person drives. When the person releases
it, the model drives again. All of this is in the user's own package:

```python
# my_lab/dagger.py
import configuronic as cfn

from positronic.cfg.policy import remote, teleop
from positronic.policy.compound import (
    Declared, Handover, LeadOnField, Managed, Needs, OnSilence, Silence, StepLimit, View,
)

ARM = frozenset({'robot_command', 'target_grip'})

teleop_manager = cfn.Config(
    Declared,
    policy=cfn.Config(LeadOnField, policy=teleop),
    needs=Needs(observations=None, commands=ARM, views=frozenset({View.EMITTED})),
)

dagger = cfn.Config(
    Managed,
    manager=teleop_manager,
    executors={'model': remote},
    blender=cfn.Config(Handover, step_limits=StepLimit(joints=0.05, position=0.02, rotation=0.1, grip=0.2)),
    silence=Silence(limit_sec={'manager': 0.5, 'model': 1.0}, manager=OnSilence.STOP, executors=OnSilence.HOLD),
)
```

```bash
uv run --locked positronic eval run --eval=<the eval of the rig> \
  --policy=@my_lab.dagger.dagger --policy.executors.model.address.port=8001
```

What each part does:

- The teleop service sends `LEAD: True` while the clutch is on, and `LEAD: False` while it is off. The clutch state
  stays in the service, where the presses are.
- The manager declares `View.EMITTED`. It gets the last emitted grip and pose, so a takeover starts from where the
  robot is. The DAgger branch gets this from `ControlObservation` and `control.grip`.
- `Handover` holds the target at each change of lead, until the new target is near the measured state.
- The model runs at each call, also during a takeover. `Managed` records its commands as
  `policy.shadow.model.robot_command`. These are the DAgger labels.
- `policy.lead` is `manager` or `model` at each change. A DAgger reader splits each episode by this signal.
- If the teleop link goes silent for 0.5 s, the episode stops. If the model is silent for 1 s while it leads, the
  robot holds.

Where each core change of the DAgger branch goes:

| DAgger branch change | In this design |
|---|---|
| `Takeover` and `_Control` (`dagger/takeover.py`) | `Managed` with `LeadOnField` |
| The handover hold, `StepLimit` | the blender `Handover` |
| `harness.py` records `Step.outputs`; keys `control.source`, `shadow.*` | `runtime.record`; `policy.lead`, `policy.shadow.*` |
| `ControlObservation`, `control.grip` | `View.EMITTED` |
| `FieldCommands` codec and the press fields | `LEAD` and `LeadOnField` |
| Teleop service: take-over and hand-back presses | The service sends `LEAD` from its clutch. This is a change to the teleop service, which is a policy server, not core. |
| `Processor.real_time`, `WallPacedClock` | Not composition. A person who drives a sim needs it with or without a manager. It stays a separate change. |
| `harness.step` | Not composition. It stays a separate change. |

The example edits no core file. It uses `compound.py` and `Runtime.record`, which are the primitives of this
design.

Blended DAgger is the same config with `blender=Mix(beta=0.5)`. The manager does not change.

## Worked example: failsafe watchdog

A user has a policy and wants a guard around it. The guard watches the force and the commanded pose. On a trip, it
gives the lead to a safe policy that moves the arm home. The user's policy does not change.

```python
class Watchdog(Manager):
    """Delegate to `EXECUTOR` until a check trips, then to `SAFE` for the rest of the episode."""

    def __init__(self, max_force_n: float, box: Box):
        self._max_force_n, self._box = max_force_n, box

    def needs(self) -> Needs:
        return Needs(observations=frozenset({FORCE}), commands=frozenset(), views=frozenset({View.EXECUTORS}))

    def run(self, runtime: Runtime) -> ProcessorRun[Obs, ManagerStep, PolicyEnd]:
        obs = yield
        lead = Delegate(EXECUTOR)
        while True:
            if lead.to == EXECUTOR and (cause := self._trip(obs)):
                runtime.record(TRIP, cause)
                lead = Delegate(SAFE)
            obs = yield ManagerStep(lead, runtime.time_ns + 10_000_000, decided_ns=runtime.time_ns)

    def _trip(self, obs: Obs) -> str | None:
        if np.linalg.norm(obs[FORCE]) > self._max_force_n:
            return 'force'
        command = obs[EXECUTOR_STEPS][EXECUTOR].commands.get(ROBOT_COMMAND)
        if command is not None and not self._box.contains(command):
            return 'workspace'
        return None


guarded = cfn.Config(
    Managed,
    manager=cfn.Config(Watchdog, max_force_n=30.0, box=Box(...)),
    executors={EXECUTOR: my_policy, SAFE: cfn.Config(GoHome)},
    idle={SAFE: Idle.RESTART},
)
```

- The watchdog reads only `FORCE` and the executor steps, because it declares only these.
- It never emits commands. `Switch` gives the robot the step of the lead.
- A trip writes `policy.trip` with its cause, and `policy.lead` changes from `executor` to `safe`.
- `Idle.RESTART` starts `GoHome` at the trip, from the state at the trip.
- With `SAFE` a teleop policy, the trip gives the robot to a person. To stop, the watchdog returns
  `PolicyEnd.GIVE_UP` in place of `Delegate(SAFE)`.
- A watchdog over a DAgger policy is a `Managed` with `executors={EXECUTOR: dagger, ...}`.

## Constraints of the brief and their sections

| Constraint | Section |
|---|---|
| A manager only selects or delegates; its output is one of delegate or these actions | [The manager and its decision](#the-manager-and-its-decision) |
| Blending lives in a separate processor that a unit test drives with fake policies | [The blender](#the-blender) |
| A policy declares the observations and commands it needs; a manager sees executor actions only if it declares them | [Declared needs](#declared-needs) |
| What happens when a policy does not answer in time | [When a run is silent](#when-a-run-is-silent) |
| No stale command after an e-stop, and the test that proves it | [After an e-stop](#after-an-e-stop-no-stale-command-reaches-the-robot) |
| The record shows which policy led, through the policy logging API | [Record which policy led](#record-which-policy-led) |
| Use the existing processor and policy classes | `Managed`, the manager and the blender are `Processor` types; `Declared` and `LeadOnField` wrap policies of today |
| ASPIRE and DAgger as examples of what changes today | [The problem](#the-problem); [DAgger](#worked-example-dagger) |

## Open questions

- ASPIRE. The program could become a manager on the rig, with a model and scripted moves as executors. Then the
  record shows each move. But the program then runs inside the policy run, and its moves block. This design does
  not decide whether ASPIRE moves to the rig. It only makes it possible.
- A server cannot declare `Managed` in its client stack yet: `Managed` has no `to_spec`. Remote composition can
  come later with a registered `managed` component.
- `Mix` blends pose and joint targets. A command type that has no blend, for example a delta, falls back to the
  lead. The list of command types that `Mix` blends comes with its implementation.
