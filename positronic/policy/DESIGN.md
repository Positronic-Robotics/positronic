# Positronic Policy API

This document walks through Positronic's policy API design, including the
reasoning that shaped it and the API itself.

## Introduction

AI changed how software is built. Hand-written code gave way to
general-purpose models. An agentic system has three parts — a model that
decides, tools that act, and a harness that connects the two. Both
interfaces are standardized. The harness reaches any model through the same
completions API, and calls any tool the same way, whether the tool is a
shell command, an MCP server, or a third-party service. The standards make
the parts interchangeable. Any model works with any tools, and swapping one
never touches the other.

Robotics has no such architecture. AI already makes decisions on robots, but
each stack binds one model to one robot with bespoke code — the way software
was bound to hardware before operating systems decoupled them. Moving a model
to a new robot, or giving a robot a better model, usually requires bespoke
integration.

In Positronic Robotics our goal is to let any AI model control any robot, in
simulation and in reality. The person with a problem picks the model and the
robot, and the two connect. The two "any"s rule out hand-wiring — nobody
writes a control loop per model per robot per world. The goal requires a
single interface between models and robots, and this document designs it.

This interface is harder to design than the ones digital AI settled on. A
model-call API describes a request and its answer; it does not describe what
the robot should do while waiting. A robot is inherently asynchronous: the
world keeps moving while the model thinks, so an answer arrives to a world
that has already changed. Sensors run at their own rates, data lags or arrives unevenly, and
a command takes time to execute. Robots themselves are diverse, with
different bodies, different sensors, different command languages, different
control strategies. The model is heavy and usually runs on another machine,
while the robot must be controlled here and now. And a physical episode
cannot be re-run: understanding what happened relies on what was recorded,
across every machine involved.

Simulation is hard for the opposite reason. The rig's world is messy, and
the simulator's world is too tidy — synchronous, deterministic, time under
the program's control. Policies are tested in simulation before they reach
a robot, and a policy that can sense this tidiness comes to depend on it
and loses it on the robot. So the API must not reveal which world it runs
against, and the framework must be able to charge a model call's real
duration to simulated time.

The rest of the document is the design: the goals, where existing
interfaces fall short, the design decisions, and the API itself.

## Goals

- **Expressive.** A model call is slow while the robot keeps moving, and how
  a policy bridges that — executing the previous chunk, blending a late plan
  into the motion underway, choosing when to re-plan — is where policies
  differ most. New schemes appear constantly and each must fit without a
  framework change.
- **Any robot.** The API assumes nothing about the robot: what a policy
  must know about its body reaches it as data, so a new robot is new data,
  not a new API.
- **Any world.** To a policy, simulation and the real robot are the same
  world: the same control code runs in both, and model calls consume world
  time when inference time is charged. Uncharged simulation is an explicit
  evaluation option.
- **Composable.** Building a new policy must be easy: a policy is assembled
  from parts written once, so a developer writes only what is new.
- **Remote-native.** Heavy computation wants its own machine, while control
  runs best close to the sensors and the robot. A policy therefore spans
  machines, and the API and the framework must make that split easy.
- **Debuggable.** An episode cannot be re-run, so understanding it relies on
  what was recorded. The goal is to reconstruct from the records alone what the
  policy saw, what it decided, and what it asked of its model — even when
  those happened on different machines. [Recording and logging](#recording-and-logging)
  distinguishes the implemented recording from this goal.

## Existing interfaces

Robot policies are already served over the wire. Physical Intelligence's
openpi server (also behind RoboArena), NVIDIA's GR00T inference service,
LeRobot's serving stack and academic platforms like XPolicyLab all share
the same shape - the client sends observations, the server returns a chunk
of actions, and the client runs the loop. This shape traces back to
the gym environment loop — `action = policy(obs); obs = env.step(action)` —
where the world truly waits while the policy thinks. A robot's world keeps
moving, and the interface cannot express what that demands:

- Act while thinking. Between request and reply the policy cannot see or
  do anything. A policy that watches the force sensor and freezes the arm
  while its model computes cannot be written.
- Choose the next moment. The client asks on a schedule of its own: every
  k steps, or when the action queue drains. A policy that wants to re-plan
  early because the object slipped has no way to ask for that.
- Know the time. Chunks are timestamped by presuming a fixed control
  period, latency is measured and then only logged, and in simulation
  thinking is free. The policy never learns how stale its observations are
  or when its answers take effect.

LeRobot's hand-written inference thread, openpi's blocking chunk client and
hand-tuned replan constants are all patches around these limits, written
again at every robot.

This design starts from the moving world instead. A policy acts, watches
and paces itself in it, so the list of expressible schemes has no end: the
next idea fits without a new interface.

## Design

### The life of an episode

The code on the rig connects to a policy server and receives a description of its pieces —
which run near the robot and which stay remote. It assembles the local
half: a chain of parts that transform observations on the way to the
model and commands on the way back.

An episode begins, and the assembled half becomes a run — the
running instance of the policy that controls this robot for this
episode. The framework resumes the run repeatedly, sending the sensor
data and decision clock. A resumption yields
commands and the time of the next call, and the framework sends the
commands to the robot immediately. The run can also return instead of a
yield, and the return ends the episode.

The run holds the control state the episode remembers between calls. This
state lives on the rig: a reaction that crosses a wire arrives late,
and when the network fails it does not arrive at all.

The model is heavy: it needs a GPU and a machine of its own, and the rig
rarely has them. Heavy pieces stay remote. The model is also too slow for
this loop, so the run submits the model call and yields control while it
executes. The policy can continue to control the robot and acts on the
answer when it arrives. After the setup, the server only answers these
calls. A stateless model answers from its arguments alone; a stateful model
keeps its history in a server session tied to the policy run's lifetime.

The local policy knows the planned commands and execution timing; the model
knows how to use that context when predicting. A call supplies the context the
model needs, while leaving its interpretation to the model. Each side makes
the decisions for which it has the necessary knowledge.

The framework records sensor and executed-command signals, along with timing
logs. Recording inputs and outputs at every policy and inference boundary is
part of the debugging goal. The episode ends when the framework closes the
run and its server session. The record remains.

![The life of an episode](docs/episode.svg)

The sections below describe each piece.

### Processors and runs

One algorithm may drive several robots at once.

- A processor is a reusable computation definition. It holds configuration;
  each run holds its own state between inputs.
- A policy is a processor that receives observations and produces commands
  together with the time it wants to be called next.
- Several runs of the same definition can exist independently, each remembering
  its own episode.
- A parent can delegate to the generator with `yield from` or prepare it
  to send inputs and receive outputs itself.
- The framework receives a complete policy definition, creates one runtime per
  episode, and starts the policy. The definition resolves its own dependencies;
  inner runs share the runtime and receive their dependencies explicitly.
- Whoever starts a run is responsible for closing it and the resources it owns.
  Submitted work must finish before those resources close. Closure happens
  between resumptions, never while the run is processing an input.

For readers familiar with [PyTorch modules](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html),
the composition idea is similar: a component can call other components as part
of its computation. Runs give episode state an explicit lifetime: the same
processor definition can start separate runs, each with its own history and
pending work. This separation lets us reuse the definition without sharing
one robot's episode state with another.

### Control

The robot moves continuously, but code acts in moments. The framework
connects the two with signals, a concept from
[pimm](../../pimm/README.md), Positronic's runtime. A signal is a single
value that its owner updates at its own rate. A reader takes the latest
value whenever it looks. Nothing queues and nothing waits.

The policy run is a reader of observations and a writer of commands.
Everything around it is asynchronous, but each resumption is synchronous:
the run processes an observation and returns control to the framework.

- Each resumption receives observations. It yields commands to execute now
  (possibly none), together with the requested time of the next call, or it
  returns.
- The run ends the episode when it returns. It returns a `PolicyEnd`:
  `COMPLETE` when it thinks that it did the task, and `GIVE_UP` when it stops
  before that. This is a claim, not a verdict. A return after the time limit
  counts as a timeout, and an env's own end in the same framework iteration
  ends the episode in its place. A run around another run returns what that
  run returned.
- Each observation is a read-only snapshot of the latest sensor values, task and rig descriptor.
  Sensor values carry their emission and receipt times on the episode clock when known.
  Later updates must not change an earlier snapshot.
- `obs[OBS.TIME_NS]` and `obs[OBS.TICK]` give the decision's episode time and zero-based tick,
  even for an older `Periodic` sample. Neither goes to the model.
- Returned commands are emitted towards the robot driver immediately.
- Observations and commands are named channels. A channel value can be
  of any type, structured or unstructured (a robot command, an image).
- The episode clock never goes backwards. A completion can cause another
  call at the same time and tick, but with any newly received sensor values.
- The requested next call time is how the policy paces itself: the instant
  at which it wants to be called next, absolute on the episode clock.
- The framework calls best-effort at that time: it may be earlier or later,
  and the run reads the actual moment from `obs[OBS.TIME_NS]`.

Every newly available submitted answer also schedules a call through the whole
policy stack. Each completion prompts a call once, independently of whether
its result has been read.

Playback belongs to the policy; the framework emits its commands immediately.
For example, a scheduling processor can play an action chunk before requesting
another, a fault guard can withhold commands, and a history processor can collect
sensor samples while inference is pending. These are composable policy choices.

### Submitted work

The policy defines its heavy work, such as model inference, as ordinary
functions. Submitting a function to the runtime returns at once — control
continues while the submitted work runs locally or calls a GPU server. The
framework measures the call's duration so charged simulation includes its
real latency.

- Any ordinary function can be submitted: image processing, a model call, or
  other computation. A remote call is simply a function that uses a connection.
- Submitted functions must not mutate the run's episode state. Their inputs
  must also remain unchanged until the call finishes. The framework does not
  enforce this restriction; callers must copy buffers they need to reuse.
- Submitted functions inherit the telemetry context but must not call runtime methods.
- Submission returns an answer handle. The run can check it without waiting
  when it next has control. Reading a result before it is available on the
  episode clock raises an error.
- `runtime.has_ready_answers()` checks for completed, unread answers anywhere
  in the processor stack.
- If a call raises — for example, on a lost connection or a value that does
  not serialize — reading its result raises the failure. A call that never
  finishes can leave its handle pending indefinitely.
- The re-raise is best effort. A failure that crossed the wire loses its
  class and can arrive as a different type. A run must not select its
  behavior by the class of a function error.
- A run may cancel a call it will not read. Queued work can be cancelled;
  a call that already runs may run to its end. Cancellation does not undo
  server-side effects.
- A remote function's inputs and outputs must be supported by its transport.
- A run computes only during its resumption or inside a submitted function.

Real execution exposes finished answers immediately. Charged simulation exposes
them only when simulated time includes their queueing and execution duration.
A simulation that charges server time instead charges the compute time that a
remote call reports through `report_server_time`, and holds the world while the
call runs, because that time is known only at the answer. A call that reports
none costs its duration.
Uncharged simulation waits for completion before advancing time. An unlimited chain of
uncharged submissions can therefore keep the simulator at one instant.

### Composability

A neural policy is never just the model. Data transforms surround it —
normalize, change frames, encode actions — the pre- and post-processing
every ML pipeline has. Physical AI adds a second kind of part, one that
works in time: decide when to call the model, execute the actions it
returned, blend a late plan into the motion underway. A codec is a processor
that transforms observations and commands. The scheduler decides when to
call the model and the player decides when to issue each command.

Keeping these responsibilities separate lets a data transform serve different
scheduling algorithms through the same interface. Their composition makes
explicit which data reaches each component and which transformations it applies.

![Composed runs across time](docs/chain.svg)

- Sequential composition nests components from outermost to innermost. Each
  processor that starts another tells it which observations it can supply.
- The outer processor decides what input its inner run receives, whether to call it,
  and how often. A custom processor may use several inner runs. Calls at the same
  clock time are allowed; code must not assume a positive time step.
- Runs share the episode runtime. Real time continues to pass during synchronous
  work, but the decision clock in the observation does not advance.
- A codec is a pair of transforms — encode and decode, as in a video
  codec. Around an inference function, encode converts the arguments and decode
  converts the answer. Around a policy run, encode converts the observations
  going down and decode converts commands coming up, leaving the requested next
  call time untouched. An empty command mapping emits nothing.
- Codecs and processors can mix anywhere in a sequence. Context-dependent
  decoding belongs around the inference callable so it uses that call's input;
  a codec around the scheduler sees the current control input.
- Codecs also compose sequentially, feeding one transform into another, or in
  parallel, merging their outputs. They do not attach action timestamps.

Sequential and codecs are offered, not imposed: a policy may always implement
its run directly.

A processor reports metadata about its definition, and writes episode values with
`runtime.set_metadata(name, value)`. Each write copies its input and replaces the named value.
For diagnostics, `telemetry.append(name, value)` appends to an episode series and `telemetry.set_static(name, value)`
replaces a scoped static value. See [Recording and logging](#recording-and-logging).

### Remote policies

Execution splits between the rig and the server. The definition does not:
the processors and codecs on the rig belong to the same design as the functions
behind the wire, and halves defined apart drift apart. The server owns the
whole definition and sends it to the rig as a description.

- The server describes the client stack using registered components and their
  configuration. A component can run locally without supporting delivery over
  the wire, but the server can only declare components the client understands.
- The protocol and individual components have separate versions. A new client
  supports older servers through explicit compatibility rules. Unsupported
  declarations fail before inference rather than silently changing behavior.
- Deprecation gives users notice and a migration path before a later client
  release removes support. Installed clients do not expire by date. The
  [wire compatibility rules](../offboard/README.md#compatibility-and-deprecation)
  define the details.

Each remote run opens a server session and runs the declared client stack
around an ordinary inference function. The session identifies that run's calls
and owns any server-side episode state. It ends when the run closes or the
connection is lost, after outstanding calls finish using its resources.

A session defines state ownership and lifetime; whether history is needed is
the model implementation's choice. Stateless models can serve several sessions
without keeping episode history. Stateful models must keep
each session's history separate or reject overlapping sessions. Ending a session
releases its episode state, not the shared loaded model.

A remote model ends the run through the reserved field `end` of a result element. One declared component,
`EndOnField`, sits outermost in the client stack and turns a step's `end` into the run's `PolicyEnd`. The
codec `EndCommand`, composed in parallel with the action codec, decodes the model's decision into `end`. The
schedules carry `end` as an opaque command.
`docs/connect-your-model.md` states what a model that ends sends.

A server deployment brings together the model to load, the client stack, and
any data conversion performed on the server. Loading and serving models belong
to the server; the policy run sees an ordinary function call. See the
[offboard interfaces](../offboard/spec.py) for the server configuration types.

### Recording and logging

A system split between a rig and a server is hard to debug. Data flows
in two dimensions — through time and through the layers — and the
goal is for the recording to reconstruct both flows after the episode:
what each part saw, what it returned, and when. That includes inference inputs
and outputs on other machines, and values a run chooses to record itself.

The harness records sensor, privileged, and emitted-command signals in one episode dataset.
It records new inputs before each policy call and commands after emission. Between calls it
samples every millisecond; each sampling pass resets that deadline. Reused inputs keep their
original timestamps and are not written twice. Privileged inputs stay outside policy observations.
Inputs include receipt timestamps; commands use the emission timestamps returned by `emit()`.
Harness adds `harness.world` and `harness.wall` to every sample, marking when it reads an input
or emits a command. It also adds `harness.step`, the step number. A command has the number of its step. Each other
sample, such as an input, has the count of the steps before it. So an input that a step reads has the number of that
step. An input that the harness reads after the last step has a number that no step has. These coordinates align
training, replay, and viewing while preserving the original message timestamps. These three names are reserved for
the harness.
Writing is synchronous and may slow execution. An episode's answer waits for recording to close.
The harness stores episode metadata with the policy definition metadata before policy cleanup.

A run, or a function that it submitted, appends a value to a series of the episode with
`telemetry.append(name, value)`. The harness binds the episode log while running the policy. Without a
recorder the call does nothing. A value is a number that fits 64 bits, a bool, a str, bytes, a numeric array
of one dimension and one length per series, or a flat mapping of at most 64 such values, one series per key.
The harness records the series as `policy.log.<name>`, with the timelines of a policy output, stamped at
the call. A selector source adds its name: `policy.log.<source>.<name>`. A component names its series by its role,
and records its own values. `RemotePolicy` and `RoboarenaPolicy` record each call under `call.`: its timing, the
answer as the wire carried it, and a digest of the request ([call records](../offboard/README.md#call-records)).
`InferenceSchedule` records each answer that it reads under `plan.`: the call id, whether the plan uses the chunk, the
time of its first step, the chunk length, and each numeric command value of the chunk. A chunk value is the table of
its steps, made flat, with the step count of the first chunk of the run. An output name is not `log` and does not
start with `log.`.

Series are best effort by default. A full queue drops new samples. The log rejects unsupported values and
samples the writer refuses. `policy_log.dropped` and `policy_log.rejected` count these by series.
`policy_log.version` identifies the names and timelines of the log.

Use `telemetry.append(name, value, lossless=True)` when a missing sample would invalidate the recording.
Use one mode per series. Mixing modes or rejecting a lossless sample fails the recording. Lossless samples
queue without a byte limit. Each pass of the control loop writes all pending lossless samples first, then
uses any remaining time for best-effort samples. Writes can delay the next step. Episode end drains both
queues. After close, best-effort samples are lost and lossless appends raise.

`telemetry.set_static(name, value)` replaces the value under that name without a timestamp or an event queue.
Do not mutate a published value. The harness includes these values in `inference.policy`. When profiling
without a dataset writer, the episode log ignores series but retains static values for the episode span.
It takes the final snapshot before cleanup, so publish updates as the run progresses, not only in `finally`.
Static telemetry does not declare requirements or pose frames.

Profiling is independent of recording. Spans cover instrumented processor resumptions, codecs and
submitted jobs, with parent-child links. A scope identifies the same computation across resumptions;
each resumption gets a separate span. Suspended generators keep no span open. Background jobs
remain children of the call that submitted them. These are wall-clock timings,
independent of simulation charging. Parent durations include synchronous children
and should not be added to them.

## API

The core interfaces below are abridged from [base.py](base.py),
[sequential.py](sequential.py), and [codecs/base.py](codecs/base.py).

### The policy step

```python
# Observations and commands are named channels.
Obs = Mapping[str, Any]
Commands = Mapping[str, Any]


@dataclass
class Step:
    commands: Commands
    resume_at_ns: int
    outputs: Mapping[str, Any] = field(factory=dict)


class PolicyEnd(StrEnum):
    COMPLETE = 'complete'
    GIVE_UP = 'give_up'


# Input, output and final result, in that order.
PolicyGenerator = ProcessorGenerator[Obs, Step, PolicyEnd]
PolicyRun = ProcessorRun[Obs, Step, PolicyEnd]
```

At the start of an episode, `capabilities.observations` tells the policy which
observations the rig can supply. The policy can choose a camera and name it
in its `Signature` before the first frame arrives.

`policy.run(runtime, capabilities)` returns a native `PolicyGenerator`. Its first yield is a `Signature` or `None`.
Each observation then produces a `Step` or ends the run with a `PolicyEnd`. Delegate the entire exchange
with `return (yield from child.run(runtime, capabilities))`.

`Step.commands` carries commands for the outer processor to interpret; the outermost
policy produces robot commands. `Step.outputs` carries auxiliary results for surrounding
processors. The harness records each outermost output under `policy.<name>`, timestamped at the decision
before commands are emitted. The `policy.` prefix is reserved for these outputs and the policy log in recordings.
For diagnostics that no processor reads, use `telemetry.append` for a timestamped series or
`telemetry.set_static` for one value per episode.
An output whose value is a mapping fails the step.
Codecs decode commands, including empty ones, while
preserving outputs and the requested wake-up time.

### Preparing a child from its signature

To drive a child, enter `with prepare(child.run(runtime, capabilities)) as run:`.
The child's first yield sets `run.signature` to its [input requirements](docs/needs.md).
The parent must supply the required inputs and may withhold optional ones.
A bare `obs = yield` leaves the choice to the parent. `obs = yield Signature()` asks for nothing.
Use `Signature.remap` to translate a child’s inputs into the parent’s names and `Signature.merge`
to combine the requirements of runs that share an observation.

The prepared `PolicyRun` exposes the generator's `send`, `throw` and `close` methods. The parent calls
`run.send(select(obs, run.signature))` to pass only the requested inputs. The call returns a `Step` or
raises `StopIteration` with the final `PolicyEnd` in `value`.

To delegate after preparation, use `result, obs = yield from run.delegate(obs)`. This sends the current
observation first, forwards steps, exceptions and closure, and returns the child's result together with the
last observation sent to it. The next child can act on that same observation without an extra decision.
A prepared run itself is not iterable: `yield from run` cannot accidentally send `None` to a primed child.

Finish submitted work that uses the run before closing it. `prepare` closes the run on exit. A caller that
manages cleanup separately can construct `PolicyRun(generator)` directly and must close it.

### Selectors

A selector runs named sources on each observation, and a pick rule names the source that drives.
`Selector(*sources, pick=...)` in [selector.py](selector.py) is the loop. Each `Source` has a role:

- Within each group of calls, helpers run before drivers. The end of a helper ends the run at once.
- The loop does not call a `driver` after its end. Its end ends the run at the first step where no helper drives.

By default, the selector advances each live source before `pick`. A `Source(name, role, policy, shadow=False)`
advances only when selected, so `pick` does not see its step. The rule returns a source name or a `Mix` of two
sources and a weight. Only a nonzero share selects a source.
To make a selector, write a pick rule: [examples/confidence_gate.py](examples/confidence_gate.py).

`Dagger(base, manager)` is a selector of a `base` driver and a `manager` helper.
Its rule is "the manager drives when it sends commands".
`--policy=.dagger` runs the configured `base` and `manager` policies on the same observations.
The defaults are a remote model and the local teleop service. Use `--policy.base.address.host`
to select a model host and `--policy.manager` to select a different manager.
By default both policies advance and the earlier deadline wins. `Dagger(base, manager, shadow_base=False)`
suspends the base while the manager drives. Only the manager contributes a deadline then.
Any manager command selects the manager for the whole robot. To keep control between replies,
the manager must emit a command on each step, including early wakeups. The teleop client uses
`HoldLatestCommands` for this. A channel omitted by the selected policy receives no new target.
When the manager yields no commands, the base supplies its current step, which can come from a trajectory
predicted during intervention.
A manager's `complete` or `give_up` ends the rollout immediately, even when the base was driving
or also finishes on that tick. A base that finishes during an intervention ends the rollout on handback.

The selector records these outputs on each step. `positronic.policy.control` holds their names.

- `policy.control.source` names the source that the selector picked at this step, such as `base` or `manager`.
  The command samples at this step are that source's commands. It is `none` when a layer, such as `SwitchHold`
  ([`dagger/hold.py`](../dagger/hold.py)), gave the rig other commands or no command. A step with a source and no
  command sample means that the source sent nothing.
- `policy.control.event` holds a JSON list of `Event`, on a step with an event. A layer writes an event for a fact that
  the source does not show. A `hold` event names the source whose commands `SwitchHold` keeps from the rig, and the
  cause.
- `policy.<source>.<name>` holds the outputs of each source, on each step where the source gives the output.
- `policy.shadow.<source>.<channel><suffix>` holds the commands of a source that gave commands at this step
  and did not drive. `Serializers.command` makes them plain values with the suffixes of the rig's command signals.

The static item `inference.policy.control.end.<source>` holds the `PolicyEnd` of the source that ended the rollout.
The session metadata of each source is recorded under `inference.policy.<source>`.
To label a command, read the source of its step: `step_sources` gives the source of each step by its
`harness.step`. It raises on a record with no step numbers, or with not one source sample at each step.
[examples/step_sources.py](examples/step_sources.py) runs a `Dagger` for four steps and prints the source of each step.
For an `episode` of a dataset and a command `channel`:

```python
from positronic.policy.control import step_sources

sources = step_sources(episode)
labels = [sources[k] for k in episode[channel].timestamps('harness.step')]
base_shadow = list(episode[f'policy.shadow.base.{channel}'].values())
ends = {name: end for name, end in episode.static.items() if name.startswith('inference.policy.control.end.')}
```

### Answers

```python
class Answer(ABC, Generic[T]):
    def done(self) -> bool: ...

    # Seconds from submission to completion, including queueing.
    @property
    def elapsed_sec(self) -> float: ...

    # Seconds from callable start to completion, excluding queueing.
    @property
    def execution_sec(self) -> float: ...

    # Returns the result, re-raises the failure, or raises NotAnswered before done().
    def result(self) -> T: ...

    # Cancel queued work where possible; running work may finish.
    def cancel(self) -> None: ...
```

### The runtime

The harness scopes the rollout's discard signal to the call that starts the policy. Direct callers can
wrap `PolicyRun(generator)` in `with cancel_opening_if(discarded):` from `positronic.utils.opening`.
During startup, nested policies share that recording's signal. A startup wait can obtain it with
`opening_cancellation()`. The signal expires when the policy first yields or startup raises.

Add `executor.start_tick()` to each outer observation for its decision time and tick.

```python
# One runtime shared by the runs in an episode.
class Runtime(ABC):
    def set_metadata(self, name: str, value: Any) -> None: ...

    def submit(
        self, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Answer[T]: ...

    def has_ready_answers(self) -> bool: ...
```

### Processors and policies

```python
class Processor(ABC, Generic[InputT, OutputT, ReturnT]):
    def run(
        self, runtime: Runtime, capabilities: Capabilities, *args: Any, **kwargs: Any
    ) -> ProcessorGenerator[InputT, OutputT, ReturnT]: ...

    def meta(self) -> dict[str, Any]: ...

    # Optional for local code; required for a deliverable component.
    def to_spec(self) -> dict[str, Any]: ...


Policy = Processor[Obs, Step, PolicyEnd]
```

`meta()` reports definition metadata. `to_spec()` declares a registered component
name, version, and plain-data constructor arguments; compositions contain nested specs.

A minimal policy yields no commands and asks to be called in 100 ms:

```python
from positronic.policy.base import Capabilities, Policy, PolicyGenerator, Runtime, Step
from positronic.policy.keys import OBS


class Hold(Policy):
    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        obs = yield
        while True:
            obs = yield Step({}, obs[OBS.TIME_NS] + 100_000_000)
```

### Composition and codecs

```python
class Codec(Processor[Obs, Any]):
    def capabilities(self, parent: Capabilities) -> Capabilities: ...
    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None: ...

    def encode(self, data: Obs) -> Obs: ...

    # `data` may be a list of commands; the codec decodes each one.
    def decode(self, data: Any) -> Any: ...

    def run(
        self, runtime: Runtime, capabilities: Capabilities, child: Processor[Obs, Any]
    ) -> ProcessorGenerator[Obs, Any]: ...

    def wrap(self, function: Callable[[Obs], Any]) -> Callable[[Obs], Any]: ...
```

A codec translates names in both directions. `capabilities(parent)` tells the
child which fields it can receive. `signature(parent, child)` tells the parent which
fields the codec needs to produce them. If a codec renames `q` to `position`,
the child can ask for `position` and the codec asks its parent for `q`.

`Codec.run` checks the child’s requirements during preparation, then encodes observations and decodes commands.
`Codec.wrap` does the same conversion around an ordinary function, wherever
the caller runs it. Functions have no run signature.

`encode` and the wrapped function receive read-only mappings, not private dictionaries. A codec can return
its input or a lazy view of it. Materialize a dictionary only where needed, for example at serialization.

`Sequential` gives each outer processor the rest of the sequence as its child.
For example, in `Sequential(TrajectoryPlayer(), ChunkedSchedule(fps=20))`,
`TrajectoryPlayer` starts the scheduler. The scheduler receives the inference
function, with any codecs around it, as an ordinary callable.

Codecs compose with `|` for sequential conversion and `&` for parallel conversion.
`Sequential.meta()` flattens and combines component metadata, with later
components winning on shared keys.

Each parent closes the runs it starts. External dependencies remain owned by their caller.

## Deferred, not to decide now

- Coordinating recovery across guards and schedulers, including pending inference
  and whether temporal history or server session state needs resetting;
  [#789](https://github.com/Positronic-Robotics/positronic/issues/789).
- Selecting which answers may wake a policy early. The [processor execution proposal](docs/processor-execution.md)
  covers waiting, observation snapshots, simulation charging and remote runs.
- Blended DAgger, a selector beside `Dagger` that mixes the commands of its children by a weight;
  [docs/blended-dagger.md](docs/blended-dagger.md) states the design and its open choices.
- The shape of the robot description, and a server's ability to refuse one.
- The wall-time timeline across machines — the rig clock and the server
  clock differ, and the records from both must align. #528 tracks the
  clock problem in pimm.
