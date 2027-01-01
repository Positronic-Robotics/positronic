# Processor execution: time, waiting and remote runs

**Design proposal.** [The Policy API](../DESIGN.md) describes the implemented contract. This note records
which semantics we want, why, and which choices still need an experiment. See the [migration plan](#migration-plan)
for the order of work. Names in the examples are provisional.

> Moving a computation to another machine should not decide what the robot does while it waits.

## Why separate execution from serving?

A function call suits a model that predicts from one request. It also gives the simulator a unit of work to
charge. But a video decoder needs the preceding frames, and [DreamZero](../../vendors/dreamzero/serving/server.py)
accumulates observations even on requests that produce no prediction. [Model sessions](https://github.com/Positronic-Robotics/positronic/pull/850)
give that state an owner and a lifetime. A processor run already does the same job locally.

There are two reasons to submit work: to let the policy keep acting and to let the simulator account for
latency. Tying the two together makes the same expensive operation cost simulated time when submitted and
nothing when called inline. The choice to keep acting belongs to the policy. Accounting belongs to the harness.

## Decisions

### One run owns one history

A `Processor` defines a reusable computation. Each `ProcessorRun` has its own signature and history. A policy
is a processor with a particular contract: it receives observations, yields a [step](../DESIGN.md#the-policy-step) and
returns a `PolicyEnd`. A server can serve a processor without knowing what a robot command or a policy step is.

`Processor.run()` returns a native generator. A parent can delegate the whole computation, including its
signature, exceptions, cleanup and final result, with `return (yield from child.run(...))`. A parent that
controls its child's inputs or timing [prepares](../base.py) the generator instead. Python starts `yield from`
with `next()`, which would send `None` to a primed generator. `run.delegate(obs)` supplies the actual input.

> The only way to observe or change a run's private state is to resume it. Two resumptions of the same run
> must never overlap.

This applies to a whole submitted stack, including stateful codecs. Inputs and outputs must not give another
execution context a way to mutate that history. A pure function needs no history and can run independent calls
in parallel. `max_in_flight` limits outstanding requests at an execution or transport boundary. A run can have
several requests queued and still process just one at a time.

Keep three choices separate:

- **Composition:** which input reaches each processor and which output comes back. A codec that decodes relative
  to a request needs that request, not the latest control observation.
- **Execution:** `Async` lets the caller continue and gives it an `Answer` instead of the value. The caller
  knows it gets an answer and decides how to wait. Ordinary processors need no executor to express their work.
- **Placement:** which work runs on the client and which runs in a server session. The transport must support
  the inputs and outputs that cross the boundary. A network boundary alone does not make a call asynchronous.

One possible design is a `Remote` processor that forwards a resumption to a session. In that design,
`Async(Remote(model))` and `Async(model)` should look alike to a scheduler. The server owns the loaded
weights across runs. Opening a session starts a run; sending another request advances that same run.
Discarding an answer does not roll back a resumption. Drain work before closing resources it uses.

### How `Async` finds the executor

A server can describe a client stack before the client has an episode. `Async` in that stack declares
where work leaves the control thread. The harness that runs the stack supplies the executor.

The harness binds `executor.submit` in a private `ContextVar` while it drives the policy, including
preparation. Each `Async` reads the binding once when its run starts. Preparation fails if the binding is
missing. Parents can start children on demand without passing an executor through the whole stack.

Only `Async` needs the submission function. Workers finish calls independently. Only the harness can
make their answers [visible to the policy](#one-observation-one-view-of-the-world), at the start of an
outermost resumption. Resuming a child leaves that snapshot unchanged.

### The embodiment is the boundary for control and recording

A DROID policy should work with a Franka arm and a separate Robotiq gripper or with one MuJoCo simulator.
The [embodiment](../../cfg/embodiment.py) exposes the same observations and commands in both cases. A YAM
also exposes arm state and grip separately, even though one driver runs both. Each measurement keeps its
own time.

A codec translates between the embodiment and the state and action spaces a model learned. Training and
inference must agree on what those representations mean. Keep domain values local and [serialize them](https://github.com/Positronic-Robotics/positronic/issues/638)
when writing a dataset or crossing a wire.

Teleoperation is a policy. Recording at the harness relates the observations available to the policy to the
commands it issued. Keep sampling between decisions to capture the motion. To know which frame an operator
actually saw, we would also need to know what the display showed.

A recording of joint positions lets us recompute poses with a better model. Keep measurements close to the
hardware where that gives future training recipes a choice. Weigh the cost of each extra view, higher
resolution or faster sampling rate against storage and control latency.

### Preparation composes like execution

The harness starts one policy. Each parent decides what it can supply to each child and starts the child
itself. In `Sequential`, the child is the rest of the sequence. A parent can prepare a child long before
it sends the first observation, or decide never to start it.

`Capabilities` names the observations a parent can supply. A policy can choose a camera before its first
frame arrives. Discovering names from the first sample would miss signals that appear later.

Each child sees its immediate parent's capabilities. A codec can rename a field, and parallel codecs combine
their output names. `SwitchHold` can supply the last grip command, using measured grip until the first
command. Only the measurement needs to come from the rig.

The child's first yield tells the parent what the run may consume. In a `Signature`, required inputs must
be supplied and optional inputs may be withheld. `Signature()` selects nothing. A bare yield leaves the
choice to the parent. The parent decides which inputs it needs in turn.

For example, a parent can check that its child can work with the fields a codec produces before
sending the first observation:

```python
offered = codec.capabilities(capabilities)
with prepare(child.run(runtime, offered)) as run:
    if run.signature is not None:
        run.signature.resolve(offered.observations)
    ...
```

This checks the names the parent supports. The parent still has to supply the required values each
time it advances the child. A suspended child can wait for its first input while its siblings act.

Opening a remote session can be part of preparation. Work after the first yield may delay the first
decision, but it cannot change the observation the parent already sent.

### A stable interface can carry changing values

A run relies on the observation and command descriptions it prepared against. An episode boundary need not
coincide with a change in calibration. A processor can consume a calibration estimate as a signal, whether
it arrives once at startup or a calibration procedure refines it while the run continues.

The harness samples and delivers signals without interpreting their contents. A processor that transforms a
signal also describes the result to its child. For example, a crop changes the pixel coordinates in which
camera intrinsics are expressed. The dataset and wire encodings do not determine the local value type.

### The parent decides when to advance a child

The same child can run in the background in one composition and stay suspended in another. To suspend a child,
the parent simply does not advance its generator. This neither stops the decision clock nor cancels submitted work.
The selector assigns roles; a child does not require siblings by name.

### One observation, one view of the world

> A worker finishing between two lines of policy code must not change the decision halfway through it.

At entry to the outermost policy resumption, the harness supplies decision time and tick with the observation
and fixes which answers are visible. All branches see the same completion snapshot. A call submitted during
this resumption can first become visible on a subsequent resumption, even if it costs zero episode time. Two
resumptions can share a time and tick. A tick alone therefore cannot identify a decision for replay.

Use `obs[OBS.TIME_NS]` and `obs[OBS.TICK]` from [policy keys](../keys.py) in the observation mapping.
The mapping lets a processor select its inputs without copying every field. A boundary that knows its schema
can pass just those fields to typed code. Do not send control fields to a model merely because they exist.

Keep decision time distinct from sample time. At 70 ms a prediction may arrive while `Periodic` is still
using a frame sampled at 50 ms. Its child needs both facts. A processor can transform the input it passes on;
that never changes the harness clock or the trial deadline. Live send and reply timestamps belong to
instrumentation, not to the policy's view of time.

The snapshot fixes answer visibility, not whether an external service will accept a request. Submission can
fail, including with `QueueFull`. To replay a decision, reproduce the observation, visible answers and any
admission outcomes the decision depended on. This does not make model execution deterministic.

### Persistent observations

> An observation remains valid for as long as a consumer retains it. The producer is responsible for ensuring
> that guarantee.

Consumers treat the mapping and its contents as read-only. This applies to arrays and nested values, not
just the top-level keys. A processor that supplies a derived observation is itself a producer. It can share
unchanged values, but must not overwrite a published value when preparing the next one. A processor may
retain an input across yields or pass it to a worker without defensively copying it.

> An observation is a consistent selection of independently timestamped signal samples, not a claim that
> every sensor captured its value at the same instant.

### Codecs and image placement

In `Sequential(codec, schedule)`, the codec transforms the observations the schedule receives and the
commands it returns. In `Sequential(schedule, codec)`, the schedule submits a function that includes the
codec. Encoding and decoding then happen on the worker, and the function carries no signature.

A codec is a processor. It can keep state in its generator and use the same
`encode` and `decode` around an ordinary function. Once `Async` can submit work to a prepared child, the
schedule can learn the codec's requirements without moving encoding onto the control thread.

`encode` receives a read-only mapping. Selecting one field need not read another. A consumer that needs a
dictionary, such as a serializer, makes one at that boundary.

Requirements name the cameras. The server's codec specifies how to resize their images. For new stacks,
let the schedule select the input, then resize eagerly inside the submitted call. This skips unused frames
and keeps resizing off the control thread without a general lazy-transform API.

**Follow-up:** retire the lazy `TransformImages.run` override. Check [deployed stack orders](../codecs/tests/test_image.py)
for pixel values, validation errors, resize counts and execution thread. Isolate any necessary
[legacy behavior](https://github.com/Positronic-Robotics/positronic/pull/1849) in compatibility code rather
than silently moving a resize past a processor that might read the images.

### Signal samples

Carry timing with the value it describes. [Sample](../base.py) holds `value`, `emitted_ns` and `received_ns`.
The [harness](../harness.py) gives fields of one message the same stamps and reuses their samples until
another delivery. The recorder still gets plain values and all original timelines.

> Do not invent timestamps. An ordinary value is a valid input.

A mapping can contain both `Sample` instances and plain values, including images. Leave a static task
or an unstamped image plain. If only one event is known, leave the other timestamp `None`. Freezing the
wrapper does not freeze its pixels; the producer still owns the stability guarantee.

Both stamps use the episode clock, so they can be compared directly with `OBS.TIME_NS` and `OBS_TIME_NS`.
Project [signal timestamps](../../../pimm/time.py) onto world time in simulation and host monotonic time
on a rig. Keep the original timelines available to recording. A camera's hardware capture time may use a
different clock; it is not the emission time.

| Event | Example | Meaning |
| --- | ---: | --- |
| `frame.emitted_ns` | 15 ms | The producer emitted this signal value. |
| `frame.received_ns` | 23 ms | The harness receiver first read this delivery. Repeated reads keep that stamp. |
| `obs[OBS_TIME_NS]` | 25 ms | `Periodic` selected the observation for its sample. |
| `obs[OBS.TIME_NS]` | 40 ms | A new decision reuses that sample. Only the decision clock advances. |

> Transforming the representation of a measurement does not change when it was emitted or received.

`frame.map(resize)` transforms the value and preserves both stamps. Selecting or renaming a field moves
its sample intact. Combining independent samples does not imply a single timestamp for the result.
[UnpackSamples](../codecs/observation.py) exposes `sample.value` on access and passes plain fields through.
Place it before a policy or model that consumes values. A guard can read this view while forwarding the
original samples to its child.

> Adapt a published contract where it enters the system, not throughout the new implementation.

[Compatibility](../compatibility.py) puts `UnpackSamples` before a server-declared v2/v3 client stack, not
before every local policy. When a server first needs samples on the client, introduce an explicitly opt-in,
experimental stack declaration that older clients reject. Keep it out of `latest` and require matching builds
while its semantics evolve. A client-side change alone needs no new inference messages.

### Measuring observation age

> Instrumentation should observe the computation. The computation should not have to maintain the
> instrument’s model of what it is doing.

A [rig latency study](https://github.com/Positronic-Robotics/internal/issues/3263) compared sensor delay
with inference time and arm holds. A single age at worker start cannot distinguish a slow sensor from a
policy reusing an old observation. [Measure the two delays separately](../../../docs/telemetry.md#reading-holds-and-observation-age).

In the example, the frame is 10 ms old at the 25 ms decision. A worker starting at 43 ms receives a sample
selected 18 ms ago, even though the current decision is at 40 ms. The harness knows each signal's emission;
the schedule knows the sample it selected. Neither needs to tell generic submission what a callable reads.

Replay selects a delivery by the episode's playback timeline. Only recorded emission and receipt times
on the episode clock describe the signal. A harness read or a recording time cannot stand in for either.

### Snapshot cost and image ownership

> Persistent observations are a semantic guarantee. Copying is just one possible implementation of that guarantee.

> Fix which frame the observation refers to when sampling. Defer work on that frame until it is needed.

If a camera publishes frame B after the harness samples A, a first read by an inference worker must still
produce A. Deferring a read of the latest signal would produce B. A timestamp or delivery number identifies
A but cannot preserve its pixels.

The [harness](../harness.py) reuses unchanged observations. On a new shared-memory camera delivery the
[receiver](../../../pimm/world.py) copies pixels into a reusable array and the harness copies the array to
keep it valid across reads. A policy that finishes using the pixels before the next receiver read could
borrow that array read-only. But submitted work and retained samples can outlive a call. Recording runs on
the harness thread and can sample between calls. Read-only access alone cannot stop the next receiver read
from overwriting the pixels. Defer changing buffer ownership until measurements justify it. A stable, owned
frame can support lazy transforms; avoiding the initial copy would require the producer or transport to
retain that version until readers release it.

Investigate whether harness-controlled prefetch and receiver buffer ownership can eliminate the second
copy. Measure separately the cost of `Periodic` copying a whole observation before the policy-side resize
in [Dream](../../vendors/dream/stream.py) and [DreamZero](../../vendors/dreamzero/serving/recipe.py).
Prefer retaining a stable sample and resizing only when needed. Test a new receiver delivery while a worker
still reads the old frame. A buffer redesign is not a prerequisite for the observation contract.

**Performance requirement:** adding the decision clock must not read or copy unrelated fields. Evaluate
control cadence and frame age separately: [the teleop experiment](https://github.com/Positronic-Robotics/positronic/pull/1713)
shows that waiting for image encoding can slow pose updates even when the harness keeps its cadence. It
does not measure the cost of snapshot copies.

Keep field selection cheap: checking keys, overlaying time or dropping a camera should not force its pixels.
Expanding the entire mapping with `dict(obs)` or `**obs` can defeat that property. Test a delayed first read
after the camera has advanced, including a retained observation and an outstanding call.

### WALL charges the whole resumption

> The world advances under the **previous** command while the policy computes the next one.

Charge elapsed wall time from entry into the outermost `send` until it yields or returns, including inline
Python, codecs and blocking calls. Do not sum nested timings. In simulation the harness must account for
that interval **before** emitting commands or accepting an episode end. A trial can end during the interval.
The simulator need not advance inside a nested Python call.

1. Take a snapshot and measure one outer call.
2. Advance the simulated world to the end of that interval.
3. Emit any commands, then check the episode verdict before the next decision.
4. If the requested condition is already satisfied, take the next snapshot. Otherwise advance toward it.
   A deadline is known in advance. For an unfinished call the executor must bound how far simulation can
   advance until the completion time is known. A completion alone does not interrupt the outer call.

Consider a resumption starting at episode time 0, with 30 ms of inline work and a submitted call taking 50 ms
from submission. Ignore tick rounding and assume no other costs:

| Order | Earliest command from this step | Earliest visibility of the submitted answer |
| --- | ---: | ---: |
| Inline work, then submit | 30 ms | 80 ms |
| Submit, then inline work | 30 ms | 50 ms |

The observation may be stamped 0 in both requests. The executor needs the submission offset within the
resumption, not a new sensor sample. An answer due at 10 ms during the same 30 ms step cannot interrupt it.
If requested, it can prompt a new decision when control returns. Neither overlap nor time spent advancing the
simulator should be billed twice.

`ZERO` permits same-time answers. Keep `SERVER` separate from the WALL rule. [Its motivation](https://github.com/Positronic-Robotics/positronic/pull/1411)
is to exclude competition from other evaluation sessions. That does not settle how to charge two dependent
calls from the **same** session, or client work around a server call.

### A caller chooses what to do while waiting

`answer.done()` asks a question about this resumption. `OnAnswer(answer)` asks for a future resumption.
`At(t) | OnAnswer(answer)` requests whichever comes first. A parent can combine its children's conditions
without inspecting everything submitted in the episode.

The [LLM policy](../../vendors/llm/policy.py) uses `result, obs = yield from wait_for(answer, obs)`.
The [helper](../DESIGN.md#the-policy-step) yields empty command mappings, which would hand control back
in a `Dagger` manager. Keep teleop's `HoldLatestCommands` behavior until we address
[ownership](#7d-selection-and-ownership).

Delegation has the same shape. A parent can prepare both children and check their requirements before
either acts, then decide when to switch using ordinary Python control flow:

```python
result, obs = yield from approach.delegate(obs)
if result is not PolicyEnd.COMPLETE:
    return result
result, obs = yield from grasp.delegate(obs)
return result
```

The observation on which `approach` finishes is the first input to `grasp`, even if `approach` finished
without emitting a step. Each child receives its own first input, not a second priming request.

> A child says when it can make progress. Its parent decides what to do until then.

Suppose a player has waypoints at 20, 40 and 60 ms and the scheduler waits for an answer that arrives at 55 ms.
The player combines the next waypoint deadline with the child's condition. It plays at 20 and 40 without
resuming the scheduler, then resumes it at 55 before deciding what to play at 60. The answer still passes
through the outer policy, including guards and selection. A sibling's unrelated completion is not a request
from this scheduler.

Use ordinary `send` for a resumption and `yield from` for delegation. A model that computes a value per
request needs neither a policy runtime nor a new coroutine protocol.

### Server-local waits

> A wait belongs to the scheduler that can satisfy it. The wire carries requests and replies, not local handles.

A session can keep a request open while its processor waits for a local answer. The server watches the answer,
resumes that run when it becomes available, and sends the eventual result as the one reply to the request.
No client poll is necessary. A waiting run must release the model worker, not block it waiting for queued work.
The server still serializes resumptions of each run and drains work on disconnect.

This case is different from asking for a **new observation**, a deadline on the **client's episode clock**,
or an unsolicited command after a reply. A local wake supplies none of those.

**Open experiment:** does a wake resume a continuation with no input, or deliver a new observation? A server
can keep the request in its generator locals and resume with `next(generator)` after the answer becomes visible.
For a policy, compare that with the fresh observation in `wait_for` above. A player may need to know which
waypoint is due now even when a child only needs its answer. Do not make the cause of a wake implicitly
select the input type: a deadline and an answer can coincide.

## Removing the processor's dependency on Runtime

A run needs its inputs and its explicit dependencies. The harness still needs a clock, workers and a recorder.
Separate startup requirements, episode facts and telemetry:

| Information | Consumer | Consequence for the design |
| --- | --- | --- |
| Needs and pose frames learned during preparation | [Harness](../harness.py) and [selector](../selector.py) before control starts | Expose a run's requirements at startup, even without recording. |
| Remote settings and session identity | Episode readers | Publish static values at startup. Replace the session ID only once a reconnected session answers. |
| Source outcome | [DAgger dataset](../../dagger/reader.py) | Publish the source and its end with `telemetry.set_static` when the selector returns, not while a driver waits for handback. |
| Skipped samples and schedule statistics | Episode records and profiling | Publish the latest totals with `telemetry.set_static` before cleanup. |
| LLM usage and transcript | Episode and server records | Publish cumulative usage and the local transcript as static values. Keep the served transcript in the session record. |

> A processor must be able to describe what it needs without a recorder, and report what it did without
> changing its computation.

A remote run learns its inputs when its session opens. A parent must see those inputs before it
selects its own. Use a [lossless series](../DESIGN.md#recording-and-logging)
for per-step facts that determine whether data qualifies for training, and static values for episode-wide facts.
Neither channel supplies control inputs.

For server reporting, distinguish what belongs in a reply from what belongs in a diagnostic stream. The
[LLM server](../../vendors/llm/server.py) returns cumulative usage with each reply and writes a separate session
record. Use scoped, write-only reporting for optional diagnostics. A processor cannot read control inputs
from this channel and must not depend on successful delivery. The representation and delivery guarantees for
required episode records remain open.

## Open decisions and how to settle them

1. **What exactly wakes a run?** Try an already visible answer, simultaneous completions, a timeout tied with
   an answer, cancellation and a paused child. A completion between snapshot and registration must not be lost;
   an unread answer must not spin.
2. **Which remote stacks need timestamps?** Try a stack that selects frames by age. Can it make the choice
   on the client? Which stamps, if any, must reach the server? Check behavior when a stamp is missing.
3. **Which records must survive?** Test an episode ending while the run is suspended. The harness writes episode
   metadata before it closes the generator. A summary produced only in the generator's `finally` can be too late.
   Decide how to associate server reports with a session and request, including calls whose result is discarded.
4. **What crosses a session boundary?** Test input order under pipelining, generator return versus exception,
   a disconnect during a wait and cleanup. An uncaught exception closes a Python generator. Retrying after a
   state change is not necessarily safe.
5. **Who may see which signals?** Distinguish what the harness exposes to each policy from what a server
   requests and what the recorder retains. Filtering at transmission cannot undo earlier disclosure.
6. **How do we describe an embodiment as data?** Compare real and simulated DROID with YAM. Cartesian
   teleoperation needs a pose at an agreed site, whether measured or computed from joints. A leader arm
   needs the joint count and order. Which facts belong to the signal, the sample or the robot model?
   Should [cameras](../../drivers/camera/__init__.py) expose `.meta`? Separate configured settings from facts
   learned on open. [FoveaVLA](../../vendors/foveavla/codecs.py) needs focal length and stereo baseline to
   compute a request. Which facts describe a stream, which belong to a frame, and which are just for recording?
   Retain a frame across a camera reopen or recalibration. Which geometry should inference and replay use if
   the camera moved? What if only the estimate improved?
7. **What does a child observe on handback?** Test an interrupted trajectory and commands withheld by a parent.
8. **Should demand reach the drivers?** On a continuously running rig, switch between policies that use
   different cameras. Compare skipping a receiver read with stopping production at the driver. Measure
   sensor reads, transfers and copies separately. Recording and safety can still need a signal the policy
   skips. Can drivers take demand as an input, or does PIMM need dynamic subscriptions?

## Migration plan

Keep each change independently reviewable. Separate API changes from changes to measured latency.
Exercise the same computation locally, on a worker and inside a server before deciding how to describe
its interfaces across a network.

Move responsibilities before removing APIs. Add no new computational dependencies on `meta()`. Give
settings to the code that uses them, check requirements during preparation and report episode facts
through telemetry. Retiring inference `meta()` does not retire dataset, episode or recorded signal metadata.

### 1–5. Preparation, timing and waiting

1. **Capabilities.** Pass observation names from parent to child during preparation. Test a rename,
   parallel branches and a signal absent from the first sample. Use the configured serializer outputs
   until the embodiment can describe native signals directly. Leave acquisition and recording unchanged.
2. **Observation requirements.** Declare observation inputs in run signatures. Check every declared
   dependency before the first command, including a suspended base.
   Test a selector with declared and unspecified children, and check replay. Preserve the published
   [`needs` rules](../../offboard/README.md#observation-requirements): a server that names just its cameras
   may also read joints and grip.
3. **Pose frames and identification.** Declare
   [pose frames](../../drivers/roboarm/README.md#declaring-pose-frames-in-a-policy) in run signatures.
   Report episode settings with `telemetry.set_static`. Preserve policy identity when reset fails and
   server identity when cleanup fails. Keep published deployment settings at the client/server boundary.
4. **Answer snapshots, then WALL charging.** Verify visibility at resumption boundaries. In a separate change,
   charge the whole outer call. Test overlap, missed deadlines and environment termination with controlled clocks.
5. **Wake requests and waiting.** Combine time and answer requests in players and selectors. Extract
   [the wait loop](#a-caller-chooses-what-to-do-while-waiting) in the LLM policy without changing the
   `Step` contract. Test early calls, an already visible answer and the observation returned by delegation.

### 6a. Async and ordinary functions

[Bind submission to `Async`](#how-async-finds-the-executor). Adapt ordinary functions to processors so a
scheduler can prepare its child and see its signature across the worker boundary. A missing grip required
by a state encoder must fail before the first command. Check that `ChangeEEFrame` declares its poses during
preparation and that encoding stays on the worker.

Test ordering, admission, cancellation and draining. Keep remote requests in flight during a prediction:
at 15 Hz a client waiting for each 100 ms round trip will fall behind. Check that a stateful child retains
one history. Let `Async` measure worker execution and the client measure the round trip. Rename `policy.submit`
at this boundary: it times execution, not submission. Preserve `charged_ms` and the timing report's grouping
of encodes by call.

### 6b. Remove Runtime from processors

Move callers of `runtime.submit` to `Async`, then remove the `Runtime` argument from runs and preparation.
Keep the executor, clock and recorder in the harness. Check that a synchronous child can run without them.

### 6c. Simplify schedulers

Revisit `InferenceSchedule`, `ChunkedSchedule`, `RTCSchedule`, `HoldLatestCommands`, the LLM policy and
Dream streaming. Let each choose when to submit and what to do with a reply. Remove duplicated worker and
queue management. Pass execution settings such as action FPS explicitly. Preserve polling, playback and
teleop takeover behavior, including synchronous polls that need the current observation.

### 6d. Separate acquisition, supervision and recording

Separate reading signals and detecting faults from writing samples and profiling the control loop. Keep the
policy's input representation unchanged. With no recorder, a device fault must still end an answer-only
wait with no deadline. With recording, preserve samples between calls and their `harness.step` alignment.

### 7. Processors inside servers

Let a model session run a composition of processors around the loaded model. Try moving
[DreamZero's frame history and prediction cadence](../../vendors/dreamzero/serving/server.py) into a
processor. Verify that sessions share weights but not history, and that the same stack runs locally.
Keep the server installation lightweight.

### 7a. Processor interfaces and signal semantics

Explore how each participant describes what it offers and needs, and how the composition validates the
connections. Can commands and auxiliary results share one output mapping? Try connecting a two-arm policy
to one arm. Distinguish an intentionally unused output from a misspelled or unwired command before motion.

Can synchronous processor stacks use PIMM's distinction between the latest value and a new delivery while
keeping native generators and parent-controlled scheduling? Test a source that updates more slowly than its
consumer. Retaining a target should not require repeatedly issuing it. Do not replay a delta as a new action.

### 7b. Native values and boundary serialization

[Carry domain values to the boundary](https://github.com/Positronic-Robotics/positronic/issues/638).
Describe native signals and pose frames during preparation, independently of serializer suffixes. Review
camera inputs as part of the [embodiment questions](#open-decisions-and-how-to-settle-them). Encode for
storage at the dataset writer and for transport at the network boundary. Preserve published wire fields
and recorded signal names.

### 7c. Simplify the harness around native signals

Remove observation flattening and serializer-derived capabilities from the harness. Run the same policy
locally and remotely, each with and without recording. A local unrecorded run needs neither serializer;
enabling recording must not change policy inputs. [Snapshot lifetime](#snapshot-cost-and-image-ownership)
is independent of serialization: a worker must still see the frame selected for it after the next delivery.

### 7d. Selection and ownership

Run teleop both alone and as a `Dagger` manager. Explore explicit ownership independent of command updates.
Test a clutch press, a wait while the base keeps running, and release. On handback the selector may need
to emit the base's latest target even if the base has no new update. Check interrupted trajectories and
commands withheld by `SwitchHold`.

Try `Blend` with sources at different rates. Can it read the latest absolute targets without asking the
slower source to repeat them? Decide whether `HoldLatestCommands` still has a role. Preserve its published
specifications at the compatibility boundary.

### 8. Client and server preparation

Compare a stateful run locally and remotely, including codec placement. Decide whether forwarding
resumptions warrants a separate `Remote` processor.

The server declares the client stack, so the client can prepare it against local capabilities without
changing the protocol. Try a model that requires a wrist image and uses depth when available. Published
`needs` makes depth mandatory if listed and withholds it otherwise. Would an explicit list of required and
optional inputs in the handshake suffice? Only send capabilities if the server itself must choose based on
what the rig offers. Keep the wire format independent of the Python types and preserve existing deployments.

### 8a. Retire inference `meta()`

Give training recipes explicit inputs where they read codec metadata. Remove `meta()` from `Processor`,
codecs, `Model` and `PolicyDeployment`. Remove the merges in `Sequential`, composed codecs and the server.
Retire the `Metadata` codec once its consumers have explicit inputs. Preserve the published handshake,
including deployments where only the client stack declares `needs` or `ee_frames`. Test a teleop stack
with `ChangeEEFrame` after the scheduler.

### 8b. Server telemetry

Carry server telemetry to the episode dataset. At session opening, report the model and checkpoint with
`telemetry.set_static`. Record them under `inference.policy.server` even if the session ends before the
first inference call. Replace `Model.usage()` with cumulative updates through the same channel. Keep served
transcripts on the server. Test concurrent sessions and selector sources for isolation, and check that
disabling recording leaves preparation and execution unchanged. Decide which fields cross, how scopes
compose and how to represent timestamps from different clocks.

### 9. Recording and training

Explore a dataset transform that maps one recording to zero or more episodes. Use
[DAgger corrections](../../dagger/README.md) to test whether generic filtering, splitting and sample
alignment can leave only the correction rules in `DaggerDataset`.

### Independent investigations

- **Simulation and replay.** Once server execution is clear, compare `SERVER` charging for dependent and
  overlapping calls with a fixed simulated latency. Test replay and cross-machine completion notifications.
- **Data ownership and performance.** Measure buffer copies, lazy acquisition and driver demand separately
  before changing ownership. For harness timing, compare attaching measurements to `harness.step` by name
  with batching writes. Preserve the counts for samples taken between decisions.
