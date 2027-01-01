# Pimm: Immediate-Mode Middleware for Robotics

Pimm (Positronic IMMediate) is a tiny runtime that lets you describe a robotics
application as a handful of control loops, wire their inputs and outputs, and let
an orchestrator keep everybody up to date. It borrows the *immediate-mode* mindset
from GUI frameworks such as [ImGui](https://github.com/ocornut/imgui)/[egui](https://github.com/emilk/egui):
every loop reads the freshest data, computes the next command, emits it, and yields
right away—no hidden graph, no long-lived callbacks.

What makes this valuable for ML-oriented robotics is that you stay in plain
Python. There is no special DSL, no ROS launch files, and you can unit-test each
piece exactly like any other Python class.

## First Contact: Two Loops and a Wire

Below is the smallest useful Pimm program. A sensor publishes a sine wave based on
system time, and a logger prints whatever comes in. Notice how we only describe
*what* each system does; the `World` takes care of choosing transports and keeping
both loops alive (with the sensor happily running in a background process).

```python
import math

import pimm


class SineSensor(pimm.ControlSystem):
    def __init__(self, hz: float = 0.5):
        self._hz = hz
        self.signal = pimm.ControlSystemEmitter(self)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock):
        while not should_stop.value:
            now = clock.now()            # monotonic seconds supplied by the World
            sample = math.sin(2 * math.pi * self._hz * now)
            self.signal.emit(sample)
            yield pimm.Sleep(0.02)


class ConsoleLogger(pimm.ControlSystem):
    def __init__(self):
        self.source = pimm.ControlSystemReceiver(self)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock):
        while not should_stop.value:
            try:
                value = self.source.value
                print(f"{clock.now():.2f}s -> {value:+.3f}")
            except pimm.NoValueException:
                pass
            yield pimm.Sleep(0.1)


with pimm.World() as world:
    sensor = SineSensor()
    logger = ConsoleLogger()

    world.connect(sensor.signal, logger.source)

    world.run(logger, background=sensor)
```

Run it and you will see a stream of timestamps and sine values. A few important
things happened under the hood:

- `world.connect(...)` recorded that the sensor feeds the logger. Later, `world.start`
  noticed they run in different processes (the sensor goes to the background) and
  automatically chose a multiprocessing queue for that connection.
- Background control systems are spawned using Python's **spawn** multiprocessing
  context. This makes process boundaries explicit and helps catch "it worked under
  fork" foot-guns, but it also means background control systems (and anything they
  capture) must be **picklable**.
- `world.run(...)` schedules the logger in the main process and waits out each
  `Sleep`. To decide how to wait yourself, iterate `world.start(...)`: it yields a
  `pimm.Command` at each pass, a `Sleep` or a `Yield`.
- When the with-block ends—or the user kills the program—the world notifies every
  loop through the `should_stop` signal so they can exit gracefully.
- A control system RETURNING raises that same signal, background or foreground alike. So stopping
  a world is a supervisor loop returning when it decides the run is over.
- A background process that fails also stops the world. It fails when it raises, exits with a
  non-zero code, or ends by a signal such as SIGSEGV. The world runs its normal teardown and then
  raises `pimm.BackgroundProcessError`, which names the process. SIGINT and SIGTERM are stop
  requests, so a process that ends by one of them causes no error.
- `World(process_scope=...)` opens a scope in each background process around its loop, under the
  process's name. The scope is pickled into the child, so it must be a module-level callable. No two
  background processes of one world share a name: the second of one name gets the suffix `.2`.

That is the whole workflow: build small `ControlSystem` classes, `connect` their
signals, and `start` whichever group you want to supervise directly. Everything
else is plumbing you no longer have to write.

## Signals: One Pipe per Idea

Signals are the heart of Pimm. Conceptually, a signal is a one-way pipe that
carries mutually exclusive information. When a message travels down the pipe it
replaces whatever was there before, so a reader always sees the newest payload—even
if some messages were dropped along the way.

This leads to a simple rule of thumb:

> **If two pieces of data cannot both be acted on, they belong to the same signal.**

Examples:

- A robot controller that can accept *either* joint-space *or* Cartesian commands
  should publish them on a single signal, because executing one invalidates the
  other.
- A camera driver can bundle the latest image frame, camera intrinsics, or error
  state into one message. The logger only needs the freshest view of that stream;
  history is irrelevant.
- WebXR inputs (poses + button presses) form a signal because you only care about
  the latest controller state.

Because the newest value overwrites older ones, Pimm keeps signals lightweight and
non-blocking. You can treat them as "push the latest observation" rather than
"append to a queue". When you *do* need historical data (e.g., recording datasets)
that logic lives in a dedicated control system such as `positronic.drivers.recording.ds_writer_agent`.

Signals also expose freshness straight on the payload: every `Message` has an
`updated` flag that is `True` only when the value changed since the previous read.
Control loops can gate their work on that bit without extra wrappers.

`ControlSystemReceiver` reads `None` until real data arrives. `DefaultingReceiver`
takes a `default=` instead and always has a value: until the first message it
returns that default with `updated=False`.

An emitter sends a `pimm.SignalError` in place of data while its signal has no
valid value, for example while a camera is lost. The error is the newest value
until the next data replaces it. `read()` returns a message whose `data` is the
error. `value` and `value_updated` raise it, as `value` raises `NoValueException`
before the first message. So a reader that must continue after the error reads
the message and checks its `data`, and every other reader raises. Across
processes the error goes on the queue beside the shared-memory buffer, and it
does not choose the transport.

For data transformation, Pimm provides:

- `pimm.map(signal, func)` transforms data on the way in or out. If `func`
  returns `None`, the value is filtered: receivers return the last valid message
  while emitters skip emission entirely. This enables conditional filtering like
  `lambda x: x if x > 0 else None`. A `SignalError` passes through, and `func`
  does not get it.

### Message time

`msg.time` is a read-only `pimm.Time`: integer coordinates on named clocks.
Pimm stamps `emitted.wall` before forwarding data and `received.wall` on the receiver's
first delivery. Reading the cached value keeps its time. Each receiver has its own receipt time.
`wall` uses a monotonic clock in nanoseconds; it is elapsed time, not a UTC date.

`emit(data)` returns a `Message` with the source value and its emission timestamps, plus any producer timelines.
It has no receipt timestamps. Receivers add their own receipt timestamps without changing the returned message.

`world` is the application's clock: wall time on hardware and simulated time in simulation.
On hardware, `emitted.world` equals `emitted.wall`, and `received.world` equals `received.wall`.
Background simulation endpoints have no access to simulation time and supply only wall coordinates.
A receiver in the simulation process stamps `received.world` even for background emissions.

Producers can attach extra timelines with `emitter.emit(data, time=pimm.Time(**{"camera.capture": capture_ns}))`.
The `emitted.*` and `received.*` namespaces are reserved. Device coordinates must obey the
same ordering rules when recorded: every coordinate is non-decreasing and at least one increases.
Otherwise, put them in the payload.

### Optional Connectors for Duck Typing

Sometimes control systems need compatible interfaces even when they don't share
all the same inputs or outputs. `FakeEmitter` and `FakeReceiver` act as
placeholders that prevent signal flow:

```python
class Recorder(pimm.ControlSystem):
    def __init__(self):
        self.robot_state = pimm.ControlSystemReceiver(self)
        self.gripper_state = pimm.FakeReceiver(self)  # Optional input
        # ...

class Harness(pimm.ControlSystem):
    def __init__(self):
        self.robot_state = pimm.ControlSystemReceiver(self)
        self.gripper_state = pimm.ControlSystemReceiver(self)  # Required input
        # ...
```

When you connect a `FakeEmitter` or `FakeReceiver`, `world.connect` silently
ignores the connection—no data flows, no transport is created. This lets you
write wiring code that works with both control systems without branching:

```python
world.connect(robot.state, controller.robot_state)
world.connect(gripper.state, controller.gripper_state)  # No-op if FakeReceiver
```

Use fake connectors when control systems share most of their interface but differ
in optional signals. The type system sees them as normal connectors, so your
wiring stays uniform.

For control systems with many inputs or outputs, `ReceiverDict` and `EmitterDict`
lazily allocate connectors on access. Pass `fake=True` to make all connectors fake,
or `fake={'key1', 'key2'}` to make only specific ones fake:

```python
class MultiCameraSystem(pimm.ControlSystem):
    def __init__(self):
        # Create receivers for cameras, some may not exist
        self.cameras = pimm.ReceiverDict(self, fake={'camera3', 'camera4'})

    def run(self, should_stop, clock):
        while not should_stop.value:
            # Access cameras by key - real ones get data, fake ones are ignored
            frame1 = self.cameras['camera1'].read()
            frame2 = self.cameras['camera2'].read()
            # camera3 and camera4 are fake, connections to them are ignored
            yield pimm.Sleep(0.03)
```

## Calls: Ask and Get an Answer

A signal carries the latest state; a call carries a request that expects a reply. One control
system declares a `pimm.calls.ControlSystemHandler` and serves calls inside its own loop; another
declares a `pimm.calls.ControlSystemCaller` and gets an `Answer` per call. The
type parameters are the request type and the result type; a call carrying several values takes one
dataclass.

```python
class Robot(pimm.ControlSystem):
    def __init__(self):
        self.reset = pimm.calls.ControlSystemHandler[bool, None](self)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock):
        while not should_stop.value:
            for call in self.reset.incoming():
                call.set_result(self._reset(home=call.request))   # or call.set_exception(exc)
            yield pimm.Sleep(0.01)


class Policy(pimm.ControlSystem):
    def __init__(self):
        self.reset = pimm.calls.ControlSystemCaller[bool, None](self)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock):
        answer = self.reset(True)
        while not answer.done():
            yield pimm.Sleep(0.01)
        answer.result()                              # re-raises what the handler set
        ...


world.connect(policy.reset, robot.reset)
```

`incoming()` hands out calls one at a time; a call may be answered right away or kept and answered
on a later tick, and one the handler has not reached waits for the next `incoming()`. No call and no reply is dropped, whether the two systems share a process or not. An
`Answer` is completed only by the handler and never waits for it: a caller polls `done()` between
sleeps, and `result()` on an unanswered call raises. The full contract is the docstring of
[`pimm/calls.py`](calls.py).

## Control Systems and the World

A control system is any class that subclasses `pimm.ControlSystem` and implements
`run(should_stop, clock) -> Iterator[pimm.Command]`, where a command is `pimm.Sleep` or
`pimm.Yield`. Inside that method you are free
to use regular Python. Emitters (`ControlSystemEmitter`) and receivers
(`ControlSystemReceiver`) are just fields on the object; they keep track of their
owner so the world can wire them correctly.

Each loop in `run`, and each helper loop that `run` calls, keeps these rules:

- **Wait with `yield pimm.Sleep(secs)`, not with a system call such as `time.sleep`.** In the
  main-process group `interleave` advances the peers while one loop sleeps, so a blocking call there
  stalls them all.
- **Yield on each pass.** Use `yield pimm.Sleep(0)` when you are ready to run again but need to give
  other due loops a turn. It schedules its own wake, one nanosecond later in virtual time.
  Use `yield pimm.Yield()` to run at the next wake scheduled by another loop, for example on each
  physics step. A helper that loops is a generator, and `run` yields each command that the helper yields.
- **Give a helper loop its stop condition as an argument, and check it on each pass.** A wait in the
  active phase stops on `should_stop`, so it ends when the world stops. A shutdown wait starts after
  `should_stop` is set, so it stops on its own deadline.

The `World` runtime plays three roles:

1. **Connection planner.** Each call to `world.connect(emitter, receiver, ...)`
   records a link. When you later call `world.start`, the world consults those
   links, decides which ones stay local, which ones must cross processes, and
   binds the underlying transports accordingly. Optional `emitter_wrapper` /
   `receiver_wrapper` hooks let you decorate signals (rate limiting, logging,
   transforms) at bind time.
2. **Scheduler.** `world.start(main, background=None)` starts the chosen control
   systems, spawns background ones in daemon processes (via the **spawn**
   multiprocessing context), and returns an iterator of `pimm.Command` values for the
   main-process group. If you prefer a convenience wrapper you can call
   `world.run(*main_loops)` instead.
3. **Lifecycle manager.** Entering the `with pimm.World()` block creates shared
   resources; exiting it cleans up queues, shared-memory buffers, and background
   processes even if exceptions occur.

### Pairing Connectors

Once you have declared your wiring it is often handy to keep a handle to the
"other side" of that connection in the supervising process. `World.pair` makes
this trivial: pass it either a `ControlSystemEmitter` or `ControlSystemReceiver`
and it fabricates the matching endpoint with the same owning control system. The
world then immediately wires the pair using the same transport selection logic as
`connect`, so the paired endpoint stays in sync with its peer even if the peer
lives in a background process.

This lets the main process nudge or observe background systems after
`world.start(...)` returns. For example,
[`positronic/replay_record.py`](../positronic/replay_record.py) pairs the
dataset writer's command receiver and starts an episode once the loops run:

```python
ds_cmd = world.pair(ds_agent.command)
sim_iter = world.start([sim, replay, ds_agent], gui)
ds_cmd.emit(DsWriterCommand.START(output_path, episode.static))
for _ in sim_iter:
    p_bar.n = round(world.clock.now(), 1)
```

Because the paired emitter shares ownership with the dataset agent, the world
chooses the appropriate pipe automatically. You can use the same trick to pair
state receivers for quick debugging dashboards or to expose one-off control knobs
without writing bespoke plumbing.

Control systems deliberately use generators rather than Python `async` because it
keeps your code uncoloured. You can call a loop from tests using a simple `for`
loop, or plug it into different schedulers without rewriting it.

## Moving Large Blobs

Some signals (camera frames, robot state vectors) require a large bandwidth and/or
small latency, and hence benefit from communication channels that avoid serialisation.
`world.mp_pipe(transport=pimm.world.TransportMode.SHARED_MEMORY)` returns an emitter/receiver pair backed by shared memory. Payloads implement the `SMCompliant` protocol—
`pimm.shared_memory.NumpySMAdapter` handles numpy arrays—so emitters know how big
the buffer should be. `NumpySMAdapter` copies the array into the buffer on the emitter side
and out of the buffer on the receiver side, with no pickling. A custom `SMCompliant` type
defines its own buffer write and read. If your data
implements `SMCompliant` protocol, the shared memory communication will be used
automatcially without your explicit request.

## Learn from Real Pipelines

- [`positronic/wire.py`](../positronic/wire.py) wires the harness, the robot
  drivers, the cameras and a dataset logger into one `World` with `world.connect`.
- [`positronic/simulator/mujoco/sim.py`](../positronic/simulator/mujoco/sim.py)
  exposes MuJoCo as a `ControlSystem` that also serves as the global clock, so the
  simulator drives every other loop deterministically.
- [`positronic/tests/`](../positronic/tests) contains compact fixtures that mock
  clocks, pipes, and loops for unit testing.

Pimm is alpha software and continues to evolve. The next milestone is decoupling
connection planning from scheduling so you can describe the signal graph once and
choose execution placement later. Feedback and pull requests are very welcome!

## How PImm compares to alteratives:

**ROS 2 (Python).** ROS 2 behaves like a robot operating system: it layers
distributed publish/subscribe, service discovery, QoS controls, and IDL tooling on
top of DDS. The trade-off is more moving parts and configuration. Pimm keeps the
graph in your Python code: you describe control systems, call `world.connect`, and
let the runtime decide whether a link is a queue or a subprocess pipe. That keeps
the experience developer-friendly while still being extensible enough to drive
production hardware (see [`positronic/drivers/`](../positronic/drivers/)).

**dora-rs.** [Dora](https://dora-rs.ai/) organizes dataflow graphs through declarative
manifests. An external agent launches executors—potentially written in other
languages—to route events. Pimm takes the opposite approach: you wire everything
imperatively inside Python, the world wires transports on the fly, and there is no
separate control plane to manage. It suits teams who prefer to keep orchestration
alongside the code they ship.

**Gym environments.** OpenAI Gym / Gymnasium focus on simulator loops (`reset`,
`step`) for reinforcement learning. They stop at the environment boundary: no
guidance for wiring actual cameras, controllers, or dataset writers. Pimm acts as
the runtime that lets those learned policies coexist with real sensors, robot
drivers, and GUIs in one control loop.
