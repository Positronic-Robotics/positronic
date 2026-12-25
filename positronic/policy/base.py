"""Reusable processors, their episode generators, and the runtime that serves them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Mapping
from concurrent.futures import Executor as WorkerExecutor
from functools import partial
from typing import Any, ClassVar, Generic, ParamSpec, Self

from attr import dataclass, field
from eval_vocabulary.episode import PolicyEnd
from typing_extensions import TypeAliasType, TypeVar

from positronic import telemetry


class NotAnswered(RuntimeError):
    """The call has not answered yet. A read of an ``Answer`` raises this rather than waiting."""


T = TypeVar('T')
U = TypeVar('U')


@dataclass(frozen=True)
class Sample(Generic[T]):
    """A signal value and its emission and first receipt on the episode clock, where known."""

    value: T
    emitted_ns: int | None
    received_ns: int | None

    def map(self, transform: Callable[[T], U]) -> Sample[U]:
        """Change the representation of this measurement without changing its timestamps."""
        return Sample(transform(self.value), self.emitted_ns, self.received_ns)


class Answer(ABC, Generic[T]):
    """The caller's handle on one call.

    pimm has an ``Answer`` of the same shape. The two are not interchangeable.
    """

    @abstractmethod
    def done(self) -> bool: ...

    @property
    @abstractmethod
    def elapsed_sec(self) -> float:
        """Submission to completion, including queueing; zero in uncharged simulation."""

    @property
    @abstractmethod
    def execution_sec(self) -> float:
        """Callable start to completion, excluding runtime queueing; zero in uncharged simulation."""

    @abstractmethod
    def result(self) -> T:
        """What the function returned. Raises what the function raised, or ``NotAnswered`` before it answers."""

    def cancel(self):
        """Cancel the call if anything can be cancelled."""
        pass


Obs = Mapping[str, Any]
Commands = Mapping[str, Any]


@dataclass
class Step:
    """Commands for the outer processor, auxiliary outputs, and the next requested call time.

    Any submitted call becoming ready may resume the policy sooner, including at the same clock time.
    """

    # TODO: Allow selecting which answers can wake the policy early, alongside its time deadline.
    commands: Commands
    resume_at_ns: int
    outputs: Mapping[str, Any] = field(factory=dict)


P = ParamSpec('P')
InputT = TypeVar('InputT')
OutputT = TypeVar('OutputT')
ReturnT = TypeVar('ReturnT', default=Any)

ProcessorRun = TypeAliasType(
    'ProcessorRun', Generator[OutputT | None, InputT, ReturnT], type_params=(InputT, OutputT, ReturnT)
)


class QueueFull(RuntimeError):
    """The runtime cannot accept another call until queue capacity becomes available."""


class Runtime(ABC):
    """What the framework offers one episode. Every episode gets its own.

    At episode shutdown, drain submitted work before closing live generators whose resources it may use.
    """

    @abstractmethod
    def set_metadata(self, name: str, value: Any) -> None:
        """Write a deep copy of an episode value on the control thread, replacing any value at this name."""

    @abstractmethod
    def record(self, name: str, value: Any) -> None:
        """Append ``value`` to the episode's series ``name``, stamped now. The call returns at once and raises nothing
        for the value: the episode drops and counts a value that it cannot keep.

        Any thread may call it, also a submitted function. A value is a number that fits 64 bits, a bool, a str,
        bytes, a numeric array of one dimension and one length per series, or a flat mapping of at most 64 of those,
        which appends to the series ``<name>.<key>`` of each key.
        """

    @property
    @abstractmethod
    def observed_ns(self) -> int | None:
        """The capture time of the observation that the next submitted call uses, on this runtime's clock.

        ``None`` when unknown. A processor that passes on an older observation sets the capture time of that one.
        """

    @observed_ns.setter
    @abstractmethod
    def observed_ns(self, value: int | None) -> None: ...

    @staticmethod
    def _timed_run(run: ProcessorRun[InputT, OutputT, ReturnT], name: str) -> ProcessorRun[InputT, OutputT, ReturnT]:
        """Time each resumption, leaving no span active while the generator is suspended."""
        result = None
        try:
            while True:
                try:
                    value = yield result
                except GeneratorExit:
                    raise
                except BaseException as exc:
                    resume = partial(run.throw, exc)
                else:
                    resume = partial(run.send, value)
                with telemetry.span(name, telemetry.Level.STEP):
                    try:
                        result = resume()
                    except StopIteration as end:
                        return end.value
        finally:
            run.close()

    def start(
        self, processor: Processor[InputT, OutputT, ReturnT], /, *args: Any, **kwargs: Any
    ) -> ProcessorRun[InputT, OutputT, ReturnT]:
        """Create and prime an episode generator. The caller owns its closure.

        Bind telemetry before starting processors; timing wrappers are selected at startup.
        """
        run = processor.run(self, *args, **kwargs)
        initial = next(run)
        if initial is not None:
            run.close()
            raise AssertionError('a processor must yield None before receiving its first input')
        if not telemetry.enabled(telemetry.Level.STEP):
            return run
        timed = self._timed_run(run, telemetry.component_name(processor))
        next(timed)
        return timed

    @abstractmethod
    def submit(self, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Answer[T]:
        """Submit without waiting; raise ``QueueFull`` if the runtime's admission capacity is exhausted."""

    @abstractmethod
    def _submit_on(
        self, workers: WorkerExecutor, limit: int, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Answer[T]:
        """Track a call on an execution owner's workers, sharing episode timing and completion delivery."""

    @abstractmethod
    def has_ready_answers(self) -> bool:
        """Whether any non-cancelled call is ready and its result has not been read."""


class Processor(ABC, Generic[InputT, OutputT, ReturnT]):
    """A reusable computation definition with typed inputs and outputs.

    Constructors hold configuration. Each ``run`` creates one episode's generator, keeping mutable
    episode state in its locals. ``Runtime.start`` advances it to its first yield, which must be
    ``None``, after which ``send(input)`` returns one output. Dependencies are supplied live and already
    primed when they are generators. Whoever starts a generator owns its closure. A run ends when it returns. A policy
    run returns a ``PolicyEnd``, and a run around another run returns what that run returned.
    """

    # A receiver resolves this name through its registry of installed processor classes.
    WIRE_NAME: ClassVar[str]
    WIRE_VERSION: ClassVar[int] = 1

    @abstractmethod
    def run(self, runtime: Runtime, *args: Any, **kwargs: Any) -> ProcessorRun[InputT, OutputT, ReturnT]: ...

    def meta(self) -> dict[str, Any]:
        """Model and configuration metadata shared across episodes.

        The harness reads two entries. ``needs`` states what the policy needs from a run, as
        ``positronic/policy/docs/needs.md`` says. ``ee_frames``, nested and keyed by pose signal, states the frame of
        each pose signal the policy reads. A run that learns its frames or its needs only as it starts, such as a remote
        run, writes that entry with ``runtime.set_metadata`` once, before its first yield. Only one run on a runtime
        may write ``needs``: a second write replaces the first. ``positronic/drivers/roboarm/README.md`` says what the
        harness does with the frames, and with a policy that states none.
        """
        return {}

    def to_spec(self) -> dict[str, Any]:
        """A versioned component declaration with plain-data arguments."""
        raise NotImplementedError(f'{type(self).__name__} has no wire spec')

    @classmethod
    def from_spec_args(cls, **args: Any) -> Self:
        """Build a component from its wire-spec arguments."""
        return cls(**args)


Policy = Processor[Obs, Step, PolicyEnd]
PolicyRun = ProcessorRun[Obs, Step, PolicyEnd]
