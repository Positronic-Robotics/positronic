"""Reusable processors, their episode generators, and the runtime that serves them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterable, Mapping
from concurrent.futures import Executor as WorkerExecutor
from enum import Enum
from functools import partial
from typing import Any, ClassVar, Generic, ParamSpec, Self

from attr import dataclass, field
from eval_vocabulary.episode import PolicyEnd
from typing_extensions import TypeAliasType, TypeVar

from positronic import telemetry


class NotAnswered(RuntimeError):
    """The call has not answered yet. A read of an ``Answer`` raises this rather than waiting."""


T = TypeVar('T')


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
    A step with an ``end`` emits its commands and outputs and ends the run on this tick.
    """

    # TODO: Allow selecting which answers can wake the policy early, alongside its time deadline.
    commands: Commands
    resume_at_ns: int
    outputs: Mapping[str, Any] = field(factory=dict)
    end: PolicyEnd | None = None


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

    @property
    @abstractmethod
    def time_ns(self) -> int:
        """The current time in nanoseconds."""
        pass

    @property
    @abstractmethod
    def tick(self) -> int:
        """The current tick number."""
        pass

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


class FieldUse(Enum):
    """What a component does with the value of one observation field on its way inward."""

    # The value reaches the inner side unchanged, at the same field, and nothing else there depends on it.
    FORWARDED = 'forwarded'
    # Nothing on the inner side depends on the value.
    DROPPED = 'dropped'
    # The component reads or changes the value, or makes no promise about it.
    OTHER = 'other'

    @staticmethod
    def chained(uses: Iterable[FieldUse]) -> FieldUse:
        """The use of components that each pass their output to the next, outermost first."""
        for use in uses:
            if use is not FieldUse.FORWARDED:
                return use
        return FieldUse.FORWARDED

    @staticmethod
    def merged(uses: Iterable[FieldUse]) -> FieldUse:
        """The use of components that each read the same input, with their outputs merged."""
        found = set(uses)
        if FieldUse.OTHER in found:
            return FieldUse.OTHER
        return FieldUse.FORWARDED if FieldUse.FORWARDED in found else FieldUse.DROPPED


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

        The harness reads one entry: ``ee_frames``, nested and keyed by pose signal, states the frame of each pose
        signal the policy reads. A run that learns its frames only as it starts, such as a remote run, writes the
        same entry with ``runtime.set_metadata`` before its first yield. ``positronic/drivers/roboarm/README.md`` says
        what the harness does with the entry, and with a policy that states none.
        """
        return {}

    @property
    def ordered(self) -> bool:
        """Each call of a run depends on the call before it, so the calls run one at a time."""
        return False

    @property
    def real_time(self) -> bool:
        """The run answers on the wall clock, as a person at a teleop device does."""
        return False

    def field_use(self, field: str) -> FieldUse:
        """What the run does with the value at ``field`` of each input before it sends the input inward."""
        return FieldUse.OTHER

    def to_spec(self) -> dict[str, Any]:
        """A versioned component declaration with plain-data arguments."""
        raise NotImplementedError(f'{type(self).__name__} has no wire spec')

    @classmethod
    def from_spec_args(cls, **args: Any) -> Self:
        """Build a component from its wire-spec arguments."""
        return cls(**args)


Policy = Processor[Obs, Step, PolicyEnd]
PolicyRun = ProcessorRun[Obs, Step, PolicyEnd]
