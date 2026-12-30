"""Reusable processors, their episode generators, and the runtime that serves them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from concurrent.futures import Executor as WorkerExecutor
from contextlib import closing, contextmanager
from typing import Any, ClassVar, Final, Generic, ParamSpec, Self, cast

from attr import dataclass, field
from eval_vocabulary.episode import PolicyEnd
from typing_extensions import TypeAliasType, TypeVar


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


class UnmetNeeds(RuntimeError):
    """The caller cannot supply the observations a run requires."""


@dataclass(frozen=True)
class Capabilities:
    """The interface a parent offers its child: which observations it can supply and which commands it can accept.

    Only observation names are represented today. An observation can be absent on any given tick.
    """

    observations: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Signature:
    """The interface of one run, expressed in the child's own observation names."""

    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()

    def resolve(self, offered: Iterable[str]) -> frozenset[str]:
        """Select names without reading any values. Refuse a missing required input before driving the child."""
        available = frozenset(offered)
        if missing := sorted(set(self.required) - available):
            raise UnmetNeeds(f'Missing required observations: {missing}')
        return available.intersection(self.required + self.optional)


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

ProcessorGenerator = TypeAliasType(
    'ProcessorGenerator', Generator[Signature | OutputT | None, InputT, ReturnT], type_params=(InputT, OutputT, ReturnT)
)


_Output = TypeVar('_Output', covariant=True)
_Result = TypeVar('_Result', covariant=True, default=Any)


class ProcessorRun(Generic[InputT, _Output, _Result]):
    """A processor primed to receive inputs. The caller owns its closure; use ``prepare`` for a scoped run."""

    def __init__(self, generator: ProcessorGenerator[InputT, _Output, _Result]):
        try:
            signature = next(generator)
        except StopIteration as end:
            raise TypeError(f'A run returned {end.value!r} before its first yield') from None
        if signature is not None and not isinstance(signature, Signature):
            generator.close()
            raise TypeError('Expected a Signature or None before the first observation')

        self.signature: Final[Signature | None] = signature
        # Only the first yield can declare a signature. Keep the generator's own methods and termination semantics.
        run = cast(Generator[_Output, InputT, _Result], generator)
        self.send: Final = run.send
        self.throw: Final = run.throw
        self.close: Final = run.close

    def delegate(self, value: InputT, /) -> Generator[_Output, InputT, tuple[_Result, InputT]]:
        """Send the current input and forward outputs until the child returns its result.

        ``result, value = yield from run.delegate(value)`` resumes the parent with the last input
        sent to the child, even if it finished on the first input. No extra input is requested.
        """
        try:
            output = self.send(value)
            while True:
                try:
                    value = yield output
                except GeneratorExit:
                    self.close()
                    raise
                except BaseException as error:
                    output = self.throw(error)
                else:
                    output = self.send(value)
        except StopIteration as end:
            return end.value, value


@contextmanager
def prepare(
    generator: ProcessorGenerator[InputT, OutputT, ReturnT],
) -> Iterator[ProcessorRun[InputT, OutputT, ReturnT]]:
    """Read the first yield on entry and close the generator on exit.

    A bare yield leaves inputs unspecified: the parent decides what to supply. ``Signature()`` declares no inputs.
    Finish work using the run before leaving the context. To delegate unchanged, ``yield from`` the generator instead.
    """
    with closing(ProcessorRun(generator)) as run:
        yield run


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
    episode state in its locals. Delegate with ``yield from`` or enter ``prepare`` to get a run with
    a signature and send it inputs. Dependencies are ordinary callables or processors the parent starts
    with its own offer. A policy returns a ``PolicyEnd``; a parent that delegates returns the child's result.
    """

    # A receiver resolves this name through its registry of installed processor classes.
    WIRE_NAME: ClassVar[str]
    WIRE_VERSION: ClassVar[int] = 1

    @abstractmethod
    def run(
        self, runtime: Runtime, capabilities: Capabilities, *args: Any, **kwargs: Any
    ) -> ProcessorGenerator[InputT, OutputT, ReturnT]: ...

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
PolicyGenerator = ProcessorGenerator[Obs, Step, PolicyEnd]
PolicyRun = ProcessorRun[Obs, Step, PolicyEnd]
