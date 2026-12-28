"""Reusable processors, their episode generators, and the runtime that serves them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from concurrent.futures import Executor as WorkerExecutor
from contextlib import closing, contextmanager
from typing import Any, ClassVar, Generic, ParamSpec, Self, cast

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


SignatureRun = Generator[Signature | Step | None, Obs, PolicyEnd]


@contextmanager
def prepare(run: SignatureRun) -> Iterator[tuple[Signature | None, Generator[Step, Obs, PolicyEnd]]]:
    """Read the first yield, return it with the same generator, and close the generator on exit.

    A bare yield leaves inputs unspecified: the parent decides what to supply. ``Signature()`` declares no inputs.
    After the first yield the child must yield only steps. Finish work using the run before leaving the context.
    """
    with closing(run):
        try:
            signature = next(run)
        except StopIteration as end:
            raise TypeError(f'A run returned {end.value!r} before its first yield') from None
        if signature is not None and not isinstance(signature, Signature):
            raise TypeError('Expected a Signature or None before the first observation')

        # Generator has one yield type for both phases. Only the first yield can be a signature.
        yield signature, cast(Generator[Step, Obs, PolicyEnd], run)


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
    episode state in its locals. The caller advances it to its first yield with ``next(run)``.
    After that, ``send(input)`` returns one output. Dependencies are supplied live and already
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
