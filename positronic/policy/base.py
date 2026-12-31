"""Reusable processors, their episode generators, and the runtime that serves them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from concurrent.futures import Executor as WorkerExecutor
from contextlib import closing, contextmanager
from types import MappingProxyType
from typing import Any, ClassVar, Final, Generic, ParamSpec, Self, cast, overload

from attr import dataclass, field
from eval_vocabulary.episode import PolicyEnd
from typing_extensions import TypeAliasType, TypeVar

from positronic.drivers.roboarm.models import EEFrame
from positronic.utils import merge_compatible
from positronic.utils.lazy import OverlayMapping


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
    """The interface a run asks of its parent: which inputs it may read and which outputs the parent must accept.

    The run reads only required and optional observations. ``ee_frames`` states the frame of
    each pose it reads or commands. Stating a frame does not request the observation.
    """

    required: frozenset[str] = field(default=frozenset(), converter=frozenset)
    optional: frozenset[str] = field(default=frozenset(), converter=frozenset)

    # TODO(#638): Describe frames with the signals that carry poses.
    ee_frames: Mapping[str, EEFrame] = field(factory=dict, hash=False)

    def __attrs_post_init__(self) -> None:
        object.__setattr__(self, 'ee_frames', MappingProxyType(dict(self.ee_frames)))
        if not self.optional.isdisjoint(self.required):
            object.__setattr__(self, 'optional', self.optional - self.required)

    @staticmethod
    @overload
    def merge(parent: Capabilities, first: Signature, /, *others: Signature | None) -> Signature: ...

    @staticmethod
    @overload
    def merge(parent: Capabilities, *signatures: Signature | None) -> Signature | None: ...

    @staticmethod
    def merge(parent: Capabilities, *signatures: Signature | None) -> Signature | None:
        """Combine the requirements of runs that share an observation.

        An input is required if any run requires it. With a mix of declared and unspecified
        inputs, the remaining fields the parent offers are optional. If no run declares
        its inputs, return ``None``. Shared poses must agree on their frame.

        >>> from positronic import keys
        >>> parent = Capabilities(frozenset({keys.GRIP, keys.TASK}))
        >>> grip = Signature(required=(keys.GRIP,))
        >>> Signature.merge(parent, grip, Signature()) == grip
        True
        >>> Signature.merge(parent, grip, None) == Signature(required=(keys.GRIP,), optional=(keys.TASK,))
        True
        """
        declared = [s for s in signatures if s is not None]
        if not declared:
            return None
        required = {name for s in declared for name in s.required}
        optional = parent.observations if None in signatures else {name for s in declared for name in s.optional}
        frames: dict[str, EEFrame] = {}
        for signature in declared:
            frames = merge_compatible(frames, signature.ee_frames)
        return Signature(required, optional, frames)

    @staticmethod
    @overload
    def remap(signature: Signature, sources: Mapping[str, str | None]) -> Signature: ...

    @staticmethod
    @overload
    def remap(signature: None, sources: Mapping[str, str | None]) -> None: ...

    @staticmethod
    def remap(signature: Signature | None, sources: Mapping[str, str | None]) -> Signature | None:
        """Map the inputs a child asks for to the inputs its parent must request.

        ``sources`` maps each child input to its upstream name. Use ``None`` for an input the
        parent generates itself. Omit a name to pass it through unchanged.

        >>> from positronic import keys
        >>> from positronic.policy.keys import SAMPLE_INDEX
        >>> child = Signature(required=('position', SAMPLE_INDEX), optional=(keys.GRIP,))
        >>> upstream = Signature.remap(child, {'position': keys.JOINTS, SAMPLE_INDEX: None})
        >>> upstream == Signature(required=(keys.JOINTS,), optional=(keys.GRIP,))
        True
        """
        if signature is None or not sources:
            return signature

        def upstream_names(names: frozenset[str]) -> set[str]:
            return {source for name in names if (source := sources.get(name, name)) is not None}

        frames: dict[str, EEFrame] = {}
        for name, frame in signature.ee_frames.items():
            if (source := sources.get(name, name)) is not None:
                frames = merge_compatible(frames, {source: frame})
        return Signature(upstream_names(signature.required), upstream_names(signature.optional), frames)

    def resolve(self, offered: Iterable[str]) -> frozenset[str]:
        """Select names without reading any values. Refuse a missing required input before driving the child."""
        available = frozenset(offered)
        if missing := self.required - available:
            raise UnmetNeeds(
                '\n'.join([
                    'This run does not give what the policy needs.',
                    *(f'  observation {key}: the run gives no {key}' for key in sorted(missing)),
                    f'The run gives the observations: {", ".join(sorted(available)) or "none"}',
                ])
            )
        return self.required | (self.optional & available)


def select(obs: Obs, signature: Signature | None) -> Obs:
    """Select the observations named by the signature. Without a signature, return ``obs`` unchanged.

    Raise ``UnmetNeeds`` if a required observation is missing. Include optional observations when present.

    >>> from positronic import keys
    >>> obs = {keys.GRIP: 0.4, keys.TASK: 'pick up the cup'}
    >>> select(obs, None) is obs
    True
    >>> dict(select(obs, Signature()))
    {}
    >>> dict(select(obs, Signature(required=(keys.GRIP,))))
    {'grip': 0.4}
    """
    if signature is None:
        return obs
    offered = frozenset(obs)
    withheld = offered - signature.resolve(offered)
    return OverlayMapping(obs, remove=withheld) if withheld else obs


@dataclass(frozen=True)
class Wake:
    """A request for the next resumption, not a restriction on when a parent can send."""

    at_ns: int | None = None
    answers: frozenset[Answer[Any]] = frozenset()

    def __or__(self, other: Wake) -> Wake:
        """Request whichever happens first."""
        at_ns = min((t for t in (self.at_ns, other.at_ns) if t is not None), default=None)
        return Wake(at_ns, self.answers | other.answers)

    def ready(self, now_ns: int) -> bool:
        """Whether the request is satisfied in the current resumption's snapshot."""
        return (self.at_ns is not None and now_ns >= self.at_ns) or any(answer.done() for answer in self.answers)


def At(time_ns: int) -> Wake:
    """Request a resumption at an absolute time on the episode clock."""
    return Wake(at_ns=time_ns)


def OnAnswer(answer: Answer[Any]) -> Wake:
    """Request a resumption when this answer is available."""
    return Wake(answers=frozenset({answer}))


@dataclass
class Step:
    """Commands for the parent, a request to resume, and auxiliary outputs."""

    commands: Commands
    wake: Wake
    outputs: Mapping[str, Any] = field(factory=dict)


def wait_for(answer: Answer[T], obs: Obs) -> Generator[Step, Obs, tuple[T, Obs]]:
    """Yield empty command mappings until the answer is visible. Return its result and the current observation."""
    while not answer.done():
        obs = yield Step({}, OnAnswer(answer))
    return answer.result(), obs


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
    def submit(self, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Answer[T]:
        """Submit without waiting; raise ``QueueFull`` if the runtime's admission capacity is exhausted."""

    @abstractmethod
    def _submit_on(
        self, workers: WorkerExecutor, limit: int, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Answer[T]:
        """Track a call on an execution owner's workers, sharing episode timing and completion delivery."""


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
        """Settings published with a deployment, available before any run starts.

        Declare run requirements in the first yield and report episode facts with telemetry.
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
