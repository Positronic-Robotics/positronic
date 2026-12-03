"""Sequential composition of processors and codecs."""

from collections.abc import Generator
from typing import Any

from positronic_model_server.spec import SEQ

from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.policy import keys as policy_keys
from positronic.policy.base import InputT, OutputT, Processor, ProcessorRun, ReturnT, Runtime
from positronic.policy.codecs import Codec
from positronic.utils import flatten_dict


class Sequential(Processor[InputT, OutputT, ReturnT]):
    """Nest processors and codecs, with the first outermost.

    ``runtime.start(Sequential(A(...), B(...)), infer)`` passes ``infer`` to B's generator and B's
    generator to A. Each processor controls when and how often it sends inputs to its inner run.
    Codecs encode inputs and decode outputs at their position in the sequence. A codec around a
    generator preserves step timing; a codec around a callable runs wherever that callable runs.
    Nested sequences are flattened, so grouping does not change the dependencies passed to components.
    This sequence owns the generators it creates; external dependencies remain owned by their caller.
    """

    def __init__(
        self, first: Processor[InputT, OutputT, ReturnT] | Codec, /, *rest: Processor[Any, Any, Any] | Codec
    ) -> None:
        self._components = tuple(
            inner
            for component in (first, *rest)
            for inner in (component._components if type(component) is Sequential else (component,))
        )

    def run(self, runtime: Runtime, *dependencies: Any) -> ProcessorRun[InputT, OutputT, ReturnT]:
        runs: list[ProcessorRun[Any, Any, Any]] = []
        try:
            for component in reversed(self._components):
                if isinstance(component, Processor):
                    inner = runtime.start(component, *dependencies)
                else:
                    inner = component.wrap(*dependencies)
                if isinstance(inner, Generator):
                    runs.append(inner)
                dependencies = (inner,)
            call = dependencies[0]
            if isinstance(call, Generator):
                call = call.send
            value = yield
            while True:
                try:
                    result = call(value)
                except StopIteration as end:
                    return end.value
                value = yield result
        finally:
            for inner in reversed(runs):
                inner.close()

    def meta(self) -> dict[str, Any]:
        """Combine metadata, allowing one frame conversion per pose signal and one statement of needs; later
        components override other shared keys. ``EE_FRAMES`` stays one entry keyed by pose signal, and ``NEEDS`` stays
        whole."""
        meta: dict[str, Any] = {}
        frames: dict[str, Any] = {}
        for component in self._components:
            values = dict(component.meta() if isinstance(component, Processor) else component.meta)
            declared = values.pop(roboarm_keys.EE_FRAMES, {})
            if both := frames.keys() & declared.keys():
                raise ValueError(f'Only one component in a sequence may convert the frame of {sorted(both)}')
            frames.update(declared)
            if policy_keys.NEEDS in values:
                if policy_keys.NEEDS in meta:
                    raise ValueError(f'Only one component in a sequence may state {policy_keys.NEEDS}')
                meta[policy_keys.NEEDS] = values.pop(policy_keys.NEEDS)
            meta.update(flatten_dict(values))
        if frames:
            meta[roboarm_keys.EE_FRAMES] = frames
        return meta

    @property
    def ordered(self) -> bool:
        return any(component.ordered for component in self._components)

    @property
    def real_time(self) -> bool:
        return any(isinstance(component, Processor) and component.real_time for component in self._components)

    def to_spec(self) -> dict[str, Any]:
        return {SEQ: [component.to_spec() for component in self._components]}
