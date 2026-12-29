"""Sequential composition of processors and codecs."""

from typing import Any

from positronic_model_server.spec import SEQ

from positronic import telemetry
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.policy import keys as policy_keys
from positronic.policy.base import InputT, OutputT, Processor, ProcessorGenerator, ProcessorRun, ReturnT, Runtime
from positronic.policy.codecs import Codec
from positronic.policy.needs import joined_needs_entry
from positronic.utils import flatten_dict


class Sequential(Processor[InputT, OutputT, ReturnT]):
    """Nest processors and codecs, with the first outermost.

    Priming ``Sequential(A(...), B(...)).run(runtime, infer)`` passes ``infer`` to B's generator and B's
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

    @telemetry.instrument(profile=telemetry.Level.STEP)
    def run(self, runtime: Runtime, *dependencies: Any) -> ProcessorGenerator[InputT, OutputT, ReturnT]:
        runs: list[ProcessorRun[Any, Any, Any]] = []
        try:
            for index in reversed(range(len(self._components))):
                component = self._components[index]
                if isinstance(component, Processor):
                    generator = component.run(runtime, *dependencies)
                    if index == 0:
                        return (yield from generator)
                    inner = ProcessorRun(generator)
                else:
                    inner = component.wrap(*dependencies)
                if isinstance(inner, ProcessorRun):
                    runs.append(inner)
                dependencies = (inner,)
            call = dependencies[0]
            if isinstance(call, ProcessorRun):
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
        """Require matching licenses and one frame conversion per pose. Later components override other
        keys. ``EE_FRAMES`` stays one entry keyed by pose signal, and ``NEEDS`` joins the needs of the components."""
        metas = [
            dict(component.meta() if isinstance(component, Processor) else component.meta)
            for component in self._components
        ]
        licenses = [m[policy_keys.LICENSE] for m in metas if policy_keys.LICENSE in m]
        if any(not isinstance(value, str) or value != licenses[0] for value in licenses):
            raise ValueError('Sequence components must agree on one license string')
        needs = joined_needs_entry(*metas)
        meta: dict[str, Any] = {}
        frames: dict[str, Any] = {}
        for values in metas:
            declared = values.pop(roboarm_keys.EE_FRAMES, {})
            if both := frames.keys() & declared.keys():
                raise ValueError(f'Only one component in a sequence may convert the frame of {sorted(both)}')
            frames.update(declared)
            values.pop(policy_keys.NEEDS, None)
            meta.update(flatten_dict(values))
        if frames:
            meta[roboarm_keys.EE_FRAMES] = frames
        return meta | needs

    @property
    def _encode_depends_on_previous(self) -> bool:
        return any(isinstance(c, Codec) and c._encode_depends_on_previous for c in self._components)

    def to_spec(self) -> dict[str, Any]:
        return {SEQ: [component.to_spec() for component in self._components]}
