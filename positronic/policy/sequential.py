"""Sequential composition of processors and codecs."""

from contextlib import closing
from typing import Any, cast

from positronic_model_server.spec import SEQ

from positronic import telemetry
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.policy import keys as policy_keys
from positronic.policy.base import (
    Capabilities,
    InputT,
    OutputT,
    Processor,
    ProcessorGenerator,
    ProcessorRun,
    ReturnT,
    Runtime,
    prepare,
)
from positronic.policy.codecs import Codec
from positronic.policy.needs import joined_needs_entry
from positronic.utils import flatten_dict


class Sequential(Processor[InputT, OutputT, ReturnT]):
    """Nest processors and codecs, with the first outermost.

    Each parent starts the remaining sequence with the capabilities it offers. Only codecs around
    an ordinary function wrap it directly, keeping the conversion on the thread that calls it.
    Nested sequences are flattened so grouping does not change the dependencies of a component.
    """

    def __init__(
        self, first: Processor[InputT, OutputT, ReturnT] | Codec, /, *rest: Processor[Any, Any, Any] | Codec
    ) -> None:
        self._components = tuple(
            inner
            for component in (first, *rest)
            for inner in (
                component._components
                if type(component) is Sequential and component._dependencies is None
                else (component,)
            )
        )

        self._dependencies: tuple[Any, ...] | None = None

    def run(
        self, runtime: Runtime, capabilities: Capabilities, *dependencies: Any
    ) -> ProcessorGenerator[InputT, OutputT, ReturnT]:
        # A bound suffix belongs to the same sequence, not a second telemetry span.
        if self._dependencies is not None:
            return self._run(runtime, capabilities, *self._dependencies, *dependencies)
        start = telemetry.traced(telemetry.component_name(self), telemetry.Level.STEP)(self._run)
        return start(runtime, capabilities, *dependencies)

    def _run(
        self, runtime: Runtime, capabilities: Capabilities, *dependencies: Any
    ) -> ProcessorGenerator[InputT, OutputT, ReturnT]:
        components = self._components
        if len(dependencies) == 1 and callable(dependencies[0]):
            while components and isinstance(components[-1], Codec):
                dependencies = (components[-1].wrap(dependencies[0]),)
                components = components[:-1]
            if not components:
                (call,) = dependencies
                value = yield
                while True:
                    try:
                        result = call(value)
                    except StopIteration as end:
                        return end.value
                    value = yield result

        first, *rest = components
        if rest:
            child = Sequential(*rest)
            child._dependencies = dependencies
            dependencies = (child,)
        if isinstance(first, Processor):
            return (yield from first.run(runtime, capabilities, *dependencies))

        (child,) = dependencies
        offered = first.capabilities(capabilities)
        with prepare(child.run(runtime, offered)) as inner, closing(first.wrap(inner)) as outer:
            # A leading codec fixes the sequence input to Obs, but narrowing first does not narrow InputT.
            run = cast(ProcessorRun[InputT, OutputT, ReturnT], outer)
            obs = yield run.signature
            result, _ = yield from run.delegate(obs)
            return result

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
