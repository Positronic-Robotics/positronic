import collections.abc as cabc
from typing import Any, Self, final

import numpy as np
from positronic_model_server import tree
from positronic_model_server.spec import PAR, SEQ

from positronic import telemetry, telemetry_keys
from positronic.dataset.transforms.episode import Derive, EpisodeTransform
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.policy import keys as policy_keys
from positronic.policy.base import (
    Capabilities,
    Obs,
    Processor,
    ProcessorGenerator,
    Runtime,
    Signature,
    Step,
    prepare,
    select,
)
from positronic.policy.needs import joined_needs_entry
from positronic.utils import merge_compatible, merge_dicts


class PolicyCommandError(ValueError):
    """The client cannot use what a policy declared or returned. The error that refused it is the cause."""


class Codec(Processor[Obs, Any]):
    """Base class for observation/action codecs.

    Subclasses override ``encode`` (observation encoding) and/or ``_decode_single``
    (action decoding). The ``training_encoder`` property
    returns an ``EpisodeTransform`` used by the training pipeline to derive dataset columns.
    """

    def capabilities(self, parent: Capabilities) -> Capabilities:
        """Describe the names encode can produce. The default encoder produces no fields."""
        return Capabilities()

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        """Given what the parent offers and the child asks for, which inputs does this encoder need?"""
        return None

    def encode(self, data: Obs) -> Obs:
        """Treat the input as read-only. The result may share fields with it or compute them on access."""
        return {}

    def decode(self, data: Any) -> Any:
        """Pass through absent predictions and decode lists one command at a time. Override for other replies."""
        if data is None:
            return None
        if isinstance(data, list):
            return [self.decode(d) for d in data]
        return self._decode_single(data)

    def _decode_single(self, data: dict) -> dict:
        return {}

    @property
    def training_encoder(self) -> EpisodeTransform:
        # TODO: Remove this interface and its composition after all model recipes build training independently.
        return Derive()

    @property
    def _encode_depends_on_previous(self) -> bool:
        """Each encode reads the state that the previous encode left, so calls through this codec run one at a time."""
        return False

    def _decode_result(self, result: Any) -> Any:
        try:
            if isinstance(result, Step):
                return Step(self.decode(dict(result.commands)), result.resume_at_ns, outputs=result.outputs)
            return self.decode(result)
        except PolicyCommandError:
            raise
        except Exception as e:
            raise PolicyCommandError(f'{type(self).__name__} cannot decode the policy command: {e!r}') from e

    def wrap(
        self, function: cabc.Callable[[Obs], Any], *, level: telemetry.Level = telemetry.Level.CALL
    ) -> cabc.Callable[[Obs], Any]:
        """Encode and decode synchronously wherever the caller executes the function."""
        encode = telemetry.traced(
            telemetry_keys.SPAN_POLICY_ENCODE, level, **{telemetry_keys.ATTR_CODEC: type(self).__name__}
        )(self.encode)

        @telemetry.traced(telemetry.component_name(self), level)
        def call(obs: Obs) -> Any:
            encoded = encode(obs)
            result = function(encoded)
            return self._decode_result(result)

        return call

    @telemetry.instrument(profile=telemetry.Level.STEP)
    def run(
        self, runtime: Runtime, capabilities: Capabilities, child: Processor[Obs, Any]
    ) -> ProcessorGenerator[Obs, Any]:
        """Prepare the child with encoded names. Preserve step timing and outputs when decoding."""
        encode = telemetry.traced(
            telemetry_keys.SPAN_POLICY_ENCODE, telemetry.Level.STEP, **{telemetry_keys.ATTR_CODEC: type(self).__name__}
        )(self.encode)
        offered = self.capabilities(capabilities)
        with prepare(child.run(runtime, offered)) as inner:
            if inner.signature is not None:
                inner.signature.resolve(offered.observations)
            obs = yield self.signature(capabilities, inner.signature)
            while True:
                encoded = select(encode(obs), inner.signature)
                try:
                    result = inner.send(encoded)
                except StopIteration as end:
                    return end.value
                obs = yield self._decode_result(result)

    @final
    def __or__(self, other) -> Any:
        if isinstance(other, Codec):
            return _ComposedCodec(self, other)
        return NotImplemented

    @final
    def __and__(self, other):
        if isinstance(other, Codec):
            return _ParallelCodec(self, other)
        return NotImplemented


class CommandsPathCodec(Codec):
    """A codec that also encodes each command of the sequence at ``commands_path``: the reverse of its decode.

    Encoding contributes only the path's top-level field, preserving sibling values inside that field. With no path or
    an absent top-level field, encoding contributes nothing. Missing nested fields raise. Decoding always produces
    commands.
    """

    def __init__(self, commands_path: tuple[str | int, ...] | None):
        if commands_path is not None and (
            not isinstance(commands_path, tuple)
            or not commands_path
            or not isinstance(commands_path[0], str)
            or any(type(part) not in (str, int) for part in commands_path)
        ):
            raise ValueError('commands_path must be a non-empty tuple of keys and indices starting with a field name')
        self._commands_path = commands_path

    def _encode_command(self, values: cabc.Mapping[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def capabilities(self, parent: Capabilities) -> Capabilities:
        if self._commands_path is None:
            return Capabilities()

        name = self._commands_path[0]
        if name not in parent.observations:
            return Capabilities()

        return Capabilities(frozenset({name}))

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        child = child or Signature()
        return Signature(child.required, optional=self.capabilities(parent).observations, ee_frames=child.ee_frames)

    def encode(self, data: Obs) -> Obs:
        if self._commands_path is None or self._commands_path[0] not in data:
            return {}
        name, rest = self._commands_path[0], self._commands_path[1:]
        assert isinstance(name, str)  # Validated in the constructor.
        return {name: tree.update_at(data[name], rest, lambda commands: [self._encode_command(c) for c in commands])}

    def _commands_path_args(self) -> dict[str, Any]:
        return {} if self._commands_path is None else {'commands_path': list(self._commands_path)}

    @classmethod
    def from_spec_args(cls, **args: Any) -> Self:
        if isinstance(args.get('commands_path'), list):
            args['commands_path'] = tuple(args['commands_path'])
        return cls(**args)


def _meta_conflicts(left: dict, right: dict, prefix: str = '') -> list[str]:
    """``key: left != right`` for every leaf the two metas declare differently. Nested dicts merge per key,
    so only leaves can conflict."""
    found = []
    for key in left.keys() & right.keys():
        a, b = left[key], right[key]
        if isinstance(a, dict) and isinstance(b, dict):
            found += _meta_conflicts(a, b, f'{prefix}{key}.')
        elif isinstance(a, dict) or isinstance(b, dict) or not np.array_equal(a, b):
            found.append(f'{prefix}{key}: {a!r} != {b!r}')
    return found


def _merged_meta(left: dict, right: dict) -> dict:
    """Two codecs' metadata as one dict, with the ``NEEDS`` of both joined as a ``Sequential`` joins them.

    Another leaf that both declare differently has no merged answer, so it raises: the survivor would describe a
    pipeline that neither codec implements. Declare the composition as a single value instead.
    """
    needs = joined_needs_entry(left, right)
    left, right = ({key: value for key, value in meta.items() if key != policy_keys.NEEDS} for meta in (left, right))
    conflicts = _meta_conflicts(left, right)
    if conflicts:
        raise ValueError(f'composed codecs disagree on metadata — {"; ".join(sorted(conflicts))}')
    result: dict[str, Any] = {}
    merge_dicts(result, left)
    merge_dicts(result, right)
    return result | needs


class _ComposedCodec(Codec):
    """Two codecs composed via ``|``. Encodes left-to-right, decodes right-to-left."""

    def __init__(self, left: Codec, right: Codec):
        self._left = left
        self._right = right

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return self._right.capabilities(self._left.capabilities(parent))

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        between = self._left.capabilities(parent)
        inputs = self._right.signature(between, child)
        if inputs is not None:
            inputs.resolve(between.observations)
        return self._left.signature(parent, inputs)

    def encode(self, data):
        return self._right.encode(self._left.encode(data))

    def decode(self, data):
        return self._left.decode(self._right.decode(data))

    @property
    def training_encoder(self):
        return self._left.training_encoder | self._right.training_encoder

    def meta(self):
        left, right = self._left.meta(), self._right.meta()
        # Sequential frame transforms compose, so either transform's frame metadata alone is incorrect.
        both = left.get(roboarm_keys.EE_FRAMES, {}).keys() & right.get(roboarm_keys.EE_FRAMES, {}).keys()
        if both:
            raise ValueError(
                f'sequential codecs both declare {roboarm_keys.EE_FRAMES} for {sorted(both)}: those poses come out '
                'at the product of both moves, which neither declaration names'
            )
        return _merged_meta(left, right)

    @property
    def _encode_depends_on_previous(self):
        return self._left._encode_depends_on_previous or self._right._encode_depends_on_previous

    def to_spec(self):
        return {SEQ: [self._left.to_spec(), self._right.to_spec()]}


class _ParallelCodec(Codec):
    """Two codecs composed via ``&``. Both see the same input, outputs merged."""

    def __init__(self, left: Codec, right: Codec):
        self._left = left
        self._right = right

    def capabilities(self, parent: Capabilities) -> Capabilities:
        left = self._left.capabilities(parent)
        right = self._right.capabilities(parent)
        return Capabilities(left.observations | right.observations)

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        if child is None:
            return Signature.merge(parent, self._left.signature(parent, None), self._right.signature(parent, None))

        left = self._left.capabilities(parent).observations
        right = self._right.capabilities(parent).observations
        # Both decoders see the commands, even when neither encoder produces their pose signals.
        commands = child.ee_frames.keys() - left - right

        def branch(codec: Codec, names: frozenset[str]) -> Signature | None:
            frames = {name: frame for name, frame in child.ee_frames.items() if name in names or name in commands}
            return codec.signature(parent, Signature(child.required & names, child.optional & names, frames))

        return Signature.merge(parent, branch(self._left, left), branch(self._right, right))

    def encode(self, data):
        return merge_compatible(self._left.encode(data), self._right.encode(data))

    def decode(self, data):
        left, right = self._left.decode(data), self._right.decode(data)
        if left is None and right is None:
            return None
        return merge_compatible(left, right)

    @property
    def training_encoder(self):
        return self._left.training_encoder & self._right.training_encoder

    def meta(self):
        return _merged_meta(self._left.meta(), self._right.meta())

    @property
    def _encode_depends_on_previous(self):
        return self._left._encode_depends_on_previous or self._right._encode_depends_on_previous

    def to_spec(self):
        return {PAR: [self._left.to_spec(), self._right.to_spec()]}
