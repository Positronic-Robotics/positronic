import collections.abc as cabc
from typing import Any, ClassVar, Self, final, overload

import numpy as np
from positronic_model_server import tree
from positronic_model_server.spec import PAR, SEQ

from positronic import telemetry, telemetry_keys
from positronic.dataset.transforms.episode import Derive, EpisodeTransform
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.policy.base import FieldUse, Obs, ProcessorRun, Step
from positronic.utils import merge_dicts


class PolicyCommandError(ValueError):
    """The client cannot use what a policy declared or returned. The error that refused it is the cause."""


class Codec:
    """Base class for observation/action codecs.

    Subclasses override ``encode`` (observation encoding) and/or ``_decode_single``
    (action decoding). The ``training_encoder`` property
    returns an ``EpisodeTransform`` used by the training pipeline to derive dataset columns.
    """

    WIRE_NAME: ClassVar[str]
    WIRE_VERSION: ClassVar[int] = 1

    def encode(self, data: dict) -> dict:
        return {}

    def decode(self, data: Any) -> Any:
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
    def meta(self) -> dict:
        return {}

    @property
    def ordered(self) -> bool:
        """Each encode depends on the encode before it, so the calls through this codec run one at a time."""
        return False

    def field_use(self, field: str) -> FieldUse:
        """What ``encode`` does with the value at ``field`` of its input."""
        return FieldUse.OTHER

    @overload
    def wrap(
        self, function: cabc.Callable[[dict], Any], *, level: telemetry.Level = telemetry.Level.CALL
    ) -> cabc.Callable[[Obs], Any]: ...

    @overload
    def wrap(
        self, function: ProcessorRun[Obs, Any], *, level: telemetry.Level = telemetry.Level.CALL
    ) -> ProcessorRun[Obs, Any]: ...

    def wrap(
        self,
        function: cabc.Callable[[dict], Any] | ProcessorRun[Obs, Any],
        *,
        level: telemetry.Level = telemetry.Level.CALL,
    ) -> cabc.Callable[[Obs], Any] | ProcessorRun[Obs, Any]:
        """Encode inputs and decode outputs around a callable or a primed processor run.

        Steps retain their wake-up time and auxiliary outputs; commands are decoded even when empty.
        A decode error becomes a ``PolicyCommandError``. The caller owns the wrapped dependency,
        including closing it when it is a generator. The spans of a wrapped callable have ``level``, and those of a
        wrapped run, which the harness resumes at each step, have ``STEP``.
        """
        if isinstance(function, cabc.Generator):
            run = self._wrap_run(function)
            next(run)
            return run

        encode = telemetry.traced(
            telemetry_keys.SPAN_POLICY_ENCODE, level, **{telemetry_keys.ATTR_CODEC: type(self).__name__}
        )(self.encode)
        stream_failed = False

        @telemetry.traced(telemetry.component_name(self), level)
        def call(obs: Obs) -> Any:
            nonlocal stream_failed
            if stream_failed:
                raise PolicyCommandError('An ordered codec call failed. Start a fresh run to synchronize its state.')
            try:
                encoded = encode(dict(obs))
                result = function(encoded)
            except Exception:
                # An encode can advance stream state before a downstream codec or the transport fails.
                stream_failed = self.ordered
                raise
            if result is None:
                return result
            try:
                if isinstance(result, Step):
                    return Step(self.decode(dict(result.commands)), result.resume_at_ns, outputs=result.outputs)
                return self.decode(result)
            except PolicyCommandError:
                raise
            except Exception as e:
                raise PolicyCommandError(f'{type(self).__name__} cannot decode the policy command: {e!r}') from e

        return call

    def _wrap_run(self, inner: ProcessorRun[Obs, Any]) -> ProcessorRun[Obs, Any]:
        call = self.wrap(inner.send, level=telemetry.Level.STEP)
        obs = yield
        while True:
            try:
                result = call(obs)
            except StopIteration as end:
                return end.value
            obs = yield result

    def to_spec(self) -> dict[str, Any]:
        raise NotImplementedError(f'{type(self).__name__} has no wire spec')

    @classmethod
    def from_spec_args(cls, **args: Any) -> Self:
        """Build a codec from its wire-spec arguments."""
        return cls(**args)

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

    def encode(self, data: dict) -> dict:
        if self._commands_path is None or self._commands_path[0] not in data:
            return {}
        name, rest = self._commands_path[0], self._commands_path[1:]
        return {name: tree.update_at(data[name], rest, lambda commands: [self._encode_command(c) for c in commands])}

    def field_use(self, field: str) -> FieldUse:
        # ``encode`` reads and returns only the top-level field of the path.
        return FieldUse.OTHER if self._commands_path and field == self._commands_path[0] else FieldUse.DROPPED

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
    """Two codecs' metadata as one dict.

    A leaf both declare differently has no merged answer, so it raises rather than keeping one: the survivor
    would describe a pipeline neither codec implements. Declare the composition as a single value instead.
    """
    conflicts = _meta_conflicts(left, right)
    if conflicts:
        raise ValueError(f'composed codecs disagree on metadata — {"; ".join(sorted(conflicts))}')
    result: dict[str, Any] = {}
    merge_dicts(result, left)
    merge_dicts(result, right)
    return result


class _ComposedCodec(Codec):
    """Two codecs composed via ``|``. Encodes left-to-right, decodes right-to-left."""

    def __init__(self, left: Codec, right: Codec):
        self._left = left
        self._right = right

    def encode(self, data):
        return self._right.encode(self._left.encode(data))

    def decode(self, data):
        return self._left.decode(self._right.decode(data))

    @property
    def training_encoder(self):
        return self._left.training_encoder | self._right.training_encoder

    @property
    def meta(self):
        left, right = self._left.meta, self._right.meta
        # Sequential frame transforms compose, so either transform's frame metadata alone is incorrect.
        both = left.get(roboarm_keys.EE_FRAMES, {}).keys() & right.get(roboarm_keys.EE_FRAMES, {}).keys()
        if both:
            raise ValueError(
                f'sequential codecs both declare {roboarm_keys.EE_FRAMES} for {sorted(both)}: those poses come out '
                'at the product of both moves, which neither declaration names'
            )
        return _merged_meta(left, right)

    @property
    def ordered(self):
        return self._left.ordered or self._right.ordered

    def field_use(self, field: str) -> FieldUse:
        return FieldUse.chained((self._left.field_use(field), self._right.field_use(field)))

    def to_spec(self):
        return {SEQ: [self._left.to_spec(), self._right.to_spec()]}


class _ParallelCodec(Codec):
    """Two codecs composed via ``&``. Both see the same input, outputs merged."""

    def __init__(self, left: Codec, right: Codec):
        self._left = left
        self._right = right

    def encode(self, data):
        return {**self._left.encode(data), **self._right.encode(data)}

    def decode(self, data):
        left_out = self._left.decode(data)
        right_out = self._right.decode(data)
        if isinstance(left_out, list) and isinstance(right_out, list):
            return [{**lf, **rt} for lf, rt in zip(left_out, right_out, strict=True)]
        if isinstance(left_out, cabc.Mapping) and isinstance(right_out, cabc.Mapping):
            return {**left_out, **right_out}
        raise ValueError('Parallel codec outputs must be both mappings or both lists')

    @property
    def training_encoder(self):
        return self._left.training_encoder & self._right.training_encoder

    @property
    def meta(self):
        return _merged_meta(self._left.meta, self._right.meta)

    @property
    def ordered(self):
        return self._left.ordered or self._right.ordered

    def field_use(self, field: str) -> FieldUse:
        return FieldUse.merged((self._left.field_use(field), self._right.field_use(field)))

    def to_spec(self):
        return {PAR: [self._left.to_spec(), self._right.to_spec()]}
