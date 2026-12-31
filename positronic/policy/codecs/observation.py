import operator
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from typing import Any, Self

import numpy as np
from eval_vocabulary.timeline import recording_timeline
from positronic_model_server import changes_only
from positronic_model_server.spec import ARGS, NAME, VERSION

from positronic import keys
from positronic.dataset import Signal, transforms
from positronic.dataset.episode import Episode
from positronic.dataset.transforms.episode import Derive, EpisodeTransform, Get, Identity
from positronic.policy.base import Capabilities, Obs, Sample, Signature, UnmetNeeds

from .base import Codec
from .metadata import LEROBOT_FEATURES, lerobot_vector

# The encoded prompt name shared by LeRobot training and inference.
TASK_FIELD = 'task'


BIMANUAL_JOINTS_INPUTS = tuple(
    keys.arm_signal(key, arm) for arm in keys.BIMANUAL_ARMS for key in (keys.JOINTS, keys.GRIP)
)


def bimanual_joints_state(data: Obs) -> np.ndarray:
    """The two-arm state: per arm, the joints and then the grip, left arm first. ``FlipGrip(arms=...)`` turns the grip
    into a gripper width for a model that reads one."""
    return np.concatenate([np.asarray(data[key]).reshape(-1) for key in BIMANUAL_JOINTS_INPUTS]).astype(np.float32)


class _SampleValues(Mapping[str, Any]):
    def __init__(self, obs: Obs):
        self._obs = obs

    def __getitem__(self, name: str) -> Any:
        field = self._obs[name]
        return field.value if isinstance(field, Sample) else field

    def __contains__(self, name: object) -> bool:
        return name in self._obs

    def __iter__(self) -> Iterator[str]:
        return iter(self._obs)

    def __len__(self) -> int:
        return len(self._obs)


class UnpackSamples(Codec):
    """Expose top-level sample values. Plain fields and commands pass through unchanged."""

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return parent

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        return child

    def encode(self, data: Obs) -> Obs:
        return _SampleValues(data)

    def decode(self, data: Any) -> Any:
        return data


class SelectObservationFields(Codec):
    """Select and rename literal input fields; contribute no decoded commands.

    A field named in ``optional`` is left out when its source is absent. Every other field is required. ``optional``
    publishes version 2; without it the codec publishes version 1.
    """

    WIRE_NAME = 'select_observation_fields'
    WIRE_VERSION = 2
    REQUIRED_VERSION = 1

    def __init__(self, mapping: dict[str, str], *, optional: Sequence[str] = ()):
        self._mapping = dict(mapping)
        self._optional = tuple(optional)
        unknown = set(self._optional) - self._mapping.keys()
        if unknown:
            raise ValueError(f'optional names fields that are not in mapping: {sorted(unknown)}')

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return Capabilities(frozenset(name for name, source in self._mapping.items() if source in parent.observations))

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        own = Signature(self._mapping.keys() - self._optional, self._optional)
        requested = Signature.merge(self.capabilities(parent), own, child)
        return Signature.remap(requested, self._mapping)

    def encode(self, data: Obs) -> dict[str, Any]:
        return {
            name: data[source] for name, source in self._mapping.items() if source in data or name not in self._optional
        }

    def to_spec(self):
        args = {'mapping': dict(self._mapping)}
        if not self._optional:
            return {NAME: self.WIRE_NAME, VERSION: self.REQUIRED_VERSION, ARGS: args}
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: args | {'optional': list(self._optional)}}


FieldComparator = Callable[[Any, Any], bool]
_FIELD_COMPARATORS: dict[str, FieldComparator] = {'eq': operator.eq, 'array_equal': np.array_equal}


class ChangesOnly(Codec):
    """Encode the initial values of selected top-level fields, then their changes.

    Every input supplies every selected field. Producers leave published values unchanged. Each field compares
    its last included value with the current one using its comparator (equality by default).
    Other fields and actions pass through.
    """

    WIRE_NAME = changes_only.WIRE_NAME

    def __init__(self, fields: Sequence[str], *, comparators: Mapping[str, FieldComparator] | None = None):
        names = changes_only.retained_field_names(fields)
        overrides = comparators or {}
        changes_only.check_comparator_fields(names, overrides)
        self._comparators = {name: overrides.get(name, operator.eq) for name in names}
        self._previous: dict[str, Any] = {}

    @classmethod
    def from_spec_args(cls, **args: Any) -> Self:
        if 'comparators' in args:
            names = args['comparators']
            if not isinstance(names, dict):
                raise ValueError('ChangesOnly comparators must map field names to comparator names')
            resolved = {}
            for field, name in names.items():
                if not isinstance(name, str) or name not in _FIELD_COMPARATORS:
                    raise ValueError(f'Unknown ChangesOnly comparator for {field!r}: {name!r}')
                resolved[field] = _FIELD_COMPARATORS[name]
            args['comparators'] = resolved
        return cls(**args)

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return parent

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        return Signature.merge(parent, Signature(required=self._comparators), child)

    def encode(self, data: Obs) -> dict[str, Any]:
        encoded = dict(data)
        changes = {}
        for name, compare in self._comparators.items():
            value = data[name]
            if name in self._previous and compare(self._previous[name], value):
                del encoded[name]
            else:
                changes[name] = value
        self._previous.update(changes)
        return encoded

    def decode(self, data: Any) -> Any:
        return data

    @property
    def _encode_depends_on_previous(self) -> bool:
        return True

    def to_spec(self):
        overrides = {}
        for field, compare in self._comparators.items():
            if compare is operator.eq:
                continue
            name = next((name for name, known in _FIELD_COMPARATORS.items() if known is compare), None)
            if name is None:
                raise ValueError(f'Comparator for {field!r} has no ChangesOnly wire spec')
            overrides[field] = name
        return changes_only.changes_only_spec(list(self._comparators), overrides)


class PackFields(Codec):
    """Arrange model inputs and outputs using independent destination layouts.

    Layouts are nested dictionaries with source paths at their leaves. Each path contains literal
    string keys or integer indices; ``[]`` selects the whole source value. Only selected fields
    appear in the result, including empty groups. An absent layout passes that direction through;
    an empty layout produces an empty dictionary.

    Encoding adds ``unsqueeze_dims`` leading size-one array dimensions or list layers. Decoding
    removes ``squeeze_dims`` leading size-one array dimensions or list/tuple layers. Arrays retain
    their dtype. Training passes through. Splitting a time axis into records is a separate operation.

    Example::

        PackFields(
            encode_layout={'state': {'joints': ['robot_state.q']}},
            decode_layout={'joints': [0, 'predicted_joints']},
            unsqueeze_dims=2,
            squeeze_dims=1,
        )

    This encodes joints ``(7,)`` as ``state.joints`` with shape ``(1, 1, 7)`` and decodes
    ``({'predicted_joints': array_of_shape_1_T_7}, info)`` into ``{'joints': array_of_shape_T_7}``.
    """

    WIRE_NAME = 'pack_fields'

    @staticmethod
    def _paths(layout: Mapping[str, Any]) -> Iterator[list[str | int]]:
        for value in layout.values():
            if isinstance(value, dict):
                yield from PackFields._paths(value)
            else:
                yield value

    def __init__(
        self,
        *,
        encode_layout: dict[str, Any] | None = None,
        decode_layout: dict[str, Any] | None = None,
        unsqueeze_dims: int = 0,
        squeeze_dims: int = 0,
    ):
        for name, value in (('unsqueeze_dims', unsqueeze_dims), ('squeeze_dims', squeeze_dims)):
            if type(value) is not int or value < 0:
                raise ValueError(f'{name} must be a non-negative integer')
        self._encode_layout = None if encode_layout is None else self._copy_layout(encode_layout)
        self._decode_layout = None if decode_layout is None else self._copy_layout(decode_layout)
        self._unsqueeze_dims = unsqueeze_dims
        self._squeeze_dims = squeeze_dims
        paths = tuple(self._paths(self._encode_layout or {}))
        self._required = frozenset(path[0] for path in paths if path and isinstance(path[0], str))
        self._packs_all = any(not path for path in paths)

    @staticmethod
    def _copy_layout(layout: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(layout, dict):
            raise ValueError('Layouts must be dictionaries')
        result = {}
        for name, source in layout.items():
            if not isinstance(name, str):
                raise ValueError('Layout entries must have string keys')
            if isinstance(source, dict):
                result[name] = PackFields._copy_layout(source)
                continue
            if not isinstance(source, (list, tuple)) or any(type(part) not in (str, int) for part in source):
                raise ValueError('Layout leaves must be source paths of string keys or integer indices')
            result[name] = list(source)
        return result

    @staticmethod
    def _reshape(value: Any, dimensions: int, field: str) -> Any:
        """Add leading singleton dimensions for positive counts; remove them for negative counts."""
        if isinstance(value, np.ndarray):
            if dimensions >= 0:
                return value.reshape((1,) * dimensions + value.shape)
            count = -dimensions
            if value.shape[:count] != (1,) * count:
                raise ValueError(f'Field {field!r} requires {count} leading size-one dimensions')
            return value.reshape(value.shape[count:])

        if dimensions >= 0:
            for _ in range(dimensions):
                value = [value]
            return value

        count = -dimensions
        for _ in range(count):
            if not isinstance(value, (list, tuple)) or len(value) != 1:
                raise ValueError(f'Field {field!r} requires {count} leading size-one dimensions')
            value = value[0]
        return value

    @staticmethod
    def _pack(layout: dict[str, Any], data: Any, dimensions: int) -> dict[str, Any]:
        result = {}
        for name, source in layout.items():
            if isinstance(source, dict):
                result[name] = PackFields._pack(source, data, dimensions)
            else:
                value = data
                for part in source:
                    value = value[part]
                result[name] = PackFields._reshape(value, dimensions, name)
        return result

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return parent if self._encode_layout is None else Capabilities(frozenset(self._encode_layout))

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        if self._encode_layout is None:
            return child
        optional = parent.observations if self._packs_all else ()
        if child is None or not child.ee_frames:
            return Signature(self._required, optional)
        sources = {
            name: path[0]
            for name, path in self._encode_layout.items()
            if isinstance(path, list) and len(path) == 1 and isinstance(path[0], str)
        }
        return Signature(self._required, optional, Signature.remap(child, sources).ee_frames)

    def encode(self, data: Any) -> Any:
        if self._encode_layout is None:
            return data
        return self._pack(self._encode_layout, data, self._unsqueeze_dims)

    def decode(self, data: Any) -> Any:
        if data is None or self._decode_layout is None:
            return data
        return self._pack(self._decode_layout, data, -self._squeeze_dims)

    @property
    def training_encoder(self) -> EpisodeTransform:
        return Identity()

    def to_spec(self) -> dict[str, Any]:
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {
                'encode_layout': None if self._encode_layout is None else self._copy_layout(self._encode_layout),
                'decode_layout': None if self._decode_layout is None else self._copy_layout(self._decode_layout),
                'unsqueeze_dims': self._unsqueeze_dims,
                'squeeze_dims': self._squeeze_dims,
            },
        }


class RenameObservationFields(Codec):
    """Rename top-level inference fields with a source-to-destination mapping.

    Absent fields stay absent; unmapped fields keep their names. Names containing dots or slashes
    are literal keys. Training columns and decoded actions pass through unchanged.
    """

    WIRE_NAME = 'rename_observation_fields'

    def __init__(self, mapping: dict[str, str]):
        self._mapping = dict(mapping)

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return Capabilities(frozenset(self._mapping.get(name, name) for name in parent.observations))

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        if child is None:
            return None
        sources: dict[str, str] = {}
        optional = []
        for source in parent.observations:
            target = self._mapping.get(source, source)
            if target in child.required or target in child.ee_frames:
                if target in sources:
                    raise UnmetNeeds(f'Multiple observation fields map to input {target!r}')
                sources[target] = source
            if target in child.optional:
                optional.append(source)
        upstream = Signature.remap(child, sources)
        return Signature(upstream.required, optional, upstream.ee_frames)

    def encode(self, data: Obs) -> dict[str, Any]:
        renamed: dict[str, Any] = {}
        for name, value in data.items():
            destination = self._mapping.get(name, name)
            if destination in renamed:
                raise ValueError(f'Observation fields collide at {destination!r}')
            renamed[destination] = value
        return renamed

    def decode(self, data: Any) -> Any:
        return data

    @property
    def training_encoder(self) -> EpisodeTransform:
        return Identity()

    def to_spec(self) -> dict[str, Any]:
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: {'mapping': dict(self._mapping)}}


class StateObservationCodec(Codec):
    """Concatenate observation fields into flat float32 state vectors.

    Each output vector selects literal input keys in dictionary insertion order. Inference flattens
    each selected value and concatenates them, without normalization or adding batch dimensions.
    Missing state inputs raise ``KeyError``; an empty selection produces an empty float32 vector.
    Unselected inputs are omitted, except for ``keys.TASK``, which is copied to ``task_field`` when
    present. If a state output uses that same name, its vector takes precedence over the prompt.

    Args:
        state: Mapping of output names to ``{input_key: dimension}`` mappings. Dimensions describe
            LeRobot training features; they do not reshape or validate inference values.
        task_field: Output name for the inference prompt, defaulting to ``'task'``.

    Example::

        codec = StateObservationCodec({'state': {'joints': 2, 'grip': 1}}, task_field='prompt')
        codec.encode({'joints': [0.1, 0.2], 'grip': 0.8, keys.TASK: 'Pick up the cup'})
        # {'state': array([0.1, 0.2, 0.8], dtype=float32), 'prompt': 'Pick up the cup'}

    ``training_encoder`` derives concatenated float32 signals and LeRobot feature metadata.
    Its prompt column is always ``'task'``, independently of ``task_field``, and defaults to an
    empty string when the episode has no task. Decoding contributes no commands.
    """

    WIRE_NAME = 'state_observation'

    def __init__(self, state: dict[str, dict[str, int]], task_field: str = TASK_FIELD):
        self._state = {name: dict(fields) for name, fields in state.items()}
        self._task_field = task_field
        self._required = frozenset(key for fields in self._state.values() for key in fields)

        self._derive_transforms: dict[str, Any] = {k: partial(self._derive_state, k) for k in state.keys()}
        self._derive_transforms[TASK_FIELD] = Get(keys.TASK, '')

        lerobot_features: dict[str, Any] = {}
        for name, features in state.items():
            if isinstance(features, dict):
                lerobot_features[name] = lerobot_vector(sum(features.values()), list(features.keys()))
        self._training_meta = {LEROBOT_FEATURES: lerobot_features}

    def _derive_state(self, out_name: str, episode: Episode) -> Signal[Any]:
        state_features = self._state[out_name]
        signals = [episode[k] for k in state_features]
        timeline = recording_timeline({name for signal in signals for name in signal.timelines})
        return transforms.concat(*signals, dtype=np.float32, timelines=(timeline,))

    def capabilities(self, parent: Capabilities) -> Capabilities:
        names = {name for name, features in self._state.items() if features.keys() <= parent.observations}
        if keys.TASK in parent.observations:
            names.add(self._task_field)
        return Capabilities(frozenset(names))

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        if child is not None and self._task_field in child.required and self._task_field not in self._state:
            return Signature(self._required | {keys.TASK})
        return Signature(self._required, optional=(keys.TASK,))

    def encode(self, data: Obs) -> dict[str, Any]:
        obs: dict[str, Any] = {}

        if keys.TASK in data:
            obs[self._task_field] = data[keys.TASK]

        for out_name, feature_names in self._state.items():
            parts = []
            for f in feature_names:
                if f not in data:
                    raise KeyError(f"Missing state input '{f}' for '{out_name}', available keys: {list(data.keys())}")
                parts.append(np.asarray(data[f], dtype=np.float32).reshape(-1))
            obs[out_name] = np.concatenate(parts) if parts else np.empty((0,), dtype=np.float32)

        return obs

    @property
    def training_encoder(self):
        return Derive(meta=self._training_meta, **self._derive_transforms)

    def to_spec(self):
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {'state': self._state, 'task_field': self._task_field},
        }
