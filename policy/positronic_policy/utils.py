"""Checks of arguments, merges of nested metadata and a read-only overlay of an observation."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import fields, is_dataclass
from math import isfinite
from typing import Any, TypeVar

import numpy as np

from positronic_policy import geom

K = TypeVar('K')
T = TypeVar('T')


def check_finite_positive(value: float, name: str | None = None) -> None:
    """Raise ValueError unless value is finite and strictly positive."""
    if not isfinite(value) or value <= 0:
        raise ValueError(f'{name if name is not None else "value"} must be finite and positive')


def check_positive_int(value: object, name: str | None = None) -> int:
    """Return a positive built-in int or raise ValueError."""
    if type(value) is not int or value < 1:
        raise ValueError(f'{name if name is not None else "value"} must be a positive integer, got {value!r}')
    return value


def merge_dicts(dst: dict, src: dict) -> dict:
    """Update dst recursively, overwriting leaves with values from src."""
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            dst[key] = merge_dicts(dst[key], value)
        else:
            dst[key] = value
    return dst


def _equal_leaves(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, np.ndarray | np.generic):
        return left.dtype == right.dtype and np.array_equal(left, right)
    if is_dataclass(left) and not isinstance(left, type):
        return all(_equal_leaves(getattr(left, f.name), getattr(right, f.name)) for f in fields(left))
    if isinstance(left, geom.Transform3D):
        return _equal_leaves(left.translation, right.translation) and _equal_leaves(left.rotation, right.rotation)
    if isinstance(left, geom.Rotation):
        return np.array_equal(left.as_quat, right.as_quat)
    return left == right


def merge_compatible(left: Any, right: Any, path: str = '') -> Any:
    """Merge mappings by key and lists by index without modifying either input.

    Shared leaves must agree exactly. Unequal lengths and conflicting values raise with their path.
    """
    if path and left is right:
        return left
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        result = {**left, **right}
        for key in sorted(left.keys() & right.keys(), key=repr):
            result[key] = merge_compatible(left[key], right[key], f'{path}[{key!r}]')
        return result
    if (isinstance(left, list) and isinstance(right, list)) or (path and type(left) is tuple and type(right) is tuple):
        if len(left) != len(right):
            raise ValueError(f'Merge inputs have different lengths at output{path}')
        rows = [merge_compatible(a, b, f'{path}[{i}]') for i, (a, b) in enumerate(zip(left, right, strict=True))]
        return tuple(rows) if isinstance(left, tuple) else rows
    if not path:
        raise ValueError('Merge inputs must be both mappings or both lists')
    if _equal_leaves(left, right):
        return left
    raise ValueError(f'Merge inputs conflict at output{path}')


def flatten_dict(d: dict, prefix: str = '') -> dict:
    result = {}
    for key, value in d.items():
        if isinstance(value, dict):
            result.update(flatten_dict(value, f'{prefix}{key}.'))
        else:
            result[f'{prefix}{key}'] = value
    return result


class OverlayMapping(Mapping[K, T]):
    """A read-only live view; ``add`` values take precedence over ``remove`` keys and source values."""

    def __init__(self, data: Mapping[K, T], *, add: Mapping[K, T] | None = None, remove: Iterable[K] = ()) -> None:
        self._data = data
        self._added = {} if add is None else add
        self._excluded = frozenset(remove)

    def __getitem__(self, key: K) -> T:
        if key in self._added:
            return self._added[key]
        if key in self._excluded:
            raise KeyError(key)
        return self._data[key]

    def __iter__(self) -> Iterator[K]:
        yield from self._added
        yield from (key for key in self._data if key not in self._added and key not in self._excluded)

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __contains__(self, key: object) -> bool:
        return key in self._added or (key not in self._excluded and key in self._data)
