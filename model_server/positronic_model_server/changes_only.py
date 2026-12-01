"""Client codec declarations and per-session field restoration for ChangesOnly."""

import collections.abc as cabc
from copy import deepcopy
from typing import Any

from . import spec

WIRE_NAME = 'changes_only'


def retained_field_names(fields: cabc.Sequence[str]) -> tuple[str, ...]:
    if not isinstance(fields, cabc.Sequence) or isinstance(fields, str) or not fields:
        raise ValueError('Retained fields must be a nonempty sequence of field names')
    if not all(isinstance(name, str) for name in fields):
        raise ValueError('Retained fields must be a nonempty sequence of field names')
    if len(set(fields)) != len(fields):
        raise ValueError('Retained fields must have distinct names')
    return tuple(fields)


def check_comparator_fields(fields: cabc.Sequence[str], comparators: cabc.Mapping[str, Any]) -> None:
    if unknown := comparators.keys() - fields:
        raise ValueError(f'Comparators for unselected fields: {sorted(unknown)}')


def late_field_names(fields: cabc.Sequence[str], late_fields: cabc.Sequence[str]) -> tuple[str, ...]:
    late = retained_field_names(late_fields) if late_fields else ()
    if unknown := set(late).difference(fields):
        raise ValueError(f'Late fields must be retained: {sorted(unknown)}')
    return late


def changes_only_spec(
    fields: cabc.Sequence[str], comparators: cabc.Mapping[str, str], late_fields: cabc.Sequence[str] = ()
) -> dict[str, Any]:
    check_comparator_fields(fields, comparators)
    if not all(isinstance(name, str) for name in comparators.values()):
        raise ValueError('ChangesOnly comparators must map field names to comparator names')
    args: dict[str, Any] = {'comparators': dict(comparators)} if comparators else {}
    if late_fields:
        args['late_fields'] = list(late_fields)
    return spec.component(WIRE_NAME, version=1, fields=list(fields), **args)


class RetainedFields:
    """Restore selected observation fields from updates in one ordered server session."""

    def __init__(self, fields: cabc.Sequence[str], *, late_fields: cabc.Sequence[str] = ()):
        self._fields = retained_field_names(fields)
        self._late_fields = late_field_names(self._fields, late_fields)
        self._values: dict[str, Any] = {}

    def client_spec(self, *, comparators: cabc.Mapping[str, str] | None = None) -> dict[str, Any]:
        """Declare the client codec and optional comparator names for individual fields."""
        return changes_only_spec(self._fields, comparators or {}, self._late_fields)

    def restore(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Restore each field after its first value. Late fields can arrive after the first request."""
        restored = dict(observation)
        updates = {}
        for name in self._fields:
            if name in observation:
                updates[name] = deepcopy(observation[name])
            elif name in self._values or name not in self._late_fields:
                restored[name] = deepcopy(self._values[name])
        self._values.update(updates)
        return restored
