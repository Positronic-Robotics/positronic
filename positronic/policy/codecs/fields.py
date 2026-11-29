from collections.abc import Sequence
from typing import Any

from positronic_model_server.spec import ARGS, NAME, VERSION

from .base import Codec


class FieldCommands(Codec):
    """Decode each field of ``fields`` in an element into the command of the same name, as is.

    Compose it in parallel with the action codec, ``action & FieldCommands(['take_over'])``, so each decoded element
    carries these fields beside its other commands.
    """

    WIRE_NAME = 'field_commands'

    def __init__(self, fields: Sequence[str]):
        if isinstance(fields, str):
            raise TypeError(f'fields is a sequence of field names, such as [{fields!r}], not the string {fields!r}')
        self._fields = tuple(fields)

    def _decode_single(self, data: dict) -> dict:
        return {name: data[name] for name in self._fields if name in data}

    def to_spec(self) -> dict[str, Any]:
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: {'fields': list(self._fields)}}
