"""The catalogue task a rollout request names: `TaskRef('eight-spoons-into-grey-tote')`.

A rig task id is lowercase words joined by hyphens. A sim task id is the name the simulator gives the
task, such as `ToyInBinTask` or a MolmoSpaces episode path. The platform owns the catalogue, so an id
unknown to this client still reaches the server. This module refuses only a value that cannot be a
catalogue key.
"""

from __future__ import annotations

import re

from pydantic import GetCoreSchemaHandler
from pydantic_core import core_schema

# Each segment starts with a letter or a digit, so no segment is empty, `.` or `..`. A rig task id is one segment.
_TASK_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)*')
TASK_ID_HINT = 'letters, digits, dot, dash or underscore, in segments joined by single slashes'


class TaskRef(str):
    """The id of a task the rollouts catalogue holds, as a validated `str`."""

    __slots__ = ()

    def __new__(cls, value: str) -> TaskRef:
        if not _TASK_ID.fullmatch(value):
            raise ValueError(f'not a task id: {value!r} ({TASK_ID_HINT})')
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(cls, source: type, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        return core_schema.no_info_after_validator_function(cls, core_schema.str_schema())
