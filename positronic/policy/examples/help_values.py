"""Decode a model answer that asks for help, and read the request back from its reserved field.

    uv run --locked python positronic/policy/examples/help_values.py

The last element of the answer holds only the reserved field `help`. The action codec decodes it to no command,
so the arm gets no new target from it. `Help.from_commands` reads the request from a command element.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from positronic.policy.codecs import ACTION, AbsolutePositionAction, EndCommand
from positronic.policy.help import Help, HelpKind

POSE = np.array([0.4, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0, 0.5])
REQUEST = Help(kind=HelpKind.APPROVE, reason='Is the cup in the gripper?')


def model_answer() -> list[dict[str, Any]]:
    """Two moves, then a request for help with no move."""
    return [{ACTION: POSE}, {ACTION: POSE}, REQUEST.to_commands()]


def decode(answer: list[dict[str, Any]]) -> list[dict[str, Any]]:
    commands = (AbsolutePositionAction() & EndCommand()).decode(answer)
    assert isinstance(commands, list)
    return commands


def main() -> None:
    answer = model_answer()
    for element, commands in zip(answer, decode(answer), strict=True):
        print(f'{sorted(element)} -> {sorted(commands)}')
    request, rest = Help.from_commands(answer[-1])
    print(f'request: {request!r}, other commands: {rest}')


if __name__ == '__main__':
    main()
