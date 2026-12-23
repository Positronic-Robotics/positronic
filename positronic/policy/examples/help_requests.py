"""Keep the state of the one help request that waits, step by step.

    uv run --locked python positronic/policy/examples/help_requests.py

The base repeats its request on five elements, because a schedule can repeat or drop an element. `Requests` takes it
one time. The manager sends the same answer press on three elements, and the first one ends the request. The repeat of
the request after the answer starts nothing. Then the base asks the person to take over, and the hand back ends that
request.
"""

from __future__ import annotations

from typing import Any

from positronic.policy.dagger import BASE, MANAGER
from positronic.policy.help import AnswerPress, Help, HelpAnswer, HelpKind, HelpResult, Requests

APPROVE = Help(kind=HelpKind.APPROVE, reason='Is the cup in the gripper?')
TAKEOVER = Help(kind=HelpKind.TAKEOVER, reason='The cup slipped')
YES = AnswerPress(answer=HelpAnswer.YES, time=1, n=1)

# (the base's commands, the manager's commands, the manager hands back) on each step.
STEPS: list[tuple[dict[str, Any], dict[str, Any], bool]] = [
    *[(APPROVE.to_commands(), {}, False)] * 3,
    *[(APPROVE.to_commands(), YES.to_commands(), False)] * 2,
    ({'motor': 1}, YES.to_commands(), False),
    (TAKEOVER.to_commands(), {}, False),
    (TAKEOVER.to_commands(), {'motor': 2}, False),
    ({'motor': 3}, {}, True),
]


def run(steps: list[tuple[dict[str, Any], dict[str, Any], bool]]) -> list[tuple[Help | None, HelpResult | None]]:
    """The request that starts to wait and the result that ends a request, on each step."""
    requests = Requests()
    events = []
    for base, manager, handed_back in steps:
        result = requests.take_answer(MANAGER, AnswerPress.from_commands(manager)[0])
        if handed_back and result is None:
            result = requests.hand_back()
        events.append((requests.take_request(BASE, Help.from_commands(base)[0]), result))
    return events


def main() -> None:
    for i, (started, ended) in enumerate(run(STEPS)):
        print(f'step {i}: starts {started and started.reason!r}, ends {ended and ended.outcome}')


if __name__ == '__main__':
    main()
