# Ask for help

A base policy can ask a manager for help. `positronic/policy/help.py` has the values of a request. Each value that a
policy sends travels in a reserved field of a command element, the same way `end` travels.

## The values

| Value | Who sends it | Reserved field | What it holds |
| --- | --- | --- | --- |
| `Help` | the base | `help` (`keys.HELP`) | `kind` (`takeover` or `approve`) and `reason`, the text that the person sees |
| `AnswerPress` | the manager | `answer` (`keys.ANSWER`) | `answer` (`yes` or `no`) and `time`. A new `time` is a new press |
| `HelpResult` | the selector | none | the request, the outcome (`answered` or `handed_back`), the answer, and the count `n` |

A `takeover` request asks the person to drive. The person hands back to end it. An `approve` request asks a question.
The person presses `yes` or `no` to end it. Only an answered result has an answer.

## Put a value in a command element, and read it back

```python
from positronic.policy.help import Help, HelpKind

commands = {**moves, **Help(kind=HelpKind.APPROVE, reason='Is the cup in the gripper?').to_commands()}
request, moves = Help.from_commands(commands)  # request is None when the field is absent
```

`from_commands` refuses a value that does not agree with its model.

## The action codec

`keys.RESERVED_FIELDS` holds `end`, `help` and `answer`. `AbsolutePositionAction` decodes an element that holds only
reserved fields to no command. So a model can send an element with a request and no move.

TODO: Carry `help` from a model answer into the commands with a codec, as `EndCommand` carries `end`. Until then, only
a local base can send a request.

## The example

`positronic/policy/examples/help_values.py` decodes a model answer of two moves and one request:

```bash
uv run --locked python positronic/policy/examples/help_values.py
uv run --locked pytest positronic/policy/examples/tests/test_help_values_example.py
```

## The request that waits

`Requests` holds the one request of the base that waits, and the last result. A selector calls it on each step:

| Call | When | What it returns |
| --- | --- | --- |
| `take_request(request)` | on each element of the base, with the `Help` or `None` | the request when it starts to wait |
| `take_answer(press)` | on each element of the manager, with the `AnswerPress` or `None` | the `HelpResult` when a new press ends the request |
| `hand_back()` | when the manager stops to drive | the `HelpResult` when the hand back ends the request |

A schedule can repeat or drop an element, so the base repeats a request on each element while it waits. A request
counts one time until an element of the base holds no request or a different one. So the repeat of a request after its
answer starts nothing. To ask the same thing again, the base sends one element with no request first.

A request while one waits does not start to wait. A press that equals the last press ends nothing, also when a new
request waits. A press while no request waits ends nothing. The count `n` of a result grows by one with each result.

`positronic/policy/examples/help_requests.py` repeats a request on five elements, answers it, and then hands back a
takeover:

```bash
uv run --locked python positronic/policy/examples/help_requests.py
uv run --locked pytest positronic/policy/examples/tests/test_help_requests_example.py
```
