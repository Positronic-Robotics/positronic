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
