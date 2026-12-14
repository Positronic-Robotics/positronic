# Ask for help

A base policy can ask a manager for help. `positronic/policy/help.py` has the values of a request. Each value that a
policy sends travels in a reserved field of a command element, the same way `end` travels.

## The values

| Value | Who sends it | Reserved field | What it holds |
| --- | --- | --- | --- |
| `Help` | the base | `help` (`keys.HELP`) | `kind` (`takeover` or `approve`) and `reason`, the text that the person sees |
| `Withdraw` | the base | `withdraw` (`keys.WITHDRAW`) | `n`, the number of the request that the base withdraws |
| `AnswerPress` | the manager | `answer` (`keys.ANSWER`) | `answer` (`yes` or `no`), `time` and `n`. A new `time` is a new press. `n` is the number of the request that it answers |
| `WaitingHelp` | the selector | none | the `Help` that waits and its number `n` |
| `HelpResult` | the selector | none | the request, the outcome (`answered`, `handed_back` or `withdrawn`), the answer, and the number `n` of the request |

A `takeover` request asks the person to drive. The person hands back to end it. An `approve` request asks a question.
The person presses `yes` or `no` to end it. The base can withdraw a request that waits. Only an answered result has an
answer.

## Put a value in a command element, and read it back

```python
from positronic.policy.help import Help, HelpKind

commands = {**moves, **Help(kind=HelpKind.APPROVE, reason='Is the cup in the gripper?').to_commands()}
request, moves = Help.from_commands(commands)  # request is None when the field is absent
```

`from_commands` refuses a value that does not agree with its model.

## The action codec

`keys.RESERVED_FIELDS` holds `end`, `help`, `withdraw`, `answer` and `call`. The action codecs of
`positronic.policy.codecs.action` decode an element that holds only reserved fields to no command. So a model can send
an element with a request and no move.

`BaseHelpFields` is the codec of a remote base that asks for help. It puts `control.has_helper`,
`control.last_help_answer` and `control.waiting_help` in the wire observation, and carries `help`, `withdraw` and
`call` from each answer element into the commands, as `EndCommand` carries `end`. `PolicyModel.client_stack` adds it,
so the codec of a served policy does not compose it again.

## The example

`positronic/policy/examples/help_values.py` decodes a model answer of two moves and one request:

```bash
uv run --locked python positronic/policy/examples/help_values.py
uv run --locked pytest positronic/policy/examples/tests/test_help_values_example.py
```

## The request that waits

`Requests` holds the one request of a driver that waits, and the last result. A selector calls it on each step:

| Call | When | What it returns |
| --- | --- | --- |
| `take_request(driver, request)` | on each element of each driver that drives the step alone, with its name and its `Help` or `None` | the request when it starts to wait |
| `take_answer(helper, press)` | on each element of each helper, with its name and its `AnswerPress` or `None` | the `HelpResult` when a press that is new for the helper and names the request ends it |
| `hand_back()` | when the manager stops to drive | the `HelpResult` when the hand back ends the request |
| `withdraw(n)` | on each element of each driver that drives the step alone and holds a `Withdraw`, with its `n` | the `HelpResult` when `n` is the number of the request that waits |

A schedule can repeat or drop an element, so a driver repeats a request on each element while it waits. A request of
a driver counts one time until an element of that driver holds no request or a different one. So the repeat of a
request after its answer starts nothing, and the same request of another driver starts to wait. To ask the same thing
again, the driver sends one element with no request first. `OperatorAnswer` and `OperatorControl` do this
([Routines](routines.md#the-operator)).

A request while one waits does not start to wait. `Requests` gives each request a number `n` when it starts to wait:
1, 2, 3 in the episode. `waiting` holds the request and its number in a `WaitingHelp`, and the result that ends the
request has the same `n`. A press ends only the request with the number of the press. A press for another request
ends nothing, and is used up. So a press that comes late, after its request ended, does not answer the next request.
A press that equals the last press of its helper ends nothing, also when a new request waits. A press while no request
waits ends nothing. In the same way, a withdraw ends only the request with its number, so a late withdraw does not end
the next request.

`positronic/policy/examples/help_requests.py` repeats a request on five elements, answers it, and then hands back a
takeover:

```bash
uv run --locked python positronic/policy/examples/help_requests.py
uv run --locked pytest positronic/policy/examples/tests/test_help_requests_example.py
```

## Help in a selector

A `Selector` (and so `Dagger` and `Blend`) runs the help flow. Before the pick rule, it takes `help`, `withdraw` and
`answer` out of the commands of each source. So a helper that sends only an answer press does not take over.

A helper drives a step when it has a share of the commands of the rig, alone or in a mix. On each step, the selector
does these things in this order:

1. It gives the answer press of each helper to `take_answer`.
2. When only drivers drive and a helper drove the last step, it calls `hand_back`.
3. When only drivers drive, it gives the withdraw of each of those drivers to `withdraw`. So a withdraw ends a request
   only while the rig holds. While a helper drives, a withdraw ends nothing, and the hand back ends the request.
4. When only drivers drive, it gives the request of each of those drivers to `take_request`.
5. While a request waits and only drivers drive, the rig holds. The selector does not call a driver that pauses (see
   [`needs.md`](needs.md)) on that step. It calls the driver on the step that hands back, or on the step after the
   answer or the withdraw.

A hold gives the rig no commands, so each channel keeps its last target. The selector does not send the last commands
again. A helper still drives a step when it sends commands, also while a request waits. A helper end ends the run at
once, also while a request waits.

| What | Key in `control.py` | When | Value |
| --- | --- | --- | --- |
| Record | `control.help` (`CONTROL_HELP`) | the step where a request starts to wait | the JSON of the `Help` |
| Record | `control.help_answer` (`CONTROL_HELP_ANSWER`) | the step where the request ends | the JSON of the `HelpResult` |
| Record | `control.source` = `none` (`NO_SOURCE`) | each step where the rig holds | the driver's commands go under `shadow.` |
| Observation | `control.waiting_help` (`CONTROL_WAITING_HELP`) | each step while a request waits | the JSON of the `WaitingHelp` |
| Observation | `control.last_help_answer` (`CONTROL_LAST_HELP_ANSWER`) | each step after the first result | the JSON of the last `HelpResult` |
| Observation | `control.has_helper` (`CONTROL_HAS_HELPER`) | each step | `True` when the selector has a helper |

Each source gets the observation keys. A helper reads `control.waiting_help` to show the request, and puts its `n` in
each answer press. A base reads `control.last_help_answer` and compares its `n` to know a new result. A base reads
`control.has_helper` to know that a helper is set up, not that it will answer: a run with no selector has no such key.
When no source sends a help field, the selector adds no key to the record, and only `control.has_helper` to the
observation.

A request that nobody answers holds the rig until its driver withdraws it or the run ends. A request of a driver starts
to wait only on a step that only drivers drive. When a hand back ends a request and the base sends a different request
on that step, the rig holds again at once.

`positronic/policy/examples/ask_for_help.py` runs a base in `Dagger`. The base is a policy made of calls
([Routines](routines.md)). The person presses yes on the question. On the request to take control, a late press for
the question ends nothing, and the rig holds. Then the person takes over for two steps and hands back. The base asks
whether the task is done, and the person presses yes. The script prints the record of each step:

```bash
uv run --locked python positronic/policy/examples/ask_for_help.py
uv run --locked pytest positronic/policy/examples/tests/test_ask_for_help_example.py
```

The person of the example reads the request and sends the press through `HelpFields`, the codec that carries them
between a run and the teleop service (see [the teleop guide](../../teleop/README.md#help-requests)).
The teleop headset shows the request, and its buttons send the answer press (see the same guide).
