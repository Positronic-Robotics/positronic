"""The help request of a base and its withdraw, the answer press of a manager, the result that ends a request, and their
state."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from positronic.policy.keys import ANSWER, HELP, WITHDRAW


class _Value(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')


class _FieldValue(_Value):
    """A value that travels in the reserved field ``FIELD`` of a command element, as ``END`` does."""

    FIELD: ClassVar[str]

    def to_commands(self) -> dict[str, Any]:
        return {self.FIELD: self.model_dump(mode='json')}

    @classmethod
    def from_commands(cls, commands: Mapping[str, Any]) -> tuple[Self | None, dict[str, Any]]:
        """Split the value in ``FIELD`` from the other commands. The value is ``None`` when there is no ``FIELD``."""
        rest = dict(commands)
        if cls.FIELD not in rest:
            return None, rest
        return cls.model_validate(rest.pop(cls.FIELD)), rest


class HelpKind(StrEnum):
    TAKEOVER = 'takeover'
    APPROVE = 'approve'


class Help(_FieldValue):
    """A request of the base for the manager's help. ``reason`` is the text that the person sees."""

    FIELD = HELP
    kind: HelpKind
    reason: str


class Withdraw(_FieldValue):
    """The withdraw of a request by its base. ``n`` is the number of the request that it withdraws."""

    FIELD = WITHDRAW
    n: int = Field(ge=1)


class HelpAnswer(StrEnum):
    YES = 'yes'
    NO = 'no'


class AnswerPress(_FieldValue):
    """The last answer press of the manager. A new ``time`` is a new press. ``n`` is the number of the request that it
    answers."""

    FIELD = ANSWER
    answer: HelpAnswer
    time: int
    n: int = Field(ge=1)


class HelpOutcome(StrEnum):
    """How a request ended: the manager answered it, the manager drove and handed back, or the base withdrew it."""

    ANSWERED = 'answered'
    HANDED_BACK = 'handed_back'
    WITHDRAWN = 'withdrawn'


class WaitingHelp(_Value):
    """The help request that waits, and its number in the episode."""

    request: Help
    n: int = Field(ge=1)


class HelpResult(_Value):
    """The end of a request. ``answer`` is set only for an answer. ``n`` is the number of the request that it ends."""

    request: Help
    outcome: HelpOutcome
    answer: HelpAnswer | None = None
    n: int = Field(ge=1)

    @model_validator(mode='after')
    def _answer_only_when_answered(self) -> Self:
        if (self.answer is not None) != (self.outcome is HelpOutcome.ANSWERED):
            raise ValueError(f'The outcome {self.outcome} does not agree with the answer {self.answer}')
        return self


class Requests:
    """The one help request of a driver that waits, the last result, the last request of each driver, and the last
    answer press of each helper.

    A schedule can repeat or drop an element, so a driver repeats a request on each element while it waits. A request
    of a driver counts one time until an element of that driver holds no request or a different one.
    """

    def __init__(self) -> None:
        self.waiting: WaitingHelp | None = None
        self.result: HelpResult | None = None
        self._presses: dict[str, AnswerPress] = {}
        self._requests: dict[str, Help | None] = {}

    def take_request(self, driver: str, request: Help | None) -> Help | None:
        """Return the request of ``driver`` when it starts to wait, and keep it with the next number in ``waiting``. The
        same request on the last element of ``driver`` is a repeat."""
        repeat = request == self._requests.get(driver)
        self._requests[driver] = request
        if request is None or repeat or self.waiting is not None:
            return None
        self.waiting = WaitingHelp(request=request, n=1 if self.result is None else self.result.n + 1)
        return request

    def _end(self, outcome: HelpOutcome, answer: HelpAnswer | None) -> HelpResult | None:
        if self.waiting is None:
            return None
        self.result = HelpResult(request=self.waiting.request, outcome=outcome, answer=answer, n=self.waiting.n)
        self.waiting = None
        return self.result

    def take_answer(self, helper: str, press: AnswerPress | None) -> HelpResult | None:
        """End the request that waits at a press of ``helper`` that is new for it and names the request. Any other new
        press ends nothing and is used up."""
        if press is None or press == self._presses.get(helper):
            return None
        self._presses[helper] = press
        if self.waiting is None or press.n != self.waiting.n:
            return None
        return self._end(HelpOutcome.ANSWERED, press.answer)

    def hand_back(self) -> HelpResult | None:
        """End the request that waits, because the manager drove and handed back."""
        return self._end(HelpOutcome.HANDED_BACK, None)

    def withdraw(self, n: int) -> HelpResult | None:
        """End the request that waits when ``n`` is its number, because its base withdrew it. A withdraw of another
        request ends nothing."""
        if self.waiting is None or self.waiting.n != n:
            return None
        return self._end(HelpOutcome.WITHDRAWN, None)
