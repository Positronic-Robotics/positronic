import pytest
from pydantic import ValidationError

from positronic.policy import keys
from positronic.policy.help import AnswerPress, Help, HelpAnswer, HelpKind, HelpOutcome, HelpResult

REQUEST = Help(kind=HelpKind.APPROVE, reason='Is the cup in the gripper?')
PRESS = AnswerPress(answer=HelpAnswer.YES, time=3)


@pytest.mark.parametrize(('value', 'field'), [(REQUEST, keys.HELP), (PRESS, keys.ANSWER)])
def test_a_value_goes_into_its_reserved_field_as_json_and_comes_back_out(value, field):
    commands = {'motor': 1, **value.to_commands()}
    assert commands[field] == value.model_dump(mode='json')
    assert type(value).from_commands(commands) == (value, {'motor': 1})


def test_commands_with_no_reserved_field_give_no_value_and_stay_as_they_are():
    assert Help.from_commands({'motor': 1}) == (None, {'motor': 1})


def test_a_request_with_an_unknown_kind_is_refused():
    with pytest.raises(ValidationError):
        Help.from_commands({keys.HELP: {'kind': 'pray', 'reason': 'x'}})


@pytest.mark.parametrize(('value_type', 'field'), [(Help, keys.HELP), (AnswerPress, keys.ANSWER)])
def test_a_reserved_field_that_holds_none_is_refused(value_type, field):
    with pytest.raises(ValidationError):
        value_type.from_commands({'motor': 1, field: None})


def test_only_an_answered_result_has_an_answer():
    HelpResult(request=REQUEST, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.NO, n=1)
    HelpResult(request=REQUEST, outcome=HelpOutcome.HANDED_BACK, n=2)
    with pytest.raises(ValidationError):
        HelpResult(request=REQUEST, outcome=HelpOutcome.ANSWERED, n=1)
    with pytest.raises(ValidationError):
        HelpResult(request=REQUEST, outcome=HelpOutcome.HANDED_BACK, answer=HelpAnswer.YES, n=1)
