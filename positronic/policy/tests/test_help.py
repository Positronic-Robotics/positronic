import pytest
from pydantic import ValidationError

from positronic.policy import keys
from positronic.policy.dagger import BASE, MANAGER
from positronic.policy.help import (
    AnswerPress,
    Help,
    HelpAnswer,
    HelpKind,
    HelpOutcome,
    HelpResult,
    Requests,
    WaitingHelp,
    Withdraw,
)

REQUEST = Help(kind=HelpKind.APPROVE, reason='Is the cup in the gripper?')
PRESS = AnswerPress(answer=HelpAnswer.YES, time=3, n=1)
WITHDRAW = Withdraw(n=1)
FIRST = WaitingHelp(request=REQUEST, n=1)


@pytest.mark.parametrize(('value', 'field'), [(REQUEST, keys.HELP), (PRESS, keys.ANSWER), (WITHDRAW, keys.WITHDRAW)])
def test_a_value_goes_into_its_reserved_field_as_json_and_comes_back_out(value, field):
    commands = {'motor': 1, **value.to_commands()}
    assert commands[field] == value.model_dump(mode='json')
    assert type(value).from_commands(commands) == (value, {'motor': 1})


def test_commands_with_no_reserved_field_give_no_value_and_stay_as_they_are():
    assert Help.from_commands({'motor': 1}) == (None, {'motor': 1})


def test_a_request_with_an_unknown_kind_is_refused():
    with pytest.raises(ValidationError):
        Help.from_commands({keys.HELP: {'kind': 'pray', 'reason': 'x'}})


@pytest.mark.parametrize(
    ('value_type', 'field'), [(Help, keys.HELP), (AnswerPress, keys.ANSWER), (Withdraw, keys.WITHDRAW)]
)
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
    with pytest.raises(ValidationError):
        HelpResult(request=REQUEST, outcome=HelpOutcome.WITHDRAWN, answer=HelpAnswer.YES, n=1)


TAKEOVER = Help(kind=HelpKind.TAKEOVER, reason='The cup slipped')


def test_a_request_that_repeats_on_five_elements_starts_to_wait_one_time():
    requests = Requests()
    assert [requests.take_request(BASE, REQUEST) for _ in range(5)] == [REQUEST, None, None, None, None]
    assert requests.waiting == FIRST


def test_a_new_answer_press_ends_the_request_and_the_same_press_again_ends_nothing():
    requests = Requests()
    requests.take_request(BASE, REQUEST)
    result = requests.take_answer(MANAGER, PRESS)
    assert result == HelpResult(request=REQUEST, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    assert requests.waiting is None and requests.result == result
    requests.take_request(BASE, None)
    requests.take_request(BASE, REQUEST)
    assert requests.take_answer(MANAGER, PRESS) is None and requests.waiting == WaitingHelp(request=REQUEST, n=2)


def test_the_repeat_of_an_answered_request_does_not_start_a_new_one():
    requests = Requests()
    requests.take_request(BASE, REQUEST)
    requests.take_answer(MANAGER, PRESS)
    assert requests.take_request(BASE, REQUEST) is None and requests.waiting is None


def test_the_same_request_after_an_element_with_no_request_starts_again():
    requests = Requests()
    requests.take_request(BASE, REQUEST)
    requests.take_answer(MANAGER, PRESS)
    requests.take_request(BASE, None)
    assert requests.take_request(BASE, REQUEST) == REQUEST


def test_a_press_while_no_request_waits_ends_nothing_and_does_not_end_a_later_request():
    requests = Requests()
    assert requests.take_answer(MANAGER, PRESS) is None
    requests.take_request(BASE, REQUEST)
    assert requests.take_answer(MANAGER, PRESS) is None and requests.waiting == FIRST


def test_a_late_press_for_a_request_that_ended_does_not_end_the_next_request_and_a_press_for_it_does():
    requests = Requests()
    requests.take_request(BASE, REQUEST)
    requests.hand_back()
    requests.take_request(BASE, None)
    requests.take_request(BASE, REQUEST)
    assert requests.take_answer(MANAGER, PRESS) is None and requests.waiting == WaitingHelp(request=REQUEST, n=2)
    result = requests.take_answer(MANAGER, AnswerPress(answer=HelpAnswer.NO, time=4, n=2))
    assert result == HelpResult(request=REQUEST, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.NO, n=2)


def test_a_press_of_one_helper_does_not_hide_the_same_press_of_another_helper():
    requests = Requests()
    assert requests.take_answer('person', PRESS) is None
    requests.take_request(BASE, REQUEST)
    result = requests.take_answer('coach', PRESS)
    assert result == HelpResult(request=REQUEST, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)


def test_the_same_request_of_another_driver_after_an_answer_starts_to_wait():
    requests = Requests()
    requests.take_request('model', REQUEST)
    requests.take_answer(MANAGER, PRESS)
    assert requests.take_request('model', REQUEST) is None
    assert requests.take_request('program', REQUEST) == REQUEST


def test_a_different_request_while_one_waits_is_not_taken():
    requests = Requests()
    requests.take_request(BASE, REQUEST)
    assert requests.take_request(BASE, TAKEOVER) is None and requests.waiting == FIRST


def test_a_hand_back_ends_the_request_and_the_count_grows_with_each_result():
    requests = Requests()
    assert requests.hand_back() is None
    requests.take_request(BASE, REQUEST)
    requests.take_answer(MANAGER, PRESS)
    requests.take_request(BASE, TAKEOVER)
    result = requests.hand_back()
    assert result == HelpResult(request=TAKEOVER, outcome=HelpOutcome.HANDED_BACK, n=2)


def test_a_withdraw_ends_the_request_with_its_number_and_a_withdraw_with_another_number_ends_nothing():
    requests = Requests()
    assert requests.withdraw(1) is None
    requests.take_request(BASE, REQUEST)
    requests.take_answer(MANAGER, PRESS)
    requests.take_request(BASE, TAKEOVER)
    assert requests.withdraw(1) is None and requests.waiting == WaitingHelp(request=TAKEOVER, n=2)
    result = requests.withdraw(2)
    assert result == HelpResult(request=TAKEOVER, outcome=HelpOutcome.WITHDRAWN, n=2)
    assert requests.waiting is None and requests.result == result
    assert requests.withdraw(2) is None and requests.result == result
