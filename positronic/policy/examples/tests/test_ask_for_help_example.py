"""`ask_for_help.py` runs, and its record shows the calls, the hold, the answer, the late press, the takeover, the
hand back and the yes to `DONE`."""

import runpy
from pathlib import Path

from positronic.policy.control import CONTROL_HELP, CONTROL_HELP_ANSWER, CONTROL_SOURCE, NO_SOURCE
from positronic.policy.dagger import BASE, MANAGER
from positronic.policy.help import Help, HelpAnswer, HelpKind, HelpOutcome, HelpResult
from positronic.policy.keys import CALL

SCRIPT = Path(__file__).resolve().parents[1] / 'ask_for_help.py'
APPROVE = Help(kind=HelpKind.APPROVE, reason='Is the cup in the gripper?')
TAKEOVER = Help(kind=HelpKind.TAKEOVER, reason='Put the cup in the gripper')
DONE = Help(kind=HelpKind.APPROVE, reason='Done? Put the cup in the gripper')


def test_the_rig_holds_while_each_request_waits_also_at_a_late_press_and_the_record_has_each_request_and_result():
    steps = runpy.run_path(str(SCRIPT))['main']()
    outputs = [step.outputs for step in steps]
    answered = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    handed_back = HelpResult(request=TAKEOVER, outcome=HelpOutcome.HANDED_BACK, n=2)
    done = HelpResult(request=DONE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=3)
    assert [dict(step.commands) for step in steps] == [
        {'joint': 0.0},
        *[{}] * 3,
        {'joint': 0.5},
        *[{}] * 3,
        {'joint': 1.1},
        {'joint': 1.2},
        *[{}] * 4,
        {'joint': 0.9},
    ]
    assert [output[f'{BASE}.{CALL}'] for output in outputs] == [
        'move#1',
        *['operator_answer#1'] * 3,
        'move#2',
        *['operator_control#1'] * 9,
        'move#3',
    ]
    # The rig holds while each request waits, also on the step of the late press.
    assert [output[CONTROL_SOURCE] for output in outputs] == [
        *[BASE] * 2,
        NO_SOURCE,
        *[BASE] * 3,
        *[NO_SOURCE] * 2,
        *[MANAGER] * 2,
        *[BASE] * 2,
        NO_SOURCE,
        *[BASE] * 2,
    ]
    assert [Help.model_validate_json(output[CONTROL_HELP]) for output in outputs if CONTROL_HELP in output] == [
        APPROVE,
        TAKEOVER,
        DONE,
    ]
    results = [
        HelpResult.model_validate_json(output[CONTROL_HELP_ANSWER])
        for output in outputs
        if CONTROL_HELP_ANSWER in output
    ]
    assert results == [answered, handed_back, done]
