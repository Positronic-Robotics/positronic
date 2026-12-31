"""`ask_for_help.py` runs, and its record shows the hold, the answer, the late press, the takeover and the hand back."""

import runpy
from pathlib import Path

from positronic.policy.base import At, Step
from positronic.policy.control import CONTROL_HELP, CONTROL_HELP_ANSWER, CONTROL_SOURCE, NO_SOURCE
from positronic.policy.dagger import BASE, MANAGER
from positronic.policy.help import Help, HelpAnswer, HelpKind, HelpOutcome, HelpResult

SCRIPT = Path(__file__).resolve().parents[1] / 'ask_for_help.py'
APPROVE = Help(kind=HelpKind.APPROVE, reason='Is the cup in the gripper?')
TAKEOVER = Help(kind=HelpKind.TAKEOVER, reason='The cup slipped')


def test_the_rig_holds_while_each_request_waits_also_at_a_late_press_and_the_record_has_each_request_and_result(capsys):
    steps = runpy.run_path(str(SCRIPT))['main']()
    answered = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    handed_back = HelpResult(request=TAKEOVER, outcome=HelpOutcome.HANDED_BACK, n=2)
    assert steps == [
        Step({'joint': 0.0}, At(10), {CONTROL_SOURCE: BASE}),
        Step({}, At(10), {CONTROL_SOURCE: NO_SOURCE, CONTROL_HELP: APPROVE.model_dump_json()}),
        Step({}, At(10), {CONTROL_SOURCE: BASE, CONTROL_HELP_ANSWER: answered.model_dump_json()}),
        Step({'joint': 0.5}, At(10), {CONTROL_SOURCE: BASE}),
        Step({}, At(10), {CONTROL_SOURCE: NO_SOURCE, CONTROL_HELP: TAKEOVER.model_dump_json()}),
        Step({}, At(10), {CONTROL_SOURCE: NO_SOURCE}),
        Step({'joint': 1.1}, At(10), {CONTROL_SOURCE: MANAGER}),
        Step({'joint': 1.2}, At(10), {CONTROL_SOURCE: MANAGER}),
        Step({}, At(10), {CONTROL_SOURCE: BASE, CONTROL_HELP_ANSWER: handed_back.model_dump_json()}),
        Step({'joint': 0.9}, At(10), {CONTROL_SOURCE: BASE}),
    ]
    assert capsys.readouterr().out.splitlines() == [
        "step 1: base {'joint': 0.0}",
        'step 2: none {} | asks approve',
        'step 3: base {} | ends answered',
        "step 4: base {'joint': 0.5}",
        'step 5: none {} | asks takeover',
        'step 6: none {}',
        "step 7: manager {'joint': 1.1}",
        "step 8: manager {'joint': 1.2}",
        'step 9: base {} | ends handed_back',
        "step 10: base {'joint': 0.9}",
    ]
