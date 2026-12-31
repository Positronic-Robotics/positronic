"""A base in `Dagger` asks a person for help two times, and prints the record of each step.

    uv run --locked python positronic/policy/examples/ask_for_help.py

The base asks with a `Help` in its commands, and repeats the request until it observes the result. While the request
waits, the rig gets no commands and the record names the source `none`. The person presses yes on the first request.
On the second request, the person takes over for two steps and hands back. The person reads the request from a frame
request and sends the press in a frame element through `HelpFields`, the codec of the teleop service.

Each press names the number `n` of the request that it answers. A late second press for the first request comes on the
first step of the second request, as a frame reply that was on its way. It ends nothing, and the rig holds.
"""

from contextlib import closing

from positronic.eval import InferenceCharge
from positronic.policy.base import At, Capabilities, Policy, PolicyEnd, Step, prepare
from positronic.policy.control import (
    CONTROL_HELP,
    CONTROL_HELP_ANSWER,
    CONTROL_LAST_HELP_ANSWER,
    CONTROL_SOURCE,
    CONTROL_WAITING_HELP,
)
from positronic.policy.dagger import Dagger
from positronic.policy.executor import Executor
from positronic.policy.help import AnswerPress, Help, HelpAnswer, HelpKind, HelpResult, WaitingHelp
from positronic.teleop.protocol import HelpFields

APPROVE = Help(kind=HelpKind.APPROVE, reason='Is the cup in the gripper?')
TAKEOVER = Help(kind=HelpKind.TAKEOVER, reason='The cup slipped')
FRAME = HelpFields()


def results(obs) -> int:
    """The number of help results that the base observes."""
    seen = obs.get(CONTROL_LAST_HELP_ANSWER)
    return 0 if seen is None else HelpResult.model_validate_json(seen).n


class Base(Policy):
    """Move, ask ``APPROVE``, move, ask ``TAKEOVER``, move. Repeat each request until its result arrives."""

    def run(self, runtime, capabilities: Capabilities):
        obs = yield
        obs = yield Step({'joint': 0.0}, At(10))
        for n, (request, joint) in enumerate(((APPROVE, 0.5), (TAKEOVER, 0.9)), start=1):
            while results(obs) < n:
                obs = yield Step(request.to_commands(), At(10))
            obs = yield Step({'joint': joint}, At(10))
        return PolicyEnd.COMPLETE


class Person(Policy):
    """Press yes on an ``approve`` request. On a ``takeover`` request, press yes for the first request late, then drive
    two steps and hand back."""

    def run(self, runtime, capabilities: Capabilities):
        obs, driven, late = (yield), 0, False
        while True:
            field = FRAME.encode(dict(obs)).get(CONTROL_WAITING_HELP)
            waiting = None if field is None else WaitingHelp.model_validate_json(field)
            if waiting is not None and waiting.request.kind is HelpKind.APPROVE:
                element = AnswerPress(answer=HelpAnswer.YES, time=1, n=waiting.n).to_commands()
                obs = yield Step(FRAME.decode(element), At(10))
            elif waiting is not None and not late:
                late, element = True, AnswerPress(answer=HelpAnswer.YES, time=2, n=1).to_commands()
                obs = yield Step(FRAME.decode(element), At(10))
            elif waiting is not None and driven < 2:
                driven += 1
                obs = yield Step({'joint': 1.0 + 0.1 * driven}, At(10))
            else:
                obs = yield Step({}, At(10))


def main() -> list[Step]:
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(Dagger(Base(), Person()).run(runtime, Capabilities())) as run:
            steps = [run.send(runtime.start_resumption()) for _ in range(10)]
    for i, step in enumerate(steps, start=1):
        record = ''
        if CONTROL_HELP in step.outputs:
            record = f' | asks {Help.model_validate_json(step.outputs[CONTROL_HELP]).kind}'
        if CONTROL_HELP_ANSWER in step.outputs:
            record += f' | ends {HelpResult.model_validate_json(step.outputs[CONTROL_HELP_ANSWER]).outcome}'
        print(f'step {i}: {step.outputs[CONTROL_SOURCE]} {dict(step.commands)}{record}')
    return steps


if __name__ == '__main__':
    main()
