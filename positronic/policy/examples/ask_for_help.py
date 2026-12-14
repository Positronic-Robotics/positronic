"""A base in `Dagger` asks a person for help three times, and prints the record of each step.

    uv run --locked python positronic/policy/examples/ask_for_help.py

The base calls `Move`, asks a question, calls `Move` again, asks the person to take control, and calls `Move` a last
time, with the routines of `positronic.policy.routines`. `ask` and `OperatorControl` send a `Help` in the commands
until the base observes the result. While the request waits, the rig gets no commands and the record names the source
`none`. The person presses yes on the question. On the request to take control, the person takes over for two steps
and hands back. Then `OperatorControl` asks whether the task is done, and the person presses yes. The person reads the
request from a frame request and sends the press in a frame element through `HelpFields`, the codec of the teleop
service.

Each press names the number `n` of the request that it answers. A late second press for the first request comes on the
first step of the second request, as a frame reply that was on its way. It ends nothing, and the rig holds.
"""

from contextlib import closing

from positronic.eval import InferenceCharge
from positronic.policy.base import Policy, PolicyEnd, PolicyRun, Runtime, Step
from positronic.policy.control import CONTROL_HELP, CONTROL_HELP_ANSWER, CONTROL_SOURCE, CONTROL_WAITING_HELP
from positronic.policy.dagger import BASE, Dagger
from positronic.policy.executor import Executor
from positronic.policy.help import AnswerPress, Help, HelpAnswer, HelpKind, HelpResult, WaitingHelp
from positronic.policy.keys import CALL
from positronic.policy.routines import OperatorControl, ask, run_policy
from positronic.teleop.protocol import HelpFields

QUESTION = 'Is the cup in the gripper?'
INSTRUCTION = 'Put the cup in the gripper'
FRAME = HelpFields()


class Move(Policy):
    """Send the joint target once, and end."""

    def __init__(self, joint: float) -> None:
        self.joint = joint

    def run(self, runtime: Runtime) -> PolicyRun:
        yield
        yield Step({'joint': self.joint}, 10)
        return PolicyEnd.COMPLETE


class Base(Policy):
    """Move, ask ``QUESTION``, move, ask the person to take control and do ``INSTRUCTION``, move."""

    def run(self, runtime: Runtime) -> PolicyRun:
        obs = yield
        _, obs = yield from run_policy(runtime, Move(0.0), obs)
        _, obs = yield from ask(runtime, QUESTION, obs)
        _, obs = yield from run_policy(runtime, Move(0.5), obs)
        _, obs = yield from run_policy(runtime, OperatorControl(), obs, instruction=INSTRUCTION)
        _, obs = yield from run_policy(runtime, Move(0.9), obs)
        return PolicyEnd.COMPLETE


class Person(Policy):
    """Press yes on an ``approve`` request. On a ``takeover`` request, press yes for the first request late, then drive
    two steps and hand back."""

    def run(self, runtime):
        obs, driven, late = (yield), 0, False
        while True:
            field = FRAME.encode(dict(obs)).get(CONTROL_WAITING_HELP)
            waiting = None if field is None else WaitingHelp.model_validate_json(field)
            if waiting is not None and waiting.request.kind is HelpKind.APPROVE:
                element = AnswerPress(answer=HelpAnswer.YES, time=1, n=waiting.n).to_commands()
                obs = yield Step(FRAME.decode(element), 10)
            elif waiting is not None and not late:
                late, element = True, AnswerPress(answer=HelpAnswer.YES, time=2, n=1).to_commands()
                obs = yield Step(FRAME.decode(element), 10)
            elif waiting is not None and driven < 2:
                driven += 1
                obs = yield Step({'joint': 1.0 + 0.1 * driven}, 10)
            else:
                obs = yield Step({}, 10)


def main() -> list[Step | None]:
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)) as runtime:
        with closing(runtime.start(Dagger(Base(), Person()))) as run:
            steps = [run.send({}) for _ in range(15)]
    for i, step in enumerate(steps, start=1):
        assert step is not None
        record = f' | {step.outputs[f"{BASE}.{CALL}"]}'
        if CONTROL_HELP in step.outputs:
            record += f' | asks {Help.model_validate_json(step.outputs[CONTROL_HELP]).kind}'
        if CONTROL_HELP_ANSWER in step.outputs:
            record += f' | ends {HelpResult.model_validate_json(step.outputs[CONTROL_HELP_ANSWER]).outcome}'
        print(f'step {i}: {step.outputs[CONTROL_SOURCE]} {dict(step.commands)}{record}')
    return steps


if __name__ == '__main__':
    main()
