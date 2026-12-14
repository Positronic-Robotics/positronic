"""Routines for a policy made of calls: run a policy, wait for a submitted function, and ask a question.

Each routine is a generator that the policy runs with ``yield from``. It returns its result and the observation that it
ended on, which no step has answered yet. ``docs/routines.md`` shows the use.
"""

from collections.abc import Generator, Mapping
from contextlib import ExitStack, closing
from typing import Any, TypeVar

from attr import evolve
from typing_extensions import TypeAliasType

from positronic import keys as signal_keys
from positronic import telemetry
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.policy import keys
from positronic.policy.base import Answer, Obs, PolicyEnd, Processor, ProcessorRun, Runtime, Step
from positronic.policy.codecs.geometry import refuse_unstated_pose_commands
from positronic.policy.control import CONTROL_HAS_HELPER, CONTROL_LAST_HELP_ANSWER, CONTROL_WAITING_HELP, source_outputs
from positronic.policy.executor import Executor
from positronic.policy.help import Help, HelpAnswer, HelpKind, HelpOutcome, HelpResult, WaitingHelp, Withdraw
from positronic.policy.keys import CALL
from positronic.policy.needs import Needs, UnmetNeeds, joined_needs_entry, needs_entry
from positronic.policy.selector import ChildRuntime
from positronic.utils import check_finite_positive, merge_compatible
from positronic.utils.lazy import OverlayMapping

T = TypeVar('T')
# A generator that sends steps until it has a result. It returns the result and the observation that it ended on.
Until = TypeAliasType('Until', Generator[Step, Obs, tuple[T, Obs]], type_params=(T,))
# A step with no commands asks for the next step within this time. A ready answer runs the policy sooner.
HOLD_NS = 100_000_000
# A call name goes into the call tag, the output names and the metadata names, so it holds none of their separators.
_SEPARATORS = ('.', '#', '/')


def _caller(runtime: Runtime) -> ChildRuntime | Executor:
    """The runtime of the policy that makes a call: of a source, of a call, or of the episode."""
    if not isinstance(runtime, ChildRuntime | Executor):
        raise TypeError(f'run_policy needs the runtime of an episode, a source or a call, not {type(runtime).__name__}')
    return runtime


def _check_start(caller: ChildRuntime | Executor, name: str, child: ChildRuntime, obs: Obs) -> None:
    """Check the needs and the frames that the call states, at its first observation (``docs/routines.md``)."""
    observed = [key for key in child.frames if key.endswith(signal_keys.EE_POSE_SUFFIX)]
    if missing := [key for key in (*child.needs.observations, *observed) if key not in obs]:
        raise UnmetNeeds(f'The call {name} needs the observations {missing}, and the run does not give them')
    if unstated := sorted(key for key, frame in child.frames.items() if caller.frames.get(key) != frame):
        raise ValueError(
            f'The call {name} states the {EE_FRAMES} of {unstated}, and its caller does not state the same frames'
        )


def _checked_name(name: str) -> str:
    if not name or any(separator in name for separator in _SEPARATORS):
        raise ValueError(f'{name!r} is not a call name: it must be one word with none of {_SEPARATORS}')
    return name


def _call_outputs(tag: str, name: str, outputs: Mapping[str, Any]) -> dict[str, Any]:
    """The outputs of a step of the call ``tag``: the tag, joined with the tag of a call inside it, and the other
    outputs under f'{name}.'."""
    own = {key: value for key, value in outputs.items() if key != CALL}
    return {CALL: f'{tag}/{outputs[CALL]}' if CALL in outputs else tag, **source_outputs(name, own)}


def run_policy(
    runtime: Runtime,
    policy: Processor[Obs, Step, T],
    obs: Obs,
    /,
    *args: Any,
    name: str | None = None,
    instruction: str | None = None,
    **kwargs: Any,
) -> Until[T]:
    """Run ``policy`` as a call that observes ``instruction`` as its task, and return what it returned."""
    name = _checked_name(telemetry.component_name(policy) if name is None else name)
    caller = _caller(runtime)
    caller.calls[name] += 1
    tag = f'{name}#{caller.calls[name]}'
    task = {} if instruction is None else {signal_keys.TASK: instruction}
    with ExitStack() as runs:
        # The workers close first, so no function of the policy runs after its run closes.
        with closing(ChildRuntime(runtime, name, policy.meta())) as child:
            run = runs.enter_context(closing(child.start(policy, *args, **kwargs)))
            _check_start(caller, name, child, OverlayMapping(obs, add=task))
            while True:
                try:
                    step = run.send(OverlayMapping(obs, add=task))
                except StopIteration as end:
                    return end.value, obs
                if step is None:
                    raise TypeError(f'The call {name} yielded no Step for an observation')
                refuse_unstated_pose_commands(step.commands, child.frames.keys())
                obs = yield Step(step.commands, step.resume_at_ns, _call_outputs(tag, name, step.outputs))


def wait_for(runtime: Runtime, answer: Answer[T], obs: Obs) -> Until[T]:
    """Hold the rig until ``answer`` is done, and return its result. A function that raises raises here."""
    while not answer.done():
        obs = yield Step({}, runtime.time_ns + HOLD_NS)
    return answer.result(), obs


def _last_result(obs: Obs) -> HelpResult | None:
    value = obs.get(CONTROL_LAST_HELP_ANSWER)
    return None if value is None else HelpResult.model_validate_json(value)


def _waiting(obs: Obs) -> WaitingHelp | None:
    value = obs.get(CONTROL_WAITING_HELP)
    return None if value is None else WaitingHelp.model_validate_json(value)


def _request_help(runtime: Runtime, request: Help, obs: Obs) -> Until[HelpResult | None]:
    """Send ``request`` after one step with no request, until its result arrives, and return the result."""
    if not obs.get(CONTROL_HAS_HELPER):
        return None, obs
    before = _last_result(obs)
    while True:
        obs = yield Step({}, runtime.time_ns)
        while (result := _last_result(obs)) is None or (before is not None and result.n <= before.n):
            obs = yield Step(request.to_commands(), runtime.time_ns + HOLD_NS)
        if result.request == request:
            return result, obs
        before = result


def _withdraw(runtime: Runtime, requests: list[Help], obs: Obs, *, sent: bool) -> Generator[Step, Obs, None]:
    """Withdraw each of ``requests`` that waits, until none waits. ``sent`` tells that the last step held a request, so
    one step holds for an observation that does not show it yet."""
    while True:
        waiting = _waiting(obs)
        if waiting is not None and waiting.request in requests:
            commands = Withdraw(n=waiting.n).to_commands()
        elif sent:
            # A served policy can see the rig one step late, so the request that it sent may not show yet.
            commands = {}
        else:
            return
        sent = False
        obs = yield Step(commands, runtime.time_ns + HOLD_NS)


class OperatorAnswer(Processor[Obs, Step, bool | None]):
    """Ask the operator ``question`` with a ``Help`` of kind ``APPROVE``, and return ``True`` for yes, ``False`` for no
    or ``None`` for no answer. It returns ``None`` at once when the run has no operator."""

    def run(self, runtime: Runtime, question: str) -> ProcessorRun[Obs, Step, bool | None]:
        obs = yield
        result, _ = yield from _request_help(runtime, Help(kind=HelpKind.APPROVE, reason=question), obs)
        if result is None or result.answer is None:
            return None
        return result.answer is HelpAnswer.YES


class OperatorControl(Processor[Obs, Step, bool | None]):
    """Ask the operator to take control for the task, and after each hand back ask whether the task is done. A no asks
    the operator to take control again. Return ``True`` for yes, else ``None``."""

    def run(self, runtime: Runtime) -> ProcessorRun[Obs, Step, bool | None]:
        obs = yield
        instruction = obs.get(signal_keys.TASK)
        if not isinstance(instruction, str) or not instruction:
            raise ValueError('OperatorControl needs a task: run it with run_policy(..., instruction=...)')
        takeover = Help(kind=HelpKind.TAKEOVER, reason=instruction)
        done = Help(kind=HelpKind.APPROVE, reason=f'Done? {instruction}')
        request = takeover
        while True:
            result, obs = yield from _request_help(runtime, request, obs)
            if result is None:
                return None
            if result.outcome is HelpOutcome.HANDED_BACK:
                request = done
            elif request is takeover or result.answer is None:
                return None
            elif result.answer is HelpAnswer.YES:
                return True
            else:
                request = takeover


def ask(
    runtime: Runtime, question: str, obs: Obs, *, by: Processor[Obs, Step, Any] | None = None, name: str | None = None
) -> Until[bool | None]:
    """Ask ``question`` by ``by``, ``OperatorAnswer()`` when not given, and return ``True``, ``False`` or ``None``."""
    answer, obs = yield from run_policy(runtime, OperatorAnswer() if by is None else by, obs, question, name=name)
    if answer is None or answer is PolicyEnd.GIVE_UP:
        return None, obs
    if not isinstance(answer, bool):
        raise TypeError(f'The call that answers a question returned {answer!r}, which is not a bool')
    return answer, obs


class WithTimeout(Processor[Obs, Step, Any]):
    """End the inner run of ``Sequential(WithTimeout(seconds), policy)`` once ``seconds`` of episode time have passed
    since its first observation.

    After the limit, it passes on only the ``Help`` of each step that holds one, with a ``Withdraw`` while a request of
    the inner run waits, and returns what the inner run returns. At the first step with no ``Help``, it closes the
    inner run, drops that step, withdraws the request of the run that waits, and returns ``GIVE_UP``. Around a policy
    that pauses while the rig holds, it does not withdraw (``docs/routines.md``, Limits).
    """

    def __init__(self, seconds: float) -> None:
        check_finite_positive(seconds, 'seconds')
        self.seconds = seconds

    def run(self, runtime: Runtime, inner: ProcessorRun[Obs, Step, Any]) -> ProcessorRun[Obs, Step, Any]:
        obs = yield
        deadline_ns = runtime.time_ns + round(self.seconds * 1e9)
        requests: list[Help] = []  # The requests that the steps of the inner run held.
        sent = False  # The last step held a request.
        while True:
            try:
                step = inner.send(obs)
            except StopIteration as end:
                return end.value
            if step is None:
                raise TypeError('The inner run yielded no Step for an observation')
            asked, _ = Help.from_commands(step.commands)
            if asked is not None and asked not in requests:
                requests.append(asked)
            if runtime.time_ns < deadline_ns:
                step = evolve(step, resume_at_ns=min(step.resume_at_ns, deadline_ns))
            elif asked is None:
                break
            else:
                # No motion passes on with the withdraw: the selector ends the hold when it takes the withdraw.
                commands = asked.to_commands()
                if (waiting := _waiting(obs)) is not None and waiting.request in requests:
                    commands |= Withdraw(n=waiting.n).to_commands()
                step = evolve(step, commands=commands)
            sent = asked is not None
            obs = yield step
        inner.close()
        yield from _withdraw(runtime, requests, obs, sent=sent)
        return PolicyEnd.GIVE_UP


# The entries of meta() that are not calls, so no call has these names.
_OWN_ENTRIES = frozenset({keys.NEEDS, keys.TYPE, EE_FRAMES})


def joined_meta(own: Needs, **calls: Processor[Obs, Step, Any]) -> dict[str, Any]:
    """The ``meta()`` of a policy that runs ``calls``: ``own`` joined with the needs and the frames of the calls."""
    for name in calls:
        _checked_name(name)
    if bad := sorted(calls.keys() & _OWN_ENTRIES):
        raise ValueError(f'A call name is an entry of meta(): {bad}')
    metas = {name: policy.meta() for name, policy in calls.items()}
    frames: dict[str, Any] = {}
    for meta in metas.values():
        frames = merge_compatible(frames, meta.get(EE_FRAMES, {}), EE_FRAMES)
    needs = joined_needs_entry(needs_entry(own), *metas.values())
    return {**needs, **({EE_FRAMES: frames} if frames else {}), **metas}
