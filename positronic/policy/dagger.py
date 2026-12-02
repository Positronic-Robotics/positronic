"""Whole-robot selection between a base policy and an intervening manager."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from enum import StrEnum
from functools import partial
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry, parse_ee_frames
from positronic.policy import keys
from positronic.policy.base import Obs, Policy, PolicyEnd, PolicyRun, Runtime, Step
from positronic.policy.executor import ExecutionRuntime
from positronic.policy.harness import policy_end, refuse_unstated_pose_commands
from positronic.utils import merge_compatible
from positronic.utils.lazy import OverlayMapping


class _ChildRuntime(ExecutionRuntime):
    """Keep one child's metadata under its role and expose its declared pose frames."""

    def __init__(self, runtime: Runtime, role: 'Dagger.Role', meta: dict[str, Any]):
        super().__init__(runtime)
        self._role = role
        self.frames = ee_frames(meta)

    def set_metadata(self, name: str, value: Any) -> None:
        if name == EE_FRAMES:
            # TODO: Revisit this metadata merge if each pose carries its own frame.
            self.frames = merge_compatible(self.frames, parse_ee_frames(value))
        super().set_metadata(f'{self._role.value}.{name}', value)

    def advance(self, run: PolicyRun, withheld: frozenset[str], obs: Obs, dagger: dict[str, Any]) -> Step | PolicyEnd:
        try:
            step = run.send(OverlayMapping(obs, add={keys.DAGGER: dagger}, remove=withheld))
        except StopIteration as end:
            return policy_end(end)
        if step is None:
            raise TypeError('A child policy must yield a Step for each observation')
        refuse_unstated_pose_commands(step.commands, self.frames.keys())
        return step


class _Value(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')


class HelpKind(StrEnum):
    TAKEOVER = 'takeover'
    APPROVE = 'approve'


class Help(_Value):
    """A help request of the base. ``cause`` is the text that the person sees."""

    kind: HelpKind
    cause: str


class HelpAnswer(StrEnum):
    YES = 'yes'
    NO = 'no'


class ManagerAnswer(_Value):
    """The last answer press of the manager. A new ``time`` is a new press."""

    answer: HelpAnswer
    time: int


class HelpOutcome(StrEnum):
    """How a help request ended: the manager answered it, or drove and handed back."""

    ANSWERED = 'answered'
    HANDED_BACK = 'handed_back'


class HelpResult(_Value):
    """The last result that the base got. ``n`` counts the results of the episode."""

    request: Help
    outcome: HelpOutcome
    answer: HelpAnswer | None = None
    n: int = Field(ge=1)


class DaggerObservation(_Value):
    """The ``DAGGER`` observation of a child: the policy that drives, the help request that waits, and the last result
    of the base. The manager runs first, so it sees the policy that drove the last step."""

    active_policy: 'Dagger.Role | None'
    help: Help | None
    help_answer: HelpResult | None


class _HelpState:
    """The help request of the base that waits, the last result of the base, and the last answer press of the manager.
    ``take_answer`` and ``take_request`` return the outputs to record."""

    def __init__(self) -> None:
        self.waiting: Help | None = None
        self.result: HelpResult | None = None
        self._press: ManagerAnswer | None = None

    def observation(self, active_policy: 'Dagger.Role | None') -> dict[str, Any]:
        seen = DaggerObservation(active_policy=active_policy, help=self.waiting, help_answer=self.result)
        return seen.model_dump(mode='json')

    def take_answer(self, value: Any, handed_back: bool) -> dict[str, Any]:
        """End the waiting request at a new answer press or a hand back. A press while no request waits is spent."""
        press = None if value is None else ManagerAnswer.model_validate(value)
        new = press if press is not None and press != self._press else None
        if press is not None:
            self._press = press
        if self.waiting is None or (new is None and not handed_back):
            return {}
        outcome = HelpOutcome.HANDED_BACK if new is None else HelpOutcome.ANSWERED
        answer = None if new is None else new.answer
        n = 1 if self.result is None else self.result.n + 1
        self.result = HelpResult(request=self.waiting, outcome=outcome, answer=answer, n=n)
        self.waiting = None
        return {keys.DAGGER_HELP_ANSWER: self.result.model_dump_json()}

    def take_request(self, request: Any) -> dict[str, Any]:
        if request is None or self.waiting is not None:
            return {}
        self.waiting = Help.model_validate(request)
        return {keys.DAGGER_HELP: self.waiting.model_dump_json()}


class Dagger(Policy):
    """Run both policies on each observation and select the manager when its step has commands.

    A manager ending takes priority on any tick. A base that finishes during an intervention
    returns its saved result on handback. While a help request of the base waits, the robot holds.
    Each child observes ``DAGGER``.
    """

    class Role(StrEnum):
        BASE = 'base'
        MANAGER = 'manager'

    def __init__(self, base: Policy, manager: Policy):
        self._policies = {Dagger.Role.BASE: base, Dagger.Role.MANAGER: manager}

    def meta(self) -> dict[str, Any]:
        return {keys.TYPE: 'dagger', **{role.value: policy.meta() for role, policy in self._policies.items()}}

    @contextmanager
    def _children(self, runtime: Runtime) -> Iterator[dict[Role, Callable[[Obs, dict[str, Any]], Step | PolicyEnd]]]:
        with ExitStack() as runs, ExitStack() as workers:
            children = {}
            frames: dict[str, EEFrame] = {}
            for role, policy in self._policies.items():
                child = workers.enter_context(closing(_ChildRuntime(runtime, role, policy.meta())))
                run = runs.enter_context(closing(child.start(policy)))
                children[role] = (child, run)
                frames = merge_compatible(frames, child.frames, EE_FRAMES)
            if frames:
                runtime.set_metadata(EE_FRAMES, ee_frames_entry(frames)[EE_FRAMES])
            yield {
                role: partial(child.advance, run, frozenset(frames.keys() - child.frames.keys()))
                for role, (child, run) in children.items()
            }

    def run(self, runtime: Runtime) -> PolicyRun:
        with self._children(runtime) as runs:
            owner: Dagger.Role | None = None
            base: Step | PolicyEnd | None = None
            requests = _HelpState()
            obs = yield
            while True:
                manager = runs[Dagger.Role.MANAGER](obs, requests.observation(owner))
                if isinstance(manager, PolicyEnd):
                    return manager
                commands = dict(manager.commands)
                outputs = requests.take_answer(
                    commands.pop(keys.ANSWER, None), owner is Dagger.Role.MANAGER and not commands
                )
                role = Dagger.Role.MANAGER if commands else Dagger.Role.BASE
                if not isinstance(base, PolicyEnd):
                    base = runs[Dagger.Role.BASE](obs, requests.observation(role))
                selected = manager if commands else base
                if role is Dagger.Role.BASE and isinstance(base, Step):
                    outputs |= requests.take_request(base.commands.get(keys.HELP))
                    commands = {} if requests.waiting is not None else base.commands
                if owner is not role:
                    outputs[keys.DAGGER_ACTIVE_POLICY] = role.value
                owner = role
                if isinstance(selected, PolicyEnd):
                    if outputs:
                        yield Step({}, runtime.time_ns, outputs=outputs)
                    return selected
                if any(name.startswith(f'{keys.DAGGER}.') for name in selected.outputs):
                    raise ValueError(f'Child outputs conflict with the outputs of Dagger under {keys.DAGGER!r}')
                due = min(base.resume_at_ns, manager.resume_at_ns) if isinstance(base, Step) else manager.resume_at_ns
                obs = yield Step(commands, due, outputs={**selected.outputs, **outputs})
