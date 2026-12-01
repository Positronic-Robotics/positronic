"""Whole-robot selection between a base policy and an intervening manager."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from enum import StrEnum
from functools import partial
from typing import Any

from attr import evolve

from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry, parse_ee_frames
from positronic.policy import keys
from positronic.policy.base import Obs, Policy, PolicyRun, Runtime, Step
from positronic.policy.executor import ExecutionRuntime
from positronic.policy.harness import policy_end, refuse_unstated_pose_commands
from positronic.utils import merge_compatible
from positronic.utils.lazy import OverlayMapping


class PolicyRole(StrEnum):
    BASE = 'base'
    MANAGER = 'manager'


class _ChildRuntime(ExecutionRuntime):
    """Keep one child's metadata under its role and expose its declared pose frames."""

    def __init__(self, runtime: Runtime, role: PolicyRole, policy: Policy):
        super().__init__(runtime)
        self._role = role
        self._finished: Step | None = None
        self.frames = ee_frames(policy.meta())

    def set_metadata(self, name: str, value: Any) -> None:
        if name == EE_FRAMES:
            self.frames = merge_compatible(self.frames, parse_ee_frames(value))
        super().set_metadata(f'{self._role.value}.{name}', value)

    def advance(self, run: PolicyRun, withheld: frozenset[str], obs: Obs) -> Step:
        if self._finished is not None:
            return self._finished
        try:
            step = run.send(OverlayMapping(obs, remove=withheld) if withheld else obs)
        except StopIteration as end:
            step = Step({}, self.time_ns, end=policy_end(end))
        if step is None:
            raise TypeError('A child policy must yield a Step for each observation')
        refuse_unstated_pose_commands(step.commands, self.frames.keys())
        if step.end is not None:
            # A later handback delivers this outcome and its outputs. Movement belongs to this tick only.
            self._finished = evolve(step, commands={})
        return step


class Dagger(Policy):
    """Run both policies on each observation and give the manager the whole robot when it emits commands.

    A manager ending takes priority on any tick. A base that finishes during an intervention
    returns its saved result on handback.
    """

    def __init__(self, base: Policy, manager: Policy):
        self._policies = {PolicyRole.BASE: base, PolicyRole.MANAGER: manager}

    def meta(self) -> dict[str, Any]:
        return {keys.TYPE: 'dagger', **{role.value: policy.meta() for role, policy in self._policies.items()}}

    @contextmanager
    def _children(self, runtime: Runtime) -> Iterator[dict[PolicyRole, Callable[[Obs], Step]]]:
        with ExitStack() as runs, ExitStack() as workers:
            children = {}
            frames: dict[str, EEFrame] = {}
            for role, policy in self._policies.items():
                child = workers.enter_context(closing(_ChildRuntime(runtime, role, policy)))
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
            owner: PolicyRole | None = None
            obs = yield
            while True:
                base = runs[PolicyRole.BASE](obs)
                manager = runs[PolicyRole.MANAGER](obs)
                managing = bool(manager.commands) or manager.end is not None
                role = PolicyRole.MANAGER if managing else PolicyRole.BASE
                selected = manager if managing else base
                transition = {keys.DAGGER_ACTIVE_POLICY: role.value} if owner is not role else {}
                owner = role
                if keys.DAGGER_ACTIVE_POLICY in selected.outputs:
                    raise ValueError(f'Child output conflicts with {keys.DAGGER_ACTIVE_POLICY}')
                outputs = {**selected.outputs, **transition}
                if selected.end is not None:
                    if selected.commands or outputs:
                        yield evolve(selected, outputs=outputs, resume_at_ns=runtime.time_ns)
                    return selected.end
                due = min(step.resume_at_ns for step in (base, manager) if step.end is None)
                obs = yield evolve(selected, outputs=outputs, resume_at_ns=due)
