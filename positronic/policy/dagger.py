"""Whole-robot selection between a base policy and an intervening manager."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from enum import StrEnum
from functools import partial
from typing import Any

from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry, parse_ee_frames
from positronic.policy import control, keys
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

    def advance(self, run: PolicyRun, withheld: frozenset[str], obs: Obs) -> Step | PolicyEnd:
        try:
            step = run.send(OverlayMapping(obs, remove=withheld) if withheld else obs)
        except StopIteration as end:
            return policy_end(end)
        if step is None:
            raise TypeError('A child policy must yield a Step for each observation')
        refuse_unstated_pose_commands(step.commands, self.frames.keys())
        return step


class Dagger(Policy):
    """Run both policies on each observation and select the manager when its step has commands.

    A manager ending takes priority on any tick. A base that finishes during an intervention
    returns its saved result on handback. Each step records the selected role, the outputs of each child under its
    role, and the commands of a base that is not selected as its shadow (see ``control``).
    """

    class Role(StrEnum):
        BASE = 'base'
        MANAGER = 'manager'

    def __init__(self, base: Policy, manager: Policy):
        self._policies = {Dagger.Role.BASE: base, Dagger.Role.MANAGER: manager}

    def meta(self) -> dict[str, Any]:
        return {keys.TYPE: 'dagger', **{role.value: policy.meta() for role, policy in self._policies.items()}}

    @property
    def real_time(self) -> bool:
        return any(policy.real_time for policy in self._policies.values())

    @contextmanager
    def _children(self, runtime: Runtime) -> Iterator[dict[Role, Callable[[Obs], Step | PolicyEnd]]]:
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

    @staticmethod
    def _end(runtime: Runtime, role: Role, end: PolicyEnd) -> PolicyEnd:
        runtime.set_metadata(f'{control.CONTROL_END}.{role.value}', end.value)
        return end

    def run(self, runtime: Runtime) -> PolicyRun:
        with self._children(runtime) as runs:
            owner: Dagger.Role | None = None
            base: Step | PolicyEnd | None = None
            obs = yield
            while True:
                manager = runs[Dagger.Role.MANAGER](obs)
                if isinstance(manager, PolicyEnd):
                    return self._end(runtime, Dagger.Role.MANAGER, manager)
                if not isinstance(base, PolicyEnd):
                    base = runs[Dagger.Role.BASE](obs)
                role, selected = (Dagger.Role.MANAGER, manager) if manager.commands else (Dagger.Role.BASE, base)
                outputs = {
                    control.CONTROL_SOURCE: role.value,
                    **control.role_outputs(Dagger.Role.MANAGER, manager.outputs),
                }
                if isinstance(selected, PolicyEnd):
                    if owner is not role or manager.outputs:
                        yield Step({}, runtime.time_ns, outputs=outputs)
                    return self._end(runtime, role, selected)
                owner = role
                if isinstance(base, Step):
                    outputs |= control.role_outputs(Dagger.Role.BASE, base.outputs)
                    if role is Dagger.Role.MANAGER:
                        outputs |= control.shadow_values(Dagger.Role.BASE, base.commands)
                due = min(base.resume_at_ns, manager.resume_at_ns) if isinstance(base, Step) else manager.resume_at_ns
                obs = yield Step(selected.commands, due, outputs=outputs)
