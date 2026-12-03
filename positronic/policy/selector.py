"""A selector runs named sources on each observation, and a pick rule names the source that drives, or a mix."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import Any

from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry, parse_ee_frames
from positronic.policy import control, keys
from positronic.policy.base import Obs, Policy, PolicyEnd, PolicyRun, Runtime, Step
from positronic.policy.blend import mix
from positronic.policy.executor import ExecutionRuntime
from positronic.policy.harness import policy_end, refuse_unstated_pose_commands
from positronic.policy.needs import UnmetNeeds, stated_needs, unmet
from positronic.utils import merge_compatible
from positronic.utils.lazy import OverlayMapping


class Role(StrEnum):
    """How the loop treats a source. The loop calls each helper before each driver."""

    # Its end ends the run at once.
    HELPER = 'helper'
    # The loop does not call it after its end. Its end ends the run at the first step where no helper drives.
    DRIVER = 'driver'


@dataclass(frozen=True)
class Source:
    name: str
    role: Role
    policy: Policy


@dataclass(frozen=True)
class Mix:
    """A pick rule's answer: the rig gets ``mix`` of the commands of ``first`` and ``second``.

    ``weight`` is the share of ``second``, from 0 to 1.
    """

    first: str
    second: str
    weight: float

    def __post_init__(self):
        if not 0 <= self.weight <= 1:
            raise ValueError(f'The weight {self.weight} is not in [0, 1]')

    @property
    def uses(self) -> tuple[str, ...]:
        """The sources that have a share of the rig's commands."""
        return tuple(name for name, share in ((self.first, 1 - self.weight), (self.second, self.weight)) if share)

    def commands(self, steps: Mapping[str, Step]) -> dict[str, Any]:
        """``mix`` of the commands of the two sources. A source with no share can have ended or paused."""
        first, second = (
            steps[name].commands if name in steps or name in self.uses else {} for name in (self.first, self.second)
        )
        return mix(first, second, self.weight)


# Gets the step of each source that has not ended and does not pause, by name. Returns the name of the source that
# drives, or a Mix. Either can name a source that pauses. The mapping is empty when each source that has not ended
# pauses.
PickRule = Callable[[Mapping[str, Step]], str | Mix]


class _SourceRuntime(ExecutionRuntime):
    """Keep one source's metadata under its name and expose its declared pose frames."""

    def __init__(self, runtime: Runtime, name: str, meta: dict[str, Any]):
        super().__init__(runtime)
        self._name = name
        self.frames = ee_frames(meta)

    def set_metadata(self, name: str, value: Any) -> None:
        if name == EE_FRAMES:
            # TODO: Revisit this metadata merge if each pose carries its own frame.
            self.frames = merge_compatible(self.frames, parse_ee_frames(value))
        super().set_metadata(f'{self._name}.{name}', value)

    def advance(self, run: PolicyRun, withheld: frozenset[str], obs: Obs) -> Step | PolicyEnd:
        try:
            step = run.send(OverlayMapping(obs, remove=withheld) if withheld else obs)
        except StopIteration as end:
            return policy_end(end)
        if step is None:
            raise TypeError('A source policy must yield a Step for each observation')
        refuse_unstated_pose_commands(step.commands, self.frames.keys())
        return step


class Selector(Policy):
    """Run each source on each observation and give the rig the commands that ``pick`` names.

    Each step records the source that drives, or ``MIX`` with the mix, the outputs of each source under its name, and
    the commands of each other source as its shadow (see ``control``). A source gets the names of the other helpers as
    its helpers. The loop calls a source that states ``pause_while_not_driving`` only on a step where it has a share of
    the rig's commands (see ``docs/needs.md``).
    """

    TYPE = 'selector'
    # The selector writes these names in its outputs and its metadata, and the harness reads ``keys.NEEDS`` from its
    # metadata. A source under one of them would overwrite them.
    OWN_NAMES = frozenset({control.CONTROL, control.SHADOW, keys.TYPE, keys.NEEDS, EE_FRAMES})

    def __init__(self, *sources: Source, pick: PickRule):
        self._sources = {source.name: source for source in sources}
        if len(self._sources) != len(sources):
            raise ValueError(f'Two sources have one name: {[source.name for source in sources]}')
        if own := sorted(self.OWN_NAMES & self._sources.keys()):
            raise ValueError(f'A source has a name that the selector writes: {own}')
        # The records of a source go under f'{name}.', so a dot lets them land on the records of another name.
        if dotted := sorted(name for name in self._sources if '.' in name):
            raise ValueError(f'A source name has a dot: {dotted}')
        if control.MIX in self._sources:
            raise ValueError(f'A source has the name {control.MIX!r}, which the record gives to a mixed step')
        self._pick = pick

    def meta(self) -> dict[str, Any]:
        return {keys.TYPE: self.TYPE, **{name: source.policy.meta() for name, source in self._sources.items()}}

    @contextmanager
    def _runs(
        self, runtime: Runtime
    ) -> Iterator[tuple[dict[str, Callable[[Obs], Step | PolicyEnd]], dict[str, frozenset[str]]]]:
        with ExitStack() as runs, ExitStack() as workers:
            started = {}
            frames: dict[str, EEFrame] = {}
            for name, source in self._sources.items():
                child = workers.enter_context(closing(_SourceRuntime(runtime, name, source.policy.meta())))
                run = runs.enter_context(closing(child.start(source.policy)))
                started[name] = (child, run)
                frames = merge_compatible(frames, child.frames, EE_FRAMES)
            if frames:
                runtime.set_metadata(EE_FRAMES, ee_frames_entry(frames)[EE_FRAMES])
            withheld = {name: frozenset(frames.keys() - child.frames.keys()) for name, (child, _) in started.items()}
            yield (
                {name: partial(child.advance, run, withheld[name]) for name, (child, run) in started.items()},
                withheld,
            )

    def _check_needs(self, observations: frozenset[str], withheld: Mapping[str, frozenset[str]]) -> None:
        helpers = {name for name, source in self._sources.items() if source.role is Role.HELPER}
        missing = [
            f'  {name}: {item}'
            for name, source in self._sources.items()
            for item in unmet(stated_needs(source.policy.meta()), observations - withheld[name], helpers - {name})
        ]
        if missing:
            raise UnmetNeeds(
                '\n'.join([
                    'This run does not give what the sources of the selector need.',
                    *missing,
                    f'The run gives the observations: {", ".join(sorted(observations)) or "none"}',
                    f'The selector gives the helpers: {", ".join(sorted(helpers)) or "none"}',
                ])
            )

    @staticmethod
    def _end(runtime: Runtime, name: str, end: PolicyEnd) -> PolicyEnd:
        runtime.set_metadata(f'{control.CONTROL_END}.{name}', end.value)
        return end

    def _call(
        self,
        runs: Mapping[str, Callable[[Obs], Step | PolicyEnd]],
        names: list[str],
        obs: Obs,
        steps: dict[str, Step],
        ended: dict[str, PolicyEnd],
    ) -> tuple[str, PolicyEnd] | None:
        """Call each source in ``names``. Return the name and the end of a helper that ends."""
        for name in names:
            result = runs[name](obs)
            if isinstance(result, Step):
                steps[name] = result
            elif self._sources[name].role is Role.HELPER:
                return name, result
            else:
                ended[name] = result
        return None

    def _after_ends(self, choice: str | Mix, ended: Mapping[str, PolicyEnd]) -> tuple[str | Mix, tuple[str, ...]]:
        """``choice`` and its sources. After a driver ends, its end replaces a choice that uses a driver."""
        uses = (choice,) if isinstance(choice, str) else choice.uses
        if ended and any(self._sources[name].role is Role.DRIVER for name in uses):
            first = next(iter(ended))
            return first, (first,)
        return choice, uses

    def run(self, runtime: Runtime) -> PolicyRun:
        with self._runs(runtime) as (runs, withheld):
            owner: str | None = None
            ended: dict[str, PolicyEnd] = {}
            order = sorted(self._sources, key=lambda name: self._sources[name].role is Role.DRIVER)
            paused = {n for n, s in self._sources.items() if stated_needs(s.policy.meta()).pause_while_not_driving}
            obs = yield
            self._check_needs(frozenset(obs.keys()), withheld)
            while True:
                steps: dict[str, Step] = {}
                calls = [name for name in order if name not in ended and name not in paused]
                if helper_end := self._call(runs, calls, obs, steps, ended):
                    return self._end(runtime, *helper_end)
                picked = self._pick(steps) if len(ended) < len(order) else next(iter(ended))
                choice, uses = self._after_ends(picked, ended)
                if waking := [name for name in order if name in uses and name in paused and name not in ended]:
                    if helper_end := self._call(runs, waking, obs, steps, ended):
                        return self._end(runtime, *helper_end)
                    choice, uses = self._after_ends(choice, ended)
                source = uses[0] if len(uses) == 1 else control.MIX
                values = {} if isinstance(choice, str) else control.mix_values(uses, choice.weight)
                for name, step in steps.items():
                    values |= control.source_outputs(name, step.outputs)
                    if name != source:
                        values |= control.shadow_values(name, step.commands)
                if source in ended:
                    if owner != source or values:
                        yield Step({}, runtime.time_ns, {control.CONTROL_SOURCE: source, **values})
                    return self._end(runtime, source, ended[source])
                owner = source
                due = min(step.resume_at_ns for step in steps.values())
                commands = steps[source].commands if isinstance(choice, str) else choice.commands(steps)
                obs = yield Step(commands, due, {control.CONTROL_SOURCE: source, **values})
