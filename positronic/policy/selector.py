"""A selector runs named sources on each observation, and a pick rule names the source that drives, or a mix."""

from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import Any

from attr import evolve

from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry, parse_ee_frames
from positronic.policy import control, keys
from positronic.policy.base import Commands, Obs, Policy, PolicyEnd, PolicyRun, Runtime, Step, policy_end
from positronic.policy.blend import mix
from positronic.policy.codecs.geometry import refuse_unstated_pose_commands
from positronic.policy.executor import ExecutionRuntime
from positronic.policy.help import AnswerPress, Help, Requests, Withdraw
from positronic.policy.needs import Needs, UnmetNeeds, joined_needs, stated_needs, unmet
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


class ChildRuntime(ExecutionRuntime):
    """The runtime of a policy that another policy runs, such as a source or a call of ``run_policy``: its own
    workers, its metadata under its name, the pose frames and the needs that it states in ``meta()`` and as it starts,
    and the number of calls of each name that ``run_policy`` made on it."""

    def __init__(self, runtime: Runtime, name: str, meta: dict[str, Any]):
        super().__init__(runtime)
        self._name = name
        self.frames = ee_frames(meta)
        self.needs = stated_needs(meta)
        self.calls: Counter[str] = Counter()

    def set_metadata(self, name: str, value: Any) -> None:
        if name == EE_FRAMES:
            # TODO: Revisit this metadata merge if each pose carries its own frame.
            self.frames = merge_compatible(self.frames, parse_ee_frames(value))
        elif name == keys.NEEDS:
            self.needs = joined_needs(self.needs, Needs.model_validate(value))
        super().set_metadata(f'{self._name}.{name}', value)


class _SourceRuntime(ChildRuntime):
    """The runtime of one source, which also steps its run."""

    def advance(self, run: PolicyRun, withheld: frozenset[str], obs: Obs) -> Step | PolicyEnd:
        try:
            step = run.send(OverlayMapping(obs, remove=withheld) if withheld else obs)
        except StopIteration as end:
            return policy_end(end)
        if step is None:
            raise TypeError('A source policy must yield a Step for each observation')
        refuse_unstated_pose_commands(step.commands, self.frames.keys())
        return step


@dataclass(frozen=True)
class _Turn:
    """The steps of the sources on one observation without their help fields, the help fields, and the choice of the
    pick rule with the sources that it uses."""

    steps: Mapping[str, Step]
    asked: Mapping[str, Help | None]
    withdrawn: Mapping[str, Withdraw | None]
    pressed: Mapping[str, AnswerPress | None]
    choice: str | Mix
    uses: tuple[str, ...]

    @property
    def source(self) -> str:
        return self.uses[0] if len(self.uses) == 1 else control.MIX

    def commands(self) -> Commands:
        return self.steps[self.choice].commands if isinstance(self.choice, str) else self.choice.commands(self.steps)


@dataclass(frozen=True)
class _Started:
    """The started sources: the step function of each, the poses withheld from each, and the needs of each."""

    runs: Mapping[str, Callable[[Obs], Step | PolicyEnd]]
    withheld: Mapping[str, frozenset[str]]
    needs: Mapping[str, Needs]


class Selector(Policy):
    """Run each source on each observation and give the rig the commands that ``pick`` names.

    Each step records the source that drives, or ``MIX`` with the mix, the outputs of each source under its name, and
    the commands of each other source as its shadow (see ``control``). A source gets the names of the other helpers as
    its helpers. The loop calls a source that states ``pause_while_not_driving`` only on a step where it has a share of
    the rig's commands (see ``docs/needs.md``). Each source observes whether there is a helper as
    ``CONTROL_HAS_HELPER``. A driver asks a helper for help with a ``Help`` in its commands, and withdraws the request
    with a ``Withdraw``. While the request waits and only drivers drive, the rig gets no commands, and the loop does not
    call a driver that pauses.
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
        if control.NO_SOURCE in self._sources:
            raise ValueError(f'A source has the name {control.NO_SOURCE!r}, which the record gives to a held step')
        self._pick = pick
        self._helpers = frozenset(name for name, source in self._sources.items() if source.role is Role.HELPER)

    def meta(self) -> dict[str, Any]:
        return {keys.TYPE: self.TYPE, **{name: source.policy.meta() for name, source in self._sources.items()}}

    @contextmanager
    def _runs(self, runtime: Runtime) -> Iterator[_Started]:
        with ExitStack() as runs, ExitStack() as workers:
            children = {}
            frames: dict[str, EEFrame] = {}
            for name, source in self._sources.items():
                child = workers.enter_context(closing(_SourceRuntime(runtime, name, source.policy.meta())))
                run = runs.enter_context(closing(child.start(source.policy)))
                children[name] = (child, run)
                frames = merge_compatible(frames, child.frames, EE_FRAMES)
            if frames:
                runtime.set_metadata(EE_FRAMES, ee_frames_entry(frames)[EE_FRAMES])
            withheld = {name: frozenset(frames.keys() - child.frames.keys()) for name, (child, _) in children.items()}
            yield _Started(
                runs={name: partial(child.advance, run, withheld[name]) for name, (child, run) in children.items()},
                withheld=withheld,
                needs={name: child.needs for name, (child, _) in children.items()},
            )

    def _check_needs(self, observations: frozenset[str], started: _Started) -> None:
        missing = [
            f'  {name}: {item}'
            for name, stated in started.needs.items()
            for item in unmet(stated, observations - started.withheld[name], self._helpers - {name})
        ]
        if missing:
            raise UnmetNeeds(
                '\n'.join([
                    'This run does not give what the sources of the selector need.',
                    *missing,
                    f'The run gives the observations: {", ".join(sorted(observations)) or "none"}',
                    f'The selector gives the helpers: {", ".join(sorted(self._helpers)) or "none"}',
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

    def _observed(self, requests: Requests) -> dict[str, Any]:
        """The control keys that each source observes: whether there is a helper, and the state of the help request."""
        observed: dict[str, Any] = {control.CONTROL_HAS_HELPER: bool(self._helpers)}
        if requests.waiting is not None:
            observed[control.CONTROL_WAITING_HELP] = requests.waiting.model_dump_json()
        if requests.result is not None:
            observed[control.CONTROL_LAST_HELP_ANSWER] = requests.result.model_dump_json()
        return observed

    def _take_help(
        self, requests: Requests, turn: _Turn, driving: Sequence[str], helped: bool
    ) -> tuple[bool, dict[str, str]]:
        """Give ``requests`` the help fields of ``turn``. Return whether the rig holds, and the help records.

        ``driving`` holds the drivers that drive the step alone, and is empty when a helper has a share. ``helped``
        tells that a helper had a share of the last step.
        """
        helpers = [name for name in turn.pressed if self._sources[name].role is Role.HELPER]
        results = [requests.take_answer(name, turn.pressed[name]) for name in helpers]
        results.append(requests.hand_back() if driving and helped else None)
        called = [name for name in driving if name in turn.asked]
        # A withdraw counts only on a step that drivers drive alone, so it does not end a takeover that runs.
        withdraws = [turn.withdrawn[name] for name in called]
        results.extend(requests.withdraw(withdraw.n) for withdraw in withdraws if withdraw is not None)
        starts = [requests.take_request(name, turn.asked[name]) for name in called]
        started = next((start for start in starts if start is not None), None)
        # One request waits at a time, so not more than one result ends it.
        result = next((result for result in results if result is not None), None)
        values = {control.CONTROL_HELP_ANSWER: result, control.CONTROL_HELP: started}
        recorded = {key: value.model_dump_json() for key, value in values.items() if value is not None}
        # A driver that pauses gets no call while the rig holds, so it has no commands until its next call.
        return bool(driving) and (requests.waiting is not None or len(called) < len(driving)), recorded

    @staticmethod
    def _take_help_fields(
        steps: dict[str, Step],
        asked: dict[str, Help | None],
        withdrawn: dict[str, Withdraw | None],
        pressed: dict[str, AnswerPress | None],
    ) -> None:
        """Move the help fields out of the commands of each step that ``asked`` does not hold yet, into ``asked`` (the
        request), ``withdrawn`` (the withdraw) and ``pressed`` (the answer press)."""
        for name in [name for name in steps if name not in asked]:
            asked[name], commands = Help.from_commands(steps[name].commands)
            withdrawn[name], commands = Withdraw.from_commands(commands)
            pressed[name], commands = AnswerPress.from_commands(commands)
            steps[name] = evolve(steps[name], commands=commands)

    def _choose(
        self,
        runs: Mapping[str, Callable[[Obs], Step | PolicyEnd]],
        order: Sequence[str],
        paused: set[str],
        ended: dict[str, PolicyEnd],
        obs: Obs,
        holding: bool,
    ) -> _Turn | tuple[str, PolicyEnd]:
        """Call the sources on ``obs`` and pick. Call a source that pauses only when the choice gives it a share, and
        not when ``holding`` tells that the rig holds while only drivers drive. Return the turn, or the name and the end
        of a helper that ends."""
        steps: dict[str, Step] = {}
        asked: dict[str, Help | None] = {}
        withdrawn: dict[str, Withdraw | None] = {}
        pressed: dict[str, AnswerPress | None] = {}
        calls = [name for name in order if name not in ended and name not in paused]
        if helper_end := self._call(runs, calls, obs, steps, ended):
            return helper_end
        self._take_help_fields(steps, asked, withdrawn, pressed)
        picked = self._pick(steps) if len(ended) < len(order) else next(iter(ended))
        choice, uses = self._after_ends(picked, ended)
        if holding and all(self._sources[name].role is Role.DRIVER for name in uses):
            return _Turn(steps, asked, withdrawn, pressed, choice, uses)
        if waking := [name for name in order if name in uses and name in paused and name not in ended]:
            if helper_end := self._call(runs, waking, obs, steps, ended):
                return helper_end
            self._take_help_fields(steps, asked, withdrawn, pressed)
            choice, uses = self._after_ends(choice, ended)
        return _Turn(steps, asked, withdrawn, pressed, choice, uses)

    @staticmethod
    def _recorded(turn: _Turn, source: str, held: bool) -> dict[str, Any]:
        """The outputs of a step that ``source`` drives: the mix, and the outputs and the shadow of each source."""
        values = {} if held or isinstance(turn.choice, str) else control.mix_values(turn.uses, turn.choice.weight)
        for name, step in turn.steps.items():
            values |= control.source_outputs(name, step.outputs)
            if name != source:
                values |= control.shadow_values(name, step.commands)
        return values

    def run(self, runtime: Runtime) -> PolicyRun:
        with self._runs(runtime) as started:
            owner: str | None = None
            ended: dict[str, PolicyEnd] = {}
            requests = Requests()
            helped = False
            order = sorted(self._sources, key=lambda name: self._sources[name].role is Role.DRIVER)
            paused = {n for n, s in self._sources.items() if stated_needs(s.policy.meta()).pause_while_not_driving}
            # ``Dagger`` and ``Blend`` check the pause of their sources when they are built, before any run starts.
            if late := sorted(
                {name for name, stated in started.needs.items() if stated.pause_while_not_driving} - paused
            ):
                raise ValueError(f'The sources {late} state pause_while_not_driving as they start, not in meta()')
            obs = yield
            self._check_needs(frozenset(obs.keys()), started)
            while True:
                # A request holds the rig, except on a step of drivers after a helper's share: that step hands back.
                holding = requests.waiting is not None and not helped
                turn = self._choose(
                    started.runs, order, paused, ended, OverlayMapping(obs, add=self._observed(requests)), holding
                )
                if isinstance(turn, tuple):
                    return self._end(runtime, *turn)
                source, held, help_values = turn.source, False, {}
                if source not in ended:
                    helping = any(self._sources[name].role is Role.HELPER for name in turn.uses)
                    held, help_values = self._take_help(requests, turn, () if helping else turn.uses, helped)
                    helped = helping
                if held:
                    source = control.NO_SOURCE
                values = self._recorded(turn, source, held) | help_values
                if source in ended:
                    if owner != source or values:
                        yield Step({}, runtime.time_ns, {control.CONTROL_SOURCE: source, **values})
                    return self._end(runtime, source, ended[source])
                owner = source
                # While the rig holds, no source has a step when each source that has not ended pauses.
                due = min((step.resume_at_ns for step in turn.steps.values()), default=runtime.time_ns)
                obs = yield Step({} if held else turn.commands(), due, {control.CONTROL_SOURCE: source, **values})
