"""The takeover of a rollout: a policy that runs a policy and a helper, and whose helper's presses switch the driver.

The policy drives from the start. Each element of the helper holds its commands and the press fields. A press field
holds the time of the last press, or ``None`` before the first press, so a new value is a new press::

    {'robot_command': CartesianPosition(...), 'take_over': 1_200_000_000, 'hand_back': None}

Take over gives the rig to the helper, and Hand back gives it back to the policy, in the step of the press. The outputs
of each step hold the control record (``control.*``) and the shadow actions of the policy (``shadow.policy.*``), and the
harness records them::

    serializers = {name: command.serializer for name, command in embodiment.commands.items()}
    Rollout(task, Takeover(policy, teleoperator, serializers), writer)
"""

import json
from collections.abc import Callable, Mapping
from concurrent.futures import Executor as WorkerExecutor
from contextlib import ExitStack
from enum import StrEnum
from typing import Any, ParamSpec, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_serializer

from positronic.dagger.keys import (
    CONTROL,
    CONTROL_EVENT,
    CONTROL_SOURCE,
    CONTROL_USES,
    HELPER_FIELDS,
    HELPER_HAND_BACK,
    HELPER_TAKE_OVER,
    POLICY,
    SHADOW,
    TELEOPERATOR,
)
from positronic.dataset.serializers import Serializer
from positronic.drivers.roboarm.command import CartesianDelta, JointDelta
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry
from positronic.policy.base import Answer, Commands, Policy, PolicyRun, Runtime, Step
from positronic.policy.codecs import PolicyCommandError
from positronic.utils import frozen_view


class EventKind(StrEnum):
    # The driver changed: a press of the helper.
    SWITCH = 'switch'


class Event(BaseModel):
    """An event of the takeover. ``from`` and ``to`` are source names. ``None`` is a part that the event does not
    have."""

    model_config = ConfigDict(frozen=True, extra='forbid', validate_by_name=True)

    kind: EventKind
    from_: str | None = Field(default=None, validation_alias='from', serialization_alias='from')
    to: str | None = None
    cause: str | None = None

    def encode(self) -> str:
        """The event as the JSON string that ``control.event`` records."""
        return json.dumps(self.model_dump(mode='json', by_alias=True, exclude_none=True))


def encode_uses(uses: frozenset[str]) -> str:
    """The source names as the JSON string that ``control.uses`` records: a sorted list."""
    return json.dumps(sorted(uses))


def decode_uses(value: str) -> frozenset[str]:
    """The source names of a ``control.uses`` value that ``encode_uses`` gives."""
    return frozenset(json.loads(value))


class ControlObservation(BaseModel):
    """The ``CONTROL`` observation of the helper: the driver whose commands pass to the rig, and the last event."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    source: str
    event: Event | None

    @field_serializer('event')
    def _event(self, event: Event | None) -> dict[str, Any] | None:
        return None if event is None else event.model_dump(mode='json', by_alias=True, exclude_none=True)


def helper_commands(element: Mapping[str, Any]) -> Commands:
    """The commands of ``element``, an element of the helper: each field but the press fields."""
    return {name: value for name, value in element.items() if name not in HELPER_FIELDS}


class Driver(StrEnum):
    """The source whose commands pass to the rig."""

    POLICY = POLICY
    TELEOPERATOR = TELEOPERATOR


class _Presses(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    take_over: StrictInt | None = Field(default=None, alias=HELPER_TAKE_OVER)
    hand_back: StrictInt | None = Field(default=None, alias=HELPER_HAND_BACK)


# The driver that each press gives the rig to.
_PRESS_TO = {HELPER_TAKE_OVER: Driver.TELEOPERATOR, HELPER_HAND_BACK: Driver.POLICY}
# The commands that move the arm once from where it is.
_DELTAS = (CartesianDelta, JointDelta)


class _Control:
    """The driver of one run of a ``Takeover``, and its control record. The presses of the first element of the helper
    are not new: they came before the episode. When the first element has no press field, each later press is new. An
    element with no press field keeps the last presses. When both presses are new, the later press wins, and at one
    time Hand back wins. A step with no element repeats the absolute targets of the newest element, and not its
    deltas, which move the arm once. A control value goes in the record when it changes."""

    def __init__(self, serializers: Mapping[str, Serializer | None]):
        self._serializers = serializers
        self._driver = Driver.POLICY
        self._presses: _Presses | None = None
        self._event: Event | None = None
        self._held: Commands = {}
        self._recorded: dict[str, str] = {}

    def observation(self) -> dict[str, Any]:
        """The ``CONTROL`` observation of the helper, as plain data."""
        return ControlObservation(source=self._driver, event=self._event).model_dump(mode='json')

    @staticmethod
    def _parse_presses(element: Mapping[str, Any]) -> _Presses | None:
        """The press fields of ``element``, or ``None`` when it has none."""
        if not (fields := {name: value for name, value in element.items() if name in HELPER_FIELDS}):
            return None
        try:
            return _Presses.model_validate(fields)
        except ValidationError as e:
            raise PolicyCommandError(f'The press fields of an element of the helper are not well formed: {e}') from e

    @staticmethod
    def _new_press(presses: _Presses, last: _Presses) -> str | None:
        """The name of the newest press in ``presses`` that ``last`` does not have, or ``None``."""
        new: dict[str, int] = {}
        if presses.take_over is not None and presses.take_over != last.take_over:
            new[HELPER_TAKE_OVER] = presses.take_over
        if presses.hand_back is not None and presses.hand_back != last.hand_back:
            new[HELPER_HAND_BACK] = presses.hand_back
        return max(new, key=lambda name: (new[name], name == HELPER_HAND_BACK), default=None)

    def _check(self, source: str, commands: Commands) -> None:
        """Raise when the commands of ``source`` name a channel that the rig does not take."""
        if unknown := sorted(commands.keys() - self._serializers.keys()):
            raise PolicyCommandError(
                f'The {source} commands {unknown}, and the embodiment takes only {sorted(self._serializers)}'
            )

    def _shadow(self, source: str, commands: Commands) -> dict[str, Any]:
        """The shadow actions of ``source``, each through the serializer of its channel."""
        shadow = {}
        for channel, command in commands.items():
            serializer = self._serializers[channel]
            shadow[f'{SHADOW}.{source}.{channel}'] = serializer(command) if serializer is not None else command
        return shadow

    def step(self, policy: Commands, element: Mapping[str, Any]) -> tuple[Commands, dict[str, Any]]:
        """The commands that the rig gets and the outputs of the step, for the commands of the policy and the element
        of the helper. While the helper drives, the outputs hold the commands of the policy as its shadow actions."""
        self._check(Driver.POLICY, policy)
        if element:
            commands = helper_commands(element)
            self._check(Driver.TELEOPERATOR, commands)
            self._held = {name: value for name, value in commands.items() if not isinstance(value, _DELTAS)}
        else:
            commands = self._held
        outputs: dict[str, Any] = {}
        presses = self._parse_presses(element)
        if self._presses is None:
            self._presses = presses if presses is not None else _Presses()
        elif presses is not None:
            press = self._new_press(presses, self._presses)
            if press is not None and _PRESS_TO[press] is not self._driver:
                self._event = Event(kind=EventKind.SWITCH, from_=self._driver, to=_PRESS_TO[press], cause=press)
                self._driver = _PRESS_TO[press]
                outputs[CONTROL_EVENT] = self._event.encode()
            self._presses = presses
        values = {CONTROL_SOURCE: str(self._driver), CONTROL_USES: encode_uses(frozenset({self._driver}))}
        changed = {name: value for name, value in values.items() if self._recorded.get(name) != value}
        self._recorded.update(changed)
        outputs.update(changed)
        match self._driver:
            case Driver.TELEOPERATOR:
                return commands, outputs | self._shadow(Driver.POLICY, policy)
            case Driver.POLICY:
                return policy, outputs


P = ParamSpec('P')
T = TypeVar('T')


class _RunFrames:
    """The frames that the policy and the helper of a ``Takeover`` state as they run, as a remote run does. The harness
    reads the frames of the episode from one entry, so ``runtime`` gets the frames of both sources there."""

    def __init__(self, runtime: Runtime):
        self._runtime = runtime
        self._stated: dict[Driver, dict[str, EEFrame]] = {}

    def state(self, source: Driver, value: Any) -> None:
        self._stated[source] = ee_frames({EE_FRAMES: value})
        policy, helper = self._stated.get(Driver.POLICY, {}), self._stated.get(Driver.TELEOPERATOR, {})
        if differ := sorted(name for name in policy.keys() & helper.keys() if policy[name] != helper[name]):
            raise ValueError(f'The policy and the helper state different {EE_FRAMES} for {differ} as they run')
        self._runtime.set_metadata(EE_FRAMES, ee_frames_entry(policy | helper)[EE_FRAMES])


class _SourceRuntime(Runtime):
    """``runtime`` for one source of a ``Takeover``. The episode metadata that the helper sets goes under
    ``TELEOPERATOR``, beside the ``meta()`` of the helper in the ``meta()`` of a ``Takeover``. The frames of each
    source go to ``frames``."""

    def __init__(self, runtime: Runtime, source: Driver, frames: _RunFrames):
        self._runtime = runtime
        self._source = source
        self._frames = frames

    def set_metadata(self, name: str, value: Any) -> None:
        if name == EE_FRAMES:
            self._frames.state(self._source, value)
        elif self._source is Driver.TELEOPERATOR:
            self._runtime.set_metadata(f'{TELEOPERATOR}.{name}', value)
        else:
            self._runtime.set_metadata(name, value)

    @property
    def time_ns(self) -> int:
        return self._runtime.time_ns

    @property
    def tick(self) -> int:
        return self._runtime.tick

    @property
    def observed_ns(self) -> int | None:
        return self._runtime.observed_ns

    @observed_ns.setter
    def observed_ns(self, value: int | None) -> None:
        self._runtime.observed_ns = value

    def submit(self, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Answer[T]:
        return self._runtime.submit(function, *args, **kwargs)

    def _submit_on(
        self, workers: WorkerExecutor, limit: int, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Answer[T]:
        return self._runtime._submit_on(workers, limit, function, *args, **kwargs)

    def has_ready_answers(self) -> bool:
        return self._runtime.has_ready_answers()


class Takeover(Policy):
    """Run ``policy`` and ``helper`` on each observation, and give the rig the commands of the driver. The helper also
    gets the ``CONTROL`` observation. ``serializers`` gives the serializer of each command channel of the rig, which
    the shadow actions go through. The policy also observes the poses that only the helper states."""

    def __init__(self, policy: Policy, helper: Policy, serializers: Mapping[str, Serializer | None]):
        self._policy = policy
        self._helper = helper
        self._serializers = dict(serializers)

    def meta(self) -> dict[str, Any]:
        """The metadata of the policy, with the metadata of the helper under ``TELEOPERATOR``, and the frames of
        both."""
        policy, helper = self._policy.meta(), self._helper.meta()
        # TODO: Withhold from the policy the poses that only the helper states, and refuse its pose commands on them, as
        # the harness does for the poses that no source states. The harness sees one set of frames for both sources.
        frames, by_helper = ee_frames(policy), ee_frames(helper)
        if differ := sorted(name for name in frames.keys() & by_helper.keys() if frames[name] != by_helper[name]):
            raise ValueError(f'The policy and the helper state different {EE_FRAMES} for {differ}')
        frames |= by_helper
        return {**policy, TELEOPERATOR: helper, **(ee_frames_entry(frames) if frames else {})}

    def run(self, runtime: Runtime) -> PolicyRun:
        frames = _RunFrames(runtime)
        with ExitStack() as runs:
            policy = _SourceRuntime(runtime, Driver.POLICY, frames).start(self._policy)
            runs.callback(policy.close)
            helper = _SourceRuntime(runtime, Driver.TELEOPERATOR, frames).start(self._helper)
            runs.callback(helper.close)
            control = _Control(self._serializers)
            obs = yield
            while True:
                try:
                    step = policy.send(obs)
                except StopIteration as end:
                    return end.value
                assert step is not None, 'a policy must yield a Step for each observation'
                try:
                    element = helper.send(frozen_view({**obs, CONTROL: control.observation()}))
                except StopIteration as end:
                    raise ValueError(
                        f'The helper run returned {end.value!r}. A helper runs until the episode ends'
                    ) from None
                assert element is not None, 'a helper must yield a Step for each observation'
                commands, outputs = control.step(step.commands, element.commands)
                for named in (step.outputs, element.outputs):
                    if clash := sorted(named.keys() & outputs.keys()):
                        raise PolicyCommandError(f'The outputs {clash} of the policy and the helper clash')
                    outputs |= named
                resume_at_ns = min(step.resume_at_ns, element.resume_at_ns)
                obs = yield Step(commands, resume_at_ns, outputs=outputs)
