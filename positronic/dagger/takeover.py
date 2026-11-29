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
import logging
from collections.abc import Callable, Mapping
from concurrent.futures import Executor as WorkerExecutor
from contextlib import ExitStack
from enum import StrEnum
from typing import Annotated, Any, ParamSpec, TypeVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_serializer

from positronic import geom, keys
from positronic.dagger.keys import (
    CONTROL,
    CONTROL_EVENT,
    CONTROL_GRIP,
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
from positronic.drivers.roboarm.command import CartesianDelta, CartesianPosition, JointDelta, JointPosition
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry
from positronic.policy.base import Answer, Commands, Policy, PolicyRun, Runtime, Step
from positronic.policy.codecs import PolicyCommandError
from positronic.utils import frozen_view

logger = logging.getLogger(__name__)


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


_Limit = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class StepLimit(BaseModel):
    """The largest distance from the measured state of an arm at which a command of the arm passes to the rig after a
    switch: of one joint in radians, of the pose in meters and in radians of rotation, and of the grip as a fraction of
    the range from 0 to 1."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    joints: _Limit
    position: _Limit
    rotation: _Limit
    grip: _Limit

    def over_limit(self, arm: str | None, targets: Commands, obs: Mapping[str, Any], sent: Commands) -> str | None:
        """The first part of the ``targets`` of ``arm`` that is farther from the measured state in ``obs`` than this
        limit, as a line for the log, or ``None``. A delta command moves the arm by its size. A missing target is within
        the limit, and so is a grip target near the grip that the rig got last, in ``sent``: an object can keep a
        closed gripper from its target."""
        state = keys.arm_channel(keys.ROBOT_STATE, arm)
        command = targets.get(keys.arm_channel(keys.ROBOT_COMMAND, arm))
        if isinstance(command, JointDelta):
            if (far := float(np.max(np.abs(command.velocities)))) > self.joints:
                return f'a joint delta of {state} is {far:.3f} rad'
        elif isinstance(command, JointPosition):
            measured_joints = np.asarray(obs[state + keys.JOINTS_SUFFIX], dtype=float)
            if (far := float(np.max(np.abs(command.positions - measured_joints)))) > self.joints:
                return f'a joint of {state} is {far:.3f} rad from its command'
        elif isinstance(command, CartesianPosition | CartesianDelta):
            measured_pose = np.asarray(obs[state + keys.EE_POSE_SUFFIX], dtype=float)
            measured = geom.Transform3D.from_vector(measured_pose, geom.Rotation.Representation.QUAT)
            # The driver composes a delta onto the pose that it measures, in the frame of the delta.
            target = command.pose if isinstance(command, CartesianPosition) else command.apply(measured)
            if (far := float(np.linalg.norm(target.translation - measured.translation))) > self.position:
                return f'{state} is {far:.3f} m from its command'
            if (far := (measured.rotation.inv * target.rotation).angle) > self.rotation:
                return f'{state} is {far:.3f} rad of rotation from its command'
        grip_channel = keys.arm_channel(keys.TARGET_GRIP, arm)
        if (grip_command := targets.get(grip_channel)) is not None:
            grip = keys.arm_channel(keys.GRIP, arm)
            references = [float(obs[grip]), *([float(sent[grip_channel])] if grip_channel in sent else [])]
            if (far := min(abs(float(grip_command) - reference) for reference in references)) > self.grip:
                return f'{grip} is {far:.3f} from its command, and from the grip that the rig got last'
        return None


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
    deltas, which move the arm once. A control value goes in the record when it changes. After a switch, the rig keeps
    the absolute commands that it got last while the newest absolute commands of the driver, or its deltas of the
    step, are over the step limit of an arm in ``step_limits``."""

    def __init__(self, serializers: Mapping[str, Serializer | None], step_limits: Mapping[str | None, StepLimit]):
        self._serializers = serializers
        self._step_limits = step_limits
        self._driver = Driver.POLICY
        self._presses: _Presses | None = None
        self._event: Event | None = None
        self._held: Commands = {}
        self._recorded: dict[str, str] = {}
        # The newest absolute command of each source on each channel, and the newest absolute command that the rig got
        self._targets: dict[Driver, dict[str, Any]] = {Driver.POLICY: {}, Driver.TELEOPERATOR: {}}
        self._sent: dict[str, Any] = {}
        # During a hold, the driver whose commands the rig keeps: from a switch until the commands of the new driver
        # are within the step limits
        self._holding: Driver | None = None
        # The log has the cause of the hold
        self._hold_logged = False

    def observation(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        """The observations that the helper gets beside ``obs``: the ``CONTROL`` observation as plain data, and the
        ``CONTROL_GRIP`` of each arm with a grip command channel."""
        grips = {}
        for channel in self._serializers:
            base, _, name = channel.partition('.')
            arm = name or None
            measured = keys.arm_channel(keys.GRIP, arm)
            if base == keys.TARGET_GRIP and measured in obs:
                grips[keys.arm_channel(CONTROL_GRIP, arm)] = float(self._sent.get(channel, obs[measured]))
        return {CONTROL: ControlObservation(source=self._driver, event=self._event).model_dump(mode='json'), **grips}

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

    @staticmethod
    def _merge(targets: dict[str, Any], commands: Commands) -> None:
        """Put each absolute command of ``commands`` in ``targets``. A delta command moves the arm once, so its channel
        has no known target after it. A channel that ``commands`` leaves out keeps its target."""
        for channel, command in commands.items():
            if isinstance(command, _DELTAS):
                targets.pop(channel, None)
            else:
                targets[channel] = command

    def _over_limit(self, targets: Commands, obs: Mapping[str, Any]) -> str | None:
        """The first part of ``targets`` that is over the step limit of its arm, as a line for the log, or ``None``."""
        limits = self._step_limits.items()
        return next((line for arm, limit in limits if (line := limit.over_limit(arm, targets, obs, self._sent))), None)

    def _update_hold(self, obs: Mapping[str, Any], commands: Commands) -> None:
        """End the hold when the newest targets of the driver and the deltas in ``commands``, its commands of the step,
        are within the step limits."""
        if self._holding is None:
            return
        if (over := self._over_limit({**self._targets[self._driver], **commands}, obs)) is None:
            logger.info('The commands of the %s pass to the rig', self._driver)
            self._holding = None
        elif not self._hold_logged:
            self._hold_logged = True
            logger.warning('The rig holds the commands of the %s after the switch: %s', self._holding, over)

    def step(
        self, policy: Commands, element: Mapping[str, Any], obs: Mapping[str, Any]
    ) -> tuple[Commands, dict[str, Any]]:
        """The commands that the rig gets and the outputs of the step, for the commands of the policy, the element of
        the helper and the observation ``obs``. While the helper drives, the outputs hold the commands of the policy as
        its shadow actions."""
        self._check(Driver.POLICY, policy)
        self._merge(self._targets[Driver.POLICY], policy)
        if element:
            commands = helper_commands(element)
            self._check(Driver.TELEOPERATOR, commands)
            self._held = {name: value for name, value in commands.items() if not isinstance(value, _DELTAS)}
            self._merge(self._targets[Driver.TELEOPERATOR], commands)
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
                if self._step_limits and self._holding is None:
                    self._holding = self._driver
                self._driver = _PRESS_TO[press]
                outputs[CONTROL_EVENT] = self._event.encode()
                self._hold_logged = False
            self._presses = presses
        driver_commands = commands if self._driver is Driver.TELEOPERATOR else policy
        self._update_hold(obs, driver_commands)
        # The source whose commands pass to the rig: during a hold, the driver before the switch.
        source = self._holding or self._driver
        values = {CONTROL_SOURCE: str(source), CONTROL_USES: encode_uses(frozenset({source}))}
        changed = {name: value for name, value in values.items() if self._recorded.get(name) != value}
        self._recorded.update(changed)
        outputs.update(changed)
        if self._holding is not None:
            return dict(self._sent), outputs | self._shadow(Driver.POLICY, policy)
        self._merge(self._sent, driver_commands)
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
    the shadow actions go through. ``step_limits`` gives the step limit of each arm, by the arm name of its channels.
    The policy also observes the poses that only the helper states."""

    def __init__(
        self,
        policy: Policy,
        helper: Policy,
        serializers: Mapping[str, Serializer | None],
        step_limits: Mapping[str | None, StepLimit] | None = None,
    ):
        self._policy = policy
        self._helper = helper
        self._serializers = dict(serializers)
        self._step_limits = dict(step_limits or {})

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

    @property
    def real_time(self) -> bool:
        return self._policy.real_time or self._helper.real_time

    def run(self, runtime: Runtime) -> PolicyRun:
        frames = _RunFrames(runtime)
        with ExitStack() as runs:
            policy = _SourceRuntime(runtime, Driver.POLICY, frames).start(self._policy)
            runs.callback(policy.close)
            helper = _SourceRuntime(runtime, Driver.TELEOPERATOR, frames).start(self._helper)
            runs.callback(helper.close)
            control = _Control(self._serializers, self._step_limits)
            obs = yield
            while True:
                try:
                    step = policy.send(obs)
                except StopIteration as end:
                    return end.value
                assert step is not None, 'a policy must yield a Step for each observation'
                try:
                    element = helper.send(frozen_view({**obs, **control.observation(obs)}))
                except StopIteration as end:
                    raise ValueError(
                        f'The helper run returned {end.value!r}. A helper runs until the episode ends'
                    ) from None
                assert element is not None, 'a helper must yield a Step for each observation'
                commands, outputs = control.step(step.commands, element.commands, obs)
                for named in (step.outputs, element.outputs):
                    if clash := sorted(named.keys() & outputs.keys()):
                        raise PolicyCommandError(f'The outputs {clash} of the policy and the helper clash')
                    outputs |= named
                resume_at_ns = min(step.resume_at_ns, element.resume_at_ns)
                obs = yield Step(commands, resume_at_ns, outputs=outputs)
