"""The hold of a DAgger run at each switch: a policy that runs a ``Dagger`` and gives the rig no command, so the arms
keep their last targets, after each change of ``control.source``, while the commands of the new owner are far from the
arm::

    SwitchHold(Dagger(policy, teleoperator), embodiment.commands, {'left': limit, 'right': limit})

Its policies also observe the grip command that each arm got last (``CONTROL_GRIP``), so a teleoperator that takes
over during a grasp keeps the grip. While it holds, its outputs give the source ``none`` and the commands of the owner
as its shadow, and its policies observe that owner (``CONTROL_HELD``) at the next step. A ``hold`` event names the owner
and the cause at each start of a hold, and at each switch during one.
"""

import logging
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from positronic import geom, keys, telemetry
from positronic.drivers.roboarm.command import (
    CartesianDelta,
    CartesianPosition,
    DeltaCommand,
    JointDelta,
    JointPosition,
)
from positronic.policy import control
from positronic.policy.base import (
    Capabilities,
    Commands,
    Policy,
    PolicyGenerator,
    Runtime,
    Signature,
    Step,
    prepare,
    select,
)
from positronic.policy.codecs import UnpackSamples
from positronic.utils.lazy import OverlayMapping

logger = logging.getLogger(__name__)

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
            if not (far := float(np.max(np.abs(command.velocities)))) <= self.joints:
                return f'a joint delta of {state} is {far:.3f} rad'
        elif isinstance(command, JointPosition):
            measured_joints = np.asarray(obs[state + keys.JOINTS_SUFFIX], dtype=float)
            if not (far := float(np.max(np.abs(command.positions - measured_joints)))) <= self.joints:
                return f'a joint of {state} is {far:.3f} rad from its command'
        elif isinstance(command, CartesianPosition | CartesianDelta):
            pose = state + keys.EE_POSE_SUFFIX
            if pose not in obs:
                raise ValueError(
                    f'The step limit of a pose command needs the measured pose {pose}. The harness gives this pose '
                    'only when a source states its frame'
                )
            measured_pose = np.asarray(obs[pose], dtype=float)
            measured = geom.Transform3D.from_vector(measured_pose, geom.Rotation.Representation.QUAT)
            # The driver composes a delta onto the pose that it measures, in the frame of the delta.
            target = command.pose if isinstance(command, CartesianPosition) else command.apply(measured)
            if not (far := float(np.linalg.norm(target.translation - measured.translation))) <= self.position:
                return f'{state} is {far:.3f} m from its command'
            if not (far := (measured.rotation.inv * target.rotation).angle) <= self.rotation:
                return f'{state} is {far:.3f} rad of rotation from its command'
        grip_channel = keys.arm_channel(keys.TARGET_GRIP, arm)
        if (grip_command := targets.get(grip_channel)) is not None:
            grip = keys.arm_channel(keys.GRIP, arm)
            references = [float(obs[grip]), *([float(sent[grip_channel])] if grip_channel in sent else [])]
            if not (far := min(abs(float(grip_command) - reference) for reference in references)) <= self.grip:
                return f'{grip} is {far:.3f} from its command, and from the grip that the rig got last'
        return None


@dataclass(frozen=True)
class _RigCommands:
    """The commands that the rig gets in one step. While the rig holds, ``commands`` is empty, ``held_back`` is the
    owner whose commands the rig does not get, and ``cause`` is the cause at a start of the hold or at a switch during
    it."""

    commands: Commands
    held_back: str | None = None
    cause: str | None = None


class _Hold:
    """The commands that the rig gets in one run of a ``SwitchHold``. After a switch, each channel with a step limit is
    unchecked until a target of the new owner on it is within the limit. The rig gets no command, so it keeps its last
    targets, while a target on an unchecked channel is over the limit, and from the switch until a target on one is
    within the limit. A target is the newest absolute command of the owner on a channel, also from before the switch, or
    its delta of the step. The rig gets each target that comes within the limit, and at the end of a hold the newest
    command that the owner sent during the hold on each channel. The rig checks all of them again on release."""

    def __init__(self, channels: Collection[str], step_limits: Mapping[str | None, StepLimit]):
        self._grips: dict[str, tuple[str, str]] = {}
        for channel in channels:
            base, _, name = channel.partition('.')
            if base == keys.TARGET_GRIP:
                arm = name or None
                self._grips[keys.arm_channel(control.CONTROL_GRIP, arm)] = channel, keys.arm_channel(keys.GRIP, arm)
        self._step_limits = step_limits
        self._limited = {
            keys.arm_channel(base, arm) for arm in step_limits for base in (keys.ROBOT_COMMAND, keys.TARGET_GRIP)
        }
        # The channels with a step limit on which no target of the owner was within the limit since the last switch
        self._unchecked: set[str] = set()
        # The owner that the outputs named last
        self._owner: str | None = None
        # The newest absolute command on each channel that the rig got, and that each owner sent
        self._sent: dict[str, Any] = {}
        self._targets: dict[str | None, dict[str, Any]] = {}
        # The newest absolute command on each channel that the owner sent during the hold
        self._withheld: dict[str, Any] = {}
        self._holding = False
        # The log has the over-limit cause of the hold
        self._hold_logged = False

    def offered(self, capabilities: Capabilities) -> Capabilities:
        feedback = {name for name, (_, measured) in self._grips.items() if measured in capabilities.observations}
        # Only a channel with a step limit can start a hold
        held = {control.CONTROL_HELD} if self._limited else set()
        return Capabilities(capabilities.observations | feedback | held)

    def inputs(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        if child is None:
            return None
        sources: dict[str, str | None] = {name: grip for name, (_, grip) in self._grips.items()}
        if self._limited:
            sources[control.CONTROL_HELD] = None
        limits = tuple(
            keys.arm_signal(key, arm) for arm in self._step_limits for key in (keys.JOINTS, keys.EE_POSE, keys.GRIP)
        )
        return Signature.merge(parent, Signature.remap(child, sources), Signature(optional=limits))

    def grips(self, obs: Mapping[str, Any]) -> dict[str, float]:
        """The ``CONTROL_GRIP`` of each arm with a grip command channel and a grip in ``obs``: the grip command that the
        rig got last, or the measured grip before the first one."""
        grips = {}
        for name, (channel, measured) in self._grips.items():
            if measured in obs:
                grips[name] = float(self._sent[channel] if channel in self._sent else obs[measured])
        return grips

    def _over_limit(self, targets: Commands, obs: Mapping[str, Any]) -> str | None:
        limits = self._step_limits.items()
        return next((line for arm, limit in limits if (line := limit.over_limit(arm, targets, obs, self._sent))), None)

    @staticmethod
    def _merge(targets: dict[str, Any], commands: Commands) -> None:
        """Put each absolute command of ``commands`` in ``targets``. A delta command moves the arm once, so its channel
        has no known target after it. A channel that ``commands`` leaves out keeps its target."""
        for channel, command in commands.items():
            if isinstance(command, DeltaCommand):
                targets.pop(channel, None)
            else:
                targets[channel] = command

    def step(self, commands: Commands, owner: str | None, obs: Mapping[str, Any]) -> _RigCommands:
        """The commands that the rig gets for ``commands``, the commands of the owner. ``owner`` is the source that the
        outputs of the step name, or ``None`` when they name none. At a step of ``NO_SOURCE`` the policy gives the rig
        its own commands, such as none while a help request waits. The rig gets them, and the owner and the hold
        stay."""
        if owner == control.NO_SOURCE:
            self._merge(self._sent, commands)
            return _RigCommands(dict(commands))
        switched = owner is not None and self._owner is not None and owner != self._owner
        was_holding, cause = self._holding, None
        if owner is not None:
            self._owner = owner
        if switched:
            self._unchecked, self._hold_logged, self._withheld = set(self._limited), False, {}
        targets = self._targets.setdefault(self._owner, {})
        self._merge(targets, commands)
        checked: Commands = {}
        if self._unchecked:
            newest = {
                channel: target for channel, target in {**targets, **commands}.items() if channel in self._unchecked
            }
            # An already checked channel may have moved far while another channel held the rig.
            targets_to_send = {**self._withheld, **newest, **commands} if self._holding else newest
            if (over := self._over_limit(targets_to_send, obs)) is not None:
                cause = over
                if not self._hold_logged:
                    self._hold_logged = True
                    logger.warning('The rig holds its commands after the switch to the %s: %s', self._owner, over)
                self._holding = True
            elif newest:
                self._unchecked -= newest.keys()
                checked = newest
                if self._holding:
                    logger.info('The commands of the %s pass to the rig', self._owner)
                    self._holding, self._hold_logged = False, False
            elif switched:
                cause = 'it has no command yet'
                logger.warning('The rig holds its commands after the switch to the %s: %s', owner, cause)
                self._holding = True
        if self._holding:
            self._merge(self._withheld, commands)
            started = switched or not was_holding
            return _RigCommands({}, self._owner, cause if started else None)
        rig = {**self._withheld, **checked, **commands}
        self._withheld = {}
        self._merge(self._sent, rig)
        return _RigCommands(rig)


class SwitchHold(Policy):
    """Run ``policy``, which names its owner in ``control.source``, and give the rig the commands of the owner.
    ``channels`` are the command channels of the rig. After a switch, the rig gets no command while the commands of the
    new owner are over the step limit of an arm in ``step_limits``, by the arm name of its channels, or while the new
    owner has no command yet. ``policy`` also observes ``CONTROL_GRIP``, and ``CONTROL_HELD`` during a hold."""

    def __init__(self, policy: Policy, channels: Collection[str], step_limits: Mapping[str | None, StepLimit]):
        self._policy = policy
        self._channels = tuple(channels)
        self._step_limits = dict(step_limits)

    @telemetry.instrument(profile=telemetry.Level.STEP)
    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        hold = _Hold(self._channels, self._step_limits)
        unpack = UnpackSamples()
        with prepare(self._policy.run(runtime, hold.offered(capabilities))) as run:
            obs = yield hold.inputs(capabilities, run.signature)
            held: dict[str, str] = {}
            while True:
                values = unpack.encode(obs)
                try:
                    step = run.send(select(OverlayMapping(obs, add={**hold.grips(values), **held}), run.signature))
                except StopIteration as end:
                    return end.value
                assert step is not None, 'a policy must yield a Step for each observation'
                rig = hold.step(step.commands, step.outputs.get(control.CONTROL_SOURCE), values)
                outputs = dict(step.outputs)
                held = {} if rig.held_back is None else {control.CONTROL_HELD: rig.held_back}
                if rig.held_back is not None:
                    outputs[control.CONTROL_SOURCE] = control.NO_SOURCE
                    outputs.update(control.shadow_values(rig.held_back, step.commands))
                    if rig.cause is not None:
                        event = control.Event(kind='hold', source=rig.held_back, cause=rig.cause)
                        outputs[control.CONTROL_EVENT] = control.encode_events([event])
                obs = yield Step(rig.commands, step.wake, outputs=outputs)
