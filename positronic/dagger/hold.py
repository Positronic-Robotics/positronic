"""The hold of a DAgger run at each switch: a policy that runs a ``Dagger`` and keeps the commands that the rig got
last, after each change of ``dagger.active_policy``, while the commands of the new owner are far from the arm::

    SwitchHold(Dagger(policy, teleoperator), embodiment.commands, {'left': limit, 'right': limit})

Its policies also observe the grip command that each arm got last (``CONTROL_GRIP``), so a teleoperator that takes
over during a grasp keeps the grip.
"""

import logging
from collections.abc import Collection, Mapping
from typing import Annotated, Any

import numpy as np
from attr import evolve
from pydantic import BaseModel, ConfigDict, Field

from positronic import geom, keys
from positronic.dagger.keys import CONTROL_GRIP
from positronic.drivers.roboarm.command import CartesianDelta, CartesianPosition, JointDelta, JointPosition
from positronic.policy.base import Commands, Policy, PolicyRun, Runtime
from positronic.policy.keys import DAGGER_ACTIVE_POLICY
from positronic.utils import frozen_view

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


# The commands that move the arm once from where it is.
_DELTAS = (CartesianDelta, JointDelta)


def _merge(targets: dict[str, Any], commands: Commands) -> None:
    """Put each absolute command of ``commands`` in ``targets``. A delta command moves the arm once, so its channel has
    no known target after it. A channel that ``commands`` leaves out keeps its target."""
    for channel, command in commands.items():
        if isinstance(command, _DELTAS):
            targets.pop(channel, None)
        else:
            targets[channel] = command


class _Hold:
    """The commands that the rig gets in one run of a ``SwitchHold``. After a switch, the rig keeps the absolute
    commands that it got last while the newest absolute commands of the new owner, or its deltas of the step, are over
    the step limit of an arm in ``step_limits``. The newest commands of an owner are those of the steps in which it
    owned the rig, also before the switch."""

    def __init__(self, channels: Collection[str], step_limits: Mapping[str | None, StepLimit]):
        self._channels = channels
        self._step_limits = step_limits
        # The owner that the outputs named last
        self._owner: str | None = None
        # The newest absolute command on each channel that the rig got, and that each owner sent
        self._sent: dict[str, Any] = {}
        self._targets: dict[str | None, dict[str, Any]] = {}
        self._holding = False
        # The log has the cause of the hold
        self._hold_logged = False

    def grips(self, obs: Mapping[str, Any]) -> dict[str, float]:
        """The ``CONTROL_GRIP`` of each arm with a grip command channel and a grip in ``obs``: the grip command that the
        rig got last, or the measured grip before the first one."""
        grips = {}
        for channel in self._channels:
            base, _, name = channel.partition('.')
            measured = keys.arm_channel(keys.GRIP, name or None)
            if base == keys.TARGET_GRIP and measured in obs:
                grips[keys.arm_channel(CONTROL_GRIP, name or None)] = float(self._sent.get(channel, obs[measured]))
        return grips

    def _over_limit(self, targets: Commands, obs: Mapping[str, Any]) -> str | None:
        limits = self._step_limits.items()
        return next((line for arm, limit in limits if (line := limit.over_limit(arm, targets, obs, self._sent))), None)

    def step(self, commands: Commands, owner: str | None, obs: Mapping[str, Any]) -> Commands:
        """The commands that the rig gets for ``commands``, the commands of the owner. ``owner`` is the owner that the
        outputs of the step name, or ``None`` when they name none."""
        if owner is not None:
            if self._owner is not None and owner != self._owner and self._step_limits:
                self._holding, self._hold_logged = True, False
            self._owner = owner
        targets = self._targets.setdefault(self._owner, {})
        _merge(targets, commands)
        if self._holding:
            if (over := self._over_limit({**targets, **commands}, obs)) is None:
                logger.info('The commands of the %s pass to the rig', self._owner)
                self._holding = False
            else:
                if not self._hold_logged:
                    self._hold_logged = True
                    logger.warning('The rig holds its commands after the switch to the %s: %s', self._owner, over)
                return dict(self._sent)
        _merge(self._sent, commands)
        return commands


class SwitchHold(Policy):
    """Run ``policy``, which names its owner in ``dagger.active_policy``, and give the rig the commands of the owner.
    ``channels`` are the command channels of the rig. After a switch, the rig keeps the commands that it got last while
    the commands of the new owner are over the step limit of an arm in ``step_limits``, by the arm name of its channels.
    ``policy`` also observes ``CONTROL_GRIP``."""

    def __init__(self, policy: Policy, channels: Collection[str], step_limits: Mapping[str | None, StepLimit]):
        self._policy = policy
        self._channels = tuple(channels)
        self._step_limits = dict(step_limits)

    def meta(self) -> dict[str, Any]:
        return self._policy.meta()

    @property
    def real_time(self) -> bool:
        return self._policy.real_time

    def run(self, runtime: Runtime) -> PolicyRun:
        hold = _Hold(self._channels, self._step_limits)
        run = runtime.start(self._policy)
        try:
            obs = yield
            while True:
                try:
                    step = run.send(frozen_view({**obs, **hold.grips(obs)}))
                except StopIteration as end:
                    return end.value
                assert step is not None, 'a policy must yield a Step for each observation'
                commands = hold.step(step.commands, step.outputs.get(DAGGER_ACTIVE_POLICY), obs)
                obs = yield step if commands is step.commands else evolve(step, commands=commands)
        finally:
            run.close()
