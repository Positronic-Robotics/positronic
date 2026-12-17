"""The ``EnvAdapter`` interface: the per-benchmark canonical<->raw mappings, on the client side.

``RemoteEnvControlSystem`` is a dumb translator — it moves data between pimm signals and this adapter.
The adapter is the smart half: it maps the env's own task records into trial params, turns the Harness's
commands into the env's raw action (owning what to hold between them), maps raw observations back to
canonical signals — policy-facing and privileged ground-truth kept separate — and reads the terminal. Each
benchmark ships one adapter (``vendors/``-style); the native ``MujocoSim`` fixture is the reference. ``SpecAdapter``
is the base of the adapter of each env server that a robot spec drives.
"""

from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, NamedTuple, final

import numpy as np

import pimm
from positronic import geom, keys
from positronic.drivers.roboarm import command as roboarm_command
from positronic.simulator.env_server import protocol, wire_values
from positronic.simulator.env_server.arm_observations import arm_observations
from positronic.simulator.robot_spec import DataSpec, Engine, arm_channels, engine_value, grip_arms


class EnvAdapter(ABC):
    """The mappings between the canonical embodiment contract and an env's raw wire payloads.

    ``arms`` and ``grip_arms`` state the arms of the robot and the arms with a grip; the embodiment names its channels
    from them. ``camera_extras`` states the depth and pose keys that ``observations`` gives beside the camera images.
    """

    @abstractmethod
    def task_params(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The env's own task records -> one trial params dict per task; the mirror of ``reset_token``."""

    @abstractmethod
    def reset_token(self, params: dict[str, Any]) -> Any:
        """The environment's reset token for the trial parameters.

        Called at each trial start; clear any per-trial command state here.
        """

    @property
    @abstractmethod
    def arms(self) -> Sequence[str | None]:
        """The arms of the robot, as its channels name them. The arm of a one-arm robot is None."""

    @property
    @abstractmethod
    def grip_arms(self) -> Sequence[str | None]:
        """The arms in ``arms`` that have a grip channel."""

    @property
    def camera_extras(self) -> Sequence[str]:
        """The depth and pose keys that ``observations`` gives beside the camera images. None here."""
        return ()

    def check_reset(self, params: dict[str, Any], frame: dict[str, Any]) -> None:
        """Raise when the env's reset answer ``frame`` does not serve the trial ``params``. Any answer serves here."""
        return None

    @abstractmethod
    def action(self, commands: dict[str, pimm.Message | None]) -> dict[str, Any]:
        """The latest command per channel -> the raw action the env steps; ``None`` where nothing is new.

        A channel delivers a command only when one comes due, so the adapter owns what happens in between —
        e.g. hold the last commanded value, the absolute-mode invariant.
        """

    @abstractmethod
    def observations(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        """An env's raw observation payload -> the canonical, policy-facing observation signals."""

    @abstractmethod
    def privileged(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        """An env's raw payload -> the privileged ground-truth signals: recorded, never fed to the policy.

        The split mirrors ``Embodiment.observations`` against ``Eval.privileged``. The env exposes one raw
        payload; the adapter routes ground-truth (full sim state, a real scale) here so it can never reach
        the policy.
        """

    @abstractmethod
    def terminal(self, result: dict[str, Any]) -> dict[str, Any] | None:
        """A ``step`` result -> a non-empty ``done`` payload when the trial has ended, else ``None``.

        ``done`` is truthy-valued: a non-empty payload ends the trial and is recorded into the episode's
        static data; ``None`` or an empty ``{}`` keeps it running. ``{}`` is reserved as the non-terminal
        value ``reset`` republishes to clear the prior trial's terminal. Each name of the payload is under
        ``eval_keys.NAMESPACE``.
        """


def _in_env_control_frame(cmd: Any, env_control_frame: geom.Transform3D, measured: geom.Transform3D | None) -> Any:
    """A command against the embodiment's ``GRIPPER_SITE``, re-expressed in the frame the env measures and drives.

    ``measured`` is the env's last measured pose in that frame, or None before the first observation.
    """
    match cmd:
        case roboarm_command.CartesianPosition(pose, mode):
            return roboarm_command.CartesianPosition(pose=pose * env_control_frame, mode=mode)
        case roboarm_command.CartesianDelta(delta, frame, mode):
            env_frame = env_control_frame.inv * frame
            if np.allclose(env_frame.as_matrix, np.eye(4)):
                return roboarm_command.CartesianDelta(delta, env_frame, mode)
            # The wire carries a delta only at the env frame, so compose it here at the pose the env measured.
            # The env moves only when stepped, so that pose is where the arm is when the command applies.
            if measured is None:
                raise ValueError('a CartesianDelta outside the env control frame needs a measured pose first')
            target = cmd.apply(measured * env_control_frame.inv)
            return roboarm_command.CartesianPosition(pose=target * env_control_frame, mode=mode)
        case _:
            return cmd


def _wire_command(cmd: Any) -> dict[str, Any]:
    """The held command as a positronic-free payload the server decodes (no ``geom``/``roboarm`` on its side).

    A pinned control mode rides along under ``mode``; whether the env honors it is the env's.
    """
    wire: dict[str, Any]
    rep = geom.Rotation.Representation.ROTATION_MATRIX
    match cmd:
        case roboarm_command.CartesianPosition(pose):
            wire = {protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: pose.as_vector(rep)}
        case roboarm_command.JointPosition(positions):
            wire = {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: positions}
        case roboarm_command.JointDelta(velocities):
            wire = {protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: velocities}
        case roboarm_command.CartesianDelta(delta, frame):
            # The env anchors a delta on the pose it measures, which is its control frame and nowhere else, so
            # a delta still expressed somewhere else has no faithful wire form.
            if not np.allclose(frame.as_matrix, np.eye(4)):
                raise ValueError('CartesianDelta outside the env control frame cannot be sent to a remote env')
            wire = {protocol.COMMAND_TYPE: protocol.CARTESIAN_DELTA, protocol.COMMAND_DELTA: delta.as_vector(rep)}
        case None:
            return {protocol.COMMAND_TYPE: protocol.HOLD}
        case other:
            raise ValueError(f'no wire encoding for robot_command {type(other).__name__}')
    if cmd.mode is not None:
        wire[protocol.COMMAND_MODE] = roboarm_command.to_wire(cmd.mode)
    return wire


def control_frames(spec: DataSpec, engine: Engine) -> dict[str | None, geom.Transform3D]:
    """The control frame of each arm of ``spec``, with the values for ``engine``, by channel arm name. An arm that gives
    no control frame is at ``GRIPPER_SITE``."""
    frames = {}
    for arm in arm_channels(spec):
        frame = spec.arms[arm.name].control_frame
        if frame is None:
            frames[arm.channel_arm] = geom.Transform3D.identity
        else:
            rotation = geom.Rotation.from_quat(engine_value(frame.rot_wxyz, engine))
            frames[arm.channel_arm] = geom.Transform3D(np.array(engine_value(frame.pos, engine)), rotation)
    return frames


class _Measured(NamedTuple):
    """What the env last measured of one arm, in the frame it measures and drives."""

    pose: geom.Transform3D
    joints: np.ndarray


class WireCommandAdapter(EnvAdapter):
    """An adapter whose action is one wire payload per command channel.

    The command side of every remote benchmark adapter: it holds an absolute setpoint until the next command
    arrives. A joint delta becomes the absolute target ``q + delta`` at the measured joints and is held the same
    way, as the arm's driver holds it. A Cartesian delta fires once. All action *encoding* — how the tagged
    command becomes the env's native action — stays server-side with the env's own model. Subclasses implement
    ``_reset_token`` (the base clears the per-trial command state around it) and keep the task, observation and
    terminal mappings to themselves.
    """

    def __init__(
        self,
        control_frames: Mapping[str | None, geom.Transform3D] | None = None,
        grip_arms: Sequence[str | None] | None = None,
    ):
        """``control_frames`` gives, for each arm of the robot, the frame that the env measures and drives the arm at,
        measured from the embodiment's ``GRIPPER_SITE``. The arm of a one-arm robot is None. None gives one arm at
        ``GRIPPER_SITE``. The adapter moves each command of an arm into its frame, and each observation out of it.
        ``grip_arms`` names the arms that have a grip channel, and None names each arm."""
        frames = {None: geom.Transform3D.identity} if control_frames is None else control_frames
        self._arms = tuple(frames)
        self._grip_arms = self._arms if grip_arms is None else tuple(grip_arms)
        if unknown := [arm for arm in self._grip_arms if arm not in self._arms]:
            raise ValueError(f'grip_arms names {unknown}, which are not in the arms {list(self._arms)}')
        self._control_frames = {keys.arm_channel(keys.ROBOT_COMMAND, arm): frame for arm, frame in frames.items()}
        self._measured: dict[str, _Measured] = {}  # per command channel
        self._reset_command_state()

    @property
    def arms(self) -> Sequence[str | None]:
        return self._arms

    @property
    def grip_arms(self) -> Sequence[str | None]:
        return self._grip_arms

    def control_frame(self, arm: str | None = None) -> geom.Transform3D:
        """The frame that the env measures and drives ``arm`` at, measured from ``GRIPPER_SITE``."""
        return self._channel_frame(keys.arm_channel(keys.ROBOT_COMMAND, arm))

    def _channel_frame(self, channel: str) -> geom.Transform3D:
        if channel not in self._control_frames:
            arms = ', '.join(map(repr, self._arms))
            one_arm = ' (the arm of a one-arm robot)' if self._arms == (None,) else ''
            raise ValueError(f'no arm has the command channel {channel!r}; the arms are {arms}{one_arm}')
        return self._control_frames[channel]

    def _measure(self, env_pose: geom.Transform3D, joints: np.ndarray, arm: str | None = None) -> geom.Transform3D:
        """The pose the env measures for ``arm``, at ``GRIPPER_SITE``. The pose and ``joints`` also anchor that
        arm's next delta.

        ``arm`` is None on a one-arm robot, whose command channel has the bare name.
        """
        channel = keys.arm_channel(keys.ROBOT_COMMAND, arm)
        self._measured[channel] = _Measured(env_pose, np.array(joints))
        return env_pose * self._channel_frame(channel).inv

    def _reset_command_state(self) -> None:
        self._held: dict[str, Any] = {}  # last command per channel — re-sent until the next one arrives

    @final
    def reset_token(self, params: dict[str, Any]) -> Any:
        self._reset_command_state()
        return self._reset_token(params)

    @abstractmethod
    def _reset_token(self, params: dict[str, Any]) -> Any:
        """The trial's params -> the env's opaque reset token; the command state is already cleared."""

    def action(self, commands: dict[str, pimm.Message | None]) -> dict[str, Any]:
        for name, msg in commands.items():
            if msg is not None and msg.updated:
                self._held[name] = msg.data
        return {name: self._channel_payload(name) for name in commands}

    @staticmethod
    def _joint_target(measured: _Measured | None, delta: np.ndarray) -> np.ndarray:
        """The absolute joint target of ``delta`` applied at the measured joints."""
        if measured is None:
            raise ValueError('a JointDelta needs the measured joints first')
        delta = np.asarray(delta, dtype=np.float64)
        if delta.shape != measured.joints.shape:
            raise ValueError(f'joint delta {delta.shape} vs measured joints {measured.joints.shape}')
        return measured.joints + delta

    def _channel_payload(self, name: str) -> Any:
        if not keys.is_robot_command(name):
            return self._held.get(name, 0.0)
        # The server maps the held command into its controller's action. Re-sending a stale delta would
        # re-compose it against the moving arm every tick, so a delta is never held as a delta.
        cmd = self._held.get(name)
        measured = self._measured.get(name)
        match cmd:
            case roboarm_command.JointDelta(velocities, mode):
                # The driver's target ``q + delta`` holds until the next command, so a gap between commands
                # does not move the arm under a torque the target does not balance.
                cmd = self._held[name] = roboarm_command.JointPosition(self._joint_target(measured, velocities), mode)
            case roboarm_command.CartesianDelta():
                # A one-shot relative motion, forwarded once then dropped: after it the arm holds its measured pose.
                self._held.pop(name)
        pose = None if measured is None else measured.pose
        return _wire_command(_in_env_control_frame(cmd, self._channel_frame(name), pose))


class SpecAdapter(WireCommandAdapter):
    """The mappings between the canonical embodiment and an env server that runs the robot of ``spec`` on ``engine``.

    ``camera_set`` names the entry of ``camera_sets`` that the server renders; None names every camera.
    ``camera_extras`` names the depth and pose keys that the run asks the cameras for each step. A camera whose
    ``parent`` for ``engine`` is in ``fixed_links`` is fixed, and sends no pose each step. Each subclass gives the task
    records, the reset token, the privileged signals beside ``gt_state`` and the terminal of its server.
    """

    def __init__(
        self,
        spec: DataSpec,
        engine: Engine,
        camera_set: str | None,
        camera_extras: Iterable[str],
        fixed_links: Collection[str],
    ):
        super().__init__(control_frames(spec, engine), grip_arms(spec))
        self._camera_extras = tuple(camera_extras)
        wire_values.check_extras(spec, engine, camera_set, fixed_links, self._camera_extras)
        images = [camera.wire for camera in wire_values.cameras(spec, camera_set).values()]
        depths = [key for key in self._camera_extras if key.endswith(protocol.DEPTH_SUFFIX)]
        self._frames = [*images, *depths]
        self._poses = [key for key in self._camera_extras if key.endswith(protocol.POSE_SUFFIX)]

    @property
    def camera_extras(self) -> Sequence[str]:
        return self._camera_extras

    def observations(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        obs = arm_observations(raw_obs, self._arms, self._grip_arms, self._measure)
        for wire in self._frames:
            obs[wire] = pimm.shared_memory.NumpySMAdapter.lazy_init(np.ascontiguousarray(raw_obs[wire]), None)
        for wire in self._poses:
            obs[wire] = np.asarray(raw_obs[wire], dtype=np.float64)
        return obs

    def privileged(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        return {protocol.GT_STATE: raw_obs[protocol.GT_STATE]}
