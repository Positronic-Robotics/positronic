"""The frame requests, the frame replies and the session parameters of the teleop service.

A session prepares until the teleoperator presses Ready. Then each inference call of the client stack is one frame: the
request is the observation that the stack encodes, and the reply is a chunk of one element.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from positronic_model_server.serialization import DEFAULT_JPEG_QUALITY, check_int_range
from positronic_model_server.spec import NAME, VERSION

from positronic import geom, keys, telemetry
from positronic.policy.base import Capabilities, Obs, Signature
from positronic.policy.codecs import Codec
from positronic.policy.control import CONTROL_WAITING_HELP
from positronic.policy.keys import ANSWER
from positronic.utils import check_finite_positive, check_positive_int

from .clutch import LeadCap, OperatorPosition

# The fields of a frame request. Each camera image of the session is a field under its camera name.
TASK = 'task'
# The pose of an arm, xyz and a wxyz quaternion. The clutch starts control from it. A field of each arm, named by
# `keys.arm_channel`.
EE_POSE = 'ee_pose'
# The observed grip of each arm, named by `keys.arm_channel`.
GRIP = 'grip'
# The joint positions of an arm in radians, a field of each arm that a leader arm drives, named by `keys.arm_channel`.
JOINTS = 'joints'
# The force and the torque on the gripper of each arm that its driver estimates, named by `keys.arm_channel`.
EE_WRENCH = 'ee_wrench'
# The `RobotStatus` value of each arm, named by `keys.arm_channel`.
STATUS = 'status'
# True in a frame reply when the operator holds a fixed target rather than demonstrating a correction.
HOLD = 'hold'
# SessionParams.to_json records this field under the server's effective parameters.
TAKEOVER = 'takeover'


class HelpFields(Codec):
    """Send the waiting help request, return answer presses and record the hold state of each reply."""

    WIRE_NAME = 'teleop_help_fields'

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return Capabilities(parent.observations.intersection({CONTROL_WAITING_HELP}))

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        required = child.required if child is not None else ()
        return Signature(required, optional=(CONTROL_WAITING_HELP,))

    def encode(self, data: Obs) -> dict:
        return {CONTROL_WAITING_HELP: data[CONTROL_WAITING_HELP]} if CONTROL_WAITING_HELP in data else {}

    def _decode_single(self, data: dict) -> dict:
        telemetry.append(HOLD, data.get(HOLD, False), lossless=True)
        return {ANSWER: data[ANSWER]} if ANSWER in data else {}

    def to_spec(self) -> dict[str, Any]:
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION}


class Arms(Enum):
    """The arms that a session drives, as the arm names of their channels."""

    # One arm, on the channels with no arm name. The right controller drives it.
    ONE = keys.ONE_ARM
    # Two arms. The left controller drives the left arm, and the right controller drives the right arm.
    BIMANUAL = keys.BIMANUAL_ARMS

    def arm_fields(self) -> tuple[str, ...]:
        """The fields of a frame request that carry the state of the arms."""
        return tuple(
            keys.arm_channel(field, arm) for arm in self.value for field in (EE_POSE, GRIP, JOINTS, EE_WRENCH, STATUS)
        )


class TeleopInput(Enum):
    """What the teleoperator drives the arms with."""

    # The controllers of the headset
    HEADSET = 'headset'
    # Leader arms (`positronic.teleop.leader`)
    LEADERS = 'leaders'


# The width and the height of each camera image that a frame request carries, and of the view of the headset.
VIEW_SIZE = (640, 480)

# The port of the sessions of a teleop service on a host and a port. The WebXR page is on 5005.
DEFAULT_PORT = 5007
# The port of the window of the teleop service on the loopback address. It also takes the stereo pairs of the run.
WINDOW_PORT = 5006


def default_socket_path() -> Path:
    """The socket of the teleop service: in the runtime directory of the user, or in a directory of the user under
    the temporary directory."""
    runtime = os.environ.get('XDG_RUNTIME_DIR')
    if runtime:
        return Path(runtime) / 'positronic-teleop.sock'
    return Path(tempfile.gettempdir()) / f'positronic-{os.getuid()}' / 'teleop.sock'


def camera_names(value: Any) -> tuple[str, ...]:
    """``value`` as camera names. Raise for a string, or for a list that holds something other than names."""
    if isinstance(value, str) or not isinstance(value, list | tuple) or not all(isinstance(n, str) for n in value):
        raise ValueError(f'cameras must be a list of camera names, got {value!r}')
    return tuple(value)


@dataclass(frozen=True)
class SessionParams:
    """The parameters of a session. A client sets them as JSON values in the query of its address, with an
    ``OperatorPosition`` or ``Arms`` as its name.

    An ``operator_position`` of ``None`` is UMI mode: control is always on, and the hand pose is the robot pose.
    ``arms`` names the arms that the session drives, and so the controllers that drive them.
    ``cameras`` names the cameras that the client sends. ``headset_camera`` names the one that the headset shows;
    ``None`` is the first one. The client sends the camera images as JPEG at ``jpeg_quality``. With a
    ``video_bitrate`` in bits per second, it sends them as H.264 at that bit rate and ``video_fps`` in place of JPEG.
    With a ``hand_cutoff_hz``, a ``HandFilter`` at that cutoff smooths the pose of each controller.
    A ``LeadCap`` holds the target of each arm at most ``lead_cap_m`` and ``lead_cap_deg`` from the pose of the arm.
    With ``takeover``, A takes, pauses or resumes all arms. A tap of B hands back. Tracking loss stops the trial.
    ``stereo_camera`` names one of the cameras that the headset shows in stereo, or ``None`` for no stereo. While the
    session is open, the service asks the `StereoFeed` of that camera in the run for its stereo pairs.
    ``remote`` says that the teleoperator is away from the computer of the service, so no notice shows there.
    With ``tool_rotation``, while the headset shows the wrist camera of an arm, a turn of the hand turns that arm's
    gripper about its own axes (`Tracker`). ``None`` takes the ``tool_rotation`` of the service.
    ``teleop_input`` names the input that drives the arms, by its ``TeleopInput`` name. ``None`` is the input of the
    service.
    """

    operator_position: OperatorPosition | None = OperatorPosition.FRONT
    arms: Arms = Arms.ONE
    cameras: tuple[str, ...] = ()
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    headset_camera: str | None = None
    video_bitrate: int | None = None
    video_fps: int = 30
    hand_cutoff_hz: float | None = None
    lead_cap_m: float | None = None
    lead_cap_deg: float | None = None
    takeover: bool = False
    stereo_camera: str | None = None
    remote: bool = False
    tool_rotation: bool | None = None
    teleop_input: TeleopInput | None = None

    def __post_init__(self) -> None:
        if self.operator_position is not None and not isinstance(self.operator_position, OperatorPosition):
            names = ', '.join(OperatorPosition.__members__)
            raise ValueError(
                f'operator_position must be one of {names}, or null for UMI mode, got {self.operator_position!r}'
            )
        if not isinstance(self.arms, Arms):
            raise ValueError(f'arms must be one of {", ".join(Arms.__members__)}, got {self.arms!r}')
        if not isinstance(self.takeover, bool):
            raise ValueError(f'takeover must be a boolean, got {self.takeover!r}')
        if not isinstance(self.remote, bool):
            raise ValueError(f'remote must be a boolean, got {self.remote!r}')
        if self.tool_rotation is not None and not isinstance(self.tool_rotation, bool):
            raise ValueError(f'tool_rotation must be a boolean or null, got {self.tool_rotation!r}')
        if self.teleop_input is not None and not isinstance(self.teleop_input, TeleopInput):
            names = ', '.join(TeleopInput.__members__)
            raise ValueError(f'teleop_input must be one of {names}, or null, got {self.teleop_input!r}')
        if self.takeover and self.operator_position is None:
            raise ValueError('takeover requires a clutch (no UMI mode)')
        check_int_range(self.jpeg_quality, 0, 100, 'jpeg_quality')
        if self.video_bitrate is not None:
            check_positive_int(self.video_bitrate, 'video_bitrate')
        check_positive_int(self.video_fps, 'video_fps')
        if self.hand_cutoff_hz is not None:
            check_finite_positive(self.hand_cutoff_hz, 'hand_cutoff_hz')
        for name, cap in (('lead_cap_m', self.lead_cap_m), ('lead_cap_deg', self.lead_cap_deg)):
            if cap is not None:
                check_finite_positive(cap, name)
        if fields := {TASK, *self.arms.arm_fields()} & set(self.cameras):
            raise ValueError(f'a camera name must not be a field of a frame request, got {sorted(fields)}')
        for name, camera in (('headset_camera', self.headset_camera), ('stereo_camera', self.stereo_camera)):
            if camera is not None and camera not in self.cameras:
                raise ValueError(f'{name} must be one of the cameras {list(self.cameras)}, got {camera!r}')

    @classmethod
    def from_json(cls, operator_position: Any, arms: Any, cameras: Any, **params: Any) -> SessionParams:
        """The parameters that the JSON values of a session name. Raise for a name that is no ``OperatorPosition``, no
        ``Arms`` or no ``TeleopInput``."""
        if isinstance(operator_position, str):
            operator_position = OperatorPosition.__members__.get(operator_position, operator_position)
        if isinstance(arms, str):
            arms = Arms.__members__.get(arms, arms)
        if isinstance(teleop_input := params.get('teleop_input'), str):
            params['teleop_input'] = TeleopInput.__members__.get(teleop_input, teleop_input)
        return cls(operator_position, arms, camera_names(cameras), **params)

    def to_json(self) -> dict[str, Any]:
        """The parameters as JSON values."""
        values = asdict(self).items()
        return {name: value.name if isinstance(value, Enum) else value for name, value in values}

    def operator(self) -> geom.Transform3D | None:
        """The transform of the operator position, or ``None`` in UMI mode."""
        return None if self.operator_position is None else self.operator_position.value

    def lead_cap(self) -> LeadCap:
        """The cap on the lead of each target."""
        turn = None if self.lead_cap_deg is None else math.radians(self.lead_cap_deg)
        return LeadCap(self.lead_cap_m, turn)


def session_query(**params: Any) -> str:
    """``params`` as the query of a session address, each value as a JSON literal. Raise for a name or a value that
    ``SessionParams`` refuses."""
    SessionParams.from_json(**{**SessionParams().to_json(), **params})
    return urlencode({name: json.dumps(value) for name, value in params.items()})
