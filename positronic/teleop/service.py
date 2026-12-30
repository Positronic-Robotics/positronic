"""The teleop service: the headset on one side, one teleop session of a ``RemotePolicy`` on the other.

``positronic teleop`` runs it beside a run whose policy dials its socket. It is a model server: the preparation of a
session waits for Ready, and each frame request gets targets for the arms under control. Each session declares stock
components only in its client stack. The service keeps the trial state and the clutch, so the input of the
teleoperator stays in this process. The headset page shows the camera images of the run and the state of the trial.
The teleoperator uses the buttons of the right controller. In a bimanual session, the left controller drives the left
arm.
"""

import _thread
import logging
import math
import os
import stat
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence, Set
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from enum import Enum, IntEnum, StrEnum
from functools import partial, reduce
from operator import and_
from pathlib import Path
from types import MappingProxyType
from typing import Any

import cv2
import numpy as np
from positronic_model_server.server import Model, ModelServer, PreparationCancelled, Session
from positronic_model_server.server_wire import ServedAddress
from positronic_model_server.websocket_wire import ServedUnixSocket, WebsocketWire
from positronic_wire import wire

from positronic import geom, keys
from positronic.dataset.transforms.image import Resample, ResizeMode, transform_frame
from positronic.drivers.roboarm import RobotStatus
from positronic.drivers.roboarm.command import ControlModeType
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame
from positronic.drivers.webxr import LEFT, RIGHT, ControllerButtons, Frontend
from positronic.gui.video_stream import AnnexBDecoder
from positronic.offboard.client import DEFAULT_RECONNECT_DEADLINE, LIVE_FRAME_TIMEOUT_S
from positronic.policy import keys as policy_keys
from positronic.policy.base import PolicyEnd
from positronic.policy.codecs import (
    AbsoluteJointsAction,
    AbsolutePositionAction,
    ChangeEEFrame,
    EncodeImages,
    EncodeVideo,
    EndCommand,
    JpegEncoder,
    Metadata,
    SelectObservationFields,
    SetControlMode,
    StateObservationCodec,
)
from positronic.policy.codecs.image import image_observation
from positronic.policy.codecs.metadata import ACTION
from positronic.policy.control import CONTROL_GRIP, CONTROL_WAITING_HELP
from positronic.policy.help import AnswerPress, HelpAnswer, HelpKind, WaitingHelp
from positronic.policy.keys import END
from positronic.policy.needs import observations_entry
from positronic.policy.processors import EndOnField, HoldLatestCommands
from positronic.policy.sequential import Sequential
from positronic.utils import check_finite_nonnegative, check_finite_positive

from .clutch import CONTROLLER_AXES, HandFilter, OperatorPosition, Tracker
from .contact import ContactChange, ContactSense
from .controls import Control, ControlSample, hand_back_tap_sec
from .leader import KeyClutch, LeaderArm, LeaderFollow, LeaderLink
from .protocol import (
    EE_POSE,
    EE_WRENCH,
    GRIP,
    HOLD,
    JOINTS,
    STATUS,
    TASK,
    VIEW_SIZE,
    Arms,
    HelpFields,
    SessionParams,
    TeleopInput,
    camera_names,
)

logger = logging.getLogger(__name__)

QUAT = geom.Rotation.Representation.QUAT


class Button(IntEnum):
    """The index of each button in the values that the headset page sends for a controller, in the xr-standard
    gamepad layout."""

    TRIGGER = 0
    # The phone pad uses the otherwise unused squeeze slot.
    RELEASE = 1
    STICK = 3
    A = 4
    B = 5
    # The left controller has X and Y at the indices of A and B.
    X = 4


class Event(StrEnum):
    """A press that the teleoperator made since the previous frame."""

    # Turn control on or off.
    CLUTCH = 'clutch'
    # End the episode: the teleoperator thinks that the task is done.
    COMPLETE = 'complete'
    # End the episode: the teleoperator stops before the task is done.
    GIVE_UP = 'give_up'
    # Answer the approve request that waits.
    YES = 'yes'
    NO = 'no'
    # Release the arms on an explicit press or a short confirm tap.
    HAND_BACK = 'hand_back'


class ReadyAnswer(Enum):
    """The answer of the teleoperator to the wait for Ready."""

    READY = 'ready'
    CANCELLED = 'cancelled'


class ResumeOutcome(Enum):
    """The outcome of a try to resume a dropped trial."""

    RESUMED = 'resumed'
    NO_DROPPED_TRIAL = 'no_dropped_trial'


class HeadsetControls:
    """The controls that the buttons of one controller of the headset give, by ``layout``. A button is down at
    ``hold_threshold`` or above. A sample with a press count that went down, or with another number of counts, is of a
    page that loaded again, so its counts are the counts to count from."""

    def __init__(self, layout: Mapping[Control, Button], hold_threshold: float = 0.6):
        if not 0 < hold_threshold <= 1:
            raise ValueError(f'hold_threshold must be in (0, 1], got {hold_threshold}')
        self._layout = dict(layout)
        self._hold_threshold = hold_threshold
        self._presses: tuple[int, ...] | None = None

    def sample(self, buttons: ControllerButtons) -> ControlSample:
        previous, self._presses = self._presses, buttons.presses
        restarted = (
            previous is None
            or len(previous) != len(buttons.presses)
            or any(now < before for now, before in zip(buttons.presses, previous, strict=True))
        )
        layout = self._layout if buttons.touch is None else {**self._layout, Control.RELEASE: Button.RELEASE}
        return ControlSample(
            frozenset(control for control, button in layout.items() if buttons.values[button] >= self._hold_threshold),
            {control: buttons.presses[button] for control, button in layout.items()},
            restarted,
            {}
            if buttons.press_views is None
            else {control: buttons.press_views[button] for control, button in layout.items()},
            held_ms={}
            if buttons.held_ms is None
            else {control: buttons.held_ms[button] for control, button in layout.items()},
        )


# The control that each button of a controller gives, by controller. The headset page uses Y and the stick of the left
# controller.
HEADSET_LAYOUT: Mapping[str, Mapping[Control, Button]] = MappingProxyType({
    RIGHT: MappingProxyType({Control.CLUTCH: Button.A, Control.CONFIRM: Button.B, Control.CANCEL: Button.STICK}),
    LEFT: MappingProxyType({Control.CLUTCH: Button.X}),
})


# The name in the view of each control of the right controller, for a controller in the hand
HEADSET_CONTROL_NAMES: Mapping[Control, str] = MappingProxyType({
    Control.CLUTCH: 'A',
    Control.CONFIRM: 'B',
    Control.CANCEL: 'the right stick',
})

# The name in the view of each control that a key of the operator window gives. The clutch is the key clutch.
WINDOW_CONTROL_NAMES: Mapping[Control, str] = MappingProxyType({Control.CONFIRM: 'Enter', Control.CANCEL: 'Esc'})
# The name in the view of the key that turns the key clutch on and off
KEY_CLUTCH_NAME = 'Space'


@dataclass(frozen=True)
class InputControls:
    """A teleop input, and the name in the view of each control that its operator presses."""

    teleop_input: TeleopInput
    names: Mapping[Control, str]

    @property
    def uses_leaders(self) -> bool:
        return self.teleop_input is TeleopInput.LEADERS

    @property
    def keys_only(self) -> bool:
        """Whether the clutch key is the only clutch, as with the window keys and no pedal."""
        return Control.CLUTCH not in self.names

    def clutch_name(self, controller: str) -> str:
        """The name of the button that turns control on and off on ``controller``. Leaders take it from the right."""
        return 'X' if controller == LEFT else self.names.get(Control.CLUTCH, KEY_CLUTCH_NAME)


class ControlMap:
    """The controls of one device as the answers and the events of a session.

    - The clutch: control on or off.
    - Confirm: Ready while the service waits for it, and Yes while an approve request waits. A hold in the trial is
      Complete. A short tap in a takeover hands back unless the device provides a dedicated Release button.
    - Cancel: Cancel while the service waits for Ready, and No while an approve request waits. A hold is Give up.

    A press is a step of the press count of the control, and a hold is a control that is down for ``hold_sec``.
    """

    def __init__(self, hold_sec: float):
        check_finite_positive(hold_sec, 'hold_sec')
        self._hold_ns = round(hold_sec * 1e9)
        self._tap_ns = round(hand_back_tap_sec(hold_sec) * 1e9)
        self._hand_back_press: int | None = None
        # The time at which each control went down, while it is down.
        self._down_since: dict[Control, int] = {}
        # The controls whose press did something already, until they go up.
        self._used: set[Control] = set()
        # The press counts of the previous sample. The first sample sets them, so a device that pressed before it
        # connected presses nothing.
        self._presses: Mapping[Control, int] | None = None
        # The controls that the last sample pressed
        self.pressed: Set[Control] = frozenset()
        # Whether the last sample released confirm too late for a tap and too early for a hold
        self.missed_tap = False

    def _new_presses(self, sample: ControlSample, now_ns: int) -> dict[Control, int]:
        """Record the state of the controls, and return the number of presses of each control since the previous
        sample."""
        presses = self._count_presses(sample, now_ns)
        self.pressed, self.missed_tap = presses.keys(), False
        return presses

    def _count_presses(self, sample: ControlSample, now_ns: int) -> dict[Control, int]:
        """Record the state of the controls, and count the presses of each control since the previous sample. A sample
        of a device that counts again, or with a count that went down, presses nothing. A control that is down across
        a restart of its device holds only after it goes up."""
        for control in self._down_since.keys() - sample.down:
            del self._down_since[control]
        self._used &= sample.down
        for control in sample.down - self._down_since.keys():
            self._down_since[control] = now_ns
        if sample.restarted:
            self._used.update(self._down_since)
        previous, self._presses = self._presses, sample.presses
        if previous is None or sample.restarted or previous.keys() != sample.presses.keys():
            return {}
        if any(count < previous[control] for control, count in sample.presses.items()):
            return {}
        presses = {
            control: count - previous[control] for control, count in sample.presses.items() if count > previous[control]
        }
        # A higher count proves a release, even if we missed every sample with the button up.
        for control in sample.down & presses.keys():
            self._down_since[control] = now_ns
            self._used.discard(control)
        return presses

    def observe(self, sample: ControlSample, now_ns: int) -> None:
        """Record the state of the controls, outside a trial. A press here does nothing, and a control that is down
        here does not hold in the next."""
        self._new_presses(sample, now_ns)
        self.cancel_holds()

    def cancel_holds(self) -> None:
        """Cancel the holds of the controls that are down. Each of them holds again only after it goes up."""
        self._used.update(self._down_since)
        self._hand_back_press = None

    def cancel_confirm(self) -> None:
        """A tap or hold cannot cross an approval request, even between two samples."""
        if Control.CONFIRM in self._down_since:
            self._used.add(Control.CONFIRM)
        self._hand_back_press = None

    def _is_held(self, control: Control, sample: ControlSample, now_ns: int) -> bool:
        since = self._down_since.get(control)
        if since is None or control in self._used or now_ns - since < self._hold_ns:
            return False
        elapsed = sample.held_ms.get(control)
        return elapsed is None or elapsed * 1_000_000 >= self._hold_ns

    def ready_answer(self, sample: ControlSample, now_ns: int) -> ReadyAnswer | None:
        new_presses = self._new_presses(sample, now_ns)
        # A control that is down before the trial runs does not hold in it.
        self.cancel_holds()
        if Control.CONFIRM in new_presses:
            return ReadyAnswer.READY
        if Control.CANCEL in new_presses:
            return ReadyAnswer.CANCELLED
        return None

    def events(
        self,
        sample: ControlSample,
        now_ns: int,
        answers: bool = False,
        hand_back: bool = False,
        *,
        unseen: Collection[Control] = (),
    ) -> list[Event]:
        """The events of ``sample``. An odd number of presses of the clutch since the previous sample gives one clutch
        event. An even number gives two, so control that is on turns off and on again, at the new place of the hand.
        With ``answers``, a press of confirm or cancel answers a visible request. A press in ``unseen`` cannot answer.
        An answer does not hold. A tap needs an observed press and release during the same takeover."""
        since = self._down_since.get(Control.CONFIRM)
        new_presses = self._new_presses(sample, now_ns)
        clutches = new_presses.get(Control.CLUTCH, 0)
        events = [Event.CLUTCH] * (0 if clutches == 0 else 1 if clutches % 2 else 2)
        for control, answer in ((Control.CONFIRM, Event.YES), (Control.CANCEL, Event.NO)):
            if answers and control in new_presses and control not in unseen:
                self._used.add(control)
                events.append(answer)
        press, self._hand_back_press = self._hand_back_press, None
        # A pause can replace the prompt between the two edges of a valid tap.
        count = sample.presses.get(Control.CONFIRM)
        accepted = press is not None and count == press
        if Control.RELEASE in sample.presses:
            if hand_back and not answers and Control.RELEASE in new_presses and Control.RELEASE not in unseen:
                events.append(Event.HAND_BACK)
        elif hand_back and not answers and not sample.restarted and (accepted or Control.CONFIRM not in unseen):
            if Control.CONFIRM in sample.down:
                # WebXR resets the count to zero for stale input. A script retains its Ready count
                # without adding a new press that could approve a request.
                if count and (accepted or (since is None and new_presses.get(Control.CONFIRM, 0) <= 1)):
                    self._hand_back_press = count
            # The pending press expires here even if a short tap reaches the service late.
            elif accepted and since is not None:
                held_ms = sample.held_ms.get(Control.CONFIRM)
                if now_ns - since <= self._tap_ns and (held_ms is None or held_ms * 1_000_000 <= self._tap_ns):
                    events.append(Event.HAND_BACK)
                else:
                    self.missed_tap = True
        # A pause changes the prompt, but an uninterrupted hold still means Complete.
        if answers or (Control.CONFIRM in unseen and (since is None or Control.CONFIRM in new_presses)):
            self.cancel_confirm()
        if self._is_held(Control.CONFIRM, sample, now_ns):
            self._used.add(Control.CONFIRM)
            events.append(Event.COMPLETE)
        if self._is_held(Control.CANCEL, sample, now_ns):
            self._used.add(Control.CANCEL)
            events.append(Event.GIVE_UP)
        return events


class Phase(StrEnum):
    """Where the service is in a trial."""

    IDLE = 'idle'
    # A run with a teleop episode started, and its trial does not wait for Ready yet.
    HEADS_UP = 'heads_up'
    READY_WAIT = 'ready_wait'
    RUNNING = 'running'
    ENDED = 'ended'


class NotWaiting(Exception):
    """No trial waits for Ready."""


class NoLeaderTrial(Exception):
    """No trial that leader arms drive runs."""


class StereoNotFed(Exception):
    """A session names a stereo camera, and no stereo pair of that camera comes."""


class TrialNotStarted(Exception):
    """The teleoperator cancelled the trial, or was not ready within the ready limit of the service."""


@dataclass(frozen=True)
class TrialState:
    """The trial that the service holds, and the count of the heads-ups that started."""

    phase: Phase
    task: str
    control: bool
    cameras: tuple[str, ...]
    # A sample that tracks a controller came within the silence limit
    tracked: bool
    # The count of the heads-ups that started
    heads_ups: int
    # The teleoperator is away from the computer of the service (`SessionParams.remote`)
    remote: bool = False
    # The start of this single-arm takeover on the service clock. No ordinary or bimanual trial has one.
    takeover: int | None = None
    # When the tracking or camera evidence of this takeover expires on the service's monotonic clock.
    valid_until: float | None = None
    # The time until the key clutch holds, 0 while it holds, or None while it is off (`KeyClutch`)
    key_clutch_in: float | None = None
    # Only a trial with one relative controller accepts touch samples with this identifier.
    touch_trial: str | None = None
    touch_grip: float | None = None
    # A headset takeover can hold the arms while the wearer moves their hands. None outside this mode.
    paused: bool | None = None
    # What a tap of Confirm does in the running trial. A hold can still end the trial.
    confirm_tap: Event | None = None
    # Ready starts the model and the leader clutch must stay down to drive.
    leader_takeover: bool = False
    # Changes when Ready, the action of a tap or the request it answers changes.
    button_view: int = 0
    approval_number: int | None = None
    # The station window must show this prompt for a physical pedal or a phone without video.
    needs_window_prompt: bool = False
    # A tap released the controls. The model has yet to take its next frame.
    handing_back: bool = False
    # The first observation brings the task and the instructions for engaging the arms.
    waiting_for_robot: bool = False
    # The input of the trial, or the input of a session that names none while no trial runs
    teleop_input: TeleopInput = TeleopInput.HEADSET


# The use of Y and the stick on the left controller, at the bottom of the view
CAMERA_HINT = 'Y: next camera. Hold Y: change panel. Press left stick: recenter'
# The width of the column of the view that shows the other cameras of the session, half the width of the main camera
OTHERS_WIDTH = VIEW_SIZE[0] // 2

# The controller that drives each arm, by the arm name of its channels. The one arm of a one-arm session has none.
ARM_CONTROLLERS: dict[str | None, str] = {None: RIGHT, keys.LEFT_ARM: LEFT, keys.RIGHT_ARM: RIGHT}
# The wrist camera of each arm, by the arm name of its channels
WRIST_CAMERAS: dict[str | None, str] = {
    None: keys.WRIST_IMAGE,
    keys.LEFT_ARM: keys.WRIST_LEFT_IMAGE,
    keys.RIGHT_ARM: keys.WRIST_RIGHT_IMAGE,
}


@dataclass(frozen=True)
class CameraState:
    """The cameras that the headset page offers: the cameras of the run, or of the station before a run sends one;
    the ones whose images come now; the one that the headset shows; and the one that the teleoperator chose, or
    ``None`` for the camera of the session."""

    names: tuple[str, ...]
    live: tuple[str, ...]
    shown: str | None
    chosen: str | None


@dataclass(frozen=True)
class CameraFeed:
    """The images of one camera that reached the service: their rate in Hz over the last ``TeleopService.FEED_SEC``,
    and the seconds since the last one."""

    rate_hz: float
    age_sec: float


@dataclass(frozen=True)
class _Sample:
    """What the headset or the pedal sent last, by controller, and its `time.monotonic_ns()` instant: the poses and the
    buttons of the controllers that the headset tracks, and the controls of each controller. A pedal gives the controls
    of the right controller, with no pose and no buttons. ``poses`` go through the hand filter of the trial, and
    ``hands`` are the poses as the headset sent them."""

    taken_ns: int
    poses: Mapping[str, geom.Transform3D | None]
    buttons: Mapping[str, ControllerButtons]
    controls: Mapping[str, ControlSample]
    hands: Mapping[str, geom.Transform3D | None]


@dataclass(frozen=True)
class Badge:
    """A line of the view in black on a box of ``colour``, an RGB colour."""

    text: str
    colour: tuple[int, int, int]


@dataclass(frozen=True)
class StereoLayout:
    """How the headset page shows a side-by-side view: the horizontal field of view of one rectified eye in degrees, the
    width and the height of one eye in pixels, and the pitch of the camera below the horizontal in degrees."""

    hfov_deg: float
    eye_size: tuple[int, int]
    pitch_deg: float


@dataclass(frozen=True)
class HeadsetView:
    """The image for the headset, and its stereo layout, or ``None`` for a mono image."""

    image: np.ndarray
    stereo: StereoLayout | None
    # The controls printed on this headset image, even if the service changed while rendering it.
    button_view: int = 0


@dataclass(frozen=True)
class ViewText:
    """The text of the headset view: the lines at its top, each plain text or a badge, and the smaller lines at its
    bottom."""

    lines: tuple[str | Badge, ...]
    footer: tuple[str, ...]


@dataclass(frozen=True)
class _StereoPair:
    """The last stereo pair of the stereo camera: the left eye and the right eye side by side, the horizontal field of
    view of one eye in degrees, and its `time.monotonic()` instant."""

    pair: np.ndarray
    hfov_deg: float
    taken_at: float


class TeleopService:
    """Serve one teleop session at a time at ``served_address``, as a model server.

    With no ``auth_token``, a host and a port serve open to each peer that reaches them. The Unix socket is in a
    directory of this user only.

    ``take_sample`` takes each sample of the controllers. A frame request answers at once with the newest sample.
    When that sample is older than ``silence_limit``, control goes off. In a takeover this fails the trial. The
    preparation of a session waits for Ready or Cancel up to ``ready_limit``. A warm-up session opens at once and starts
    the heads-up of its run, up to ``heads_up_limit`` or until a trial waits for Ready.

    A ``contact_force`` in newtons turns on the force rule of the contact buzz, and a ``contact_lag`` in metres turns on
    the lag rule (`ContactSense` with the ``contact_*`` values). With a rule on, each session asks for the status of
    each arm, and with the force rule on, also for its wrench. `buzzes` then counts the contacts of each arm under
    control, by the controller that drives the arm.

    ``stereo_pitch_deg`` is the pitch below the horizontal in degrees of the camera that a session names as its
    ``stereo_camera``. While such a session is open, the service asks the stereo feed of that camera for its pairs
    (`asks_for_stereo`). The session starts only when a stereo pair of that camera (`take_stereo`) comes within
    ``STEREO_WAIT_SEC``. While the headset shows that camera, the view has its two eyes side by side.

    With ``leaders``, a leader arm drives each arm, by the arm name of its channels, in place of a controller. The
    controls of the right controller give Ready, the clutch and the end of the trial (`Control`). A pedal gives them
    with no pose (`take_controls`). The clutch is a deadman: a press makes each arm wait for its leader, and a release
    turns following off. An arm that waits follows once its leader is within ``meet_rad`` of it at each joint
    (`LeaderFollow`). A station with no pedal turns the clutch on and off with a key in the window
    (`press_clutch_key`): the clutch holds ``key_delay_sec`` after a press, and the next press releases it at once.
    ``control_names`` names each control in the view, such as the pedal that gives it. With leader arms and no name
    for the clutch, the key clutch is the only clutch, as for the keys of the window (`WINDOW_CONTROL_NAMES`).

    With ``leaders`` and ``leader_control_names``, the service takes two inputs, and each session picks one
    (`SessionParams.teleop_input`). The headset takes ``control_names``, and the leaders take ``leader_control_names``
    from a pedal or the keys of the window (`take_controls`). A session that names no input uses the headset. In a
    trial, only the samples of its input count. The contact buzz acts only in a headset trial.

    With both inputs, the leaders open for a leader session (`LeaderLink`). They close at rest when a headset session
    starts, when no leader session comes for ``leader_hold_sec``, and when the service stops. With leaders and no
    headset, they open when the service starts, and close at rest when it stops.

    Each arm command carries ``control_mode``. With None, the arm runs its native law.

    ``tool_rotation`` is the tool rotation of a session that does not set it (`SessionParams`). With it on, only the
    arm whose wrist camera (`WRIST_CAMERAS`) the headset shows turns its gripper about its own axes. When a change of
    the shown camera changes the mapping of an arm under control, its control goes on at once from its target, with
    the shift axes of its clutch.
    """

    # How often a wait for Ready checks that the model server cancelled the preparation.
    CANCEL_POLL_SEC = 0.1
    # A camera is live while its last image is younger than this. Images come only while a trial runs, when the
    # teleoperator is in the headset, so the window spans the gap between trials for the page before Enter AR.
    LIVE_SEC = 30.0
    # A client opens a session again within its reconnect deadline when the connection drops before its first answer.
    RESUME_LIMIT_SEC = DEFAULT_RECONNECT_DEADLINE
    # The span over which `camera_feeds` counts the images of a camera.
    FEED_SEC = 2.0
    # The station polls every 200 ms. Allow five polls before a missed window close invalidates the prompt.
    WINDOW_PROMPT_NS = 1_000_000_000
    # The most recent images of one camera that `camera_feeds` counts.
    FEED_MAX_IMAGES = 512
    # A session with the stereo camera waits this long for a stereo pair younger than `FEED_SEC`.
    STEREO_WAIT_SEC = 5.0
    # While control of an arm is on, the service logs the hand pose and the target of the arm once in this span.
    HAND_LOG_SEC = 0.5

    def __init__(
        self,
        served_address: ServedAddress,
        ready_limit: float,
        silence_limit: float,
        hold_sec: float,
        hold_threshold: float = 0.6,
        auth_token: str | None = None,
        cameras: Sequence[str] = (),
        controller_axes: geom.Rotation | None = CONTROLLER_AXES,
        heads_up_limit: float = 30 * 60.0,
        contact_force: float | None = None,
        contact_window_sec: float = 0.3,
        contact_hold_sec: float = 0.1,
        contact_gap_sec: float = 1.5,
        contact_after_error_sec: float = 1.5,
        contact_frozen_sec: float = 0.1,
        contact_lag: float | None = None,
        contact_lag_down: float = 0.9,
        contact_approach: float = 0.025,
        contact_lag_hold_sec: float = 0.3,
        contact_approach_sec: float = 0.1,
        contact_bridge_frames: int = 2,
        grip_catch: float = 0.05,
        intervention_license: str | None = None,
        stereo_pitch_deg: float = 0.0,
        leaders: Mapping[str | None, LeaderArm] | None = None,
        meet_rad: float = 0.1,
        key_delay_sec: float = 10.0,
        control_names: Mapping[Control, str] = HEADSET_CONTROL_NAMES,
        leader_control_names: Mapping[Control, str] | None = None,
        leader_hold_sec: float = 300.0,
        control_mode: ControlModeType | None = None,
        tool_rotation: bool = False,
        frontend: Frontend = Frontend.HEADSET,
    ):
        limits = (
            ('ready_limit', ready_limit),
            ('silence_limit', silence_limit),
            ('heads_up_limit', heads_up_limit),
            ('contact_window_sec', contact_window_sec),
            ('contact_hold_sec', contact_hold_sec),
            ('contact_gap_sec', contact_gap_sec),
            ('contact_after_error_sec', contact_after_error_sec),
            ('contact_frozen_sec', contact_frozen_sec),
            *(
                (name, value)
                for name, value in (('contact_force', contact_force), ('contact_lag', contact_lag))
                if value is not None
            ),
            ('contact_lag_down', contact_lag_down),
            ('contact_approach', contact_approach),
            ('contact_lag_hold_sec', contact_lag_hold_sec),
            ('contact_approach_sec', contact_approach_sec),
        )
        for name, value in limits:
            check_finite_positive(value, name)
        check_finite_nonnegative(grip_catch, 'grip_catch')
        check_finite_nonnegative(stereo_pitch_deg, 'stereo_pitch_deg')
        if stereo_pitch_deg > 90:
            raise ValueError(f'stereo_pitch_deg must not exceed 90, got {stereo_pitch_deg:g}')
        if intervention_license is not None and (
            not isinstance(intervention_license, str) or not intervention_license.strip()
        ):
            raise ValueError('intervention_license must be a nonempty string')
        self.intervention_license = intervention_license
        if contact_lag_down > 1:
            raise ValueError(f'contact_lag_down is a cosine, so it must not exceed 1, got {contact_lag_down:g}')
        self.contact_force = contact_force
        # The fields of each arm that a frame request carries for the rules of the contact buzz that are on
        self.contact_fields: tuple[str, ...] = ()
        # The contact sense of a new arm, or None with no rule of the contact buzz on
        self._new_contact_sense: Callable[[], ContactSense] | None = None
        if contact_force is not None or contact_lag is not None:
            self.contact_fields = (STATUS,) if contact_force is None else (STATUS, EE_WRENCH)
            self._new_contact_sense = partial(
                ContactSense,
                force=contact_force,
                lag=contact_lag,
                window_sec=contact_window_sec,
                hold_sec=contact_hold_sec,
                gap_sec=contact_gap_sec,
                after_error_sec=contact_after_error_sec,
                frozen_sec=contact_frozen_sec,
                lag_down=contact_lag_down,
                approach=contact_approach,
                lag_hold_sec=contact_lag_hold_sec,
                approach_sec=contact_approach_sec,
                bridge_frames=contact_bridge_frames,
            )
        self.control_mode = control_mode
        self.frontend = frontend
        self.tool_rotation = tool_rotation
        self.leaders = dict(leaders or {})
        if leader_control_names is not None and not self.leaders:
            raise ValueError('leader_control_names needs leader arms')
        both = leader_control_names is not None
        if self.leaders and not both and self._new_contact_sense is not None:
            raise ValueError('the contact buzz needs a controller in the hand, and leader arms drive this service')
        check_finite_positive(meet_rad, 'meet_rad')
        self._meet_rad = meet_rad
        self._key_clutch = KeyClutch(key_delay_sec)
        # Whether the key clutch held at the previous frame
        self._key_held = False
        if Control.CONFIRM not in control_names:
            raise ValueError('control_names must name confirm')
        if (not leaders or both) and Control.CLUTCH not in control_names:
            raise ValueError('control_names must name the clutch of a controller in the hand')
        if leader_control_names is not None and Control.CONFIRM not in leader_control_names:
            raise ValueError('leader_control_names must name confirm')
        names = {TeleopInput.LEADERS if self.leaders and not both else TeleopInput.HEADSET: control_names}
        if leader_control_names is not None:
            names[TeleopInput.LEADERS] = leader_control_names
        # The input of a session that names none, and the controls of each input, by input
        self.default_input = next(iter(names))
        self._inputs = {kind: InputControls(kind, MappingProxyType(dict(names[kind]))) for kind in names}
        # The input of the trial, or the default input while no trial runs
        self._trial_input = self._inputs[self.default_input]
        self._binds = served_address
        self._auth_token = auth_token
        self.stereo_pitch_deg = stereo_pitch_deg
        # The last stereo pair of each camera that sent one
        self._stereo: dict[str, _StereoPair] = {}
        # The camera whose stereo feed the service asks for its pairs, or None for no feed
        self._stereo_asked: str | None = None
        # The cameras of the station: a session that names no cameras gets these
        self.station_cameras = camera_names(cameras)
        # The axes of the controller in the frame of the headset, or None for the axes of the headset (see `Tracker`)
        self.controller_axes = controller_axes
        self.ready_limit = ready_limit
        # The longest time of the heads-up of a run, so the heads-up of a run that stopped ends.
        self.heads_up_limit = heads_up_limit
        self.silence_limit = silence_limit
        self._headset = {name: HeadsetControls(layout, hold_threshold) for name, layout in HEADSET_LAYOUT.items()}
        # The control maps of each input. The samples of the other input keep its press counts current
        self._input_maps = {kind: {name: ControlMap(hold_sec) for name in HEADSET_LAYOUT} for kind in self._inputs}
        self._control_maps = self._input_maps[self.default_input]
        self._changed = threading.Condition()
        # The level and the line of each log of a change under `_changed`. `_locked` writes them after the release
        self._log_lines: list[tuple[int, str]] = []
        self._sample = _Sample(0, {}, {}, {}, {})
        # The loss count of each controller in the last sample that tracks it
        self._losses: dict[str, int] = {}
        # The `time.monotonic_ns()` instant of the last sample that tracks a controller, or None before the first
        self._tracked_at_ns: int | None = None
        self._phase = Phase.IDLE
        # Window tabs outlive a service restart. Start a new series within JavaScript's safe integer range.
        self._button_view = time.time_ns() // 1000
        # The oldest camera in the last headset prompt limits how long a press can refer to that prompt.
        self._video_until = math.inf
        self._window_view: int | None = None
        self._window_until_ns = 0
        # The first snapshot awaiting confirmation. Later polls cannot extend its deadline.
        self._window_pending: int | None = None
        self._window_deadline_ns = 0
        # A pedal must come up under the displayed prompt before a press can act on it.
        self._pedal_unseen = set(Control)
        self._ready: ReadyAnswer | None = None
        # Each controller required for a takeover and the arm it drives. Empty for ordinary teleop.
        self._takeover: dict[str, str | None] = {}
        # Whether the trial is a takeover that leader arms drive
        self._leader_takeover = False
        # Fixed targets while the headset clutch is paused (pose and grip) or an arm waits for its leader
        # (joints and grip). Empty while the model drives.
        self._holds: dict[str | None, np.ndarray] = {}
        # The target of each leader that travels by its motors to its arm, in a takeover that leader arms drive
        self._travelling: dict[str | None, np.ndarray] = {}
        # The `time.monotonic_ns()` instant of the last frame request, and the thread that stops a travel without one
        self._frame_at_ns = 0
        self._travel_watch: threading.Thread | None = None
        self._takeover_start: int | None = None
        self.hold_sec = hold_sec
        # The events since the previous frame, each with the controller that made it
        self._events: list[tuple[str, Event]] = []
        # The controllers with a clutch event in ``_events``, so that a sample does not scan the events under the lock
        self._clutched: set[str] = set()
        # Whether a sample since the previous frame had the clutch of the leader arms up, or a loss of the pedal
        self._clutch_unheld = False
        self._task = ''
        # The clutch of each arm of the trial, from Ready on. A session that resumes the trial keeps them.
        self._trackers: dict[str | None, Tracker] = {}
        # Whether each arm of a trial that leader arms drive follows its leader, from Ready on
        self._follows: dict[str | None, LeaderFollow] = {}
        # The filter of the pose of the hand of each arm, from Ready on, when the session asks for one
        self._hand_filters: dict[str | None, HandFilter] = {}
        # The operator position of the trial, from Ready on, or None in UMI mode
        self._operator_position: OperatorPosition | None = None
        # The `time.monotonic_ns()` instant of the last log of the hand pose of each arm of the trial
        self._hand_logged_ns: dict[str | None, int] = {}
        # Arms that lost the connection. In a takeover, any loss of tracking lasts until the end of the trial.
        self._connection_lost: set[str | None] = set()
        # The contact sense of each arm of the trial, with a contact force
        self._contacts: dict[str | None, ContactSense] = {}
        # The arms of the trial that sent a wrench with a force that is not finite
        self._non_finite_wrench: set[str | None] = set()
        # The count of the contacts since the service started, by the controller that drives the arm
        self._buzzes = {LEFT: 0, RIGHT: 0}
        # The last camera images of the run, by name, in the order that the client sends them.
        self._images: dict[str, np.ndarray] = {}
        self._deliveries: dict[str, int] = {}
        # The `time.monotonic()` instant of the last image of each camera that the run sent. It holds over trials.
        self._seen: dict[str, float] = {}
        # The `time.monotonic()` instants of the last images of each camera, under `_feed_lock`.
        self._arrivals: dict[str, deque[float]] = {}
        self._feed_lock = threading.Lock()
        # The images of the shown camera that the service took. A new one changes the view.
        self._shown_image_count = 0
        self._touch_trial: str | None = None
        self._touch_grip: float | None = None
        self._touch_after = self._shown_image_count
        # The cameras that the session of this trial sends, from the wait for Ready on
        self._trial_cameras: tuple[str, ...] = ()
        # The camera that the session of this trial names for the headset. ``None`` is the first camera of the run.
        self._headset_camera: str | None = None
        # The camera that the session of this trial shows in stereo, or None for no stereo
        self._stereo_camera: str | None = None
        # The session of this trial says that its teleoperator is away from the computer of the service.
        self._remote = False
        # The tool rotation of this trial: of its session, or of the service where the session sets none
        self._tool_rotation = False
        # The camera that the teleoperator chose on the headset page. It holds over trials, and goes before the camera
        # of the session while the run sends it.
        self._chosen_camera: str | None = None
        # The frames that the service answered in this trial.
        self._frames = 0
        # The element that ended the trial. Each later frame request gets it again, because the client can drop it
        # before it plays.
        self._end: dict[str, Any] | None = None
        # The last grip command of each arm in the trial. Control that comes on starts at it, or at the grip of the arm
        # in the frame request when the arm has none.
        self._grips: dict[str | None, TeleopService._Grip] = {}
        # A grip command that starts when control comes on follows the trigger once the trigger is this near to it.
        self._grip_catch = grip_catch
        # The help request that waits, from the last frame request
        self._help: WaitingHelp | None = None
        # The image at a change of request can also have appeared with the old request.
        self._help_after = self._shown_image_count
        # The last answer press of the trial. Each later frame element has it, so a dropped element loses no press.
        self._press: AnswerPress | None = None
        # The `time.monotonic()` instant until which a new session resumes this trial, after its session dropped
        # before its first answer.
        self._resumable_until: float | None = None
        # The `time.monotonic()` instant at which the heads-up of a run goes.
        self._heads_up_until: float | None = None
        self._heads_ups = 0
        # A wait ends at once when the service stops.
        self._stopping = False
        self._wire: WebsocketWire | None = None
        self._server: ModelServer | None = None
        self._thread: threading.Thread | None = None
        self.leader_link = LeaderLink(self.leaders, leader_hold_sec if both else None) if self.leaders else None

    @staticmethod
    def _prepare_private_directory(directory: Path) -> None:
        """Create ``directory`` for this user only, or check that it is private to this user.

        Any account that can write to the directory of the socket can bind the socket first, and get the sessions.
        """
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # `lstat`, so a symlink that another account put there does not pass as the directory it points to.
        mode = os.lstat(directory)
        if not stat.S_ISDIR(mode.st_mode):
            raise PermissionError(f'{directory} must be a directory, not a link or a file')
        if mode.st_uid != os.getuid() or stat.S_IMODE(mode.st_mode) & 0o077:
            raise PermissionError(f'{directory} must belong to this user, with no access for others (mode 700)')

    @property
    def served_address(self) -> ServedAddress:
        """Where the running service serves: for a port of 0, the port that it bound."""
        assert self._wire is not None, 'The teleop service has not started'
        return self._wire.served_address

    def _start(self) -> 'TeleopService':
        if isinstance(self._binds, ServedUnixSocket):
            self._prepare_private_directory(self._binds.uds.parent)
        server = ModelServer(lambda: TeleopModel(self), auth_token=self._auth_token)
        self._wire = WebsocketWire(self._binds)
        wires = [self._wire]
        started: Future[None] = Future()

        def serve() -> None:
            try:
                server.serve(wires, on_ready=lambda: started.set_result(None))
            except BaseException as failed:
                if not started.done():
                    started.set_exception(failed)
                    return
                # Stop the process, so that the page and the window do not stay up with no socket behind them.
                logger.exception('The model server of the teleop service stopped')
                _thread.interrupt_main()

        self._server = server
        self._thread = threading.Thread(target=serve, name='teleop-service', daemon=True)
        self._thread.start()
        started.result(timeout=10)
        if self.leaders:
            self._travel_watch = threading.Thread(target=self._watch_travels, name='teleop-travel-watch', daemon=True)
            self._travel_watch.start()
        return self

    def __enter__(self) -> 'TeleopService':
        try:
            if self.leader_link is not None:
                self.leader_link.start()
                # With no headset, the leaders stay open from the start to the stop of the service
                if len(self._inputs) == 1:
                    self.leader_link.open()
            return self._start()
        except BaseException:
            if self.leader_link is not None:
                self.leader_link.close()
            raise

    def __exit__(self, *exc: object) -> None:
        assert self._server is not None and self._thread is not None
        with self._changed:
            self._stopping = True
            self._changed.notify_all()
        try:
            self._server.shutdown()
            self._thread.join(timeout=10)
            if self._travel_watch is not None:
                self._travel_watch.join(timeout=10)
        finally:
            if self.leader_link is not None:
                self.leader_link.close()

    def _watch_travels(self) -> None:
        """Free each leader that travels while no frame request came within the silence limit, until the service
        stops."""
        while True:
            # Hold the lock across the check and the free, so that no frame lands between them.
            with self._locked():
                if self._stopping:
                    return
                if self._travelling and time.monotonic_ns() - self._frame_at_ns > self.silence_limit * 1e9:
                    self._log('No frame request within the silence limit: each leader stops its travel')
                    self._free_leaders()
                self._changed.wait(self.silence_limit / 4)

    def _newest_sample(self) -> _Sample | None:
        """The newest sample, or None when it is older than the silence limit. Hold the lock."""
        if time.monotonic_ns() - self._sample.taken_ns > self.silence_limit * 1e9:
            return None
        return self._sample

    def take_sample(
        self, poses: Mapping[str, geom.Transform3D | None], buttons: Mapping[str, ControllerButtons | None]
    ) -> None:
        """Take one sample of the controllers, by ``LEFT`` and ``RIGHT``. A controller that the headset does not track
        is absent or ``None``."""
        # A controller with fewer button values than the maps read cannot press the clutch, so it drives no arm. When
        # the headset gives the controls of the leader arms, only the right controller counts.
        right_only = self._trial_input.uses_leaders and len(self._inputs) == 1
        tracked = {
            name: state
            for name, state in buttons.items()
            if state is not None and len(state.values) > max(Button) and (not right_only or name == RIGHT)
        }
        self._take(poses, tracked, {})

    def take_controls(self, controls: ControlSample) -> None:
        """Take one sample of a device that gives only controls, such as a pedal. Its controls are the controls of the
        right controller, with no pose."""
        self._take({}, {}, {RIGHT: controls})

    def _mono_until(self, name: str | None) -> float:
        """The time when the selected mono image expires. Hold the lock."""
        return self._seen.get(name, -math.inf) + self.FEED_SEC if name is not None else -math.inf

    def _from_other_input(self, given: Mapping[str, ControlSample]) -> bool:
        """Whether a sample comes from the input that the trial does not take. Hold the lock."""
        return len(self._inputs) > 1 and self._trial_input.uses_leaders != bool(given)

    def _observe_other_input(
        self, tracked: dict[str, ControllerButtons], given: Mapping[str, ControlSample], now_ns: int
    ) -> None:
        """Observe a sample of the input that the trial does not take. Hold the lock."""
        # A sample of the other input presses nothing, and its first press after a switch counts
        other = {name: self._headset[name].sample(state) for name, state in tracked.items()} or given
        maps = self._input_maps[TeleopInput.LEADERS if given else TeleopInput.HEADSET]
        for name, state in other.items():
            maps[name].observe(state, now_ns)

    def _take_pedal(self, pedal: ControlSample | None, pedal_lost: bool, now_ns: int) -> None:
        """End the hold of the clutch pedal when the pedal is lost, goes up or counts a new press. Hold the lock."""
        prior = self._sample.controls.get(RIGHT)
        # A changed count ends the old hold even when the new press saw no prompt.
        if (
            pedal_lost
            or pedal is None
            or Control.CLUTCH not in pedal.down
            or pedal.restarted
            or (prior is not None and prior.presses.get(Control.CLUTCH) != pedal.presses.get(Control.CLUTCH))
        ):
            self._unhold_pedal(now_ns)

    def _take(
        self,
        poses: Mapping[str, geom.Transform3D | None],
        tracked: dict[str, ControllerButtons],
        given: Mapping[str, ControlSample],
    ) -> None:
        """Take one sample: the poses and the buttons of the ``tracked`` controllers of the headset, and the ``given``
        controls of a device with no buttons."""
        now_ns = time.monotonic_ns()
        with self._locked():  # the events, the filters and the sample change as one; two controllers bound the work
            if self._from_other_input(given):
                self._observe_other_input(tracked, given, now_ns)
                return
            right = tracked.get(RIGHT)
            touch = None if right is None else right.touch
            if touch is not None and (self._touch_trial is None or touch.trial != self._touch_trial):
                return
            # A loss count that grew shows a loss of tracking in a sample that did not reach the service
            lost = {name for name, state in tracked.items() if state.losses > self._losses.get(name, state.losses)}
            self._losses.update((name, state.losses) for name, state in tracked.items())
            if self._takeover and self._phase is not Phase.ENDED:
                self._check_takeover_controllers(poses, tracked, lost)
            controls = {**given, **{name: self._headset[name].sample(state) for name, state in tracked.items()}}
            if controls:
                self._tracked_at_ns = now_ns
            pedal = controls.get(RIGHT)
            # No pedal data, a counted loss, or no sample within the silence limit before this one
            silent = now_ns - self._sample.taken_ns > self.silence_limit * 1e9
            # A release or a missed release between two policy frames cancels the pending Control press.
            previous = self._sample.buttons.get(RIGHT)
            was_touch = previous is not None and previous.touch is not None
            lost_touch = (was_touch or touch is not None) and (
                RIGHT in lost or silent or poses.get(RIGHT) is None or was_touch != (touch is not None)
            )
            stop_only = False
            if touch is not None and self._phase is Phase.RUNNING:
                shown = self._shown_camera()
                stop_only = (
                    touch.image is None
                    or not self._touch_after < touch.image <= self._shown_image_count
                    or now_ns / 1e9 >= self._mono_until(shown)
                )
            if lost_touch or stop_only:
                self._pause_touch()
            leaders = self._trial_input.uses_leaders
            pedal_lost = leaders and (pedal is None or RIGHT in lost or silent)
            if leaders:
                self._take_pedal(pedal, pedal_lost, now_ns)
            if pedal_lost and self._leader_takeover:
                if self._phase is Phase.READY_WAIT and self._ready is ReadyAnswer.READY:
                    self._ready = None
                    self._button_view += 1
                elif self._phase is Phase.RUNNING:
                    # A pedal that comes back before the next frame does not cancel the loss.
                    self._connection_lost.update(self._follows)
            for controller, control_map in self._control_maps.items():
                state = controls.get(controller)
                if state is None:
                    control_map.cancel_holds()
                    continue
                if lost_touch and controller == RIGHT:
                    control_map.observe(state, now_ns)
                    continue
                self._take_buttons(controller, state, now_ns, tracked, lost, stop_only)
            if pedal_lost:
                # A press before a loss of the pedal, or in its sample, does not engage after it
                self._events = [(source, event) for source, event in self._events if event is not Event.CLUTCH]
                self._clutched = set()
            hands = {name: pose for name, pose in poses.items() if name in tracked}
            filtered = self._filtered(hands, self._clutched, now_ns)
            self._sample = _Sample(now_ns, filtered, tracked, controls, hands)
            self._changed.notify_all()

    @property
    def _handing_back(self) -> bool:
        return bool(self._events) and self._events[-1][1] is Event.HAND_BACK

    def _confirm_tap(self) -> Event | None:
        """What a new tap can do after the presses already in the queue. Hold the lock."""
        if self._phase is not Phase.RUNNING or self._handing_back:
            return None
        if self._help is not None and self._help.request.kind is HelpKind.APPROVE:
            return Event.YES
        if self._leader_takeover and self._clutched:
            return Event.HAND_BACK
        if self._takeover and self._events:
            # A headset clutch takes, pauses or resumes. All three keep the operator in control.
            # A handback or an end gives up that control.
            return Event.HAND_BACK if self._events[-1][1] is Event.CLUTCH else None
        return Event.HAND_BACK if self._taken else None

    def _withdraw_prompt(self) -> None:
        self._video_until = math.inf
        self._button_view += 1
        for controls in self._control_maps.values():
            controls.cancel_confirm()

    def _expire_prompt(self, now_ns: int) -> None:
        """Reject a press or an acknowledgement that outlives its camera feed or station window. Hold the lock."""
        if (
            now_ns / 1e9 >= self._video_until
            or (self._window_view == self._button_view and now_ns >= self._window_until_ns)
            or (self._window_pending == self._button_view and now_ns >= self._window_deadline_ns)
        ):
            self._withdraw_prompt()

    def report_window_prompt(self, button_view: int, *, visible: bool = True) -> None:
        """Report the prompt the station painted, or the prompt that disappeared."""
        with self._changed:  # One prompt, its deadline and at most three pedals.
            now = time.monotonic_ns()
            self._expire_prompt(now)
            if self._button_view != button_view:
                return
            if not visible:
                self._withdraw_prompt()
                return
            if self._window_pending != button_view:
                return
            if self._window_view != button_view:
                self._pedal_unseen = set(Control)
            self._window_view = button_view
            self._window_pending = None
            self._window_until_ns = self._window_deadline_ns

    @property
    def _approval_needs_station_prompt(self) -> bool:
        """Phone pose shows the number only. Touch and the headset show the question in the video."""
        return self.frontend is Frontend.PHONE and self._touch_trial is None and self._confirm_tap() is Event.YES

    def _take_unseen_presses(
        self, state: ControlSample, buttons: ControllerButtons | None, stop_only: bool
    ) -> dict[Control, str]:
        """Block unseen presses, each with the reason, and rearm released pedals after the station paints the prompt.
        Hold the lock."""
        touch = None if buttons is None else buttons.touch
        if self._follows and self._phase is Phase.RUNNING and not self._frames:
            return dict.fromkeys(Control, 'the robot has sent no frame yet')
        self._expire_prompt(time.monotonic_ns())
        if (
            state.press_views is None or self._approval_needs_station_prompt
        ) and self._window_view != self._button_view:
            return dict.fromkeys(Control, f'the station window does not show the current prompt {self._button_view}')
        if state.press_views is None:
            unseen = dict.fromkeys(self._pedal_unseen, 'the control was down when the station window showed the prompt')
            self._pedal_unseen.intersection_update(state.down)
            return unseen
        unseen = {}
        for control in state.presses:
            view = state.press_views.get(control)
            if view != self._button_view:
                saw = f'prompt {view}' if view else 'no live prompt'
                unseen[control] = f'it saw {saw}, and prompt {self._button_view} is current'
        if touch is not None and self._confirm_tap() is Event.YES:
            after = max(self._touch_after, self._help_after)
            for control, image in ((Control.CONFIRM, touch.confirm_image), (Control.CANCEL, touch.cancel_image)):
                if stop_only or image is None or touch.image is None or not after < image <= touch.image:
                    unseen.setdefault(control, 'it saw no current camera image')
        return unseen

    def _can_ready(self, tracked: Mapping[str, ControllerButtons], lost: set[str]) -> bool:
        """A takeover needs consecutive samples of each required input with no intervening loss. Hold the lock."""
        if not self._leader_takeover and not self._takeover:
            return True
        if self._newest_sample() is None:
            return False
        if self._leader_takeover:
            # The right controller, pedal or window gives Ready. The leader provides the pose.
            return RIGHT not in lost and RIGHT in self._sample.controls
        required = self._takeover.keys()
        return required <= tracked.keys() & self._sample.buttons.keys() and not required & lost

    def _log_ignored(self, controller: str, control: Control, reason: str) -> None:
        """Log a press of ``control`` on ``controller`` that did nothing. Hold the lock."""
        clutch = control is Control.CLUTCH
        name = self._trial_input.clutch_name(controller) if clutch else self._trial_input.names.get(control, control)
        self._log(f'Press of {name} ignored: {reason}')

    def _log_unused(
        self, controller: str, control_map: ControlMap, tap: Event | None, unseen: Mapping[Control, str]
    ) -> None:
        """Log each press of the last sample, apart from the clutch, that cannot do what its prompt offers. ``tap`` is
        what a tap of confirm does. Hold the lock."""
        # A press of confirm can also start a hold for Complete, so it needs the prompt with no tap on offer.
        offered = {Control.CONFIRM: True, Control.CANCEL: tap is Event.YES, Control.RELEASE: tap is Event.HAND_BACK}
        for control in control_map.pressed & unseen.keys():
            if offered.get(control, False):
                self._log_ignored(controller, control, unseen[control])
        if control_map.missed_tap:
            self._log_ignored(controller, Control.CONFIRM, 'too long for a tap, and too short for a hold')

    def _refused_clutch(
        self, controller: str, state: ControlSample, now_ns: int, unseen: Mapping[Control, str]
    ) -> str | None:
        """Why a clutch press of ``controller`` does nothing, or None for a press that counts. Hold the lock."""
        leaders = self._trial_input.uses_leaders
        if self._handing_back:
            return 'the operator hands the arms back'
        if leaders and self._key_clutch.seconds_left(now_ns) is not None:
            return 'the clutch key is on'
        if leaders and Control.CLUTCH not in state.down:
            return 'the pedal is up again'
        if self._takeover and controller != RIGHT:
            return 'only the right controller takes control'
        # Two presses of the same displayed Pause must not pause and resume.
        if self._takeover and self._clutched:
            return 'the robot has not taken the press before it'
        # A press can stop a moving arm with no live prompt. It cannot start one.
        stops = (
            not leaders
            and controller not in self._clutched
            and any(tracker.on and ARM_CONTROLLERS[arm] == controller for arm, tracker in self._trackers.items())
        )
        return None if stops else unseen.get(Control.CLUTCH)

    def _take_buttons(
        self,
        controller: str,
        state: ControlSample,
        now_ns: int,
        tracked: Mapping[str, ControllerButtons],
        lost: set[str],
        stop_only: bool,
    ) -> None:
        """Read one controller's presses in the current phase. Hold the lock."""
        control_map = self._control_maps[controller]
        buttons = tracked.get(controller)
        touch = None if buttons is None else buttons.touch
        unseen = self._take_unseen_presses(state, buttons, stop_only)
        if self._phase is Phase.READY_WAIT and self._ready is None:
            # A press counted while any required controller was missing cannot start the model.
            answer = control_map.ready_answer(state, now_ns)
            if answer is None:
                return
            control = Control.CONFIRM if answer is ReadyAnswer.READY else Control.CANCEL
            if control in unseen:
                self._log_ignored(controller, control, unseen[control])
                return
            if answer is ReadyAnswer.READY and not self._can_ready(tracked, lost):
                self._log_ignored(controller, control, 'a controller that the takeover needs is not tracked')
                return
            if answer is ReadyAnswer.READY:
                if touch is None:
                    self._touch_trial = None
                else:
                    # Touch always keeps control on pause, even without a selector.
                    self._takeover = {RIGHT: None}
                    # Only the mono feed carries delivery numbers. Buffered stereo pairs can outlive a stopped camera.
                    self._stereo_camera = None
            self._ready = answer
        elif self._phase is Phase.RUNNING:
            tap = self._confirm_tap()
            events = control_map.events(
                state, now_ns, tap is Event.YES, hand_back=tap is Event.HAND_BACK, unseen=unseen
            )
            self._log_unused(controller, control_map, tap, unseen)
            for event in events:
                if stop_only and event is not Event.GIVE_UP:
                    continue
                if event is not Event.CLUTCH:
                    self._events.append((controller, event))
                elif (reason := self._refused_clutch(controller, state, now_ns, unseen)) is not None:
                    self._log_ignored(controller, Control.CLUTCH, reason)
                else:
                    # The selector chooses a single source for the whole rig.
                    sources = tuple(self._takeover) or (controller,)
                    self._clutched.update(sources)
                    self._events.extend((source, event) for source in sources)
            # The station already offers the pedal tap to cancel travel. The phone must first paint the new action.
            current = self._confirm_tap()
            if current is not tap and not (
                self._leader_takeover and state.press_views is None and current is Event.HAND_BACK
            ):
                self._button_view += 1
        else:
            control_map.observe(state, now_ns)

    def _pause_touch(self) -> None:
        """Discard pending clutch presses even when control has yet to turn on. Hold the lock."""
        self._events = [
            (source, event) for source, event in self._events if event not in (Event.CLUTCH, Event.HAND_BACK)
        ]
        self._control_maps[RIGHT].cancel_confirm()
        self._clutched.discard(RIGHT)
        tracker = self._trackers.get(None)
        if self._touch_trial is None or tracker is None or not tracker.on:
            return
        # Only the next robot frame has the measured pose to freeze at.
        self._clutched.add(RIGHT)
        self._events.append((RIGHT, Event.CLUTCH))

    def _check_takeover_controllers(
        self, poses: Mapping[str, geom.Transform3D | None], tracked: dict[str, ControllerButtons], lost: Collection[str]
    ) -> None:
        """Drop from ``tracked`` each required controller whose pose or buttons are missing or not finite. After Ready,
        latch the loss of the arm of each required controller that is missing or in ``lost``. Hold the lock."""
        # Check raw samples before the hand filter can reuse a pose. A later sample must not hide a loss.
        stale = self._newest_sample() is None
        for controller, arm in self._takeover.items():
            pose = poses.get(controller)
            state = tracked.get(controller)
            if (
                pose is None
                or not np.isfinite(pose.as_vector(QUAT)).all()
                or (state is not None and not np.isfinite(state.values).all())
                or (
                    self._ready is ReadyAnswer.READY
                    and self._touch_trial is not None
                    and state is not None
                    and state.touch is None
                )
            ):
                tracked.pop(controller, None)
            if self._ready is ReadyAnswer.READY and (controller not in tracked or stale or controller in lost):
                if controller in lost and arm not in self._connection_lost:
                    self._log(
                        f'The headset counted a loss of tracking of the {controller} controller in a sample that did '
                        'not reach the service'
                    )
                self._connection_lost.add(arm)

    def _filtered(
        self, hands: Mapping[str, geom.Transform3D | None], clutched: Collection[str], now_ns: int
    ) -> dict[str, geom.Transform3D | None]:
        """The pose of each controller in ``hands``, through the filter of its arm where the trial has one. A
        controller in ``clutched`` has a clutch press that the next frame applies. Hold the lock."""
        filtered = dict(hands)
        for arm, hand_filter in self._hand_filters.items():
            controller, tracker = ARM_CONTROLLERS[arm], self._trackers[arm]
            pose = filtered.get(controller)
            # With control off, or a clutch press not yet applied, the filter starts again at each pose, so
            # control comes on where the hand is
            if pose is None or not tracker.on or (controller in clutched and not tracker.is_umi_mode):
                hand_filter.reset()
            if pose is not None:
                filtered[controller] = hand_filter.step(pose, now_ns)
        return filtered

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold the lock, then write the log lines of the changes after the release. Take it only where this thread
        does not hold the lock already, so that no line is written under the lock."""
        with self._changed:
            yield
            lines, self._log_lines = self._log_lines, []
        for level, line in lines:
            logger.log(level, line)

    @property
    def phase(self) -> Phase:
        with self._locked():
            self._forget_what_expired()
            return self._phase

    def _headset_seen(self) -> dict[str, float]:
        """When the last headset image of each camera came. The stereo pair is the headset image of the stereo camera
        of the trial. Hold the lock."""
        seen = {name: seen_at for name, seen_at in self._seen.items() if name != self._stereo_camera}
        if self._stereo_camera is not None and (stereo := self._stereo.get(self._stereo_camera)) is not None:
            seen[self._stereo_camera] = stereo.taken_at
        return seen

    def _controls(self) -> dict[str | None, bool]:
        """Whether control of each arm of the trial is on. Hold the lock."""
        return {arm: control.on for arm, control in (*self._trackers.items(), *self._follows.items())}

    def _state(self) -> TrialState:
        """Hold the lock."""
        self._forget_what_expired()
        control = any(self._controls().values())
        tracked = (
            self._tracked_at_ns is not None and time.monotonic_ns() - self._tracked_at_ns < self.silence_limit * 1e9
        )
        valid_until = None
        if self._takeover_start is not None:
            tracked = (
                tracked
                and self._sample.taken_ns >= self._takeover_start
                and RIGHT in self._sample.buttons
                and not self._connection_lost
            )
            valid_until = self._sample.taken_ns / 1e9 + self.silence_limit
            seen = self._headset_seen()
            for name in self._trial_cameras:
                if name in self._images:
                    valid_until = min(valid_until, seen.get(name, -math.inf) + self.FEED_SEC)
        right = self._sample.controls.get(RIGHT)
        now = time.monotonic_ns()
        self._expire_prompt(now)
        waiting = self._phase is Phase.RUNNING and self._frames == 0
        needs_prompt = (
            self._phase in (Phase.READY_WAIT, Phase.RUNNING)
            and not waiting
            and right is not None
            and (right.press_views is None or self._approval_needs_station_prompt)
            and (self._window_view != self._button_view or now + self.WINDOW_PROMPT_NS // 2 >= self._window_until_ns)
        )
        if needs_prompt and self._window_pending != self._button_view:
            self._window_pending = self._button_view
            self._window_deadline_ns = now + self.WINDOW_PROMPT_NS
        return TrialState(
            self._phase,
            self._task,
            control,
            tuple(self._images),
            tracked,
            self._heads_ups,
            self._remote,
            self._takeover_start,
            valid_until,
            self._key_clutch.seconds_left(time.monotonic_ns()) if self._trial_input.uses_leaders else None,
            self._touch_trial,
            self._touch_grip,
            bool(self._holds) and self._phase is Phase.RUNNING if self._takeover else None,
            self._confirm_tap(),
            self._leader_takeover,
            self._button_view,
            self._help.n if self._help and self._help.request.kind is HelpKind.APPROVE else None,
            needs_window_prompt=needs_prompt,
            handing_back=self._handing_back,
            waiting_for_robot=waiting,
            teleop_input=self._trial_input.teleop_input,
        )

    def state(self) -> TrialState:
        with self._locked():
            return self._state()

    def page_snapshot(self) -> tuple[TrialState, CameraState]:
        """Take the camera list and its expiry in the same trial, without an image arriving between the reads."""
        with self._locked():
            state = self._state()
            if self._approval_needs_station_prompt and self._window_view != state.button_view:
                state = replace(state, button_view=0)
            return state, self.cameras()

    @staticmethod
    def _arm_name(arm: str | None) -> str:
        """The name of ``arm`` in the view and the log. The one arm of a one-arm session is 'Control'."""
        return 'Control' if arm is None else arm.capitalize()

    def _log(self, line: str, level: int = logging.INFO) -> None:
        """Keep ``line`` for the log at ``level``, until `_locked` releases the lock. Hold the lock."""
        self._log_lines.append((level, line))

    def _set_phase(self, phase: Phase, cause: str) -> None:
        """Go to ``phase``, and log a change with its ``cause``. Hold the lock."""
        if phase is not self._phase:
            self._button_view += 1
            self._log(f'Teleop trial: {self._phase} -> {phase} ({cause})')
        self._phase = phase

    def _unhold_pedal(self, now_ns: int) -> None:
        """Take a sample with the clutch pedal up or no pedal: free each leader that travels, unless the key clutch
        holds, because then the pedal does not count. Hold the lock."""
        self._clutch_unheld = True
        tap = self._confirm_tap()
        self._events = [(source, event) for source, event in self._events if event is not Event.CLUTCH]
        self._clutched.clear()
        if self._confirm_tap() is not tap:
            self._button_view += 1
        if not self._key_clutch.held(now_ns):
            self._free_leaders()

    def _use_input(self, trial_input: InputControls) -> None:
        """Take the samples of ``trial_input`` from now on. A change of the input forgets the samples of the other
        input, so its silence does not count. Hold the lock."""
        if trial_input is self._trial_input:
            return
        self._trial_input = trial_input
        self._sample, self._losses, self._tracked_at_ns = _Sample(0, {}, {}, {}, {}), {}, None
        self._control_maps = self._input_maps[trial_input.teleop_input]

    def _free_leaders(self) -> None:
        """Free each leader that travels to its arm. Hold the lock."""
        for arm in self._travelling:
            self.leaders[arm].travel_to(None)
        self._travelling = {}

    def _clear_trial(self, cause: str) -> None:
        """Show no trial, and log that control of each arm whose control is on goes off for ``cause``. Hold the
        lock."""
        for arm in [arm for arm, on in self._controls().items() if on]:
            self._log(f'{self._arm_name(arm)} off ({cause})')
        self._set_phase(Phase.IDLE, cause)
        self._video_until = math.inf
        self._takeover = {}
        self._takeover_start = None
        self._leader_takeover, self._holds = False, {}
        self._events, self._clutched, self._connection_lost, self._contacts = [], set(), set(), {}
        self._clutch_unheld = False
        self._key_clutch.release()
        self._key_held = False
        self._non_finite_wrench = set()
        self._task, self._trackers, self._images, self._trial_cameras = '', {}, {}, ()
        self._deliveries.clear()
        self._touch_trial = None
        self._touch_grip = None
        self._touch_after = self._shown_image_count
        self._hand_filters, self._follows = {}, {}
        self._use_input(self._inputs[self.default_input])
        self._operator_position, self._hand_logged_ns = None, {}
        self._free_leaders()
        self._headset_camera, self._stereo_camera, self._frames, self._resumable_until = None, None, 0, None
        self._remote, self._tool_rotation = False, False
        self._end, self._heads_up_until, self._grips, self._help, self._press = None, None, {}, None, None

    def _forget_what_expired(self) -> None:
        """Show no trial once no session can resume it, and no heads-up once it expired. Hold the lock."""
        now = time.monotonic()
        if self._resumable_until is not None and now >= self._resumable_until:
            self._clear_trial('no session resumed the dropped trial')
        elif self._heads_up_until is not None and now >= self._heads_up_until:
            self._clear_trial('the heads-up expired')

    def cameras(self) -> CameraState:
        with self._changed:  # It copies one entry for each camera.
            now, seen = time.monotonic(), self._headset_seen()
            recent = tuple(name for name, seen_at in seen.items() if now - seen_at < self.LIVE_SEC)
            # Between trials: the cameras of the station, and the cameras of the last run that are still live
            if self._takeover and self._phase in (Phase.READY_WAIT, Phase.RUNNING):
                # An empty trial list means no cameras. Never substitute the previous trial's names.
                names = self._trial_cameras
                recent = tuple(name for name in self._images if now - seen.get(name, -math.inf) < self.FEED_SEC)
            else:
                names = self._trial_cameras or tuple(dict.fromkeys((*self.station_cameras, *recent)))
            live = tuple(name for name in names if name in recent)
            return CameraState(names, live, self._shown_camera(), self._chosen_camera)

    def choose_camera(self, name: str | None) -> None:
        """Show camera ``name`` in the headset from now on, or the camera of the session for ``None``. Raise
        ``ValueError`` for a camera that neither the run nor the station has."""
        with self._locked():  # One camera change and the release of one phone must agree.
            if name is not None and name not in self._trial_cameras and name not in self.station_cameras:
                known = sorted({*self._trial_cameras, *self.station_cameras})
                raise ValueError(f'no camera {name!r}: the run and the station have {known}')
            previous = self._shown_camera()
            self._chosen_camera = name
            if previous != self._shown_camera():
                self._touch_after = self._shown_image_count
                right = self._sample.buttons.get(RIGHT)
                if right is not None and right.touch is not None:
                    self._button_view += 1
                    self._pause_touch()

    def camera_image(self, name: str) -> np.ndarray:
        """The last image of camera ``name``. Raise ``KeyError`` for a camera that the run does not send."""
        with self._changed:
            return self._images[name]

    def take_images(self, images: Mapping[str, np.ndarray], deliveries: Mapping[str, int] | None = None) -> None:
        """Take new camera images of the run. A repeated touch request can carry an old image of any camera."""
        now = time.monotonic()
        # Atomic with the phase check: one entry of each of two dicts for each camera, and one count increment.
        with self._changed:
            if self._phase is not Phase.RUNNING:
                return
            if deliveries is not None:
                # The first observation can still hold a picture from before Ready.
                for name in images:
                    self._deliveries.setdefault(name, deliveries[name])
                images = {k: v for k, v in images.items() if deliveries[k] > self._deliveries[k]}
                self._deliveries.update((name, deliveries[name]) for name in images)
            # The stereo pair is the one picture of the stereo camera on the headset, so its mono image does not count.
            if (shown := self._shown_camera()) in images and shown != self._stereo_camera:
                if now >= self._mono_until(shown):
                    self._touch_after = self._shown_image_count
                self._shown_image_count += 1
            self._images.update(images)
            self._seen.update(dict.fromkeys(images, now))
        # One append for each camera, to a deque of at most `FEED_MAX_IMAGES`.
        with self._feed_lock:
            for name in images:
                self._arrivals.setdefault(name, deque(maxlen=self.FEED_MAX_IMAGES)).append(now)

    def take_stereo(self, name: str, pair: np.ndarray, hfov_deg: float) -> None:
        """Take a stereo pair of camera ``name``: an RGB image with the left eye on the left and the right eye on the
        right, each ``hfov_deg`` degrees wide."""
        if pair.ndim != 3 or pair.shape[2] != 3 or pair.shape[1] % 2:
            raise ValueError(f'a stereo pair is an RGB image of two eyes side by side, got the shape {pair.shape}')
        if not 0 < hfov_deg < 180:
            raise ValueError(f'the field of view of an eye must be between 0 and 180 degrees, got {hfov_deg:g}')
        with self._changed:  # One field write, one count increment, and a notify for `wait_for_stereo`.
            self._stereo[name] = _StereoPair(pair, hfov_deg, time.monotonic())
            if self._phase is Phase.RUNNING and self._shown_camera() == name == self._stereo_camera:
                self._shown_image_count += 1
            self._changed.notify_all()

    def ask_for_stereo(self, camera: str | None) -> None:
        """Ask the stereo feed of ``camera`` for its pairs, and no other feed. None asks no feed."""
        with self._locked():  # One field write.
            if camera != self._stereo_asked:
                asked = 'no stereo feed' if camera is None else f'the stereo feed of {camera}'
                self._log(f'The service asks {asked} for its pairs')
            self._stereo_asked = camera

    def asks_for_stereo(self, camera: str) -> bool:
        """Whether the service asks the stereo feed of ``camera`` for its pairs."""
        with self._changed:  # One field read.
            return self._stereo_asked == camera

    def wait_for_stereo(self, settings: SessionParams, cancelled: threading.Event) -> None:
        """Wait up to ``STEREO_WAIT_SEC`` for a recent stereo pair of the ``stereo_camera`` of ``settings``, when it
        names one. Raise ``StereoNotFed`` when none comes, and ``PreparationCancelled`` when ``cancelled`` is set or
        the service stops."""
        name = settings.stereo_camera
        if name is None:
            return
        deadline = time.monotonic() + self.STEREO_WAIT_SEC
        with self._changed:  # Each hold reads one pair; `wait` releases the lock until a new pair or the poll time.
            while not self._stopping and not cancelled.is_set() and not self._stereo_recent(name):
                if (left := deadline - time.monotonic()) <= 0:
                    raise StereoNotFed(
                        f'the session shows {name} in stereo, and no stereo pair of it came in '
                        f'{self.STEREO_WAIT_SEC:g} s. The run must feed the stereo pair of this camera (`StereoFeed`)'
                    )
                self._changed.wait(min(left, self.CANCEL_POLL_SEC))
        if self._stopping or cancelled.is_set():
            raise PreparationCancelled('the session closed before the stereo pair came')

    def _stereo_recent(self, name: str) -> bool:
        """The last stereo pair of camera ``name`` is younger than ``FEED_SEC``. Hold the lock."""
        stereo = self._stereo.get(name)
        return stereo is not None and time.monotonic() - stereo.taken_at < self.FEED_SEC

    def shown_image_count(self) -> int:
        """The count of the images of the shown camera that the service took. It changes with each new one."""
        with self._changed:  # One int read, ordered with the increment in `take_images`.
            return self._shown_image_count

    def camera_feeds(self) -> dict[str, CameraFeed]:
        """The feed of each camera whose images reached the service in the last ``FEED_SEC``."""
        now = time.monotonic()
        since = now - self.FEED_SEC
        # Drops each camera with no image since `since`, then copies at most `FEED_MAX_IMAGES` instants per camera.
        with self._feed_lock:
            for name in [name for name, arrivals in self._arrivals.items() if arrivals[-1] <= since]:
                del self._arrivals[name]
            recent = {name: tuple(arrivals) for name, arrivals in self._arrivals.items()}
        return {
            name: CameraFeed(sum(arrived > since for arrived in arrivals) / self.FEED_SEC, now - arrivals[-1])
            for name, arrivals in recent.items()
        }

    def cancel_ready_wait(self, button_view: int) -> None:
        """Cancel the trial that waits for Ready, from the window on the station screen.

        Ready comes only from the headset or the phone, because it confirms that the person holds the controller.
        """
        with self._changed:  # Check and cancel the same wait.
            if self._phase is not Phase.READY_WAIT or self._ready is not None:
                raise NotWaiting('no trial waits for Ready')
            if button_view != self._button_view:
                raise NotWaiting('The trial changed. Check the new Ready prompt.')
            self._ready = ReadyAnswer.CANCELLED
            self._changed.notify_all()

    def press_clutch_key(self, button_view: int, *, repeated: bool) -> None:
        """Arm the key clutch of the running trial that leader arms drive, or release it, from the window on the
        station screen (`KeyClutch`). A release turns following off at once."""
        with self._locked():  # One change of the key clutch, and the follows of at most two arms.
            if not self._trial_input.uses_leaders or self._phase is not Phase.RUNNING:
                raise NoLeaderTrial('no trial that leader arms drive runs')
            was_off = self._key_clutch.seconds_left(time.monotonic_ns()) is None
            if repeated and was_off:
                # The second Space can reach the service before the first one.
                if button_view == self._button_view:
                    self._button_view += 1
                return
            if was_off and (not self._frames or button_view != self._button_view or self._handing_back):
                raise NoLeaderTrial('The clutch changed. Check the current controls.')
            self._button_view += 1
            self._key_clutch.press(time.monotonic_ns())
            if was_off:
                # A pedal press that preceded Space cannot start travel during its countdown.
                self._unhold_pedal(time.monotonic_ns())
                self._log(f'The clutch key holds in {self._key_clutch.seconds_left(time.monotonic_ns()):g} s')
                return
            self._log('The clutch key is released')
            # So the next hold is a press, also when no frame sees the release
            self._key_held = False
            # The pedal cannot rearm a leader with a press queued before the key release.
            self._unhold_pedal(time.monotonic_ns())
            for arm, follow in self._follows.items():
                if follow.on:
                    self._log(f'{self._arm_name(arm)} off (clutch key released)')
                follow.turn_off()

    @staticmethod
    def _text(view: np.ndarray, origin: tuple[int, int], line: str, scale: float) -> None:
        cv2.putText(view, line, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, line, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)

    @staticmethod
    def _badge(view: np.ndarray, origin: tuple[int, int], badge: Badge, scale: float) -> None:
        (width, height), baseline = cv2.getTextSize(badge.text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        x, y = origin
        cv2.rectangle(view, (x - 6, y - height - 5), (x + width + 6, y + baseline), badge.colour, cv2.FILLED)
        cv2.putText(view, badge.text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)

    @staticmethod
    def _wrapped(line: str, scale: float, width: int) -> tuple[list[str], bool]:
        """``line`` in at most three rows that each fit in ``width`` pixels at ``scale``. The rows break between words,
        and a word wider than ``width`` breaks between its characters. A line that needs more rows ends its third row
        with '...'. The flag says whether the whole line fits."""
        most_rows = 3

        def fits(text: str) -> bool:
            return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 4)[0][0] <= width

        def pieces(word: str) -> Iterator[str]:
            if fits(word):
                yield word
                return
            piece = ''
            for char in word:
                if piece and not fits(piece + char):
                    yield piece
                    piece = ''
                piece += char
            yield piece

        rows = ['']
        for piece in (part for word in line.split(' ') for part in pieces(word)):
            joined = f'{rows[-1]} {piece}' if rows[-1] else piece
            if rows[-1] and not fits(joined):
                rows.append(piece)
            else:
                rows[-1] = joined
        if len(rows) <= most_rows:
            return rows, all(fits(row) for row in rows)
        last = rows[most_rows - 1]
        while last and not fits(last + '...'):
            last = last.rpartition(' ')[0] if ' ' in last else last[:-1]
        return [*rows[: most_rows - 1], last + '...'], False

    @classmethod
    def _view(
        cls,
        image: np.ndarray | None,
        lines: Sequence[str | Badge],
        footer: Sequence[str] = (),
        others: Sequence[tuple[str, np.ndarray | None]] = (),
    ) -> tuple[np.ndarray, bool]:
        """``image``, or a black image, with ``lines`` of text or badges at its top and the smaller ``footer`` at its
        bottom. The flag tells whether all the lines fit above the footer without clipping.

        With ``others``, the view has a column on its right with one named cell for each of them, and ``image`` fits
        the left part of the view size.
        """
        width, height = VIEW_SIZE
        if others:
            view = np.zeros((height, width, 3), dtype=np.uint8)
            if image is not None:
                view[:] = transform_frame(image, width, height, mode=ResizeMode.PAD, resample=Resample.AREA)
            view = np.hstack([view, cls._column(others, height)])
        elif image is None:
            view = np.zeros((height, width, 3), dtype=np.uint8)
        else:
            # A copy: the text goes on the view, not on the image that the service holds.
            view = np.array(image, dtype=np.uint8, order='C')
        bottom, main_width = view.shape[0], width if others else view.shape[1]
        rows: list[str | Badge] = []
        complete = True
        for line in lines:
            wrapped, fits = cls._wrapped(line.text if isinstance(line, Badge) else line, 0.75, main_width - 20)
            complete &= fits
            rows.extend(Badge(row, line.colour) if isinstance(line, Badge) else row for row in wrapped)
        spacing = 30
        footer_spacing = 22
        complete &= spacing * len(rows) + 6 <= bottom - footer_spacing * len(footer) - 6
        for number, row in enumerate(rows):
            if isinstance(row, Badge):
                cls._badge(view, (10, 26 + spacing * number), row, 0.75)
            else:
                cls._text(view, (10, 26 + spacing * number), row, 0.75)
        for row, line in enumerate(reversed(footer)):
            cls._text(view, (10, bottom - 10 - footer_spacing * row), line, 0.55)
        return view, complete

    @classmethod
    def _column(cls, others: Sequence[tuple[str, np.ndarray | None]], height: int) -> np.ndarray:
        """The column of the view with one named cell for each of ``others``, ``height`` pixels high and as wide as
        ``OTHERS_WIDTH`` is at the height of ``VIEW_SIZE``."""
        width = OTHERS_WIDTH * height // VIEW_SIZE[1]
        column = np.zeros((height, width, 3), dtype=np.uint8)
        cell_height = height // len(others)
        for row, (name, other) in enumerate(others):
            top = row * cell_height
            if other is not None:
                cell = transform_frame(other, width, cell_height, mode=ResizeMode.PAD, resample=Resample.AREA)
                column[top : top + cell_height] = cell
            cls._text(column, (6, top + 18), name.removeprefix(keys.IMAGE_PREFIX), 0.5)
        return column

    @classmethod
    def _stereo_view(
        cls,
        pair: np.ndarray,
        lines: Sequence[str | Badge],
        footer: Sequence[str],
        others: Sequence[tuple[str, np.ndarray | None]],
    ) -> tuple[np.ndarray, bool]:
        """The two eyes of ``pair`` side by side, each with the text of `_view` at the same place, and the column of
        ``others`` on the right."""
        eye_width = pair.shape[1] // 2
        left, fits = cls._view(pair[:, :eye_width], lines, footer)
        right, right_fits = cls._view(pair[:, eye_width:], lines, footer)
        parts = [left, right]
        if others:
            parts.append(cls._column(others, pair.shape[0]))
        return np.hstack(parts), fits and right_fits

    @dataclass(frozen=True)
    class _ViewSnapshot:
        """What the headset view shows, read in one hold of the lock."""

        state: TrialState
        shown: str | None
        # Each arm, by the arm name of its channels, and whether its control is on
        controls: tuple[tuple[str | None, bool], ...]
        # The arms whose control went off because no controller data came
        connection_lost: frozenset[str | None]
        # Each arm that waits for its leader, and its largest joint gap in radians, or None before the first check
        waits: Mapping[str | None, float | None]
        trial_input: InputControls
        names: tuple[str, ...]
        images: Mapping[str, np.ndarray]
        help: WaitingHelp | None
        takeover: tuple[str, ...]
        # The stereo camera of the trial and its last pair, whose left eye is its image in ``images``
        stereo_camera: str | None
        stereo: _StereoPair | None
        # Whether the operator holds the arms, including a pause
        taken: bool
        # The turn mapping of each arm, `tool` or `world`, in a trial with tool rotation, else empty
        turns: Mapping[str | None, str]

    def text_snapshot(self, task: bool = True) -> tuple[TrialState, ViewText]:
        """The prompt and its controls from the same frame, even when the policy changes during layout."""
        with self._locked():  # One trial state and one image reference per camera.
            snapshot = self._view_snapshot()
        return snapshot.state, self._text_of(snapshot, task)

    def view_text(self, task: bool = True) -> ViewText:
        """The text of the headset view in the state of the trial. A running trial shows its task only with ``task``."""
        return self.text_snapshot(task)[1]

    def view(self, camera: bool = True, task: bool = True) -> HeadsetView:
        """The view for the headset: the camera image of a running trial, or black with no ``camera``, with
        `view_text` on it. With more than one camera, a column on the right shows the other cameras. The stereo camera
        shows as the last stereo pair: while a running trial shows it, the view has the two eyes side by side, with its
        `StereoLayout`, and else the column shows its left eye."""
        with self._locked():  # It copies the state that the view shows, with one image reference for each camera.
            snapshot = self._view_snapshot()
            shows_images = snapshot.state.phase is Phase.RUNNING and camera
            until = math.inf
            if shows_images and self._trial_cameras:
                seen = self._headset_seen()
                until = min(seen.get(name, -math.inf) for name in self._trial_cameras) + self.FEED_SEC
            if time.monotonic() < until:
                self._video_until = until
        text = self._text_of(snapshot, task)
        shown, names = snapshot.shown, snapshot.names
        image = snapshot.images.get(shown) if shows_images and shown is not None else None
        main = shown if shown in names else next(iter(names), None)
        others = [(name, snapshot.images.get(name) if shows_images else None) for name in names if name != main]
        stereo = snapshot.stereo
        layout = None
        if not shows_images or stereo is None or shown != snapshot.stereo_camera:
            rendered, fits = self._view(image, text.lines, text.footer, others)
        else:
            height, width = stereo.pair.shape[:2]
            layout = StereoLayout(stereo.hfov_deg, (width // 2, height), self.stereo_pitch_deg)
            rendered, fits = self._stereo_view(stereo.pair, text.lines, text.footer, others)
        # The waiting image carries no instructions. Neither it nor clipped text can authorize a press.
        visible = fits and not snapshot.state.waiting_for_robot and time.monotonic() < until
        return HeadsetView(rendered, layout, snapshot.state.button_view if visible else 0)

    def _help_badge(self, request: WaitingHelp) -> Badge:
        title = f'Help request {request.n}' if request.request.kind is HelpKind.APPROVE else 'Help request'
        return Badge(title, self.HELP_COLOUR)

    def phone_view(self) -> HeadsetView:
        """The chosen camera with the task and any help request. The phone draws its own controls."""
        with self._locked():  # The phase, camera and request must agree. Copy one image reference per camera.
            snapshot = self._view_snapshot()
            shown = snapshot.shown
            until = self._mono_until(shown)
        if snapshot.state.phase is not Phase.RUNNING or shown is None:
            return HeadsetView(self._view(None, ())[0], None)
        lines: list[str | Badge] = [] if snapshot.state.waiting_for_robot else [snapshot.state.task]
        if snapshot.help is not None:
            lines.extend((self._help_badge(snapshot.help), snapshot.help.request.reason))
            if snapshot.state.confirm_tap is Event.YES:
                lines.append('Tap Complete for Yes or Give up for No')
        image = snapshot.images.get(shown)
        rendered, fits = self._view(image, lines)
        visible = image is not None and fits and not snapshot.state.waiting_for_robot and time.monotonic() < until
        return HeadsetView(rendered, None, snapshot.state.button_view if visible else 0)

    def _view_snapshot(self) -> _ViewSnapshot:
        """Hold the lock."""
        # The state first, because the end of an old dropped trial clears the arms
        state, shown, names = self._state(), self._shown_camera(), self.cameras().names
        controls = tuple(self._controls().items())
        connection_lost = frozenset(self._connection_lost)
        waits = {arm: follow.gap for arm, follow in self._follows.items() if follow.waiting}
        stereo_camera = self._stereo_camera
        images = {name: image for name, image in self._images.items() if name != stereo_camera}
        stereo = None if stereo_camera is None else self._stereo.get(stereo_camera)
        if stereo_camera is not None and stereo is not None:
            images[stereo_camera] = stereo.pair[:, : stereo.pair.shape[1] // 2]
        takeover = tuple(self._takeover)
        return self._ViewSnapshot(
            state,
            shown,
            controls,
            connection_lost,
            waits,
            self._trial_input,
            names,
            images,
            self._help,
            takeover,
            stereo_camera,
            stereo,
            self._taken,
            {arm: self._turn_name(self._turns_in_tool_axes(arm)) for arm in self._trackers}
            if self._tool_rotation
            else {},
        )

    @staticmethod
    def _turn_name(tool: bool) -> str:
        return 'tool' if tool else 'world'

    def _turns_in_tool_axes(self, arm: str | None) -> bool:
        """Whether a turn of the hand turns the gripper of ``arm`` about its own axes now. Hold the lock."""
        umi = self._operator_position is None
        return self._tool_rotation and not umi and self._shown_camera() == WRIST_CAMERAS.get(arm)

    def _control_lines(self, snapshot: _ViewSnapshot) -> list[str | Badge]:
        """The state of the clutch of each arm and the button that changes it, on the colour of the state. The line of
        an arm in ``connection_lost`` names that cause, and the line of an arm that waits for its leader names the
        gap."""
        lines = []
        connection_lost, trial_input = snapshot.connection_lost, snapshot.trial_input
        for arm, on in snapshot.controls:
            name = self._arm_name(arm)
            turn = f', turn: {snapshot.turns[arm]}' if arm in snapshot.turns else ''
            clutch = trial_input.clutch_name(RIGHT if trial_input.uses_leaders else ARM_CONTROLLERS[arm])
            if trial_input.uses_leaders:
                keys_only = trial_input.keys_only
                to_off = (
                    f'press {KEY_CLUTCH_NAME}'
                    if snapshot.state.key_clutch_in == 0 or keys_only
                    else f'release {clutch}'
                )
                to_on = f'press {KEY_CLUTCH_NAME}' if keys_only else f'hold {clutch}'
            else:
                to_off, to_on = clutch, clutch
            if arm in snapshot.waits:
                gap = snapshot.waits[arm]
                apart = '' if gap is None else f', {gap:.2f} rad apart'
                action = (
                    'hands off while the leader moves'
                    if snapshot.state.leader_takeover
                    else 'move the leader to the arm'
                )
                lines.append(Badge(f'{name} waits: {action}{apart} ({to_off}: off)', self.WAIT_COLOUR))
            elif on:
                lines.append(Badge(f'{name} on{turn} ({to_off}: off)', self.CONTROL_ON_COLOUR))
            else:
                cause = ': connection lost' if arm in connection_lost else ''
                action = f' ({to_on}: on)' if snapshot.state.key_clutch_in is None else ''
                lines.append(Badge(f'{name} off{cause}{turn}{action}', self.CONTROL_OFF_COLOUR))
        return lines

    @staticmethod
    def _lost_input(trial_input: InputControls, arms: Collection[str | None]) -> str:
        if trial_input.uses_leaders:
            return 'the pedal or a leader arm'
        if len(arms) > 1:
            return 'both controllers'
        return f'the {ARM_CONTROLLERS[next(iter(arms))]} controller'

    @staticmethod
    def _ready_lines(names: Mapping[Control, str]) -> tuple[str, ...]:
        """The lines of a trial that waits for Ready."""
        cancel_name = names.get(Control.CANCEL)
        cancel = () if cancel_name is None else (f'Press {cancel_name}: Cancel',)
        return (f'Press {names[Control.CONFIRM]}: Ready', *cancel)

    @staticmethod
    def _answer_line(names: Mapping[Control, str]) -> str:
        """The line that tells how to answer an approve request."""
        cancel_name = names.get(Control.CANCEL)
        no = '' if cancel_name is None else f'. Press {cancel_name}: No'
        return f'Press {names[Control.CONFIRM]}: Yes{no}'

    def _end_line(self, snapshot: _ViewSnapshot) -> str:
        """The line of a running trial that tells how to end it."""
        names = snapshot.trial_input.names
        cancel_name = names.get(Control.CANCEL)
        confirm = names[Control.CONFIRM]
        if snapshot.state.touch_trial:
            return f'Hold {self.hold_sec:g} s: Complete or Give up'
        if snapshot.takeover:
            give_up = '' if cancel_name is None else f', {cancel_name} to give up'
            return f'Press {self.hold_sec:g} s: {confirm} to complete{give_up}'
        duration = f' {self.hold_sec:g} s' if snapshot.state.leader_takeover else ''
        give_up = '' if cancel_name is None else f'. Hold {cancel_name}{duration}: Give up'
        return f'Hold {confirm}{duration}: Complete{give_up}'

    @staticmethod
    def _leader_takeover_line(trial_input: InputControls) -> str:
        """The line that tells how to take the arms from the model and how to give them back."""
        names = trial_input.names
        take = f'Press {KEY_CLUTCH_NAME}' if trial_input.keys_only else f'Hold {names[Control.CLUTCH]}'
        return f'{take}: take over. Tap {names[Control.CONFIRM]}: hand back'

    def _driving_lines(self, snapshot: _ViewSnapshot) -> list[str | Badge]:
        """Show a handback hint only when a tap is free to hand back."""
        trial_input = snapshot.trial_input
        if snapshot.state.touch_trial:
            if snapshot.state.handing_back:
                return [Badge('Releasing control.', self.WAIT_COLOUR)]
            if snapshot.state.paused:
                return [Badge('Paused. Tap Resume.', self.WAIT_COLOUR)]
            if snapshot.state.control:
                return [Badge('You have control. Tap Pause.', self.CONTROL_ON_COLOUR)]
            return [Badge('Not controlling. Tap Take control.', self.CONTROL_OFF_COLOUR)]
        if snapshot.state.handing_back:
            return [Badge('Returning control to the model.', self.WAIT_COLOUR)]
        remaining = snapshot.state.key_clutch_in
        if remaining is not None and remaining > 0:
            countdown: list[str | Badge] = [
                Badge(f'Keep hands off. The leaders engage in {math.ceil(remaining)} s.', self.WAIT_COLOUR),
                f'Press {KEY_CLUTCH_NAME} to cancel.',
            ]
            if snapshot.state.confirm_tap is Event.HAND_BACK:
                countdown.append(f'Tap {trial_input.names[Control.CONFIRM]} to hand back.')
            return countdown
        if snapshot.takeover:
            clutch = trial_input.names[Control.CLUTCH]
            controls: list[str | Badge]
            if snapshot.state.paused:
                controls = [Badge(f'Paused. Press {clutch} to resume.', self.WAIT_COLOUR)]
            elif snapshot.state.control:
                controls = [Badge(f'Operator selected. Press {clutch} to pause.', self.CONTROL_ON_COLOUR)]
            else:
                controls = [Badge(f'Model selected. Press {clutch} to take over.', self.CONTROL_OFF_COLOUR)]
            if snapshot.state.confirm_tap is Event.HAND_BACK:
                controls.append(f'Tap {trial_input.names[Control.CONFIRM]} to return control to the model.')
        else:
            controls = self._control_lines(snapshot)
        if snapshot.state.leader_takeover:
            if remaining is not None:
                hint = [f'Press {KEY_CLUTCH_NAME} to stop following.']
                if snapshot.state.confirm_tap is Event.HAND_BACK:
                    hint.append(f'Tap {trial_input.names[Control.CONFIRM]} to hand back.')
            else:
                hint = [] if snapshot.state.confirm_tap is Event.YES else [self._leader_takeover_line(trial_input)]
            controls = [
                Badge('Operator holds the arms', self.CONTROL_ON_COLOUR)
                if snapshot.taken
                else Badge('Model selected', self.CONTROL_OFF_COLOUR),
                *hint,
                *controls,
            ]
        return controls

    def _text_of(self, snapshot: _ViewSnapshot, task: bool) -> ViewText:
        footer, trial_input = (CAMERA_HINT,), snapshot.trial_input
        names = trial_input.names
        match snapshot.state.phase:
            case Phase.IDLE | Phase.HEADS_UP:
                return ViewText(('Waiting for a trial',), footer)
            case Phase.READY_WAIT:
                if snapshot.takeover:
                    clutch = names[Control.CLUTCH]
                    take = 'take both arms' if len(snapshot.takeover) > 1 else 'take over'
                    ready, *cancel = self._ready_lines(names)
                    controls = f'Press {clutch}: {take}, pause, resume'
                    return ViewText((f'{ready}. The model starts.', controls, *cancel), footer)
                if snapshot.state.leader_takeover:
                    ready, *cancel = self._ready_lines(names)
                    return ViewText(
                        (f'{ready}. The model starts.', self._leader_takeover_line(trial_input), *cancel), footer
                    )
                return ViewText(('Human trial', *self._ready_lines(names)), footer)
            case Phase.ENDED:
                if snapshot.takeover or snapshot.state.leader_takeover:
                    line = 'The trial ended'
                    if snapshot.connection_lost:
                        line = f'Trial stopped. Lost {self._lost_input(trial_input, snapshot.connection_lost)}.'
                    return ViewText((line,), footer)
                return ViewText(('The trial ended', 'Give the verdict on the console'), footer)
        if snapshot.shown is not None:
            footer = (f'Camera: {snapshot.shown}', *footer)
        if snapshot.state.waiting_for_robot:
            return ViewText(('Trial starting: waiting for the robot',), footer)
        request: tuple[str | Badge, ...] = ()
        ends: tuple[str, ...] = (self._end_line(snapshot),)
        if snapshot.help is not None:
            awaits_approval = snapshot.state.confirm_tap is Event.YES
            request = (self._help_badge(snapshot.help), snapshot.help.request.reason)
            if awaits_approval:
                request += (self._answer_line(names),)
            elif not (snapshot.takeover or snapshot.state.leader_takeover):
                request += ('Control on: help. Control off: hand back',)
            # A press of B or of the stick answers an approve request, so it does not hold.
            ends = () if awaits_approval else ends
        controls = self._driving_lines(snapshot)
        lines = (*request, *controls, *ends)
        return ViewText((snapshot.state.task, *lines) if task else lines, footer)

    # The RGB colour behind the control line of an arm whose control is on, off, or waits for its leader, and behind a
    # help request
    CONTROL_ON_COLOUR = (6, 214, 160)
    CONTROL_OFF_COLOUR = (255, 209, 102)
    WAIT_COLOUR = (17, 138, 178)
    HELP_COLOUR = (239, 71, 111)

    def _shown_camera(self) -> str | None:
        """The camera that the headset shows. Hold the lock."""
        for name in (self._chosen_camera, self._headset_camera):
            if name is not None and name in self._trial_cameras:
                return name
        return next(iter(self._trial_cameras), None)

    def session_input(self, settings: SessionParams) -> InputControls:
        """The input of a session with ``settings``. Raise ``ValueError`` for an input that the service lacks."""
        teleop_input = self.default_input if settings.teleop_input is None else settings.teleop_input
        if teleop_input not in self._inputs:
            taken = ', '.join(kind.name for kind in self._inputs)
            raise ValueError(f'the session asks for the input {teleop_input.name}, and the service takes {taken}')
        return self._inputs[teleop_input]

    def start_heads_up(self, settings: SessionParams) -> None:
        """Start the heads-up of a run that has a teleop episode, in place of the trial that the service kept."""
        with self._locked():  # Field writes only: no reader sees the heads-up with the fields of the old trial.
            self._clear_trial('a warm-up session starts')
            self._use_input(self.session_input(settings))
            self._set_phase(Phase.HEADS_UP, 'a warm-up session starts')
            self._remote = settings.remote
            self._heads_up_until = time.monotonic() + self.heads_up_limit
            self._heads_ups += 1

    def _tool_rotation_of(self, settings: SessionParams) -> bool:
        return self.tool_rotation if settings.tool_rotation is None else settings.tool_rotation

    def resume_dropped_trial(self, settings: SessionParams) -> ResumeOutcome:
        """Resume the trial whose session dropped after its first frame request, as the next session of its client.

        The client opens such a session again within its reconnect deadline, and the teleoperator pressed Ready already.
        """
        with self._locked():
            self._forget_what_expired()
            same_input = self.session_input(settings) is self._trial_input
            if self._resumable_until is None or settings.takeover or not same_input:
                return ResumeOutcome.NO_DROPPED_TRIAL
            self._resumable_until, self._trial_cameras = None, settings.cameras
            self._headset_camera, self._stereo_camera = settings.headset_camera, settings.stereo_camera
            self._remote = settings.remote
            self._tool_rotation = self._tool_rotation_of(settings)
            self._log('A new session resumed the dropped trial')
            return ResumeOutcome.RESUMED

    def wait_for_ready(self, settings: SessionParams, cancelled: threading.Event) -> None:
        """Start a new trial of a session with ``settings``, and wait up to the ready limit for Ready.

        Raise ``TrialNotStarted`` for Cancel or for no Ready within the ready limit, and ``PreparationCancelled`` when
        ``cancelled`` is set or the service stops.
        """
        deadline = time.monotonic() + self.ready_limit
        with self._locked():
            self._clear_trial('a new trial starts')
            self._use_input(self.session_input(settings))
            leaders = self._trial_input.uses_leaders
            self._set_phase(Phase.READY_WAIT, 'a session waits for Ready')
            takeover = settings.takeover and not leaders
            self._takeover = {ARM_CONTROLLERS[arm]: arm for arm in settings.arms.value} if takeover else {}
            self._leader_takeover = settings.takeover and leaders
            if self._takeover == {RIGHT: None}:
                self._takeover_start = time.monotonic_ns()
            self._ready = None
            if not leaders and settings.arms is Arms.ONE and settings.operator_position is not None:
                self._touch_trial = str(time.monotonic_ns())
            self._trial_cameras, self._headset_camera = settings.cameras, settings.headset_camera
            self._stereo_camera = settings.stereo_camera
            self._remote = settings.remote
            self._tool_rotation = self._tool_rotation_of(settings)
            tracked_at_before = self._tracked_at_ns
        # A second hold, so that the start of the wait is in the log while the wait runs
        with self._locked():
            while (
                self._ready is None
                and not self._stopping
                and not cancelled.is_set()
                and (left := deadline - time.monotonic()) > 0
            ):
                self._changed.wait(min(left, self.CANCEL_POLL_SEC))
            ready, tracked_in_wait = self._ready, self._tracked_at_ns != tracked_at_before
            if ready is ReadyAnswer.READY and leaders:
                self._set_phase(Phase.RUNNING, 'B: Ready')
                self._follows = {arm: LeaderFollow(self._meet_rad) for arm in settings.arms.value}
            elif ready is ReadyAnswer.READY:
                self._set_phase(Phase.RUNNING, 'B: Ready')
                self._trackers = {
                    arm: Tracker(settings.operator(), self.controller_axes) for arm in settings.arms.value
                }
                if (cutoff := settings.hand_cutoff_hz) is not None:
                    self._hand_filters = {arm: HandFilter(cutoff) for arm in settings.arms.value}
                self._operator_position = settings.operator_position
                # In UMI mode control comes on with the trackers
                for arm in [arm for arm, tracker in self._trackers.items() if tracker.on]:
                    self._log(f'{self._arm_name(arm)} on (B: Ready, in UMI mode)')
            elif self._stopping or cancelled.is_set():
                self._clear_trial('the session closed before Ready')
            elif ready is ReadyAnswer.CANCELLED:
                self._clear_trial('Cancel')
            else:
                self._clear_trial('no Ready within the ready limit')
        if ready is ReadyAnswer.READY:
            return
        if self._stopping or cancelled.is_set():
            raise PreparationCancelled('the session closed before the teleoperator was ready')
        if ready is ReadyAnswer.CANCELLED:
            raise TrialNotStarted('the teleoperator cancelled the trial')
        not_ready = 'the teleoperator was not ready within the ready limit of the service'
        raise TrialNotStarted(not_ready if tracked_in_wait else f'{not_ready}, and no controller data came in the wait')

    class _Grip:
        """The grip command of one arm while its control is on: ``start`` when control came on, until the trigger comes
        within ``catch`` of it or passes it, and then the trigger."""

        def __init__(self, start: float, trigger: float, catch: float):
            self.command = start
            self._above = trigger > start
            self._catch = catch
            self._caught = False

        def update(self, trigger: float) -> float:
            if not self._caught:
                self._caught = abs(trigger - self.command) <= self._catch or (trigger > self.command) != self._above
            if self._caught:
                self.command = trigger
            return self.command

    def _drive_leader(
        self, arm: str | None, follow: LeaderFollow, sample: _Sample | None, request: Mapping[str, Any], key_held: bool
    ) -> np.ndarray | None:
        """The joints and the grip of the leader of ``arm`` while ``arm`` follows it. Following stops when the pedal
        or the window keys go silent while ``key_held`` is false, when the leader goes silent, or when the arm reports
        an error. A busy arm waits to meet its leader again. Hold the lock."""
        if not (follow.waiting or follow.on):
            return None
        name = self._arm_name(arm)
        reading = self.leaders[arm].reading()
        status = RobotStatus(int(np.asarray(request[keys.arm_channel(STATUS, arm)]).item()))
        silence = f'within the silence limit of {self.silence_limit} s'
        cause = None
        if not key_held and (sample is None or RIGHT not in sample.controls):
            self._connection_lost.add(arm)
            cause = f'connection lost, no {"window key" if self._trial_input.keys_only else "pedal"} data {silence}'
        elif reading is None or time.monotonic_ns() - reading.taken_ns > self.silence_limit * 1e9:
            self._connection_lost.add(arm)
            cause = f'connection lost, no leader data {silence}'
        elif not (np.isfinite(reading.joints).all() and np.isfinite(reading.grip)):
            cause = 'the leader sends a value that is not finite'
        elif status is RobotStatus.ERROR:
            cause = 'the arm reports an error'
        if cause is not None:
            if follow.on:
                self._log(f'{name} off: {cause}')
            follow.turn_off()
            return None
        if status is RobotStatus.BUSY:
            if follow.on:
                self._log(f'{name} waits: the arm runs a move of its driver')
            follow.wait()
            return None
        assert reading is not None
        robot_grip = float(np.asarray(request[keys.arm_channel(GRIP, arm)], dtype=float).reshape(-1)[0])
        if follow.waiting:
            follow.meet(reading.joints, np.asarray(request[keys.arm_channel(JOINTS, arm)], dtype=float))
            if not follow.on:
                return None
            self._grips[arm] = self._Grip(robot_grip, reading.grip, self._grip_catch)
            self._log(f'{name} on (clutch held)')
        return np.append(reading.joints, self._grips[arm].update(reading.grip))

    def _end_trial(self, end: PolicyEnd, cause: str) -> dict[str, Any]:
        """End the trial with ``end``, and return the element that ends it. Hold the lock."""
        self._end = {END: end.value}
        self._set_phase(Phase.ENDED, cause)
        self._free_leaders()
        return self._end

    def _answer(self, events: Sequence[tuple[str, Event]], asked: WaitingHelp | None) -> dict[str, Any] | None:
        """Take the answer presses in ``events``, and return the end element when ``events`` end the trial. An answer
        counts only while ``asked`` still waits. Hold the lock."""
        for controller, event in events:
            match event:
                case Event.COMPLETE:
                    return self._end_trial(PolicyEnd.COMPLETE, 'hold B: Complete')
                case Event.GIVE_UP:
                    return self._end_trial(PolicyEnd.GIVE_UP, 'hold the stick: Give up')
                case Event.YES | Event.NO if asked is not None and asked == self._help:
                    answer = HelpAnswer.YES if event is Event.YES else HelpAnswer.NO
                    self._press = AnswerPress(answer=answer, time=time.monotonic_ns(), n=asked.n)
                    self._log(f'Answer {answer} to the help request {asked.n}: {asked.request.reason}')
                case Event.YES | Event.NO:
                    control = Control.CONFIRM if event is Event.YES else Control.CANCEL
                    self._log_ignored(controller, control, 'the help request changed before the next frame')
        return None

    def _sync_leaders(self, request: Mapping[str, Any]) -> None:
        """In a takeover, drive each leader whose arm waits for it to the joints of the arm in ``request``, by the
        motors of the leader, and free each leader whose arm does not wait. A held arm can still move to its last
        target, so a leader travels again when its arm moves half of ``meet_rad`` from the target. Hold the lock."""
        for arm, follow in self._follows.items():
            travels = self._leader_takeover and follow.waiting
            joints = np.asarray(request[keys.arm_channel(JOINTS, arm)], dtype=float)
            target = self._travelling.get(arm)
            if travels and (target is None or np.max(np.abs(joints - target)) > self._meet_rad / 2):
                self.leaders[arm].travel_to(joints)
                self._travelling[arm] = joints
                self._log(f'The leader of {self._arm_name(arm)} travels to the arm')
            elif not travels and target is not None:
                self.leaders[arm].travel_to(None)
                del self._travelling[arm]

    @staticmethod
    def _robot_target(request: Mapping[str, Any], arm: str | None) -> np.ndarray:
        """The joints and the grip of ``arm`` in ``request``, as a target of its leader."""
        joints = np.asarray(request[keys.arm_channel(JOINTS, arm)], dtype=np.float64).reshape(-1)
        grip = np.asarray(request[keys.arm_channel(GRIP, arm)], dtype=np.float64).reshape(-1)[:1]
        return np.concatenate([joints, grip])

    @property
    def _taken(self) -> bool:
        """Whether the operator owns the arms, including a pause."""
        return bool(self._holds) or (bool(self._takeover) and any(tracker.on for tracker in self._trackers.values()))

    def _apply_leaders(
        self,
        sample: _Sample | None,
        events: Sequence[tuple[str, Event]],
        unheld: bool,
        request: Mapping[str, Any],
        asked: WaitingHelp | None,
    ) -> dict[str, Any]:
        """The frame element of ``events`` and the leader arms: the joints and the grip of the leader of each arm
        that follows its leader. ``unheld`` tells whether a sample since the previous frame had the clutch up or no
        pedal data. A press of the clutch also shows a release between two samples. While the key clutch holds, the
        pedal does not count, and the start of its hold is a press. Hold the lock."""
        end = self._answer(events, asked)
        if end is not None:
            return end
        element = {} if self._press is None else self._press.to_commands()
        pedal = None if sample is None else sample.controls.get(RIGHT)
        key_held = self._key_clutch.held(time.monotonic_ns())
        if key_held and self._trial_input.keys_only and pedal is None:
            # With no pedal, only the window keys can stop the arm
            self._log(f'The clutch key is released: no window key data within {self.silence_limit} s')
            self._key_clutch.release()
            self._button_view += 1
            key_held = False
        key_pressed, self._key_held = key_held and not self._key_held, key_held
        held = key_held or (pedal is not None and Control.CLUTCH in pedal.down)
        # The later of a clutch press and a hand back counts
        last = next((event for _, event in reversed(events) if event in (Event.CLUTCH, Event.HAND_BACK)), None)
        pressed = key_pressed or (not key_held and last is Event.CLUTCH)
        if self._taken and last is Event.HAND_BACK:
            self._key_clutch.release()
            self._key_held = key_held = pressed = False
            self._holds = {}
            self._log('The operator hands the arms back to the model')
            for follow in self._follows.values():
                follow.turn_off()
        if self._leader_takeover and pressed and held and not self._taken:
            self._holds = {arm: self._robot_target(request, arm) for arm in self._follows}
            self._log('The operator takes the arms')
        for arm, follow in self._follows.items():
            if pedal is not None and not key_held and (follow.waiting or follow.on) and (unheld or pressed or not held):
                if follow.on:
                    self._log(f'{self._arm_name(arm)} off (pedal not held)')
                follow.turn_off()
            if pressed and held and not (follow.waiting or follow.on):
                follow.wait()
                self._connection_lost.discard(arm)
                self._log(f'{self._arm_name(arm)} waits for its leader (clutch held)')
        led = False
        for arm, follow in self._follows.items():
            joints = self._drive_leader(arm, follow, sample, request, key_held)
            if joints is not None:
                led = True
                element[keys.arm_channel(ACTION, arm)] = joints
                if self._taken:
                    self._holds[arm] = joints
            elif self._taken:
                element[keys.arm_channel(ACTION, arm)] = self._holds[arm]
        self._sync_leaders(request)
        if self._taken and not led:
            element[HOLD] = True
        return element

    def next_frame(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Take the state of the arms in ``request``, and answer with the element of the next frame: the target of the
        teleoperator, with the end of the trial once the teleoperator ends it."""
        with self._locked():  # One frame: the events, and the clutch and the target of at most two arms.
            self._frame_at_ns = time.monotonic_ns()
            sample = self._newest_sample()
            takeover = bool(self._takeover) or self._leader_takeover
            if self._leader_takeover and (sample is None or RIGHT not in sample.controls):
                self._connection_lost.update(self._follows)
            if takeover and self._phase is Phase.RUNNING and (sample is None or self._connection_lost):
                if sample is None:
                    self._connection_lost.update(self._trackers)
                for tracker in [*self._trackers.values(), *self._follows.values()]:
                    tracker.turn_off()
                self._free_leaders()
                self._set_phase(Phase.ENDED, f'lost {self._lost_input(self._trial_input, self._connection_lost)}')
            if self._phase is Phase.ENDED:
                if takeover and self._connection_lost:
                    lost = self._lost_input(self._trial_input, self._connection_lost)
                    raise RuntimeError(f'Takeover trial stopped. Lost tracking of {lost}.')
                assert self._end is not None
                return self._end
            if self._phase is not Phase.RUNNING:
                raise ValueError(f'a frame request came in the {self._phase} phase')
            self._task = str(request[TASK])
            waiting = request.get(CONTROL_WAITING_HELP)
            # The presses since the last frame answer the request that the last frame showed.
            asked, self._help = self._help, None if waiting is None else WaitingHelp.model_validate_json(waiting)
            if asked != self._help and any(
                help_request is not None and help_request.request.kind is HelpKind.APPROVE
                for help_request in (asked, self._help)
            ):
                self._button_view += 1
                for controls in self._control_maps.values():
                    controls.cancel_confirm()
                self._help_after = self._shown_image_count
            assert self._trackers or self._follows, 'a running trial has the clutches of its Ready'
            if self._follows:
                tap = self._confirm_tap()
                events, self._events, self._clutched = self._events, [], set()
                unheld, self._clutch_unheld = self._clutch_unheld, False
                element = self._apply_leaders(sample, events, unheld, request, asked)
                # The first frame replaces the waiting screen with the alignment instructions.
                if (
                    not self._frames
                    or self._confirm_tap() is not tap
                    or any(event is Event.HAND_BACK for _, event in events)
                ):
                    self._button_view += 1
                self._frames += 1
                return element
            robot = {arm: self._arm_state(request, arm) for arm in self._trackers}
            events, self._events, self._clutched = self._events, [], set()
            before = self._taken, bool(self._holds)
            element, targets = self._apply(sample, events, robot, asked)
            if self._takeover and (
                (self._taken, bool(self._holds)) != before or any(event is Event.HAND_BACK for _, event in events)
            ):
                self._button_view += 1
            if self._touch_trial is not None:
                grip = self._grips.get(None)
                self._touch_grip = robot[None].grip if grip is None or not self._taken else grip.command
            if self._new_contact_sense is not None:
                self._sense_contacts(request, self._new_contact_sense, robot, targets)
            self._frames += 1
            return element

    @dataclass(frozen=True)
    class _ArmState:
        """The pose and the grip of an arm in a frame request."""

        pose: geom.Transform3D
        grip: float

    @staticmethod
    def _arm_state(request: Mapping[str, Any], arm: str | None) -> _ArmState:
        pose = np.asarray(request[keys.arm_channel(EE_POSE, arm)], dtype=float)
        grip = np.asarray(request[keys.arm_channel(GRIP, arm)], dtype=float).reshape(-1)[0]
        return TeleopService._ArmState(geom.Transform3D.from_vector(pose, QUAT), float(grip))

    def _sense_contacts(
        self,
        request: Mapping[str, Any],
        new_sense: Callable[[], ContactSense],
        robot: Mapping[str | None, _ArmState],
        targets: Mapping[str | None, geom.Transform3D],
    ) -> None:
        """Count a buzz for each arm under control whose contact starts with the status in ``request``, and its wrench
        there with the force rule on, its pose in ``robot`` and its target in ``targets``. ``new_sense`` makes the
        contact sense of an arm. Hold the lock."""
        for arm in self._trackers:
            sense = self._contacts.setdefault(arm, new_sense())
            wrench = None if self.contact_force is None else np.asarray(request[keys.arm_channel(EE_WRENCH, arm)])
            status = RobotStatus(int(np.asarray(request[keys.arm_channel(STATUS, arm)]).item()))
            target = targets.get(arm)
            position = robot[arm].pose.translation
            update = sense.update(
                time.monotonic(), wrench, status, position, None if target is None else target.translation
            )
            if update.non_finite_force and arm not in self._non_finite_wrench:
                # The buzz is an optional feature, so a bad wrench skips the frame and does not end the session
                self._non_finite_wrench.add(arm)
                line = 'a frame with a force that is not finite gives no buzz (one log in each trial)'
                self._log(f'{self._arm_name(arm)} contact: {line}', logging.ERROR)
            match update.contact:
                case ContactChange.FORCE:
                    line = f'the force changed by {update.force_change:.1f} N and held for {sense.hold_sec:g} s'
                case ContactChange.LAG:
                    line = f'the target stayed {update.lag * 1000:.0f} mm below the arm for {sense.lag_hold_sec:g} s'
                case ContactChange.NONE:
                    continue
            self._buzzes[ARM_CONTROLLERS[arm]] += 1
            self._log(f'{self._arm_name(arm)} contact ({update.contact.value}): {line}')

    def buzzes(self) -> dict[str, int]:
        """The count of the contacts since the service started, by the controller that drives the arm."""
        with self._locked():
            return dict(self._buzzes)

    @staticmethod
    def _pose_text(name: str, pose: geom.Transform3D | None) -> str:
        """``pose`` as the fields ``<name>_xyz`` in metres and ``<name>_quat`` as w, x, y, z, to 3 decimals."""
        if pose is None:
            return f'{name}_xyz=none {name}_quat=none'
        xyz, quat = (
            ','.join(f'{value:.3f}' for value in values) for values in (pose.translation, pose.rotation.as_quat)
        )
        return f'{name}_xyz={xyz} {name}_quat={quat}'

    def _log_hand(
        self, arm: str | None, control: str, hand: geom.Transform3D | None, target: geom.Transform3D | None
    ) -> None:
        """Log the ``hand`` pose of the controller of ``arm`` in the headset frame, before the hand filter, and the
        ``target`` of the arm in the robot frame. ``control`` is on, held or off. Hold the lock."""
        self._hand_logged_ns[arm] = time.monotonic_ns()
        operator = 'none' if self._operator_position is None else self._operator_position.name
        turn = self._turn_name(self._trackers[arm].tool_rotation)
        self._log(
            f'Hand pose: controller={ARM_CONTROLLERS[arm]} control={control} {self._pose_text("hand", hand)} '
            f'{self._pose_text("target", target)} operator={operator} turn={turn}'
        )

    def _drive_arm(
        self, arm: str | None, sample: _Sample | None, events: Sequence[tuple[str, Event]], robot: _ArmState
    ) -> tuple[geom.Transform3D, float] | None:
        """Apply clutch presses and return a target and a grip only while the controller drives the arm. Hold the
        lock."""
        tracker, controller = self._trackers[arm], ARM_CONTROLLERS[arm]
        name, clutch = self._arm_name(arm), self._trial_input.clutch_name(controller)
        pose = None if sample is None else sample.poses.get(controller)
        hand = None if sample is None else sample.hands.get(controller)
        buttons = None if sample is None else sample.buttons.get(controller)
        target = None if pose is None else tracker.update(pose)
        # In UMI mode control is always on, and the clutch does nothing
        umi = tracker.is_umi_mode
        tool = self._turns_in_tool_axes(arm)
        if pose is not None and target is not None and tracker.on and not umi and tracker.tool_rotation != tool:
            # A view change goes on from the target, so the target does not jump
            tracker.change_turn_mapping(target, pose, tool)
            self._log(f'{name} turn: {self._turn_name(tool)} (the shown camera changed)')
        engaged = False
        held = None
        for source, event in events:
            if event is Event.HAND_BACK:
                self._holds.pop(arm, None)
                tracker.turn_off()
                self._log(f'{name} control released')
                continue
            if umi or source != controller or event is not Event.CLUTCH:
                continue
            if tracker.on:
                tracker.turn_off()
                if self._takeover:
                    # Freeze once at the measured pose. The last requested pose can lie beyond a contact.
                    grip = self._grips[arm].command if self._touch_trial and arm in self._grips else robot.grip
                    self._holds[arm] = np.append(robot.pose.as_vector(QUAT), grip)
                change = 'off'
            elif pose is not None:
                held = self._holds.pop(arm, None)
                tracker.turn_on(robot.pose, pose, tool)
                engaged = True
                target = tracker.update(pose)
                self._connection_lost.discard(arm)
                change = 'on'
            else:
                continue
            self._log(f'{name} {change} ({clutch})')
            self._log_hand(arm, change, hand, target)
        if target is None and tracker.on and not umi:
            tracker.turn_off()
            if sample is None:
                self._connection_lost.add(arm)
                silence = f'no controller data within the silence limit of {self.silence_limit} s'
                self._log(f'{name} off: connection lost, {silence}')
            else:
                self._log(f'{name} off: the headset does not track the controller')
        if tracker.on and target is not None:
            if time.monotonic_ns() - self._hand_logged_ns.get(arm, -math.inf) >= self.HAND_LOG_SEC * 1e9:
                self._log_hand(arm, 'held', hand, target)
            trigger = 0.0 if buttons is None else float(buttons.values[Button.TRIGGER])
            # Each change of control starts the grip again.
            if engaged or arm not in self._grips:
                start = robot.grip if self._takeover or arm not in self._grips else self._grips[arm].command
                if engaged and self._touch_trial and held is not None:
                    start = float(held[-1])
                self._grips[arm] = self._Grip(start, trigger, self._grip_catch)
            return target, self._grips[arm].update(trigger)
        return None

    def _apply(
        self,
        sample: _Sample | None,
        events: Sequence[tuple[str, Event]],
        robot: Mapping[str | None, _ArmState],
        asked: WaitingHelp | None,
    ) -> tuple[dict[str, Any], dict[str | None, geom.Transform3D]]:
        """The frame element of ``sample`` and ``events``, and the target of each arm that its controller drives.
        Control of each arm starts from its pose and grip in ``robot``, so the robot does not jump. An answer in
        ``events`` counts only while ``asked`` still waits. Hold the lock."""
        end = self._answer(events, asked)
        if end is not None:
            return end, {}
        element = {} if self._press is None else self._press.to_commands()
        targets = {}
        for arm, state in robot.items():
            driven = self._drive_arm(arm, sample, events, state)
            if driven is not None:
                targets[arm], grip = driven
                element[keys.arm_channel(ACTION, arm)] = np.append(targets[arm].as_vector(QUAT), grip)
            elif arm in self._holds:
                # The selector needs an arm action to keep the model out. A hold mark alone is not an action.
                element[keys.arm_channel(ACTION, arm)] = self._holds[arm]
                element[HOLD] = True
        return element, targets

    def discard_trial(self) -> None:
        """Discard an incomplete session, even if it resumed a dropped trial."""
        with self._locked():  # Clear one trial and its stereo pair before the next session can start.
            if self._stereo_asked is not None:
                self._stereo.pop(self._stereo_asked, None)
            self._clear_trial('session setup failed')

    def end_session(self) -> None:
        """End the session of the trial. An ordinary trial that answered one frame stays for a client that reconnects.
        A takeover always needs a new Ready. A heads-up stays."""
        # TODO: `Session.close` does not tell how the session ended, so a clean end after one frame also keeps the
        #  trial. A new session within `RESUME_LIMIT_SEC` then resumes it and skips Ready, so in UMI mode the robot
        #  follows the hand at once. We think this is improbable. Fix it when it occurs, or when we think that it is
        #  more probable.
        with self._locked():
            if self._phase is Phase.HEADS_UP:
                return
            if (
                self._phase is Phase.RUNNING
                and self._frames == 1
                and not (self._takeover or self._leader_takeover or self._touch_trial)
            ):
                self._resumable_until = time.monotonic() + self.RESUME_LIMIT_SEC
                self._log(f'The session ended. A new session can resume the trial for {self.RESUME_LIMIT_SEC} s')
                return
            self._clear_trial('the session ended')


class TeleopSession(Session):
    """One trial of the teleop service: each inference call is one frame."""

    def __init__(
        self,
        service: TeleopService,
        settings: SessionParams,
        client_stack: dict[str, Any],
        on_close: Callable[[], None],
    ):
        # Each H.264 frame must reach the decoder in the order the client encoded it.
        license = service.intervention_license
        metadata: dict[str, Any] = {}
        touch = service.state().touch_trial is not None
        if settings.takeover or touch:
            metadata[LIVE_FRAME_TIMEOUT_S] = service.silence_limit
        if settings.takeover and license is not None:
            metadata[policy_keys.LICENSE] = license
        super().__init__(client_stack, max_in_flight=1, metadata=metadata)
        self._service = service
        self._cameras = settings.cameras
        self._deliveries = {name: keys.camera_delivery(name) for name in self._cameras} if touch else {}
        self._on_close = on_close
        # The decoder of each camera stream, for a client that sends H.264
        self._decoders = {} if settings.video_bitrate is None else {name: AnnexBDecoder() for name in settings.cameras}

    def infer(self, observation: Any) -> list[dict[str, Any]]:
        if self._decoders:
            images = {name: decoder.decode(observation[name]) for name, decoder in self._decoders.items()}
        else:
            images = {name: observation[name] for name in self._cameras}
        # Decode every H.264 unit in order, including those that carry a repeated image.
        deliveries = None
        if self._deliveries:
            deliveries = {name: observation[key] for name, key in self._deliveries.items()}
        self._service.take_images(images, deliveries)
        return [self._service.next_frame(observation)]

    def close(self) -> None:
        self._service.end_session()
        self._on_close()


# The suffix in the robot state and the size of each field of an arm that a rule of the contact buzz can need
CONTACT_FIELDS = {STATUS: (keys.STATUS_SUFFIX, 1), EE_WRENCH: (keys.EE_WRENCH_SUFFIX, 6)}


class TeleopModel(Model):
    """The teleop service as a model server serves it. It prepares one session at a time.

    ``ModelServer`` calls it on one worker thread only.
    """

    FRAME_FPS = 100.0

    def __init__(self, service: TeleopService):
        super().__init__(
            parameters=SessionParams().to_json(),
            metadata={
                policy_keys.TYPE: 'teleop',
                'ready_limit_sec': service.ready_limit,
                'silence_limit_sec': service.silence_limit,
            },
        )
        self._service = service
        self._open = False

    @staticmethod
    def _leader_stack(
        settings: SessionParams,
        joint_counts: Mapping[str | None, int],
        images: EncodeImages | EncodeVideo,
        fps: float,
        control_mode: ControlModeType | None,
    ) -> dict[str, Any]:
        """The client stack of a session that leader arms drive, with the ``joint_counts`` of the arms, the
        ``control_mode`` of their commands, and the ``images`` codec that sends the images at ``fps``."""
        state = {}
        for arm in settings.arms.value:
            arm_state = keys.arm_channel(keys.ROBOT_STATE, arm)
            state[keys.arm_channel(JOINTS, arm)] = {f'{arm_state}{keys.JOINTS_SUFFIX}': joint_counts[arm]}
            # SwitchHold supplies the last grip command in a takeover, as for a controller.
            grip = keys.arm_channel(CONTROL_GRIP if settings.takeover else keys.GRIP, arm)
            state[keys.arm_channel(GRIP, arm)] = {grip: 1}
            state[keys.arm_channel(STATUS, arm)] = {f'{arm_state}{keys.STATUS_SUFFIX}': 1}
        observation = StateObservationCodec(state, task_field=TASK) & (
            image_observation({name: (name, VIEW_SIZE) for name in settings.cameras}, resample=Resample.LINEAR)
        )
        action = reduce(
            and_,
            (AbsoluteJointsAction(num_joints=joint_counts[arm], channel_suffix=arm) for arm in settings.arms.value),
        )
        codec = (observation & action & EndCommand() & HelpFields()) | images
        if control_mode is not None:
            codec = SetControlMode(control_mode) | codec
        return Sequential(EndOnField(), HoldLatestCommands(fps, synchronous=settings.takeover), codec).to_spec()

    @classmethod
    def client_stack(
        cls,
        settings: SessionParams,
        contact_fields: Collection[str] = (),
        leader_joints: Mapping[str | None, int] | None = None,
        control_mode: ControlModeType | None = None,
        *,
        touch: bool = False,
    ) -> dict[str, Any]:
        """The client stack of a session: one frame for each call, the state of the arms at ``GRIPPER_SITE`` and the
        images of the robot, the targets as commands, and the end of the trial. The state of each arm also has the
        ``contact_fields`` (`CONTACT_FIELDS`). With ``leader_joints``, the joint count of each arm, the state of each
        arm is its joints, its grip and its status, and the targets are joint targets. Each arm command carries the
        ``control_mode``."""
        # TODO: A sim run that does not charge inference time holds its clock during each call, so a person cannot
        #  control it. Refuse such a run.
        if settings.video_bitrate is None:
            images = EncodeImages(quality=settings.jpeg_quality, encoder=JpegEncoder.OPENCV)
            fps = cls.FRAME_FPS
        else:
            images = EncodeVideo([[name] for name in settings.cameras], settings.video_bitrate, settings.video_fps)
            fps = settings.video_fps
        if leader_joints is not None:
            return cls._leader_stack(settings, leader_joints, images, fps, control_mode)
        state, poses = {}, []
        for arm in settings.arms.value:
            arm_state = keys.arm_channel(keys.ROBOT_STATE, arm)
            pose = f'{arm_state}{keys.EE_POSE_SUFFIX}'
            command = keys.arm_channel(keys.ROBOT_COMMAND, arm)
            state[keys.arm_channel(EE_POSE, arm)] = {pose: 7}
            # SwitchHold supplies the last command or, before the first command, the measured grip.
            grip = keys.arm_channel(CONTROL_GRIP if settings.takeover else keys.GRIP, arm)
            state[keys.arm_channel(GRIP, arm)] = {grip: 1}
            for field in contact_fields:
                suffix, size = CONTACT_FIELDS[field]
                state[keys.arm_channel(field, arm)] = {f'{arm_state}{suffix}': size}
            poses += [pose, f'{command}{keys.POSE_SUFFIX}', command]
        observation = StateObservationCodec(state, task_field=TASK) & (
            image_observation({name: (name, VIEW_SIZE) for name in settings.cameras}, resample=Resample.LINEAR)
        )
        if touch:
            deliveries = tuple(keys.camera_delivery(name) for name in settings.cameras)
            fields = SelectObservationFields({name: name for name in deliveries})
            observation &= Metadata(observations_entry(deliveries)) | fields
        action = reduce(and_, (AbsolutePositionAction(channel_suffix=arm) for arm in settings.arms.value))
        frame = ChangeEEFrame(EEFrame(site=GRIPPER_SITE), tuple(poses))
        codec = frame | (observation & action & EndCommand() & HelpFields()) | images
        if control_mode is not None:
            codec = SetControlMode(control_mode) | codec
        return Sequential(
            EndOnField(), HoldLatestCommands(fps, synchronous=settings.takeover or touch), codec
        ).to_spec()

    def prepare_session(self, params: dict[str, Any]) -> TeleopSession:
        if self._open:
            raise RuntimeError('the teleop service serves one session at a time')
        settings = SessionParams.from_json(**params)
        leaders = self._service.leaders if self._service.session_input(settings).uses_leaders else {}
        if leaders and set(settings.arms.value) - leaders.keys():
            driven = tuple(leaders)
            raise ValueError(f'the session asks for the arms {settings.arms.value}, and leader arms drive {driven}')
        if not settings.cameras:
            settings = replace(settings, cameras=self._service.station_cameras)
        with ExitStack() as failed:
            self._open = True
            failed.callback(self._release)
            warm_up = self.session_purpose == wire.WARM_UP_PURPOSE
            if (link := self._service.leader_link) is not None:
                if not leaders:
                    link.release()
                elif warm_up:
                    link.start_opening()
                else:
                    link.open()
            if not warm_up:
                self._service.ask_for_stereo(settings.stereo_camera)
                self._service.wait_for_stereo(settings, self.preparation_cancelled)
            # The stereo wait has not yet claimed a dropped trial.
            failed.callback(self._service.discard_trial)
            if warm_up:
                self._service.start_heads_up(settings)
            elif self._service.resume_dropped_trial(settings) is ResumeOutcome.NO_DROPPED_TRIAL:
                self._service.wait_for_ready(settings, self.preparation_cancelled)
            session = self._session(settings)
            failed.pop_all()
            return session

    def _session(self, settings: SessionParams) -> TeleopSession:
        leaders = self._service.leaders if self._service.session_input(settings).uses_leaders else {}
        joint_counts = {arm: leader.joint_count for arm, leader in leaders.items()} if leaders else None
        stack = self.client_stack(
            settings,
            self._service.contact_fields,
            joint_counts,
            self._service.control_mode,
            touch=self._service.state().touch_trial is not None,
        )
        return TeleopSession(self._service, settings, stack, self._release)

    def _release(self) -> None:
        self._service.ask_for_stereo(None)
        if self._service.leader_link is not None:
            self._service.leader_link.release_later()
        self._open = False
