"""The command ``positronic teleop``: the teleop service, the WebXR page of the headset, and the window."""

import logging
import math
import os
import subprocess
import sys
import webbrowser
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import configuronic as cfn
from platform_client.policy_container import AUTH_TOKEN_ENV
from positronic_model_server.server_wire import ServedAddress, ServedHostPort

import pimm
import positronic.cfg.webxr
from positronic import geom
from positronic.drivers.roboarm.command import ControlModeType
from positronic.drivers.webrtc import VIEW_BUTTONS, VIEW_IMAGE
from positronic.drivers.webxr import CONTROL_RELEASES, Frontend, SessionMode, ViewerHold, WebXR
from positronic.offboard.server import socket_at
from positronic.utils import check_finite_positive

from .clutch import CONTROLLER_AXES
from .controls import Control
from .leader import LeaderArm
from .protocol import DEFAULT_PORT, WINDOW_PORT, default_socket_path
from .service import HEADSET_CONTROL_NAMES, WINDOW_CONTROL_NAMES, Event, Phase, StereoLayout, TeleopService, TrialState
from .window import Window, window_app

if TYPE_CHECKING:
    from positronic.drivers.pedal import Pedal

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PageState:
    """The state of the trial that the phone page and the headset page show. Its field names are the fields of the
    JSON object. ``cameras``, ``live``, ``shown`` and ``chosen`` are a ``CameraState``."""

    phase: Phase
    control: bool
    cameras: tuple[str, ...] = ()
    live: tuple[str, ...] = ()
    shown: str | None = None
    chosen: str | None = None
    # A sample that tracks a controller came within the silence limit of the service
    tracked: bool = False
    # Trial identifier for a single-arm takeover, and how long to hold B for Complete.
    takeover: int | None = None
    hold_sec: float | None = None
    valid_until: float | None = None
    # The layout of a side-by-side view, or None for a mono view
    stereo: StereoLayout | None = None
    touch_trial: str | None = None
    touch_grip: float | None = None
    shown_image_count: int = 0
    # In a headset takeover, control off can mean either a pause or a return to the model.
    paused: bool | None = None
    # The action of the next tap of B, including handback on a leader takeover.
    confirm_tap: Event | None = None
    leader_takeover: bool = False
    button_view: int = 0
    approval_number: int | None = None
    handing_back: bool = False
    # A station key can hold the clutch independently of the phone pedal.
    key_clutch_in: float | None = None
    waiting_for_robot: bool = False

    def to_json(self) -> dict[str, Any]:
        """The page state as JSON values."""
        state = {name: value.value if isinstance(value, Enum) else value for name, value in asdict(self).items()}
        if self.paused is None:
            del state['paused']
        if self.confirm_tap is None:
            del state['confirm_tap']
        if not self.leader_takeover:
            del state['leader_takeover']
        if self.key_clutch_in is None:
            del state['key_clutch_in']
        if not self.waiting_for_robot:
            del state['waiting_for_robot']
        if not self.handing_back:
            del state['handing_back']
        if self.approval_number is None:
            del state['approval_number']
        if self.phase not in (Phase.READY_WAIT, Phase.RUNNING):
            del state['button_view']
        return state


# The field of a page input that chooses the camera of the headset: a camera name, or null for the camera of the
# session.
HEADSET_CAMERA = 'headset_camera'
# The field of a page input that asks for the text of the view with no camera image, so that a page that shows black
# as clear shows only the text: true or false.
TEXT_ONLY = 'headset_text_only'
# The field of a page input that asks for the view of a running trial with no task: true or false.
TASK_HIDDEN = 'headset_task_hidden'


class _Bridge(pimm.ControlSystem):
    """Pass the controller samples of the headset or the pedal to the service, and the view of the service to the
    headset.

    The bridge sends the view on a new image of the shown camera or a change that the page asks for, and else once each
    `REFRESH_PERIODS` view periods. It sends at most one view each view period, so a new image that comes sooner waits
    for the next one, and the view then shows the newest image.
    """

    # How often the bridge logs the camera feeds that reach the service.
    FEED_LOG_SEC = 10.0
    # How often the bridge reads the headset and looks for a new image of the shown camera. It also wakes at each slot.
    POLL_SEC = 0.005
    # How many view periods the bridge waits with no new image or page change before it sends the view again.
    REFRESH_PERIODS = 2

    def __init__(self, service: TeleopService, view_fps: float = 30.0):
        check_finite_positive(view_fps, 'view_fps')
        self._service = service
        self._view_period_sec = 1 / view_fps
        self.controller_positions = pimm.ControlSystemReceiver(self)
        self.buttons = pimm.ControlSystemReceiver(self)
        # The controls of a pedal, as a `ControlSample`
        self.controls = pimm.ControlSystemReceiver(self)
        # What the headset page asks for, as a JSON object
        self.page_input = pimm.ControlSystemReceiver(self)
        self._text_only = False
        self._task_hidden = False
        self.view = pimm.ControlSystemEmitter(self)
        # The state of the trial, as the JSON values of a `PageState`.
        self.page_state = pimm.ControlSystemEmitter(self)
        # The count of the buzzes of each controller since the service started (`TeleopService.buzzes`)
        self.buzz = pimm.ControlSystemEmitter(self)
        # The `ViewerHold` of the trial, so that an open page does not take the control that another page lost
        self.viewer_hold = pimm.ControlSystemEmitter(self)

    def _log_feeds(self) -> None:
        feeds = self._service.camera_feeds()
        if feeds:
            parts = [f'{name} at {f.rate_hz:.1f} Hz, the last {f.age_sec:.2f} s ago' for name, f in feeds.items()]
            logger.info('Camera images: %s', '; '.join(parts))

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Sleep]:
        next_log = clock.now() + self.FEED_LOG_SEC
        last_view, sent_count, page_changed = -math.inf, None, False
        buzzes = None
        releases, viewer_hold = 0, None
        while not should_stop.value:
            if clock.now() >= next_log:
                next_log = clock.now() + self.FEED_LOG_SEC
                self._log_feeds()
            positions = pimm.read_updated(self.controller_positions)
            if positions is not None:
                buttons = self.buttons.read()
                self._service.take_sample(positions.data, {} if buttons is None else buttons.data)
                releases = positions.time.get(CONTROL_RELEASES, 0)
            controls = pimm.read_updated(self.controls)
            if controls is not None:
                self._service.take_controls(controls.data)
            page_input = pimm.read_updated(self.page_input)
            if page_input is not None and HEADSET_CAMERA in page_input.data:
                camera = page_input.data[HEADSET_CAMERA]
                if camera is not None and not isinstance(camera, str):
                    logger.warning('The headset page chose no camera: %r is not a camera name', camera)
                else:
                    try:
                        self._service.choose_camera(camera)
                    except ValueError as refused:
                        logger.warning('The headset page chose no camera: %s', refused)
            if page_input is not None and TEXT_ONLY in page_input.data:
                self._text_only = page_input.data[TEXT_ONLY] is True
            if page_input is not None and TASK_HIDDEN in page_input.data:
                self._task_hidden = page_input.data[TASK_HIDDEN] is True
            page_changed = page_changed or page_input is not None
            if (counts := self._service.buzzes()) != buzzes:
                buzzes = counts
                self.buzz.emit(counts)
            if (hold := ViewerHold(self._service.has_ready_trial, releases)) != viewer_hold:
                viewer_hold = hold
                self.viewer_hold.emit(hold)
            image_count = self._service.shown_image_count()
            now = clock.now()
            changed = image_count != sent_count or page_changed
            if now >= last_view + self._view_period_sec and (
                changed or now >= last_view + self.REFRESH_PERIODS * self._view_period_sec
            ):
                last_view, sent_count, page_changed = now, image_count, False
                self._send_view(image_count)
            next_slot = last_view + self._view_period_sec
            yield pimm.Sleep(min(self.POLL_SEC, next_slot - now) if next_slot > now else self.POLL_SEC)

    def _send_view(self, image_count: int) -> None:
        if self._service.frontend is Frontend.PHONE:
            view = self._service.phone_view()
            # Incomplete instructions allow only stop actions, as with a stalled video.
            self.view.emit(view.image, time=pimm.Time(**{VIEW_IMAGE: image_count if view.button_view else 0}))
        else:
            view = self._service.view(camera=not self._text_only, task=not self._task_hidden)
            # A later state poll may show different controls. Stamp the prompt that this frame shows.
            self.view.emit(view.image, time=pimm.Time(**{VIEW_IMAGE: image_count, VIEW_BUTTONS: view.button_view}))
        state, cameras = self._service.page_snapshot()
        page_state = PageState(
            state.phase,
            state.control,
            cameras.names,
            cameras.live,
            cameras.shown,
            cameras.chosen,
            state.tracked,
            state.takeover,
            self._service.hold_sec,
            state.valid_until,
            view.stereo,
            state.touch_trial,
            state.touch_grip,
            image_count,
            state.paused,
            state.confirm_tap,
            state.leader_takeover,
            0 if state.waiting_for_robot else state.button_view,
            state.approval_number,
            state.handing_back,
            state.key_clutch_in,
            waiting_for_robot=state.waiting_for_robot,
        )
        self.page_state.emit(page_state.to_json())


@dataclass(frozen=True)
class NoticeText:
    """The title and the message of a notice."""

    title: str
    message: str


class Notice(Protocol):
    """A notice to the teleoperator on the computer of the service."""

    def show(self, text: NoticeText) -> None: ...

    def hide(self) -> None: ...


class _PhaseNotice(pimm.ControlSystem):
    """Show the text of each phase in ``texts`` with ``notice`` while the trial that ``state`` gives is in that phase.
    Each new heads-up shows its text again. A trial of a remote teleoperator shows no text."""

    def __init__(self, notice: Notice, texts: Mapping[Phase, NoticeText], state: Callable[[], TrialState]):
        self._notice = notice
        self._texts = dict(texts)
        self._state = state

    def _switch(self, shown: NoticeText | None, text: NoticeText | None) -> None:
        """Hide the notice of ``shown``, and show ``text``. ``None`` is no notice."""
        if shown is not None:
            self._notice.hide()
        if text is not None:
            self._notice.show(text)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Sleep]:
        shown: NoticeText | None = None
        heads_ups = None
        try:
            while not should_stop.value:
                state = self._state()
                text = None if state.remote else self._texts.get(state.phase)
                if text != shown or state.heads_ups != heads_ups:
                    self._switch(shown, text)
                    shown, heads_ups = text, state.heads_ups
                yield pimm.Sleep(0.1)
        finally:
            self._switch(shown, None)


_MACOS_SOUND, _LINUX_SOUND = '/System/Library/Sounds/Glass.aiff', '/usr/share/sounds/freedesktop/stereo/complete.oga'


class DesktopNotice:
    """A dialog with ``sound`` on the screen of this computer: ``osascript`` and ``afplay`` on macOS, else ``zenity`` on
    ``DISPLAY`` and ``paplay``."""

    def __init__(self, sound: str = _MACOS_SOUND if sys.platform == 'darwin' else _LINUX_SOUND):
        self._sound = Path(sound)
        self._dialog: subprocess.Popen | None = None

    @staticmethod
    def _applescript_string(text: str) -> str:
        return '"' + text.replace('\\', '\\\\').replace('"', '\\"') + '"'

    @staticmethod
    def _start(command: Sequence[str], env: Mapping[str, str] | None = None) -> subprocess.Popen | None:
        try:
            return subprocess.Popen(command, env=env)
        except OSError as error:
            # The notice only helps the teleoperator, so the service goes on without it.
            logger.error('Cannot show the notice with %s: %s', command[0], error)
            return None

    def show(self, text: NoticeText) -> None:
        if sys.platform == 'darwin':
            self._start(['afplay', str(self._sound)])
            title, message = self._applescript_string(text.title), self._applescript_string(text.message)
            self._dialog = self._start(['osascript', '-e', f'display alert {title} message {message}'])
        else:
            dialog = ['zenity', '--info', '--no-markup', '--width=700']
            dialog += [f'--title={text.title}', f'--text={text.message}']
            # GTK waits some seconds for the session bus and the accessibility bus of the screen. A user other than the
            # user at the screen cannot reach them, and the dialog needs neither.
            self._dialog = self._start(
                dialog, {**os.environ, 'DBUS_SESSION_BUS_ADDRESS': 'disabled:', 'NO_AT_BRIDGE': '1'}
            )
            self._start(['paplay', str(self._sound)])

    def hide(self) -> None:
        if self._dialog is not None:
            self._dialog.terminate()
            self._dialog = None


desktop_notice = cfn.Config(DesktopNotice)


# The teleop service on a host and a port, for a run on another machine.
network = cfn.Config(ServedHostPort, host='0.0.0.0', port=DEFAULT_PORT)


@dataclass(frozen=True)
class OperatorControls:
    """The controls of the operator: the name of each control in the view, and whether the keys of the window give
    them. With ``leader_names``, the service also takes the leaders, and these are the names of their controls."""

    names: Mapping[Control, str]
    window_keys: bool = False
    leader_names: Mapping[Control, str] | None = None


def operator_controls(
    webxr: WebXR | None,
    pedal: 'Pedal | None',
    leaders: Mapping[str | None, LeaderArm] | None,
    input_per_session: bool = False,
) -> OperatorControls:
    """The controls of the operator: the buttons of the headset, the pedals of a pedal, or with leader arms and neither,
    the keys of the window. With ``input_per_session``, the buttons of the headset and, for the leaders, the pedals or
    the keys. Raise ``ValueError`` for inputs that cannot drive a trial."""
    if input_per_session:
        if webxr is None or not leaders:
            raise ValueError('an input for each session needs a headset and leader arms')
        headset = operator_controls(webxr, None, None)
        leader = operator_controls(None, pedal, leaders)
        return OperatorControls(headset.names, leader.window_keys, leader.names)
    if webxr is not None:
        if pedal is not None:
            raise ValueError('the teleop service takes its controls from one of a headset and a pedal')
        if webxr.session_mode is SessionMode.VR:
            # Both a PlayStation VR2 and a Quest can request immersive VR.
            return OperatorControls({**HEADSET_CONTROL_NAMES, Control.CLUTCH: 'A/Cross', Control.CONFIRM: 'B/Circle'})
        return OperatorControls(HEADSET_CONTROL_NAMES)
    if not leaders:
        raise ValueError('with no headset, the teleop service needs leader arms, as a pedal or the window has no pose')
    if pedal is None:
        return OperatorControls(WINDOW_CONTROL_NAMES, window_keys=True)
    names = pedal.positions()
    if Control.CLUTCH not in names or Control.CONFIRM not in names:
        raise ValueError('the teleop service needs a pedal for confirm (Ready) and a pedal for the clutch')
    return OperatorControls(names)


@cfn.config(
    webxr=positronic.cfg.webxr.oculus,
    served_address=socket_at.override(uds=str(default_socket_path())),
    ready_limit=120.0,
    window_port=WINDOW_PORT,
    notice=desktop_notice,
)
def serve(
    webxr: WebXR | None,
    served_address: ServedAddress,
    ready_limit: float,
    window_port: int,
    notice: Notice | None,
    silence_limit: float = 0.5,
    hold_sec: float = 1.0,
    hold_threshold: float = 0.6,
    open_window: bool = True,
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
    stereo_pitch_deg: float = 0.0,
    pedal: 'Pedal | None' = None,
    leaders: Mapping[str | None, LeaderArm] | None = None,
    control_mode: ControlModeType | None = None,
    tool_rotation: bool = False,
    input_per_session: bool = False,
):
    """Run the teleop service until Ctrl-C. Open the WebXR page in the headset, and the window on the station screen.

    ``served_address`` is the Unix socket of this user by default.
    ``--served_address=@positronic.teleop.command.network`` serves on a host and a port. It checks the bearer token in
    ``AUTH_TOKEN_ENV``, and serves open when that is unset. A run sets the parameters of its session (``SessionParams``)
    in the query of its address.
    ``notice`` shows on this computer while a trial waits for Ready, and in the heads-up of a run that has a teleop
    episode, unless the session is ``remote``. ``--notice=None`` turns it off. The heads-up shows for
    ``heads_up_limit`` seconds at most.
    ``cameras`` names the cameras of the station, such as ``'["image.exterior", "image.wrist"]'``. A run whose address
    names no cameras sends these, and the headset page offers them.
    ``controller_axes`` turns the axes of the moves of the teleoperator by the heading of the controller, so the way the
    teleoperator faces does not count; it puts the axes of the controller in the frame of the headset.
    ``--controller_axes=None`` counts the moves in the axes of the headset.
    When control of an arm comes on, its grip command stays at the held grip until the trigger is within ``grip_catch``
    of it or passes it.
    ``POSITRONIC_INTERVENTION_LICENSE`` in the environment states the terms for takeovers only.
    ``contact_force`` in newtons and ``contact_lag`` in metres buzz the controller of an arm under control at the start
    of a contact (`ContactSense`). Each one turns on its rule, and None turns it off. By the force rule, a contact
    starts on a change of the force on the gripper by more than ``contact_force`` within ``contact_window_sec`` seconds,
    which is still at least ``contact_force`` ``contact_hold_sec`` later. The force rule needs a robot whose driver
    estimates the wrench, such as the Franka. By the lag rule, a contact starts when the target stays ``contact_lag``
    metres or more below the arm for ``contact_lag_hold_sec``, and the arm moves toward it slower than
    ``contact_approach`` m/s, as a mean over ``contact_approach_sec``. A block keeps its start over
    ``contact_bridge_frames`` frames with no block. ``contact_lag_down`` is the cosine of the largest angle from
    straight down to the direction of the target. An arm buzzes again only after ``contact_gap_sec``, and not for
    ``contact_after_error_sec`` after an arm error: an ERROR status, or, with the force rule on, a wrench that reads the
    same for ``contact_frozen_sec``. With both None, no controller buzzes.
    ``stereo_pitch_deg`` is the pitch below the horizontal in degrees of the camera that a session names as its
    ``stereo_camera``. The run feeds the stereo pairs of that camera to the window (`StereoFeed`).
    ``webxr.stale_limit`` must not exceed ``silence_limit``: a message that comes later than the silence limit finds
    control off, so its presses must do nothing.
    ``--webxr=None --pedal=@positronic.cfg.hardware.pedal.triple`` takes the controls from a foot pedal in place of
    the headset. A pedal needs ``leaders``: a leader arm for each arm name (`TeleopService`).
    ``control_mode`` is the control mode of each arm command, for example
    ``--control_mode=@positronic.cfg.hardware.roboarm.DROID_IMPEDANCE`` on a Franka. With None, the arm runs its native
    law. An arm whose driver takes no control mode refuses a command with one.
    ``--webxr=None`` with ``leaders`` and no pedal takes the controls from the keys of the window (`operator_controls`).
    ``--tool_rotation=True`` turns on tool rotation for each session that does not set it (`TeleopService`).
    ``--input_per_session=True`` with the headset and ``leaders`` lets each session pick its input
    (`SessionParams.teleop_input`). A session that names none uses the headset. The leaders take the controls from the
    pedal, or with no pedal, from the keys of the window.
    """
    controls = operator_controls(webxr, pedal, leaders, input_per_session)
    control_names = controls.names
    if webxr is not None and webxr.stale_limit > silence_limit:
        raise ValueError(
            f'the stale_limit of the headset must not exceed silence_limit, got {webxr.stale_limit:g} s and '
            f'{silence_limit:g} s'
        )
    # TODO: Set the ready limit and the silence limit for a rig.
    # The socket is in a directory of this user only, so it takes no token. A token in the environment then does not
    # lock out `cfg.policy.teleop`, which sends none.
    auth_token = None
    if isinstance(served_address, ServedHostPort):
        auth_token = os.environ.get(AUTH_TOKEN_ENV)
        if auth_token is None:
            logger.warning(
                '%s is unset: each peer that reaches %s:%d can open a teleop session',
                AUTH_TOKEN_ENV,
                served_address.host,
                served_address.port,
            )
    service = TeleopService(
        served_address,
        ready_limit,
        silence_limit,
        hold_sec,
        hold_threshold,
        auth_token=auth_token,
        cameras=cameras,
        controller_axes=controller_axes,
        heads_up_limit=heads_up_limit,
        contact_force=contact_force,
        contact_window_sec=contact_window_sec,
        contact_hold_sec=contact_hold_sec,
        contact_gap_sec=contact_gap_sec,
        contact_after_error_sec=contact_after_error_sec,
        contact_frozen_sec=contact_frozen_sec,
        contact_lag=contact_lag,
        contact_lag_down=contact_lag_down,
        contact_approach=contact_approach,
        contact_lag_hold_sec=contact_lag_hold_sec,
        contact_approach_sec=contact_approach_sec,
        contact_bridge_frames=contact_bridge_frames,
        grip_catch=grip_catch,
        stereo_pitch_deg=stereo_pitch_deg,
        intervention_license=os.environ.get('POSITRONIC_INTERVENTION_LICENSE'),
        leaders=leaders,
        control_names=control_names,
        leader_control_names=controls.leader_names,
        control_mode=control_mode,
        tool_rotation=tool_rotation,
        frontend=Frontend.HEADSET if webxr is None else webxr.frontend,
    )
    bridge = _Bridge(service) if webxr is None else _Bridge(service, webxr.video_fps)
    ready_button = control_names[Control.CONFIRM] + ('' if webxr is None else ' on the Quest')
    if controls.leader_names is not None:
        ready_button += f' or {controls.leader_names[Control.CONFIRM]} at the leaders'
    ready_text = (
        f'A teleoperation trial waits for Ready. Within {ready_limit:g} s, press {ready_button}, '
        'or tap Ready on the phone page.'
    )
    texts = {
        Phase.HEADS_UP: NoticeText(
            'Teleoperation run', 'A run with a teleop episode is starting. The episode comes later.'
        ),
        Phase.READY_WAIT: NoticeText('Teleoperation trial', ready_text),
    }
    phase_notice = None if notice is None else _PhaseNotice(notice, texts, service.state)
    with service, Window(window_app(service, keys=controls.window_keys), window_port) as window, pimm.World() as world:
        if pedal is not None:
            world.connect(pedal.controls, bridge.controls)
        if webxr is not None:
            world.connect(webxr.controller_positions, bridge.controller_positions)
            world.connect(webxr.buttons, bridge.buttons)
            world.connect(webxr.page_input, bridge.page_input)
            world.connect(bridge.view, webxr.frame)
            world.connect(bridge.page_state, webxr.page_state)
            world.connect(bridge.buzz, webxr.buzz)
            world.connect(bridge.viewer_hold, webxr.viewer_hold)
        logger.info('The teleop service serves on %s. Its window is %s', service.served_address, window.url)
        if open_window:
            webbrowser.open(window.url)
        world.run([bridge, phase_notice], [webxr, pedal])
