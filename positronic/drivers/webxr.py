import asyncio
import contextlib
import errno
import grp
import json
import logging
import math
import os
import pwd
import secrets
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import quote

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import ValidationError

import pimm
from positronic import geom, utils
from positronic.drivers.webrtc import ICE_SERVERS, H264Settings, IceServer, VideoBitrate, VideoPeer

logger = logging.getLogger(__name__)

# The names of the controllers in the positions and the buttons that ``WebXR`` emits.
LEFT, RIGHT = 'left', 'right'

# The routes of the page state and of the controller stream.
STATE_PATH, CONTROLLER_PATH, INPUT_PATH = '/state', '/ws', '/input'
# The query field of the pairing key on ``CONTROLLER_PATH`` and ``INPUT_PATH``, and its field in the URL fragment of
# the page. ``CONTROLLER_PATH`` closes a client with no key or a wrong key with ``NOT_PAIRED_CODE``.
PAIRING_FIELD = 'key'
NOT_PAIRED_CODE = 1008
PHONE_BUSY_CODE = 4001

# The fields of a controller message of the page. The orientation is a wxyz quaternion. The timestamp is the time in
# milliseconds on the monotonic clock of the page at which the page sent the message.
_CONTROLLERS, _POSITION, _ORIENTATION, _BUTTONS = 'controllers', 'position', 'orientation', 'buttons'
_PRESSES, _TIMESTAMP, _TOUCH = 'presses', 'timestamp', 'touch'
# The view shown at the last down edge of each button of a pose controller.
_PRESS_VIEWS = 'press_views'
_HELD_MS = 'held_ms'
# The field of a controller message with the losses of tracking of each hand since the page loaded: the messages that
# do not track a hand that the message before tracked. A page that counts no losses sends no field.
LOSSES_FIELD = 'losses'
# The field of a controller message with the frames of the page since it loaded: the late frames, or null where the
# browser gives no frame rate, and the frames with no head pose, on which the page draws nothing.
FRAMES_FIELD, LATE_FRAMES, POSELESS_FRAMES = 'frames', 'late', 'poseless'
# The field of a message on ``/ws`` that carries a WebRTC setup message of the video, from the page or to it.
SIGNAL_FIELD = 'webrtc'
# The field of a message on ``/ws`` to the page that names the hands whose controllers buzz, as a list.
BUZZ_FIELD = 'buzz'
# The field of a message on ``/ws`` to the headset page that says whether the page is a viewer, whose controller
# messages do nothing, as true or false.
VIEWER_FIELD = 'viewer'
# The field of a reply on ``CONTROLLER_CHANNEL`` with the count of the buzzes of each hand. A reply can be lost, so
# each one has all the counts and the page buzzes a hand whose count grew.
BUZZ_COUNTS_FIELD = 'buzz_counts'
# The label of the data channel of the controller messages in the video connection of the headset page. The page opens
# it unordered and with no resends: the next message replaces a lost one.
CONTROLLER_CHANNEL = 'controllers'
# The button values of a controller in the xr-standard gamepad layout, up to B or Y at index 5
_CONTROLLER_BUTTONS = 6
# The server listens on all interfaces, so a headset or a phone on the network reaches it.
_HOST = '0.0.0.0'


@dataclass(frozen=True)
class Touch:
    """The trial and the live images at the sample and at each last answer press. A stalled view has no image."""

    trial: str
    image: int | None
    confirm_image: int | None = None
    cancel_image: int | None = None

    def __post_init__(self) -> None:
        for image in (self.image, self.confirm_image, self.cancel_image):
            if image is not None and (not isinstance(image, int) or isinstance(image, bool) or image < 0):
                raise ValueError(f'A touch image must be a nonnegative integer or null, got {image!r}')


@dataclass(frozen=True)
class ControllerButtons:
    """The value and the press count of each button of a controller, and its count of losses of tracking. ``holder`` is
    the number of the page in control that sent them: it grows each time that a page takes control."""

    values: tuple[float, ...]
    presses: tuple[int, ...]
    losses: int = 0
    touch: Touch | None = None
    holder: int = 0
    # None for a device with no display. A page sends one entry per button, null for an unknown view.
    press_views: tuple[int | None, ...] | None = None
    # The confirmed hold while down, or the upper bound on its duration after release, in milliseconds.
    held_ms: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.presses) != len(self.values):
            raise ValueError(
                f'a controller has a press count for each button value, got {len(self.presses)} counts and '
                f'{len(self.values)} values'
            )
        if not all(isinstance(count, int) and count >= 0 for count in self.presses):
            raise ValueError(f'a press count is an integer of at least 0, got {list(self.presses)}')
        if self.press_views is not None and (
            len(self.press_views) != len(self.values)
            or any(view is not None and (type(view) is not int or view < 0) for view in self.press_views)
        ):
            raise ValueError('a controller needs a nonnegative view number or null for each button')
        if self.held_ms is not None and (
            len(self.held_ms) != len(self.values) or any(type(ms) is not int or ms < 0 for ms in self.held_ms)
        ):
            raise ValueError('a controller needs a nonnegative duration in milliseconds for each button')
        if not isinstance(self.losses, int) or self.losses < 0:
            raise ValueError(f'a loss count is an integer of at least 0, got {self.losses!r}')


def parse_controller_message(
    data: Mapping[str, Any],
) -> tuple[dict[str, geom.Transform3D | None], dict[str, ControllerButtons | None]]:
    """The poses and the buttons of the controllers in a message of the page on ``/ws``, the inverse of
    ``controller_message``. A controller that the page does not track has ``None`` for both, and a tracked
    controller has at least ``_CONTROLLER_BUTTONS`` button values."""
    controller_positions: dict[str, geom.Transform3D | None] = {LEFT: None, RIGHT: None}
    buttons_dict: dict[str, ControllerButtons | None] = {LEFT: None, RIGHT: None}
    losses = data.get(LOSSES_FIELD, {})
    for side in [RIGHT, LEFT]:
        controller = data[_CONTROLLERS][side]
        # A hand that the headset tracks with no controller in it has fewer values than a controller, or none. The pose
        # and the buttons go out on two signals, so only here is the pose known to be of the hand.
        if controller is not None and len(controller[_BUTTONS]) >= _CONTROLLER_BUTTONS:
            translation = np.array(controller[_POSITION], dtype=np.float64)
            rotation = np.array(controller[_ORIENTATION], dtype=np.float64)
            controller_positions[side] = geom.Transform3D(translation, geom.Rotation.from_quat(rotation))
            values = tuple(float(value) for value in controller[_BUTTONS])
            touch = Touch(**controller[_TOUCH]) if _TOUCH in controller else None
            views = tuple(controller[_PRESS_VIEWS]) if _PRESS_VIEWS in controller else None
            buttons_dict[side] = ControllerButtons(
                values,
                tuple(controller[_PRESSES]),
                losses.get(side, 0),
                touch,
                press_views=views,
                held_ms=tuple(controller[_HELD_MS]) if _HELD_MS in controller else None,
            )

    return controller_positions, buttons_dict


def controller_message(
    positions: Mapping[str, geom.Transform3D], buttons: Mapping[str, ControllerButtons], sent_ms: float | None = None
) -> dict[str, Any]:
    """The message of the page on ``/ws`` for the controllers that ``positions`` and ``buttons`` name, sent at
    ``sent_ms`` on a monotonic clock in milliseconds, or now. The page does not track the others."""
    if positions.keys() != buttons.keys():
        raise ValueError(
            f'positions and buttons must name the same controllers, got {list(positions)}, {list(buttons)}'
        )
    if short := {side: len(state.values) for side, state in buttons.items() if len(state.values) < _CONTROLLER_BUTTONS}:
        raise ValueError(f'a controller has at least {_CONTROLLER_BUTTONS} button values, got {short}')
    tracked: dict[str, dict[str, Any]] = {
        side: {
            _POSITION: pose.translation.tolist(),
            _ORIENTATION: pose.rotation.as_quat.tolist(),
            _BUTTONS: list(buttons[side].values),
            _PRESSES: list(buttons[side].presses),
        }
        for side, pose in positions.items()
    }
    for side, state in buttons.items():
        if state.touch is not None:
            tracked[side][_TOUCH] = asdict(state.touch)
        if state.press_views is not None:
            tracked[side][_PRESS_VIEWS] = list(state.press_views)
        if state.held_ms is not None:
            tracked[side][_HELD_MS] = list(state.held_ms)
    sent = time.monotonic() * 1000 if sent_ms is None else sent_ms
    losses = {side: state.losses for side, state in buttons.items()}
    return {_CONTROLLERS: {side: tracked.get(side) for side in (LEFT, RIGHT)}, LOSSES_FIELD: losses, _TIMESTAMP: sent}


def _is_private_group(gid: int) -> bool:
    """Whether this user is the one member of the group ``gid``, as in a user private group."""
    try:
        user = pwd.getpwuid(os.geteuid()).pw_name
        members = set(grp.getgrgid(gid).gr_mem)
    except KeyError:
        return False
    members.update(entry.pw_name for entry in pwd.getpwall() if entry.pw_gid == gid)
    return members == {user}


def _has_access_acl(path: Path) -> bool:
    """Whether the entry at ``path`` has an access ACL."""
    # TODO: Read the ACL of an entry on macOS, where Python has no os.listxattr and an ACL does not show in the mode.
    if sys.platform != 'linux':
        return False
    try:
        return 'system.posix_acl_access' in os.listxattr(path, follow_symlinks=False)
    except OSError as error:
        if error.errno == errno.ENOTSUP:
            return False
        raise


def _problem(path: Path, status: os.stat_result) -> str | None:
    """Why a user other than this user and root can change the entry at ``path``, with ``status``, or None."""
    mode = stat.S_IMODE(status.st_mode)
    if status.st_uid not in (0, os.geteuid()):
        return 'belongs to another user'
    if stat.S_ISLNK(status.st_mode):
        # Nobody can change the target of a link, and the directory that holds it decides who can replace it.
        return None
    if stat.S_ISDIR(status.st_mode) and mode & stat.S_ISVTX:
        # In a sticky directory, as /tmp is, only the owner of an entry or of the directory can replace the entry.
        return None
    if mode & stat.S_IWOTH:
        return f'has mode {mode:#o}'
    # A user private group, as Debian and Ubuntu make, has one member, and umask 002 gives it write to new directories.
    if mode & stat.S_IWGRP and not _is_private_group(status.st_gid):
        return f'has mode {mode:#o}, and this user is not the one member of its group'
    # With an access ACL, the group bits of the mode are the ACL mask, and the ACL can give write to other users.
    if mode & stat.S_IWGRP and _has_access_acl(path):
        return f'has mode {mode:#o} and an access ACL'
    return None


# The most links that the walk of one path follows, as for an open on Linux.
_MAX_LINKS = 40


def _entries(path: Path) -> Iterator[tuple[Path, os.stat_result, bool]]:
    """Each directory, link and file that the open of ``path`` reads, with its own status, and whether it is the file
    that the open gives."""
    real, rest, links = Path('/'), list(path.absolute().parts[1:]), 0
    yield real, os.lstat(real), not rest
    while rest:
        name = rest.pop(0)
        if name == '..':
            real = real.parent
            continue
        entry = real / name
        status = os.lstat(entry)
        if not stat.S_ISLNK(status.st_mode):
            yield entry, status, not rest
            real = entry
            continue
        yield entry, status, False
        links += 1
        if links > _MAX_LINKS:
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))
        target = Path(os.readlink(entry))
        if target.is_absolute():
            real, rest = Path('/'), [*target.parts[1:], *rest]
        else:
            rest = [*target.parts, *rest]


def _trusted_real_path(path: Path, instead: str, *, secret: bool) -> Path:
    """The real path of ``path`` when no user but this user and root can change or replace it, and when not all users
    can read a ``secret``."""
    for entry, status, opened in _entries(path):
        if (problem := _problem(entry, status)) is not None:
            access = 'change' if opened else 'replace'
            raise PermissionError(f'{entry} {problem}, so other users can {access} {path}. {instead}')
        if secret and opened and status.st_mode & stat.S_IROTH:
            mode = stat.S_IMODE(status.st_mode)
            raise PermissionError(f'{entry} has mode {mode:#o}, so all users can read it. Run chmod o-r {entry}')
    return path.resolve(strict=True)


@dataclass(frozen=True)
class _TLSFiles:
    keyfile: Path
    certfile: Path


@contextlib.contextmanager
def _open_own_file(path: Path, instead: str, *, secret: bool) -> Iterator[TextIO]:
    """A regular file of this user that other users cannot change, nor read when it is ``secret``."""
    # The temporary directory is shared, so another user can put a link, a FIFO or a file of their own at ``path``.
    # With no O_NONBLOCK, the open of a FIFO waits for a writer.
    of_another_user = f'{path} belongs to another user. Use another port, or {instead}'
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise PermissionError(f'{path} is a link. Use another port, or {instead}') from None
        if error.errno == errno.EACCES and path.lstat().st_uid != os.getuid():
            raise PermissionError(of_another_user) from None
        raise
    with os.fdopen(fd) as file:
        status = os.fstat(file.fileno())
        mode = stat.S_IMODE(status.st_mode)
        if status.st_uid != os.getuid():
            raise PermissionError(of_another_user)
        if not stat.S_ISREG(status.st_mode):
            raise PermissionError(f'{path} is not a regular file. Remove it, use another port, or {instead}')
        if mode & 0o022 or (secret and mode & 0o044):
            access = 'change' if mode & 0o022 else 'read'
            raise PermissionError(
                f'{path} has mode {mode:#o}, and other users can {access} it. Remove it, use another port, or {instead}'
            )
        yield file


def _get_or_create_ssl_files(port: int, given: _TLSFiles | None) -> _TLSFiles:
    """The ``given`` TLS files, else ``key.pem`` and ``cert.pem`` in the working directory when both exist, else the
    automatic pair for ``port`` in the temporary directory."""
    if given is not None:
        instead = 'Give a key and a certificate that only this user and root can change or replace'
        checked = []
        for path, parameter, secret in ((given.keyfile, 'ssl_keyfile', True), (given.certfile, 'ssl_certfile', False)):
            try:
                checked.append(_trusted_real_path(path, instead, secret=secret))
            except FileNotFoundError:
                raise FileNotFoundError(f'There is no {parameter} at {path.absolute()}') from None
        return _TLSFiles(*checked)

    keyfile, certfile = Path('key.pem'), Path('cert.pem')
    # A link counts, so that the check, not the open of a link that the kernel refuses, gives the error.
    present = [path for path in (keyfile, certfile) if os.path.lexists(path)]
    if len(present) == 2:
        instead = 'Run in another directory, or give ssl_keyfile and ssl_certfile'
        return _TLSFiles(
            _trusted_real_path(keyfile, instead, secret=True), _trusted_real_path(certfile, instead, secret=False)
        )
    if present:
        (there,) = present
        missing = certfile if there == keyfile else keyfile
        raise FileNotFoundError(f'{Path.cwd()} has {there} and no {missing}. Add {missing}, or remove {there}')

    instead = 'Set TMPDIR to a directory that this user owns and that other users cannot change'
    tmp_dir = _trusted_real_path(Path(tempfile.gettempdir()), instead, secret=False)
    automatic = _TLSFiles(tmp_dir / f'webxr_key_{port}.pem', tmp_dir / f'webxr_cert_{port}.pem')
    candidates = ((automatic.keyfile, True), (automatic.certfile, False))
    found = [(path, secret) for path, secret in candidates if os.path.lexists(path)]
    for path, secret in found:
        with _open_own_file(path, 'set ssl_keyfile and ssl_certfile', secret=secret):
            pass
    if len(found) == 2:
        return automatic

    # OpenSSL needs private output paths. The staging directory must be on the same filesystem for os.replace.
    with tempfile.TemporaryDirectory(dir=tmp_dir) as made:
        key, cert = Path(made, 'key.pem'), Path(made, 'cert.pem')
        command = ['openssl', 'req', '-x509', '-nodes', '-days', '365', '-newkey', 'rsa:2048', '-subj', '/CN=localhost']
        try:
            subprocess.run([*command, '-keyout', key, '-out', cert], check=True, capture_output=True)
        except Exception:
            logger.warning('Failed to generate SSL certificates via openssl. Provide cert/key files or use HTTP.')
            raise
        os.chmod(key, 0o600)
        os.chmod(cert, 0o644)
        os.replace(key, automatic.keyfile)
        os.replace(cert, automatic.certfile)
    logger.info(f'Generated self-signed SSL certs in {tmp_dir}')
    return automatic


class Frontend(StrEnum):
    """The page that ``WebXR`` serves."""

    HEADSET = 'headset'
    PHONE = 'phone'


class SessionMode(StrEnum):
    """The WebXR session that the page requests."""

    AR = 'immersive-ar'
    VR = 'immersive-vr'


def _build_access_url(host: str, port: int, use_https: bool) -> str:
    scheme = 'https' if use_https else 'http'
    return f'{scheme}://{host}:{port}/'


# How fast the delay base of a connection on ``/ws`` may rise, in ms per ms of arrival time. It is far above the drift
# of a clock, so the base follows a page clock that runs slow.
_DELAY_BASE_RISE = 1e-3


class _Arrival(StrEnum):
    """Whether a message came with no more than the usual delay of its connection."""

    FRESH = 'fresh'
    STALE = 'stale'


class _ConnectionDelay:
    """The delay history of one connection on ``/ws``.

    The delay of a message is its arrival time less its timestamp, so it holds the offset of the two clocks too. The
    delay base is the least delay of the connection. It rises at ``_DELAY_BASE_RISE`` with the arrival time, and never
    above the delay of the newest fresh message. A message whose delay is more than ``stale_limit`` seconds above the
    delay base is stale, as in a backlog after a stall of the network. Only differences of delays count, so the clocks
    need not agree."""

    def __init__(self, stale_limit: float) -> None:
        self._stale_ms = stale_limit * 1000
        # Infinite until the first message, whose delay then becomes the delay base
        self._delay_base_ms = math.inf
        self._fresh_delay_ms = math.inf
        self._last_received_ms = 0.0

    def add(self, sent_ms: float, received_ms: float) -> _Arrival:
        """Add a message to the history."""
        delay_ms = received_ms - sent_ms
        risen_ms = self._delay_base_ms + _DELAY_BASE_RISE * (received_ms - self._last_received_ms)
        self._delay_base_ms = min(risen_ms, self._fresh_delay_ms, delay_ms)
        self._last_received_ms = received_ms
        if delay_ms - self._delay_base_ms > self._stale_ms:
            return _Arrival.STALE
        self._fresh_delay_ms = delay_ms
        return _Arrival.FRESH


class _HolderPresses:
    """The press counts of a page since it took control, from a base for each controller. The first message of a
    controller sets its base, so a press that the page counted before it does nothing. The counts of a stale message
    become the base, so the presses of a stall do nothing."""

    def __init__(self) -> None:
        self._base: dict[str, tuple[int, ...]] = {}

    def counted(
        self, buttons: Mapping[str, ControllerButtons | None], stale: bool
    ) -> dict[str, ControllerButtons | None]:
        """``buttons`` with the presses since the base of each controller."""
        return {
            side: None if state is None else self._since_base(side, state, stale) for side, state in buttons.items()
        }

    def _since_base(self, side: str, buttons: ControllerButtons, stale: bool) -> ControllerButtons:
        """A stale message, counts that go down, or a new number of counts set the base again."""
        base = self._base.setdefault(side, buttons.presses)
        if (
            stale
            or len(base) != len(buttons.presses)
            or any(now < then for now, then in zip(buttons.presses, base, strict=True))
        ):
            base = self._base[side] = buttons.presses
        return replace(buttons, presses=tuple(now - then for now, then in zip(buttons.presses, base, strict=True)))


# How often the controller stream of a connection logs how its messages came, in seconds.
_ARRIVALS_LOG_SEC = 5.0


class _MessagePath(StrEnum):
    """The path of a controller message from the page."""

    CHANNEL = 'channel'
    SOCKET = 'socket'


@dataclass(frozen=True)
class _PageFrames:
    """The frame counts of ``FRAMES_FIELD``."""

    late: int | None
    poseless: int


class _ControllerArrivals:
    """How the controller messages of one connection came since the last log: the count on each path, the gap between
    the applied messages on the clock of the service, and their interval on the clock of the page. A gap longer than
    its interval is a delay after the page sent the message. The counts of ``FRAMES_FIELD`` tell why an interval of the
    page is long."""

    def __init__(self, start_ms: float) -> None:
        self._start_ms = start_ms
        self._counts = dict.fromkeys(_MessagePath, 0)
        self._applied = 0
        self._gaps_ms: list[float] = []
        self._intervals_ms: list[float] = []
        # The arrival time and the page time of the last applied message
        self._last_applied: tuple[float, float] | None = None
        # The frame counts of the page at the last log, or at its first message, and at the last applied message
        self._logged_frames: _PageFrames | None = None
        self._frames: _PageFrames | None = None

    def applied(self, received_ms: float, sent_ms: float, frames: _PageFrames | None) -> None:
        if self._last_applied is not None:
            last_received_ms, last_sent_ms = self._last_applied
            self._gaps_ms.append(received_ms - last_received_ms)
            self._intervals_ms.append(sent_ms - last_sent_ms)
        self._last_applied = received_ms, sent_ms
        self._applied += 1
        self._frames = frames
        if self._logged_frames is None:
            self._logged_frames = frames

    def came(self, path: _MessagePath, received_ms: float) -> None:
        """Count a message on ``path``, and log the counts once ``_ARRIVALS_LOG_SEC`` passed since the last log."""
        self._counts[path] += 1
        seconds = (received_ms - self._start_ms) / 1000
        if seconds < _ARRIVALS_LOG_SEC:
            return
        logger.info(
            'Controller messages: %d in %.1f s, %d on the channel, %d on %s, %d applied; gap between applied %s; '
            'page interval %s; page frames: %s',
            sum(self._counts.values()),
            seconds,
            self._counts[_MessagePath.CHANNEL],
            self._counts[_MessagePath.SOCKET],
            CONTROLLER_PATH,
            self._applied,
            self._spread(self._gaps_ms),
            self._spread(self._intervals_ms),
            self._new_frames(),
        )
        self._logged_frames = self._frames
        self._start_ms = received_ms
        self._counts = dict.fromkeys(_MessagePath, 0)
        self._applied = 0
        self._gaps_ms, self._intervals_ms = [], []

    def _new_frames(self) -> str:
        now, logged = self._frames, self._logged_frames
        if now is None or logged is None:
            return 'unknown'
        late = 'unknown' if now.late is None or logged.late is None else now.late - logged.late
        return f'{late} late, {now.poseless - logged.poseless} with no head pose'

    @staticmethod
    def _spread(values_ms: list[float]) -> str:
        if not values_ms:
            return 'unknown'
        median, p95 = np.percentile(values_ms, [50, 95])
        return f'{median:.0f}/{p95:.0f}/{max(values_ms):.0f} ms (median/95th/max)'


# The count of the releases of control at a sample of ``WebXR.controller_positions``, in the time of the sample.
CONTROL_RELEASES = 'control.releases'


@dataclass(frozen=True)
class ViewerHold:
    """Whether each open page stays a viewer when the page in control goes. The sender decided it after it read a sample
    with ``releases`` as its ``CONTROL_RELEASES``."""

    held: bool
    releases: int


class _PageControl:
    """Which connection on ``/ws`` has control, so that only one page commands the arms of ``webxr``. A connection has
    control until ``release``, or until another one takes it after no message for ``silence_limit`` seconds on
    ``clock``. A page that connected after the last message of the holder takes its control at once, as the holder does
    when it connects again. When something sends ``webxr.viewer_hold``, each other page waits until the hold has the
    last release and is not held. A release is a loss of tracking of both controllers."""

    def __init__(self, webxr: 'WebXR', silence_limit: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._webxr = webxr
        self._silence_limit = silence_limit
        self.clock = clock
        self._holder: _ControllerStream | None = None
        self._holder_number = 0
        self.releases = 0
        # The time of the last message of the last holder
        self._heard_at = -math.inf

    def refuses(self, page: '_ControllerStream') -> bool:
        """Whether ``page`` has no control and cannot take it now."""
        if self._holder is page:
            return False
        if self._holder is not None and self.clock() - self._heard_at <= self._silence_limit:
            return True
        hold = self._webxr.viewer_hold.read()
        if hold is None or page.connected_at >= self._heard_at:
            return False
        return hold.data.held or hold.data.releases != self.releases

    def take(self, page: '_ControllerStream') -> int | None:
        """Give control to ``page``, or let it keep control. Return its number as the holder, or None when control
        refuses it."""
        if self.refuses(page):
            return None
        if self._holder is not page:
            if self._holder is not None:
                self.release(self._holder)
                # The last sample of the silent page can start a trial until the sender of the hold reads the release.
                if self.refuses(page):
                    return None
            self._holder = page
            self._holder_number += 1
            logger.info('Page %d took control', self._holder_number)
        self._heard_at = self.clock()
        return self._holder_number

    def release(self, page: '_ControllerStream') -> None:
        """End the control of ``page``, if it has control."""
        if self._holder is not page:
            return
        self._holder = None
        self.releases += 1
        logger.info('Page %d released control', self._holder_number)
        # A receiver may see the next holder before it reads the empty sample, so the loss counts too.
        for side in (LEFT, RIGHT):
            self._webxr.tracking_losses[side] += 1
        self.emit({LEFT: None, RIGHT: None}, {LEFT: None, RIGHT: None})

    def emit(
        self, controller_positions: dict[str, geom.Transform3D | None], buttons: dict[str, ControllerButtons | None]
    ) -> None:
        """Emit a sample of ``webxr`` with the count of the releases."""
        self._webxr.controller_positions.emit(controller_positions, time=pimm.Time(**{CONTROL_RELEASES: self.releases}))
        self._webxr.buttons.emit(buttons)


class _ControllerStream:
    """The controller messages of the page of one connection on ``/ws``, from the socket or from ``CONTROLLER_CHANNEL``
    of its video peer. While the page has ``control``, ``webxr`` emits the poses and the buttons of each message. The
    stream gives the buzz counts of ``webxr``. It logs how the messages came each ``_ARRIVALS_LOG_SEC`` on the clock of
    ``control``, in monotonic seconds."""

    def _buzz_counts(self) -> dict[str, int]:
        """The last count of the buzzes of each hand, or no hand before the first count."""
        message = self._webxr.buzz.read()
        return {} if message is None else dict(message.data)

    def __init__(self, webxr: 'WebXR', control: _PageControl) -> None:
        self._webxr = webxr
        self._control = control
        self.connected_at = control.clock()
        # The number of the page as the holder of ``control``, or None before it first has control
        self._holder: int | None = None
        # A buzz from before the connection does not reach the page
        self._buzzed = self._buzz_counts()
        # The page sends on the socket until the channel opens. The channel can reorder its messages, so a message of
        # the channel that is not newer than each message before it does nothing. The socket keeps the order of its
        # messages, so a message of the socket that is not newer than each message of the channel does nothing.
        self._newest_ms = -math.inf
        self._newest_channel_ms = -math.inf
        self._arrivals = _ControllerArrivals(self.connected_at * 1000)
        self._delay = _ConnectionDelay(webxr.stale_limit)
        self._closed = False
        self._count_from_next_message()

    def close(self) -> None:
        """Release control. A later message, such as one from a channel that is still open, does nothing."""
        self._closed = True
        self._control.release(self)

    def _count_from_next_message(self) -> None:
        """Make the counts of the next message the base, so that the presses and the losses before it do nothing."""
        self._presses = _HolderPresses()
        # The last loss count of each controller since the page took control
        self._losses: dict[str, int] = {}
        self._stale_touch = False

    def buzzed_hands(self) -> list[str]:
        """The hands whose buzz count grew since the last call."""
        counts = self._buzz_counts()
        hands = [hand for hand, count in counts.items() if count > self._buzzed.get(hand, count)]
        self._buzzed = counts
        return hands

    def take_from_socket(self, data: Mapping[str, Any]) -> None:
        received_ms = self._control.clock() * 1000
        if (sent_ms := float(data[_TIMESTAMP])) > self._newest_channel_ms:
            self._take(data, sent_ms, received_ms)
        self._arrivals.came(_MessagePath.SOCKET, received_ms)

    def _take(self, data: Mapping[str, Any], sent_ms: float, received_ms: float) -> None:
        self._newest_ms = max(self._newest_ms, sent_ms)
        controller_positions, buttons = parse_controller_message(data)
        if self._closed:
            return
        stale = self._delay.add(sent_ms, received_ms) is _Arrival.STALE
        holder = self._control.take(self)
        if holder is None:
            return
        if holder != self._holder:
            self._holder = holder
            self._count_from_next_message()
        buttons = self._presses.counted(buttons, stale)
        buttons = {
            side: None if state is None else replace(self._with_total_losses(side, state), holder=holder)
            for side, state in buttons.items()
        }
        right = buttons[RIGHT]
        stale_touch = stale and right is not None and right.touch is not None
        if stale_touch:
            # A fresh message can replace the release before the bridge reads it.
            if not self._stale_touch:
                self._webxr.tracking_losses[RIGHT] += 1
            controller_positions[RIGHT] = buttons[RIGHT] = None
        self._stale_touch = stale_touch
        for transform in controller_positions.values():
            if transform is not None:
                transform.translation *= self._webxr.sensitivity
        # A sample with no controller in it tells a reader that the controllers are not tracked
        self._control.emit(controller_positions, buttons)
        counts = data.get(FRAMES_FIELD)
        frames = None if counts is None else _PageFrames(counts[LATE_FRAMES], counts[POSELESS_FRAMES])
        self._arrivals.applied(received_ms, sent_ms, frames)

    def _with_total_losses(self, side: str, buttons: ControllerButtons) -> ControllerButtons:
        """``buttons`` with the losses of ``side`` across all connections. The first message of a
        controller since the page took control sets its base, so a loss from before it does nothing. A stale message
        keeps its losses."""
        last = self._losses.get(side, buttons.losses)
        self._losses[side] = buttons.losses
        self._webxr.tracking_losses[side] += max(buttons.losses - last, 0)
        return replace(buttons, losses=self._webxr.tracking_losses[side])

    def take_from_channel(self, message: str | bytes) -> str | None:
        """Take a message of ``CONTROLLER_CHANNEL``, and give the reply with the buzz counts, or None before the first
        count."""
        received_ms = self._control.clock() * 1000
        try:
            data = json.loads(message)
            if (sent_ms := float(data[_TIMESTAMP])) > self._newest_ms:
                self._newest_channel_ms = sent_ms
                self._take(data, sent_ms, received_ms)
        except (ValueError, KeyError, TypeError) as error:
            # The next message replaces a bad message, as it replaces a lost message
            logger.error('The WebXR server cannot use a controller message of the page: %s', error)
        self._arrivals.came(_MessagePath.CHANNEL, received_ms)
        # The channel can lose this reply, so the socket still gives each buzz that its last reply did not give
        counts = self._buzz_counts()
        return json.dumps({BUZZ_COUNTS_FIELD: counts}) if counts else None


class WebXR(pimm.ControlSystem):
    """WebXR server for a headset or a phone AR controller.

    Serves one frontend at a time, and one page at a time has control. The headset and touch pages get ``frame`` as a
    WebRTC video track. They send controller messages on ``CONTROLLER_CHANNEL`` of that connection while the channel is
    open, else on ``/ws``. Phone pose tracking sends its messages on ``/ws`` without video.

    Important for iPhone
    - For pose tracking, use a WebXR-capable browser. Touch controls need WebRTC and video frame callbacks.
    - For development, use HTTP (`use_https=False`). XR Browser on iOS blocks self-signed
      HTTPS and may not allow proceeding to an untrusted site, which also
      blocks the `wss://` WebSocket.
    - If HTTPS is required, provide a cert trusted by the device.

    Endpoints
    - `/`                -> selected frontend; it redirects a URL with a query to `/`
    - `/state`           -> the last `page_state` value as JSON
    - `/input`           -> POST a JSON object from the page, such as a choice of the teleoperator; ``page_input``
                            emits it. The query has the pairing key, and a POST with no key or a wrong key gets 403
    - `/ws`              -> the WebRTC setup messages of the video, and the JSON controller messages of a page with
                            no video. The query has the pairing key, and the server closes a client with no key or a
                            wrong key with ``NOT_PAIRED_CODE``. A message with a ``webrtc`` field carries a setup
                            message (``positronic.drivers.webrtc``), in both directions. The first one to a paired
                            client gives the ICE servers of the video. Each other message of the page is a controller
                            message. ``CONTROLLER_CHANNEL`` of the video connection of the socket also takes the
                            controller messages, and a message from it that is not newer than each message before it
                            does nothing.
                            Only the messages of the page in control emit samples. The first headset page that sends a
                            controller message takes control. It keeps control until its socket closes, or until
                            another page sends a controller message after ``holder_silence_limit`` with none from the
                            page in control. While ``viewer_hold`` is held, only a page that connected after the last
                            controller message of the page in control takes its control. Each other headset page is a
                            viewer: it gets the video, and a message with a ``viewer`` field tells it each change. A
                            phone takes control when it connects and keeps it until its socket closes. Until then, the
                            server closes each other phone with ``PHONE_BUSY_CODE``. The end of the control of a page
                            emits a sample that tracks no controller.
                            After a controller message, a message with a ``buzz`` field on the socket names the
                            controllers whose ``buzz`` count grew since the last controller message. It names a
                            controller once, also when its count grew by more than one. A reply on the channel has
                            the ``buzz`` counts of each hand
    - Shared assets: `/three.min.js`, `/webxr-button.js`, `/core.js`, `/session-mode.js`, `/webrtc-video.js`
    - Phone-only: `/touch.js`, `/touch.css`
    - Headset-only: `/video-player.js`, `/quest-trigger.js`, `/press-count.js`, `/haptics.js`,
      `/trial-cue.js`, `/service-link.js`

    Parameters
    - port: TCP port to bind. With 0, ``run`` binds a free port and sets ``port`` to it.
    - ssl_keyfile, ssl_certfile: the TLS key and certificate if `use_https=True`, both or neither. With neither, the
      server uses `key.pem` and `cert.pem` in the working directory when both exist, else its port's automatic pair in
      the temporary directory. It makes a new automatic pair if either automatic file is missing. It refuses a file, or
      a directory or a link on the way to it, that a user other than this user and root can change, and a key that
      all users can read.
    - frontend: the page to serve, a ``Frontend``.
    - session_mode: the WebXR session that the page requests, a ``SessionMode``.
    - use_https: enable HTTPS; set False for iPhone dev.
    - stale_limit: how many seconds later than the delay base of its connection a controller message may come and
      still count its presses. A later message presses nothing. A stale touch sample also loses tracking.
    - holder_silence_limit: how many seconds a headset page keeps control with no controller message while another page
      sends them. The socket of a headset that sleeps, or that lost its network, can stay open, and then only this
      limit lets its next connection take control. A phone has no such limit.
    - video_fps: the frame rate of the frames that ``frame`` receives.
    - pairing_key: the key that a client of `/ws` and `/input` sends. Each client that sends it is paired. With None,
      the server reads the key from a file in the temporary directory when it starts, and makes the file when it is
      missing. So each server on this host and port has the same key until the temporary directory is cleared, such as
      at a reboot. The banner prints the key in the fragment of the page URL. Over HTTP (`use_https=False`), the key
      goes in clear text in each request, so it keeps out only a client that cannot see the traffic.
    - ice_servers_file: a JSON file with the STUN and TURN servers of the video, as ``iceServers`` of an
      ``RTCConfiguration`` in the browser, or None for no servers. The server reads it when it starts, and sends the
      servers to each paired page. It refuses a file that all users can read, or that a user other than this user and
      root can change. The server uses only the first STUN URL and the first TURN URL, and a ``turns:`` URL only over
      TCP.
    - video_start_bitrate, video_min_bitrate, video_max_bitrate: the H264 video starts at the first bitrate, in bits per
      second. Then it follows the bandwidth estimate of the page, between the other two.
    - video_preset: the libx264 preset of the H264 video, such as ``veryfast``.
    - video_vbv_frames: the VBV buffer of the H264 video in frame times, which caps the size of each frame, or None for
      no cap.
    """

    def __init__(
        self,
        port: int,
        ssl_keyfile: str | None = None,
        ssl_certfile: str | None = None,
        frontend: Frontend = Frontend.HEADSET,
        session_mode: SessionMode = SessionMode.AR,
        use_https: bool = True,
        sensitivity: float = 1.0,
        stale_limit: float = 0.5,
        holder_silence_limit: float = 3.0,
        video_fps: int = 30,
        pairing_key: str | None = None,
        ice_servers_file: str | None = None,
        video_start_bitrate: int = VideoBitrate.start,
        video_min_bitrate: int = VideoBitrate.low,
        video_max_bitrate: int = VideoBitrate.high,
        video_preset: str = H264Settings.preset,
        video_vbv_frames: float | None = H264Settings.vbv_frames,
    ):
        utils.check_positive_int(video_fps, 'video_fps')
        utils.check_finite_positive(stale_limit, 'stale_limit')
        utils.check_finite_positive(holder_silence_limit, 'holder_silence_limit')
        if session_mode is SessionMode.VR and frontend is not Frontend.HEADSET:
            raise ValueError(f'session_mode VR needs the headset frontend, got {frontend!r}')
        if '' in (ssl_keyfile, ssl_certfile) or (ssl_keyfile is None) != (ssl_certfile is None):
            raise ValueError(
                f'Give ssl_keyfile and ssl_certfile as two paths, or neither, got {ssl_keyfile!r}, {ssl_certfile!r}'
            )
        self.port = port
        self.ssl_files = (
            None
            if ssl_keyfile is None or ssl_certfile is None
            else _TLSFiles(Path(ssl_keyfile).expanduser(), Path(ssl_certfile).expanduser())
        )
        self.frontend = frontend
        self.session_mode = session_mode
        self.use_https = use_https
        self.server_thread = None
        self.frame = pimm.ControlSystemReceiver(self)
        # A JSON object that the page polls at ``/state``, such as the state of a trial. It is empty while nothing
        # sends one.
        self.page_state = pimm.ControlSystemReceiver(self)
        # Each JSON object that the page posts to ``/input``.
        self.page_input = pimm.ControlSystemEmitter(self)
        # The count of the buzzes of each hand since the start, as a dict. ``/ws`` sends the hands whose count grew.
        self.buzz = pimm.ControlSystemReceiver(self)
        # A ``ViewerHold``. While nothing sends one, an open page can take the control that another page lost.
        self.viewer_hold = pimm.ControlSystemReceiver(self)
        # The poses of each controller. The time of each sample has ``CONTROL_RELEASES``.
        self.controller_positions = pimm.ControlSystemEmitter(self)
        # The buttons of each controller. Their loss count is the count of ``tracking_losses``.
        self.buttons = pimm.ControlSystemEmitter(self)
        # The total losses across connections, including each release of control and periods of stale touch input.
        self.tracking_losses = {LEFT: 0, RIGHT: 0}
        self.sensitivity = sensitivity
        self.stale_limit = stale_limit
        self.holder_silence_limit = holder_silence_limit
        self.video_fps = video_fps
        if pairing_key == '':
            raise ValueError('pairing_key must not be empty. Give a key, or None for the key file')
        self.pairing_key = pairing_key
        if ice_servers_file == '':
            raise ValueError('ice_servers_file must not be empty. Give a path, or None for no ICE servers')
        self.ice_servers_file = None if ice_servers_file is None else Path(ice_servers_file).expanduser()
        self.video_h264 = H264Settings(
            VideoBitrate(video_start_bitrate, video_min_bitrate, video_max_bitrate), video_preset, video_vbv_frames
        )

    def _next_frame(self, last_sent_time: pimm.Time | None) -> pimm.Message | None:
        """The frame the video track sends next. ``None`` while no new frame arrived or the camera is lost."""
        msg = self.frame.read()
        if msg is None or isinstance(msg.data, pimm.SignalError) or msg.time == last_sent_time:
            return None
        return msg

    # A page from an older service sends messages that a newer service refuses, so the browser must not run a
    # cached copy of the page or its scripts without a check.
    _NO_CACHE = {'Cache-Control': 'no-cache'}

    @staticmethod
    def _file_route(path):
        """A route handler that serves the file at ``path``."""

        async def serve():
            return FileResponse(path, headers=WebXR._NO_CACHE)

        return serve

    @staticmethod
    def _is_key(sent: str | None, key: str) -> bool:
        return sent is not None and secrets.compare_digest(sent.encode(), key.encode())

    def _add_page_routes(self, app: FastAPI, key: str) -> None:
        """The page and its scripts, from the package assets."""

        @app.get('/')
        async def root(request: Request):
            if request.url.query:
                return RedirectResponse('/')
            if self.frontend is Frontend.HEADSET:
                return FileResponse(utils.package_assets_path('assets/webxr/index.html'), headers=self._NO_CACHE)
            return FileResponse(utils.package_assets_path('assets/webxr_phone/index.html'), headers=self._NO_CACHE)

        @app.get(STATE_PATH)
        async def page_state():
            message = self.page_state.read()
            return JSONResponse({} if message is None else message.data)

        @app.post(INPUT_PATH)
        async def page_input(request: Request):
            if not self._is_key(request.query_params.get(PAIRING_FIELD), key):
                raise HTTPException(403, 'not paired: open the address that the WebXR server prints, with its key')
            try:
                body = await request.json()
            except ValueError:
                raise HTTPException(422, 'the input must be JSON') from None
            if not isinstance(body, dict):
                raise HTTPException(422, 'the input must be a JSON object')
            self.page_input.emit(body)
            return JSONResponse({})

        scripts = ['three.min.js', 'webxr-button.js', 'core.js', 'webrtc-video.js']
        if self.frontend is Frontend.HEADSET:
            scripts += [
                'video-player.js',
                'quest-trigger.js',
                'press-count.js',
                'haptics.js',
                'trial-cue.js',
                'service-link.js',
            ]
        else:
            for asset in ('touch.js', 'touch.css'):
                app.get(f'/{asset}')(self._file_route(utils.package_assets_path(f'assets/webxr_phone/{asset}')))
        for script in scripts:
            app.get(f'/{script}')(self._file_route(utils.package_assets_path(f'assets/webxr/{script}')))

        @app.get('/session-mode.js')
        async def session_mode():
            return Response(
                f'export const SESSION_MODE = {json.dumps(self.session_mode.value)};\n'
                f'export const CONTROLLER_BUTTONS = {_CONTROLLER_BUTTONS};\n',
                media_type='text/javascript',
                headers=self._NO_CACHE,
            )

    def _add_controller_route(
        self, app: FastAPI, should_stop: pimm.SignalReceiver, key: str, ice_servers: list[IceServer]
    ) -> None:
        """``/ws``: the controller stream from the page, and the setup messages of its video with ``ice_servers``. The
        video peer of a socket closes with the socket."""

        # A phone that sees another phone's Control must not lend it a pose, so a silent phone keeps control.
        is_phone = self.frontend is Frontend.PHONE
        control = _PageControl(self, math.inf if is_phone else self.holder_silence_limit)

        @app.websocket(CONTROLLER_PATH)
        async def websocket_endpoint(websocket: WebSocket):
            # The page gets `NOT_PAIRED_CODE` only from a close after the accept. A close before the accept gives it
            # 1006.
            await websocket.accept()
            if not self._is_key(websocket.query_params.get(PAIRING_FIELD), key):
                logger.warning('WebSocket connection refused: no pairing key or a wrong one')
                await websocket.close(code=NOT_PAIRED_CODE, reason='not paired')
                return
            controllers = _ControllerStream(self, control)
            if is_phone and control.take(controllers) is None:
                await websocket.close(code=PHONE_BUSY_CODE, reason='another phone is connected')
                return
            logger.info('WebSocket connection accepted')

            async def send_signal(message: dict[str, Any]) -> None:
                await websocket.send_json({SIGNAL_FIELD: message})

            peer = VideoPeer(
                self._next_frame,
                send_signal,
                ice_servers,
                {CONTROLLER_CHANNEL: controllers.take_from_channel},
                self.video_h264,
            )

            told_viewer = False
            try:
                while not should_stop.value:
                    try:
                        if (viewer := control.refuses(controllers)) != told_viewer:
                            await websocket.send_json({VIEWER_FIELD: viewer})
                            told_viewer = viewer
                        # Use asyncio.wait_for with timeout to avoid blocking indefinitely
                        data = await asyncio.wait_for(websocket.receive_json(), timeout=1)
                        if SIGNAL_FIELD in data:
                            peer.signal(data[SIGNAL_FIELD])
                            continue
                        controllers.take_from_socket(data)
                        if hands := controllers.buzzed_hands():
                            await websocket.send_json({BUZZ_FIELD: hands})
                    except TimeoutError:
                        # Timeout is normal, just continue to check should_stop
                        continue
                    except Exception as e:
                        logger.error(f'Error processing WebSocket message: {e}')
                        break
            except Exception as e:
                logger.error(f'WebSocket error: {e}')
            finally:
                # The channel can bring messages until the peer is closed.
                controllers.close()
                await peer.close()

    def _server(self, app: FastAPI) -> uvicorn.Server:
        files = None
        if self.use_https:
            files = _get_or_create_ssl_files(self.port, self.ssl_files)
            # uvicorn loads the pair in its server thread, and the error of the load does not name the files.
            try:
                ssl.create_default_context(ssl.Purpose.CLIENT_AUTH).load_cert_chain(files.certfile, files.keyfile)
            except OSError as error:
                error.add_note(f'The TLS key is {files.keyfile}, and the certificate is {files.certfile}')
                raise
        config = uvicorn.Config(
            app,
            host=_HOST,
            port=self.port,
            log_level='warning',
            access_log=False,
            ssl_keyfile=None if files is None else files.keyfile,
            ssl_certfile=None if files is None else files.certfile,
        )
        return uvicorn.Server(config)

    def _read_ice_servers(self) -> list[IceServer]:
        if self.ice_servers_file is None:
            return []
        instead = 'Give an ICE servers file that only this user and root can change'
        path = _trusted_real_path(self.ice_servers_file, instead, secret=True)
        try:
            return ICE_SERVERS.validate_json(path.read_bytes())
        except ValidationError as error:
            raise ValueError(f'{self.ice_servers_file} is not a JSON list of ICE servers: {error}') from None

    @staticmethod
    def _read_pairing_key(path: Path) -> str:
        with _open_own_file(path, 'give pairing_key', secret=True) as file:
            if not (key := file.read().strip()):
                raise ValueError(f'{path} is empty. Remove it, use another port, or give pairing_key')
            return key

    @staticmethod
    def _pairing_key_path(port: int) -> Path:
        return Path(tempfile.gettempdir(), f'webxr_pairing_key_{port}')

    @classmethod
    def _get_or_create_pairing_key(cls, port: int) -> str:
        """The pairing key in the key file of ``port``. Make the file with a new key when it is missing."""
        path = cls._pairing_key_path(port)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            return cls._read_pairing_key(path)
        # A person types the key on a headset keyboard, so its alphabet has no characters that look alike.
        alphabet, length = 'abcdefghjkmnpqrstuvwxyz23456789', 8
        key = ''.join(secrets.choice(alphabet) for _ in range(length))
        with os.fdopen(fd, 'w') as file:
            file.write(key)
        logger.info(f'Made the pairing key file {path}')
        return key

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Sleep]:
        listener = socket.create_server((_HOST, self.port))
        self.port = listener.getsockname()[1]
        try:
            key = self._get_or_create_pairing_key(self.port) if self.pairing_key is None else self.pairing_key
            ice_servers = self._read_ice_servers()
            app = FastAPI()
            self._add_page_routes(app, key)
            self._add_controller_route(app, should_stop, key, ice_servers)
            server = self._server(app)
        except BaseException:
            listener.close()
            raise
        self.server_thread = threading.Thread(target=server.run, args=([listener],), daemon=True)
        self.server_thread.start()

        primary_host = utils.resolve_host_ip()
        # A service log keeps what goes to a pipe, so only a terminal gets the key
        on_terminal = sys.stdout.isatty()
        shown_key = quote(key, safe='') if on_terminal else '<key>'
        url = _build_access_url(primary_host, self.port, self.use_https) + f'#{PAIRING_FIELD}={shown_key}'
        source = self._pairing_key_path(self.port) if self.pairing_key is None else 'pairing_key'
        banner = '=' * 80
        addresses = ', '.join(f'{name} {address}' for name, address in utils.interface_ipv4_addresses())
        lines = [
            banner,
            f' >>> WEBXR interface available at: {url} <<<',
            f'     The addresses of this machine: {addresses or "none"}. Use the one that the phone can reach.',
        ]
        if not on_terminal:
            lines.append(f'     This output is not a terminal, so the key is not shown. The key is in {source}.')
        # A pipe holds the output in a buffer until it is full, so the banner goes out at once
        print(*lines, banner, sep='\n', flush=True)

        while not should_stop.value:
            yield pimm.Sleep(0.1)
            if not self.server_thread.is_alive():
                raise RuntimeError('WebXR server thread died')

        server.should_exit = True
        self.server_thread.join()
