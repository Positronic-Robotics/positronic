"""The stereo pairs of one camera, from the run to the teleop service on the same host.

`StereoFeed` runs in the world of the run and sends each pair as one JPEG to ``STEREO_PATH`` of the service window,
with the `StereoMeta` of the camera in the query. `connect_stereo_feed` connects it to the driver of its camera, and
a recording does not hold the pairs.
"""

import logging
import math
from collections.abc import Iterator, Sequence
from typing import Any
from urllib.parse import urlencode

import cv2
import numpy as np
from positronic_model_server.serialization import DEFAULT_JPEG_QUALITY
from pydantic import BaseModel, ConfigDict, Field
from websockets.exceptions import WebSocketException
from websockets.sync.client import ClientConnection, connect

import pimm
from positronic.drivers.camera import CAMERA_MATRIX, StereoSource
from positronic.eval import Embodiment

from .protocol import WINDOW_PORT

logger = logging.getLogger(__name__)

# The websocket route of the window that takes the stereo pairs
STEREO_PATH = '/stereo'


class StereoMeta(BaseModel):
    """The camera of a stereo feed, and the horizontal field of view of one rectified eye in degrees."""

    model_config = ConfigDict(frozen=True)

    camera: str
    hfov_deg: float = Field(gt=0, lt=180)


def eye_hfov_deg(camera_matrix: Sequence[Sequence[float]], eye_width: int) -> float:
    """The horizontal field of view in degrees of an eye ``eye_width`` pixels wide with ``camera_matrix``."""
    return math.degrees(2 * math.atan(eye_width / 2 / camera_matrix[0][0]))


def encode_pair(pair: np.ndarray, eye_size: tuple[int, int], quality: int) -> bytes:
    """``pair``, an RGB image of two eyes side by side, as JPEG with each eye scaled to ``eye_size``."""
    eye_width = pair.shape[1] // 2
    eyes = [pair[:, :eye_width], pair[:, eye_width:]]
    if (eye_width, pair.shape[0]) != eye_size:
        eyes = [cv2.resize(eye, eye_size, interpolation=cv2.INTER_AREA) for eye in eyes]
    bgr = cv2.cvtColor(np.hstack(eyes), cv2.COLOR_RGB2BGR)
    encoded, jpeg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert encoded, 'OpenCV encodes an RGB image as JPEG'
    return jpeg.tobytes()


class StereoFeed(pimm.ControlSystem):
    """Send the stereo pairs of ``camera`` to the window of the teleop service on this host, at ``port``.

    ``stereo`` takes the pairs of the camera driver, and ``meta`` its ``stereo_meta`` (`StereoSource`); the feed sends
    nothing before the first meta. Each eye goes at ``eye_size`` as JPEG at ``jpeg_quality``. The feed connects again
    ``RETRY_SEC`` after the service drops it or is not there, and when the field of view of the camera changes.
    """

    RETRY_SEC = 1.0
    POLL_SEC = 0.005

    def __init__(
        self,
        camera: str,
        port: int = WINDOW_PORT,
        eye_size: tuple[int, int] = (1280, 720),
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ):
        self.camera = camera
        self.port = port
        self.eye_size = eye_size
        self.jpeg_quality = jpeg_quality
        self.stereo: pimm.ControlSystemReceiver[pimm.shared_memory.NumpySMAdapter] = pimm.ControlSystemReceiver(self)
        self.meta: pimm.ControlSystemReceiver[dict[str, Any]] = pimm.ControlSystemReceiver(self)

    def _url(self, meta: StereoMeta) -> str:
        return f'ws://127.0.0.1:{self.port}{STEREO_PATH}?{urlencode(meta.model_dump())}'

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Sleep]:
        camera_matrix: Sequence[Sequence[float]] | None = None
        connection: ClientConnection | None = None
        sent_meta: StereoMeta | None = None
        retry_at = -math.inf
        try:
            while not should_stop.value:
                if (meta := pimm.value_updated(self.meta)) is not None:
                    camera_matrix = meta[CAMERA_MATRIX]
                msg = pimm.read_updated(self.stereo)
                # The run fails its episode on a camera's `pimm.SignalError`, so the feed skips it.
                if msg is None or isinstance(msg.data, pimm.SignalError) or camera_matrix is None:
                    yield pimm.Sleep(self.POLL_SEC)
                    continue
                pair = msg.data.array
                meta = StereoMeta(camera=self.camera, hfov_deg=eye_hfov_deg(camera_matrix, pair.shape[1] // 2))
                if connection is not None and meta != sent_meta:
                    connection.close()
                    connection = None
                if connection is None and clock.now() >= retry_at:
                    connection, sent_meta = self._connect(meta), meta
                    retry_at = clock.now() + self.RETRY_SEC
                if connection is not None:
                    connection = self._send(connection, encode_pair(pair, self.eye_size, self.jpeg_quality))
                yield pimm.Sleep(self.POLL_SEC)
        finally:
            if connection is not None:
                connection.close()

    def _connect(self, meta: StereoMeta) -> ClientConnection | None:
        """A connection to the window, or None when the service is not there."""
        try:
            return connect(self._url(meta), open_timeout=self.RETRY_SEC)
        except (OSError, WebSocketException, TimeoutError) as failed:
            # The feed connects again after `RETRY_SEC`, so a service that starts later still gets the pairs.
            logger.error('The stereo feed of %s cannot reach the teleop service: %s', self.camera, failed)
            return None

    def _send(self, connection: ClientConnection, jpeg: bytes) -> ClientConnection | None:
        """``connection`` after it sends ``jpeg``, or None when the service dropped it."""
        try:
            connection.send(jpeg)
            return connection
        except (OSError, WebSocketException) as failed:
            # The feed connects again after `RETRY_SEC`, as it does when the service is not there.
            logger.error('The teleop service dropped the stereo feed of %s: %s', self.camera, failed)
            connection.close()
            return None


def connect_stereo_feed(world: pimm.World, embodiment: Embodiment, feed: StereoFeed) -> None:
    """Connect ``feed`` to the driver of its camera, an image observation of ``embodiment``. Raise where that driver is
    not a `StereoSource`."""
    observation = embodiment.observations.get(feed.camera)
    if observation is None:
        raise ValueError(
            f'The stereo camera {feed.camera!r} is not an observation of {embodiment.descriptor}: '
            f'{", ".join(sorted(embodiment.observations))}'
        )
    driver = observation.source.owner
    if not isinstance(driver, StereoSource):
        raise ValueError(f'The camera {feed.camera!r} sends no stereo pairs: its driver is {type(driver).__name__}')
    world.connect(driver.stereo, feed.stereo)
    world.connect(driver.stereo_meta, feed.meta)
