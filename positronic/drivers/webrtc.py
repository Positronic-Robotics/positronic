"""The WebRTC peer of a page: it sends a stream of frames to the page as one video track.

The page offers and the peer answers, over a channel that the caller owns (``VideoPeer.signal`` and ``send``). Before
that, the peer sends the ICE servers (``IceServers``), and the page makes each peer connection with them. On the data
channel ``TIMING_CHANNEL`` the page measures the age of each frame and reports it. The caller takes the messages of each
other data channel that it names.
"""

import asyncio
import fractions
import logging
import math
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import av
import numpy as np
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCDataChannel,
    RTCIceCandidate,
    RTCIceServer,
    RTCPeerConnection,
    RTCRtpCodecParameters,
    RTCRtpSender,
    RTCSessionDescription,
    rtcrtpsender,
)
from aiortc.codecs import get_encoder, h264, vpx
from aiortc.codecs.base import Encoder
from aiortc.exceptions import InvalidAccessError, InvalidStateError
from aiortc.mediastreams import VIDEO_TIME_BASE, MediaStreamError
from aiortc.sdp import candidate_from_sdp
from av.video.codeccontext import VideoCodecContext
from av.video.frame import PictureType
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter, ValidationError

import pimm
from positronic.utils import check_finite_positive

logger = logging.getLogger(__name__)

# The label of the data channel that the page opens for the timing of the frames.
TIMING_CHANNEL = 'timing'
# The source image number of a view. Several video frames can show the same source image.
VIEW_IMAGE = 'view.image'
# A button prompt can change while the video still shows the same camera image.
VIEW_BUTTONS = 'view.buttons'

# The largest video payload of an RTP packet. With the RTP and SRTP headers, the packet fits a UDP datagram that a path
# with the minimum MTU of IPv6 (1280 bytes), such as a VPN tunnel, carries whole. A relay can drop the fragments of a
# larger datagram, and the retransmission of a packet is larger than the packet.
_RTP_PAYLOAD_MAX = 1100
# HACK: aiortc has no option for the RTP packet size. Each of its packetizers reads this module constant.
h264.PACKET_MAX = vpx.PACKET_MAX = _RTP_PAYLOAD_MAX


@dataclass(frozen=True)
class VideoBitrate:
    """The bitrates of the H264 video, in bits per second: the bitrate at the start, and the lowest and the highest
    target that the bandwidth estimate of the page can set."""

    start: int = 2_000_000
    low: int = 1_000_000
    high: int = 3_000_000

    def __post_init__(self) -> None:
        if not 0 < self.low <= self.start <= self.high:
            raise ValueError(f'The video bitrates must be 0 < low <= start <= high, got {self}')


@dataclass(frozen=True)
class H264Settings:
    """The settings of the H264 encoder. ``preset`` is a libx264 preset: a faster one takes less CPU time for each
    frame, and gives less quality at a bitrate. ``vbv_frames`` is the VBV buffer in frame times, or ``None`` for no
    VBV. The VBV caps each frame, also a keyframe, at the size of its buffer at the codec bitrate."""

    bitrate: VideoBitrate = VideoBitrate()
    preset: str = 'medium'
    vbv_frames: float | None = None

    def __post_init__(self) -> None:
        if self.vbv_frames is not None:
            check_finite_positive(self.vbv_frames, 'vbv_frames')
        # libx264 owns the names of its presets, so a small codec opens here to refuse an unknown one at start.
        codec = av.CodecContext.create('libx264', 'w')
        assert isinstance(codec, VideoCodecContext)
        codec.width, codec.height, codec.pix_fmt = 16, 16, 'yuv420p'
        codec.time_base = fractions.Fraction(1, h264.MAX_FRAME_RATE)
        codec.options = {'preset': self.preset}
        try:
            codec.open()
        except ValueError as e:
            raise ValueError(f'libx264 has no preset {self.preset!r}') from e


# Each new codec of the H264 video starts with a keyframe, so the encoder starts a new codec only when the target
# bitrate moves by this part of the codec bitrate or more.
_H264_RESTART_CHANGE = 0.5


class SteadyH264Encoder(h264.H264Encoder):
    """aiortc's H264 encoder with the libx264 options of ``settings``. It starts a new codec only for a new frame size
    or a large change of the target bitrate, and logs each start."""

    def __init__(self, settings: H264Settings) -> None:
        super().__init__()
        self._settings = settings
        self._target_bitrate = settings.bitrate.start

    @property
    def target_bitrate(self) -> int:
        return self._target_bitrate

    @target_bitrate.setter
    def target_bitrate(self, bitrate: int) -> None:
        self._target_bitrate = max(self._settings.bitrate.low, min(bitrate, self._settings.bitrate.high))

    def _new_codec(self, frame: av.VideoFrame) -> VideoCodecContext:
        """A libx264 codec as aiortc makes it, with the preset and the VBV of the settings."""
        codec = av.CodecContext.create('libx264', 'w')
        assert isinstance(codec, VideoCodecContext)
        codec.width, codec.height = frame.width, frame.height
        codec.bit_rate = self._target_bitrate
        codec.pix_fmt = 'yuv420p'
        codec.framerate = fractions.Fraction(h264.MAX_FRAME_RATE, 1)
        codec.time_base = fractions.Fraction(1, h264.MAX_FRAME_RATE)
        options = {'level': '31', 'tune': 'zerolatency', 'preset': self._settings.preset}
        if self._settings.vbv_frames is not None:
            kbps = self._target_bitrate // 1000
            buffer_kbit = round(kbps * self._settings.vbv_frames / h264.MAX_FRAME_RATE)
            options['x264-params'] = f'vbv-maxrate={kbps}:vbv-bufsize={buffer_kbit}'
        codec.options = options
        codec.profile = 'Baseline'
        return codec

    def _codec_fits(self, codec: VideoCodecContext, frame: av.VideoFrame) -> bool:
        bitrate = codec.bit_rate
        if bitrate is None or (frame.width, frame.height) != (codec.width, codec.height):
            return False
        return abs(self._target_bitrate - bitrate) < _H264_RESTART_CHANGE * bitrate

    # HACK: aiortc's encoder starts a new codec when the target bitrate moves by more than 10%, and it has no option for
    # this limit or for the libx264 options. So this encoder makes its codec itself.
    def _encode_frame(self, frame: av.VideoFrame, force_keyframe: bool) -> Iterator[bytes]:
        codec = self.codec
        if codec is None or not self._codec_fits(codec, frame):
            codec = self.codec = self._new_codec(frame)
            logger.info('The video encoder starts with a keyframe at %d kbps', self._target_bitrate // 1000)
        frame.pict_type = PictureType.I if force_keyframe else PictureType.NONE
        data = b''.join(bytes(packet) for packet in codec.encode(frame))
        if data:
            yield from self._split_bitstream(data)


# HACK: aiortc's sender calls the encoder factory with the codec only. ``VideoPeer`` sets its H264 settings here before
# its sender starts, and the task of the sender takes a copy of this context.
_H264_SETTINGS: ContextVar[H264Settings] = ContextVar('h264_settings')


def _get_encoder(codec: RTCRtpCodecParameters) -> Encoder:
    if codec.mimeType.lower() != 'video/h264':
        return get_encoder(codec)
    settings = _H264_SETTINGS.get(None)
    if settings is None:
        raise RuntimeError('An H264 encoder of a sender needs the H264 settings of its VideoPeer, and none is set')
    return SteadyH264Encoder(settings)


# HACK: aiortc has no option for its encoder. Its sender calls the encoder factory by this module name.
rtcrtpsender.get_encoder = _get_encoder  # pyright: ignore[reportPrivateImportUsage]


class IceServer(BaseModel):
    """A STUN or TURN server, as an ``RTCIceServer`` of the browser. A TURN server has a ``username`` and a
    ``credential``."""

    # The credential is a secret, so an error does not show the input.
    model_config = ConfigDict(extra='forbid', hide_input_in_errors=True)

    # A browser takes one URL or a list of URLs.
    urls: Annotated[list[str], BeforeValidator(lambda urls: [urls] if isinstance(urls, str) else urls)]
    username: str | None = None
    credential: str | None = None


# A JSON list of ``IceServer``, as ``RTCConfiguration.iceServers`` of the browser.
ICE_SERVERS: TypeAdapter[list[IceServer]] = TypeAdapter(list[IceServer], config=ConfigDict(hide_input_in_errors=True))


class IceServers(BaseModel):
    """The ICE servers of the peer connections, which the peer sends to the page before all other setup messages."""

    type: Literal['ice_servers'] = 'ice_servers'
    ice_servers: list[IceServer] = Field(serialization_alias='iceServers')


class Offer(BaseModel):
    """The offer of the page. ``id`` counts the offers of the page, so that the page knows the answer to each."""

    type: Literal['offer'] = 'offer'
    id: int
    sdp: str


class Candidate(BaseModel):
    """An ICE candidate of the page for the connection of the offer ``id``. An empty ``candidate`` ends them."""

    model_config = ConfigDict(populate_by_name=True)

    type: Literal['candidate'] = 'candidate'
    id: int
    candidate: str
    sdp_mid: str | None = Field(None, alias='sdpMid')
    sdp_mline_index: int | None = Field(None, alias='sdpMLineIndex')


class Answer(BaseModel):
    """The answer of the peer to the offer ``id``, with all the ICE candidates of the peer."""

    type: Literal['answer'] = 'answer'
    id: int
    sdp: str


class Ping(BaseModel):
    """A ping of the page at ``ping`` ms on the clock of the page."""

    ping: float


class Pong(BaseModel):
    """The answer to the ping at ``pong``, sent at ``service_ms`` on the clock of the connection."""

    pong: float
    service_ms: float


class FrameSent(BaseModel):
    """One sent frame. The page matches its RTP timestamp to the video it shows. The time before encoding,
    ``frame``, counts ticks of the video clock from the connection start and gives the age of the frame."""

    frame: int
    rtp: int
    image: int | None = None
    button_view: int | None = None


class VideoReport(BaseModel):
    """What the page measured on the video track in ``seconds``: the number of frames that it showed, the age of each
    frame whose age it knows, and the gap of each stall. An age goes from the time the track gave the frame to the
    encoder to the time the page showed it. ``packets_lost``, ``nacks``, ``plis``, ``keyframes``, ``freezes`` and
    ``freeze_ms`` count from the connection start. ``rtt_ms`` and ``path`` are of the candidate pair that the transport
    selected, and ``path`` is the type of its local candidate, with the protocol to the TURN server for a relay.
    """

    seconds: float
    frames: int
    ages_ms: list[float]
    stalls_ms: list[float]
    packets_lost: int
    nacks: int
    plis: int
    keyframes: int
    freezes: int
    freeze_ms: float
    rtt_ms: float | None
    path: str | None
    codec: str | None

    def summary(self) -> str:
        if self.ages_ms:
            median, p95 = np.percentile(self.ages_ms, [50, 95])
            age = f'age {median:.0f}/{p95:.0f}/{max(self.ages_ms):.0f} ms (median/95th/max)'
        else:
            age = 'age unknown'
        stalls = f'{len(self.stalls_ms)} stalls ({sum(self.stalls_ms):.0f} ms)'
        rtt = 'RTT unknown' if self.rtt_ms is None else f'RTT {self.rtt_ms:.0f} ms'
        return (
            f'{self.frames} frames in {self.seconds:.1f} s, {age}, {stalls}; since the connect {self.packets_lost} '
            f'packets lost, {self.nacks} NACK, {self.plis} PLI, {self.keyframes} keyframes, {self.freezes} freezes '
            f'({self.freeze_ms:.0f} ms); {rtt}; path {self.path or "unknown"}; {self.codec or "codec unknown"}'
        )


class PageReport(BaseModel):
    """A ``VideoReport`` that the page sends on ``TIMING_CHANNEL``."""

    report: VideoReport


class _ConnectionClock:
    """The time from the start of one peer connection: in ms for the page, and in ticks of the RTP clock of video."""

    def __init__(self) -> None:
        self._start_ns = time.monotonic_ns()

    def ms(self) -> float:
        return (time.monotonic_ns() - self._start_ns) / 1e6

    def ticks(self) -> int:
        return (time.monotonic_ns() - self._start_ns) * VIDEO_TIME_BASE.denominator // 1_000_000_000


class FrameTrack(MediaStreamTrack):
    """The video track of the RGB frames that ``next_frame`` gives, each one time. ``next_frame`` takes the time of the
    last frame, and gives ``None`` until a newer frame comes.
    ``on_frame`` takes the previous frame's pts and source stamp when the sender asks for its next frame."""

    kind = 'video'
    # How often the track looks for a new frame.
    POLL_SEC = 0.002

    def __init__(
        self,
        next_frame: Callable[[pimm.Time | None], pimm.Message | None],
        clock: _ConnectionClock,
        on_frame: Callable[[int, pimm.Time], None],
    ):
        super().__init__()
        self._next_frame = next_frame
        self._clock = clock
        self._on_frame = on_frame
        self._previous: tuple[int, pimm.Time] | None = None

    async def recv(self) -> av.VideoFrame:
        # aiortc calls recv again only after it sent all packets of the previous frame or skipped that frame.
        if self._previous is not None:
            self._on_frame(*self._previous)
        last_time = None if self._previous is None else self._previous[1]
        while (message := self._next_frame(last_time)) is None:
            if self.readyState != 'live':
                raise MediaStreamError
            await asyncio.sleep(self.POLL_SEC)
        rgb = message.data
        # The encoder takes the frame as YUV 4:2:0, which needs an even width and height
        h, w = rgb.shape[:2]
        even = np.pad(rgb, ((0, h % 2), (0, w % 2), (0, 0)), mode='edge')
        frame = av.VideoFrame.from_ndarray(even, format='rgb24')
        frame.pts = self._clock.ticks()
        frame.time_base = VIDEO_TIME_BASE
        self._previous = frame.pts, message.time
        return frame


_PAGE_TIMING: TypeAdapter[Ping | PageReport] = TypeAdapter(Ping | PageReport)


class _Timing:
    """The service end of the ``TIMING_CHANNEL`` of one connection: it answers each ping, sends the time of each frame,
    and logs each report of the page."""

    def __init__(self, clock: _ConnectionClock) -> None:
        self._clock = clock
        self._channel: RTCDataChannel | None = None
        self._last_rtp: int | None = 0

    def attach(self, channel: RTCDataChannel) -> None:
        self._channel = channel
        channel.on('message', self._take)

    def _send(self, message: BaseModel) -> None:
        if self._channel is not None and self._channel.readyState == 'open':
            self._channel.send(message.model_dump_json())

    def frame_sent(self, sender: RTCRtpSender, pts: int, stamp: pimm.Time) -> None:
        # HACK: aiortc exposes no public mapping to the timestamp it puts on the wire. Its RTCP report uses
        # this last sent timestamp. If the encoder skipped a frame it has not changed. Never guess a match.
        rtp = getattr(sender, '_RTCRtpSender__rtp_timestamp', None)
        if not isinstance(rtp, int):
            if self._last_rtp is not None:
                logger.error('The video sender has no RTP timestamp. The page cannot match controls to video frames.')
                self._last_rtp = None
            return
        if rtp == self._last_rtp:
            return
        self._last_rtp = rtp
        self._send(FrameSent(frame=pts, rtp=rtp, image=stamp.get(VIEW_IMAGE), button_view=stamp.get(VIEW_BUTTONS)))

    def _take(self, data: str | bytes) -> None:
        try:
            message = _PAGE_TIMING.validate_json(data)
        except ValidationError as error:
            # The timing only measures the video, so the video goes on without it.
            logger.error('The video peer cannot use a timing message of the page: %s', error)
            return
        if isinstance(message, Ping):
            self._send(Pong(pong=message.ping, service_ms=self._clock.ms()))
        else:
            logger.info('Video over WebRTC: %s', message.report.summary())


_PAGE_SIGNAL: TypeAdapter[Offer | Candidate] = TypeAdapter(Annotated[Offer | Candidate, Field(discriminator='type')])

# The handler of the messages of one data channel: it takes a message of the page, and gives the reply or None.
ChannelHandler = Callable[[str | bytes], str | None]


class VideoPeer:
    """The WebRTC peer of one page. It answers each offer of the page with a new peer connection, which sends the frames
    of ``next_frame`` (as ``FrameTrack`` takes them) as one video track. ``send`` carries a setup message to the page.
    ``channels`` has the handler of each data channel label that the page can open, other than ``TIMING_CHANNEL``. The
    peer sends each reply of a handler on the channel of the message, and logs when each of these channels opens and
    closes.

    The peer and the page use the STUN and TURN servers ``ice_servers``. With none, the peer offers only the addresses
    of this computer, and the page must reach one of them. An H264 video uses the settings ``h264``."""

    def __init__(
        self,
        next_frame: Callable[[pimm.Time | None], pimm.Message | None],
        send: Callable[[dict[str, Any]], Awaitable[None]],
        ice_servers: list[IceServer],
        channels: Mapping[str, ChannelHandler],
        h264: H264Settings,
    ):
        self._next_frame = next_frame
        self._send = send
        self._ice_servers = ice_servers
        self._h264 = h264
        self._channels = channels
        self._connection: RTCPeerConnection | None = None
        self._offer_id: int | None = None
        self._signals: asyncio.Queue[Mapping[str, Any]] = asyncio.Queue()
        self._task = asyncio.ensure_future(self._take_signals())

    def signal(self, message: Mapping[str, Any]) -> None:
        """Take a setup message of the page. The peer acts on each message after the ones that came before it."""
        self._signals.put_nowait(message)

    async def close(self) -> None:
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        finally:
            await self._close_connection()

    async def _take_signals(self) -> None:
        await self._send(IceServers(ice_servers=self._ice_servers).model_dump(by_alias=True, exclude_none=True))
        while True:
            message = await self._signals.get()
            try:
                signal = _PAGE_SIGNAL.validate_python(message)
                if isinstance(signal, Offer):
                    await self._answer(signal)
                elif signal.id == self._offer_id and self._connection is not None:
                    await self._connection.addIceCandidate(self._ice_candidate(signal))
            except (ValueError, InvalidStateError, InvalidAccessError) as error:
                # One bad message must not end the peer: it still answers the next offer.
                logger.error('The video peer cannot use a setup message of the page: %s', error)

    @staticmethod
    def _ice_candidate(signal: Candidate) -> RTCIceCandidate | None:
        if not signal.candidate:
            return None
        candidate = candidate_from_sdp(signal.candidate.removeprefix('candidate:'))
        candidate.sdpMid = signal.sdp_mid
        candidate.sdpMLineIndex = signal.sdp_mline_index
        return candidate

    @staticmethod
    def _attach(channel: RTCDataChannel, handler: ChannelHandler, offer_id: int) -> None:
        def log_state() -> None:
            logger.info(
                'The data channel %r of the video connection %d of the page is %s',
                channel.label,
                offer_id,
                channel.readyState,
            )

        # The page opened the channel before the peer gets it
        log_state()
        channel.on('close', log_state)

        @channel.on('message')
        def take(message: str | bytes) -> None:
            reply = handler(message)
            if reply is not None and channel.readyState == 'open':
                channel.send(reply)

    # The span of the sent video that the sender keeps to answer a resend request (NACK) of the page.
    RTP_HISTORY_SEC = 1.0

    @classmethod
    def _keep_rtp_history(cls, bitrate: VideoBitrate) -> None:
        """Keep the RTP packets of the last ``RTP_HISTORY_SEC`` of a video at the highest bitrate of ``bitrate``."""
        packets = math.ceil(bitrate.high * cls.RTP_HISTORY_SEC / 8 / _RTP_PAYLOAD_MAX)
        # HACK: aiortc has no option for its RTP history. Its senders read this module constant, so it only grows.
        # A power of two divides the 65536 sequence numbers, so the history stays whole at their wrap.
        size = max(rtcrtpsender.RTP_HISTORY_SIZE, 1 << (packets - 1).bit_length())  # pyright: ignore[reportPrivateImportUsage]
        rtcrtpsender.RTP_HISTORY_SIZE = size  # pyright: ignore[reportPrivateImportUsage]

    async def _answer(self, offer: Offer) -> None:
        await self._close_connection()
        _H264_SETTINGS.set(self._h264)
        self._keep_rtp_history(self._h264.bitrate)
        servers = [RTCIceServer(server.urls, server.username, server.credential) for server in self._ice_servers]
        connection = RTCPeerConnection(RTCConfiguration(iceServers=servers))
        self._connection, self._offer_id = connection, offer.id
        clock = _ConnectionClock()
        timing = _Timing(clock)

        @connection.on('datachannel')
        def attach(channel: RTCDataChannel) -> None:
            if channel.label == TIMING_CHANNEL:
                timing.attach(channel)
            elif channel.label in self._channels:
                self._attach(channel, self._channels[channel.label], offer.id)
            else:
                logger.warning('The page opened a data channel %r, which the video peer does not use', channel.label)

        @connection.on('connectionstatechange')
        def log_state() -> None:
            logger.info('The video connection %d of the page is %s', offer.id, connection.connectionState)

        await connection.setRemoteDescription(RTCSessionDescription(offer.sdp, 'offer'))

        def sent(pts: int, stamp: pimm.Time) -> None:
            timing.frame_sent(sender, pts, stamp)

        sender = connection.addTrack(FrameTrack(self._next_frame, clock, sent))
        await connection.setLocalDescription(await connection.createAnswer())
        await self._send(Answer(id=offer.id, sdp=connection.localDescription.sdp).model_dump())

    async def _close_connection(self) -> None:
        if self._connection is not None:
            await self._connection.close()
            self._connection = None
