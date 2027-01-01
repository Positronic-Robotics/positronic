"""Time the frame path of one Dream-1 video sample at a given upload size, on this machine.

Each sample carries one H.264 frame per camera and one JPEG of the head camera at `dream.HEAD_UPLOAD_SIZE`. The probe
measures local processing time and payload size.
The DreamAPI prediction also blurs and JPEG-encodes the frames in its window.

Usage
  uv run --locked --extra dream python -m positronic.vendors.dream.upload_probe --source=frame.jpg
  uv run --locked --extra dream python -m positronic.vendors.dream.upload_probe --source=frame.jpg \\
      --upload_width=640 --upload_height=400
"""

import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import configuronic as cfn
import cv2
import numpy as np
from positronic_model_server.serialization import deserialise, serialise
from shared.faceblur import FaceBlurrer

from positronic import keys
from positronic.gui.video_stream import AnnexBDecoder
from positronic.policy.codecs import EncodeImages, EncodeVideo, ResizeMode, TransformImages
from positronic.vendors import dream
from positronic.vendors.dream import codecs, server
from positronic.vendors.dream.stream import CAMERAS


def _median_ms(step: Callable[[], Any], runs: int) -> tuple[float, Any]:
    durations, result = [], None
    for _ in range(runs):
        start = time.perf_counter()
        result = step()
        durations.append((time.perf_counter() - start) * 1e3)
    return statistics.median(durations), result


@cfn.config(
    upload_width=dream.UPLOAD_SIZE[0],
    upload_height=dream.UPLOAD_SIZE[1],
    camera_width=1280,
    runs=5,
    video_bitrate=server.VIDEO_BITRATE,
)
def probe(source: str, upload_width: int, upload_height: int, camera_width: int, runs: int, video_bitrate: int) -> None:
    """Print the time of each step of the frame path for frames of `source`, scaled to `camera_width`."""
    # configuronic passes a command-line value as `str`.
    path = Path(source)
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'{path} is not an image')
    height = round(image.shape[0] * camera_width / image.shape[1])
    frame = cv2.cvtColor(cv2.resize(image, (camera_width, height)), cv2.COLOR_BGR2RGB)
    videos, head = [[key] for key in CAMERAS], [[dream.HEAD_VIEW]]
    obs = dict.fromkeys((*CAMERAS, dream.HEAD_VIEW), frame)
    bound = TransformImages(upload_width, upload_height, mode=ResizeMode.BOUND, paths=videos) | TransformImages(
        *dream.HEAD_UPLOAD_SIZE, mode=ResizeMode.BOUND, paths=head
    )
    encode = EncodeVideo(videos, bitrate=video_bitrate, fps=dream.VIDEO_FPS) | EncodeImages(head)
    sent_sizes = {
        dream.HEAD_VIEW: dream.HEAD_FRAME_SIZE,
        keys.WRIST_LEFT_IMAGE: dream.FRAME_SIZE,
        keys.WRIST_RIGHT_IMAGE: dream.FRAME_SIZE,
    }
    decoders = {key: AnnexBDecoder() for key in (keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE)}
    blurrer = FaceBlurrer()

    resize_ms, bounded = _median_ms(lambda: bound.encode(obs), runs)
    encode_times, decode_times, sizes = [], [], []
    for _ in range(runs):
        started = time.perf_counter()
        packed = serialise(encode.encode(bounded))
        encoded = time.perf_counter()
        uploaded = deserialise(packed)
        received = {key: decoder.decode(uploaded[key]) for key, decoder in decoders.items()}
        received[dream.HEAD_VIEW] = np.asarray(uploaded[dream.HEAD_VIEW])
        decode_times.append((time.perf_counter() - encoded) * 1e3)
        encode_times.append((encoded - started) * 1e3)
        sizes.append(len(packed))
    cut_ms, cut = _median_ms(
        lambda: [
            codecs.prepare_frame(view, crop_to_aspect=True, size=sent_sizes[name]) for name, view in received.items()
        ],
        runs,
    )

    def scrub_all() -> None:
        for view in cut:
            blurred = blurrer.scrub_frame(cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
            cv2.imencode('.jpg', blurred, [cv2.IMWRITE_JPEG_QUALITY, server.JPEG_QUALITY])

    scrub_ms, _ = _median_ms(scrub_all, runs)
    sent, head_sent = bounded[keys.WRIST_LEFT_IMAGE].shape, bounded[dream.HEAD_VIEW].shape
    print(f'Upload size {upload_width}x{upload_height}: each video frame goes as {sent[1]}x{sent[0]}')
    print(f'The head view goes as {head_sent[1]}x{head_sent[0]}')
    print(f'Median bytes per upload: {statistics.median(sizes)}')
    print(f'Rig resize: {resize_ms:.1f} ms, rig H.264 and JPEG: {statistics.median(encode_times):.1f} ms')
    print(f'Server decode: {statistics.median(decode_times):.1f} ms, cut to the sent sizes: {cut_ms:.1f} ms')
    print(f'Server face blur and JPEG of one sample: {scrub_ms:.1f} ms')


if __name__ == '__main__':
    cfn.cli(probe)
