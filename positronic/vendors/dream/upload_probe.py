"""Time the frame path of one Dream-1 video sample at a given upload size, on this machine.

Each sample carries one H.264 frame per camera. The probe measures local processing time and payload size.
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
from positronic_model_server.serialization import deserialise, serialise
from shared.faceblur import FaceBlurrer

from positronic import keys
from positronic.gui.video_stream import AnnexBDecoder
from positronic.policy.codecs import EncodeVideo, ResizeMode, TransformImages
from positronic.vendors import dream
from positronic.vendors.dream import codecs, server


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
    obs = dict.fromkeys((keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE), frame)
    bound = TransformImages(upload_width, upload_height, mode=ResizeMode.BOUND)
    encode = EncodeVideo([[key] for key in obs], bitrate=video_bitrate, fps=dream.VIDEO_FPS)
    decoders = {key: AnnexBDecoder() for key in obs}
    blurrer = FaceBlurrer()

    resize_ms, bounded = _median_ms(lambda: bound.encode(obs), runs)
    encode_times, decode_times, sizes = [], [], []
    for _ in range(runs):
        started = time.perf_counter()
        packed = serialise(encode.encode(bounded))
        encoded = time.perf_counter()
        received = {key: decoders[key].decode(value) for key, value in deserialise(packed).items()}
        decode_times.append((time.perf_counter() - encoded) * 1e3)
        encode_times.append((encoded - started) * 1e3)
        sizes.append(len(packed))
    cut_ms, cut = _median_ms(
        lambda: [codecs.prepare_frame(view, crop_to_aspect=True) for view in received.values()], runs
    )

    def scrub_all() -> None:
        for view in cut:
            blurred = blurrer.scrub_frame(cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
            cv2.imencode('.jpg', blurred, [cv2.IMWRITE_JPEG_QUALITY, server.JPEG_QUALITY])

    scrub_ms, _ = _median_ms(scrub_all, runs)
    sent = next(iter(bounded.values())).shape[:2]
    print(f'Upload size {upload_width}x{upload_height}: each frame goes as {sent[1]}x{sent[0]}')
    print(f'Median bytes per upload: {statistics.median(sizes)}')
    print(f'Rig resize: {resize_ms:.1f} ms, rig H.264: {statistics.median(encode_times):.1f} ms')
    print(f'Server decode: {statistics.median(decode_times):.1f} ms, cut to {dream.FRAME_SIZE}: {cut_ms:.1f} ms')
    print(f'Server face blur and JPEG of one sample: {scrub_ms:.1f} ms')


if __name__ == '__main__':
    cfn.cli(probe)
