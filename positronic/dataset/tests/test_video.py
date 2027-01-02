import gc
import logging
import pickle
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from av.codec.codec import UnknownCodecError
from av.codec.context import CodecContext
from av.error import FFmpegError
from eval_vocabulary.episode import LEGACY_FRAMES_TIME_COLUMN

from positronic.cfg import video_encoder
from positronic.dataset.signal import Kind
from positronic.dataset.time import Time
from positronic.dataset.vector import RECORDED_TIME, SIGNAL_VERSION, SIGNAL_VERSION_KEY
from positronic.dataset.video import FrameSize, LibavEncoder, VideoSignal, VideoSignalWriter, preferred_or_fallback

from .utils import NEEDS_FILE_LEASES, file_that_stands_still, references_a_collector_follows


@pytest.fixture
def video_paths(tmp_path):
    """Create paths for video and index files."""
    return {'video': tmp_path / 'test.mp4', 'frames': tmp_path / 'frames.parquet'}


@pytest.fixture
def writer(video_paths):
    """Create a VideoSignalWriter instance."""
    return VideoSignalWriter(video_paths['video'], video_paths['frames'])


def create_frame(value=0, shape=(100, 100, 3)):
    """Create a test frame with given value and shape."""
    return np.full(shape, value, dtype=np.uint8)


def create_video_signal(video_paths, frames_with_timestamps):
    """Helper to create a video signal with given frames and timestamps."""
    with VideoSignalWriter(video_paths['video'], video_paths['frames']) as writer:
        for frame, ts in frames_with_timestamps:
            writer.append(frame, Time(**{RECORDED_TIME: ts}))
    return VideoSignal(video_paths['video'], video_paths['frames'])


def assert_frames_equal(frame1, frame2, tolerance=20):
    """Assert that two frames are approximately equal, accounting for video compression artifacts.

    Args:
        frame1: First frame to compare
        frame2: Second frame to compare
        tolerance: Maximum allowed difference in median pixel values (default: 20)
    """
    assert frame1.shape == frame2.shape, f'Shape mismatch: {frame1.shape} != {frame2.shape}'
    assert frame1.dtype == frame2.dtype, f'Dtype mismatch: {frame1.dtype} != {frame2.dtype}'

    # Compare median values to account for compression artifacts
    median1 = np.median(frame1)
    median2 = np.median(frame2)
    assert median1 == pytest.approx(median2, abs=tolerance), (
        f'Frame content mismatch: median {median1} != {median2} (tolerance={tolerance})'
    )


class TestVideoSignalWriter:
    def test_empty_writer(self, writer, video_paths):
        """Test creating and closing an empty writer."""
        with writer:
            pass

        # Check that index file exists and has correct schema
        assert video_paths['frames'].exists()
        table = pq.read_table(video_paths['frames'])
        assert len(table) == 0
        assert table.column_names == []

    def test_write_single_frame(self, writer, video_paths):
        """Test writing a single frame."""
        frame = create_frame(value=128)
        with writer as w:
            w.append(frame, Time(**{RECORDED_TIME: 1000}))

        # Check video file was created
        assert video_paths['video'].exists()
        assert video_paths['video'].stat().st_size > 0

        # Check index file has exactly one timestamp
        frames_table = pq.read_table(video_paths['frames'])
        assert len(frames_table) == 1
        # Timestamps are stored as int64
        assert frames_table[f'ts.{RECORDED_TIME}'][0].as_py() == 1000

    def test_write_multiple_frames(self, writer, video_paths):
        """Test writing multiple frames with increasing timestamps."""
        with writer as w:
            # Write 10 frames
            timestamps = [1000 * (i + 1) for i in range(10)]
            for i, ts in enumerate(timestamps):
                w.append(create_frame(i * 25, (50, 50, 3)), Time(**{RECORDED_TIME: ts}))

        # Should have exactly 10 timestamps in the index
        frames_table = pq.read_table(video_paths['frames'])
        assert len(frames_table) == 10
        # Verify timestamps match what we wrote
        stored_ts = [t.as_py() for t in frames_table[f'ts.{RECORDED_TIME}']]
        assert stored_ts == timestamps

    def test_invalid_frame_shape(self, video_paths):
        """Test that invalid frame shapes are rejected."""
        invalid_frames = [
            (np.zeros((100, 100), dtype=np.uint8), 'Expected frame shape'),  # 2D
            (np.zeros((100, 100, 4), dtype=np.uint8), 'Expected frame shape'),  # 4 channels
        ]

        for frame, match in invalid_frames:
            with VideoSignalWriter(video_paths['video'], video_paths['frames']) as writer:
                with pytest.raises(ValueError, match=match):
                    writer.append(frame, Time(**{RECORDED_TIME: 1000}))

    def test_invalid_dtype(self, writer):
        """Test that invalid dtypes are rejected."""
        frame = np.zeros((100, 100, 3), dtype=np.float32)
        with writer:
            with pytest.raises(ValueError, match='Expected uint8 dtype'):
                writer.append(frame, Time(**{RECORDED_TIME: 1000}))

    def test_non_increasing_timestamp(self, writer):
        """Test that non-increasing timestamps are rejected."""
        frame1 = create_frame(0)
        frame2 = create_frame(1)
        with writer as w:
            w.append(frame1, Time(**{RECORDED_TIME: 2000}))
            # Try same and earlier timestamps
            for ts in [2000, 1000]:
                with pytest.raises(ValueError, match='not increasing'):
                    w.append(frame2, Time(**{RECORDED_TIME: ts}))

    def test_inconsistent_dimensions(self, writer):
        """Test that frame dimensions must be consistent."""
        with writer as w:
            w.append(create_frame(0, (100, 100, 3)), Time(**{RECORDED_TIME: 1000}))
            # Different dimensions should fail
            with pytest.raises(ValueError, match='Frame shape'):
                w.append(create_frame(0, (50, 50, 3)), Time(**{RECORDED_TIME: 2000}))

    def test_a_frame_must_fit_an_encoder_opened_before_it(self, writer):
        writer.open_encoder(FrameSize(100, 100))
        with writer as w:
            with pytest.raises(ValueError, match='Frame shape'):
                w.append(create_frame(0, (50, 50, 3)), Time(**{RECORDED_TIME: 1000}))
            with pytest.raises(ValueError, match='Expected frame shape'):
                w.append(np.zeros((100, 100), dtype=np.uint8), Time(**{RECORDED_TIME: 2000}))
            w.append(create_frame(0, (100, 100, 3)), Time(**{RECORDED_TIME: 3000}))

    def test_the_encoder_opens_once_and_only_on_an_open_writer(self, video_paths):
        writer = VideoSignalWriter(video_paths['video'], video_paths['frames'])
        writer.open_encoder(FrameSize(8, 8))
        with pytest.raises(RuntimeError, match='already open'):
            writer.open_encoder(FrameSize(8, 8))
        writer.abort()
        with pytest.raises(RuntimeError, match='closed writer'):
            writer.open_encoder(FrameSize(8, 8))
        with VideoSignalWriter(video_paths['video'], video_paths['frames']) as finished:
            pass
        with pytest.raises(RuntimeError, match='closed writer'):
            finished.open_encoder(FrameSize(8, 8))

    def test_append_after_context_exit(self, writer):
        """Test that appending after finish raises an error."""
        frame = create_frame()
        with writer as w:
            w.append(frame, Time(**{RECORDED_TIME: 1000}))
        with pytest.raises(RuntimeError, match='Cannot append to a finished writer'):
            w.append(frame, Time(**{RECORDED_TIME: 2000}))


# ``FakeEncoder.fail_at`` value that fails the flush rather than a frame
FINISH = -1


@dataclass
class FakeSession:
    path: Path
    fail_at: int | None
    writes: list[tuple[int, int]] = field(default_factory=list)
    ended: str | None = None

    def write(self, frame: np.ndarray, index: int) -> None:
        if index == self.fail_at:
            raise OSError('encoder died')
        self.writes.append((index, int(frame[0, 0, 0])))

    def finish(self) -> None:
        if self.fail_at == FINISH:
            raise OSError('flush failed')
        self.ended = 'finish'

    def abort(self) -> None:
        self.ended = 'abort'


@dataclass
class FakeEncoder:
    fail_at: int | None = None
    opened: list[tuple[int, int, int, int]] = field(default_factory=list)
    sessions: list[FakeSession] = field(default_factory=list)

    def ensure_available(self) -> None:
        pass

    def open(self, path: Path, width: int, height: int, fps: int, gop: int) -> FakeSession:
        path.write_bytes(b'partial')
        self.opened.append((width, height, fps, gop))
        self.sessions.append(FakeSession(path, self.fail_at))
        return self.sessions[-1]


class TestVideoEncoderSeam:
    def test_encoder_gets_every_frame_in_order_then_finishes(self, video_paths):
        encoder = FakeEncoder()
        with VideoSignalWriter(video_paths['video'], video_paths['frames'], encoder, gop_size=12, fps=50) as w:
            for i in range(20):
                w.append(create_frame(i, (6, 8, 3)), Time(**{RECORDED_TIME: 1000 * (i + 1)}))

        assert encoder.opened == [(8, 6, 50, 12)]
        (session,) = encoder.sessions
        assert session.writes == [(i, i) for i in range(20)]
        assert session.ended == 'finish'
        assert len(pq.read_table(video_paths['frames'])) == 20

    def test_an_encoder_opened_before_the_first_frame_gets_every_frame(self, video_paths):
        encoder = FakeEncoder()
        w = VideoSignalWriter(video_paths['video'], video_paths['frames'], encoder, gop_size=12, fps=50)
        w.open_encoder(FrameSize(6, 8))
        assert encoder.opened == [(8, 6, 50, 12)]
        with w:
            for i in range(3):
                w.append(create_frame(i, (6, 8, 3)), Time(**{RECORDED_TIME: 1000 * (i + 1)}))

        assert encoder.opened == [(8, 6, 50, 12)]
        assert encoder.sessions[0].writes == [(0, 0), (1, 1), (2, 2)]
        assert encoder.sessions[0].ended == 'finish'

    def test_the_times_of_pending_frames_add_no_reference_for_a_collector_pass_to_follow(
        self, video_paths: dict[str, Path]
    ):
        frames = 100
        with VideoSignalWriter(video_paths['video'], video_paths['frames'], FakeEncoder()) as w:
            for i in range(frames):
                w.append(create_frame(i % 256, (6, 8, 3)), Time(world=10 * i, wall=1000 + i, step=i))
            assert references_a_collector_follows(vars(w)) < frames

    def test_empty_writer_never_opens_the_encoder(self, video_paths):
        encoder = FakeEncoder()
        with VideoSignalWriter(video_paths['video'], video_paths['frames'], encoder):
            pass
        assert encoder.sessions == []

    def test_abort_stops_the_encoder_and_deletes_the_files(self, video_paths):
        encoder = FakeEncoder()
        w = VideoSignalWriter(video_paths['video'], video_paths['frames'], encoder)
        w.append(create_frame(0), Time(**{RECORDED_TIME: 1000}))
        w.abort()

        assert encoder.sessions[0].ended == 'abort'
        assert not video_paths['video'].exists()
        assert not video_paths['frames'].exists()

    def test_an_encoder_error_surfaces_on_append(self, video_paths):
        w = VideoSignalWriter(video_paths['video'], video_paths['frames'], FakeEncoder(fail_at=0))
        # An append past the 8 queued frames waits for the failed write and sees its error.
        with pytest.raises(RuntimeError, match='Video encoding failed'):
            for i in range(20):
                w.append(create_frame(i), Time(**{RECORDED_TIME: 1000 * (i + 1)}))
        w.abort()

    def test_an_encoder_error_surfaces_on_exit_and_aborts_the_session(self, video_paths):
        encoder = FakeEncoder(fail_at=1)
        w = VideoSignalWriter(video_paths['video'], video_paths['frames'], encoder)
        w.append(create_frame(0), Time(**{RECORDED_TIME: 1000}))
        w.append(create_frame(1), Time(**{RECORDED_TIME: 2000}))
        with pytest.raises(RuntimeError, match='Video encoding failed'):
            w.__exit__(None, None, None)
        assert encoder.sessions[0].ended == 'abort'

    def test_a_failed_finish_surfaces_on_exit_and_aborts_the_session(self, video_paths):
        encoder = FakeEncoder(fail_at=FINISH)
        w = VideoSignalWriter(video_paths['video'], video_paths['frames'], encoder)
        w.append(create_frame(0), Time(**{RECORDED_TIME: 1000}))
        with pytest.raises(RuntimeError, match='Video encoding failed'):
            w.__exit__(None, None, None)
        assert encoder.sessions[0].ended == 'abort'


class TestLibavEncoder:
    def test_options_reach_the_codec(self, video_paths):
        encoder = LibavEncoder(options=(('preset', 'ultrafast'), ('bframes', '0')))
        with VideoSignalWriter(video_paths['video'], video_paths['frames'], encoder) as w:
            for i in range(5):
                w.append(create_frame(i * 40), Time(**{RECORDED_TIME: 1000 * (i + 1)}))

        with av.open(str(video_paths['video'])) as container:
            (stream,) = container.streams.video
            assert stream.codec_context.name == 'h264'
            assert not stream.codec_context.has_b_frames

    def test_an_absent_codec_is_refused(self):
        with pytest.raises(UnknownCodecError):
            LibavEncoder(codec='no-such-codec').ensure_available()
        with pytest.raises(ValueError, match='not a video codec'):
            LibavEncoder(codec='aac').ensure_available()
        LibavEncoder().ensure_available()

    def test_open_sets_up_the_codec_so_options_it_refuses_fail_there_and_leave_no_file(self, video_paths):
        encoder = LibavEncoder(options=(('preset', 'no-such-preset'),))
        with pytest.raises(FFmpegError):
            encoder.open(video_paths['video'], 64, 64, 30, 30)
        assert not video_paths['video'].exists()

    def test_an_encoder_opened_before_its_first_frame_writes_no_file_until_a_frame(self, video_paths):
        w = VideoSignalWriter(video_paths['video'], video_paths['frames'], LibavEncoder())
        w.open_encoder(FrameSize(64, 64))
        assert not video_paths['video'].exists()
        w.abort()
        assert not video_paths['video'].exists()
        assert not video_paths['frames'].exists()

    @NEEDS_FILE_LEASES
    def test_append_returns_while_the_video_file_stands_still_and_every_frame_is_kept(
        self, video_paths: dict[str, Path]
    ):
        encoder = LibavEncoder(options=(('preset', 'ultrafast'), ('threads', '1')))
        times = [1000 * (i + 1) for i in range(60)]
        with VideoSignalWriter(video_paths['video'], video_paths['frames'], encoder) as w:
            with file_that_stands_still(video_paths['video']):
                for i, ts in enumerate(times):
                    w.append(create_frame(i * 4, (64, 96, 3)), Time(**{RECORDED_TIME: ts}))
                assert video_paths['video'].stat().st_size == 0

        signal = VideoSignal(video_paths['video'], video_paths['frames'])
        assert list(signal.timestamps(RECORDED_TIME)) == times
        for i, (frame, _) in enumerate(signal):
            assert_frames_equal(frame, create_frame(i * 4, (64, 96, 3)), tolerance=2)

    def test_append_raises_after_a_failed_write_of_the_video_file_and_the_writer_can_abort(self, tmp_path: Path):
        encoder = LibavEncoder(options=(('preset', 'ultrafast'), ('threads', '1')))
        w = VideoSignalWriter(tmp_path / 'absent' / 'cam.mp4', tmp_path / 'frames.parquet', encoder)
        with pytest.raises(RuntimeError, match='Video encoding failed') as raised:
            for i in range(1000):
                w.append(create_frame(i % 256, (64, 96, 3)), Time(**{RECORDED_TIME: i}))
        assert isinstance(raised.value.__cause__, FileNotFoundError)
        w.abort()
        assert not (tmp_path / 'frames.parquet').exists()

    def test_close_raises_after_a_failed_write_of_the_video_file(self, tmp_path: Path):
        w = VideoSignalWriter(tmp_path / 'absent' / 'cam.mp4', tmp_path / 'frames.parquet')
        w.append(create_frame(0, (64, 96, 3)), Time(**{RECORDED_TIME: 0}))
        with pytest.raises(RuntimeError, match='Video encoding failed') as raised:
            w.__exit__(None, None, None)
        assert isinstance(raised.value.__cause__, FileNotFoundError)

    @staticmethod
    def _written_video(video_path: Path, frames_index_path: Path):
        """The frames index, the stream settings, the packet timing and the decoded frames of a written video.

        libx264 can write other bytes for the same frames, and those bytes decode to the same frames.
        """
        with av.open(str(video_path)) as container:
            (stream,) = container.streams.video
            settings = (stream.codec_context.name, stream.width, stream.height, stream.format.name, stream.average_rate)
            packets = [(p.pts, p.dts, p.is_keyframe) for p in container.demux(stream) if p.size]
        signal = VideoSignal(video_path, frames_index_path)
        decoded = [signal[i][0].tobytes() for i in range(len(signal))]
        return frames_index_path.read_bytes(), settings, packets, decoded

    def test_an_encoder_opened_before_the_first_frame_writes_the_same_video(self, tmp_path):
        frames = [create_frame(i * 6, (64, 96, 3)) for i in range(40)]
        outputs = []
        for name, frame_size in (('lazy', None), ('early', FrameSize(64, 96))):
            paths = (tmp_path / f'{name}.mp4', tmp_path / f'{name}.frames.parquet')
            w = VideoSignalWriter(*paths, LibavEncoder())
            if frame_size is not None:
                w.open_encoder(frame_size)
            with w:
                for i, frame in enumerate(frames):
                    w.append(frame, Time(**{RECORDED_TIME: 1000 * (i + 1)}))
            outputs.append(self._written_video(*paths))

        assert outputs[0] == outputs[1]

    @pytest.mark.parametrize('end', ['close', 'abort'])
    def test_a_closed_writer_releases_its_codec(self, video_paths, end):
        def live_codecs() -> int:
            return sum(isinstance(o, CodecContext) for o in gc.get_objects())

        gc.collect()
        before = live_codecs()
        w = VideoSignalWriter(video_paths['video'], video_paths['frames'], LibavEncoder())
        w.append(create_frame(0), Time(**{RECORDED_TIME: 1000}))
        assert live_codecs() == before + 1
        if end == 'close':
            w.__exit__(None, None, None)
        else:
            w.abort()
        assert live_codecs() == before

    def test_the_check_opens_a_session_so_options_the_codec_refuses_fail_there(self):
        with pytest.raises(RuntimeError, match='cannot open an encoder session'):
            LibavEncoder(options=(('preset', 'no-such-preset'),)).ensure_available()

    def test_the_check_opens_the_session_in_the_pix_fmt(self):
        with pytest.raises(RuntimeError, match='cannot open an encoder session'):
            LibavEncoder(pix_fmt='rgb24').ensure_available()

    def test_the_pix_fmt_reaches_the_codec(self, video_paths: dict[str, Path]):
        with VideoSignalWriter(video_paths['video'], video_paths['frames'], LibavEncoder(pix_fmt='yuv444p')) as w:
            w.append(create_frame(40, (64, 96, 3)), Time(**{RECORDED_TIME: 1000}))

        with av.open(str(video_paths['video'])) as container:
            (stream,) = container.streams.video
            assert stream.format.name == 'yuv444p'

    @staticmethod
    def _camera_clip(
        seed: int, frames: int, pan: tuple[int, int], object_speed: int, noise: float, texture: float
    ) -> list[np.ndarray]:
        """A 1280x720 clip like a rig camera at 30 fps: a textured table with flat objects, a moving block, noise.

        ``pan`` moves the view by whole pixels per frame (x, y), as a wrist camera moves. ``noise`` is the standard
        deviation of the per-frame sensor noise, and ``texture`` scales the contrast of the table texture.
        """
        rng = np.random.default_rng(seed)
        height, width = 720, 1280
        canvas_h, canvas_w = height + pan[1] * frames, width + pan[0] * frames
        canvas = np.full((canvas_h, canvas_w, 3), 128, np.float32)
        for cell, contrast in ((128, 40), (32, 20), (8, 8)):
            shape = (canvas_h // cell + 2, canvas_w // cell + 2, 3)
            coarse = rng.normal(0, contrast * texture, shape).astype(np.float32)
            canvas += cv2.resize(coarse, (canvas_w, canvas_h), interpolation=cv2.INTER_CUBIC)
        for _ in range(12):
            y, x = rng.integers(0, canvas_h - 80), rng.integers(0, canvas_w - 120)
            canvas[y : y + rng.integers(30, 80), x : x + rng.integers(40, 120)] = rng.uniform(20, 235, 3)
        block = cv2.resize(rng.normal(90, 50, (10, 14, 3)).astype(np.float32), (140, 100))

        clip = []
        for i in range(frames):
            view = canvas[i * pan[1] : i * pan[1] + height, i * pan[0] : i * pan[0] + width].copy()
            x, y = 200 + i * object_speed, 300 + int(80 * np.sin(i / 8))
            view[y : y + 100, x : x + 140] = block
            view += rng.standard_normal(view.shape, dtype=np.float32) * noise
            clip.append(np.clip(view, 0, 255).astype(np.uint8))
        return clip

    @staticmethod
    def _yuv420p(frame: np.ndarray) -> np.ndarray:
        return av.VideoFrame.from_ndarray(frame, format='rgb24').reformat(format='yuv420p').to_ndarray()

    @staticmethod
    def _encode(encoder: LibavEncoder, clip: list[np.ndarray], path: Path) -> int:
        with VideoSignalWriter(path, path.with_suffix('.parquet'), encoder) as w:
            for i, frame in enumerate(clip):
                w.append(frame, Time(**{RECORDED_TIME: 33_333_333 * (i + 1)}))
        return path.stat().st_size

    @staticmethod
    def _psnr_and_ssim(path: Path, sources: list[np.ndarray]) -> tuple[float, float]:
        """The average PSNR and the All SSIM that ffmpeg's psnr and ssim filters give for a file against its sources."""

        def planes(yuv: np.ndarray) -> tuple[np.ndarray, ...]:
            height, width = yuv.shape[0] * 2 // 3, yuv.shape[1]
            chroma = yuv[height:].reshape(2, height // 2, width // 2)
            return yuv[:height], chroma[0], chroma[1]

        def window_sums(x: np.ndarray) -> np.ndarray:
            h, w = x.shape[0] // 4 * 4, x.shape[1] // 4 * 4
            blocks = x[:h, :w].reshape(h // 4, 4, w // 4, 4).sum(axis=(1, 3))
            return (blocks[:-1, :-1] + blocks[1:, :-1] + blocks[:-1, 1:] + blocks[1:, 1:]).astype(np.float64)

        def plane_ssim(a: np.ndarray, b: np.ndarray) -> float:
            """SSIM of one plane as ffmpeg's ssim filter computes it: 8x8 windows on a 4-pixel grid."""
            a, b = a.astype(np.int32), b.astype(np.int32)
            s1, s2, ss, s12 = window_sums(a), window_sums(b), window_sums(a * a + b * b), window_sums(a * b)
            c1, c2 = round(0.01**2 * 255**2 * 64), round(0.03**2 * 255**2 * 64 * 63)
            variance, covariance = ss * 64 - s1 * s1 - s2 * s2, s12 * 64 - s1 * s2
            ssim = (2 * s1 * s2 + c1) * (2 * covariance + c2) / ((s1 * s1 + s2 * s2 + c1) * (variance + c2))
            return float(ssim.mean())

        squared_error, ssim = 0, 0.0
        with av.open(str(path)) as container:
            for frame, source in zip(container.decode(video=0), sources, strict=True):
                decoded = frame.to_ndarray()
                squared_error += int(((decoded.astype(np.int32) - source) ** 2).sum(dtype=np.int64))
                pairs = zip(planes(decoded), planes(source), strict=True)
                ssim += sum(plane_ssim(got, want) * want.size for got, want in pairs) / source.size
        mse = squared_error / (len(sources) * sources[0].size)
        return float(10 * np.log10(255**2 / mse)), ssim / len(sources)

    @staticmethod
    def _opens(encoder: LibavEncoder) -> bool:
        try:
            encoder.ensure_available()
        except (UnknownCodecError, RuntimeError):
            return False
        return True

    NEEDS_NVENC = pytest.mark.skipif(
        not _opens(video_encoder.nvenc_h264.instantiate()), reason='needs a GPU and driver that open an NVENC session'
    )
    NEEDS_QSV = pytest.mark.skipif(
        not _opens(video_encoder.qsv_h264.instantiate()),
        reason='needs an Intel GPU and driver that open a Quick Sync session',
    )

    @pytest.mark.parametrize(
        ('encoder', 'peer'),
        [
            pytest.param(video_encoder.nvenc_h264.instantiate(), LibavEncoder(), marks=NEEDS_NVENC, id='nvenc'),
            pytest.param(
                video_encoder.qsv_h264.instantiate(),
                video_encoder.libx264_veryfast.instantiate(),
                marks=NEEDS_QSV,
                id='qsv',
            ),
        ],
    )
    def test_a_gpu_encoder_keeps_the_quality_of_its_libx264_peer_within_1_1_times_its_size(
        self, tmp_path: Path, record_property: Callable[[str, object], None], encoder: LibavEncoder, peer: LibavEncoder
    ):
        streams = {
            'exterior': {'pan': (0, 0), 'object_speed': 8, 'noise': 0.092, 'texture': 1.18},
            'wrist': {'pan': (5, 2), 'object_speed': 4, 'noise': 0.462, 'texture': 1.06},
            'exterior_2': {'pan': (0, 0), 'object_speed': 14, 'noise': 0.119, 'texture': 1.67},
        }
        sizes = {'gpu': 0, 'x264': 0}
        scores = {}
        for seed, (stream, clip_shape) in enumerate(streams.items()):
            clip = self._camera_clip(seed, 60, **clip_shape)
            sources = [self._yuv420p(frame) for frame in clip]
            for name, candidate in (('gpu', encoder), ('x264', peer)):
                path = tmp_path / f'{stream}.{name}.mp4'
                sizes[name] += self._encode(candidate, clip, path)
                scores[stream, name] = self._psnr_and_ssim(path, sources)

        ratio = sizes['gpu'] / sizes['x264']
        record_property('size_ratio', f'{ratio:.4f}')
        report = [f'size {ratio:.4f}x']
        passed = ratio <= 1.10
        for stream in streams:
            (psnr, ssim), (x264_psnr, x264_ssim) = scores[stream, 'gpu'], scores[stream, 'x264']
            line = f'{stream}: PSNR {psnr:.3f} vs {x264_psnr:.3f} dB, SSIM {ssim:.5f} vs {x264_ssim:.5f}'
            record_property(stream, line)
            report.append(line)
            passed = passed and psnr >= x264_psnr - 0.3 and ssim >= x264_ssim - 0.001
        assert passed, '; '.join(report)

    @pytest.mark.parametrize(
        'encoder',
        [
            pytest.param(video_encoder.nvenc_h264.instantiate(), marks=NEEDS_NVENC, id='nvenc'),
            pytest.param(video_encoder.qsv_h264.instantiate(), marks=NEEDS_QSV, id='qsv'),
        ],
    )
    def test_a_gpu_encoder_writes_a_file_that_reads_back_at_every_index(
        self, video_paths: dict[str, Path], encoder: LibavEncoder
    ):
        frames = [create_frame(i * 4, (720, 1280, 3)) for i in range(45)]
        with VideoSignalWriter(video_paths['video'], video_paths['frames'], encoder) as w:
            for i, frame in enumerate(frames):
                w.append(frame, Time(**{RECORDED_TIME: 1000 * (i + 1)}))

        signal = VideoSignal(video_paths['video'], video_paths['frames'])
        assert len(signal) == len(frames)
        for i in (0, 29, 30, 44):
            read, _ = signal[i]
            assert_frames_equal(read, frames[i])
        with av.open(str(video_paths['video'])) as container:
            (stream,) = container.streams.video
            assert (stream.codec_context.name, stream.codec_context.profile) == ('h264', 'High')


class TestPreferredOrFallback:
    @pytest.mark.parametrize(
        'preferred',
        [LibavEncoder(codec='no-such-codec'), LibavEncoder(options=(('preset', 'no-such-preset'),))],
        ids=['absent-codec', 'refused-session'],
    )
    def test_the_fallback_writes_when_the_preferred_encoder_cannot_run(
        self, caplog: pytest.LogCaptureFixture, preferred: LibavEncoder
    ):
        fallback = LibavEncoder(options=(('preset', 'ultrafast'),))
        with caplog.at_level(logging.ERROR):
            assert preferred_or_fallback(preferred, fallback) is fallback
        assert [r.levelno for r in caplog.records] == [logging.ERROR]
        assert repr(preferred) in caplog.text

    def test_the_preferred_encoder_writes_when_it_runs(self, caplog: pytest.LogCaptureFixture):
        preferred = LibavEncoder(options=(('preset', 'ultrafast'),))
        with caplog.at_level(logging.ERROR):
            assert preferred_or_fallback(preferred, LibavEncoder()) is preferred
        assert not caplog.records


class TestVideoSignalStartLastTs:
    def test_video_start_last_ts_basic(self, video_paths):
        with VideoSignalWriter(video_paths['video'], video_paths['frames'], gop_size=5, fps=30) as writer:
            writer.append(create_frame(10), Time(**{RECORDED_TIME: 1000}))
            writer.append(create_frame(20), Time(**{RECORDED_TIME: 2000}))
            writer.append(create_frame(30), Time(**{RECORDED_TIME: 4000}))

        s = VideoSignal(video_paths['video'], video_paths['frames'])
        assert s.bounds(RECORDED_TIME).start == 1000
        assert s.bounds(RECORDED_TIME).finish == 4000

    def test_video_start_last_ts_empty_raises(self, video_paths):
        with VideoSignalWriter(video_paths['video'], video_paths['frames']):
            pass
        s = VideoSignal(video_paths['video'], video_paths['frames'])
        with pytest.raises(ValueError):
            _ = s.bounds(RECORDED_TIME).start
        with pytest.raises(ValueError):
            _ = s.bounds(RECORDED_TIME).finish


class TestVideoInterface:
    def test_len_values_ts_at(self, video_paths):
        sig = create_video_signal(video_paths, [(create_frame(50), 1000), (create_frame(100), 2000)])
        assert len(sig) == 2
        frame0, ts0 = sig[0]
        assert ts0 == Time(**{RECORDED_TIME: 1000})
        assert_frames_equal(frame0, create_frame(50))
        assert sig._ts_at([1], (RECORDED_TIME,))[0] == Time(**{RECORDED_TIME: 2000})

    def test_video_kind(self, video_paths):
        sig = create_video_signal(video_paths, [(create_frame(10), 1000)])
        assert sig.kind == Kind.IMAGE

    def test_video_kind_empty_raises(self, video_paths):
        # Create empty video index
        with VideoSignalWriter(video_paths['video'], video_paths['frames']):
            pass
        s = VideoSignal(video_paths['video'], video_paths['frames'])
        with pytest.raises(ValueError):
            _ = s.kind

    def test_video_view_meta_inherits_and_empty_view_raises(self, video_paths):
        sig = create_video_signal(video_paths, [(create_frame(10), 1000), (create_frame(20), 2000)])
        view = sig[0:2]
        assert view.kind == Kind.IMAGE
        empty_view = sig[0:0]
        with pytest.raises(ValueError):
            _ = empty_view.kind

    def test_search_ts_empty_and_numeric(self, video_paths):
        sig = create_video_signal(video_paths, [(create_frame(50), 1000)])
        empty = sig._search_ts([Time(**{RECORDED_TIME: t}) for t in np.array([], dtype=np.int64)])
        assert isinstance(empty, np.ndarray)
        assert empty.size == 0
        idx = sig._search_ts([Time(**{RECORDED_TIME: t}) for t in np.array([999, 1000, 1001], dtype=np.int64)])
        assert np.array_equal(idx, np.array([-1, 0, 0]))
        assert sig._search_ts([Time(**{RECORDED_TIME: t}) for t in [1000]])[0] == 0


class TestVideoExtraTimelines:
    def test_video_writer_with_extra_timelines(self, video_paths):
        """Test that VideoSignalWriter stores extra timelines in frames index."""
        with VideoSignalWriter(video_paths['video'], video_paths['frames']) as w:
            w.append(create_frame(50), Time(**{RECORDED_TIME: 1000}, producer=900, consumer=1100))
            w.append(create_frame(100), Time(**{RECORDED_TIME: 2000}, producer=1900, consumer=2100))
            w.append(create_frame(150), Time(**{RECORDED_TIME: 3000}, producer=2900, consumer=3100))

        # Read the frames index directly
        table = pq.read_table(video_paths['frames'])
        assert {f'ts.{RECORDED_TIME}', 'ts.consumer', 'ts.producer'} == set(table.column_names)

        # Verify the data
        assert table[f'ts.{RECORDED_TIME}'].to_pylist() == [1000, 2000, 3000]
        assert table['ts.producer'].to_pylist() == [900, 1900, 2900]
        assert table['ts.consumer'].to_pylist() == [1100, 2100, 3100]

    def test_video_writer_empty_with_no_extra_timelines(self, video_paths):
        """Test empty video writer doesn't create extra timeline columns."""
        with VideoSignalWriter(video_paths['video'], video_paths['frames']):
            pass

        table = pq.read_table(video_paths['frames'])
        assert table.column_names == []
        assert len(table) == 0

    def test_video_inconsistent_timestamp_keys_raises(self, video_paths):
        """Test that inconsistent timestamp keys across appends raises ValueError."""
        with pytest.raises(ValueError, match='Timeline names must be consistent'):
            with VideoSignalWriter(video_paths['video'], video_paths['frames']) as w:
                w.append(create_frame(50), Time(**{RECORDED_TIME: 1000}, producer=900))
                w.append(create_frame(100), Time(**{RECORDED_TIME: 2000}, producer=1900, consumer=2100))

    def test_video_missing_timestamp_after_first_raises(self, video_paths):
        """Test that omitting timestamp after providing it first raises ValueError."""
        with pytest.raises(ValueError, match='Timeline names must be consistent'):
            with VideoSignalWriter(video_paths['video'], video_paths['frames']) as w:
                w.append(create_frame(50), Time(**{RECORDED_TIME: 1000}, producer=900))
                w.append(create_frame(100), Time(**{RECORDED_TIME: 2000}))

    def test_video_adding_timestamp_after_none_raises(self, video_paths):
        """Test that adding timestamp after first append without it raises ValueError."""
        with pytest.raises(ValueError, match='Timeline names must be consistent'):
            with VideoSignalWriter(video_paths['video'], video_paths['frames']) as w:
                w.append(create_frame(50), Time(**{RECORDED_TIME: 1000}))
                w.append(create_frame(100), Time(**{RECORDED_TIME: 2000}, producer=1900))


@pytest.mark.parametrize('count', [0, 2])
def test_video_named_timelines(video_paths, count):
    with VideoSignalWriter(video_paths['video'], video_paths['frames']) as writer:
        for i in range(count):
            writer.append(create_frame(i * 100), Time(camera=1000 + i * 100))
    assert pq.read_schema(video_paths['frames']).metadata[SIGNAL_VERSION_KEY] == SIGNAL_VERSION
    signal = VideoSignal(video_paths['video'], video_paths['frames'])
    assert signal.timelines == (('camera',) if count else ())
    assert len(signal) == count
    if count:
        frame, ts = signal.time[Time(camera=1050)]
        assert ts == Time(camera=1000)
        assert_frames_equal(frame, create_frame(0))


def test_a_frames_index_is_zstd_with_delta_times(video_paths):
    with VideoSignalWriter(video_paths['video'], video_paths['frames']) as writer:
        for i in range(3):
            writer.append(create_frame(i * 100), Time(camera=1000 + i * 100))
    column = pq.ParquetFile(video_paths['frames']).metadata.row_group(0).column(0)
    assert (column.compression, [e for e in column.encodings if e != 'RLE']) == ('ZSTD', ['DELTA_BINARY_PACKED'])


def test_legacy_video_queries(video_paths):
    create_video_signal(video_paths, [(create_frame(40), 1000)])
    pq.write_table(pa.table({LEGACY_FRAMES_TIME_COLUMN: [1000], 'ts_ns.wall': [900]}), video_paths['frames'])
    signal = VideoSignal(video_paths['video'], video_paths['frames'])
    assert signal.timelines == (RECORDED_TIME,)
    frame, ts = signal.time[Time(**{RECORDED_TIME: 1000})]
    assert ts == Time(**{RECORDED_TIME: 1000})
    assert_frames_equal(frame, create_frame(40))


def test_a_video_signal_pickles_after_it_reads_its_frames_index(video_paths):
    signal = create_video_signal(video_paths, [(create_frame(10), 1000), (create_frame(200), 2000)])
    assert signal.bounds(RECORDED_TIME) == (1000, 2000)
    copy = pickle.loads(pickle.dumps(signal))
    assert_frames_equal(copy[1][0], create_frame(200))
