"""Dream's client-side camera stream and action requests."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Event

from attr import asdict
from positronic_model_server.spec import ARGS, NAME, VERSION

from positronic import keys, telemetry
from positronic.policy import keys as policy_keys
from positronic.policy.base import At, Capabilities, Obs, OnAnswer, Policy, PolicyGenerator, Runtime, Signature, Step
from positronic.policy.codecs import Codec, EncodeVideo, ResizeMode, TransformImages
from positronic.policy.executor import ExecutionRuntime, report_server_time
from positronic.policy.keys import OBS
from positronic.policy.needs import observations_entry
from positronic.policy.processors import DelayEstimate, TrajectoryMerge
from positronic.utils import check_finite_nonnegative, check_positive_int
from positronic.utils.lazy import OverlayMapping
from positronic.vendors import dream

# The cameras that the stream uploads, in order.
CAMERAS = (keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE)


class PredictionSeconds(Codec):
    """Pass the server time of a prediction to ``DreamStream``, beside the decoded commands."""

    WIRE_NAME = 'dream_prediction_seconds'

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        return Signature()

    def _decode_single(self, data: dict) -> dict:
        return {dream.PREDICTION_SECONDS: data[dream.PREDICTION_SECONDS]} if dream.PREDICTION_SECONDS in data else {}

    def to_spec(self) -> dict:
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION}


class DreamStream(Policy):
    """Upload the cameras in order and keep one runtime call outstanding until its actions arrive. ``meta`` states
    the cameras as needs."""

    WIRE_NAME = 'dream_stream'

    def __init__(self, video_bitrate: int, max_lead_s: float):
        check_positive_int(video_bitrate, 'video_bitrate')
        check_finite_nonnegative(max_lead_s, 'max_lead_s')
        self._bitrate = video_bitrate
        self._max_lead_s = max_lead_s

    def to_spec(self) -> dict:
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {'video_bitrate': self._bitrate, 'max_lead_s': self._max_lead_s},
        }

    def meta(self) -> dict:
        return {policy_keys.ACTION_FPS: dream.FPS, **observations_entry(CAMERAS)}

    @telemetry.instrument(profile=telemetry.Level.STEP)
    def run(
        self, runtime: Runtime, capabilities: Capabilities, infer: Callable[[Obs], list[dict] | None]
    ) -> PolicyGenerator:
        paths = [[name] for name in CAMERAS]
        encode = TransformImages(*dream.UPLOAD_SIZE, mode=ResizeMode.BOUND, paths=paths) | EncodeVideo(
            paths, bitrate=self._bitrate, fps=dream.VIDEO_FPS
        )
        wire = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dream-wire')
        calls = ExecutionRuntime(runtime, max_in_flight=2)
        sent = Event()
        stopping = Event()

        def exchange(request: Obs):
            # The connection admits one request at a time. Carry the submitter's timing and trace into the wire call.
            return wire.submit(copy_context().run, infer, request).result()

        upload = encode.wrap(exchange)

        def predict(request):
            upload(request)
            sent.set()
            while not stopping.is_set():
                chunk = exchange({dream.READ_PREDICTION: True})
                if chunk is not None:
                    if chunk:
                        report_server_time(chunk[0].pop(dream.PREDICTION_SECONDS))
                    return chunk
                stopping.wait(1 / dream.FPS)
            return []

        try:
            yield from self._schedule(calls, capabilities, upload, predict, sent)
        finally:
            stopping.set()
            calls.close()
            wire.shutdown()

    def _schedule(
        self, calls: ExecutionRuntime, capabilities: Capabilities, upload: Callable, predict: Callable, sent: Event
    ):
        delay = DelayEstimate.max(last=5, max_sec=self._max_lead_s).run()
        merge = TrajectoryMerge.after_previous()
        trajectory = prediction = video = None
        last_sample = None
        replan = False
        lead_s = 0.0
        required = (OBS.TIME_NS, policy_keys.SAMPLE_INDEX, *CAMERAS)
        obs = yield Signature(required=required, optional=capabilities.observations)
        while True:
            now = obs[OBS.TIME_NS]
            index = obs[policy_keys.SAMPLE_INDEX]
            update = {}
            if obs.get(policy_keys.REPLAN_NOW):
                replan = True
                trajectory = None
            if video is not None and video.done():
                video.result()
                video = None
            if prediction is not None and prediction.done():
                chunk = prediction.result()
                elapsed = prediction.elapsed_sec
                # A plan can end between two camera samples, even when the prediction costs zero episode time.
                lead_s = delay.update(elapsed + 1 / dream.VIDEO_FPS)
                prediction = None
                if not replan:
                    trajectory = merge.plan(chunk, dream.FPS, trajectory, now, now)
                    update = asdict(trajectory, recurse=False)

            if (index != last_sample or replan) and video is None and (prediction is None or sent.is_set()):
                request = OverlayMapping(obs, remove=OBS.TIME_KEYS)
                remaining_s = 0.0 if trajectory is None else max(0.0, (trajectory.end_ns - now) / 1e9)
                if prediction is None and (replan or remaining_s <= lead_s):
                    sent.clear()
                    prediction = calls.submit(
                        predict,
                        {
                            **request,
                            dream.START_PREDICTION: True,
                            dream.ROWS_AHEAD: round(remaining_s * dream.FPS),
                            policy_keys.REPLAN_NOW: replan,
                        },
                    )
                    replan = False
                elif index != last_sample:
                    video = calls.submit(upload, request)
                last_sample = index
            wake = At(now)
            if prediction is not None:
                wake |= OnAnswer(prediction)
            if video is not None:
                wake |= OnAnswer(video)
            obs = yield Step(update, wake)
