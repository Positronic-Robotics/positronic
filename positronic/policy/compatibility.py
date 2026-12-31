"""Support legacy processor specs.

The offboard README states the translation and what the client refuses.
"""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from positronic_model_server.spec import ARGS, NAME, VERSION, component, sequence

from positronic import keys as obs_keys
from positronic import telemetry
from positronic.dataset.transforms.episode import Derive, EpisodeTransform, Get
from positronic.dataset.transforms.image import Resample, ResizeMode
from positronic.drivers.roboarm import RobotStatus
from positronic.policy import keys as policy_keys
from positronic.policy import training
from positronic.policy.base import (
    At,
    Capabilities,
    Obs,
    Policy,
    PolicyGenerator,
    Processor,
    Runtime,
    Signature,
    Step,
    prepare,
    select,
)
from positronic.policy.codecs import (
    ACTION,
    TASK_FIELD,
    AbsoluteJointsAction,
    AbsolutePositionAction,
    Codec,
    PackFields,
    SplitActionChunk,
    StateObservationCodec,
    TransformImages,
    UnpackSamples,
)
from positronic.policy.codecs.base import CommandsPathCodec
from positronic.policy.codecs.image import image_observation
from positronic.policy.keys import OBS
from positronic.policy.processors import (
    ChunkedSchedule,
    ConstantDuration,
    DurationEstimate,
    RTCSchedule,
    TrajectoryPlayer,
)
from positronic.policy.sequential import Sequential
from positronic.utils import check_positive_int
from positronic.utils.lazy import OverlayMapping

BIMANUAL_JOINTS_ACTION = 'bimanual_joints_action'
BIMANUAL_CARTESIAN_ACTION = 'bimanual_cartesian_action'


def without_legacy_defaults(meta: dict[str, Any]) -> dict[str, Any]:
    """Discard only empty requirements from published server and stack metadata, never an active requirement."""
    needs = meta.get(policy_keys.NEEDS)
    if not isinstance(needs, dict):
        return meta
    needs = needs.copy()
    if needs.get('helpers') == []:
        del needs['helpers']
    if needs.get('pause_while_not_driving') is False:
        del needs['pause_while_not_driving']
    return {**meta, policy_keys.NEEDS: needs}


def published_inputs(asked: tuple[str, ...]) -> Callable[[str], bool]:
    """Extra outputs travel on request. Naming a camera also restricts primary images to those named."""
    all_cameras = not any(map(obs_keys.is_camera, asked))

    def accepts(name: str) -> bool:
        return name in asked or (not obs_keys.travels_on_ask(name) and (all_cameras or not obs_keys.is_camera(name)))

    return accepts


def value_only_stack(stack: Processor) -> Processor:
    """Published v2 and v3 client stacks consume signal values, not timestamped samples."""
    return Sequential(UnpackSamples(), stack)


class _PackedArmActionsV1(CommandsPathCodec):
    """Adapt the v1 left-then-right vector to the two arm codecs, in both directions."""

    def __init__(self, name, action, width, commands_path, **args):
        path = tuple(commands_path) if isinstance(commands_path, list) else commands_path
        super().__init__(path)
        self._spec_name = name
        self._args = args
        self._width = check_positive_int(width, 'action width')
        self._fields = [obs_keys.arm_channel(ACTION, arm) for arm in obs_keys.BIMANUAL_ARMS]
        left, right = (action(channel_suffix=arm, commands_path=path, **args) for arm in obs_keys.BIMANUAL_ARMS)
        self._arms = left & right

    def _decode_single(self, data: dict) -> dict:
        if not data:
            return {}
        vector = np.asarray(data[ACTION], dtype=np.float64)
        size = len(self._fields) * self._width
        if vector.shape != (size,):
            raise ValueError(f'Expected a {size}-D action, got shape {vector.shape}')
        return self._arms.decode(dict(zip(self._fields, vector.reshape(-1, self._width), strict=True)))

    def encode(self, data: Obs) -> Obs:
        return super().encode(self._arms.encode(data))

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        return {ACTION: np.concatenate([values[name] for name in self._fields])}

    def to_spec(self):
        return component(self._spec_name, version=1, **self._args, **self._commands_path_args())


def bimanual_joints_action_v1(num_joints: int = 6, commands_path=None):
    return _PackedArmActionsV1(
        BIMANUAL_JOINTS_ACTION, AbsoluteJointsAction, num_joints + 1, commands_path, num_joints=num_joints
    )


def bimanual_cartesian_action_v1(commands_path=None):
    return _PackedArmActionsV1(BIMANUAL_CARTESIAN_ACTION, AbsolutePositionAction, 8, commands_path)


class PauseOnUnavailable(Policy):
    """Withhold commands and inner calls while any arm is unavailable, retaining pending work.

    TODO: Remove this processor and its registry entry when legacy ``stop_on_fault`` specs are retired.
    """

    WIRE_NAME = 'stop_on_fault'
    WIRE_VERSION = 2
    MILLISECOND_NS = 10**6

    @staticmethod
    def _arms_available(obs: Obs) -> bool:
        return all(
            RobotStatus(value) is RobotStatus.AVAILABLE for name, value in obs.items() if obs_keys.is_robot_status(name)
        )

    @telemetry.instrument(profile=telemetry.Level.STEP)
    def run(self, runtime: Runtime, capabilities: Capabilities, child: Policy) -> PolicyGenerator:
        with prepare(child.run(runtime, capabilities)) as inner:
            own = Signature(
                required=(OBS.TIME_NS,), optional=filter(obs_keys.is_robot_status, capabilities.observations)
            )
            obs = yield Signature.merge(capabilities, own, inner.signature)
            while True:
                if self._arms_available(obs):
                    try:
                        step = inner.send(select(obs, inner.signature))
                    except StopIteration as end:
                        return end.value
                    obs = yield step
                else:
                    obs = yield Step({}, At(obs[OBS.TIME_NS] + self.MILLISECOND_NS))

    def to_spec(self) -> dict[str, Any]:
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION}


CHUNKED_SCHEDULE = 'chunked_schedule'


class WithTraining(Codec):
    """Expose an independent training transform through the legacy codec interface.

    **TODO: TEMPORARY ADAPTER — MUST BE REMOVED.**
    Migrate remaining vendor presets and training consumers to independent recipes, following GR00T.
    Then delete this adapter together with Codec.training_encoder, its composition and apply_codec.
    """

    def __init__(self, inference: Codec, training: EpisodeTransform):
        self._inference = inference
        self._training = training

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return self._inference.capabilities(parent)

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        return self._inference.signature(parent, child)

    def encode(self, data):
        return self._inference.encode(data)

    def decode(self, data):
        return self._inference.decode(data)

    def meta(self):
        return self._inference.meta()

    @property
    def _encode_depends_on_previous(self):
        return self._inference._encode_depends_on_previous

    @property
    def training_encoder(self):
        return self._training

    def to_spec(self):
        return self._inference.to_spec()


def pack_observation_fields_v1(layout: dict[str, Any], *, unsqueeze_dims: int = 0) -> dict[str, Any]:
    """Translate literal input field names into source paths for input-only packing."""

    def paths(group: dict[str, Any]) -> dict[str, Any]:
        result = {}
        for name, source in group.items():
            if not isinstance(name, str) or not isinstance(source, (str, dict)):
                raise ValueError('Layout entries must have string keys and contain input key names or dictionaries')
            result[name] = paths(source) if isinstance(source, dict) else [source]
        return result

    return component(PackFields.WIRE_NAME, version=1, encode_layout=paths(layout), unsqueeze_dims=unsqueeze_dims)


def unpack_action_chunk_v1(fields: dict[str, list[str | int]], *, squeeze_dims: int = 0) -> dict[str, Any]:
    """Translate prediction selection and chunk splitting into independent operations."""
    if not fields or any(
        not isinstance(name, str) or not isinstance(path, (list, tuple)) for name, path in fields.items()
    ):
        raise ValueError('Prediction fields require a non-empty mapping of source paths')
    return sequence(
        component(SplitActionChunk.WIRE_NAME, version=1),
        component(PackFields.WIRE_NAME, version=1, decode_layout=fields, squeeze_dims=squeeze_dims),
    )


def restrict_image_size_v1(
    width: int = 640, height: int = 640, resample: str = Resample.BILINEAR.value
) -> dict[str, Any]:
    """Translate shrink-only image bounds, including their published defaults."""
    return component(
        TransformImages.WIRE_NAME, version=1, width=width, height=height, mode=ResizeMode.BOUND.value, resample=resample
    )


class ObservationCodecV1(Codec):
    """Decode the combined state/image observation schema published as version 1."""

    WIRE_NAME = 'observation_codec'

    def __init__(
        self,
        state: dict[str, dict[str, int]],
        images: dict[str, tuple[str, tuple[int, int]]],
        task_field: str = TASK_FIELD,
    ):
        self._state = StateObservationCodec(state, task_field)
        self._image_configs = images
        self._images = image_observation(images)
        self._state_names = tuple(state)
        self._task_field = task_field

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return (self._state & self._images).capabilities(parent)

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        return (self._state & self._images).signature(parent, child)

    def encode(self, data: Obs) -> dict[str, Any]:
        # V1 inference gives state precedence over images, and images over the prompt.
        obs = {self._task_field: data[obs_keys.TASK]} if obs_keys.TASK in data else {}
        obs.update(self._images.encode(data))
        state = self._state.encode(data)
        obs.update({name: state[name] for name in self._state_names})
        return obs

    @property
    def training_encoder(self):
        # V1 training gives the task column precedence over images, and images over state.
        return (
            Derive(meta=None, **{TASK_FIELD: Get(obs_keys.TASK, '')})
            & training.image_observation(self._image_configs)
            & self._state.training_encoder
        )

    def to_spec(self):
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {
                **self._state.to_spec()[ARGS],
                'images': {name: [source, list(size)] for name, (source, size) in self._image_configs.items()},
            },
        }


def chunked_schedule_v3(
    fps: float,
    horizon_sec: float | None = None,
    record_stats: bool = True,
    inference_lead: float | dict[str, Any] = 0.0,
    replan_on_error: bool = True,
) -> dict[str, Any]:
    """Translate the combined scheduler and player into separate components."""
    return sequence(
        component(TrajectoryPlayer.WIRE_NAME, version=1, record_stats=record_stats, replan_on_error=replan_on_error),
        ChunkedSchedule(fps, horizon_sec, DurationEstimate.from_spec(inference_lead)).to_spec(),
    )


def chunked_schedule_v2(
    fps: float,
    horizon_sec: float | None = None,
    record_stats: bool = True,
    inference_lead: float | dict[str, Any] = 0.0,
) -> dict[str, Any]:
    """Translate the scheduler that keeps its pending commands after an execution error."""
    return chunked_schedule_v3(fps, horizon_sec, record_stats, inference_lead, replan_on_error=False)


class RTCScheduleV1(Policy):
    """Play RTC predictions and supply the latency fields expected by published v1 recipes."""

    WIRE_NAME = 'rtc_schedule'
    WIRE_VERSION = 1
    ESTIMATED_LATENCY_SEC = 'estimated_latency_sec'
    MEASURED_LATENCY_SEC = 'measured_latency_sec'

    def __init__(self, fps: float, call_after_sec: float, latency_estimate: float | dict[str, Any]):
        self._fps = fps
        self._call_after_sec = call_after_sec
        self._latency_estimate = DurationEstimate.from_spec(latency_estimate)
        self._schedule = Sequential(
            TrajectoryPlayer(plan_key=policy_keys.PLAN, record_stats=False, replan_on_error=False),
            RTCSchedule(fps, call_after_sec, ConstantDuration()),
        )

    @telemetry.instrument(profile=telemetry.Level.STEP)
    def run(self, runtime: Runtime, capabilities: Capabilities, infer: Callable[[Obs], Any]) -> PolicyGenerator:
        duration = self._latency_estimate.run()
        measured: float | None = None
        estimated = 0.0

        def infer_v1(obs: Obs) -> Any:
            nonlocal measured, estimated
            for timing in obs[policy_keys.CALL_TIMINGS]:
                estimated = duration.update(timing[policy_keys.ELAPSED_SEC])
                measured = timing[policy_keys.ELAPSED_SEC]
            return infer(
                OverlayMapping(
                    obs,
                    add={self.MEASURED_LATENCY_SEC: measured, self.ESTIMATED_LATENCY_SEC: estimated},
                    remove=(policy_keys.CALL_ID, policy_keys.CALL_TIMINGS),
                )
            )

        return (yield from self._schedule.run(runtime, capabilities, infer_v1))

    def meta(self) -> dict[str, Any]:
        return self._schedule.meta()

    def to_spec(self) -> dict[str, Any]:
        return component(
            self.WIRE_NAME,
            version=self.WIRE_VERSION,
            fps=self._fps,
            call_after_sec=self._call_after_sec,
            latency_estimate=self._latency_estimate.to_spec(),
        )
