from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from positronic_model_server.spec import ARGS, NAME, VERSION

from positronic import keys as obs_keys
from positronic.dataset.transforms import Elementwise
from positronic.dataset.transforms.episode import Derive, EpisodeTransform, Group, Identity

from .base import Codec, CommandsPathCodec


class BinarizeGripTraining(Codec):
    """Binarize grip signals in training data.

    Overrides the specified episode signals with thresholded values (> threshold → 1.0,
    else 0.0) so the model learns to predict binary grip. Compose to the left of
    obs/action codecs::

        BinarizeGripTraining(('grip', 'target_grip')) | BinarizeGripInference() | obs & action
    """

    WIRE_NAME = 'binarize_grip_training'

    def __init__(self, keys: tuple[str, ...], threshold: float = 0.5):
        self._keys = keys
        self._threshold = threshold

    def encode(self, data):
        return data

    def _decode_single(self, data: dict) -> dict:
        return data

    @property
    def training_encoder(self) -> EpisodeTransform:
        threshold = self._threshold

        def _binarize_signal(key):
            def _derive(episode):
                return Elementwise(
                    episode[key], lambda v: (np.asarray(v, dtype=np.float32) > threshold).astype(np.float32)
                )

            return _derive

        transforms = {k: _binarize_signal(k) for k in self._keys}
        return Group(Derive(meta=None, **transforms), Identity())

    def to_spec(self):
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {'keys': list(self._keys), 'threshold': self._threshold},
        }


class BinarizeGripInference(Codec):
    """Threshold grip in decoded actions at inference time: a grip above ``threshold`` becomes 1.0, and one at or
    below it becomes 0.0. With ``close_only``, a grip at or below ``threshold`` stays as it is.

    ``close_only`` publishes version 2; without it the codec publishes version 1. Compose to the left of action
    codecs so it runs after action decoding::

        BinarizeGripInference() | obs & action
    """

    WIRE_NAME = 'binarize_grip_inference'
    WIRE_VERSION = 2
    BINARY_VERSION = 1

    def __init__(self, threshold: float = 0.5, key: str = obs_keys.TARGET_GRIP, close_only: bool = False):
        self._threshold = threshold
        self._key = key
        self._close_only = close_only

    def encode(self, data):
        return data

    @property
    def training_encoder(self) -> EpisodeTransform:
        return Identity()

    def _decode_single(self, data: dict) -> dict:
        if self._key not in data:
            return data
        if data[self._key] > self._threshold:
            return {**data, self._key: 1.0}
        return data if self._close_only else {**data, self._key: 0.0}

    def to_spec(self):
        args = {'threshold': self._threshold, 'key': self._key}
        if not self._close_only:
            return {NAME: self.WIRE_NAME, VERSION: self.BINARY_VERSION, ARGS: args}
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: args | {'close_only': True}}


class FlipGrip(CommandsPathCodec):
    """Serve a model whose gripper speaks an aperture (1 = open) on positronic's 1 = closed wire: flips ``grip``
    entering the model and ``target_grip`` leaving it.

    With ``arms`` it flips ``grip.{arm}`` and ``target_grip.{arm}`` of each arm named. With ``commands_path`` it also
    flips ``target_grip`` in each executed command sent back to the model, such as an RTC prefix. Either argument
    publishes version 2; with neither it publishes version 1. Compose to the left of obs/action codecs::

        FlipGrip() | obs & action
    """

    WIRE_NAME = 'flip_grip'
    WIRE_VERSION = 2
    ONE_ARM_VERSION = 1

    def __init__(self, arms: Sequence[str] | None = None, *, commands_path: tuple[str | int, ...] | None = None):
        super().__init__(commands_path)
        self._arms = None if arms is None else tuple(arms)
        names = (None,) if self._arms is None else self._arms
        self._grips = tuple(obs_keys.arm_channel(obs_keys.GRIP, arm) for arm in names)
        self._target_grips = tuple(obs_keys.arm_channel(obs_keys.TARGET_GRIP, arm) for arm in names)

    def _flip_target_grips(self, values: Mapping[str, Any]) -> dict[str, Any]:
        return {**values, **{key: 1.0 - values[key] for key in self._target_grips if key in values}}

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, Any]:
        return self._flip_target_grips(values)

    def encode(self, data):
        # ``data`` belongs to the caller, so the flip goes on a copy.
        flipped = {key: 1.0 - data[key] for key in self._grips if key in data} | super().encode(data)
        return {**data, **flipped} if flipped else data

    @property
    def training_encoder(self) -> EpisodeTransform:
        return Identity()

    def _decode_single(self, data: dict) -> dict:
        return self._flip_target_grips(data)

    def to_spec(self):
        if self._arms is None and self._commands_path is None:
            return {NAME: self.WIRE_NAME, VERSION: self.ONE_ARM_VERSION}
        args = {} if self._arms is None else {'arms': list(self._arms)}
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: args | self._commands_path_args()}


class GripOpening(Codec):
    """Serve a model whose gripper speaks the opening of its fingers in metres, 0 when closed and ``travel`` when
    open, on positronic's 1 = closed grip.

    ``grip.{arm}`` of each arm in ``arms`` enters the model as ``travel * (1 - grip)``, and ``target_grip.{arm}``
    leaves it as ``1 - opening / travel``, clipped to 0..1. Training writes both signals as openings. Compose to the
    left of obs/action codecs::

        GripOpening(0.04, keys.BIMANUAL_ARMS) | obs & action
    """

    WIRE_NAME = 'grip_opening'

    def __init__(self, travel: float, arms: Sequence[str]):
        if not travel > 0:
            raise ValueError(f'travel must be positive, got {travel}')
        self._travel = float(travel)
        self._arms = tuple(arms)
        self._grips = tuple(obs_keys.arm_channel(obs_keys.GRIP, arm) for arm in self._arms)
        self._target_grips = tuple(obs_keys.arm_channel(obs_keys.TARGET_GRIP, arm) for arm in self._arms)

    def _opening(self, grip: Any) -> np.ndarray:
        return self._travel * (1.0 - np.asarray(grip, dtype=np.float32))

    def encode(self, data: dict) -> dict:
        # ``data`` belongs to the caller, so the change goes on a copy.
        return {**data, **{key: self._opening(data[key]) for key in self._grips if key in data}}

    def _decode_single(self, data: dict) -> dict:
        present = (key for key in self._target_grips if key in data)
        return {**data, **{key: float(np.clip(1.0 - data[key] / self._travel, 0.0, 1.0)) for key in present}}

    @property
    def training_encoder(self) -> EpisodeTransform:
        def opening_of(key: str):
            return lambda episode: Elementwise(episode[key], self._opening)

        signals = {key: opening_of(key) for key in (*self._grips, *self._target_grips)}
        return Group(Derive(meta=None, **signals), Identity())

    def to_spec(self):
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {'travel': self._travel, 'arms': list(self._arms)},
        }
