from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from positronic_model_server.spec import ARGS, NAME, VERSION

from positronic import keys as obs_keys
from positronic.dataset.transforms import Elementwise
from positronic.dataset.transforms.episode import Derive, EpisodeTransform, Group, Identity
from positronic.policy.base import Capabilities, Obs, Signature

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

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return parent

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        return child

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

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return parent

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        return child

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

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return parent

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        return child

    def encode(self, data: Obs) -> Obs:
        flipped = {key: 1.0 - data[key] for key in self._grips if key in data}
        flipped.update(super().encode(data))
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
