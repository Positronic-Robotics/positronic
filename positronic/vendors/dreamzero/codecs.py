"""DreamZero codecs: observation encoder + action decoder for roboarena format."""

from functools import partial
from typing import Any

import configuronic as cfn
import numpy as np
from eval_vocabulary.timeline import recording_timeline

from positronic import keys
from positronic.cfg import codecs
from positronic.dataset import Signal, transforms
from positronic.dataset.episode import Episode
from positronic.dataset.transforms import image
from positronic.dataset.transforms.episode import Derive, Get
from positronic.drivers.roboarm.ik import SOLVERS
from positronic.policy.base import Capabilities, Obs, Signature
from positronic.policy.codecs import (
    ACTION,
    GR00T_MODALITY,
    LEROBOT_FEATURES,
    Codec,
    lerobot_action,
    lerobot_image,
    lerobot_vector,
)
from positronic.policy.codecs.action import AbsoluteJointsAction, IKJointsAction
from positronic.policy.needs import observations_entry
from positronic.vendors.dreamzero import roboarena

IMAGE_WIDTH = 320
IMAGE_HEIGHT = 176


def _reshape_grip(values):
    return np.asarray(values, dtype=np.float32).reshape(-1, 1)


class DreamZeroObservationCodec(Codec):
    """Observation encoder for DreamZero's roboarena inference format.

    For training (training_encoder): outputs flat LeRobot keys (state.joint_position,
    state.gripper_position, video columns).
    For inference (encode): outputs roboarena keys (observation/joint_position, etc.)
    with images resized to 320x176. ``meta`` states the cameras as needs.
    """

    def __init__(
        self,
        wrist_camera: str = keys.WRIST_IMAGE,
        exterior_camera_1: str = keys.EXTERIOR_IMAGE,
        exterior_camera_2: str | None = None,
        image_size: tuple[int, int] = (IMAGE_WIDTH, IMAGE_HEIGHT),
    ):
        self._wrist_camera = wrist_camera
        self._exterior_camera_1 = exterior_camera_1
        self._exterior_camera_2 = exterior_camera_2 if exterior_camera_2 is not None else exterior_camera_1
        self._image_size = image_size

        w, h = image_size
        self._derive_transforms = {
            'state.joint_position': self._derive_joint_position,
            'state.gripper_position': self._derive_gripper_position,
            'video.wrist_image_left': partial(self._derive_image, wrist_camera),
            'video.exterior_image_1_left': partial(self._derive_image, exterior_camera_1),
            'video.exterior_image_2_left': partial(self._derive_image, self._exterior_camera_2),
            keys.TASK: Get(keys.TASK, ''),
        }

        self._training_meta = {
            LEROBOT_FEATURES: {
                'state.joint_position': lerobot_vector(7),
                'state.gripper_position': lerobot_vector(1),
                'video.wrist_image_left': lerobot_image(w, h),
                'video.exterior_image_1_left': lerobot_image(w, h),
                'video.exterior_image_2_left': lerobot_image(w, h),
            },
            GR00T_MODALITY: {
                'state': {
                    'joint_position': {'start': 0, 'end': 7, 'original_key': 'state.joint_position'},
                    'gripper_position': {'start': 0, 'end': 1, 'original_key': 'state.gripper_position'},
                },
                'video': {
                    'wrist_image_left': {'original_key': 'video.wrist_image_left'},
                    'exterior_image_1_left': {'original_key': 'video.exterior_image_1_left'},
                    'exterior_image_2_left': {'original_key': 'video.exterior_image_2_left'},
                },
                'annotation': {
                    'language.language_instruction': {'original_key': 'task_index'},
                    'language.language_instruction_2': {'original_key': 'task_index'},
                    'language.language_instruction_3': {'original_key': 'task_index'},
                },
            },
        }

    def _derive_joint_position(self, episode: Episode) -> Signal[Any]:
        return transforms.astype(episode[keys.JOINTS], np.float32)

    def _derive_gripper_position(self, episode: Episode) -> Signal[Any]:
        return transforms.Elementwise(episode[keys.GRIP], _reshape_grip)

    def _derive_image(self, input_key: str, episode: Episode) -> Signal[Any]:
        w, h = self._image_size
        return image.resize_with_pad(w, h, signal=episode[input_key])

    def _encode_image(self, input_key: str, inputs: Obs) -> np.ndarray:
        w, h = self._image_size
        frame = inputs.get(input_key)
        if frame is None:
            return np.zeros((h, w, 3), dtype=np.uint8)
        frame = np.asarray(frame)
        if frame.ndim == 4:
            return np.stack([image.resize_with_pad_per_frame(w, h, image.Resample.BILINEAR, f) for f in frame])
        return image.resize_with_pad_per_frame(w, h, image.Resample.BILINEAR, frame)

    def capabilities(self, parent: Capabilities) -> Capabilities:
        names = {
            roboarena.JOINT_POSITION,
            roboarena.GRIPPER_POSITION,
            roboarena.WRIST_IMAGE,
            roboarena.exterior_image(0),
            roboarena.exterior_image(1),
        }
        if keys.TASK in parent.observations:
            names.add(roboarena.PROMPT)
        return Capabilities(frozenset(names))

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        return Signature(
            required=(keys.JOINTS, keys.GRIP),
            optional=(keys.TASK, self._wrist_camera, self._exterior_camera_1, self._exterior_camera_2),
        )

    def encode(self, inputs: Obs) -> dict[str, Any]:
        joint_pos = np.asarray(inputs[keys.JOINTS], dtype=np.float32).reshape(-1)
        grip = np.asarray(inputs[keys.GRIP], dtype=np.float32).reshape(-1)

        obs = {
            roboarena.JOINT_POSITION: joint_pos,
            roboarena.GRIPPER_POSITION: grip,
            roboarena.WRIST_IMAGE: self._encode_image(self._wrist_camera, inputs),
            roboarena.exterior_image(0): self._encode_image(self._exterior_camera_1, inputs),
            roboarena.exterior_image(1): self._encode_image(self._exterior_camera_2, inputs),
        }

        if keys.TASK in inputs:
            obs[roboarena.PROMPT] = inputs[keys.TASK]

        return obs

    def meta(self) -> dict[str, Any]:
        return observations_entry((self._wrist_camera, self._exterior_camera_1, self._exterior_camera_2))

    @property
    def training_encoder(self):
        return Derive(meta=self._training_meta, **self._derive_transforms)


class DreamZeroActionCodec(Codec):
    """Action codec for DreamZero: GR00T-style split signals for training,
    flat action vector decoding for inference.

    Training: derives ``action.joint_position`` and ``action.gripper_position``
    as separate dataset columns with ``gr00t_modality.action`` metadata.
    Inference: decodes flat ``(num_joints+1,)`` action vector into
    ``JointPosition`` command + ``target_grip``.
    """

    def __init__(self, tgt_joints_key: str, tgt_grip_key: str, num_joints: int = 7):
        self._tgt_joints_key = tgt_joints_key
        self._tgt_grip_key = tgt_grip_key
        self._num_joints = num_joints
        self._decoder = AbsoluteJointsAction(tgt_joints_key, tgt_grip_key, num_joints)

        self._training_meta = {
            LEROBOT_FEATURES: {
                ACTION: lerobot_action(num_joints + 1),
                'action.joint_position': lerobot_vector(num_joints),
                'action.gripper_position': lerobot_vector(1),
            },
            GR00T_MODALITY: {
                ACTION: {
                    'joint_position': {'start': 0, 'end': num_joints, 'original_key': 'action.joint_position'},
                    'gripper_position': {'start': 0, 'end': 1, 'original_key': 'action.gripper_position'},
                }
            },
        }

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        return Signature()

    def _derive_action_joints(self, episode: Episode) -> Signal[Any]:
        return transforms.astype(episode[self._tgt_joints_key], np.float32)

    def _derive_action_grip(self, episode: Episode) -> Signal[Any]:
        return transforms.Elementwise(episode[self._tgt_grip_key], _reshape_grip)

    def _encode_action(self, episode: Episode):
        joints, grip = episode[self._tgt_joints_key], episode[self._tgt_grip_key]
        timeline = recording_timeline(joints.timelines + grip.timelines)
        return transforms.concat(joints, grip, timelines=(timeline,), dtype=np.float32)

    def _decode_single(self, data: dict) -> dict:
        return self._decoder.decode(data)

    @property
    def training_encoder(self):
        return Derive(
            meta=self._training_meta,
            **{
                ACTION: self._encode_action,
                'action.joint_position': self._derive_action_joints,
                'action.gripper_position': self._derive_action_grip,
            },
        )


@cfn.config(
    wrist_camera=keys.WRIST_IMAGE,
    exterior_camera_1=keys.EXTERIOR_IMAGE,
    exterior_camera_2=None,
    image_size=(IMAGE_WIDTH, IMAGE_HEIGHT),
)
def dreamzero_obs(
    wrist_camera: str, exterior_camera_1: str, exterior_camera_2: str | None, image_size: tuple[int, int]
):
    """DreamZero observation codec (3 cameras + joint state)."""
    return DreamZeroObservationCodec(
        wrist_camera=wrist_camera,
        exterior_camera_1=exterior_camera_1,
        exterior_camera_2=exterior_camera_2,
        image_size=tuple(image_size),
    )


@cfn.config(num_joints=7)
def dreamzero_action(tgt_joints_key: str, tgt_grip_key: str, num_joints: int):
    """DreamZero action codec (GR00T split signals + flat inference decode)."""
    return DreamZeroActionCodec(tgt_joints_key=tgt_joints_key, tgt_grip_key=tgt_grip_key, num_joints=num_joints)


_action = dreamzero_action.override(tgt_joints_key=keys.TARGET_JOINTS, tgt_grip_key=keys.TARGET_GRIP)
joints = codecs.compose.override(obs=dreamzero_obs, action=_action, training_fps=15.0)
phail_v1 = joints.override(action=codecs.phail_v1_execution.override(action=_action))

# The pretrained DROID model (wan2.1) asserts exactly 320x180 frames; the wan2.2 fine-tunes resize the
# 176-tall codec output at load, so only the DROID-serving codec needs the taller image.
DROID_FPS = 15.0
droid = codecs.compose.override(
    obs=dreamzero_obs.override(image_size=(IMAGE_WIDTH, 180)),
    action=codecs.droid_execution.override(action=_action),
    training_fps=DROID_FPS,
)
droid_3cam = droid.override(**{'obs.exterior_camera_2': keys.EXTERIOR_IMAGE_2})

_traj_action = dreamzero_action.override(tgt_joints_key=keys.JOINTS, tgt_grip_key=keys.GRIP)
joints_traj = codecs.compose.override(obs=dreamzero_obs, action=_traj_action, training_fps=15.0)

# IK variants: reconstruct joint targets from recorded EE targets via IK


@cfn.config(solver='dls_limits')
def _ik_dreamzero_action(solver: str):
    """IK signal derivation composed with DreamZero action codec."""
    ik = IKJointsAction(solver_cls=SOLVERS[solver])
    return ik | DreamZeroActionCodec(tgt_joints_key=keys.TARGET_JOINTS, tgt_grip_key=keys.TARGET_GRIP)


joints_ik = codecs.compose.override(obs=dreamzero_obs, action=_ik_dreamzero_action, training_fps=15.0)
joints_ik_sim = joints_ik.override(**{'action.solver': 'lm'})
