"""LeRobot codecs (observation encoder | action decoder pairs)."""

from functools import reduce
from operator import and_

import configuronic as cfn
import numpy as np
from eval_vocabulary.timeline import recording_timeline

from positronic import keys
from positronic.cfg import codecs
from positronic.dataset import transforms
from positronic.dataset.episode import Episode
from positronic.dataset.signal import Signal
from positronic.dataset.transforms.episode import Derive
from positronic.drivers.roboarm.models import EEFrame
from positronic.policy.codecs import (
    ACTION,
    LEROBOT_FEATURES,
    AbsolutePositionAction,
    BinarizeGripInference,
    BinarizeGripTraining,
    ChangeEEFrame,
    Codec,
    FlipGrip,
    Metadata,
    lerobot_action,
)
from positronic.policy.keys import ACTION_FPS


class PackedPoseAction(Codec):
    """The one ``action`` vector of an ACT checkpoint for several arms: the ``AbsolutePositionAction`` of each arm of
    ``arms``, in that order."""

    def __init__(self, arms: tuple[str | None, ...]):
        self._fields = tuple(keys.arm_channel(ACTION, arm) for arm in arms)
        self._arms = reduce(and_, (AbsolutePositionAction(channel_suffix=arm) for arm in arms))

    def _decode_single(self, data: dict) -> dict:
        if not data:
            return {}
        parts = np.split(np.asarray(data[ACTION]), len(self._fields))
        return self._arms.decode(dict(zip(self._fields, parts, strict=True)))

    def _encode_episode(self, episode: Episode) -> Signal[np.ndarray]:
        arms = self._arms.training_encoder(episode)
        parts = [arms[name] for name in self._fields]
        timeline = recording_timeline(tuple(name for part in parts for name in part.timelines))
        return transforms.concat(*parts, dtype=np.float32, timelines=(timeline,))

    @property
    def training_encoder(self):
        features = self._arms.training_encoder.meta[LEROBOT_FEATURES]
        width = sum(features[name]['shape'][0] for name in self._fields)
        return Derive(meta={LEROBOT_FEATURES: {ACTION: lerobot_action(width)}}, **{ACTION: self._encode_episode})


ee = codecs.compose.override(obs=codecs.eepose_obs, action=codecs.absolute_pos_action)
phail_v1 = ee.override(action=codecs.phail_v1_execution.override(action=codecs.absolute_pos_action))
joints = ee.override(obs=codecs.joints_obs)

# The two-arm YAM: the pose and the grip of each arm, left arm first, and the exterior camera and the wrist camera of
# each arm.
bimanual_eepose_obs = codecs.eepose_grip_obs.override(
    state_features={
        name: width
        for arm in keys.BIMANUAL_ARMS
        for name, width in (
            (f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}', 7),
            (keys.arm_channel(keys.GRIP, arm), 1),
        )
    },
    image_mappings={
        'observation.images.exterior': keys.EXTERIOR_IMAGE,
        'observation.images.wrist_left': keys.WRIST_LEFT_IMAGE,
        'observation.images.wrist_right': keys.WRIST_RIGHT_IMAGE,
    },
)
# The two-arm YAM: the pose and the grip command of each arm, left arm first.
bimanual_pos_action = cfn.Config(PackedPoseAction, arms=keys.BIMANUAL_ARMS)


@cfn.config(obs=bimanual_eepose_obs, action=bimanual_pos_action, binarize_grip=None, flip_grip=False, ee_frame=None)
def compose_bimanual_data(
    obs: Codec, action: Codec, binarize_grip: tuple[str, ...] | None, flip_grip: bool, ee_frame: EEFrame | None
) -> Codec:
    """``codecs.compose_data`` for the two-arm YAM: the frame change and the grip conversions act on each arm."""
    result = obs & action
    if ee_frame is not None:
        poses = tuple(
            name
            for arm in keys.BIMANUAL_ARMS
            for name in (
                f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}',
                f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.POSE_SUFFIX}',
                keys.arm_channel(keys.ROBOT_COMMAND, arm),
            )
        )
        result = ChangeEEFrame(ee_frame, poses) | result
    if flip_grip:
        result = FlipGrip(keys.BIMANUAL_ARMS) | result
    if binarize_grip:
        for arm in keys.BIMANUAL_ARMS:
            result = BinarizeGripInference(key=keys.arm_channel(keys.TARGET_GRIP, arm)) | result
        result = BinarizeGripTraining(binarize_grip) | result
    return result


@cfn.config(
    obs=bimanual_eepose_obs,
    action=bimanual_pos_action,
    training_fps=15.0,
    binarize_grip=None,
    flip_grip=False,
    ee_frame=None,
)
def ee_bimanual(
    obs: Codec,
    action: Codec,
    training_fps: float,
    binarize_grip: tuple[str, ...] | None,
    flip_grip: bool,
    ee_frame: EEFrame | None,
) -> Codec:
    """The two-arm YAM codec, with the sampling cadence recorded in training metadata."""
    data = compose_bimanual_data(
        obs=obs, action=action, binarize_grip=binarize_grip, flip_grip=flip_grip, ee_frame=ee_frame
    )
    return Metadata({ACTION_FPS: training_fps}) | data


# Trajectory variants: use actual robot trajectory as action target instead of commanded targets
ee_traj = ee.override(action=codecs.traj_ee_action, binarize_grip=(keys.GRIP,))

# Pure joint-based trajectory variant (no commanded joint targets in recordings)
joints_traj = codecs.compose.override(
    obs=codecs.joints_obs,
    action=codecs.absolute_joints_action.override(tgt_joints_key=keys.JOINTS, tgt_grip_key=keys.GRIP),
    binarize_grip=(keys.GRIP,),
)

# IK variants: reconstruct joint targets from recorded EE targets via IK
joints_ik = ee.override(obs=codecs.joints_obs, action=codecs.ik_joints_action)
joints_ik_sim = joints_ik.override(**{'action.solver': 'lm'})
