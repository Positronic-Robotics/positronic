"""Training recipes for openpi datasets."""

from functools import partial

import configuronic as cfn
import numpy as np
from eval_vocabulary.timeline import recording_timeline

from positronic import keys
from positronic.dataset import transforms as tf
from positronic.dataset.episode import Episode
from positronic.dataset.time import Time
from positronic.dataset.transforms.episode import Derive, EpisodeTransform, Get, Group
from positronic.drivers.roboarm.models import BIMANUAL_YAM_JOINTS_GRIP_WIDTH
from positronic.policy import training
from positronic.policy.codecs import ACTION, LEROBOT_FEATURES, lerobot_vector
from positronic.policy.keys import ACTION_FPS

STATE = 'observation.state'
TOP_IMAGE = 'observation.images.top'
LEFT_WRIST_IMAGE = 'observation.images.left_wrist'
RIGHT_WRIST_IMAGE = 'observation.images.right_wrist'


def _gripper_width(grip):
    """The ABC gripper value of a grip: 1 is open there, and 0 is open in a recording."""
    return 1.0 - np.asarray(grip, dtype=np.float32).reshape(-1, 1)


def _bimanual_vector(joints: str, grip: str, episode: Episode):
    """Per arm, left first: the joints of the arm and then its gripper width."""
    parts = []
    for arm in keys.BIMANUAL_ARMS:
        parts += [
            episode[keys.arm_signal(joints, arm)],
            tf.Elementwise(episode[keys.arm_signal(grip, arm)], _gripper_width),
        ]
    timeline = recording_timeline({name for part in parts for name in part.timelines})
    return tf.concat(*parts, timelines=(timeline,), dtype=np.float32)


def _next_setpoint(step_ns: int, episode: Episode):
    setpoint = _bimanual_vector(
        f'{keys.ROBOT_SETPOINT}{keys.JOINTS_SUFFIX}', f'{keys.ROBOT_SETPOINT}{keys.GRIP_SUFFIX}', episode
    )
    return tf.TimeOffsets(setpoint, Time(**{recording_timeline(setpoint.timelines): step_ns}))


@cfn.config(fps=30, image_size=(224, 224), still_tolerance=0.01)
def yam_abc(fps: int, image_size: tuple[int, int], still_tolerance: float) -> EpisodeTransform:
    """Lay out a bimanual YAM recording as an episode of the ABC-130k dataset.

    The action of a frame is the setpoint that the drivers hold one frame later. The setpoint of the frame itself is
    a command that the arms already have, and a loader reads it as the action of the frame before.

    The still time before the first motion and after the last one is cut. ``still_tolerance`` is in radians for a
    joint, and in fractions of the full width for a gripper.
    """
    cameras = {
        TOP_IMAGE: keys.EXTERIOR_IMAGE,
        LEFT_WRIST_IMAGE: keys.WRIST_LEFT_IMAGE,
        RIGHT_WRIST_IMAGE: keys.WRIST_RIGHT_IMAGE,
    }
    vectors = Derive(
        meta={
            ACTION_FPS: fps,
            LEROBOT_FEATURES: {
                STATE: lerobot_vector(BIMANUAL_YAM_JOINTS_GRIP_WIDTH),
                ACTION: lerobot_vector(BIMANUAL_YAM_JOINTS_GRIP_WIDTH),
            },
        },
        **{
            STATE: partial(_bimanual_vector, keys.JOINTS, keys.GRIP),
            ACTION: partial(_next_setpoint, round(1e9 / fps)),
            keys.TASK: Get(keys.TASK, ''),
        },
    )
    images = training.image_observation({name: (key, image_size) for name, key in cameras.items()})
    return Group(vectors, images) | training.TrimStillEnds(ACTION, still_tolerance)
