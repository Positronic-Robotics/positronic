"""OpenPI codecs (observation encoder + action decoder pairs).

OpenPI has different key format expectations for training vs inference:

- **Training (LeRobot format)**: Dot-separated keys like `observation.state`, `observation.images.left`.
  This is what LeRobot datasets use and what OpenPI training code consumes.

- **Inference (OpenPI format)**: Slash-separated keys like `observation/state`, `observation/image`.
  This is what OpenPI's policy classes (e.g., `positronic_policy.py`) expect at inference time.

The ordinary observation presets compose shared state/image conversion with inference field renaming.
Their training encoders retain the LeRobot dataset columns.

Note: `droid` codec is inference-only, designed to work with pretrained DROID models.
"""

from typing import Any

import configuronic as cfn
import numpy as np

from positronic import geom, keys
from positronic.cfg import codecs
from positronic.dataset.transforms import image
from positronic.policy.base import Capabilities, Obs, Signature
from positronic.policy.codecs import CartesianDeltaAction, Codec, Metadata, SelectObservationFields
from positronic.policy.codecs.observation import TASK_FIELD, RenameObservationFields
from positronic.policy.needs import observations_entry
from positronic.vendors import openpi


@cfn.config(
    state_features={keys.EE_POSE: 7, keys.GRIP: 1},
    exterior_camera=keys.EXTERIOR_IMAGE,
    wrist_camera=keys.WRIST_IMAGE,
    image_size=(224, 224),
)
def observation(state_features: dict[str, int], exterior_camera: str, wrist_camera: str, image_size: tuple[int, int]):
    """General OpenPI observation encoder with configurable state features."""
    return codecs.observation(
        state={openpi.TRAINING_STATE: state_features},
        images={
            openpi.TRAINING_WRIST_IMAGE: (wrist_camera, image_size),
            openpi.TRAINING_IMAGE: (exterior_camera, image_size),
        },
    ) | RenameObservationFields({
        openpi.TRAINING_STATE: openpi.STATE,
        openpi.TRAINING_WRIST_IMAGE: openpi.WRIST_IMAGE,
        openpi.TRAINING_IMAGE: openpi.IMAGE,
        TASK_FIELD: openpi.PROMPT,
    })


ee_obs = observation
ee_joints_obs = observation.override(state_features={keys.EE_POSE: 7, keys.GRIP: 1, keys.JOINTS: 7})


# Pretrained DROID models read joints and gripper as separate observation keys and the language
# prompt under `prompt` (see openpi `droid_policy.DroidInputs`).
droid_obs = codecs.observation.override(
    state={openpi.JOINT_POSITION: {keys.JOINTS: 7}, openpi.GRIPPER_POSITION: {keys.GRIP: 1}},
    images={
        openpi.WRIST_IMAGE_LEFT: (keys.WRIST_IMAGE, (224, 224)),
        openpi.EXTERIOR_IMAGE_LEFT: (keys.EXTERIOR_IMAGE, (224, 224)),
    },
    task_field=openpi.PROMPT,
)

ee = codecs.compose.override(obs=ee_obs, action=codecs.absolute_pos_action)
phail_v1 = ee.override(action=codecs.phail_v1_execution.override(action=codecs.absolute_pos_action))
ee_joints = ee.override(obs=ee_joints_obs)

ee_traj = ee.override(action=codecs.traj_ee_action, binarize_grip=(keys.GRIP,))
ee_joints_traj = ee_joints.override(action=codecs.traj_ee_action, binarize_grip=(keys.GRIP,))

# Pure joint-based trajectory variant (no commanded joint targets in recordings)
joints_obs = observation.override(state_features={keys.JOINTS: 7, keys.GRIP: 1})
joints_traj = codecs.compose.override(
    obs=joints_obs,
    action=codecs.absolute_joints_action.override(tgt_joints_key=keys.JOINTS, tgt_grip_key=keys.GRIP),
    binarize_grip=(keys.GRIP,),
)

joints_ik = codecs.compose.override(obs=joints_obs, action=codecs.ik_joints_action)
joints_ik_sim = joints_ik.override(**{'action.solver': 'lm'})

droid = codecs.compose.override(obs=droid_obs, action=codecs.droid_execution.override(action=codecs.joint_delta_action))

droid_jointpos = codecs.compose.override(obs=droid_obs, action=codecs.droid_jointpos_action, binarize_grip=(keys.GRIP,))


@cfn.config(exterior_camera=keys.EXTERIOR_IMAGE, wrist_camera=keys.WRIST_IMAGE)
def libero_obs(exterior_camera: str, wrist_camera: str):
    """The fields that ``LiberoModelInput`` reads, under positronic's names. ``meta`` states the cameras as needs."""
    fields = {
        keys.EE_POSE: keys.EE_POSE,
        keys.GRIP: keys.GRIP,
        keys.WRIST_IMAGE: wrist_camera,
        keys.EXTERIOR_IMAGE: exterior_camera,
        keys.TASK: keys.TASK,
    }
    cameras = Metadata(observations_entry((wrist_camera, exterior_camera)))
    return cameras | SelectObservationFields(fields, optional=[keys.TASK])


libero_action = cfn.Config(CartesianDeltaAction)

# LIBERO training observations are sampled at 20 Hz.
libero = codecs.compose.override(obs=libero_obs, action=libero_action, training_fps=20.0)


# Constants pi05_libero's training distribution requires that the env's wire observation does not carry
# directly, measured once on a LIBERO box (`validate.py` drives the arm/gripper and prints these to bake):
#   - the env reports the eef orientation in the grip-site frame; openpi trained on robosuite's hand-body
#     `robot0_eef_quat`, a fixed 90°-about-z rotation away;
#   - the env collapses the two Panda finger qpos to a single closure scalar, reconstructed by interpolating
#     between the open (grip=0) and closed (grip=1) finger endpoints.
_GRIP_SITE_TO_HAND = geom.Rotation.from_quat([0.7071068, 0.0, 0.0, 0.7071068])
_GRIPPER_QPOS_OPEN = np.array([0.039683, -0.039682])
_GRIPPER_QPOS_CLOSED = np.array([0.0005, -0.0005])


class LiberoModelInput(Codec):
    """pi05_libero input: 8-dim ``[eef_pos(3), eef_axisangle(3), gripper_qpos(2)]`` + 180°-rotated images.

    Reproduces openpi's LIBERO training preprocessing (openpi ``examples/libero/main.py``): the state packs the
    end-effector position, its orientation as an axis-angle vector in robosuite's hand-body frame, and the two
    Panda finger positions; both cameras are rotated 180°. The env reports the orientation in the grip-site frame
    and the gripper as a single closure scalar, so this rotates into the hand frame (``_GRIP_SITE_TO_HAND``)
    and reconstructs the finger positions. The adapter already flips images vertically, so this adds the
    horizontal flip to complete the 180° rotation.
    """

    def __init__(self, image_size: tuple[int, int] = (224, 224)):
        self._image_size = image_size

    def capabilities(self, parent: Capabilities) -> Capabilities:
        names = {openpi.STATE, openpi.WRIST_IMAGE, openpi.IMAGE}
        if keys.TASK in parent.observations:
            names.add(openpi.PROMPT)
        return Capabilities(frozenset(names))

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        return Signature(
            required=(keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE, keys.EE_POSE, keys.GRIP), optional=(keys.TASK,)
        )

    def encode(self, data: Obs) -> dict[str, Any]:
        model_input = {
            openpi.STATE: self._libero_state(data),
            openpi.WRIST_IMAGE: self._encode_image(data[keys.WRIST_IMAGE]),
            openpi.IMAGE: self._encode_image(data[keys.EXTERIOR_IMAGE]),
        }
        if keys.TASK in data:
            model_input[openpi.PROMPT] = data[keys.TASK]
        return model_input

    def decode(self, data: Any) -> Any:
        return data

    @staticmethod
    def _libero_state(data: Obs) -> np.ndarray:
        ee_pose = np.asarray(data[keys.EE_POSE], dtype=float)
        hand_rot = geom.Rotation.from_quat(ee_pose[3:7]) * _GRIP_SITE_TO_HAND
        # TODO: Verify the quaternion hemisphere against LIBERO's axis-angle convention; as_rotvec is principal.
        quat = np.asarray(hand_rot.to(geom.Rotation.Representation.QUAT))
        canonical = geom.Rotation.from_quat(quat if quat[0] <= 0 else -quat)
        axisangle = np.asarray(canonical.to(geom.Rotation.Representation.ROTVEC)).reshape(3)
        openness = 1.0 - float(data[keys.GRIP])
        gripper_qpos = _GRIPPER_QPOS_CLOSED + openness * (_GRIPPER_QPOS_OPEN - _GRIPPER_QPOS_CLOSED)
        return np.concatenate([ee_pose[:3], axisangle, gripper_qpos]).astype(np.float32)

    def _encode_image(self, frame: Any) -> np.ndarray:
        frame = np.ascontiguousarray(np.asarray(frame)[:, ::-1])
        w, h = self._image_size
        return image.resize_with_pad_per_frame(w, h, image.Resample.BILINEAR, frame)
