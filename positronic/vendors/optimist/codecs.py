"""The server-side codec of Optimist. It encodes a bimanual YAM observation as a sample for `server.py`: the camera
composite and the gripper poses that Optimist's own client makes. It decodes each row of an action chunk as one pose
command and one grip target per arm."""

from dataclasses import dataclass
from enum import StrEnum
from functools import reduce
from operator import and_
from typing import Any

import configuronic as cfn
import cv2
import numpy as np
from PIL import Image

from positronic import geom, keys
from positronic.cfg import codecs
from positronic.drivers.roboarm.models import GRIPPER_SITE, YAM_GRASP_SITE_FRAME, EEFrame
from positronic.policy import keys as policy_keys
from positronic.policy.codecs import AbsolutePositionAction, ChangeEEFrame, Codec, EndCommand
from positronic.policy.codecs.metadata import ACTION
from positronic.utils import check_rgb_frame
from positronic.vendors import optimist
from positronic.vendors.optimist.wire import FPS, bimanual_state

_QUAT = geom.Rotation.Representation.QUAT

# Optimist's gripper axes (x approach, y jaw, z the cross product of the two) in the frame of `GRIPPER_SITE`, whose z
# is the approach axis and whose x is the jaw axis.
_OPTIMIST_AXES = geom.Rotation.from_rotation_matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])


class Rig(StrEnum):
    """The rigs that a session can name."""

    ABC_SIM = 'abc_sim'
    YAM = 'yam'


# The frame of each rig's poses: Optimist's gripper axes at the grasp point of the rig's gripper
# (`yam_kinematics.YAM_GRASP_POINT_IN_FLANGE`). The ABC sim's crank gripper grasps at `GRIPPER_SITE`. The YAM's linear
# gripper (`GripperType.LINEAR_4310`) closes on the wrist axis, at the origin of `YAM_GRASP_SITE_FRAME`.
GRIPPER_FRAMES = {
    Rig.ABC_SIM: EEFrame(site=GRIPPER_SITE, offset=geom.Transform3D(rotation=_OPTIMIST_AXES)),
    Rig.YAM: EEFrame(site=GRIPPER_SITE, offset=geom.Transform3D(YAM_GRASP_SITE_FRAME.translation, _OPTIMIST_AXES)),
}
# The poses that the codec reads and writes, which it moves into the frame of its rig.
POSE_KEYS = tuple(
    key
    for arm in keys.BIMANUAL_ARMS
    for key in (
        keys.arm_signal(keys.EE_POSE, arm),
        keys.arm_signal(keys.TARGET_EE_POSE, arm),
        keys.arm_channel(keys.ROBOT_COMMAND, arm),
    )
)

# Optimist's client resizes each frame to the frame size of its YAM data, (height, width), before it crops it.
SOURCE_SHAPE = (360, 640)
# The composite holds three tiles in a row: top, left wrist, right wrist.
TILE_SHAPE = (192, 256)


class Camera(StrEnum):
    """The cameras of Optimist, in the order of the composite."""

    TOP = 'top'
    LEFT_WRIST = 'left_wrist'
    RIGHT_WRIST = 'right_wrist'


@dataclass(frozen=True)
class CameraCrop:
    """How Optimist's client makes the tile of one camera (`yam_policy.build_composited_observation`).

    The client cuts the window that its training crops hold on average: the aspect ratio of the tile, `scale` of the
    largest such box in the frame, centred across, at `vertical_position` of the free rows (0 at the top). Then it
    resizes the window to the tile.
    """

    key: str
    scale: float
    vertical_position: float

    @property
    def window(self) -> tuple[int, int, int, int]:
        """The window (top, left, height, width) in a frame of `SOURCE_SHAPE`, as Optimist's
        `image_view_config.crop_window_pixels` places it."""
        frame_height, frame_width = SOURCE_SHAPE
        tile_height, tile_width = TILE_SHAPE
        box_height = min(frame_height, frame_width * tile_height / tile_width)
        height = min(frame_height, max(1, round(self.scale * box_height)))
        width = min(frame_width, max(1, round(self.scale * box_height * tile_width / tile_height)))
        return round(self.vertical_position * (frame_height - height)), round((frame_width - width) / 2), height, width

    def tile(self, frame: np.ndarray) -> np.ndarray:
        """The tile of `frame`, as Optimist's client makes it: a bilinear resize to `SOURCE_SHAPE` (Pillow), the
        window, and a bilinear resize to `TILE_SHAPE` with no antialias, which truncates to bytes."""
        source = Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8))
        source = np.asarray(source.resize(SOURCE_SHAPE[::-1], Image.Resampling.BILINEAR))
        top, left, height, width = self.window
        window = source[top : top + height, left : left + width].astype(np.float32)
        tile = cv2.resize(window, TILE_SHAPE[::-1], interpolation=cv2.INTER_LINEAR)
        return np.clip(tile, 0, 255).astype(np.uint8)

    def window_of(self, frame: np.ndarray) -> np.ndarray:
        """The window of `frame` at the frame's own resolution, which Optimist's client shows the checker
        (`client.planner_views`, `video_observation.crop_frame_to_window`)."""
        source_height, source_width = SOURCE_SHAPE
        top, left, height, width = self.window
        # The client states the window in fractions of the source frame, to 5 places.
        top_f, left_f = round(top / source_height, 5), round(left / source_width, 5)
        height_f, width_f = round(height / source_height, 5), round(width / source_width, 5)
        frame_height, frame_width = frame.shape[:2]
        row, column = round(top_f * frame_height), round(left_f * frame_width)
        rows = max(1, min(frame_height - row, round(height_f * frame_height)))
        columns = max(1, min(frame_width - column, round(width_f * frame_width)))
        return frame[row : row + rows, column : column + columns]


# The crops of Optimist's client: it keeps 65 % of the top camera and 95 % of each wrist camera, whose windows sit low,
# toward the gripper (`TRAINING_CROP_SCALES`, `video_observation.mean_camera_crop_window`).
CROPS = {
    Camera.TOP: CameraCrop(keys.EXTERIOR_IMAGE, scale=0.65, vertical_position=0.5),
    Camera.LEFT_WRIST: CameraCrop(keys.WRIST_LEFT_IMAGE, scale=0.95, vertical_position=0.75),
    Camera.RIGHT_WRIST: CameraCrop(keys.WRIST_RIGHT_IMAGE, scale=0.95, vertical_position=0.75),
}


class PromptMode(StrEnum):
    """Where the Now/Next prompt of each chunk comes from."""

    # `Now: <task>.` for the whole episode.
    INSTRUCTION = 'instruction'
    # The steps of the task's graph; a checker model tells when a step is done.
    TASK_GRAPH = 'task_graph'


class OnDone(StrEnum):
    """What a session answers after the task graph ends the episode."""

    # The row that ends the run.
    END = 'end'
    # No new chunk, so the arms hold the last targets until the episode ends by its own rule: a sim scores the episode
    # at its own end.
    HOLD = 'hold'


def gripper_poses(inputs: dict[str, Any]) -> np.ndarray:
    """Optimist's state of the gripper poses in `inputs`. Its opening is 1 for open, where positronic's grip is 1 for
    closed."""
    arms = []
    for arm in keys.BIMANUAL_ARMS:
        pose = geom.Transform3D.from_vector(np.asarray(inputs[keys.arm_signal(keys.EE_POSE, arm)]), _QUAT)
        arms.append((pose, 1.0 - float(inputs[keys.arm_channel(keys.GRIP, arm)])))
    return bimanual_state(arms)


# The columns of each arm in a row of Optimist's actions: the position, the Rot6D (the first two columns of the
# rotation matrix), and the opening.
_ACTION_COLUMNS = {keys.LEFT_ARM: (slice(0, 3), slice(6, 12), 18), keys.RIGHT_ARM: (slice(3, 6), slice(12, 18), 19)}


def commands(actions: np.ndarray) -> list[dict[str, np.ndarray]]:
    """Per row of Optimist's actions, the action of each arm for `AbsolutePositionAction`: the pose as a translation
    and a wxyz quaternion, then the grip (1 = closed)."""
    rows = []
    for row in actions:
        row_commands = {}
        for arm, (position, rot6d, opening) in _ACTION_COLUMNS.items():
            # Positronic's Rot6D holds the first two rows, so it reads Optimist's columns as the inverse rotation.
            pose = geom.Transform3D(row[position], geom.Rotation.from_rot6d(row[rot6d]).inv)
            grip = 1.0 - float(np.clip(row[opening], 0.0, 1.0))
            row_commands[keys.arm_channel(ACTION, arm)] = np.append(pose.as_vector(_QUAT), grip)
        rows.append(row_commands)
    return rows


class OptimistObservationCodec(Codec):
    """Encodes a bimanual YAM observation as one sample for `server.py`.

    The sample holds the composite of the three views, the window of each camera for the checker, the gripper poses,
    the task, and the timing that the client stack adds to each call: the sample time, the call id and the finished
    calls. `mode` and `on_done` go with each sample.
    """

    def __init__(self, mode: PromptMode, on_done: OnDone):
        self._mode = mode
        self._on_done = on_done

    def encode(self, inputs: dict[str, Any]) -> dict[str, Any]:
        frames = {}
        for camera, crop in CROPS.items():
            frames[camera] = np.asarray(inputs[crop.key])
            check_rgb_frame(frames[camera], f"image '{crop.key}'")
        finished = {
            timing[policy_keys.CALL_ID]: timing[policy_keys.ELAPSED_SEC] for timing in inputs[policy_keys.CALL_TIMINGS]
        }
        return {
            optimist.COMPOSITE: np.concatenate([CROPS[camera].tile(frame) for camera, frame in frames.items()], axis=1),
            optimist.FRAMES: {camera: CROPS[camera].window_of(frame) for camera, frame in frames.items()},
            optimist.POSES: gripper_poses(inputs),
            optimist.TASK: inputs[keys.TASK],
            optimist.TIME_NS: int(inputs[policy_keys.OBS_TIME_NS]),
            optimist.CALL_ID: int(inputs[policy_keys.CALL_ID]),
            optimist.FINISHED_CALLS: finished,
            optimist.REPLAN: bool(inputs.get(policy_keys.REPLAN_NOW, False)),
            optimist.MODE: self._mode,
            optimist.ON_DONE: self._on_done,
        }

    @property
    def meta(self) -> dict[str, Any]:
        return {optimist.MODE: self._mode.value, optimist.ON_DONE: self._on_done.value}


# What each rig answers after the task graph is done. The ABC sim scores an episode at its own end, so a policy end
# would lose its verdict.
ON_DONE = {Rig.ABC_SIM: OnDone.HOLD, Rig.YAM: OnDone.END}


@cfn.config(mode=PromptMode.INSTRUCTION)
def yam_bimanual(mode: PromptMode, rig: Rig):
    """The codec of Optimist on the bimanual YAM of `rig`, in `mode`. A decoded row that carries `policy_keys.END` ends
    the run."""
    action = reduce(and_, (AbsolutePositionAction(channel_suffix=arm) for arm in keys.BIMANUAL_ARMS)) & EndCommand()
    observation = OptimistObservationCodec(mode, ON_DONE[rig])
    data = codecs.compose(obs=observation, action=action, training_fps=FPS)
    return ChangeEEFrame(GRIPPER_FRAMES[rig], POSE_KEYS) | data
