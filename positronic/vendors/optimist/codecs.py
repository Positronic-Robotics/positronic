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
from positronic.policy.codecs import AbsolutePositionAction, ChangeEEFrame, Codec
from positronic.policy.codecs.metadata import ACTION
from positronic.utils import check_rgb_frame
from positronic.vendors import optimist
from positronic.vendors.optimist.wire import FPS, arm_states, bimanual_state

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

# Optimist's client resizes each frame to 360 rows before it crops it (`yam_inputs.MOLMO_YAM_SOURCE_FRAME_SIZE`,
# 640x360 for its 16:9 cameras). The codec keeps the aspect of each camera: Optimist's training decodes each camera at
# its own aspect, and cuts windows of the tile's aspect (`camera_crop_geometry` `tile_aspect`).
SOURCE_HEIGHT = 360
# The composite holds three tiles in a row: top, left wrist, right wrist.
TILE_SHAPE = (192, 256)


def source_shape(frame_shape: tuple[int, int]) -> tuple[int, int]:
    """The (height, width) of `SOURCE_HEIGHT` rows with the aspect of a frame of `frame_shape`."""
    height, width = frame_shape
    return SOURCE_HEIGHT, round(SOURCE_HEIGHT * width / height)


class Camera(StrEnum):
    """The cameras of Optimist, in the order of the composite."""

    TOP = 'top'
    LEFT_WRIST = 'left_wrist'
    RIGHT_WRIST = 'right_wrist'


CAMERA_KEYS = {
    Camera.TOP: keys.EXTERIOR_IMAGE,
    Camera.LEFT_WRIST: keys.WRIST_LEFT_IMAGE,
    Camera.RIGHT_WRIST: keys.WRIST_RIGHT_IMAGE,
}


@dataclass(frozen=True)
class CameraCrop:
    """How the codec makes the tile of one camera, as Optimist's client makes it
    (`yam_policy.build_composited_observation`).

    The window has the aspect of the tile and holds `scale` of the largest such box in the frame. It sits at
    `horizontal_position` of the free columns and at `vertical_position` of the free rows, with 0 at the left and the
    top. The tile is the window, resized.
    """

    scale: float
    vertical_position: float = 0.5
    horizontal_position: float = 0.5

    def __post_init__(self):
        if not 0 < self.scale <= 1:
            raise ValueError(f'The crop scale must be in (0, 1], got {self.scale}')
        if not (0 <= self.vertical_position <= 1 and 0 <= self.horizontal_position <= 1):
            raise ValueError(
                f'The crop positions must be in [0, 1], got {self.vertical_position} and {self.horizontal_position}'
            )

    def window(self, frame_shape: tuple[int, int]) -> tuple[int, int, int, int]:
        """The window (top, left, height, width) in a frame of `frame_shape`, as Optimist's
        `image_view_config.crop_window_pixels` places it."""
        frame_height, frame_width = frame_shape
        tile_height, tile_width = TILE_SHAPE
        box_height = min(frame_height, frame_width * tile_height / tile_width)
        height = min(frame_height, max(1, round(self.scale * box_height)))
        width = min(frame_width, max(1, round(self.scale * box_height * tile_width / tile_height)))
        top = round(self.vertical_position * (frame_height - height))
        return top, round(self.horizontal_position * (frame_width - width)), height, width

    def tile(self, frame: np.ndarray) -> np.ndarray:
        """The tile of `frame`, as Optimist's client makes it: a bilinear resize to `source_shape` (Pillow), the
        window, and a bilinear resize to `TILE_SHAPE` with no antialias, which truncates to bytes."""
        shape = source_shape(frame.shape[:2])
        source = Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8))
        source = np.asarray(source.resize(shape[::-1], Image.Resampling.BILINEAR))
        top, left, height, width = self.window(shape)
        window = source[top : top + height, left : left + width].astype(np.float32)
        tile = cv2.resize(window, TILE_SHAPE[::-1], interpolation=cv2.INTER_LINEAR)
        return np.clip(tile, 0, 255).astype(np.uint8)

    def window_of(self, frame: np.ndarray) -> np.ndarray:
        """The window of `frame` at the frame's own resolution, which Optimist's client shows the checker
        (`client.planner_views`, `video_observation.crop_frame_to_window`)."""
        frame_height, frame_width = frame.shape[:2]
        source_height, source_width = source_shape((frame_height, frame_width))
        top, left, height, width = self.window((source_height, source_width))
        # The client states the window in fractions of the source frame, to 5 places.
        top_f, left_f = round(top / source_height, 5), round(left / source_width, 5)
        height_f, width_f = round(height / source_height, 5), round(width / source_width, 5)
        row, column = round(top_f * frame_height), round(left_f * frame_width)
        rows = max(1, min(frame_height - row, round(height_f * frame_height)))
        columns = max(1, min(frame_width - column, round(width_f * frame_width)))
        return frame[row : row + rows, column : column + columns]


# The crop of each wrist camera, as Optimist's client cuts it: 95 %, low toward the gripper (`TRAINING_CROP_SCALES`,
# `video_observation.mean_camera_crop_window`).
WRIST_CROP = CameraCrop(scale=0.95, vertical_position=0.75)
# The default crop of the top camera of each rig. Optimist trains the top window at 90-95 % (`ltx._now_next_inputs`).
TOP_CROPS = {
    # The top camera of the ABC sim (zed_x, 416x260) shows the table and both arms low and right of its centre.
    Rig.ABC_SIM: cfn.Config(CameraCrop, scale=0.95, vertical_position=1.0, horizontal_position=0.8),
    # The top camera of the YAM rig (960x600) shows the table and both arms low and a little right of its centre.
    Rig.YAM: cfn.Config(CameraCrop, scale=0.95, vertical_position=1.0, horizontal_position=0.7),
}


class PromptMode(StrEnum):
    """Where the Now/Next prompt of each chunk comes from."""

    # `Now: <task>.` for the whole episode.
    INSTRUCTION = 'instruction'
    # The steps of the task's graph; a checker model tells when a step is done.
    TASK_GRAPH = 'task_graph'
    # The decisions of a planner model, through Optimist's planner broker (`planner.py`).
    PLANNER = 'planner'


class OnDone(StrEnum):
    """What a session does after its task graph or its planner is done. The episode ends by its own rule."""

    # No new chunk, so the arms hold the last targets: a sim scores the episode at its own end.
    HOLD = 'hold'
    # The prompt is `Now: <task>.` for the rest of the episode, as in `PromptMode.INSTRUCTION`.
    INSTRUCTION = 'instruction'


class Grasp(StrEnum):
    """How the commands of a session close the grippers."""

    # The grip that the model commands.
    MODEL = 'model'
    # A full close for each grip from `FULL_CLOSE_FROM` up. The rig's own force cap limits the squeeze.
    FULL_CLOSE = 'full_close'


# A grip from this value up is a close command. A grip under it keeps the gripper almost open.
FULL_CLOSE_FROM = 0.1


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


def _action(pose: geom.Transform3D, grip: float) -> np.ndarray:
    """The action of one arm for `AbsolutePositionAction`: the pose as a translation and a wxyz quaternion, then the
    grip (1 = closed)."""
    return np.append(pose.as_vector(_QUAT), grip)


def commands(actions: np.ndarray, grasp: Grasp) -> list[dict[str, np.ndarray]]:
    """Per row of Optimist's actions, the action of each arm for `AbsolutePositionAction`, with the grips of `grasp`."""
    rows = []
    for row in actions:
        row_commands = {}
        for arm, (position, rot6d, opening) in _ACTION_COLUMNS.items():
            # Positronic's Rot6D holds the first two rows, so it reads Optimist's columns as the inverse rotation.
            pose = geom.Transform3D(row[position], geom.Rotation.from_rot6d(row[rot6d]).inv)
            grip = 1.0 - float(np.clip(row[opening], 0.0, 1.0))
            if grasp is Grasp.FULL_CLOSE and grip >= FULL_CLOSE_FROM:
                grip = 1.0
            row_commands[keys.arm_channel(ACTION, arm)] = _action(pose, grip)
        rows.append(row_commands)
    return rows


def approach_sweep(state: np.ndarray, distance_m: float, rows: int) -> list[dict[str, np.ndarray]]:
    """`rows` actions per arm that move both grippers of `state` by `distance_m` along their approach axes, in even
    steps, with the rotations and the openings of `state`. Row 0 is `state` (`state_bridge.approach_sweep` of
    Optimist)."""
    arms = dict(zip(keys.BIMANUAL_ARMS, arm_states(state), strict=True))
    sweep = []
    for fraction in np.linspace(0.0, 1.0, rows):
        row_commands = {}
        for arm, (pose, opening) in arms.items():
            # The x axis of Optimist's gripper axes is the approach axis.
            approach = pose.rotation.as_rotation_matrix[:, 0]
            moved = geom.Transform3D(pose.translation + fraction * distance_m * approach, pose.rotation)
            row_commands[keys.arm_channel(ACTION, arm)] = _action(moved, 1.0 - opening)
        sweep.append(row_commands)
    return sweep


class OptimistObservationCodec(Codec):
    """Encodes a bimanual YAM observation as one sample for `server.py`.

    The sample holds the composite of the three views, the window of each camera for the checker, the gripper poses,
    the task, and the timing that the client stack adds to each call: the sample time, the call id and the finished
    calls. `mode`, `on_done` and `grasp` go with each sample.
    """

    def __init__(self, mode: PromptMode, on_done: OnDone, grasp: Grasp, top_crop: CameraCrop):
        self._mode = mode
        self._on_done = on_done
        self._grasp = grasp
        self._crops = {Camera.TOP: top_crop, Camera.LEFT_WRIST: WRIST_CROP, Camera.RIGHT_WRIST: WRIST_CROP}

    def encode(self, inputs: dict[str, Any]) -> dict[str, Any]:
        frames = {}
        for camera, key in CAMERA_KEYS.items():
            frames[camera] = np.asarray(inputs[key])
            check_rgb_frame(frames[camera], f"image '{key}'")
        finished = {
            timing[policy_keys.CALL_ID]: timing[policy_keys.ELAPSED_SEC] for timing in inputs[policy_keys.CALL_TIMINGS]
        }
        return {
            optimist.COMPOSITE: np.concatenate(
                [self._crops[camera].tile(frame) for camera, frame in frames.items()], axis=1
            ),
            optimist.FRAMES: {camera: self._crops[camera].window_of(frame) for camera, frame in frames.items()},
            optimist.POSES: gripper_poses(inputs),
            optimist.TASK: inputs[keys.TASK],
            optimist.TIME_NS: int(inputs[policy_keys.OBS_TIME_NS]),
            optimist.CALL_ID: int(inputs[policy_keys.CALL_ID]),
            optimist.FINISHED_CALLS: finished,
            optimist.REPLAN: bool(inputs.get(policy_keys.REPLAN_NOW, False)),
            optimist.MODE: self._mode,
            optimist.ON_DONE: self._on_done,
            optimist.GRASP: self._grasp,
        }

    @property
    def meta(self) -> dict[str, Any]:
        return {
            optimist.MODE: self._mode.value,
            optimist.ON_DONE: self._on_done.value,
            optimist.GRASP: self._grasp.value,
        }


# What each rig does after the task graph or the planner is done. On the YAM rig the walk often runs out of steps with
# time left, so the episode goes on with the task as the prompt.
ON_DONE = {Rig.ABC_SIM: OnDone.HOLD, Rig.YAM: OnDone.INSTRUCTION}


@cfn.config(mode=PromptMode.INSTRUCTION, grasp=Grasp.MODEL)
def yam_bimanual(mode: PromptMode, rig: Rig, grasp: Grasp, top_crop: CameraCrop):
    """The codec of Optimist on the bimanual YAM of `rig`, in `mode`, with the grips of `grasp`, which cuts `top_crop`
    of the top camera."""
    action = reduce(and_, (AbsolutePositionAction(channel_suffix=arm) for arm in keys.BIMANUAL_ARMS))
    observation = OptimistObservationCodec(mode, ON_DONE[rig], grasp, top_crop)
    data = codecs.compose(obs=observation, action=action, training_fps=FPS)
    return ChangeEEFrame(GRIPPER_FRAMES[rig], POSE_KEYS) | data
