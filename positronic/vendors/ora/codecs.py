"""The server-side codec of Ora. It encodes a bimanual YAM observation as a request to `server.py`, in the model frames
and the joints of an Ora rig, and decodes each row of joint targets as one joint command and one grip target per arm."""

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Any

import configuronic as cfn
import cv2
import numpy as np

from positronic import keys
from positronic.cfg import codecs
from positronic.drivers.roboarm.models import YAM_JOINTS
from positronic.policy import keys as policy_keys
from positronic.policy.base import Capabilities, Signature
from positronic.policy.codecs import Codec, EndCommand, bimanual_joints_state
from positronic.policy.codecs.observation import BIMANUAL_JOINTS_INPUTS
from positronic.utils import check_rgb_frame
from positronic.vendors import ora
from positronic.vendors.ora.episode import Sampling
from positronic.vendors.ora.kinematics import RigKinematics

# Ora's actions are steps of a 30 Hz clock.
FPS = 30.0


class Alignment(StrEnum):
    """Which rows a cut to a wider aspect ratio keeps."""

    CENTER = 'center'
    TOP = 'top'


@dataclass(frozen=True)
class View:
    """How Ora's camera pipeline (`ora/robot/cameras.py`) makes one model frame from a camera frame.

    It cuts the frame to the aspect ratio of `render` (height, width) and resizes it to `render`, then cuts the box
    `crop` (x, y, width, height), then scales it by `zoom`.
    """

    render: tuple[int, int]
    alignment: Alignment = Alignment.CENTER
    crop: tuple[int, int, int, int] | None = None
    zoom: float = 1.0

    @staticmethod
    def _zoomed(size: int, zoom: float) -> int:
        return max(1, math.floor(size * zoom + 0.5))

    @property
    def shape(self) -> tuple[int, int]:
        """The (height, width) of the model frame."""
        height, width = self.render if self.crop is None else (self.crop[3], self.crop[2])
        return self._zoomed(height, self.zoom), self._zoomed(width, self.zoom)

    def model_frame(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        out_height, out_width = self.render
        if (height, width) != self.render:
            if width * out_height > height * out_width:
                cut = height * out_width // out_height
                frame = frame[:, (width - cut) // 2 : (width + cut) // 2]
            else:
                cut = width * out_height // out_width
                top = 0 if self.alignment is Alignment.TOP else (height - cut) // 2
                frame = frame[top : top + cut]
            frame = cv2.resize(np.ascontiguousarray(frame), (out_width, out_height), interpolation=cv2.INTER_AREA)
        if self.crop is not None:
            x, y, crop_width, crop_height = self.crop
            frame = frame[y : y + crop_height, x : x + crop_width]
        if self.zoom != 1.0:
            out_height, out_width = self.shape
            frame = cv2.resize(np.ascontiguousarray(frame), (out_width, out_height), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(frame, dtype=np.uint8)


class OnDone(StrEnum):
    """What a session answers after Ora ends its episode as done."""

    # The row that ends the run.
    END = 'end'
    # The last joint targets, until the episode ends by its own rule: a sim scores the episode at its own end.
    HOLD = 'hold'


@dataclass(frozen=True)
class Rig:
    """An Ora rig: the views of the top, left wrist and right wrist cameras, the largest frame (width, height) that the
    client sends, the kinematics, the decode settings, the answer after Ora's done, and whether the server
    stops the run of an arm that stalls or turns its base too fast."""

    views: tuple[View, View, View]
    upload_size: tuple[int, int]
    kinematics: RigKinematics
    sampling: Sampling
    on_done: OnDone
    stops_arms: bool


class RigName(StrEnum):
    """The Ora rigs that a session can name."""

    ABC_SIM = 'abc_sim'
    YAM = 'yam'
    YAM_BOX = 'yam_box'


# The station model and the arm-base height of Ora's `yam` rig and of its ABC sim station.
YAM_KINEMATICS = RigKinematics(
    PurePosixPath('data/mujoco/yam/yam_station_visual.xml'), mount_height_m=0.75, continuity=0.3
)
# The decode settings of Ora's presets, `SIM` and `REAL` of `ora/playground/presets.py`.
SIM_SAMPLING = Sampling(text_temperature=0.0, text_top_k=10, action_temperature=0.05, action_top_k=25)
REAL_SAMPLING = Sampling(text_temperature=0.1, text_top_k=10, action_temperature=0.6, action_top_k=25)

# Ora's rigs, from `ora/robot/yam_hardware.py`, `ora/playground/presets.py` and `ora/playground/stations/abc_da.py`.
RIGS = {
    RigName.ABC_SIM: Rig(
        views=(View((450, 600)), View((450, 600)), View((450, 600))),
        upload_size=(600, 450),
        kinematics=YAM_KINEMATICS,
        sampling=SIM_SAMPLING,
        on_done=OnDone.HOLD,
        stops_arms=False,
    ),
    RigName.YAM: Rig(
        views=(View((320, 512), Alignment.TOP), View((200, 320)), View((200, 320))),
        upload_size=(640, 480),
        kinematics=YAM_KINEMATICS,
        sampling=REAL_SAMPLING,
        on_done=OnDone.END,
        stops_arms=True,
    ),
    RigName.YAM_BOX: Rig(
        views=(View((720, 1280), crop=(160, 180, 960, 540)), View((720, 1280), zoom=0.5), View((720, 1280), zoom=0.5)),
        upload_size=(1280, 720),
        kinematics=RigKinematics(
            PurePosixPath('data/mujoco/yam/yam_box_visual.xml'), mount_height_m=0.78, continuity=0.2
        ),
        sampling=REAL_SAMPLING,
        on_done=OnDone.END,
        stops_arms=True,
    ),
}

# The prompt that Ora's ABC suite sends for a task in place of the task's own prompt, keyed by that prompt
# (`DEFAULT_PROMPT_OVERRIDES` of `ora/sim/abc/tasks/eval_defaults.py`). Every other instruction goes as it is.
ORA_PROMPTS = {
    'turn mug right side up': 'turn the mug right side up',
    'load plates into tabletop dish rack': 'load the plates into the dish rack',
    'hang mug on mug rack': 'hang the mug on the mug rack',
}

# The session metadata fields that name the rig and the prompt map.
RIG_META = 'ora.rig'
PROMPTS_META = 'ora.prompts'


# The cameras of the views of a rig, in Ora's camera order.
CAMERAS = (keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE)


class OraObservationCodec(Codec):
    """Encodes a bimanual YAM observation as a request to `server.py`.

    Each view of `rig` makes one model frame, in Ora's camera order. The joints are per arm 6 joints, then the grip
    (1 = closed, as Ora's gripper reads), left arm first. `prompts` maps a task instruction to Ora's prompt; any other
    instruction is the prompt. `policy_keys.REPLAN_NOW` tells the server that the client dropped its plan,
    `policy_keys.CALL_ID` which call this is, and `policy_keys.CALL_TIMINGS` how long each earlier call took. A direct
    caller can send none of them.
    """

    def __init__(self, rig: RigName, prompts: dict[str, str]):
        self._rig_name = rig
        self._rig = RIGS[rig]
        self._prompts = dict(prompts)

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return Capabilities(frozenset({ora.IMAGES, ora.JOINTS, ora.PROMPT, ora.RIG, ora.REPLAN, ora.CALL, ora.ELAPSED}))

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        return Signature(
            required=(*CAMERAS, *BIMANUAL_JOINTS_INPUTS, keys.TASK),
            optional=(policy_keys.REPLAN_NOW, policy_keys.CALL_ID, policy_keys.CALL_TIMINGS),
        )

    def encode(self, inputs: dict[str, Any]) -> dict[str, Any]:
        images = []
        for view, key in zip(self._rig.views, CAMERAS, strict=True):
            frame = np.asarray(inputs[key])
            check_rgb_frame(frame, f"image '{key}'")
            images.append(view.model_frame(frame))
        task = inputs[keys.TASK]
        return {
            ora.IMAGES: images,
            ora.JOINTS: bimanual_joints_state(inputs).astype(np.float64),
            ora.PROMPT: self._prompts.get(task, task),
            ora.RIG: self._rig,
            ora.REPLAN: bool(inputs.get(policy_keys.REPLAN_NOW, False)),
            ora.CALL: inputs.get(policy_keys.CALL_ID),
            ora.ELAPSED: {
                timing[policy_keys.CALL_ID]: timing[policy_keys.ELAPSED_SEC]
                for timing in inputs.get(policy_keys.CALL_TIMINGS, ())
            },
        }

    def meta(self) -> dict[str, Any]:
        return {RIG_META: self._rig_name.value, PROMPTS_META: dict(self._prompts)}


@cfn.config(rig=RigName.ABC_SIM, prompts=ORA_PROMPTS)
def yam_bimanual(rig: RigName, prompts: dict[str, str]):
    """The codec of Ora on a bimanual YAM with the views and the kinematics of `rig`. A decoded row that carries
    `policy_keys.END` ends the run."""
    action = codecs.joint_actions_for_arms(keys.BIMANUAL_ARMS, YAM_JOINTS) & EndCommand()
    return codecs.compose(obs=OraObservationCodec(rig, prompts), action=action, training_fps=FPS)
