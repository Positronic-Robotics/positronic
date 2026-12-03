"""The server-side codecs of ABC-DiT. They encode a bimanual YAM observation as a request to ABC's policy server, and
decode its 14-D actions as one joint command and one grip target per arm."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import configuronic as cfn
import numpy as np
from positronic_model_server.serialization import check_int_range

from positronic import keys
from positronic.cfg import codecs
from positronic.dataset.transforms import image
from positronic.policy.codecs import Codec, FlipGrip, bimanual_joints_state
from positronic.utils import check_rgb_frame
from positronic.vendors import abc_dit

# ABC's policies learn from 30 Hz recordings, and each action is one step of that clock.
FPS = 30.0
# ABC renders its sim training views at this (width, height). Its DiT then pads each view to a square.
VIEW_SIZE = (224, 168)
# Per arm, the state and each action hold the joints of a YAM arm and then the gripper width.
YAM_JOINTS = 6
BIMANUAL_SIZE = (YAM_JOINTS + 1) * len(keys.BIMANUAL_ARMS)
# ABC's training marks the prompt of every sim episode with this prefix.
SIM_PROMPT_PREFIX = 'sim '
# The DiT checkpoints predict chunks of this many actions.
CHUNK_LENGTH = 30
# The longest action prefix that `abc_dit_xl_200k_model.pt` trained on. Its sidecar records `max_action_prefix` 8, which
# ABC's training samples as an exclusive bound.
MAX_PREFIX_LENGTH = 7


@dataclass(frozen=True)
class CropBox:
    """A box in fractions of a frame's width and height: 0 is the left or top edge, 1 the right or bottom edge."""

    left: float
    top: float
    right: float
    bottom: float

    def __post_init__(self):
        if not (0.0 <= self.left < self.right <= 1.0 and 0.0 <= self.top < self.bottom <= 1.0):
            raise ValueError(f'A crop box must lie inside the frame and hold an area, got {self}')

    def crop(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        rows = slice(round(self.top * height), round(self.bottom * height))
        columns = slice(round(self.left * width), round(self.right * width))
        return frame[rows, columns]


FULL_FRAME = CropBox(0.0, 0.0, 1.0, 1.0)


@dataclass(frozen=True)
class ActionPrefix:
    """ABC's real-time chunking for a client that plays `executed` actions of each chunk.

    Each request asks ABC to start the new chunk with the last `length` actions that the client plays of the previous
    chunk, and the reply holds the `executed` actions that come after them.
    """

    length: int
    executed: int

    def __post_init__(self):
        check_int_range(self.length, 1, MAX_PREFIX_LENGTH, 'length')
        check_int_range(self.executed, self.length, CHUNK_LENGTH - self.length, 'executed')


# The session metadata fields that name what the codec does: the crop box of each view, in fractions of the frame,
# the prompt prefix, the prompt it sends for each task instruction, and the length of the action prefix (0 for none).
CROPS_META = 'abc_dit.crops'
PROMPT_PREFIX_META = 'abc_dit.prompt_prefix'
PROMPTS_META = 'abc_dit.prompts'
PREFIX_LENGTH_META = 'abc_dit.prefix_length'


class AbcObservationCodec(Codec):
    """Encodes a bimanual YAM observation as a request to ABC's policy server.

    Each view is cropped to its box in ``crops``, keyed by the observation's image key, and then goes as a
    channels-first ``uint8`` RGB image under its ABC camera name. A view with no box goes whole. The state is 14-D:
    per arm, 6 joints then the grip, left arm first. ``FlipGrip`` turns the grip into the gripper width that ABC
    reads. ``prompts`` maps a task instruction to the prompt that the checkpoint trained under, after
    ``prompt_prefix``, and an instruction it does not hold is refused. With
    ``action_prefix``, each request also carries ABC's prefix length and the number of actions the client plays.
    """

    def __init__(
        self,
        prompts: dict[str, str],
        prompt_prefix: str = '',
        crops: dict[str, CropBox] | None = None,
        top_camera: str = keys.EXTERIOR_IMAGE,
        left_camera: str = keys.WRIST_LEFT_IMAGE,
        right_camera: str = keys.WRIST_RIGHT_IMAGE,
        action_prefix: ActionPrefix | None = None,
    ):
        self._prompt_prefix = prompt_prefix
        self._action_prefix = action_prefix
        self._prompts = {task: prompt_prefix + prompt for task, prompt in prompts.items()}
        self._cameras = {
            abc_dit.TOP_CAMERA: top_camera,
            abc_dit.LEFT_CAMERA: left_camera,
            abc_dit.RIGHT_CAMERA: right_camera,
        }
        self._crops = dict(crops or {})
        if unknown := set(self._crops) - set(self._cameras.values()):
            raise ValueError(f'Crop boxes name no camera of this codec: {sorted(unknown)}')

    @staticmethod
    def _channels_first_view(frame: Any, key: str, box: CropBox) -> np.ndarray:
        frame = np.asarray(frame)
        check_rgb_frame(frame, f"image '{key}'")
        width, height = VIEW_SIZE
        frame = image.transform_frame(box.crop(frame), width, height, mode=image.ResizeMode.PAD)
        return np.ascontiguousarray(frame.transpose(2, 0, 1))

    def encode(self, inputs: dict[str, Any]) -> dict[str, Any]:
        task = inputs.get(keys.TASK, '')
        if task not in self._prompts:
            raise ValueError(f'The checkpoint has no prompt for the task {task!r}; it knows {sorted(self._prompts)}')
        request = {
            abc_dit.STATE: bimanual_joints_state(inputs),
            abc_dit.IMAGES: {
                name: self._channels_first_view(inputs[key], key, self._crops.get(key, FULL_FRAME))
                for name, key in self._cameras.items()
            },
            abc_dit.PROMPT: self._prompts[task],
        }
        if self._action_prefix is not None:
            request[abc_dit.PREFIX_LENGTH] = self._action_prefix.length
            request[abc_dit.EXECUTED_ACTIONS] = self._action_prefix.executed
        return request

    @property
    def meta(self) -> dict[str, Any]:
        prefix = self._action_prefix
        return {
            CROPS_META: {key: [box.left, box.top, box.right, box.bottom] for key, box in self._crops.items()},
            PROMPT_PREFIX_META: self._prompt_prefix,
            PROMPTS_META: dict(self._prompts),
            PREFIX_LENGTH_META: 0 if prefix is None else prefix.length,
        }


# The prompt that each sim task's episodes carried in the training of `abc_dit_xl_200k_model.pt`, after
# `SIM_PROMPT_PREFIX`, keyed by the task instruction that ABC's sim reports. The release's
# `abc_dit_xl_200k_model.json` records the same map by task name.
MULTITASK_200K_PROMPTS = {
    'put the plastic bottles in the bin': 'throw plastic bottles in bin',
    'sweep away paper scraps from the table': 'sweep away paper scraps from the table',
    'turn mug right side up': 'turn mug right side up',
    'load plates into tabletop dish rack': 'load plates into tabletop dish rack',
    'hang mug on mug rack': 'hang the mug on the mug rack',
}

# A session with real prompts accepts these tasks. ABC's real data holds them and ABC's sim does not. A YAM station
# lays each of them out with household objects. The instruction of each is its task folder name with spaces, so it is
# also its prompt.
ABC_130K_SUPPORTED_REAL_TASKS = (
    'unload the plates from the dish rack',
    'load the cups into the dish rack',
    'unload the cups from the dish rack',
    'put the screwdriver in the bin',
    'place and organize the fake fruits in the fruit bowl',
    'build the wood block tower',
    'place the snacks into the paper bag',
    'take the snacks out of the paper bag',
    'set the dinner table for one person',
    'turn the large container upside down',
    'unscrew the bottle caps',
    'screw on the bottle caps',
    'place the plates into the plastic bin on the countertop',
    'place and organize the canned foods onto the counter',
    'roll the towels',
    'sort the legos into containers by color',
    'sort the stationery into containers',
    'sort the tools into containers',
    'sort the eating utensils into containers',
    'sort the screws and nuts into containers',
    'pack the takeout coffee',
    'place the cup by the coaster',
    'load the batteries into the remote control',
    'unload the batteries from the remote control',
    'unlock the padlock with the key',
    'lock with the key',
    'insert the pens into the pen caps',
    'open the pen caps',
    'insert the plug',
    'pull the plug off the socket',
    'insert the plug into the switch port',
    'pull the plug from the switch port',
    'place the flowers into the vase',
    'put the credit cards into the card holder',
    'take the credit cards out of the card holder',
    'stack the books and files',
    'stack the hats',
    'erase the whiteboard',
    'place and organize the pasta boxes and bags onto the shelf',
    'place and organize the cleaning sponges onto the shelf',
    'place and organize the paper towels onto the shelf',
    'place the beverage into the canvas bag',
    'take the beverage out of the canvas bag',
    'place the personal care products into the canvas bag',
    'take the personal care products out of the canvas bag',
    'put the trash bags into the trash bin',
    'place the fruits into the plastic bag',
    'clip the socks to the hanger',
    'remove the socks clipped to the hanger',
)

# The prompt of each task in ABC's real teleoperation data, keyed by the task instruction. ABC's dataloader makes the
# prompt from the task folder name of the ABC-130k release, with underscores as spaces. A task of ABC's sim takes the
# instruction that ABC's sim reports as its key. A task with real data only takes its prompt as its key. The release
# holds no real data of `hang mug on mug rack`.
ABC_130K_PROMPTS = {
    'put the plastic bottles in the bin': 'put the plastic bottles in the bin',
    'sweep away paper scraps from the table': 'sweep away the paper scraps from the table',
    'turn mug right side up': 'turn the mug right side up',
    'load plates into tabletop dish rack': 'load the plates into the dish rack',
    **{task: task for task in ABC_130K_SUPPORTED_REAL_TASKS},
}


class Prompts(StrEnum):
    """The prompt sets that a session can name: the wording of ABC's sim data or of its real data."""

    SIM = 'sim'
    REAL = 'real'


PROMPTS = {Prompts.SIM: MULTITASK_200K_PROMPTS, Prompts.REAL: ABC_130K_PROMPTS}

# The yambox ZED views (960x600, focal length 367 px) cut to 4:3 with the field of view of ABC's D405 views.
# README.md gives the reason for each box.
YAMBOX_CROPS = {
    keys.EXTERIOR_IMAGE: CropBox(4 / 15, 0.32, 5 / 6, 1.0),
    keys.WRIST_LEFT_IMAGE: CropBox(1 / 12, 0.0, 11 / 12, 1.0),
    keys.WRIST_RIGHT_IMAGE: CropBox(1 / 12, 0.0, 11 / 12, 1.0),
}

# The whole exterior frame, where the arm bases lie 0.48 of the width apart (ABC's top view: 0.47).
YAMBOX_WIDE_TOP_CROPS = {**YAMBOX_CROPS, keys.EXTERIOR_IMAGE: FULL_FRAME}


class Crop(StrEnum):
    """The crop sets that a session can name."""

    NONE = 'none'
    YAMBOX = 'yambox'
    YAMBOX_WIDE_TOP = 'yambox_wide_top'


CROPS = {Crop.NONE: {}, Crop.YAMBOX: YAMBOX_CROPS, Crop.YAMBOX_WIDE_TOP: YAMBOX_WIDE_TOP_CROPS}


@cfn.config(
    training_fps=FPS, prompts=MULTITASK_200K_PROMPTS, prompt_prefix=SIM_PROMPT_PREFIX, crops=None, action_prefix=None
)
def multitask_200k(
    training_fps: float,
    prompts: dict[str, str],
    prompt_prefix: str,
    crops: dict[str, CropBox] | None,
    action_prefix: ActionPrefix | None,
):
    """The codec of the multi-task checkpoint, with each arm's grip in the gripper width (1 = open) that ABC speaks.
    ``prompts``, ``prompt_prefix``, ``crops`` and ``action_prefix`` go to ``AbcObservationCodec``."""
    obs = AbcObservationCodec(prompts=prompts, prompt_prefix=prompt_prefix, crops=crops, action_prefix=action_prefix)
    pair = codecs.compose(
        obs=obs, action=codecs.joint_actions_for_arms(keys.BIMANUAL_ARMS, YAM_JOINTS), training_fps=training_fps
    )
    return FlipGrip(arms=keys.BIMANUAL_ARMS) | pair
