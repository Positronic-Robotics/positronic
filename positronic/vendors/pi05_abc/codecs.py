"""The server-side codec of the pi0.5 ABC checkpoints. It encodes a bimanual YAM observation as a request to the
author's server, and decodes its 14-D actions as one joint command and one grip target per arm."""

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import configuronic as cfn
import numpy as np

from positronic import keys
from positronic.cfg import codecs
from positronic.dataset.transforms import image
from positronic.dataset.transforms.episode import EpisodeTransform, Identity
from positronic.drivers.roboarm import models
from positronic.policy import keys as policy_keys
from positronic.policy.codecs import ACTION, BimanualJointsAction, Codec, FlipGrip, bimanual_joints_state
from positronic.utils import check_rgb_frame
from positronic.vendors import pi05_abc

logger = logging.getLogger(__name__)

# ABC's recordings run at 30 Hz, and each action is one step of that clock.
FPS = 30.0
# ABC's cameras record 4:3 views; the codec sends each one at this (width, height), and openpi pads it to a square.
VIEW_SIZE = (224, 168)
# Per arm, the state and each action hold the joints of a YAM arm and then the gripper width.
YAM_JOINTS = models.YAM_JOINTS
BIMANUAL_SIZE = (YAM_JOINTS + 1) * len(keys.BIMANUAL_ARMS)
# The task of the bottles checkpoint, and the prompt it trained under: the task folder name of the ABC-130k release.
TASK = 'put the plastic bottles in the bin'
BOTTLES_PROMPTS = {TASK: TASK}
# The prompt of each task in ABC's real data, keyed by the task instruction that ABC's sim reports. The prompt is the
# task folder name of the ABC-130k release, with underscores as spaces.
ABC11_PROMPTS = {
    'put the plastic bottles in the bin': 'put the plastic bottles in the bin',
    'sweep away paper scraps from the table': 'sweep away the paper scraps from the table',
    'turn mug right side up': 'turn the mug right side up',
    'load plates into tabletop dish rack': 'load the plates into the dish rack',
    'unload the plates from the dish rack': 'unload the plates from the dish rack',
    'load the cups into the dish rack': 'load the cups into the dish rack',
    'put the screwdriver in the bin': 'put the screwdriver in the bin',
    'place and organize the fake fruits in the fruit bowl': 'place and organize the fake fruits in the fruit bowl',
    'build the wood block tower': 'build the wood block tower',
    'place the snacks into the paper bag': 'place the snacks into the paper bag',
    'take the snacks out of the paper bag': 'take the snacks out of the paper bag',
}
# Four more tasks, whose instruction is the task folder name.
ABC15_PROMPTS = {
    **ABC11_PROMPTS,
    'unload the cups from the dish rack': 'unload the cups from the dish rack',
    'set the dinner table for one person': 'set the dinner table for one person',
    'turn the large container upside down': 'turn the large container upside down',
    'unscrew the bottle caps': 'unscrew the bottle caps',
}
ABC4_PROMPTS = {
    instruction: ABC11_PROMPTS[instruction]
    for instruction in (
        'put the plastic bottles in the bin',
        'sweep away paper scraps from the table',
        'turn mug right side up',
        'load plates into tabletop dish rack',
    )
}
# The commands of the plan in an observation: the command that the arm holds now, and then the commands after it.
PLAN_COMMANDS = (policy_keys.RTC.ACTION_PREFIX, policy_keys.RTC.PREFIX_ACTIONS)
# The session metadata fields that name the crop box of each view, in fractions of the frame, the prompt of each
# task instruction, and if a task instruction with no prompt goes to the model as its own prompt.
CROPS_META = 'pi05_abc.crops'
PROMPTS_META = 'pi05_abc.prompts'
ANY_TASK_META = 'pi05_abc.any_task'
GRIPPER_WAIT_META = 'pi05_abc.gripper_wait'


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


class AbcObservationCodec(Codec):
    """Encodes a bimanual YAM observation as a request to the author's server.

    Each view is cropped to its box in ``crops``, keyed by the observation's image key, and then goes as a
    channels-first ``uint8`` RGB image under its camera role. A view with no box goes whole. The state is 14-D: per
    arm, 6 joints then the grip, left arm first. ``prompts`` maps a task instruction to the prompt that the
    checkpoint trained under. An instruction it does not hold goes as its own prompt with the outer whitespace
    removed, and the codec logs it once; with ``any_task`` off, it is refused. An empty instruction is refused. With
    ``call_timings``, each request also holds the durations of the client's completed calls that the observation
    reports.
    """

    CAMERAS = {
        pi05_abc.TOP_CAMERA: keys.EXTERIOR_IMAGE,
        pi05_abc.LEFT_CAMERA: keys.WRIST_LEFT_IMAGE,
        pi05_abc.RIGHT_CAMERA: keys.WRIST_RIGHT_IMAGE,
    }

    def __init__(
        self,
        prompts: dict[str, str],
        crops: dict[str, CropBox] | None = None,
        call_timings: bool = False,
        any_task: bool = True,
    ):
        self._prompts = dict(prompts)
        self._any_task = any_task
        self._untabled_tasks: set[str] = set()
        self._call_timings = call_timings
        self._crops = dict(crops or {})
        if unknown := set(self._crops) - set(self.CAMERAS.values()):
            raise ValueError(f'Crop boxes name no camera of this codec: {sorted(unknown)}')

    @staticmethod
    def _channels_first_view(frame: Any, key: str, box: CropBox) -> np.ndarray:
        frame = np.asarray(frame)
        check_rgb_frame(frame, f"image '{key}'")
        width, height = VIEW_SIZE
        frame = image.transform_frame(box.crop(frame), width, height, mode=image.ResizeMode.PAD)
        return np.ascontiguousarray(frame.transpose(2, 0, 1))

    def _prompt(self, task: str) -> str:
        if task in self._prompts:
            return self._prompts[task]
        text = task.strip()
        if not (self._any_task and text):
            raise ValueError(f'The checkpoint has no prompt for the task {task!r}; it knows {sorted(self._prompts)}')
        if text not in self._untabled_tasks:
            self._untabled_tasks.add(text)
            logger.info('The checkpoint has no prompt for the task %r; the task text goes as the prompt', text)
        return text

    def encode(self, inputs: dict[str, Any]) -> dict[str, Any]:
        prompt = self._prompt(inputs.get(keys.TASK, ''))
        request = {
            pi05_abc.STATE: bimanual_joints_state(inputs),
            pi05_abc.IMAGES: {
                role: self._channels_first_view(inputs[key], key, self._crops.get(key, FULL_FRAME))
                for role, key in self.CAMERAS.items()
            },
            pi05_abc.PROMPT: prompt,
        }
        if self._call_timings:
            timings = inputs.get(policy_keys.CALL_TIMINGS, ())
            request[pi05_abc.CALL_ELAPSED_SEC] = [float(timing[policy_keys.ELAPSED_SEC]) for timing in timings]
        return request

    @property
    def meta(self) -> dict[str, Any]:
        return {
            CROPS_META: {key: [box.left, box.top, box.right, box.bottom] for key, box in self._crops.items()},
            PROMPTS_META: dict(self._prompts),
            ANY_TASK_META: self._any_task,
        }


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


class LastCommandState(Codec):
    """Adds the last command that the arms got to an encoded request, as its `last_command`.

    The last command is the first command of the plan at the observation: the command that the arm holds now. The
    action codec encodes the plan to the layout of the state before this codec reads it. With no plan, as at the first
    request of a session, the last command is the state, as at the first frame of a training episode. A plan that
    ended before the observation also leaves no command, and the last command is then the state too.

    Each joint of a command from the plan is clamped to the YAM joint range. The arm does not go past that range, and
    the checkpoint takes each action relative to the last command, so a held command past the range moves every later
    chunk farther from the arm. The state goes as it is.

    With ``prefix``, the request also holds the commands of the plan after the held one, clamped in the same way, as
    the candidates of a committed prefix: the training label of a chunk starts with the command after the last command.
    With ``gripper_wait``, the request asks the model to hold an arm while its gripper closes.
    """

    def __init__(self, prefix: bool = False, gripper_wait: bool = False):
        self._prefix = prefix
        self._gripper_wait = gripper_wait
        lower, upper = models.yam_joint_range()
        grip = np.array([np.inf])
        arms = len(keys.BIMANUAL_ARMS)
        self._lower = np.tile(np.concatenate([lower, -grip]), arms)
        self._upper = np.tile(np.concatenate([upper, grip]), arms)

    def encode(self, data: dict) -> dict:
        request = {key: value for key, value in data.items() if key != policy_keys.RTC.ACTION_PREFIX}
        prefix = data.get(policy_keys.RTC.ACTION_PREFIX)
        plan = prefix[policy_keys.RTC.PREFIX_ACTIONS] if prefix else []
        held = np.clip(plan[0][ACTION], self._lower, self._upper) if plan else data[pi05_abc.STATE]
        request[pi05_abc.LAST_COMMAND] = np.asarray(held, np.float32)
        if self._prefix:
            after = [np.clip(command[ACTION], self._lower, self._upper) for command in plan[1:]]
            request[pi05_abc.PLANNED_AFTER_HELD] = np.asarray(after, np.float32).reshape(len(after), BIMANUAL_SIZE)
        if self._gripper_wait:
            request[pi05_abc.GRIPPER_WAIT] = True
        return request

    def decode(self, data: Any) -> Any:
        return data

    @property
    def training_encoder(self) -> EpisodeTransform:
        return Identity()

    @property
    def meta(self) -> dict[str, Any]:
        return {GRIPPER_WAIT_META: self._gripper_wait}


@cfn.config(
    prompts=BOTTLES_PROMPTS, crops=None, last_command=False, committed_prefix=False, any_task=True, gripper_wait=False
)
def abc(
    prompts: dict[str, str],
    crops: dict[str, CropBox] | None,
    last_command: bool,
    committed_prefix: bool,
    any_task: bool,
    gripper_wait: bool,
):
    """The codec of a checkpoint, with each arm's grip in the gripper width (1 = open) that it speaks. A task
    instruction with no prompt goes as its own prompt, or with `any_task` off is refused.

    With `last_command`, each request also holds the last command that the arms got, for a checkpoint with the last
    command as its state input. The client must then send its plan in the observation. With `committed_prefix`, which
    needs `last_command`, each request also holds the planned commands after the held one and the durations of the
    client's completed calls, for a checkpoint trained with a committed prefix. With `gripper_wait`, which needs
    `last_command`, the model holds the joints of an arm while its gripper closes (`gripper_wait.py`)."""
    if not last_command and (committed_prefix or gripper_wait):
        raise ValueError('A committed prefix or a gripper wait needs the last command: each reads the plan')
    plan = PLAN_COMMANDS if last_command else None
    obs = AbcObservationCodec(prompts=prompts, crops=crops, call_timings=committed_prefix, any_task=any_task)
    action = BimanualJointsAction(num_joints=YAM_JOINTS, commands_path=plan)
    pair = codecs.compose(obs=obs, action=action, training_fps=FPS)
    codec = FlipGrip(arms=keys.BIMANUAL_ARMS, commands_path=plan) | pair
    return codec | LastCommandState(prefix=committed_prefix, gripper_wait=gripper_wait) if last_command else codec
