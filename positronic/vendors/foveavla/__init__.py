"""FoveaVLA's wire: the fields of a FoveaVLA-Single request and of its staged answers, as FoveaVLA's DROID client
(``examples/droid/main.py`` at FoveaVLA commit e7bfd85) sends and reads them."""

from enum import StrEnum

JOINT_POSITION = 'observation/joint_position'
GRIPPER_POSITION = 'observation/gripper_position'
PROMPT = 'prompt'
EXTERIOR_IMAGE = 'observation/exterior_image_1_left'
FOVEAL_IMAGE = 'observation/foveal_image'
# The inputs of the Fast-FoundationStereo depth stage that FoveaVLA's server runs before the model.
LEFT_RGB = 'observation/fast_foundation_left_rgb'
RIGHT_RGB = 'observation/fast_foundation_right_rgb'
SOURCE_SIZE = 'observation/fast_foundation_source_size'
FX = 'observation/fast_foundation_fx'
BASELINE_M = 'observation/fast_foundation_baseline_m'
CROP_BBOX = 'observation/fast_foundation_crop_bbox'

# The left view at the size the camera sends it, which the codec gives the model to cut the foveal crop from.
# The model does not send it to FoveaVLA.
SOURCE_IMAGE = 'source_image'

ACTIONS = 'actions'
FUTURE_BOX = 'future_interaction_box'
FUTURE_BOX_VALID = 'future_interaction_box_valid'

# The envelope of a staged request and of its two answers (``foveavla_client/websocket_protocol.py``).
REQUEST_KIND = '__openpi_request_kind__'
RESPONSE_KIND = '__openpi_response_kind__'
STAGED_INFERENCE = 'staged_inference'
REQUEST_ID = 'request_id'
OBSERVATION = 'observation'
STAGE = 'stage'
RESULT = 'result'
ERROR = 'error'


class Stage(StrEnum):
    """The part of a staged request that an answer carries: the actions first, then the future box, or an error."""

    ACTIONS = 'actions'
    FUTURE_BOX = 'future_bbox'
    ERROR = 'error'


# The side of the full view and of the foveal crop, and the width and height of the stereo pair.
VIEW_SIZE = 224
STEREO_SIZE = (640, 360)
FOVEAL_CONTEXT_SCALE = 1.5
# FoveaVLA predicts the interaction box 8 steps ahead, where the next request falls, so the rig plays 8 steps a chunk.
EXECUTED_STEPS = 8
FPS = 15.0
