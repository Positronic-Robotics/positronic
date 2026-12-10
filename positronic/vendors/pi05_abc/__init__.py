"""pi0.5 checkpoints fine-tuned on ABC's real YAM data, served over positronic's session protocol. README.md states
the licence situation."""

# The request and reply fields of the author's openpi server (`yam_abc_reproduce/deploy/servers/openpi_server.py` in the
# fork), which `server.py` runs.
STATE = 'state'
IMAGES = 'images'
PROMPT = 'prompt'
# The last command that the arms got, in the layout of `state`. Only a checkpoint with the last command as its state
# input reads it.
LAST_COMMAND = 'last_command'
ACTIONS = 'actions'
# The committed actions that open the next chunk, in the layout of `state`, and their count. Only a checkpoint trained
# with a committed prefix reads them.
ACTION_PREFIX = 'action_prefix'
PREFIX_LENGTH = 'prefix_length'
# The planned commands after the held one, in the layout of `state`: the candidates of a committed prefix. The codec
# sends them, and the model commits the first of them as `action_prefix`.
PLANNED_AFTER_HELD = 'planned_after_held'
# The durations of the client's completed calls, in seconds. The codec passes them to the model, which sets the prefix
# length from them; the author's server does not get them.
CALL_ELAPSED_SEC = 'call_elapsed_sec'
# If the model holds the joints of an arm while its gripper closes (`gripper_wait.py`). The codec sets it, and the
# author's server does not get it.
GRIPPER_WAIT = 'gripper_wait'
# The camera roles that the `images` field carries.
TOP_CAMERA = 'top'
LEFT_CAMERA = 'left'
RIGHT_CAMERA = 'right'
