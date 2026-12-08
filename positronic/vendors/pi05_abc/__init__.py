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
# The durations of the client's completed calls, in seconds. The codec passes them to the model, which sets the prefix
# length from them; the author's server does not get them.
CALL_ELAPSED_SEC = 'call_elapsed_sec'
# The camera roles that the `images` field carries.
TOP_CAMERA = 'top'
LEFT_CAMERA = 'left'
RIGHT_CAMERA = 'right'
