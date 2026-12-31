"""The names that ``parity.py`` and ``parity_native.py`` share: the environment variable of the record of the native
eval, and the fields of each line of that record. It imports nothing, so RoboDojo's interpreter reads it flat."""

# The path of the record that ``parity_native.py`` appends a line to for each episode: a JSON object per line.
RECORD_ENV = 'POSITRONIC_ROBODOJO_PARITY_RECORD'

# The layout of the episode, its index in the layout set.
LAYOUT = 'layout'
# True when RoboDojo finds the layout unstable, at the reset or during the episode.
UNSTABLE = 'unstable'
# The count of actions that RoboDojo applied in the episode. Absent for a layout unstable at the reset.
ACTIONS = 'actions'
# RoboDojo's verdict of the episode. Absent for a layout unstable at the reset.
SUCCESS = 'success'
# The pose of each object at the end of the episode, as the env server reads it. Absent for a layout unstable at the
# reset.
OBJECT_POSE = 'object_pose'
