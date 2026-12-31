"""The keys of a RoboDojo task record, of the trial params the eval config owns, of a reset token and its draw, of the
privileged fields of an observation, the env's camera names, and the eval config of the robot.

The env server runs in RoboDojo's own interpreter and cannot import positronic, so it reads this module as a
top-level ``keys`` from its own directory. The eval config reads it as ``positronic.simulator.robodojo.keys``.
"""

# In a selection: a task name or a list of them, and a dimension of the benchmark (``RECORD_DIMENSION``).
SELECT_TASK = 'task'
SELECT_DIMENSION = 'dimension'

# The fields of a task record that the env answers ``tasks`` with.
RECORD_NAME = 'name'
# The most actions of an episode. The env ends the episode at this step, as RoboDojo's own eval does.
RECORD_STEP_LIMIT = 'step_limit'
# The episodes of RoboDojo's own eval of the task, one layout each, under the field name of RoboDojo's ``_task.yml``.
RECORD_EVAL_NUMS = 'eval_nums'
# The dimension of the benchmark that the task tests, such as ``generalization``. None for a task outside them.
RECORD_DIMENSION = 'dimension'
# The seconds of one action, from the collect rate of the robot's eval config.
RECORD_CONTROL_DT = 'control_dt'

# The trial params that the task record gives, and the eval config reads.
STEP_LIMIT = 'robodojo.step_limit'
EVAL_NUMS = 'robodojo.eval_nums'
CONTROL_DT = 'robodojo.control_dt'
# The trial params that the eval config owns: the layout set (0, 1 or 2) and the layout in that set.
LAYOUT_SET = 'robodojo.layout_set'
LAYOUT = 'robodojo.layout'
# The attempt that an episode of the trial starts with (``DRAW_ATTEMPT``).
LAYOUT_ATTEMPT = 'robodojo.layout_attempt'

# The fields of a reset token.
TOKEN_TASK = 'task'
TOKEN_LAYOUT_SET = 'layout_set'
# The fields of a reset draw: the layout in the layout set, and the seed of RoboDojo's random choices in the episode.
DRAW_LAYOUT = 'layout'
DRAW_SEED = 'seed'
# The number of the attempt that the reset starts with, from 1. A trial that runs a layout again counts on.
DRAW_ATTEMPT = 'attempt'

# The fault of an episode that RoboDojo finds unstable: at reset, the layout fails RoboDojo's stability check in each
# attempt; after a step, the task marks the episode unstable. RoboDojo's own eval leaves such a layout out of its count.
FAULT_UNSTABLE_LAYOUT = 'unstable_layout'
# The field of a step result that counts the attempts of the layout so far: 1 for a layout that passes RoboDojo's
# stability check at once in the first episode of its trial.
LAYOUT_ATTEMPTS = 'layout_attempts'
# The most attempts of a layout in one trial. A reset that fails the stability check and an episode that the task marks
# unstable use one attempt each. The env resets again, and the eval runs the episode again, up to this limit.
MAX_LAYOUT_ATTEMPTS = 3

# The privileged fields of an observation. The eval records each one, and the policy never gets them.
# The pose of each object as RoboDojo's checks read it: ``.<object>`` -> [x, y, z, qw, qx, qy, qz] in the env frame.
# ``<object>`` is the label of the object in the layout, or RoboDojo's instance name for an object with no label.
OBJECT_POSE = 'object_pose'
# RoboDojo's counters of the task's checks after the last step: ``.<counter>`` -> its value.
# RoboDojo's reward is 1 when no check is left and each query count equals its target.
CHECKS = 'checks'
# The stages of the check list that RoboDojo did not pass yet. RoboDojo checks them in order.
CHECKS_LEFT = 'left'
CHECKS_TRIGGER_LEFT = 'trigger_left'
CHECKS_FINAL_LEFT = 'final_left'
# Per query, the count of steps on which its checks held, and the count that the task asks for. A count above its
# target fails the episode.
CHECKS_QUERY_COUNTS = 'query_counts'
CHECKS_QUERY_TARGETS = 'query_targets'
CHECKS_TRIGGER_QUERY_COUNTS = 'trigger_query_counts'
CHECKS_TRIGGER_QUERY_TARGETS = 'trigger_query_targets'
# RoboDojo's process score after the last step, from 0 to 100. At the end of an episode that RoboDojo ends, it is the
# score of RoboDojo's own eval, which scores a failed episode as this score / 100.
PROCESS_SCORE = 'process_score'

# The gripper command that RoboDojo last applied to each arm, 1 for open: ``.<arm>`` -> the value. RoboDojo limits a
# command to a part of the range around the measured opening, and gives its policies the limited command as the state of
# the gripper. The wire grip is the measured closure.
COMMANDED_GRIP = 'commanded_grip'

# RoboDojo's eval config of the dual ARX X5 robot, in its ``env_cfg`` directory.
EVAL_CONFIG = 'arx_x5'
# The section of the eval config that holds the collect rate, in Hz: the env takes one action at each tick.
EVAL_CONFIG_OBSERVATION = 'observation'
EVAL_CONFIG_COLLECT_FREQ = 'collect_freq'

# RoboDojo's action key of the pose target of an arm, link 6 in the env frame as [x, y, z, qw, qx, qy, qz].
POSE_TARGET = '{arm}_ee_pose'

# The arms of the robot, as the wire names them: the prefix of RoboDojo's arm names (``left_arm``, ``right_arm``).
ARMS = ('left', 'right')

# The cameras RoboDojo renders, as the env's observation names them.
HEAD_CAMERA = 'cam_head'
LEFT_WRIST_CAMERA = 'cam_left_wrist'
RIGHT_WRIST_CAMERA = 'cam_right_wrist'
