"""Where an episode records its statics, its meta and its signals, and the names that a labeler reads there.

The dataset writer imports these names, so it and a labeler cannot disagree.
"""

from enum import StrEnum

# The file in an episode's directory that holds its statics as one JSON object.
STATIC_FILE = 'static.json'
# The file in an episode's directory that holds its meta as one JSON object, and the episode's id in it.
META_FILE = 'meta.json'
UID = 'uid'

# The success that the env reports when the trial ends.
SUCCESS = 'eval.success'
# False when the trial ran out of time before it ended.
TERMINATED = 'eval.terminated'
# Who ended the trial, as an `EndedBy`, when it was not the task's own ground truth. An env's terminal leaves it absent.
ENDED_BY = 'eval.ended_by'
# The `PolicyEnd` of a trial that the policy ended. It is the policy's claim, not a verdict.
POLICY_END = 'eval.policy_end'
# The fault of a trial that ended because it could not go on, as the env or the harness names it. Absent for any other
# trial.
FAULT = 'eval.fault'
# The instruction that the policy got, as it was at the end of the trial.
TASK = 'task'
# The signal of each instruction that the policy got: a sample at the first observation, and one at each change.
INSTRUCTION = 'eval.instruction'
# The id of the task that a trial runs, as the benchmark names it.
BENCHMARK_TASK = 'eval.task'
# The seed that draws a trial's scene, in the trial's params and in its episode's statics.
SEED = 'eval.seed'

# A recorded signal is the file `<signal name><SIGNAL_FILE_SUFFIX>`.
SIGNAL_FILE_SUFFIX = '.parquet'
# Each sample's time on the timeline `<name>`, in nanoseconds, is in the column `<TIMESTAMP_COLUMN_PREFIX><name>`.
TIMESTAMP_COLUMN_PREFIX = 'ts.'
# The one time column of a signal file in the format before named timelines.
LEGACY_TIME_COLUMN = 'timestamp'
# The one time column of a video frames index in the format before named timelines.
LEGACY_FRAMES_TIME_COLUMN = 'ts_ns'
# The schema metadata key that names the timeline of either legacy time column. A file without it is on `recorded`.
TIMELINE_METADATA_KEY = b'positronic.timeline'
# The column of a signal file that holds each sample's value.
VALUE_COLUMN = 'value'

# RoboLab's progress at each step, as the vector [status, completed, total, score], with the score from 0 to 1.
SUBTASK_SIGNAL = 'subtask'
SUBTASK_COMPLETED_INDEX = 1
SUBTASK_TOTAL_INDEX = 2
SUBTASK_SCORE_INDEX = 3
# RoboLab's scene state at each step, as one signal per value:
# `<GT_STATE_SIGNAL>.<GT_STATE_OBJECTS>.<object>.<GT_STATE_POSE>`, the [x, y, z, qw, qx, qy, qz] of the object, with
# the position in the frame of the scene clone and the rotation in the world frame;
# `<GT_STATE_SIGNAL>.<GT_STATE_OBJECTS>.<object>.<GT_STATE_GRIPPER_CONTACT>`, True when RoboLab's gripper contact
# sensor touches the object. On the DROID rig that sensor is the left inner finger of the Robotiq 2F-85, at 0.1 N.
# The value is False on the frame of a reset;
# `<GT_STATE_SIGNAL>.<GT_STATE_PROGRESS>.<subtask>.<group>.<index>.<condition>`, True when RoboLab counts the
# condition at that index of the group's chain in that subtask as done. `<subtask>` is the 0-based index of the
# subtask. It equals the count at `SUBTASK_COMPLETED_INDEX` while the subtask is current. `<group>` is RoboLab's
# name for the chain, often an object name. A subtask's signals have samples while it is the current subtask, and
# on the step that completes it.
GT_STATE_SIGNAL = 'gt_state'
GT_STATE_OBJECTS = 'objects'
GT_STATE_POSE = 'pose'
GT_STATE_GRIPPER_CONTACT = 'gripper_contact'
GT_STATE_PROGRESS = 'progress'

# ABC's task evaluator records each of its metrics as the signal `<ABC_TASK_EVAL_SIGNAL>.<metric>`, under ABC's name.
ABC_TASK_EVAL_SIGNAL = 'task_eval'
# ABC's progress through the task at each step, from 0 to 1. ABC scores progress as its maximum over the episode.
ABC_REWARD_SIGNAL = f'{ABC_TASK_EVAL_SIGNAL}.reward'

# A MolmoSpaces task records each numeric entry of its info at each step as `<MOLMO_TASK_METRICS_SIGNAL>.<entry>`.
# `MOLMO_REWARD_SIGNAL` is the task's own reward at that step, which MolmoSpaces defines per task.
MOLMO_TASK_METRICS_SIGNAL = 'task_metrics'
MOLMO_REWARD_SIGNAL = f'{MOLMO_TASK_METRICS_SIGNAL}.reward'

# RoboDojo's process score at each step, from 0 to `ROBODOJO_PROCESS_SCORE_MAX`. RoboDojo scores a failed episode as
# its last value over that maximum.
ROBODOJO_PROCESS_SCORE_SIGNAL = 'process_score'
ROBODOJO_PROCESS_SCORE_MAX = 100.0
# RoboDojo's counters of the task's checks at each step, one signal per counter: `<ROBODOJO_CHECKS_SIGNAL>.<counter>`.
ROBODOJO_CHECKS_SIGNAL = 'checks'
# The pose of each object of a RoboDojo layout at each step, as one signal per object:
# `<ROBODOJO_OBJECT_POSE_SIGNAL>.<object>`, the [x, y, z, qw, qx, qy, qz] of the object in the env frame.
ROBODOJO_OBJECT_POSE_SIGNAL = 'object_pose'
# The last gripper command of each RoboDojo arm at each step, 1 for open: `<ROBODOJO_COMMANDED_GRIP_SIGNAL>.<arm>`.
ROBODOJO_COMMANDED_GRIP_SIGNAL = 'commanded_grip'
# The `FAULT` of a RoboDojo trial whose layout RoboDojo finds unstable. RoboDojo's own eval leaves such a layout out of
# its count.
ROBODOJO_UNSTABLE_LAYOUT_FAULT = 'unstable_layout'
# The layout set of a RoboDojo trial (0, 1 or 2) and the number of its layout in that set, in the trial's params and in
# its episode's statics.
ROBODOJO_LAYOUT_SET = 'robodojo.layout_set'
ROBODOJO_LAYOUT = 'robodojo.layout'
# The attempt of its layout that an episode starts with, from 1, in the trial's params and in its episode's statics. An
# episode that runs a layout again counts on from `ROBODOJO_LAYOUT_ATTEMPTS` of the episode before it.
ROBODOJO_LAYOUT_ATTEMPT = 'robodojo.layout_attempt'
# The attempts of the layout of a trial up to the end of an episode. A reset that RoboDojo finds unstable uses one
# attempt too, so an episode can use more than one.
ROBODOJO_LAYOUT_ATTEMPTS = 'eval.layout_attempts'
# The most attempts of a layout in one trial. An episode with `ROBODOJO_UNSTABLE_LAYOUT_FAULT` and fewer attempts is run
# again. With this many, the trial has no score.
ROBODOJO_MAX_LAYOUT_ATTEMPTS = 3


class EndedBy(StrEnum):
    """Who ended a trial that the task's own ground truth did not end. A recorded value never changes."""

    # A person at the station ended the trial: a button on a console, or a key.
    OPERATOR = 'operator'
    # The policy ended the trial: its run returned a `PolicyEnd`.
    POLICY = 'policy'
    # The station ended the trial: its software cancelled the trial, and no person and no policy ended it.
    STATION = 'station'


class PolicyEnd(StrEnum):
    """What a policy says about its attempt when it ends the trial. A recorded value never changes."""

    # The policy thinks that it did the task.
    COMPLETE = 'complete'
    # The policy stops before it did the task.
    GIVE_UP = 'give_up'
