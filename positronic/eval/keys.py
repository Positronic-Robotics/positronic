"""The keys a trial writes: what it readies, the conditions it runs under and the verdict it ends on."""

from eval_vocabulary import episode as vocabulary
from eval_vocabulary.episode import BENCHMARK_TASK

# How a trial ended, in its episode's statics: the harness's ``TERMINATED``, False when the budget ran out, the env's
# ``SUCCESS``, which a failure can leave absent, ``ENDED_BY``, who ended it when the env did not, and ``POLICY_END``,
# what the policy said when it ended it.
from eval_vocabulary.episode import ENDED_BY as ENDED_BY
from eval_vocabulary.episode import POLICY_END as POLICY_END
from eval_vocabulary.episode import SUCCESS as SUCCESS
from eval_vocabulary.episode import TERMINATED as TERMINATED
from eval_vocabulary.episode import EndedBy as EndedBy

# The namespace of the names that a trial owns in its record. Each name of a ``done`` payload is under it.
NAMESPACE = 'eval'
# The fault of a trial that ended because the robot could not go on: as the env names it, or the ``FaultKind`` value
# of the device fault that the harness ended it on, such as ``overheat``. Absent for any other trial.
FAULT = 'eval.fault'

DURATION = 'eval.duration'

# The names of what a trial readies before it opens. ``Embodiment.prepare_handlers`` is keyed by them, and so
# is what a ``Task`` asks for. A rig with two arms names its arms ``arm.{side}`` and its grippers
# ``gripper.{side}``. ``SCENE`` means the world this trial runs in is ready, drawn by whichever handler the
# embodiment binds.
ARM = 'arm'
GRIPPER = 'gripper'
SCENE = 'scene'

# The 3D viewer's pointers into an episode: which signals carry joint angles, which carry poses. One arm per
# ``JOINT_SIGNALS`` entry, each running ``URDF`` and standing where ``MOUNTS`` places it, keyed by that signal.
JOINT_SIGNALS = 'joint_signals'
POSE_SIGNALS = 'pose_signals'
MOUNTS = 'mounts'

# What the trial charged each model call on the episode clock, an ``InferenceCharge`` value. ``wall`` on a real rig
# whatever the task asked, since it cannot hold the world still while the model thinks.
INFERENCE_CHARGE = 'eval.inference_charge'
# The most seconds per wall second that a simulated trial's clock advanced, where the trial capped it.
MAX_REAL_TIME_FACTOR = 'eval.max_real_time_factor'


# True when the episode started with an operator override of the trial's instruction.
INSTRUCTION_OVERRIDDEN = 'eval.instruction_overridden'
INSTRUCTION = vocabulary.INSTRUCTION

# The conditions the trial ran under, stamped into its episode's statics. ``UNIVERSE`` is ``'sim'`` or
# ``'real'``; ``TIMEOUT`` is absent from an episode whose task set no budget.
UNIVERSE = 'eval.universe'
EMBODIMENT = 'eval.embodiment'
TIMEOUT = 'eval.timeout'
# The config that built the rig, with the defaults of each target and each secret redacted.
RIG_CONFIG = 'rig.config'

# A trial's place in its eval's sweep, stamped into every trial's params and recorded in its episode's
# statics. ``SEED`` also rides an env's reset token, where absent means the env draws its own.
SEED = vocabulary.SEED
TRIAL_INDEX = 'eval.trial_index'
TRIAL_COUNT = 'eval.trial_count'

# The id of the task a trial runs, as the benchmark names it. The episode records it; positronic never reads
# inside it.
TASK = BENCHMARK_TASK

# The chunk schedule's waypoint counters, keyed f'{SCHEDULE}.{DROPPED}' under ``policy.keys.POLICY_META``.
# ``DROPPED`` counts a due waypoint that a later waypoint replaced.
SCHEDULE = 'eval.schedule'
SCHEDULED = 'scheduled'
EMITTED = 'emitted'
DROPPED = 'dropped'
# Milliseconds. ``LATE_SUM_MS`` is the total lateness of the emitted waypoints. ``GAP_MAX_MS`` is the largest time
# between two emits of one chunk. ``HOLD_SUM_MS`` and ``HOLD_MAX_MS`` are the total and the longest time that the arm
# holds its last target between two chunks.
LATE_SUM_MS = 'late_sum_ms'
LATE_P50_MS = 'late_p50_ms'
LATE_P90_MS = 'late_p90_ms'
LATE_MAX_MS = 'late_max_ms'
GAP_MAX_MS = 'gap_max_ms'
HOLD_SUM_MS = 'hold_sum_ms'
HOLD_MAX_MS = 'hold_max_ms'
