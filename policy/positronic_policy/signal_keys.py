"""The canonical signal names that the policy layer reads. ``positronic.keys`` and ``positronic.drivers.roboarm.keys``
hold the rest and re-export these.

A key that a labeler also reads lives in the dependency-free ``eval_vocabulary``.
"""

from eval_vocabulary.episode import TASK as TASK

EE_POSE_SUFFIX = '.ee_pose'
POSE_SUFFIX = '.pose'

# Where each pose signal sits, keyed by the signal, as dumped ``frames.EEFrame`` entries. A rig, a recording and a
# policy that reads poses state it.
EE_FRAMES = 'ee_frames'
# The robot model, carried in episode statics for the transforms that solve against it (``IKJointsAction``).
URDF = 'urdf'
# The pose signals of a rig or a recording, each of which states its frame in ``EE_FRAMES``.
POSE_SIGNALS = 'pose_signals'
