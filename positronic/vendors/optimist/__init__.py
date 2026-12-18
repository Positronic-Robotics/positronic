"""Optimist, a bimanual policy that predicts video and then actions, served over positronic's session protocol.
NOTICE states its licence."""

# The fields of the request that the codec builds for `server.py`.
# The three model views of one sample, tiled in a row: top, left wrist, right wrist.
COMPOSITE = 'optimist.composite'
# The checker's picture of each camera in one sample, by `codecs.Camera`: the window of its tile, at the frame's own
# resolution.
FRAMES = 'optimist.frames'
# Optimist's state of the gripper poses (`wire.bimanual_state`).
POSES = 'optimist.poses'
TASK = 'optimist.task'
# The client's clock at the sample, in nanoseconds.
TIME_NS = 'optimist.time_ns'
# The id of this call, and the seconds that each finished call took, by call id.
CALL_ID = 'optimist.call_id'
FINISHED_CALLS = 'optimist.finished_calls'
REPLAN = 'optimist.replan'
MODE = 'optimist.mode'
ON_DONE = 'optimist.on_done'
GRASP = 'optimist.grasp'
# The tasks that the server has a task graph for, in its meta.
TASK_GRAPHS = 'optimist.task_graphs'
# The settings label of the server's planner broker, in its meta, or `None` with no planner.
PLANNER = 'optimist.planner'
