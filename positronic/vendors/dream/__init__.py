"""Dream-1 of Dream Labs, a hosted bimanual YAM policy, served over positronic's session protocol. NOTICE states the
terms of its API."""

from positronic import keys

# The YAM station observation of DreamAPI, as `examples/yam_mujoco/dream_control.py` of the Dream SDK sends it. The
# serve computes each hand's pose from these joints, so the client needs no IK.
JOINT_POS = 'state.{slot}.joint_pos'
GRIPPER_POS = 'state.{slot}.gripper_pos'
FRAME_WINDOW = 'image_window.{camera}'
PROMPT = 'prompt'
# The station slot of each arm.
ARM_SLOTS = {keys.LEFT_ARM: 'arm_l', keys.RIGHT_ARM: 'arm_r'}
# The station cameras: the top view and the two wrist views.
TOP_CAMERA = 'top'
LEFT_CAMERA = 'left'
RIGHT_CAMERA = 'right'
CAMERAS = (TOP_CAMERA, LEFT_CAMERA, RIGHT_CAMERA)
# The station robot fields. The serve executes its joint head, adds no joint speed cap of its own, and reads 1.0 as an
# open gripper.
STATION_ROBOT = {
    'robot.arm': 'yam',
    'robot.exec_head': 'joint',
    'robot.max_joint_vel_rad_s': 0.0,
    'robot.gripper_open': 1.0,
}
# The reply fields: per arm, rows of 6 joints and then the gripper opening, 0 closed to 1 open.
CHUNKS = {keys.LEFT_ARM: 'q_l_chunk', keys.RIGHT_ARM: 'q_r_chunk'}

# The fields of the request that the codec builds for `server.py`: the observation that DreamAPI reads, and the frame
# window of each camera, oldest frame first.
OBSERVATION = 'observation'
FRAMES = 'frames'
# The field of that request that holds how many rows of its current chunk the client plays after the observation. The
# chunk that answers the request starts after them.
ROWS_AHEAD = 'rows_ahead'
START_PREDICTION = 'dream.start_prediction'
READ_PREDICTION = 'dream.read_prediction'
PREDICTION_SECONDS = 'dream.prediction_seconds'
# The observation field that holds the head camera image bounded to `HEAD_UPLOAD_SIZE`. The client stack of
# `server.pipeline` makes it, and `codecs.DreamObservationCodec` reads it.
HEAD_VIEW = 'dream.head_view'

FPS = 20.0
VIDEO_FPS = 5
# The policy's view of each camera. DreamAPI scales a larger frame to it.
FRAME_SIZE = (320, 176)
# DreamAPI also plans on the head camera frame as sent, and refuses a smaller one.
HEAD_FRAME_SIZE = (640, 360)
# The size of the frame that the server sends for each station camera.
SENT_FRAME_SIZES = {TOP_CAMERA: HEAD_FRAME_SIZE, LEFT_CAMERA: FRAME_SIZE, RIGHT_CAMERA: FRAME_SIZE}
# A 4:3 to 16:9 view bounded to this square retains the full resolution of the model's centre crop.
UPLOAD_SIZE = (FRAME_SIZE[0], FRAME_SIZE[0])
# A 16:10 or 16:9 view bounded to this square keeps more than `HEAD_FRAME_SIZE` after the crop to the policy's aspect,
# so the server scales it once, down.
HEAD_UPLOAD_SIZE = (960, 960)
