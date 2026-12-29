"""Positronic observation names, Spirit's native fields and the session parameters."""

EE_POSE = 'robot_state.ee_pose'
GRIP = 'grip'
TASK = 'task'
WRIST_IMAGE = 'image.wrist'
EXTERIOR_IMAGE = 'image.exterior'
EXTERIOR_IMAGE_2 = 'image.exterior_2'
ROBOT_COMMAND = 'robot_command'
TARGET_EE_POSE = 'robot_command.pose'
TARGET_GRIP = 'target_grip'
GRIPPER_SITE = 'gripper'

# The camera names of the checkpoint. Spirit's own Franka client sends an exterior view as `cam_high`, the wrist view
# as `cam_left_wrist` and the other exterior view as `cam_right_wrist`.
CAM_HIGH = 'observation.images.cam_high'
CAM_LEFT_WRIST = 'observation.images.cam_left_wrist'
CAM_RIGHT_WRIST = 'observation.images.cam_right_wrist'
CAMERAS = (CAM_HIGH, CAM_LEFT_WRIST, CAM_RIGHT_WRIST)
# Width and height of every view that the checkpoint reads.
VIEW_SIZE = (320, 240)
ACTION = 'action'
# The Franka embodiment prompt of Spirit's own Franka server.
EMBODIMENT = 'franka single arm'
# DROID's control rate, at which Spirit's own Franka client plays each action.
FPS = 15.0

TYPE = 'type'
CHECKPOINT_ID = 'checkpoint_id'
ACTION_FPS = 'action_fps'
HORIZON_SEC = 'horizon_sec'
IMAGE_MAPPINGS = 'image_mappings'
COMPRESS_IMAGES = 'compress_images'
JPEG_QUALITY = 'jpeg_quality'
AUTH_TOKEN_ENV = 'AUTH_TOKEN'
