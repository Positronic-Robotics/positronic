"""The keys of the robot model an episode carries, of the frame each of its pose signals is stated in, and of the
settings each arm runs with."""

# The robot type an episode records as a static: ``i2rt_yam``, ``droid``.
ROBOT = 'robot'
# The robot model, carried in episode statics for the transforms that solve against it (``IKJointsAction``).
URDF = 'urdf'
JOINT_NAMES = 'joint_names'
# The mesh files that ``URDF`` names, by file name, as bytes.
MESHES = 'meshes'
# The gripper spec the viewer drives: the signal it reads, the joints it moves, their travel at full closure.
GRIPPER = 'gripper'
GRIPPER_SIGNAL = 'signal'
GRIPPER_JOINTS = 'joints'
GRIPPER_TRAVEL = 'travel'

# The workspace box that an arm's guard holds when its driver connects. It is an arm meta key and an observation key.
WORKSPACE_BOUNDS = 'workspace_bounds'
# The 16 hex digits that the guard reports for the box, its pose of the arm base in the rig frame (4x4), and its sides.
BOUNDS_HASH = 'hash'
BOUNDS_BASE_POSE = 'base_pose'
BOUNDS_SIDES = 'sides'
# The most speed, m/s, at which a finger pad meets a side that it may pass, and the most force, N, with which the arm
# presses a pad past a side.
BOUNDS_TOUCH_SPEED = 'touch_speed'
BOUNDS_PRESS_CAP = 'press_cap'
# One side: a point x is inside when normal . x + offset >= 0. The kind is `surface` or `virtual`. An allowance, m, is
# how far past the side a finger pad or a rigid part may go; a negative allowance is a margin inside the side.
SIDE_NAME = 'name'
SIDE_KIND = 'kind'
SIDE_NORMAL = 'normal'
SIDE_OFFSET = 'offset'
SIDE_PAD_ALLOWANCE = 'pad_allowance'
SIDE_RIGID_ALLOWANCE = 'rigid_allowance'

# Where each pose signal sits, keyed by the signal, as dumped ``models.EEFrame`` entries. A rig, a recording and a
# policy that reads poses state it.
EE_FRAMES = 'ee_frames'

# The gravity torque factor per joint that an arm's controller reports.
GRAVITY_COMP_FACTOR = 'gravity_comp_factor'
# The mass of the end effector that an arm's controller compensates gravity with, in kg; None keeps its model's.
EE_MASS = 'ee_mass'
# The Coulomb friction torque per joint that an arm's controller adds, in Nm, and whether it adds it.
COULOMB_FRICTION = 'coulomb_friction'
USE_COULOMB_FRICTION = 'use_coulomb_friction'
# How an arm's controller fades that friction at low speed, as a dumped ``FrictionFade``: none below one speed and
# all of it from another, in rad/s. None adds the friction at any speed.
COULOMB_FRICTION_FADE = 'coulomb_friction_fade'
# The cap that an arm's driver puts on the force its gripper closes with, in newtons; None sets no cap.
GRIPPER_FORCE_CAP = 'gripper_force_cap'
# How an arm's driver closes its gripper, as a dumped ``GraspTuning``: with one, the force cap acts in the launch of a
# close and after a touch. None runs the force cap at all times.
GRIPPER_GRASP_TUNING = 'gripper_grasp_tuning'
# The force that an arm's controller holds a stalled gripper with, in newtons, as the controller reports it.
GRIPPER_STALL_FORCE_LIMIT = 'gripper_stall_force_limit'
# The motor temperatures at which an arm's driver stops the arm and opens it again, as a dumped ``heat.HeatLimits``.
HEAT_LIMITS = 'heat_limits'

# The factor in (0, 1] that an arm's controller scales its speed, acceleration and jerk limits with.
RELATIVE_DYNAMICS_FACTOR = 'relative_dynamics_factor'
# The payload at the flange that an arm's controller adds to its model, as a dumped ``franka.Load``.
LOAD = 'load'
# The collision thresholds that an arm's controller stops the arm at, by the name of each argument of its
# ``set_collision_behavior``: per joint in Nm, and per axis in N and Nm.
COLLISION_THRESHOLDS = 'collision_thresholds'
# Under an ``Impedance`` mode, the speed in rad/s at which an arm's reference moves each joint to a new target, and the
# most speed in m/s at which it moves the gripper point. None caps nothing.
MAX_REFERENCE_SPEED = 'max_reference_speed'
MAX_GRIPPER_POINT_SPEED = 'max_gripper_point_speed'
# Whether an arm's guard stops each joint move before two parts of the arm come too close, and the parts fixed to the
# arm that its guard checks, each a dumped ``guard.Attachment``.
CLIP_SELF_COLLISION = 'clip_self_collision'
# The gaps in m that an arm's guard keeps to the other arm of a pair: between two links, and beside a part of a hand
# (``arm_to_arm.SharedSpace``). None keeps no gap.
ARM_GAP = 'arm_gap'
HAND_GAP = 'hand_gap'
ATTACHMENTS = 'attachments'
# Whether a side of the box of an arm's guard takes only the part of a move toward it, so that the arm goes on along the
# side, else it stops or slows the whole move.
SLIDE_ALONG_SIDES = 'slide_along_sides'
# The most speed at which a part of an arm that slides nears a side, in 1/s of its distance to the side.
SLIDE_APPROACH_PER_S = 'slide_approach_per_s'
# Whether two parts of an arm at the limit of their clearance take only the part of a move toward each other, so that
# the arm goes on along its own link, else they stop the whole move.
SLIDE_ALONG_OWN_LINKS = 'slide_along_own_links'
# The lowest and the highest angle in radians that an arm lets a target of joint 1 have, where the user set them.
JOINT1_RANGE = 'joint1_range'
# Whether an arm's guard holds the gripper at a side by the hulls of its meshes, else by its capsules.
GRIPPER_HULLS = 'gripper_hulls'
