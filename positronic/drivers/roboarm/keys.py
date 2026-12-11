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
# How an arm's driver closes its gripper, as a dumped ``GraspTuning``: with one, the force cap of a ``capped`` close
# acts in the launch of a close and after a touch. None runs that cap at all times.
GRIPPER_GRASP_TUNING = 'gripper_grasp_tuning'
# How an arm's driver closes its gripper, as the value of a ``GripperCloseMode``.
GRIPPER_CLOSE_MODE = 'gripper_close_mode'
# The force that an arm's controller holds a stalled gripper with, in newtons, as the controller reports it.
GRIPPER_STALL_FORCE_LIMIT = 'gripper_stall_force_limit'
