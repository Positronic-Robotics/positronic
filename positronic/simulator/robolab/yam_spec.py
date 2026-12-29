"""The two-arm i2rt YAM robot of the RoboLab env server, and the action that the wire commands map to.

RoboLab's interpreter imports this module as a top-level ``yam_spec``, so it uses only Python and numpy.

Frames:

- The robot root is the centre of the bottom face of the base plate (link ``base_plate``). x points forward from the
  arms, y to the left arm, z up. The root is at the env origin, on the plane of the task table top.
- Each arm base frame is at the bottom of its arm base (the i2rt URDF frame), ``BASE_UNDER_PLATE_TOP`` under the top
  face of the plate.
- The link ``<side>_gripper`` is at ``GRIPPER_SITE`` of the i2rt model, the point that the rig reports poses at.
"""

import copy
import functools
import logging
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

if __package__:
    from positronic.simulator.env_server import arm_action, dls_ik, protocol
    from positronic.simulator.robolab import keys
else:
    import arm_action  # pyright: ignore[reportMissingImports]
    import dls_ik  # pyright: ignore[reportMissingImports]
    import keys  # pyright: ignore[reportMissingImports]
    import protocol  # pyright: ignore[reportMissingImports]

logger = logging.getLogger(__name__)

# The arm sides, as the wire channels and ``positronic.keys.BIMANUAL_ARMS`` name them. A test keeps them the same.
LEFT, RIGHT = 'left', 'right'
SIDES = (LEFT, RIGHT)
ARM_JOINTS = tuple(f'joint{i}' for i in range(1, 7))
# joint7 moves tip_left and joint8 moves tip_right. joint8 is a URDF mimic of joint7 (the rack couples them).
FINGER_JOINT = 'joint7'
FINGER_MIMIC_JOINT = 'joint8'
FINGER_LINKS = ('tip_left', 'tip_right')
WRIST_LINK = 'link6'
GRIPPER_SITE = 'gripper'
# Finger travel per finger. At 0 the pads meet on the wrist axis; at 0.0475 the gap is 95 mm.
FINGER_CLOSED = 0.0
FINGER_OPEN = 0.0475

# The bases are 0.61 m apart, in line and parallel, on a 0.003 m plate, as on the rig. A base frame is 9.5 mm under the
# top of the plate, as on every YAM mount: the base meshes stand that much into the plate.
MOUNT_Y = 0.305
PLATE_THICKNESS = 0.003
BASE_UNDER_PLATE_TOP = 0.0095
# The plate is a box under both bases, from x -0.23 to 0.04, as `yambox_plate` of `positronic.cfg.hardware.roboarm`
# gives it. A base footprint is x +-0.035, y +-0.1 about its mount.
PLATE_SIZE = (0.27, 0.76)
PLATE_CENTER_X = -0.095
# The robot root in the world frame of the rig recordings: the bottom of the plate, on the table top.
ROOT_IN_RIG_WORLD = (0.30, 0.0, 0.30)

# Arm drives: the i2rt gains, the peak motor torques, and assumed velocity limits (the URDF has 1 rad/s placeholders).
# The sim robot has gravity off, as the real arm compensates it.
ARM_STIFFNESS = (80.0, 80.0, 80.0, 10.0, 10.0, 10.0)
ARM_DAMPING = (5.0, 5.0, 5.0, 1.5, 1.5, 1.5)
ARM_EFFORT = (28.0, 28.0, 28.0, 10.0, 10.0, 10.0)
ARM_VELOCITY = (5.0, 5.0, 5.0, 20.0, 20.0, 20.0)
ARM_ARMATURE = (0.032, 0.032, 0.032, 0.0018, 0.0018, 0.0018)
# A finger collider material combines its friction with the other part by 'max', as MuJoCo does at equal priority. A
# pad friction above the part's friction is then the contact friction, as ABC's priority 2 pads make it.
FINGER_FRICTION_COMBINE = 'max'
# The i2rt joint limits.
ARM_LIMITS = (
    (-2.61799, 3.14159),
    (0.0, 3.66519),
    (0.0, 3.14159),
    (-1.69297, 1.5708),
    (-1.5708, 1.5708),
    (-2.0944, 2.0944),
)
# The start pose of the YAM driver: the Menagerie "home" keyframe, folded up and back.
HOME_JOINTS = (0.0, 1.047, 1.047, 0.0, 0.0, 0.0)

# ``GRIPPER_SITE`` in the wrist link, as ``positronic.drivers.roboarm.models`` attaches it to the i2rt model.
GRIPPER_SITE_XYZ = (0.0408, 0.0, -0.1377)
GRIPPER_SITE_RPY = (3.1415926536, 0.0, -1.5707963268)

# Finger collision boxes in the wrist link with the fingers closed, for tip_left. tip_right is the mirror in y.
# The pad face is the plane y = 0 between z -0.146 and -0.078. The carriage is the part below the gripper housing.
PAD_BOX, CARRIAGE_BOX = 'pad', 'carriage'
FINGER_BOXES = {
    PAD_BOX: {'center': (0.0, -0.004, -0.112), 'size': (0.018, 0.008, 0.068)},
    CARRIAGE_BOX: {'center': (0.0, -0.0125, -0.078), 'size': (0.068, 0.021, 0.024)},
}
# The point midway between the pads of one hand, in the wrist link.
PAD_MIDDLE_IN_WRIST = (FINGER_BOXES[PAD_BOX]['center'][0], 0.0, FINGER_BOXES[PAD_BOX]['center'][2])

# The 14 action values: per arm the six joint targets in rad, then the grip (0 open, 1 closed, linear between).
ACTION_TERMS = tuple(
    term
    for side in SIDES
    for term in (
        (f'{side}_arm', tuple(f'{side}_{j}' for j in ARM_JOINTS)),
        (f'{side}_gripper', (f'{side}_{FINGER_JOINT}',)),
    )
)
ACTION_DIM = sum(len(joints) for _, joints in ACTION_TERMS)

# The proprioception terms of an arm: the joints, the grip (0 open, 1 closed), and the ``<side>_gripper`` link pose in
# the robot root frame. ``proprio_term`` names a term of one arm.
PROPRIO_JOINT_POS = 'arm_joint_pos'
PROPRIO_GRIP = 'gripper_pos'
PROPRIO_EE_POS = 'ee_pos'
PROPRIO_EE_QUAT = 'ee_quat'


def proprio_term(side: str, term: str) -> str:
    return f'{side}_{term}'


def finger_label(side: str, finger: str) -> str:
    return f'{side}_{finger}'


# How far a collider's edge may lie from the edge of its ``FINGER_BOXES`` box, in m.
FINGER_BOX_TOLERANCE = 0.002


def finger_box(edges: tuple[float, ...]) -> str | None:
    """The name of the ``FINGER_BOXES`` box whose edges, in any order, match ``edges`` within
    ``FINGER_BOX_TOLERANCE``; None when no box matches.

    The URDF importer does not keep the names of the collisions, so the size tells the pad from the carriage.
    """
    found = sorted(edges)
    for name, box in FINGER_BOXES.items():
        if all(abs(a - b) <= FINGER_BOX_TOLERANCE for a, b in zip(found, sorted(box['size']), strict=True)):
            return name
    return None


# The RoboLab labels. A contact sensor label must match one prim per env, so each finger has a label of its own. The
# group of a side covers both fingers of that hand, and the group ``CONTACT_GRIPPERS`` covers all four fingers.
CONTACT_GRIPPERS = 'gripper'
CONTACT_GRIPPER = {
    **{
        finger_label(side, finger): f'{{ENV_REGEX_NS}}/robot/{side}_{finger}'
        for side in SIDES
        for finger in FINGER_LINKS
    },
    **{side: [finger_label(side, finger) for finger in FINGER_LINKS] for side in SIDES},
    CONTACT_GRIPPERS: [finger_label(side, finger) for side in SIDES for finger in FINGER_LINKS],
}
EE_RECORDER_BODIES = {f'{side}_ee_pose': f'{side}_{GRIPPER_SITE}' for side in SIDES}
GRIPPER_CLOSURE = {
    side: {'asset': 'robot', 'joint': f'{side}_{FINGER_JOINT}', 'open': FINGER_OPEN, 'closed': FINGER_CLOSED}
    for side in SIDES
}

# The robot stand: a static box under the plate, from the plate down past the floor (robot frame).
STAND_X = (-0.25, 0.04)
STAND_Y = (-0.50, 0.50)
STAND_Z = (-0.75, 0.0)

# The single-arm i2rt model that the two arms copy, as ``positronic.drivers.roboarm.models`` reads it.
I2RT_URDF = Path(__file__).resolve().parents[2] / 'assets' / 'i2rt_yam' / 'yam.urdf'


@dataclass(frozen=True)
class CameraSpec:
    """A pinhole camera at ``pos``, ``rot_wxyz`` in the frame of ``parent`` (a robot link). Axes: x right, y up, look
    along -z."""

    parent: str
    pos: tuple[float, float, float]
    rot_wxyz: tuple[float, float, float, float]
    horizontal_aperture: float
    vertical_aperture: float


# The rig records the cameras at SVGA (960 x 600), rectified, with square pixels.
CAMERA_WIDTH, CAMERA_HEIGHT = 960, 600
CAMERA_FOCAL_LENGTH = 2.8


def _apertures(focal_px: float) -> tuple[float, float]:
    """The horizontal and vertical apertures that give a focal length of ``focal_px`` pixels."""
    return CAMERA_FOCAL_LENGTH * CAMERA_WIDTH / focal_px, CAMERA_FOCAL_LENGTH * CAMERA_HEIGHT / focal_px


# Fitted to recordings of the YAM rig: the top camera to the arm outlines, each wrist camera to its finger outlines.
# The fit put the top camera 0.893 m above the arm base frames.
CAMERAS = {
    keys.TOP_CAMERA: CameraSpec(
        'base_plate',
        (-0.1274, 0.049, PLATE_THICKNESS - BASE_UNDER_PLATE_TOP + 0.893),
        (0.658569, 0.25417, -0.22937, -0.670129),
        *_apertures(364.8),
    ),
    keys.LEFT_WRIST_CAMERA: CameraSpec(
        f'{LEFT}_{WRIST_LINK}', (-0.0624, 0.0035, -0.1163), (0.680659, -0.2334, -0.21422, 0.660559), *_apertures(322.5)
    ),
    keys.RIGHT_WRIST_CAMERA: CameraSpec(
        f'{RIGHT}_{WRIST_LINK}',
        (-0.0636, -0.0044, -0.1153),
        (0.662851, -0.20269, -0.23956, 0.679821),
        *_apertures(323.5),
    ),
}


@dataclass(frozen=True)
class Look:
    """How a station's scene is lit and how its arms show, in place of RoboLab's sphere light and home office.

    ``sun`` is the intensity of one distant light that points straight down. ``ambient`` is RTX's constant ambient
    light, ``/rtx/sceneDb/ambientLightIntensity``, which reaches every surface the same, as MuJoCo's headlight ambient
    does. ``arm_rgb`` is one diffuse colour on every robot link. ``render_settings`` are carb settings that the env sets
    after each build, since a new env sets RTX's defaults again.
    """

    sun: float
    ambient: float
    arm_rgb: tuple[float, float, float]
    render_settings: Mapping[str, Any]

    def settings(self) -> dict[str, Any]:
        """The carb settings of the look: ``render_settings`` and the ambient light."""
        return {**self.render_settings, AMBIENT_SETTING: self.ambient, AMBIENT_COLOR_SETTING: AMBIENT_COLOR}


AMBIENT_SETTING = '/rtx/sceneDb/ambientLightIntensity'
AMBIENT_COLOR_SETTING = '/rtx/sceneDb/ambientLightColor'
AMBIENT_COLOR = (0.1, 0.1, 0.1)  # RTX's default, kept so that ``ambient`` keeps its calibration


@dataclass(frozen=True)
class GripRamp:
    """The speeds, in m/s, at which a finger target moves to the commanded grip."""

    close: float
    open: float

    def step(self, target: Any, goal: Any, dt: float) -> Any:
        """``target`` moved toward ``goal`` for ``dt`` seconds. Both are finger travels, as numpy or torch arrays."""
        return target + (goal - target).clip(-self.close * dt, self.open * dt)


@dataclass(frozen=True)
class Fingers:
    """The drive of each finger joint, and the shape and the friction of the finger colliders.

    ``effort`` caps the grasp force of each finger. ``velocity`` is the PhysX speed limit, which also lowers the force
    of a stalled finger. ``ramp`` None sets the finger target to the commanded grip at once. ``armature`` None keeps the
    value of the URDF import. ``tip_meshes`` takes the outline of the i2rt tip in place of ``FINGER_BOXES``. A friction
    of None leaves those colliders on the scene's default material.
    """

    stiffness: float  # N/m
    damping: float  # N s/m
    effort: float  # N
    velocity: float  # m/s
    ramp: GripRamp | None
    armature: float | None  # kg
    tip_meshes: bool
    pad_friction: float | None
    carriage_friction: float | None


# The drive values are assumed: no measured grasp force of the linear_4310 gripper is available. The closing speed is
# measured on the YAM rig.
YAMBOX_FINGERS = Fingers(
    stiffness=10000.0,
    damping=50.0,
    effort=40.0,
    velocity=0.2,
    ramp=GripRamp(close=0.0875, open=0.2),
    armature=None,
    tip_meshes=True,
    pad_friction=None,
    carriage_friction=None,
)
# The ``finger`` class of ABC's YAM model: a position actuator of kp 400 and kv 14 with no force range, armature 0.1.
# ABC caps neither the force nor the speed; kp 400 over the 0.0475 m travel gives at most 19 N, so these caps never
# bind. The pads are ABC's pad boxes, friction 4.0 at priority 2; the carriage is ABC's finger capsules, friction 2.0.
# The joint frictionloss of 0.1 N stays out: PhysX's joint friction is a coefficient, not a force.
ABC_FINGERS = Fingers(
    stiffness=400.0,
    damping=14.0,
    effort=100.0,
    velocity=10.0,
    ramp=None,
    armature=0.1,
    tip_meshes=False,
    pad_friction=4.0,
    carriage_friction=2.0,
)


@dataclass(frozen=True)
class WristCase:
    """A camera case on each wrist link: a visual mesh of colour ``rgb``, and a sphere collider at the case origin."""

    mesh: Path
    xyz: tuple[float, float, float]  # the case origin in the wrist link
    rpy: tuple[float, float, float]
    rgb: tuple[float, float, float]
    collider_radius: float  # m


def case_link(side: str) -> str:
    return f'{side}_d405'


# ABC's wrist D405, the body ``<side>_camera_d405`` of ABC's YAM model: pos (-0.0107, 0.095, 0.062) and quat (0.906,
# 0.423, 0, 0) in ABC's ``link_6``, a mesh of rgba (0.22, 0.22, 0.24) and a 0.02 m sphere that collides. ABC's
# ``link_6`` is at (0, 0, 0.0003) in ``WRIST_LINK``, turned by rows (0, -1, 0), (-1, 0, 0), (0, 0, -1).
ABC_WRIST_CASE = WristCase(
    mesh=Path(__file__).resolve().parents[2] / 'assets' / 'abc_d405' / 'd405.stl',
    xyz=(-0.095, 0.0107, -0.0617),
    rpy=(-2.2679758181066116, 0.0, -1.5707963267948966),
    rgb=(0.22, 0.22, 0.24),
    collider_radius=0.02,
)


@dataclass(frozen=True, eq=False)
class Station:
    """Where the two arms stand and how the env sees and steps them: one station of the robot.

    ``YAMBOX`` is the YAM rig, ``ABC`` the station of the Amazon ABC sim scenes with their arm bases at z 0.76. The arms
    are the same at each; the mounts, the plate, the stand, the start pose, the cameras, the control period, the finger
    drive and friction and the wrist case differ.
    """

    mount_y: float  # each arm base at y +-mount_y
    mount_z: float  # the top of what the arm bases stand on (the rig's plate) is this far above the table plane
    plate: bool  # a plate box of ``PLATE_SIZE``, ``mount_z`` thick, under the bases: the rig has one, ABC none
    root_in_world: tuple[float, float, float]  # the robot root in the world frame that poses go in and out in
    stand: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]  # x, y, z ranges, robot frame
    stand_visible: bool
    home_joints: Mapping[str, tuple[float, ...]]  # the start joints of each arm, by side
    cameras: Mapping[str, CameraSpec]
    camera_size: tuple[int, int]  # width, height in pixels
    physics_dt: float  # s
    decimation: int  # physics steps per action
    look: Look | None  # None keeps RoboLab's sphere light, home office background and the URDF import's colours
    fingers: Fingers
    wrist_case: WristCase | None


YAMBOX = Station(
    mount_y=MOUNT_Y,
    mount_z=PLATE_THICKNESS,
    plate=True,
    root_in_world=ROOT_IN_RIG_WORLD,
    stand=(STAND_X, STAND_Y, STAND_Z),
    stand_visible=True,
    home_joints=dict.fromkeys(SIDES, HOME_JOINTS),
    cameras=CAMERAS,
    camera_size=(CAMERA_WIDTH, CAMERA_HEIGHT),
    physics_dt=1 / 120,
    decimation=8,
    look=None,
    fingers=YAMBOX_FINGERS,
    wrist_case=None,
)

# positronic's ABC eval renders ABC's cameras at 416 x 260, with square pixels.
_ABC_CAMERA_SIZE = (416, 260)


def _fovy_apertures(fovy_deg: float, size: tuple[int, int]) -> tuple[float, float]:
    """The horizontal and vertical apertures of a vertical field of view, for square pixels of ``size``."""
    vertical = 2 * CAMERA_FOCAL_LENGTH * math.tan(math.radians(fovy_deg) / 2)
    return vertical * size[0] / size[1], vertical


# ABC's put_bottles scene lights everything with a headlight of ambient 0.4 and one directional light from straight
# above, of diffuse 0.3; its arms are its material ``black``, 0.3 grey. MuJoCo writes albedo times light to the image
# with no gamma, and the RoboLab camera does the same with RTX's light under tonemap op 0 (clamp): the ABC scene
# builder (lab-in-sim ``robolab/abc_tasks/build.py``) keeps the colours raw. Measured on an RTX PRO 6000 with Isaac
# Sim 5.0 (lab-in-sim session abclook1): a distant light of intensity 1 gives light 1.0 on a level surface, and an
# ambient intensity of 1 gives about 258 with RTX's default ambient colour, so 0.00155 gives 0.4. The bounce light is
# off, as MuJoCo has none. On seeds 2 and 5 the walls render 95 and the table 169 to 172 of 255; in ABC's own scene
# they are 95 and 173.
ABC_LOOK = Look(
    sun=0.3,
    ambient=0.00155,
    arm_rgb=(0.3, 0.3, 0.3),
    render_settings={'/rtx/post/tonemap/op': 0, '/rtx/indirectDiffuse/enabled': False},
)

# The station of the ABC scenes whose arm base bodies stand at z 0.76 (ABC 6c467ce, as positronic's ABC launcher pins
# it): 16 of ABC's 22 YAM scenes, put_plastic_bottles_in_bin among them. Six put the bases at z 0.75 and do not fit it:
# ball_tray_balancing, count_into_opaque_box, grab_clutter, lego_blocks_sorting, nuts_bolts_sorting and put_relative.
# The robot root is the midpoint of ABC's two arm base bodies, on ABC's table plane: (0.2525, 0, 0.75) in ABC's world,
# and the frames do not turn. ABC has no plate: the base bodies stand 0.01 m above the table plane, on ABC's gate, and
# the i2rt base frame is 9.5 mm below an ABC arm base body (``amazon_abc.mapping.BUNDLED_YAM_BASE``), as
# ``BASE_UNDER_PLATE_TOP`` puts it. The stand is ABC's box under the arms, invisible as in ABC, which draws its gate
# there. The start pose is ABC's ``init_q``, the same for every seed. The
# cameras are positronic's ZED-X fit of ABC's scene (``amazon_abc.camera_fit.ZED_X_FIT``): the top camera in the root
# frame, each wrist camera in its link6, which is ABC's ``link_6`` turned and moved 0.3 mm (the same to 1.5e-5 m at
# random joints). ABC steps its control every 0.034 s.
ABC = Station(
    mount_y=0.31,
    mount_z=0.01,
    plate=False,
    root_in_world=(0.2525, 0.0, 0.75),
    stand=((-0.55, 0.045), (-0.65, 0.65), (-0.75, 0.0)),
    stand_visible=False,
    home_joints={
        LEFT: (-0.20656902, 0.47283894, 0.99431604, -0.7043946, -0.30842298, -0.32864118),
        RIGHT: (0.20160982, 0.39005876, 1.1182956, -0.8726253, 0.13332571, 0.42629892),
    },
    cameras={
        keys.TOP_CAMERA: CameraSpec(
            'base_plate',
            (-0.12, 0.053, 0.888),
            (0.653638, 0.256589, -0.244304, -0.668756),
            *_fovy_apertures(78.8, _ABC_CAMERA_SIZE),
        ),
        keys.LEFT_WRIST_CAMERA: CameraSpec(
            f'{LEFT}_{WRIST_LINK}',
            (-0.06043, 0.0017, -0.11543),
            (0.648408, -0.298832, -0.284008, 0.640004),
            *_fovy_apertures(79.7, _ABC_CAMERA_SIZE),
        ),
        keys.RIGHT_WRIST_CAMERA: CameraSpec(
            f'{RIGHT}_{WRIST_LINK}',
            (-0.0612, -0.0033, -0.11479),
            (0.632321, -0.277308, -0.316502, 0.650458),
            *_fovy_apertures(79.7, _ABC_CAMERA_SIZE),
        ),
    },
    camera_size=_ABC_CAMERA_SIZE,
    physics_dt=0.0085,
    decimation=4,
    look=ABC_LOOK,
    fingers=ABC_FINGERS,
    wrist_case=ABC_WRIST_CASE,
)


def mount_xyz(side: str, station: Station) -> tuple[float, float, float]:
    """The arm base frame of ``side`` in the robot root frame of ``station``."""
    return (0.0, station.mount_y if side == LEFT else -station.mount_y, station.mount_z - BASE_UNDER_PLATE_TOP)


# ---- the URDF and the stand ----


def _axis_rotation(axis: int, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def rpy_matrix(rpy: Any) -> np.ndarray:
    """The rotation of a URDF ``rpy``: Rz(yaw) Ry(pitch) Rx(roll)."""
    roll, pitch, yaw = rpy
    return _axis_rotation(2, yaw) @ _axis_rotation(1, pitch) @ _axis_rotation(0, roll)


def _fmt(values: Any) -> str:
    return ' '.join(f'{float(v):.10g}' for v in values)


def _origin(parent: ET.Element, xyz: Any, rpy: Any) -> ET.Element:
    return ET.SubElement(parent, 'origin', xyz=_fmt(xyz), rpy=_fmt(rpy))


def _inertial(link: ET.Element, mass: float, inertia: float, xyz: Any = (0.0, 0.0, 0.0)) -> None:
    inertial = ET.SubElement(link, 'inertial')
    ET.SubElement(inertial, 'mass', value=_fmt([mass]))
    _origin(inertial, xyz, (0.0, 0.0, 0.0))
    value = _fmt([inertia])
    ET.SubElement(inertial, 'inertia', ixx=value, ixy='0', ixz='0', iyy=value, iyz='0', izz=value)


def _box(parent: ET.Element, tag: str, xyz: Any, rpy: Any, size: Any, name: str | None = None) -> ET.Element:
    element = ET.SubElement(parent, tag, {'name': name} if name else {})
    _origin(element, xyz, rpy)
    ET.SubElement(ET.SubElement(element, 'geometry'), 'box', size=_fmt(size))
    return element


def _matrix_rpy(r: np.ndarray) -> tuple[float, float, float]:
    pitch = np.arcsin(-np.clip(r[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-9:
        roll, yaw = np.arctan2(r[2, 1], r[2, 2]), np.arctan2(r[1, 0], r[0, 0])
    else:
        roll, yaw = np.arctan2(-r[1, 2], r[1, 1]), 0.0
    return float(roll), float(pitch), float(yaw)


def _finger_collisions(
    link: ET.Element, side: str, finger: str, joint_in_wrist: np.ndarray, mesh_dir: Path | None
) -> None:
    """The pad and the carriage of ``finger`` in its link frame, at finger travel 0: the convex meshes
    ``<finger>_<part>.stl`` of ``mesh_dir``, or ``FINGER_BOXES`` when it is None."""
    mirror = 1.0 if finger == 'tip_left' else -1.0
    wrist_in_tip = np.linalg.inv(joint_in_wrist)
    rpy = _matrix_rpy(wrist_in_tip[:3, :3])
    for part, box in FINGER_BOXES.items():
        name = f'{side}_{finger}_{part}'
        if mesh_dir is None:
            cx, cy, cz = box['center']
            center = wrist_in_tip @ np.array([cx, mirror * cy, cz, 1.0])
            _box(link, 'collision', center[:3], rpy, box['size'], name=name)
        else:
            collision = ET.SubElement(link, 'collision', name=name)
            _origin(collision, wrist_in_tip[:3, 3], rpy)
            geometry = ET.SubElement(collision, 'geometry')
            ET.SubElement(geometry, 'mesh', filename=str(mesh_dir / f'{finger}_{part}.stl'))


# The links that collide with their visual mesh. The USD import makes each mesh a convex hull.
_MESH_COLLISION_LINKS = ('base', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6')
# The mass and inertia of the massless ``gripper`` link, which PhysX cannot take as zero.
_SITE_MASS = 0.001
_SITE_INERTIA = 1e-7


def _prefixed(element: ET.Element, side: str) -> ET.Element:
    """A copy of a link or a joint, with its name prefixed by ``<side>_``."""
    new = copy.deepcopy(element)
    new.set('name', f'{side}_{element.attrib["name"]}')
    return new


def _joint_frame(joint: ET.Element) -> np.ndarray:
    origin = joint.find('origin')
    assert origin is not None  # every joint of the i2rt URDF states its origin
    frame = np.eye(4)
    frame[:3, :3] = rpy_matrix([float(v) for v in origin.attrib['rpy'].split()])
    frame[:3, 3] = [float(v) for v in origin.attrib['xyz'].split()]
    return frame


def _prefixed_arm(source: ET.Element, mesh_dir: Path, side: str, fingers: Fingers) -> list[ET.Element]:
    """The links and joints of one arm, renamed with ``<side>_``, with collisions, limits and the finger mimic."""
    joints = {j.attrib['name']: j for j in source.findall('joint')}
    out = []
    for arm_link in source.findall('link'):
        name = arm_link.attrib['name']
        new = _prefixed(arm_link, side)
        for mesh in new.iter('mesh'):
            mesh.set('filename', str(mesh_dir / mesh.attrib['filename']))
        for material in new.iter('material'):
            material.set('name', f'{side}_{material.attrib["name"]}')
        if name in _MESH_COLLISION_LINKS:
            visual = new.find('visual')
            assert visual is not None  # every arm link of the i2rt URDF has a visual mesh
            collision = ET.SubElement(new, 'collision', name=f'{side}_{name}_hull')
            collision.extend(copy.deepcopy(child) for child in visual if child.tag in ('origin', 'geometry'))
        elif name in FINGER_LINKS:
            joint = FINGER_JOINT if name == 'tip_left' else FINGER_MIMIC_JOINT
            _finger_collisions(new, side, name, _joint_frame(joints[joint]), mesh_dir if fingers.tip_meshes else None)
        out.append(new)
    for name, joint in joints.items():
        new = _prefixed(joint, side)
        for tag in ('parent', 'child'):
            element = new.find(tag)
            assert element is not None  # every joint of the i2rt URDF names both links
            element.set('link', f'{side}_{element.attrib["link"]}')
        limit = new.find('limit')
        assert limit is not None  # every joint of the i2rt URDF is a moving joint with limits
        if name in ARM_JOINTS:
            i = ARM_JOINTS.index(name)
            lower, upper = ARM_LIMITS[i]
            effort, velocity = ARM_EFFORT[i], ARM_VELOCITY[i]
        else:
            lower, upper, effort, velocity = FINGER_CLOSED, FINGER_OPEN, fingers.effort, fingers.velocity
            if name == FINGER_MIMIC_JOINT:
                ET.SubElement(new, 'mimic', joint=f'{side}_{FINGER_JOINT}', multiplier='1', offset='0')
        limit.attrib.update(lower=_fmt([lower]), upper=_fmt([upper]), effort=_fmt([effort]), velocity=_fmt([velocity]))
        out.append(new)
    site = ET.Element('link', name=f'{side}_{GRIPPER_SITE}')
    _inertial(site, _SITE_MASS, _SITE_INERTIA)
    site_joint = ET.Element('joint', name=f'{side}_gripper_site_joint', type='fixed')
    _origin(site_joint, GRIPPER_SITE_XYZ, GRIPPER_SITE_RPY)
    ET.SubElement(site_joint, 'parent', link=f'{side}_{WRIST_LINK}')
    ET.SubElement(site_joint, 'child', link=f'{side}_{GRIPPER_SITE}')
    return [*out, site, site_joint]


# The case mass and inertia, which PhysX cannot take as zero. ABC gives the mesh and the sphere 0.001 kg each.
_CASE_MASS = 0.002
_CASE_INERTIA = 1e-7


def _wrist_case(side: str, case: WristCase) -> list[ET.Element]:
    """The case link of ``side`` and its fixed joint on the wrist link."""
    link = ET.Element('link', name=case_link(side))
    _inertial(link, _CASE_MASS, _CASE_INERTIA)
    visual = ET.SubElement(link, 'visual')
    _origin(visual, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    ET.SubElement(ET.SubElement(visual, 'geometry'), 'mesh', filename=str(case.mesh))
    ET.SubElement(ET.SubElement(visual, 'material', name=f'{side}_case'), 'color', rgba=_fmt([*case.rgb, 1.0]))
    collision = ET.SubElement(link, 'collision', name=f'{side}_case')
    _origin(collision, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    ET.SubElement(ET.SubElement(collision, 'geometry'), 'sphere', radius=_fmt([case.collider_radius]))
    joint = ET.Element('joint', name=f'{side}_case_joint', type='fixed')
    _origin(joint, case.xyz, case.rpy)
    ET.SubElement(joint, 'parent', link=f'{side}_{WRIST_LINK}')
    ET.SubElement(joint, 'child', link=case_link(side))
    return [link, joint]


def bimanual_urdf(station: Station, source: Path = I2RT_URDF) -> str:
    """The URDF of the robot at ``station``: one articulation, whose root link ``base_plate`` carries two copies of the
    single-arm URDF ``source`` on fixed joints at ``mount_xyz``, the plate box when ``station.plate``, and the station's
    wrist case on each wrist link. The meshes stay where ``source`` and the case name them."""
    arm = ET.parse(source).getroot()
    robot = ET.Element('robot', name='yam_bimanual')
    plate = ET.SubElement(robot, 'link', name='base_plate')
    center = (PLATE_CENTER_X, 0.0, station.mount_z / 2)
    _inertial(plate, 2.0, 0.05, xyz=center)
    if station.plate:
        size = (*PLATE_SIZE, station.mount_z)
        visual = _box(plate, 'visual', center, (0.0, 0.0, 0.0), size)
        ET.SubElement(ET.SubElement(visual, 'material', name='plate_grey'), 'color', rgba='0.3 0.3 0.32 1')
        _box(plate, 'collision', center, (0.0, 0.0, 0.0), size, name='plate')
    for side in SIDES:
        mount = ET.SubElement(robot, 'joint', name=f'{side}_mount', type='fixed')
        _origin(mount, mount_xyz(side, station), (0.0, 0.0, 0.0))
        ET.SubElement(mount, 'parent', link='base_plate')
        ET.SubElement(mount, 'child', link=f'{side}_base')
        robot.extend(_prefixed_arm(arm, source.parent, side, station.fingers))
        if station.wrist_case is not None:
            robot.extend(_wrist_case(side, station.wrist_case))
    ET.indent(robot, space='  ')
    return '<?xml version="1.0"?>\n' + ET.tostring(robot, encoding='unicode') + '\n'


def stand_usda(station: Station) -> str:
    """The robot stand of ``station`` as a USD layer: a static box with a collider, in the robot frame."""
    (x0, x1), (y0, y1), (z0, z1) = station.stand
    visibility = '' if station.stand_visible else '\n        token visibility = "invisible"'
    center = ', '.join(_fmt([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]).split())
    scale = ', '.join(_fmt([x1 - x0, y1 - y0, z1 - z0]).split())
    return f"""#usda 1.0
(
    defaultPrim = "yam_stand"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "yam_stand"
{{
    def Cube "stand" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
        double size = 1{visibility}
        color3f[] primvars:displayColor = [(0.35, 0.35, 0.38)]
        double3 xformOp:translate = ({center})
        float3 xformOp:scale = ({scale})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }}
}}
"""


# ---- the kinematics ----


_MOVING_JOINTS = ('revolute', 'prismatic', 'continuous')


class _Joint(NamedTuple):
    """A moving joint of a chain, and the fixed transform from the joint before it, or the root link, to its frame."""

    name: str
    prismatic: bool
    rot: np.ndarray
    pos: np.ndarray
    axis: np.ndarray  # a unit vector in the joint frame
    # The cross-product matrix of ``axis`` and its square: a turn by ``a`` is ``I + sin(a) skew + (1 - cos(a)) skew2``
    skew: np.ndarray
    skew2: np.ndarray


def _values(element: ET.Element | None, name: str, default: str) -> np.ndarray:
    text = default if element is None else element.get(name, default)
    return np.array([float(value) for value in text.split()])


def _link(joint: ET.Element, tag: str) -> str:
    element = joint.find(tag)
    assert element is not None  # every joint of a URDF names its parent link and its child link
    return str(element.get('link'))


class UrdfChain:
    """The joints of a URDF from the root link to ``link``, and the kinematics of ``link`` in the root link's frame.

    ``joints`` names the moving joints in order, and ``lower`` and ``upper`` hold their limits; a joint with no limit
    has an infinite one.
    """

    @staticmethod
    def _joints_to(urdf: ET.Element, link: str) -> list[ET.Element]:
        """The joints of ``urdf`` from the root link to ``link``, in order."""
        by_child = {_link(joint, 'child'): joint for joint in urdf.findall('joint')}
        joints = []
        while link in by_child:
            joints.append(by_child[link])
            link = _link(by_child[link], 'parent')
        return joints[::-1]

    @staticmethod
    def _moving_joint(element: ET.Element, rot: np.ndarray, pos: np.ndarray) -> _Joint:
        axis = _values(element.find('axis'), 'xyz', '1 0 0')
        x, y, z = axis = axis / np.linalg.norm(axis)
        skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        return _Joint(str(element.get('name')), element.get('type') == 'prismatic', rot, pos, axis, skew, skew @ skew)

    @staticmethod
    def _limits(element: ET.Element) -> tuple[float, float]:
        """The limits of a moving joint. A continuous joint and a joint with no limit have infinite ones."""
        limit = element.find('limit')
        if element.get('type') == 'continuous' or limit is None:
            return -math.inf, math.inf
        return float(limit.get('lower', 0)), float(limit.get('upper', 0))

    def __init__(self, urdf: ET.Element, link: str):
        self._joints: list[_Joint] = []
        limits = []
        rot, pos = np.eye(3), np.zeros(3)  # the fixed transform since the last moving joint
        for element in self._joints_to(urdf, link):
            origin = element.find('origin')
            pos = pos + rot @ _values(origin, 'xyz', '0 0 0')
            rot = rot @ rpy_matrix(_values(origin, 'rpy', '0 0 0'))
            if element.get('type') in _MOVING_JOINTS:
                self._joints.append(self._moving_joint(element, rot, pos))
                limits.append(self._limits(element))
                rot, pos = np.eye(3), np.zeros(3)
        self._tip_rot, self._tip_pos = rot, pos
        self.joints = tuple(joint.name for joint in self._joints)
        self.lower, self.upper = np.array(limits, dtype=np.float64).reshape(-1, 2).T

    def kinematics(self, q: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The position and the rotation matrix of the link at the joints ``q``, and its ``6 x n`` Jacobian."""
        rot, pos = np.eye(3), np.zeros(3)
        points, axes = [], []
        for joint, value in zip(self._joints, np.asarray(q, dtype=np.float64), strict=True):
            pos = pos + rot @ joint.pos
            rot = rot @ joint.rot
            points.append(pos)
            axes.append(rot @ joint.axis)
            if joint.prismatic:
                pos = pos + axes[-1] * value
            else:
                rot = rot @ (np.eye(3) + math.sin(value) * joint.skew + (1 - math.cos(value)) * joint.skew2)
        pos = pos + rot @ self._tip_pos
        rot = rot @ self._tip_rot
        jac = np.zeros((6, len(axes)))
        for column, (joint, point, axis) in enumerate(zip(self._joints, points, axes, strict=True)):
            if joint.prismatic:
                jac[:3, column] = axis
            else:
                lever = pos - point
                jac[:3, column] = [
                    axis[1] * lever[2] - axis[2] * lever[1],
                    axis[2] * lever[0] - axis[0] * lever[2],
                    axis[0] * lever[1] - axis[1] * lever[0],
                ]
                jac[3:, column] = axis
        return pos, rot, jac


@functools.cache
def arm_chains(station: Station) -> dict[str, UrdfChain]:
    """The chain of each arm of ``bimanual_urdf`` at ``station``, from the root link ``base_plate`` to
    ``<side>_gripper``."""
    urdf = ET.fromstring(bimanual_urdf(station))
    return {side: UrdfChain(urdf, f'{side}_{GRIPPER_SITE}') for side in SIDES}


# ---- the action ----


# The root does not turn in a station's world frame, so a rotation is the same in the two frames.


def _solve_pose(
    chain: UrdfChain, root: np.ndarray, measured_q: np.ndarray, target_pos: np.ndarray, target_rot: np.ndarray
) -> np.ndarray | None:
    """The joints of ``chain`` at a pose of its site in the world frame, where the robot root is at ``root``, or a near
    solution (``dls_ik.solve``); None when the solve misses."""
    solution = dls_ik.solve(
        chain.kinematics,
        measured_q=measured_q,
        lower=chain.lower,
        upper=chain.upper,
        target_pos=np.asarray(target_pos, dtype=np.float64) - root,
        target_rot=target_rot,
    )
    return None if solution.fit is dls_ik.Fit.MISS else solution.q


def _site_pose(chain: UrdfChain, root: np.ndarray, measured_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pose of the site of ``chain`` in the world frame, where the robot root is at ``root``, at the measured
    joints."""
    pos, rot, _ = chain.kinematics(measured_q)
    return pos + root, rot


class Action(NamedTuple):
    """One clone's action: the 14 values in ``ACTION_TERMS`` order, the grip of each arm, and whether each arm
    refused its command and holds."""

    values: np.ndarray
    grips: np.ndarray
    refused: tuple[bool, ...]


def action(wire: dict[str, Any], measured: np.ndarray, grips: np.ndarray, station: Station) -> Action:
    """One clone's action, from the clone's wire action.

    ``measured`` holds the measured joints of each arm in ``SIDES`` order, ``(2, 6)``. ``grips`` holds the last grip
    of each arm, which an arm keeps when its wire grip is not finite. A wire grip is in [0, 1], 1 closed, and goes in as
    it is. A pose solves to the joints of its arm at ``<side>_gripper`` (``dls_ik.solve``), in the world frame of
    ``station`` (``Station.root_in_world``).
    """
    channels = {
        protocol.arm_channel(name, side) for side in SIDES for name in (protocol.ROBOT_COMMAND, protocol.TARGET_GRIP)
    }
    extra = set(wire) - channels
    if extra:
        raise ValueError(f'the RoboLab YAM robot cannot act on channels {sorted(extra)}')
    chains = arm_chains(station)
    root = np.asarray(station.root_in_world, dtype=np.float64)
    values, new_grips, refused = [], [], []
    for i, side in enumerate(SIDES):
        grip = arm_action.applied_grip(wire[protocol.arm_channel(protocol.TARGET_GRIP, side)], float(grips[i]))
        joints, chain = np.asarray(measured[i], dtype=np.float64), chains[side]
        command = wire[protocol.arm_channel(protocol.ROBOT_COMMAND, side)]
        targets = arm_action.arm_targets(
            command,
            joints,
            ik=functools.partial(_solve_pose, chain, root, joints),
            read_eef=functools.partial(_site_pose, chain, root, joints),
        )
        if targets.refusal is not None:
            logger.warning(
                f'{command[protocol.COMMAND_TYPE]} command not applied, the {side} arm holds: {targets.refusal}'
            )
        values += [targets.q, [grip]]
        new_grips.append(grip)
        refused.append(targets.refusal is not None)
    return Action(np.concatenate(values).astype(np.float32), np.asarray(new_grips, dtype=np.float32), tuple(refused))
