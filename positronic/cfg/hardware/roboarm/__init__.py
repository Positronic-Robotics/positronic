import dataclasses
from ipaddress import IPv4Address
from typing import TYPE_CHECKING, Any

import configuronic as cfn
import numpy as np

import positronic.cfg.hardware.motors
from positronic import geom, keys
from positronic.drivers.fakes.franka import FakeFranka
from positronic.drivers.roboarm import BoxSide, command
from positronic.drivers.roboarm.guard import Attachment, Guard, Side, shared_sides
from positronic.drivers.roboarm.models import DROID_EE_FRAME
from positronic.drivers.roboarm.motion import Motion
from positronic.drivers.roboarm.trossen import heat as trossen_heat
from positronic.drivers.roboarm.trossen import pace as trossen_pace_limits

if TYPE_CHECKING:
    import shared_kinematics as sk

    from positronic.drivers.gripper.grasp import GraspTuning
    from positronic.drivers.roboarm.obstacles import Box, Obstacles
    from positronic.drivers.roboarm.trossen.leader import TrossenLeader
    from positronic.drivers.roboarm.yam.compensation import Compensation, FrictionFade
    from positronic.drivers.roboarm.yam.heat import HeatLimits
    from positronic.drivers.roboarm.yam.settle import SettleTuning
    from positronic.drivers.roboarm.yam.stream import StreamTuning

# The pose each arm is drawn around at the start of a trial. Where a driver parks is its own and lives with it.
FRANKA_NOMINAL_JOINTS = [0.0, -0.31, 0.0, -1.65, 0.0, 1.522, 0.0]
YAM_NOMINAL_JOINTS = [0.0, 1.047, 1.047, 0.0, 0.0, 0.0]
SO101_NOMINAL_JOINTS = [0.0, 0.0, 0.0, 0.0, 0.0]
# The gripper 0.25 m ahead of the arm base and 0.17 m above it, pointing forward and 34 deg down. Two arms that face
# each other 0.88 m apart keep their fingertips 0.38 m apart. The Trossen rests on the lower limit of joints 1 and 2,
# where half the directions have no IK solution.
TROSSEN_NOMINAL_JOINTS = [0.0, 0.6, 0.6, -0.6, 0.0, 0.0]
# How far, per joint, a start pose drawn around the Franka's nominal may sit from it.
FRANKA_JOINTS_SPREAD = [0.03, 0.05, 0.08, 0.08, 0.10, 0.10, 0.10]
# The law that DROID-pretrained checkpoints run under: the joint gains and the Cartesian damping of DROID's Franka,
# and a Cartesian stiffness at the flange, where DROID measures its poses.
DROID_IMPEDANCE = command.Impedance(
    kq=(40.0, 30.0, 50.0, 25.0, 35.0, 25.0, 10.0),
    kqd=(4.0, 6.0, 5.0, 5.0, 3.0, 2.0, 1.0),
    kx=(400.0, 400.0, 400.0, 15.0, 15.0, 15.0),
    kxd=(37.0, 37.0, 37.0, 2.0, 2.0, 2.0),
    frame=DROID_EE_FRAME,
)
# The ZED Mini of the DROID wrist mount, as a capsule on the FR3 link7 over a 0.035 x 0.130 x 0.030 m box, 0.05 m on the
# -x side of the flange axis. The box size is an estimate.
DROID_WRIST_CAMERA = Attachment(
    name='wrist_camera',
    mount_type='zed_mini',
    link='link7',
    a=(-0.05, -0.065, 0.107),
    b=(-0.05, 0.065, 0.107),
    radius=0.023,
    self_clearance=0.005,
)
# The ZED X One GS wrist camera of a YAM arm and its bracket, placed from recorded views to about 10 mm.
# Links 3 and 4 overlap them in poses that the arm takes, so they pair with the base and links 1 and 2 only.
YAM_WRIST_CAMERA = Attachment(
    name='wrist_camera',
    mount_type='zed_x_one_gs',
    link='link6',
    a=(-0.068, 0.0, -0.059),
    b=(-0.101, 0.0, -0.015),
    radius=0.028,
    self_clearance=0.005,
    pairs_with=('base', 'link1', 'link2'),
)
YAM_WRIST_CAMERA_BRACKET = Attachment(
    name='wrist_camera_bracket',
    mount_type='zed_x_one_gs',
    link='link6',
    a=(-0.066, 0.0, -0.031),
    b=(-0.035, 0.0, -0.008),
    radius=0.016,
    self_clearance=0.005,
    pairs_with=('base', 'link1', 'link2'),
)
# A RealSense D405 on I2RT's D405 bracket for the linear_4310 gripper, at I2RT's CAD pose: the capsules hold the
# collision boxes of the camera and of the bracket in the Menagerie YAM model. They pair as the ZED X One parts do.
YAM_D405_WRIST_CAMERA = Attachment(
    name='wrist_camera',
    mount_type='d405',
    link='link6',
    a=(-0.075, -0.012, -0.066),
    b=(-0.075, 0.030, -0.066),
    radius=0.025,
    self_clearance=0.005,
    pairs_with=('base', 'link1', 'link2'),
)
YAM_D405_WRIST_CAMERA_BRACKET = Attachment(
    name='wrist_camera_bracket',
    mount_type='d405',
    link='link6',
    a=(-0.079, -0.018, -0.050),
    b=(-0.079, 0.020, -0.050),
    radius=0.025,
    self_clearance=0.005,
    pairs_with=('base', 'link1', 'link2'),
)
YAM_D405_WRIST_CAMERA_BRACKET_BASE = Attachment(
    name='wrist_camera_bracket_base',
    mount_type='d405',
    link='link6',
    a=(-0.041, -0.023, -0.042),
    b=(-0.041, 0.023, -0.042),
    radius=0.019,
    self_clearance=0.005,
    pairs_with=('base', 'link1', 'link2'),
)


@cfn.config(
    ip='172.168.0.2',
    relative_dynamics_factor=0.2,
    load=None,
    collision_coeff=2.0,
    manage_desk=True,
    brake_after_idle_s=None,
    max_reference_speed=1.0,
    max_gripper_point_speed=0.7,
    guard=None,
)
def franka(
    ip: str,
    relative_dynamics_factor: float,
    load: tuple | None = None,
    collision_coeff: float = 2.0,
    manage_desk: bool = True,
    brake_after_idle_s: float | None = None,
    max_reference_speed: float = 1.0,
    max_gripper_point_speed: float | None = 0.7,
    guard: Guard | None = None,
):
    from positronic.drivers.roboarm import franka  # noqa: F401

    return franka.Robot(
        ip=ip,
        relative_dynamics_factor=relative_dynamics_factor,
        load=load,
        collision_coeff=collision_coeff,
        manage_desk=manage_desk,
        brake_after_idle_s=brake_after_idle_s,
        max_reference_speed=max_reference_speed,
        max_gripper_point_speed=max_gripper_point_speed,
        guard=guard,
    )


# The guard of a DROID Franka: no box at the start, the self-collision clip, and the wrist camera
droid_guard = cfn.Config(Guard, attachments=(DROID_WRIST_CAMERA,))
franka_droid = franka.override(load=(0.9, [0.0, 0.0, 0.057], [0.002768, 0, 0, 0, 0.003149, 0, 0, 0, 0.000564]))
franka_fake = cfn.Config(FakeFranka)


@cfn.config(ip='192.168.1.10', relative_dynamics_factor=0.5)
def kinova(ip, relative_dynamics_factor):
    from positronic.drivers.roboarm.kinova.driver import Robot

    return Robot(ip=ip, relative_dynamics_factor=relative_dynamics_factor)


# The DH AG-160-95 on its adapter in the collision model, on the axis of the flange, as spheres (centre, radius) in
# metres: 225 mm from the flange to the finger tips; the levers of the jaws stick out to 162 mm across from about the
# middle to the jaws, along the y axis of the flange (horizontal in the start pose); the open jaws are 95 mm apart
# inside
_DH_GRIPPER_SPHERES = [
    *(([0.0, 0.0, z], 0.045) for z in (0.03, 0.07)),
    *(([0.0, y, z], 0.031) for z in (0.11, 0.15, 0.19) for y in (-0.05, 0.0, 0.05)),
    *(([0.0, y, 0.215], 0.025) for y in (-0.035, 0.035)),
]


# tool_length: a DH Robotics AG-160-95 on its flange adapter, from the flange to the middle of the finger pads
@cfn.config(
    ip='192.168.68.63',
    relative_dynamics_factor=0.2,
    power_off_on_exit=True,
    tool_length=0.195,
    projects=(),
    tool_spheres=_DH_GRIPPER_SPHERES,
)
def cron(ip, relative_dynamics_factor, power_off_on_exit, tool_length, projects, tool_spheres):
    from positronic.drivers.roboarm.cron.driver import Robot

    return Robot(
        ip=ip,
        relative_dynamics_factor=relative_dynamics_factor,
        power_off_on_exit=power_off_on_exit,
        tool_length=tool_length,
        projects=projects,
        tool_spheres=tool_spheres,
    )


# A CRON arm with the DH gripper on its wrist: the arm starts the bridge project to the gripper on its control box
cron_with_gripper = cron.override(projects=['gripper_bridge'])


@cfn.config(motor_bus=positronic.cfg.hardware.motors.so101_follower)
def so101(motor_bus):
    from positronic.drivers.roboarm.so101.driver import Robot

    return Robot(motor_bus=motor_bus)


@cfn.config(ip='192.168.1.4', home_joints=TROSSEN_NOMINAL_JOINTS, guard=None, base_pose=None)
def trossen(ip: str, home_joints: list[float], guard: Guard | None = None, base_pose: geom.Transform3D | None = None):
    from positronic.drivers.roboarm.trossen.driver import Robot

    return Robot(ip, home_joints, base_pose=base_pose, guard=guard)


# TODO: Check on the bench which leader stands at the left arm, and which at the right.
@cfn.config(left_ip='192.168.1.2', right_ip='192.168.1.3')
def trossen_leaders(left_ip: str, right_ip: str) -> dict[str, 'TrossenLeader']:
    """The two Trossen leader arms of a bimanual station, by the name of the arm that each one drives."""
    from positronic.drivers.roboarm.trossen.leader import TrossenLeader

    return {keys.LEFT_ARM: TrossenLeader(IPv4Address(left_ip)), keys.RIGHT_ARM: TrossenLeader(IPv4Address(right_ip))}


@cfn.config()
def yam_park_tuning(**fields: float) -> 'SettleTuning':
    from positronic.drivers.roboarm.yam.settle import PARK_SETTLE

    return dataclasses.replace(PARK_SETTLE, **fields)


@cfn.config()
def yam_move_tuning(**fields: float) -> 'SettleTuning':
    from positronic.drivers.roboarm.yam.settle import MOVE_SETTLE

    return dataclasses.replace(MOVE_SETTLE, **fields)


@cfn.config()
def yam_grasp_tuning(**fields: float) -> 'GraspTuning':
    from positronic.drivers.roboarm.yam.grasp import DEFAULT_GRASP

    return dataclasses.replace(DEFAULT_GRASP, **fields)


@cfn.config()
def yam_compensation(**fields) -> 'Compensation':
    from positronic.drivers.roboarm.yam.compensation import I2RT_COMPENSATION

    return dataclasses.replace(I2RT_COMPENSATION, **fields)


@cfn.config()
def yam_friction_fade(zero_below_rad_s: float, full_from_rad_s: float) -> 'FrictionFade':
    from positronic.drivers.roboarm.yam.compensation import FrictionFade

    return FrictionFade(zero_below_rad_s=zero_below_rad_s, full_from_rad_s=full_from_rad_s)


@cfn.config()
def yam_box(sides: dict[str, Side], **margins: float) -> 'sk.Box':
    """The workspace box of a YAM arm: ``sides`` by ``BoxSide`` name, in the world frame of the arm. ``margins`` sets
    the clearances of ``yam.guard.yam_box``."""
    from positronic.drivers.roboarm.yam import guard  # noqa: PLC0415

    return guard.yam_box(shared_sides({BoxSide(name): side for name, side in sides.items()}), **margins)


@cfn.config()
def box(lower: list[float], upper: list[float]) -> 'Box':
    """An axis-aligned box in the world frame, from its lower and its upper corner in meters."""
    from positronic.drivers.roboarm.obstacles import Box

    (lx, ly, lz), (ux, uy, uz) = lower, upper
    return Box((lx, ly, lz), (ux, uy, uz))


@cfn.config()
def yam_heat_limits(**fields: float) -> 'HeatLimits':
    """The motor temperatures at which a YAM arm stops and opens again: the YAM levels with ``fields`` of
    ``HeatLimits`` replaced."""
    from positronic.drivers.roboarm.yam.heat import DEFAULT_HEAT_LIMITS

    return dataclasses.replace(DEFAULT_HEAT_LIMITS, **fields)


# The motor temperatures at which a Trossen arm stops and opens again, and its speed limits. Each is the dataclass
# itself, so the config of a rig records each value.
trossen_heat_limits = cfn.Config(trossen_heat.HeatLimits)
trossen_pace = cfn.Config(trossen_pace_limits.PaceLimits)


@cfn.config()
def yam_stream(**fields: Any) -> 'StreamTuning':
    """How a streamed target moves a YAM arm: the default stream with ``fields`` of ``StreamTuning`` replaced, and
    ``StreamTuning`` checks each value. See ``positronic/drivers/roboarm/yam/README.md``."""
    from positronic.drivers.roboarm.yam.stream import DEFAULT_STREAM

    return dataclasses.replace(DEFAULT_STREAM, **fields)


@cfn.config()
def yam_motion(**fields: Any) -> Motion:
    """The speed, acceleration and jerk limit of each joint of a YAM arm: the YAM defaults with ``fields`` of ``Motion``
    replaced, one value per joint."""
    from positronic.drivers.roboarm.yam.driver import DEFAULT_MOTION

    return dataclasses.replace(DEFAULT_MOTION, **{name: np.asarray(value, float) for name, value in fields.items()})


@cfn.config(boxes=[])
def yam_obstacles(boxes: list['Box'], **fields: float) -> 'Obstacles':
    """The obstacles in the world frame that each move of a YAM arm keeps clear of, and how near the arm comes to them.
    See ``positronic/drivers/roboarm/yam/README.md``."""
    from positronic.drivers.roboarm.obstacles import NO_OBSTACLES

    return dataclasses.replace(NO_OBSTACLES, boxes=tuple(boxes), **fields)


# The yambox station in the world frame of `yam_bimanual_yambox` (measured 2026-12-03). The table top is at z 0.30, as
# in the sim scene. The feet of the arms stand at x 0.30, y +-0.305 on a plate 3 mm thick, 760 mm wide and 270 mm deep,
# in the middle of the table, so their base frames are at z 0.2935, 9.5 mm under the top of the plate as on every YAM
# mount. On the station the fingertips touch the table where these boxes put it (measured 2026-12-04). The table top
# is level with the bottom of the plate and goes 1130 mm past its front and 220 mm past its right and left edges.
yambox_plate = box.override(lower=[0.07, -0.38, 0.30], upper=[0.34, 0.38, 0.303])
yambox_table = box.override(lower=[0.07, -0.60, 0.258], upper=[1.47, 0.60, 0.30])
# The walls of the room reach from the floor to the ceiling and are 15 cm thick. The front wall touches the front edge
# of the table. The right and the left walls are 22 cm from the edges of the table.
yambox_wall_right = box.override(lower=[-0.5, -0.97, 0.0], upper=[1.62, -0.82, 2.5])
yambox_wall_left = box.override(lower=[-0.5, 0.82, 0.0], upper=[1.62, 0.97, 2.5])
yambox_wall_front = box.override(lower=[1.47, -0.97, 0.0], upper=[1.62, 0.97, 2.5])
# The stand of the top camera, 50 mm wide and 30 mm deep, behind the middle of the back edge of the plate. A bracket on
# its top holds the camera in front of the stand, with the lens at z 1.25 (measured 2026-12-21). The box goes up to the
# top of the bracket. The bracket and the camera are above the reach of the arms.
yambox_camera_stand = box.override(lower=[0.04, -0.025, 0.0], upper=[0.07, 0.025, 1.3])
# A floor at z 0, 0.30 m under the table top. The floor of the room is lower, and the arm has no work under the table.
yambox_floor = box.override(lower=[-0.5, -0.97, -0.1], upper=[1.62, 0.97, 0.0])
# The stand under the plate and the table. Behind the back edge of the plate the stand is not measured, so this box
# takes the whole room behind the plate, from the floor up to the table top.
# TODO: measure the stand behind the plate, and take it in place of this box.
yambox_stand = box.override(lower=[-0.5, -0.97, 0.0], upper=[0.07, 0.97, 0.30])

# The obstacles of the yambox station: each arm keeps clear of the plate, the table, the walls, the camera stand, the
# floor and the stand under the plate. The fingertips come 1 mm nearer than their points: on the station they then touch
# the table and slide on it (measured 2026-12-04).
yambox_obstacles = yam_obstacles.override(
    fingertip_clearance_m=-0.001,
    boxes=[
        yambox_plate,
        yambox_table,
        yambox_wall_right,
        yambox_wall_front,
        yambox_wall_left,
        yambox_camera_stand,
        yambox_floor,
        yambox_stand,
    ],
)

# A fit to live data over all poses of the yambox station gives the mass of the end effector and the gravity factors,
# except joint 2: its factor 0.96 is below the 1.045 of the fit, so that the arm sags into the friction that holds it
# high on a descent to the desk. Each friction value is below the static friction measured on its joint. The friction
# fades out at rest: the sign of the speed noise flips it there, and the arms rattle. The fit is with ZED X One wrist
# cameras.
yambox_compensation = yam_compensation.override(
    gravity_comp_factor=[1.0, 0.96, 1.041, 0.994, 0.944, 1.0],
    balance_factor=[1.0, 1.045, 1.041, 0.994, 0.944, 1.0],
    ee_mass=0.925,
    use_coulomb_friction=True,
    coulomb_friction=[0.0, 0.85, 1.0, 0.04, 0.07, 0.0],
    coulomb_friction_fade=yam_friction_fade.override(zero_below_rad_s=0.01, full_from_rad_s=0.02),
)


@cfn.config(
    channel='can0',
    sim=False,
    base_pose=None,
    compensation=yam_compensation,
    park_after_idle_s=60.0,
    park_tuning=yam_park_tuning,
    move_tuning=yam_move_tuning,
    grasp_tuning=None,
    gripper_force_cap_n=None,
    stream=yam_stream,
    motion=yam_motion,
    obstacles=yam_obstacles,
    attachments=(),
    box=None,
    clip_self_collision=True,
    slide_along_sides=False,
    slide_approach_per_s=None,
    slide_along_own_links=False,
    heat_limits=yam_heat_limits,
    joint1_range=None,
)
def yam(
    channel: str,
    sim: bool,
    base_pose,
    compensation: 'Compensation',
    park_after_idle_s: float | None,
    park_tuning: 'SettleTuning',
    move_tuning: 'SettleTuning',
    grasp_tuning: 'GraspTuning | None',
    gripper_force_cap_n: float | None,
    stream: 'StreamTuning',
    motion: Motion,
    obstacles: 'Obstacles',
    attachments: tuple[Attachment, ...],
    box: 'sk.Box | None',
    clip_self_collision: bool,
    slide_along_sides: bool,
    slide_approach_per_s: float | None,
    slide_along_own_links: bool,
    heat_limits: 'HeatLimits',
    joint1_range: tuple[float, float] | None,
):
    from positronic.drivers.roboarm.yam.driver import Robot

    return Robot(
        channel,
        base_pose=base_pose,
        sim=sim,
        compensation=compensation,
        park_after_idle_s=park_after_idle_s,
        park_tuning=park_tuning,
        move_tuning=move_tuning,
        grasp_tuning=grasp_tuning,
        gripper_force_cap_n=gripper_force_cap_n,
        stream=stream,
        motion=motion,
        obstacles=obstacles,
        attachments=attachments,
        box=box,
        clip_self_collision=clip_self_collision,
        slide_along_sides=slide_along_sides,
        slide_approach_per_s=slide_approach_per_s,
        slide_along_own_links=slide_along_own_links,
        heat_limits=heat_limits,
        joint1_range=joint1_range,
    )
