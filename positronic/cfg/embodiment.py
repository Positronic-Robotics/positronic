import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import configuronic as cfn

import pimm
import positronic.cfg.hardware.camera
import positronic.cfg.hardware.gripper
import positronic.cfg.hardware.roboarm
from positronic import keys
from positronic.dataset.serializers import Serializers
from positronic.drivers.camera import CAMERAS, camera_meta_sources, cameras_entry
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.arm_to_arm import PairedArm, SharedSpace
from positronic.drivers.roboarm.guard import Guard
from positronic.drivers.roboarm.models import YAM_BASE_IN_EARLIER_BASE
from positronic.eval import (
    ROBOT_STATIC_META,
    Command,
    Embodiment,
    Observation,
    mount_pose,
    mount_vector,
    robot_static_meta,
)
from positronic.eval import keys as eval_keys
from positronic.teleop.leader import DEFAULT_REST_CHECK

if TYPE_CHECKING:
    import shared_kinematics as sk

    from positronic import geom
    from positronic.drivers.gripper.grasp import GraspTuning
    from positronic.drivers.roboarm.guard import Attachment
    from positronic.drivers.roboarm.motion import Motion
    from positronic.drivers.roboarm.obstacles import Obstacles
    from positronic.drivers.roboarm.trossen import heat as trossen_heat
    from positronic.drivers.roboarm.trossen import pace as trossen_pace
    from positronic.drivers.roboarm.yam.compensation import Compensation
    from positronic.drivers.roboarm.yam.heat import HeatLimits
    from positronic.drivers.roboarm.yam.settle import SettleTuning
    from positronic.drivers.roboarm.yam.stream import StreamTuning


_FRANKA_STATE = (
    Serializers.ARM_STATE
    + Serializers.GUARD
    + (
        keys.EE_WRENCH_SUFFIX,
        keys.JOINT_BRAKE_TICKS_SUFFIX,
        keys.JOINT_BRAKE_CLAMPS_SUFFIX,
        keys.JOINT_BRAKE_MARGIN_SUFFIX,
        keys.FAULT_COUNTS_SUFFIX,
    )
)
_SIX_JOINT_STATE = (
    Serializers.ARM_STATE
    + Serializers.GUARD
    + (keys.MOTOR_TEMP_MOS_SUFFIX, keys.MOTOR_TEMP_ROTOR_SUFFIX, keys.GRIPPER_EFFORT_SUFFIX)
)


@cfn.config(
    robot_arm=positronic.cfg.hardware.roboarm.franka_droid,
    gripper=positronic.cfg.hardware.gripper.robotiq,
    cameras=positronic.cfg.hardware.camera.droid,
)
def droid(robot_arm, gripper, cameras, depth: tuple[str, ...] = ()):
    """Real single-arm Franka (DROID) + Robotiq gripper + ZED cameras. static_meta records the ``meta`` of each camera
    under its image signal. ``depth`` names the image keys of the cameras whose depth images the embodiment observes,
    each as the output ``keys.DEPTH`` of its camera. Each of these cameras needs a depth mode."""
    camera_meta = cameras_entry(cameras)
    observations = {
        keys.ROBOT_STATE: Observation(robot_arm.state, Serializers.robot_state, _FRANKA_STATE),
        keys.GRIP: Observation(gripper.grip, None),
        **{
            name: Observation(
                cam.frame, Serializers.camera_images, Serializers.camera_suffixes(camera_meta[CAMERAS][name])
            )
            for name, cam in cameras.items()
        },
        **{
            keys.camera_output(name, keys.DEPTH): Observation(cameras[name].depth, Serializers.camera_images)
            for name in depth
        },
    }
    commands = {
        keys.ROBOT_COMMAND: Command(robot_arm.commands, Serializers.robot_command),
        keys.TARGET_GRIP: Command(gripper.target_grip, None),
    }
    return Embodiment(
        descriptor='',
        observations=observations,
        commands=commands,
        prepare_handlers={eval_keys.ARM: robot_arm.sync_move, eval_keys.GRIPPER: gripper.sync_move},
        static_meta={**ROBOT_STATIC_META, roboarm_keys.ROBOT: 'droid', **camera_meta},
        meta_source=robot_arm.robot_meta,
        arm_meta_sources={keys.JOINTS: robot_arm.arm_meta},
        camera_meta_sources=camera_meta_sources(cameras),
        ready_handlers={
            eval_keys.ARM: robot_arm.ready,
            eval_keys.GRIPPER: gripper.ready,
            **{name: cam.ready for name, cam in cameras.items()},
        },
        control_systems=(*cameras.values(), robot_arm, gripper),
        simulated=False,
    )


droid_3cam = droid.override(
    cameras=positronic.cfg.hardware.camera.droid_3cam, depth=positronic.cfg.hardware.camera.franka_depth_cameras
)
# DROID with no device behind it, for code that reads the embodiment's contract on a box without the vendor packages.
droid_fake = droid.override(
    robot_arm=positronic.cfg.hardware.roboarm.franka_fake,
    gripper=positronic.cfg.hardware.gripper.robotiq_fake,
    cameras=positronic.cfg.hardware.camera.droid_fake,
)
droid_3cam_fake = droid_fake.override(cameras=positronic.cfg.hardware.camera.droid_3cam_fake)


# The world frame of the single arm is the base frame of the earlier YAM model.
@cfn.config(robot_arm=positronic.cfg.hardware.roboarm.yam.override(base_pose=YAM_BASE_IN_EARLIER_BASE), cameras={})
def yam(robot_arm, cameras):
    """Real single-arm i2rt YAM: the arm driver carries the gripper (they share one CAN chain). static_meta records
    the mount of the arm, and the ``meta`` of each camera under its image signal."""
    camera_meta = cameras_entry(cameras)
    observations = {
        keys.ROBOT_STATE: Observation(robot_arm.state, Serializers.robot_state, _SIX_JOINT_STATE),
        keys.GRIP: Observation(robot_arm.grip, None),
        keys.ROBOT_SETPOINT: Observation(robot_arm.setpoint, Serializers.setpoint, Serializers.SETPOINT),
        keys.SENT_SPEED_SHARE: Observation(robot_arm.sent_speed_share, None),
        **{
            name: Observation(
                cam.frame, Serializers.camera_images, Serializers.camera_suffixes(camera_meta[CAMERAS][name])
            )
            for name, cam in cameras.items()
        },
    }
    commands = {
        keys.ROBOT_COMMAND: Command(robot_arm.commands, Serializers.robot_command),
        keys.TARGET_GRIP: Command(robot_arm.target_grip, None),
    }
    return Embodiment(
        descriptor='yam',
        observations=observations,
        commands=commands,
        prepare_handlers={eval_keys.ARM: robot_arm.sync_move, eval_keys.GRIPPER: robot_arm.sync_grip},
        static_meta={
            **ROBOT_STATIC_META,
            eval_keys.MOUNTS: {keys.JOINTS: mount_vector(robot_arm.base_pose)},
            **camera_meta,
        },
        meta_source=robot_arm.robot_meta,
        arm_meta_sources={keys.JOINTS: robot_arm.arm_meta},
        camera_meta_sources=camera_meta_sources(cameras),
        ready_handlers={eval_keys.ARM: robot_arm.ready, **{name: cam.ready for name, cam in cameras.items()}},
        control_systems=(*cameras.values(), robot_arm),
        simulated=False,
        idle_park_inputs=(robot_arm.idle_park_on,),
    )


class BimanualArm(Protocol):
    """The ports of an arm driver that ``bimanual`` wires. The driver is also a ``pimm.ControlSystem``."""

    state: pimm.ControlSystemEmitter
    grip: pimm.ControlSystemEmitter
    setpoint: pimm.ControlSystemEmitter
    robot_meta: pimm.ControlSystemEmitter
    arm_meta: pimm.ControlSystemEmitter
    commands: pimm.ControlSystemReceiver
    target_grip: pimm.ControlSystemReceiver
    sync_move: pimm.calls.ControlSystemHandler
    sync_grip: pimm.calls.ControlSystemHandler
    ready: pimm.calls.ControlSystemHandler

    @property
    def idle_park_on(self) -> pimm.ControlSystemReceiver[bool]: ...

    @property
    def base_pose(self) -> 'geom.Transform3D': ...


@runtime_checkable
class SpeedFedArm(Protocol):
    """An arm that can send its motors a share of the joint speed of its servo."""

    sent_speed_share: pimm.ControlSystemEmitter[float]


def bimanual(descriptor: str, arms: Mapping[str, BimanualArm], cameras: Mapping[str, Any]) -> Embodiment:
    """Two real arms, keyed by the sides of ``keys.BIMANUAL_ARMS``, and ``cameras``, as one embodiment.

    Each port of an arm gets the name of its channel for that side, as ``positronic/MULTI_ARM.md`` states. Each arm
    places its base in the world frame at its ``base_pose``, so ``ee_pose`` lands in the world frame the training data
    uses, and static_meta records that mount. Each arm parks after a time with no command only between episodes. An arm
    with a ``SharedSpace`` also gives the count of its commands that the other arm held, and a ``SpeedFedArm`` the share
    of the servo speed that its motors got.
    """
    if set(arms) != set(keys.BIMANUAL_ARMS):
        raise ValueError(f'bimanual wires the arms {list(keys.BIMANUAL_ARMS)}, got {list(arms)}')
    sides = keys.BIMANUAL_ARMS
    camera_meta = cameras_entry(cameras)
    observations = {
        **{
            keys.arm_channel(keys.ROBOT_STATE, side): Observation(
                arms[side].state, Serializers.robot_state, _SIX_JOINT_STATE
            )
            for side in sides
        },
        **{keys.arm_channel(keys.GRIP, side): Observation(arms[side].grip, None) for side in sides},
        **{
            keys.arm_channel(keys.ROBOT_SETPOINT, side): Observation(
                arms[side].setpoint, Serializers.setpoint, Serializers.SETPOINT
            )
            for side in sides
        },
        **{
            keys.arm_signal(keys.SENT_SPEED_SHARE, side): Observation(arm.sent_speed_share, None)
            for side, arm in arms.items()
            if isinstance(arm, SpeedFedArm)
        },
        **{
            keys.arm_signal(keys.GUARD_OTHER_ARM_BINDINGS, side): Observation(arm.other_arm_bindings, None)
            for side, arm in arms.items()
            if isinstance(arm, PairedArm) and isinstance(arm.shared_space, SharedSpace)
        },
        **{
            name: Observation(
                cam.frame, Serializers.camera_images, Serializers.camera_suffixes(camera_meta[CAMERAS][name])
            )
            for name, cam in cameras.items()
        },
    }
    commands = {
        **{
            keys.arm_channel(keys.ROBOT_COMMAND, side): Command(arms[side].commands, Serializers.robot_command)
            for side in sides
        },
        **{keys.arm_channel(keys.TARGET_GRIP, side): Command(arms[side].target_grip, None) for side in sides},
    }
    joint_signals = {side: keys.arm_signal(keys.JOINTS, side) for side in sides}
    static_meta = {
        **robot_static_meta(sides),
        eval_keys.MOUNTS: {signal: mount_vector(arms[side].base_pose) for side, signal in joint_signals.items()},
        **camera_meta,
    }
    return Embodiment(
        descriptor=descriptor,
        observations=observations,
        commands=commands,
        prepare_handlers={
            **{keys.arm_channel(eval_keys.ARM, side): arms[side].sync_move for side in sides},
            **{keys.arm_channel(eval_keys.GRIPPER, side): arms[side].sync_grip for side in sides},
        },
        static_meta=static_meta,
        # Both drivers emit the identical model; record one copy.
        meta_source=arms[keys.LEFT_ARM].robot_meta,
        arm_meta_sources={signal: arms[side].arm_meta for side, signal in joint_signals.items()},
        camera_meta_sources=camera_meta_sources(cameras),
        ready_handlers={
            **{keys.arm_channel(eval_keys.ARM, side): arms[side].ready for side in sides},
            **{name: cam.ready for name, cam in cameras.items()},
        },
        # A Protocol cannot also name the pimm.ControlSystem base class of each arm driver.
        control_systems=(*cameras.values(), *(cast(pimm.ControlSystem, arms[side]) for side in sides)),
        simulated=False,
        idle_park_inputs=tuple(arms[side].idle_park_on for side in sides),
    )


# The Trossen station, in the axes of the YAM configs: x forward, y to the left arm, z up, and the table top at z 0.30.
# Here x points from the near edge of the table, where the operator stands, to its far edge. x is 0 at the near edge,
# and y is 0 midway between the arm bases. The table is 1.60 m wide and 0.80 m deep. The arm bases stand 0.35 m from
# its near edge and 0.88 m apart, and each arm faces the other: the left arm turns -90 deg about z, the right arm
# +90 deg. The positions are taped to about 0.01 m, the turns are eye estimates, and the base height is not measured.
@cfn.config(
    left_ip='192.168.1.5',
    right_ip='192.168.1.4',
    mounts={
        keys.LEFT_ARM: [0.35, 0.44, 0.30, math.sqrt(0.5), 0.0, 0.0, -math.sqrt(0.5)],
        keys.RIGHT_ARM: [0.35, -0.44, 0.30, math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)],
    },
    guard={keys.LEFT_ARM: cfn.Config(Guard), keys.RIGHT_ARM: cfn.Config(Guard)},
    park_after_idle_s=60.0,
    heat_limits=positronic.cfg.hardware.roboarm.trossen_heat_limits,
    pace=positronic.cfg.hardware.roboarm.trossen_pace,
    gripper_force_cap_n=None,
    rest_tolerance_rad=DEFAULT_REST_CHECK.tolerance_rad,
    cameras={
        keys.EXTERIOR_IMAGE: positronic.cfg.hardware.camera.trossen_d405_top,
        keys.EXTERIOR_IMAGE_2: positronic.cfg.hardware.camera.trossen_d405_bottom,
        keys.WRIST_LEFT_IMAGE: positronic.cfg.hardware.camera.trossen_d405_wrist_left,
        keys.WRIST_RIGHT_IMAGE: positronic.cfg.hardware.camera.trossen_d405_wrist_right,
    },
)
def trossen(
    left_ip: str,
    right_ip: str,
    mounts: dict[str, list[float]],
    guard: dict[str, Guard | None],
    park_after_idle_s: float | None,
    heat_limits: 'trossen_heat.HeatLimits',
    pace: 'trossen_pace.PaceLimits',
    gripper_force_cap_n: float | None,
    rest_tolerance_rad: float,
    cameras: Mapping[str, Any],
):
    """Real Trossen WidowX AI: two arms, each on its own controller address, as ``bimanual`` wires them.

    The base of each arm stands at ``mounts[side]``, a mount as ``mount_pose`` reads it, and ``guard[side]`` is its
    workspace guard (see ``trossen.Robot``). ``heat_limits`` are the motor temperatures at which each arm stops, and
    opens again. Each arm parks at rest after ``park_after_idle_s`` with no command, and ``pace`` sets its speed limits.
    ``gripper_force_cap_n`` is the gripper force cap of both arms. ``rest_tolerance_rad`` is how near rest a parked arm
    must stand before it goes idle.
    """
    from positronic.drivers.roboarm.trossen import driver as trossen_driver

    arms = {
        side: trossen_driver.Robot(
            ip,
            positronic.cfg.hardware.roboarm.TROSSEN_NOMINAL_JOINTS,
            base_pose=mount_pose(mounts[side]),
            guard=guard[side],
            park_after_idle_s=park_after_idle_s,
            heat_limits=heat_limits,
            pace=pace,
            gripper_force_cap_n=gripper_force_cap_n,
            rest_tolerance_rad=rest_tolerance_rad,
        )
        for side, ip in zip(keys.BIMANUAL_ARMS, (left_ip, right_ip), strict=True)
    }
    return bimanual('trossen', arms, cameras)


@cfn.config(
    left_channel='can0',
    right_channel='can1',
    park_after_idle_s=60.0,
    park_tuning={
        keys.LEFT_ARM: positronic.cfg.hardware.roboarm.yam_park_tuning,
        keys.RIGHT_ARM: positronic.cfg.hardware.roboarm.yam_park_tuning,
    },
    move_tuning={
        keys.LEFT_ARM: positronic.cfg.hardware.roboarm.yam_move_tuning,
        keys.RIGHT_ARM: positronic.cfg.hardware.roboarm.yam_move_tuning,
    },
    grasp_tuning={keys.LEFT_ARM: None, keys.RIGHT_ARM: None},
    box={keys.LEFT_ARM: None, keys.RIGHT_ARM: None},
    clip_self_collision=True,
    slide_along_sides=False,
    slide_approach_per_s=None,
    keep_arms_apart=False,
    slide_along_own_links=False,
    heat_limits=positronic.cfg.hardware.roboarm.yam_heat_limits,
    joint1_range={keys.LEFT_ARM: None, keys.RIGHT_ARM: None},
    # World-frame arm-base mount positions of the sim scene the training data uses: the arms at (0.30, ±0.305),
    # facing +x, on the 0.011 base plate of the 0.30 tabletop. z is 9.5mm below the top of the plate: the base frame
    # of the i2rt model is 9.5mm below the base frame of the sim arm.
    mounts={keys.LEFT_ARM: [0.30, 0.305, 0.3015], keys.RIGHT_ARM: [0.30, -0.305, 0.3015]},
    compensation={
        keys.LEFT_ARM: positronic.cfg.hardware.roboarm.yam_compensation,
        keys.RIGHT_ARM: positronic.cfg.hardware.roboarm.yam_compensation,
    },
    gripper_force_cap_n=None,
    stream=positronic.cfg.hardware.roboarm.yam_stream,
    motion=positronic.cfg.hardware.roboarm.yam_motion,
    obstacles=positronic.cfg.hardware.roboarm.yam_obstacles,
    attachments=(
        positronic.cfg.hardware.roboarm.YAM_WRIST_CAMERA,
        positronic.cfg.hardware.roboarm.YAM_WRIST_CAMERA_BRACKET,
    ),
    cameras={
        keys.EXTERIOR_IMAGE: positronic.cfg.hardware.camera.zed_x_top.override(resolution='svga', fps=30),
        keys.WRIST_LEFT_IMAGE: positronic.cfg.hardware.camera.zed_x_one_left.override(resolution='svga', fps=30),
        keys.WRIST_RIGHT_IMAGE: positronic.cfg.hardware.camera.zed_x_one_right.override(resolution='svga', fps=30),
    },
)
def yam_bimanual(
    left_channel: str,
    right_channel: str,
    mounts: dict[str, list[float]],
    compensation: dict[str, 'Compensation'],
    gripper_force_cap_n: float | None,
    stream: 'StreamTuning',
    motion: 'Motion',
    obstacles: 'Obstacles',
    attachments: tuple['Attachment', ...],
    cameras,
    park_after_idle_s: float | None,
    park_tuning: dict[str, 'SettleTuning'],
    move_tuning: dict[str, 'SettleTuning'],
    grasp_tuning: dict[str, 'GraspTuning | None'],
    box: dict[str, 'sk.Box | None'],
    clip_self_collision: bool,
    slide_along_sides: bool,
    slide_approach_per_s: float | None,
    keep_arms_apart: bool,
    slide_along_own_links: bool,
    heat_limits: 'HeatLimits',
    joint1_range: dict[str, tuple[float, float] | None],
):
    """Real bimanual i2rt YAM on two CAN chains, as ``bimanual`` wires them.

    Each arm is mounted at ``mounts[side]``. ``compensation[side]`` is the gravity model and the friction that i2rt
    adds to the PD of that arm. ``gripper_force_cap_n`` is the force cap of both grippers, and ``grasp_tuning[side]``
    is how the gripper of that arm closes on an object (see ``yam.Robot``). ``stream`` is how a streamed target moves
    each arm, ``motion`` the speed, acceleration and jerk limit of each joint of each arm, and ``obstacles`` what each
    move of each arm keeps clear of. ``attachments`` are the parts fixed to the wrist of each arm, such as its wrist
    camera. ``box[side]`` is the workspace box of that arm in the world frame, and None runs no guard. With
    ``clip_self_collision``, the guard of an arm also keeps its links, gripper and attachments clear of each other. With
    ``slide_along_sides``, a side of the box takes only the part of a move toward it, so the arm goes on along the side,
    and a part nears a side at most at ``slide_approach_per_s`` times its distance to it; None is the driver rate.
    With ``keep_arms_apart``, each arm keeps the gaps of a ``SharedSpace`` to the other arm, and the right arm makes way
    where each arm holds the other.
    With ``slide_along_own_links``, which needs ``slide_along_sides``, two parts of an arm at the limit of their
    clearance also take only the part of a move toward each other.
    ``heat_limits`` are the motor temperatures at which each arm stops, and opens again. ``joint1_range[side]`` is the
    lowest and the highest angle of the base joint of that arm, and None leaves it the range of the chain. Each arm's
    meta carries the settings that its chain reports.
    """
    from positronic import geom
    from positronic.drivers.roboarm.yam import driver as yam_driver

    arms = {
        side: yam_driver.Robot(
            channel,
            base_pose=geom.Transform3D(mounts[side]),
            compensation=compensation[side],
            park_after_idle_s=park_after_idle_s,
            park_tuning=park_tuning[side],
            move_tuning=move_tuning[side],
            grasp_tuning=grasp_tuning[side],
            gripper_force_cap_n=gripper_force_cap_n,
            stream=stream,
            motion=motion,
            obstacles=obstacles,
            attachments=attachments,
            box=box[side],
            clip_self_collision=clip_self_collision,
            slide_along_sides=slide_along_sides,
            slide_approach_per_s=slide_approach_per_s,
            shared_space=SharedSpace(goes_back=side == keys.RIGHT_ARM) if keep_arms_apart else None,
            slide_along_own_links=slide_along_own_links,
            heat_limits=heat_limits,
            joint1_range=joint1_range[side],
        )
        for side, channel in zip(keys.BIMANUAL_ARMS, (left_channel, right_channel), strict=True)
    }
    return bimanual('yam_bimanual', arms, cameras)


# The yambox station. Its CAN chains carry the names udev gives the two adapters, because `can0` and `can1`
# there are the onboard controllers and reach no arm.
yam_bimanual_yambox = yam_bimanual.override(
    left_channel='can_follower_l',
    right_channel='can_follower_r',
    # Measured on this station: the bases sit 0.61 m apart, in line and parallel, on a 0.003 plate on the table top at
    # 0.30.
    # The sim scene's plate is 0.011, so only z differs from the default: it is 0.008 lower.
    mounts={keys.LEFT_ARM: [0.30, 0.305, 0.2935], keys.RIGHT_ARM: [0.30, -0.305, 0.2935]},
    compensation=dict.fromkeys(keys.BIMANUAL_ARMS, positronic.cfg.hardware.roboarm.yambox_compensation),
    grasp_tuning=dict.fromkeys(keys.BIMANUAL_ARMS, positronic.cfg.hardware.roboarm.yam_grasp_tuning),
    gripper_force_cap_n=20.0,
    obstacles=positronic.cfg.hardware.roboarm.yambox_obstacles,
    cameras={
        keys.EXTERIOR_IMAGE: positronic.cfg.hardware.camera.yambox_zed_x_top.override(resolution='svga', fps=30),
        keys.WRIST_LEFT_IMAGE: positronic.cfg.hardware.camera.yambox_zed_x_one_left.override(resolution='svga', fps=30),
        keys.WRIST_RIGHT_IMAGE: positronic.cfg.hardware.camera.yambox_zed_x_one_right.override(
            resolution='svga', fps=30
        ),
    },
)

# The yambox station with a RealSense D405 in place of each ZED camera, on I2RT's D405 bracket on each wrist.
# The `ee_mass` of each arm is the yambox fit less a ZED X One GS (0.055 kg) plus a D405 (0.058 kg).
yam_bimanual_yambox_d405 = yam_bimanual_yambox.override(
    compensation=dict.fromkeys(
        keys.BIMANUAL_ARMS, positronic.cfg.hardware.roboarm.yambox_compensation.override(ee_mass=0.928)
    ),
    attachments=(
        positronic.cfg.hardware.roboarm.YAM_D405_WRIST_CAMERA,
        positronic.cfg.hardware.roboarm.YAM_D405_WRIST_CAMERA_BRACKET,
        positronic.cfg.hardware.roboarm.YAM_D405_WRIST_CAMERA_BRACKET_BASE,
    ),
    cameras={
        keys.EXTERIOR_IMAGE: positronic.cfg.hardware.camera.yam_d405_top,
        keys.WRIST_LEFT_IMAGE: positronic.cfg.hardware.camera.yam_d405_wrist_left,
        keys.WRIST_RIGHT_IMAGE: positronic.cfg.hardware.camera.yam_d405_wrist_right,
    },
)


def mujoco_franka(sim, camera_dict):
    """Mujoco single-arm Franka + gripper over a given sim.

    Maps the sim's arm, gripper and camera ports into an embodiment, and its scene draw into the prepare a
    trial opens on. Which scene it draws (the loaders) and the privileged ground-truth are the eval's
    concern. 3 cameras because Mujoco does not render the second image when using only 2 cameras.
    """
    observations = {
        keys.ROBOT_STATE: Observation(sim.state, Serializers.robot_state, Serializers.ARM_STATE),
        keys.GRIP: Observation(sim.grip, None),
        **{name: Observation(sim.cameras[orig], Serializers.camera_images) for name, orig in camera_dict.items()},
    }
    commands = {
        keys.ROBOT_COMMAND: Command(sim.commands, Serializers.robot_command),
        keys.TARGET_GRIP: Command(sim.target_grip, None),
    }
    return Embodiment(
        descriptor='mujoco.franka',
        observations=observations,
        commands=commands,
        # Two handlers on one sim: the draw places the objects and leaves the arm at the pose the scene
        # itself starts from; the move is what a trial names to put the arm somewhere else.
        prepare_handlers={eval_keys.SCENE: sim.env_reset, eval_keys.ARM: sim.sync_move},
        static_meta={**ROBOT_STATIC_META, 'simulation.mujoco_model_path': sim.mujoco_model_path},
        meta_source=sim.robot_meta,
        control_systems=(sim,),
        simulated=True,
    )
