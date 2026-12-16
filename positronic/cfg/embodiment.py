from typing import TYPE_CHECKING

import configuronic as cfn

import positronic.cfg.hardware.camera
import positronic.cfg.hardware.gripper
import positronic.cfg.hardware.roboarm
from positronic import keys
from positronic.dataset.serializers import Serializers
from positronic.drivers.camera import cameras_entry
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.models import GRIPPER_SITE, YAM_BASE_IN_EARLIER_BASE, EEFrame, ee_frames_entry
from positronic.eval import ROBOT_STATIC_META, Command, Embodiment, Observation
from positronic.eval import keys as eval_keys

if TYPE_CHECKING:
    import shared_kinematics as sk

    from positronic.drivers.roboarm.joint_motion import JointMotionLimits
    from positronic.drivers.roboarm.obstacles import Obstacles
    from positronic.drivers.roboarm.yam.compensation import Compensation
    from positronic.drivers.roboarm.yam.grasp import GraspTuning
    from positronic.drivers.roboarm.yam.settle import SettleTuning
    from positronic.drivers.roboarm.yam.stream import StreamTuning


@cfn.config(
    robot_arm=positronic.cfg.hardware.roboarm.franka_droid,
    gripper=positronic.cfg.hardware.gripper.robotiq,
    cameras=positronic.cfg.hardware.camera.droid,
)
def droid(robot_arm, gripper, cameras):
    """Real single-arm Franka (DROID) + Robotiq gripper + ZED cameras. static_meta records the ``meta`` of each camera
    under its image signal."""
    observations = {
        keys.ROBOT_STATE: Observation(robot_arm.state, Serializers.robot_state),
        keys.GRIP: Observation(gripper.grip, None),
        **{name: Observation(cam.frame, Serializers.camera_images) for name, cam in cameras.items()},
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
        static_meta={**ROBOT_STATIC_META, roboarm_keys.ROBOT: 'droid', **cameras_entry(cameras)},
        meta_source=robot_arm.robot_meta,
        arm_meta_sources={keys.JOINTS: robot_arm.arm_meta},
        ready_handlers={
            eval_keys.ARM: robot_arm.ready,
            eval_keys.GRIPPER: gripper.ready,
            **{name: cam.ready for name, cam in cameras.items()},
        },
        control_systems=(*cameras.values(), robot_arm, gripper),
        simulated=False,
    )


droid_3cam = droid.override(cameras=positronic.cfg.hardware.camera.droid_3cam)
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
    observations = {
        keys.ROBOT_STATE: Observation(robot_arm.state, Serializers.robot_state),
        keys.GRIP: Observation(robot_arm.grip, None),
        keys.ROBOT_SETPOINT: Observation(robot_arm.setpoint, Serializers.setpoint),
        **{name: Observation(cam.frame, Serializers.camera_images) for name, cam in cameras.items()},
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
            eval_keys.MOUNTS: {keys.JOINTS: robot_arm.base_pose.translation.tolist()},
            **cameras_entry(cameras),
        },
        meta_source=robot_arm.robot_meta,
        arm_meta_sources={keys.JOINTS: robot_arm.arm_meta},
        ready_handlers={eval_keys.ARM: robot_arm.ready, **{name: cam.ready for name, cam in cameras.items()}},
        control_systems=(*cameras.values(), robot_arm),
        simulated=False,
        idle_park_inputs=(robot_arm.idle_park_on,),
    )


@cfn.config(robot_arm=positronic.cfg.hardware.roboarm.trossen, cameras={})
def trossen(robot_arm, cameras):
    """Real single-arm Trossen WidowX AI: the arm driver carries the gripper (one controller drives both).
    static_meta records the ``meta`` of each camera under its image signal."""
    observations = {
        keys.ROBOT_STATE: Observation(robot_arm.state, Serializers.robot_state),
        keys.GRIP: Observation(robot_arm.grip, None),
        **{name: Observation(cam.frame, Serializers.camera_images) for name, cam in cameras.items()},
    }
    commands = {
        keys.ROBOT_COMMAND: Command(robot_arm.commands, Serializers.robot_command),
        keys.TARGET_GRIP: Command(robot_arm.target_grip, None),
    }
    return Embodiment(
        descriptor='trossen',
        observations=observations,
        commands=commands,
        prepare_handlers={eval_keys.ARM: robot_arm.sync_move, eval_keys.GRIPPER: robot_arm.sync_grip},
        static_meta={**ROBOT_STATIC_META, **cameras_entry(cameras)},
        meta_source=robot_arm.robot_meta,
        arm_meta_sources={keys.JOINTS: robot_arm.arm_meta},
        ready_handlers={name: cam.ready for name, cam in cameras.items()},
        control_systems=(*cameras.values(), robot_arm),
        simulated=False,
    )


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
    motion: 'JointMotionLimits',
    obstacles: 'Obstacles',
    cameras,
    park_after_idle_s: float | None,
    park_tuning: dict[str, 'SettleTuning'],
    move_tuning: dict[str, 'SettleTuning'],
    grasp_tuning: dict[str, 'GraspTuning | None'],
    box: dict[str, 'sk.Box | None'],
):
    """Real bimanual i2rt YAM on two CAN chains.

    Per-arm channels are the flat names the whole stack shares: ``robot_state.{side}`` expands into
    ``robot_state.{side}.q/.dq/.ee_pose`` on record and commands are ``robot_command.{side}`` +
    ``target_grip.{side}``. ``robot_setpoint.{side}.q/.grip`` records the joints and the grip that the driver sent
    to that arm, after IK. Each arm is mounted at ``mounts[side]``, so real ``ee_pose`` lands in the world
    frame the training data uses; static_meta records the mount of every arm built, keyed by the joint
    signal that drives it, and the ``meta`` of each camera under its image signal. ``compensation[side]`` is the
    gravity model and the friction that i2rt adds to the PD of that arm. ``gripper_force_cap_n`` is the force cap
    of both grippers, and ``grasp_tuning[side]`` is how the gripper
    of that arm closes on an object (see ``yam.Robot``). ``stream`` is how a streamed target moves each arm,
    ``motion`` the speed, acceleration and jerk limit of each joint of each arm, and ``obstacles`` what each move of
    each arm keeps clear of. ``box[side]`` is the workspace box of that arm in the
    world frame, and None runs no guard. Each arm's meta carries the settings that its chain reports.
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
            box=box[side],
        )
        for side, channel in zip(keys.BIMANUAL_ARMS, (left_channel, right_channel), strict=True)
    }
    observations = {
        **{f'{keys.ROBOT_STATE}.{s}': Observation(arm.state, Serializers.robot_state) for s, arm in arms.items()},
        **{f'{keys.GRIP}.{s}': Observation(arm.grip, None) for s, arm in arms.items()},
        **{
            keys.arm_channel(keys.ROBOT_SETPOINT, s): Observation(arm.setpoint, Serializers.setpoint)
            for s, arm in arms.items()
        },
        **{name: Observation(cam.frame, Serializers.camera_images) for name, cam in cameras.items()},
    }
    commands = {
        **{f'{keys.ROBOT_COMMAND}.{s}': Command(arm.commands, Serializers.robot_command) for s, arm in arms.items()},
        **{f'{keys.TARGET_GRIP}.{s}': Command(arm.target_grip, None) for s, arm in arms.items()},
    }
    joint_signals = {side: f'{keys.ROBOT_STATE}.{side}.q' for side in arms}
    pose_signals = [f'{keys.ROBOT_STATE}.{s}{keys.EE_POSE_SUFFIX}' for s in arms] + [
        f'{keys.ROBOT_COMMAND}.{s}{keys.POSE_SUFFIX}' for s in arms
    ]
    static_meta = {
        eval_keys.JOINT_SIGNALS: list(joint_signals.values()),
        eval_keys.POSE_SIGNALS: pose_signals,
        eval_keys.MOUNTS: {sig: mounts[side] for side, sig in joint_signals.items()},
        **ee_frames_entry({sig: EEFrame(site=GRIPPER_SITE) for sig in pose_signals}),
        **cameras_entry(cameras),
    }
    return Embodiment(
        descriptor='yam_bimanual',
        observations=observations,
        commands=commands,
        prepare_handlers={
            **{f'{eval_keys.ARM}.{s}': arm.sync_move for s, arm in arms.items()},
            **{f'{eval_keys.GRIPPER}.{s}': arm.sync_grip for s, arm in arms.items()},
        },
        static_meta=static_meta,
        # Both drivers emit the identical model; record one copy.
        meta_source=arms[keys.LEFT_ARM].robot_meta,
        arm_meta_sources={sig: arms[side].arm_meta for side, sig in joint_signals.items()},
        ready_handlers={
            **{f'{eval_keys.ARM}.{s}': arm.ready for s, arm in arms.items()},
            **{name: cam.ready for name, cam in cameras.items()},
        },
        control_systems=(*cameras.values(), *arms.values()),
        simulated=False,
        idle_park_inputs=tuple(arm.idle_park_on for arm in arms.values()),
    )


# The yambox station. Its CAN chains carry the names udev gives the two adapters, because `can0` and `can1`
# there are the onboard controllers and reach no arm.
yam_bimanual_yambox = yam_bimanual.override(
    left_channel='can_follower_l',
    right_channel='can_follower_r',
    # Measured on this station: the bases sit 0.61 m apart, in line and parallel, on a 0.003 plate on the table top at
    # 0.30.
    # The sim scene's plate is 0.011, so only z differs from the default: it is 0.008 lower.
    mounts={keys.LEFT_ARM: [0.30, 0.305, 0.2935], keys.RIGHT_ARM: [0.30, -0.305, 0.2935]},
    # A fit to live data over all poses of this station gives the mass of the end effector and the gravity factors,
    # except joint 2: its factor 0.96 is below the fit, so that the arm sags into the friction that holds it high on
    # a descent to the desk. Each friction value is below the static friction measured on its joint. The friction
    # fades out at rest: the sign of the speed noise flips it there, and the arms rattle.
    compensation=dict.fromkeys(
        keys.BIMANUAL_ARMS,
        positronic.cfg.hardware.roboarm.yam_compensation.override(
            gravity_comp_factor=[1.0, 0.96, 1.041, 0.994, 0.944, 1.0],
            ee_mass=0.925,
            use_coulomb_friction=True,
            coulomb_friction=[0.0, 0.85, 1.0, 0.04, 0.07, 0.0],
            coulomb_friction_fade=positronic.cfg.hardware.roboarm.yam_friction_fade.override(
                zero_below_rad_s=0.01, full_from_rad_s=0.02
            ),
        ),
    ),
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

# The yambox station with a RealSense D405 in place of each ZED camera.
# TODO: fit `compensation` again with the D405s on the wrists. It holds the fit of the ZED X One wrists, and the
# wrist camera and its mount are part of the end-effector mass.
yam_bimanual_yambox_d405 = yam_bimanual_yambox.override(
    cameras={
        keys.EXTERIOR_IMAGE: positronic.cfg.hardware.camera.yam_d405_top,
        keys.WRIST_LEFT_IMAGE: positronic.cfg.hardware.camera.yam_d405_wrist_left,
        keys.WRIST_RIGHT_IMAGE: positronic.cfg.hardware.camera.yam_d405_wrist_right,
    }
)


def mujoco_franka(sim, camera_dict):
    """Mujoco single-arm Franka + gripper over a given sim.

    Maps the sim's arm, gripper and camera ports into an embodiment, and its scene draw into the prepare a
    trial opens on. Which scene it draws (the loaders) and the privileged ground-truth are the eval's
    concern. 3 cameras because Mujoco does not render the second image when using only 2 cameras.
    """
    observations = {
        keys.ROBOT_STATE: Observation(sim.state, Serializers.robot_state),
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
