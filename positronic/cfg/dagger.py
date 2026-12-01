"""Configs of the round driver (``positronic.dagger.rounds``): the rig and its teleoperator, the tasks and the model.

Run the round driver from the root of the repository, with the ``lerobot_0_3_3`` extra, so that ``python`` in the
commands of the model has LeRobot. A run gives the license of each of its sources, and lists them in
``training_licenses``::

    uv run --locked --extra lerobot_0_3_3 python -m positronic.dagger mujoco_lift_cube --output_dir=~/dagger/1 \
      --round_0_license=internal --rig.teleoperator.license=internal --model.license=internal \
      --training_licenses='["internal"]'

``mujoco_lift_cube_headset`` runs the same rounds with a person at the teleop service (``positronic teleop``) on the
same machine.

``yambox_bottles`` runs on the yambox rig, with the ``hardware`` and ``yam`` extras and the teleop service
(``positronic teleop``) on the same machine. The ``yam`` extra conflicts with ``lerobot_0_3_3``. So each round trains
on a GPU VM (``presigned_trainer``), and the policy server runs in the environment ``.venv-lerobot``::

    UV_PROJECT_ENVIRONMENT=.venv-lerobot uv sync --locked --extra lerobot_0_3_3
    uv run --locked --extra hardware --extra yam python -m positronic.dagger yambox_bottles --output_dir=~/dagger/1 \
      --trainer.urls=~/dagger/yambox-1.json --round_0_license=internal --rig.teleoperator.license=internal \
      --model.license=internal --training_licenses='["internal"]'

``yambox_check`` runs round 0 of the check of the yambox rig with nobody in the headset, and no Train step::

    uv run --locked --extra hardware --extra yam python -m positronic.dagger yambox_check --output_dir=~/dagger/check-1
"""

import math
from collections.abc import Iterator, Sequence
from functools import partial
from itertools import count, repeat

import configuronic as cfn
import numpy as np

import positronic.cfg.embodiment
import positronic.cfg.policy
from positronic import geom, keys
from positronic.cfg.eval.sim.robolab import yam_camera_dict, yam_embodiment
from positronic.dagger.banana_in_bowl import BananaInBowlExpert, layout
from positronic.dagger.env_server import EnvServerRig
from positronic.dagger.expert import CommandTuning, PathTuning
from positronic.dagger.hardware import HardwareRig
from positronic.dagger.hold import StepLimit
from positronic.dagger.keys import NO_LICENSE
from positronic.dagger.lift_cube import CUBE, CUBE_HALF, TABLE_TOP, LiftCubeExpert
from positronic.dagger.mujoco import LiftCubeRig
from positronic.dagger.presigned import PresignedTrainer
from positronic.dagger.rounds import MakeTeleoperator, ModelCommands, Rig, RoundZeroPolicy, collect_round_0, run
from positronic.dagger.teleoperator import Teleoperator
from positronic.drivers.rig_operator import RigOperatorKeys
from positronic.drivers.roboarm.command import JointPosition
from positronic.drivers.roboarm.yam.driver import CLOSED_GRIP, OPEN_GRIP, START_JOINTS
from positronic.eval import InferenceCharge, Task
from positronic.eval import keys as eval_keys
from positronic.simulator.mujoco.transforms import SetBodyPosition
from positronic.simulator.robolab import keys as robolab_keys
from positronic.simulator.robolab.adapter import RobolabYamAdapter
from positronic.simulator.robolab.launcher import serve_robolab
from positronic.utils import package_assets_path

# Where a scripted expert parks the grip point of a YAM arm, from the mount. Nearer the mount or higher, the grip cannot
# point straight down: joint 4 gets to its limit, and the IK finds no solution.
YAM_PARK = (0.2, 0.0, 0.2)
# How far the deadline of a RoboLab trial is past the episode length, so that the verdict of the env ends each trial,
# as in ``positronic.cfg.eval.sim.robolab``.
_VERDICT_MARGIN_SEC = 10.0


@cfn.config()
def lift_cube_loaders():
    """The scene of ``lift_cube``: one cube at a random place on the table, in reach of the arm."""
    height = TABLE_TOP + CUBE_HALF
    return [
        CUBE,
        SetBodyPosition(body_name=CUBE.body_name, random_position=((0.4, -0.15, height), (0.6, 0.15, height))),
    ]


@cfn.config(
    rise_margin=0.03,
    lift_margin=0.06,
    held_grip=(0.15, 0.9),
    command=cfn.Config(CommandTuning),
    path=cfn.Config(PathTuning),
)
def lift_cube_expert(
    license: str,
    rise_margin: float,
    lift_margin: float,
    held_grip: tuple[float, float],
    command: CommandTuning,
    path: PathTuning,
) -> MakeTeleoperator:
    """The scripted expert of ``lift_cube`` on the Franka of ``MujocoSim``, which states the license ``license``.
    ``rise_margin``, ``lift_margin`` and ``command`` tune the motion of the arm, and ``held_grip`` the check of the
    hold, as ``LiftCube`` says. ``path`` says when the source that drives leaves the path of the expert."""
    return partial(
        LiftCubeExpert,
        license,
        rise_margin=rise_margin,
        lift_margin=lift_margin,
        held_grip=held_grip,
        command=command,
        path=path,
    )


# The Franka of ``MujocoSim`` with the ``lift_cube`` scene and its scripted expert, and the wrist and the exterior
# cameras that ``lerobot_act`` learns from.
lift_cube_rig = cfn.Config(
    LiftCubeRig,
    mujoco_model_path=package_assets_path('assets/mujoco/franka_table.xml'),
    loaders=lift_cube_loaders,
    teleoperator=lift_cube_expert,
    cameras={keys.WRIST_IMAGE: 'handcam_left_ph', keys.EXTERIOR_IMAGE: 'agentview'},
)


@cfn.config(timeout_sec=15.0, first_seed=0)
def lift_cube(timeout_sec: float, first_seed: int) -> Iterator[Task]:
    """The lift-cube task of ``MujocoSim``, with the seeds from ``first_seed`` on. The seed draws the place of the
    cube."""
    for seed in count(first_seed):
        yield Task(
            'lift the cube',
            timeout_sec,
            prepare_args={eval_keys.SCENE: {eval_keys.SEED: seed}},
            meta={eval_keys.SEED: seed},
            inference_charge=InferenceCharge.NONE,
        )


# The modules of LeRobot ACT. ``python`` in the convert and the train commands is the interpreter of the host of the
# trainer.
_LEROBOT = 'positronic.vendors.lerobot_0_3_3'
_GRIPPER_FRAME = '@positronic.cfg.codecs.gripper_frame'


@cfn.config(codec='ee', arms=keys.ONE_ARM, num_train_steps=50_000, server_python='python', host='localhost')
def lerobot_act(
    codec: str, arms: tuple[str | None, ...], license: str, num_train_steps: int, server_python: str, host: str
) -> ModelCommands:
    """LeRobot ACT of ``positronic.vendors.lerobot_0_3_3`` with the codec and the server pipeline ``codec``, which
    learns the pose and the grip command of each arm of ``arms``. ``license`` is the license of each checkpoint.
    ``server_python`` is the interpreter of the policy server, on the host of the round driver. The policy server
    binds ``host``."""
    labels = (
        *(f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.POSE_SUFFIX}' for arm in arms),
        *(keys.arm_channel(keys.TARGET_GRIP, arm) for arm in arms),
    )
    return ModelCommands(
        labels=labels,
        convert=(
            *('python', '-m', f'{_LEROBOT}.to_lerobot', 'convert'),
            *('--dataset.dataset=@positronic.cfg.ds.local', '--dataset.dataset.path={training_data}'),
            *(f'--dataset.codec=@{_LEROBOT}.codecs.{codec}', f'--dataset.codec.ee_frame={_GRIPPER_FRAME}'),
            '--output_dir={converted}',
        ),
        train=(
            *('python', '-m', f'{_LEROBOT}.train', '--input_path={converted}', f'--codec=@{_LEROBOT}.codecs.{codec}'),
            *('--output_dir={checkpoint.parent}', '--exp_name={checkpoint.name}'),
            f'--num_train_steps={num_train_steps}',
        ),
        serve=(
            *(server_python, '-m', f'{_LEROBOT}.server', codec, '--model.checkpoints_dir={checkpoint}'),
            *('--model.license={license}', f'--pipeline.ee_frame={_GRIPPER_FRAME}'),
            *('--websocket.served_address.host={host}', '--websocket.served_address.port={port}'),
        ),
        license=license,
        host=host,
    )


# The trainer of ``run`` that trains each round on a GPU job of another host, through the presigned URLs of the round
# driver in the file ``urls``: ``--trainer=@positronic.cfg.dagger.presigned_trainer --trainer.urls=~/dagger/rig.json``.
presigned_trainer = cfn.Config(PresignedTrainer)

# DAgger rounds of ``lift_cube`` on the Franka of ``MujocoSim``, with LeRobot ACT.
mujoco_lift_cube = run.override(rig=lift_cube_rig, tasks=lift_cube, model=lerobot_act, rounds=3, episodes=20)

# A person behind the Franka of ``lift_cube_rig``, through the teleop service on this machine, in a takeover session.
# The headset shows the exterior camera.
franka_takeover_console = positronic.cfg.policy.teleop_collect.override(**{
    'address.query.takeover': True,
    'address.query.cameras': [keys.EXTERIOR_IMAGE],
})

# The DAgger rounds of ``mujoco_lift_cube`` with a person at the teleop service as the teleoperator, in place of the
# scripted expert. A person rehearses the takeovers of a rig with it.
mujoco_lift_cube_headset = mujoco_lift_cube.override(
    rig=lift_cube_rig.override(teleoperator=cfn.Config(Teleoperator, console=franka_takeover_console))
)


@cfn.config(cameras=robolab_keys.TOP_AND_WRISTS)
def robolab_rig(cameras: str, teleoperator: MakeTeleoperator) -> Rig:
    """The two-arm YAM in the RoboLab env server, which renders the camera set ``cameras``. The teleoperator is the
    expert ``teleoperator``. The tasks give the same camera set."""
    camera_dict = yam_camera_dict(robolab_keys.camera_set(robolab_keys.YAM, cameras))
    return EnvServerRig(
        RobolabYamAdapter(camera_dict),
        partial(serve_robolab, robot=robolab_keys.YAM),
        embodiment=partial(yam_embodiment, camera_dict=camera_dict),
        ground_truth=robolab_keys.GT_STATE,
        teleoperator=teleoperator,
    )


@cfn.config(timeout_sec=30.0, first_seed=0, move_m=0.05, turn_deg=30.0, cameras=robolab_keys.TOP_AND_WRISTS)
def banana_in_bowl(timeout_sec: float, first_seed: int, move_m: float, turn_deg: float, cameras: str) -> Iterator[Task]:
    """RoboLab's ``BananaInBowlTask``, with the seeds from ``first_seed`` on and the camera set ``cameras`` of the rig.
    The env ends each episode at ``timeout_sec``. The layout of each seed moves the banana and the bowl up to ``move_m``
    from the scene file, and turns the banana up to ``turn_deg``."""
    for seed in count(first_seed):
        scene = {
            eval_keys.TASK: 'BananaInBowlTask',
            robolab_keys.INSTRUCTION_TYPE: 'default',
            robolab_keys.CAMERAS: cameras,
            robolab_keys.EPISODE_LENGTH_OVERRIDE: timeout_sec,
            robolab_keys.STATE: layout(np.random.default_rng(seed), move_m, math.radians(turn_deg)),
        }
        yield Task(
            'put the banana in the bowl',
            timeout_sec + _VERDICT_MARGIN_SEC,
            prepare_args={eval_keys.SCENE: scene},
            meta={eval_keys.SEED: seed},
            inference_charge=InferenceCharge.NONE,
        )


# The statics of the YAM in RoboLab, as positronic-next measured them on its RoboLab YAM. The pads of its linear
# gripper close 40.8 mm off ``GRIPPER_SITE``. Its grip points straight down at the grasp height up to 0.48 m from the
# mount. Joint 6 is at 0 at the yaw 90 degrees from the mount heading, and spans +-120 degrees. The IK misses past about
# 110 degrees, so the expert keeps to 100.
@cfn.config(
    grip_point=(0.0, 0.0408, -0.003),
    reach=0.48,
    rest_yaw_deg=90.0,
    wrist_turn_deg=100.0,
    park=YAM_PARK,
    rise_margin=0.03,
    tilt_per_m_deg=60.0 / 0.16,
    max_tilt_deg=60.0,
    held_grip=(0.3, 0.9),
    command=cfn.Config(CommandTuning),
    path=cfn.Config(PathTuning),
)
def banana_in_bowl_expert(
    license: str,
    grip_point: Sequence[float],
    reach: float,
    rest_yaw_deg: float,
    wrist_turn_deg: float,
    park: Sequence[float],
    rise_margin: float,
    tilt_per_m_deg: float,
    max_tilt_deg: float,
    held_grip: tuple[float, float],
    command: CommandTuning,
    path: PathTuning,
) -> MakeTeleoperator:
    """The scripted expert of ``BananaInBowlTask`` on the YAM, which states the license ``license``. Each arm has the
    statics of ``ReachStatics``: ``grip_point`` (a position from ``GRIPPER_SITE``), ``reach``, ``park``,
    ``rise_margin``, ``held_grip``, ``command``, and the rest yaw, the wrist turn, the tilt per m and the largest tilt
    in degrees. ``path`` says when the source that drives leaves the path of the expert."""
    return partial(
        BananaInBowlExpert.for_yam,
        license,
        grip_point=geom.Transform3D(np.asarray(grip_point, dtype=np.float64)),
        reach=reach,
        rest_yaw=math.radians(rest_yaw_deg),
        wrist_turn=math.radians(wrist_turn_deg),
        park=np.asarray(park, dtype=np.float64),
        rise_margin=rise_margin,
        tilt_per_m=math.radians(tilt_per_m_deg),
        max_tilt=math.radians(max_tilt_deg),
        held_grip=held_grip,
        command=command,
        path=path,
    )


# DAgger rounds of ``BananaInBowlTask`` on the two-arm YAM in the RoboLab env server, with LeRobot ACT.
robolab_banana_in_bowl = run.override(
    rig=robolab_rig.override(teleoperator=banana_in_bowl_expert),
    tasks=banana_in_bowl,
    model=lerobot_act.override(codec='ee_bimanual', arms=keys.BIMANUAL_ARMS),
    rounds=3,
    episodes=20,
)


# A person behind the arms of the bimanual YAM, through the teleop service on this machine, in a takeover session.
yam_takeover_console = positronic.cfg.policy.teleop_yam.override(**{'address.query.takeover': True})


# The arms wait while the rig operator sets the scene and while the person presses Ready. An idle park would move them
# then, so the rig parks the arms only when the run ends.
# The step limit of each arm has the values of the step limit of the yambox rig of positronic-next, which the owner
# chose for that rig.
@cfn.config(
    embodiment=positronic.cfg.embodiment.yam_bimanual_yambox.override(park_after_idle_s=None),
    rig_operator=cfn.Config(RigOperatorKeys),
    teleoperator=cfn.Config(Teleoperator, console=yam_takeover_console),
    step_limit=cfn.Config(StepLimit, joints=0.05, position=0.02, rotation=0.1, grip=0.2),
)
def yambox_rig(
    embodiment: cfn.Config, rig_operator: cfn.Config, teleoperator: Teleoperator, step_limit: StepLimit
) -> Rig:
    """The ``HardwareRig`` of the yambox rig, with the step limit ``step_limit`` on each arm. It makes ``embodiment``
    and ``rig_operator`` in each world. The rig operator uses the keys of ``RigOperatorKeys`` in the terminal of the
    run."""
    limits: dict[str | None, StepLimit] = dict.fromkeys(keys.BIMANUAL_ARMS, step_limit)
    return HardwareRig(embodiment.instantiate, rig_operator.instantiate, teleoperator, limits)


@cfn.config(timeout_sec=60.0)
def bottles(timeout_sec: float) -> Iterator[Task]:
    """The bottles task of the yambox rig in each episode, with the time limit ``timeout_sec``. The rig operator sets
    the scene, and each arm moves to the start pose of the YAM driver with its gripper open."""
    prepare_args = {
        eval_keys.SCENE: (
            'Put the bin between the arms. Put the bottles on the table, each at a different place than in the last '
            'episode.'
        ),
        **{keys.arm_channel(eval_keys.ARM, arm): JointPosition(positions=START_JOINTS) for arm in keys.BIMANUAL_ARMS},
        **{keys.arm_channel(eval_keys.GRIPPER, arm): OPEN_GRIP for arm in keys.BIMANUAL_ARMS},
    }
    return repeat(Task('put the plastic bottles in the bin', timeout_sec, prepare_args=prepare_args))


# DAgger rounds of the bottles task on the yambox rig, with two-arm LeRobot ACT that trains on a GPU VM and serves in
# ``.venv-lerobot``.
yambox_bottles = run.override(
    rig=yambox_rig,
    tasks=bottles,
    model=lerobot_act.override(codec='ee_bimanual', arms=keys.BIMANUAL_ARMS, server_python='.venv-lerobot/bin/python'),
    trainer=presigned_trainer,
    rounds=2,
    episodes=20,
)


@cfn.config(timeout_sec=90.0)
def rig_check(timeout_sec: float) -> list[Task]:
    """The two episodes of the check of the yambox rig with nobody in the headset, with the time limit ``timeout_sec``.
    Each arm moves to the start pose of the YAM driver and closes its gripper on nothing. The person at the rig presses
    the e-stop in the second episode."""
    arms = {
        **{keys.arm_channel(eval_keys.ARM, arm): JointPosition(positions=START_JOINTS) for arm in keys.BIMANUAL_ARMS},
        **{keys.arm_channel(eval_keys.GRIPPER, arm): CLOSED_GRIP for arm in keys.BIMANUAL_ARMS},
    }
    scenes = (
        'Clear the table, and keep out of the reach of the arms. Do not press the e-stop.',
        'Clear the table, and keep out of the reach of the arms. Press the e-stop after the episode starts.',
    )
    return [Task('hold the arms still', timeout_sec, prepare_args={eval_keys.SCENE: scene, **arms}) for scene in scenes]


# Round 0 of ``rig_check`` on the yambox rig, with no Train step. The console of the teleoperator is a second
# ``RoundZeroPolicy``, so no source sends a command and nobody is in the headset. Each source states the license
# ``none``, so the DAgger reader drops the records of the check.
yambox_check = cfn.Config(
    collect_round_0,
    rig=yambox_rig.override(**{
        'teleoperator.console': cfn.Config(RoundZeroPolicy, license=NO_LICENSE),
        'teleoperator.license': NO_LICENSE,
    }),
    tasks=rig_check,
    round_0_license=NO_LICENSE,
)
