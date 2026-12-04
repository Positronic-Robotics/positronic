"""Configs of the round driver (``positronic.dagger.rounds``): the rig and its teleoperator, the tasks and the model.

Run the round driver from the root of the repository, with the ``lerobot_0_3_3`` extra, so that ``python`` in the
commands of the model has LeRobot. A run gives the license of each of its sources, and lists them in
``training_licenses``::

    uv run --locked --extra lerobot_0_3_3 python -m positronic.dagger mujoco_lift_cube --output_dir=~/dagger/1 \
      --round_0.license=internal --rig.teleoperator.license=internal --model.license=internal \
      --training_licenses='["internal"]'

``yambox_rig`` and ``bottles`` are the rig and the task of the yambox. A run on them needs a model that learns two arms.
"""

from collections.abc import Iterator
from functools import partial
from itertools import count, repeat

import configuronic as cfn
import numpy as np

import positronic.cfg.embodiment
import positronic.cfg.policy
from positronic import keys
from positronic.cfg.hardware.roboarm import YAM_NOMINAL_JOINTS
from positronic.dagger.expert import CommandTuning, PathTuning, ScriptedExpert
from positronic.dagger.hardware import HardwareRig
from positronic.dagger.hold import StepLimit
from positronic.dagger.lift_cube import CUBE, CUBE_HALF, FRAMES, LIFT_CUBE_EXPERT, TABLE_TOP, lift_cube_script
from positronic.dagger.mujoco import LiftCubeRig, MakeTeleoperator
from positronic.dagger.rounds import ModelCommands, Rig, run
from positronic.drivers.rig_operator import RigOperatorKeys
from positronic.drivers.roboarm.command import JointPosition
from positronic.eval import InferenceCharge, Task
from positronic.eval import keys as eval_keys
from positronic.policy.base import Policy
from positronic.policy.codecs.metadata import Metadata
from positronic.policy.keys import LICENSE
from positronic.policy.sequential import Sequential
from positronic.simulator.mujoco.transforms import SetBodyPosition
from positronic.utils import package_assets_path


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
    script = partial(
        lift_cube_script, rise_margin=rise_margin, lift_margin=lift_margin, held_grip=held_grip, command=command
    )
    return partial(ScriptedExpert, name=LIFT_CUBE_EXPERT, license=license, frames=FRAMES, script=script, path=path)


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


# The modules of LeRobot ACT. ``python`` in the commands is the interpreter of the host of the round driver.
_LEROBOT = 'positronic.vendors.lerobot_0_3_3'
_GRIPPER_FRAME = '@positronic.cfg.codecs.gripper_frame'


@cfn.config(num_train_steps=50_000)
def lerobot_act(license: str, num_train_steps: int) -> ModelCommands:
    """LeRobot ACT of ``positronic.vendors.lerobot_0_3_3`` with the codec and the server pipeline ``ee``, which learns
    the pose and the grip command of the one arm. ``license`` is the license of each checkpoint."""
    return ModelCommands(
        labels=(f'{keys.ROBOT_COMMAND}{keys.POSE_SUFFIX}', keys.TARGET_GRIP),
        convert=(
            *('python', '-m', f'{_LEROBOT}.to_lerobot', 'convert'),
            *('--dataset.dataset=@positronic.cfg.ds.local', '--dataset.dataset.path={training_data}'),
            *(f'--dataset.codec=@{_LEROBOT}.codecs.ee', f'--dataset.codec.ee_frame={_GRIPPER_FRAME}'),
            '--output_dir={converted}',
        ),
        train=(
            *('python', '-m', f'{_LEROBOT}.train', '--input_path={converted}', f'--codec=@{_LEROBOT}.codecs.ee'),
            *('--output_dir={checkpoint.parent}', '--exp_name={checkpoint.name}'),
            f'--num_train_steps={num_train_steps}',
        ),
        serve=(
            *('python', '-m', f'{_LEROBOT}.server', 'ee', '--model.checkpoints_dir={checkpoint}'),
            *('--model.license={license}', f'--pipeline.ee_frame={_GRIPPER_FRAME}'),
            *('--websocket.served_address.host={host}', '--websocket.served_address.port={port}'),
        ),
        license=license,
    )


# DAgger rounds of ``lift_cube`` on the Franka of ``MujocoSim``, with LeRobot ACT.
mujoco_lift_cube = run.override(rig=lift_cube_rig, tasks=lift_cube, model=lerobot_act, rounds=3, episodes=20)


@cfn.config()
def teleoperator(console: Policy, license: str) -> Policy:
    """The teleoperator at a rig: ``console``, the console of the person, with ``license``, the license of the commands
    of the person, in its ``meta()``."""
    return Sequential(Metadata({LICENSE: license}), console)


# A person behind the arms of the bimanual YAM, through the teleop service on this machine, in a takeover session.
yam_takeover_console = positronic.cfg.policy.teleop_yam.override(**{'address.query.takeover': True})


# The arms wait while the rig operator sets the scene and while the person presses Ready. An idle park would move them
# then, so the rig parks the arms only when the run ends.
# The step limit of each arm has the values of the step limit of the yambox rig of positronic-next, which the owner
# chose for that rig.
@cfn.config(
    embodiment=positronic.cfg.embodiment.yam_bimanual_yambox.override(park_after_idle_s=None),
    rig_operator=cfn.Config(RigOperatorKeys),
    teleoperator=teleoperator.override(console=yam_takeover_console),
    step_limit=cfn.Config(StepLimit, joints=0.05, position=0.02, rotation=0.1, grip=0.2),
)
def yambox_rig(embodiment: cfn.Config, rig_operator: cfn.Config, teleoperator: Policy, step_limit: StepLimit) -> Rig:
    """The ``HardwareRig`` of the yambox rig, with the step limit ``step_limit`` on each arm. It makes ``embodiment``
    and ``rig_operator`` for each Collect step. The rig operator uses the keys of ``RigOperatorKeys`` in the terminal
    of the run."""
    limits: dict[str | None, StepLimit] = dict.fromkeys(keys.BIMANUAL_ARMS, step_limit)
    return HardwareRig(embodiment.instantiate, rig_operator.instantiate, teleoperator, limits)


@cfn.config(timeout_sec=60.0)
def bottles(timeout_sec: float) -> Iterator[Task]:
    """The bottles task of the yambox rig in each episode, with the time limit ``timeout_sec``. The rig operator sets
    the scene, and each arm moves to the nominal pose with its gripper open."""
    prepare_args = {
        eval_keys.SCENE: (
            'Put the bin between the arms. Put the bottles on the table, each at a different place than in the last '
            'episode.'
        ),
        **{
            keys.arm_channel(eval_keys.ARM, arm): JointPosition(positions=np.asarray(YAM_NOMINAL_JOINTS))
            for arm in keys.BIMANUAL_ARMS
        },
        **{keys.arm_channel(eval_keys.GRIPPER, arm): 0.0 for arm in keys.BIMANUAL_ARMS},
    }
    return repeat(Task('put the plastic bottles in the bin', timeout_sec, prepare_args=prepare_args))
