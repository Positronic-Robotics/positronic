"""Configs of the round driver (``positronic.dagger.rounds``): the rig and its teleoperator, the tasks and the model.

Run the round driver from the root of the repository, with the ``lerobot_0_3_3`` extra, so that ``python`` in the
commands of the model has LeRobot. A run gives the license of each of its sources, and lists them in
``training_licenses``::

    uv run --locked --extra lerobot_0_3_3 python -m positronic.dagger mujoco_lift_cube --output_dir=~/dagger/1 \
      --round_0.license=internal --rig.teleoperator.license=internal --model.license=internal \
      --training_licenses='["internal"]'
"""

from collections.abc import Iterator
from functools import partial
from itertools import count

import configuronic as cfn

from positronic import keys
from positronic.dagger.expert import CommandTuning, PathTuning, ScriptedExpert
from positronic.dagger.lift_cube import CUBE, CUBE_HALF, FRAMES, LIFT_CUBE_EXPERT, TABLE_TOP, lift_cube_script
from positronic.dagger.mujoco import LiftCubeRig, MakeTeleoperator
from positronic.dagger.rounds import ModelCommands, run
from positronic.eval import InferenceCharge, Task
from positronic.eval import keys as eval_keys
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
    # The Franka hand of ``MujocoSim`` stops on the 4 cm cube at an observed grip of about 0.3. Under 0.15 the hand is
    # near open, so a touch is not a hold. Over 0.9 the fingers closed past the cube, as an empty hand does.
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
