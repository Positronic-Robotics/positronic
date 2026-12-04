import numpy as np
import pytest
from eval_vocabulary.episode import GT_STATE_GRIPPER_CONTACT, GT_STATE_POSE, GT_STATE_SIGNAL

import pimm
from positronic import geom, keys
from positronic.cfg import dagger
from positronic.cfg.dagger import lift_cube_loaders
from positronic.cli.eval.run import TaskDriver, run_world
from positronic.dagger.expert import object_key
from positronic.dagger.lift_cube import CUBE, CUBE_HALF, CUBE_NAME, FRAMES, LIFT_CUBE_EXPERT, TABLE_TOP
from positronic.dagger.mujoco import GroundTruthSim, LiftCubeRig
from positronic.dagger.rounds import Idle, ModelCommands
from positronic.dagger.tests.records import owners
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.drivers.roboarm.command import CartesianPosition
from positronic.drivers.roboarm.models import ee_frames_entry
from positronic.eval import InferenceCharge, Task
from positronic.eval import keys as eval_keys
from positronic.policy.base import Policy, PolicyRun, Runtime, Step
from positronic.policy.dagger import BASE, MANAGER
from positronic.policy.keys import LICENSE, POLICY_META, TYPE
from positronic.simulator.mujoco.transforms import SetBodyPosition
from positronic.tests.testing_coutils import drive_scheduler
from positronic.utils import package_assets_path

MODEL = package_assets_path('assets/mujoco/franka_table.xml')
QUAT = geom.Rotation.Representation.QUAT
# How far and in what time ``_ComesThenGoes`` moves the arm toward the cube of seed 0, in +y.
SHIFT = 0.1  # m
SHIFT_SEC = 1.0
_LABELS = (f'{keys.ROBOT_COMMAND}{keys.POSE_SUFFIX}', keys.TARGET_GRIP)


class _ComesThenGoes(Policy):
    """A policy that moves the arm from its first pose ``SHIFT`` in +y in ``SHIFT_SEC``, and then back in -y at the
    same speed, with the measured grip."""

    def meta(self):
        return {TYPE: 'comes_then_goes', LICENSE: 'test', **ee_frames_entry(FRAMES)}

    def run(self, runtime: Runtime) -> PolicyRun:
        obs = yield
        start, start_ns = geom.Transform3D.from_vector(np.asarray(obs[keys.EE_POSE]), QUAT), runtime.time_ns
        while True:
            seconds = (runtime.time_ns - start_ns) / 1e9
            shift = SHIFT * (seconds if seconds < SHIFT_SEC else 2 * SHIFT_SEC - seconds) / SHIFT_SEC
            moved = geom.Transform3D(start.translation + [0.0, shift, 0.0], start.rotation)
            commands = {keys.ROBOT_COMMAND: CartesianPosition(moved), keys.TARGET_GRIP: float(obs[keys.GRIP])}
            obs = yield Step(commands, runtime.time_ns + 66_000_000)


@pytest.fixture(scope='module')
def rig() -> LiftCubeRig:
    expert = dagger.lift_cube_expert.override(license='test').instantiate()
    return LiftCubeRig(MODEL, lift_cube_loaders.instantiate(), teleoperator=expert, cameras={})


def test_the_station_has_the_observations_and_the_commands_of_the_mujoco_franka(rig):
    station = rig.station()

    assert set(station.embodiment.observations) == {keys.ROBOT_STATE, keys.GRIP}
    assert set(station.embodiment.commands) == {keys.ROBOT_COMMAND, keys.TARGET_GRIP}


def test_lerobot_act_of_the_config_learns_the_pose_and_the_grip_command_of_the_one_arm():
    model = dagger.mujoco_lift_cube.kwargs['model'].override(license='test').instantiate()

    assert model.labels == _LABELS


@pytest.mark.timeout(120.0)
def test_in_round_0_the_expert_takes_over_from_the_round_0_policy_once_and_lifts_the_cube(tmp_path):
    no_model = ModelCommands(labels=_LABELS, convert=('true',), train=('true',), serve=('true',), license='test')
    output = tmp_path / 'rounds'
    dagger.mujoco_lift_cube.override(
        model=no_model,
        rounds=1,
        episodes=1,
        output_dir=str(output),
        training_licenses=['test'],
        # With no camera the rig needs no renderer.
        **{'round_0.license': 'test', 'rig.teleoperator.license': 'test', 'rig.cameras': {}, 'tasks.timeout_sec': 10.0},
    ).instantiate()

    [record] = LocalDataset(output / 'round_0' / 'records')
    assert (record[eval_keys.SUCCESS], record[eval_keys.TERMINATED]) == (True, True)
    assert owners(record) == [BASE, MANAGER]
    assert record[f'{POLICY_META}.{BASE}.{TYPE}'] == Idle.WIRE_NAME
    assert record[f'{POLICY_META}.{MANAGER}.{TYPE}'] == LIFT_CUBE_EXPERT
    assert record[f'{POLICY_META}.{MANAGER}.{LICENSE}'] == 'test'
    assert any(record[GT_STATE_SIGNAL + object_key(CUBE_NAME, GT_STATE_GRIPPER_CONTACT)].values())
    assert len(LocalDataset(output / 'round_0' / 'training_data')) == 1


@pytest.mark.timeout(120.0)
def test_the_expert_takes_over_from_a_policy_that_moves_on_and_then_leaves_its_path_and_hands_back(tmp_path, rig):
    task = Task(
        'lift the cube', 6.0, prepare_args={eval_keys.SCENE: {eval_keys.SEED: 0}}, inference_charge=InferenceCharge.NONE
    )
    station = rig.station()

    run_world(
        station.embodiment,
        TaskDriver(lambda: [task], rig.dagger(station, _ComesThenGoes()), LocalDatasetWriter(tmp_path)),
        privileged=dict(station.privileged),
        done=station.done,
        control_systems=station.control_systems,
        connections=station.connections,
    )

    [record] = LocalDataset(tmp_path)
    sources = owners(record)
    assert sources.count(MANAGER) >= 2
    assert sources.count(BASE) >= 2


def test_the_ground_truth_gives_the_pose_of_each_named_object_and_whether_a_finger_touches_it():
    at = (0.5, 0.1, TABLE_TOP + CUBE_HALF)
    loaders = (CUBE, SetBodyPosition(body_name=CUBE.body_name, position=at))
    sim = GroundTruthSim(MODEL, loaders, objects={CUBE_NAME: CUBE.body_name}, gt_state_fps=50.0)

    with pimm.World(virtual_time=True) as world:
        truth = world.pair(sim.gt_state)
        scheduler = world.start([sim])
        drive_scheduler(scheduler, steps=int(0.1 / sim.model.opt.timestep) + 10)
        value = truth.value

    np.testing.assert_allclose(value[object_key(CUBE_NAME, GT_STATE_POSE)], [*at, 1.0, 0.0, 0.0, 0.0], atol=1e-3)
    assert value[object_key(CUBE_NAME, GT_STATE_GRIPPER_CONTACT)] is False
