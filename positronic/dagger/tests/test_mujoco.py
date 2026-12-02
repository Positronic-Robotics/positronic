from collections.abc import Callable
from functools import partial

import numpy as np
import pytest
from eval_vocabulary.episode import GT_STATE_GRIPPER_CONTACT, GT_STATE_POSE, GT_STATE_SIGNAL
from positronic_model_server.websocket_wire import ServedUnixSocket

import pimm
from positronic import geom, keys
from positronic.cfg import dagger
from positronic.cfg.dagger import lift_cube_loaders
from positronic.dagger.expert import object_key
from positronic.dagger.license import RECORDED_CONTROL_SOURCE, SOURCE_META
from positronic.dagger.lift_cube import CUBE, CUBE_HALF, CUBE_NAME, FRAMES, TABLE_TOP, LiftCubeExpert
from positronic.dagger.mujoco import GroundTruthSim, LiftCubeRig
from positronic.dagger.reader import RECORDED_SHADOW
from positronic.dagger.rounds import ModelCommands, RoundZeroPolicy, collect
from positronic.dagger.takeover import Driver, Takeover
from positronic.dagger.teleoperator import Teleoperator
from positronic.dagger.tests.headset import Headset
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.drivers.recording import HARNESS_WALL, HARNESS_WORLD
from positronic.drivers.roboarm.command import CartesianPosition
from positronic.drivers.roboarm.models import ee_frames_entry
from positronic.eval import Embodiment, InferenceCharge, Task
from positronic.eval import keys as eval_keys
from positronic.policy.base import Policy, PolicyRun, Runtime, Step
from positronic.policy.keys import LICENSE, TYPE
from positronic.simulator.mujoco.transforms import SetBodyPosition
from positronic.teleop.service import TeleopService
from positronic.tests.testing_coutils import drive_scheduler
from positronic.utils import package_assets_path

MODEL = package_assets_path('assets/mujoco/franka_table.xml')
RISE = 0.01  # m


class _Rises(Policy):
    """A policy that commands the measured pose ``RISE`` higher, with the measured grip, as the stub model does."""

    def meta(self):
        return {TYPE: 'rises', LICENSE: 'test', **ee_frames_entry(FRAMES)}

    def run(self, runtime: Runtime) -> PolicyRun:
        obs = yield
        while True:
            pose = geom.Transform3D.from_vector(np.asarray(obs[keys.EE_POSE]), geom.Rotation.Representation.QUAT)
            up = geom.Transform3D(pose.translation + [0.0, 0.0, RISE], pose.rotation)
            commands = {keys.ROBOT_COMMAND: CartesianPosition(up), keys.TARGET_GRIP: float(obs[keys.GRIP])}
            obs = yield Step(commands, runtime.time_ns + 66_000_000)


def _collect(tmp_path, rig: LiftCubeRig, policy: Callable[[Embodiment], Policy], driver: Driver, timeout_sec: float):
    """The record of one episode of ``lift_cube`` on ``rig``, where the expert can take over from the policy that
    ``policy`` makes for the embodiment, and ``driver`` drives the first step."""
    task = Task(
        'lift the cube',
        timeout_sec,
        prepare_args={eval_keys.SCENE: {eval_keys.SEED: 0}},
        inference_charge=InferenceCharge.NONE,
    )
    with rig.station() as station:
        serializers = {name: command.serializer for name, command in station.embodiment.commands.items()}
        takeover = Takeover(policy(station.embodiment), station.teleoperator, serializers, driver=driver)
        collect(station, [task], takeover, LocalDatasetWriter(tmp_path))
    [record] = LocalDataset(tmp_path)
    return record


@pytest.fixture(scope='module')
def rig() -> LiftCubeRig:
    return LiftCubeRig(MODEL, lift_cube_loaders.instantiate(), teleoperator=partial(LiftCubeExpert, 'test'))


def test_the_station_has_the_observations_and_the_commands_of_the_mujoco_franka(rig):
    with rig.station() as station:
        assert set(station.embodiment.observations) == {keys.ROBOT_STATE, keys.GRIP}
        assert set(station.embodiment.commands) == {keys.ROBOT_COMMAND, keys.TARGET_GRIP}


@pytest.mark.timeout(120.0)
def test_an_expert_that_drives_from_the_first_step_lifts_the_cube_and_never_hands_back(tmp_path, rig):
    def round_0(embodiment: Embodiment) -> Policy:
        return RoundZeroPolicy('test', embodiment.commands)

    record = _collect(tmp_path, rig, round_0, Driver.TELEOPERATOR, timeout_sec=10.0)

    assert (record[eval_keys.SUCCESS], record[eval_keys.TERMINATED]) == (True, True)
    assert list(record[RECORDED_CONTROL_SOURCE].values()) == [Driver.TELEOPERATOR]
    assert record[f'{SOURCE_META[Driver.TELEOPERATOR]}.{TYPE}'] == LiftCubeExpert.WIRE_NAME
    assert record[f'{SOURCE_META[Driver.TELEOPERATOR]}.{LICENSE}'] == 'test'
    assert any(record[GT_STATE_SIGNAL + object_key(CUBE_NAME, GT_STATE_GRIPPER_CONTACT)].values())


@pytest.mark.timeout(120.0)
def test_the_expert_takes_over_from_a_policy_that_leaves_its_path_and_hands_back(tmp_path, rig):
    record = _collect(tmp_path, rig, lambda embodiment: _Rises(), Driver.POLICY, timeout_sec=6.0)

    sources = list(record[RECORDED_CONTROL_SOURCE].values())
    assert sources.count(Driver.TELEOPERATOR) >= 2
    assert sources.count(Driver.POLICY) >= 2
    assert len(record[f'{RECORDED_SHADOW}.{Driver.POLICY}.{keys.TARGET_EE_POSE}']) > 0


def test_round_0_starts_with_the_policy_for_a_person_and_with_the_scripted_expert_for_an_expert(rig):
    person = Teleoperator(RoundZeroPolicy('test', ()), 'test')
    rehearsal = LiftCubeRig(MODEL, lift_cube_loaders.instantiate(), teleoperator=person)
    assert (rehearsal.round_0_driver, rig.round_0_driver) == (Driver.POLICY, Driver.TELEOPERATOR)


@pytest.mark.timeout(120.0)
def test_a_world_that_a_person_drives_runs_no_faster_than_the_wall_clock(tmp_path):
    commands = (keys.ROBOT_COMMAND, keys.TARGET_GRIP)
    person = Teleoperator(RoundZeroPolicy('test', commands), 'test')
    rig = LiftCubeRig(MODEL, lift_cube_loaders.instantiate(), teleoperator=person)

    record = _collect(tmp_path, rig, lambda embodiment: RoundZeroPolicy('test', commands), Driver.TELEOPERATOR, 2.0)

    joints = record[f'{keys.ROBOT_STATE}{keys.JOINTS_SUFFIX}']
    world, wall = (joints.timestamps(timeline) for timeline in (HARNESS_WORLD, HARNESS_WALL))
    assert world[-1] - world[0] >= 1_900_000_000
    # The harness reads the wall clock of a step after the world gets to the step. On a loaded host the read of the
    # first step can come late by up to this margin.
    assert wall[-1] - wall[0] >= world[-1] - world[0] - 100_000_000


@pytest.mark.timeout(180.0)
def test_round_0_of_the_headset_config_records_a_takeover_and_a_hand_back_of_a_person_at_the_teleop_service(
    tmp_path, socket_path
):
    labels = (f'{keys.ROBOT_COMMAND}{keys.POSE_SUFFIX}', keys.TARGET_GRIP)
    no_model = ModelCommands(labels=labels, convert=('true',), train=('true',), serve=('true',), license='test')
    output = tmp_path / 'rounds'
    config = dagger.mujoco_lift_cube_headset.override(
        model=no_model,
        rounds=1,
        episodes=1,
        output_dir=str(output),
        round_0_license='test',
        training_licenses=['test'],
        **{
            # With no camera the rig needs no renderer, as in the other tests of the rig.
            'rig.cameras': {},
            'rig.teleoperator.console.address.query.cameras': [],
            'rig.teleoperator.console.address.uds': str(socket_path),
            'rig.teleoperator.license': 'test',
            'tasks.timeout_sec': 8.0,
        },
    )

    with (
        TeleopService(ServedUnixSocket(socket_path), ready_limit=30.0, silence_limit=60.0, hold_sec=0.2) as service,
        Headset(service, hand_back_sec=0.5) as headset,
    ):
        config.instantiate()

    assert (headset.takeovers, headset.hand_backs) == (1, 1)
    [record] = LocalDataset(output / 'round_0' / 'records')
    assert list(record[RECORDED_CONTROL_SOURCE].values()) == [Driver.POLICY, Driver.TELEOPERATOR, Driver.POLICY]
    assert len(LocalDataset(output / 'round_0' / 'training_data')) == 1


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
