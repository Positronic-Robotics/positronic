from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from positronic_model_server.websocket_wire import ServedUnixSocket
from positronic_wire.wire import SESSION_PATH, UnixSocketAddress

import pimm
from positronic import keys
from positronic.cfg import dagger
from positronic.dagger import keys as dagger_keys
from positronic.dagger.hardware import HardwareRig
from positronic.dagger.presigned import PresignedTrainer, write_rig_urls
from positronic.dagger.rounds import ModelCommands, RoundZeroPolicy, run
from positronic.dagger.takeover import Event, EventKind
from positronic.dagger.teleoperator import Teleoperator
from positronic.dagger.tests.headset import Headset
from positronic.dataset.local_dataset import LocalDataset
from positronic.dataset.serializers import Serializers
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, ee_frames_entry
from positronic.drivers.roboarm.tests.fakes import make_robot_state
from positronic.eval import Command, Embodiment, Observation, Task
from positronic.eval import keys as eval_keys
from positronic.policy import keys as policy_keys
from positronic.policy.remote import RemotePolicy
from positronic.teleop.protocol import session_query
from positronic.teleop.service import TeleopService

_ARMS = {keys.LEFT_ARM: [0.3, 0.3, 0.4], keys.RIGHT_ARM: [0.3, -0.3, 0.4]}
_LABELS = (
    *(f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.POSE_SUFFIX}' for arm in _ARMS),
    *(keys.arm_channel(keys.TARGET_GRIP, arm) for arm in _ARMS),
)
_NO_MODEL = ModelCommands(labels=_LABELS, convert=('true',), train=('true',), serve=('true',), license='test')


class _FakeArm(pimm.ControlSystem):
    """An arm that stands at ``translation``, with an open grip, and takes each command."""

    def __init__(self, translation: list[float]):
        self._translation = translation
        self.state = pimm.ControlSystemEmitter(self)
        self.grip = pimm.ControlSystemEmitter(self)
        self.commands = pimm.ControlSystemReceiver(self)
        self.target_grip = pimm.ControlSystemReceiver(self)

    def run(self, should_stop, clock):
        while not should_stop.value:
            self.state.emit(make_robot_state(self._translation, [0.0] * 6))
            self.grip.emit(0.0)
            yield pimm.Sleep(0.01)


def _embodiment() -> Embodiment:
    """Two fake arms, with the signals and the frames of ``cfg.embodiment.yam_bimanual``."""
    arms = {arm: _FakeArm(translation) for arm, translation in _ARMS.items()}
    pose_signals = [f'{keys.ROBOT_STATE}.{arm}{keys.EE_POSE_SUFFIX}' for arm in arms] + [
        f'{keys.ROBOT_COMMAND}.{arm}{keys.POSE_SUFFIX}' for arm in arms
    ]
    return Embodiment(
        descriptor='fake_bimanual',
        observations={
            **{f'{keys.ROBOT_STATE}.{a}': Observation(arm.state, Serializers.robot_state) for a, arm in arms.items()},
            **{f'{keys.GRIP}.{a}': Observation(arm.grip, None) for a, arm in arms.items()},
        },
        commands={
            **{
                f'{keys.ROBOT_COMMAND}.{a}': Command(arm.commands, Serializers.robot_command) for a, arm in arms.items()
            },
            **{f'{keys.TARGET_GRIP}.{a}': Command(arm.target_grip, None) for a, arm in arms.items()},
        },
        prepare_handlers={},
        static_meta={
            eval_keys.POSE_SIGNALS: pose_signals,
            **ee_frames_entry({signal: EEFrame(site=GRIPPER_SITE) for signal in pose_signals}),
        },
        meta_source=None,
        control_systems=tuple(arms.values()),
    )


class _RigOperator(pimm.ControlSystem):
    """A rig operator who says at once that each scene is ready, and ends no episode."""

    def __init__(self):
        self.scene = pimm.calls.ControlSystemHandler[Any, None](self)
        self.done = pimm.ControlSystemEmitter[dict[str, Any]](self)

    def run(self, should_stop, clock):
        while not should_stop.value:
            for call in self.scene.incoming():
                call.set_result(None)
            yield pimm.Sleep(0.01)


@pytest.fixture
def teleop(socket_path: Path) -> Iterator[tuple[TeleopService, Teleoperator]]:
    with TeleopService(ServedUnixSocket(socket_path), ready_limit=30.0, silence_limit=60.0, hold_sec=0.2) as service:
        query = session_query(takeover=True, arms='BIMANUAL', operator_position='BACK')
        console = RemotePolicy(
            'websocket_unix', UnixSocketAddress(socket_path, SESSION_PATH, query), infer_timeout=10.0
        )
        yield service, Teleoperator(console, 'test')


@pytest.mark.timeout(120.0)
def test_round_0_on_a_hardware_rig_records_a_takeover_through_the_teleop_service_as_one_training_episode(
    tmp_path, teleop
):
    service, teleoperator = teleop
    rig = HardwareRig(_embodiment, _RigOperator, teleoperator, {})
    task = Task('lift the cube', 4.0, prepare_args={eval_keys.SCENE: 'Put the cube on the table.'})
    output = tmp_path / 'rounds'

    with Headset(service) as headset:
        run.override(
            rig=rig,
            tasks=[task],
            model=_NO_MODEL,
            rounds=1,
            episodes=1,
            output_dir=str(output),
            round_0_license='test',
            training_licenses=['test'],
        ).instantiate()

    assert headset.takeovers == 1
    [record] = LocalDataset(output / 'round_0' / 'records')
    events = [Event.model_validate_json(value) for value in record[dagger_keys.CONTROL_EVENT].values()]
    assert [(event.kind, event.cause) for event in events] == [(EventKind.SWITCH, dagger_keys.HELPER_TAKE_OVER)]
    assert record.static[f'{policy_keys.POLICY_META}.{dagger_keys.TELEOPERATOR}.{policy_keys.LICENSE}'] == 'test'
    server_type = f'{policy_keys.POLICY_META}.{dagger_keys.TELEOPERATOR}.{policy_keys.SERVER}.{policy_keys.TYPE}'
    assert record.static[server_type] == 'teleop'
    assert len(LocalDataset(output / 'round_0' / 'training_data')) == 1


def test_a_hardware_rig_refuses_a_simulated_embodiment():
    def simulated() -> Embodiment:
        return Embodiment('sim', {}, {}, {}, {}, None, simulated=True)

    rig = HardwareRig(simulated, _RigOperator, Teleoperator(RoundZeroPolicy('test', ()), 'test'), {})
    with pytest.raises(ValueError, match='the embodiment is simulated'), rig.harness(takes_over_at_start=True):
        pass


def test_the_yambox_config_builds_a_hardware_rig_of_two_arms_and_the_bottles_task_of_the_rig_operator():
    rig = dagger.yambox_rig.override(**{'teleoperator.license': 'internal', 'embodiment.cameras': {}}).instantiate()
    assert isinstance(rig, HardwareRig)
    assert sorted(rig.commands) == sorted(
        f'{base}.{arm}' for base in (keys.ROBOT_COMMAND, keys.TARGET_GRIP) for arm in keys.BIMANUAL_ARMS
    )
    task = next(iter(dagger.bottles.instantiate()))
    assert eval_keys.SCENE in task.prepare_args
    assert {keys.arm_channel(eval_keys.ARM, arm) for arm in keys.BIMANUAL_ARMS} <= task.prepare_args.keys()


def test_the_yambox_run_trains_on_a_gpu_vm_and_runs_the_policy_server_in_the_lerobot_environment(tmp_path):
    urls = tmp_path / 'rig.json'
    write_rig_urls(urls, [])
    config = dagger.yambox_bottles.override(**{'model.license': 'internal', 'trainer.urls': str(urls)})

    model, trainer = config.kwargs['model'].instantiate(), config.kwargs['trainer'].instantiate()

    assert isinstance(trainer, PresignedTrainer)
    assert model.serve[0] == '.venv-lerobot/bin/python'
    assert model.convert[0] == model.train[0] == 'python'
