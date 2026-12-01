import threading
from collections.abc import Callable, Iterator
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from positronic_model_server.websocket_wire import ServedUnixSocket
from positronic_wire.wire import SESSION_PATH, UnixSocketAddress

import pimm
import positronic.cfg.embodiment
from positronic import keys
from positronic.cfg import dagger
from positronic.dagger.hardware import HardwareRig
from positronic.dagger.keys import NO_LICENSE
from positronic.dagger.presigned import PresignedTrainer, write_rig_urls
from positronic.dagger.rounds import ModelCommands, RoundZeroPolicy, collect_round_0, run
from positronic.dagger.teleoperator import Teleoperator
from positronic.dagger.tests import rigs
from positronic.dagger.tests.headset import Headset
from positronic.dataset.local_dataset import LocalDataset
from positronic.drivers.roboarm.yam.driver import CLOSED_GRIP
from positronic.eval import Embodiment, Task
from positronic.eval import keys as eval_keys
from positronic.policy import keys as policy_keys
from positronic.policy.base import Policy, PolicyRun, Runtime
from positronic.policy.dagger import PolicyRole
from positronic.policy.remote import RemotePolicy
from positronic.teleop.protocol import session_query
from positronic.teleop.service import TeleopService

_ARMS: dict[str | None, list[float]] = {keys.LEFT_ARM: [0.3, 0.3, 0.4], keys.RIGHT_ARM: [0.3, -0.3, 0.4]}
_LABELS = (
    *(f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.POSE_SUFFIX}' for arm in _ARMS),
    *(keys.arm_channel(keys.TARGET_GRIP, arm) for arm in _ARMS),
)
_NO_MODEL = ModelCommands(labels=_LABELS, convert=('true',), train=('true',), serve=('true',), license='test')


def _embodiment() -> Embodiment:
    return rigs.fake_embodiment(_ARMS, simulated=False)


class _RigOperator(pimm.ControlSystem):
    """A rig operator who says at once that each scene is ready, and ends the episode once ``ends`` holds."""

    def __init__(self, ends: Callable[[], bool] = lambda: False):
        self._ends = ends
        self.scene = pimm.calls.ControlSystemHandler[Any, None](self)
        self.done = pimm.ControlSystemEmitter[dict[str, Any]](self)

    def run(self, should_stop, clock):
        ended = False
        while not should_stop.value:
            for call in self.scene.incoming():
                call.set_result(None)
            if not ended and self._ends():
                self.done.emit({eval_keys.SUCCESS: True})
                ended = True
            yield pimm.Sleep(0.01)


class _WatchedConsole(Policy):
    """``console``, which sets ``drives`` once it sends commands. ``Dagger`` gives it the rig at that step, and the
    record names the manager in ``dagger.active_policy``."""

    def __init__(self, console: Policy, drives: threading.Event):
        self._console = console
        self._drives = drives

    def meta(self) -> dict[str, Any]:
        return self._console.meta()

    def run(self, runtime: Runtime) -> PolicyRun:
        with closing(runtime.start(self._console)) as console:
            obs = yield
            while True:
                try:
                    step = console.send(obs)
                except StopIteration as end:
                    return end.value
                if step is not None and step.commands:
                    self._drives.set()
                obs = yield step


@pytest.fixture
def teleop(socket_path: Path) -> Iterator[tuple[TeleopService, RemotePolicy]]:
    with TeleopService(ServedUnixSocket(socket_path), ready_limit=30.0, silence_limit=60.0, hold_sec=0.2) as service:
        query = session_query(takeover=True, arms='BIMANUAL', operator_position='BACK')
        console = RemotePolicy(
            'websocket_unix', UnixSocketAddress(socket_path, SESSION_PATH, query), infer_timeout=10.0
        )
        yield service, console


@pytest.mark.timeout(120.0)
def test_round_0_on_a_hardware_rig_records_a_takeover_through_the_teleop_service_as_one_training_episode(
    tmp_path, teleop
):
    service, console = teleop
    drives = threading.Event()
    headset = Headset(service)
    # The headset counts the takeover only while the trial runs.
    rig_operator = partial(_RigOperator, lambda: headset.takeovers == 1 and drives.is_set())
    rig = HardwareRig(_embodiment, rig_operator, Teleoperator(_WatchedConsole(console, drives), 'test'), {})
    # The rig operator ends the episode. The time limit ends it only when no takeover comes.
    task = Task('lift the cube', 60.0, prepare_args={eval_keys.SCENE: 'Put the cube on the table.'})
    output = tmp_path / 'rounds'

    with headset:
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
    owners = list(record[policy_keys.DAGGER_ACTIVE_POLICY].values())
    assert owners == [PolicyRole.BASE, PolicyRole.MANAGER]
    manager = f'{policy_keys.POLICY_META}.{PolicyRole.MANAGER}'
    assert record.static[f'{manager}.{policy_keys.LICENSE}'] == 'test'
    assert record.static[f'{manager}.{policy_keys.SERVER}.{policy_keys.TYPE}'] == 'teleop'
    [episode] = LocalDataset(output / 'round_0' / 'training_data')
    # The clutch drives the right arm, and the left arm holds, so each arm has a label at each step of the takeover
    assert {len(episode[label]) for label in _LABELS} == {len(episode[_LABELS[0]])}


# The time after the e-stop in which a command that the harness sent before it read the e-stop can still come
_IN_FLIGHT_SEC = 0.5


@pytest.mark.timeout(120.0)
def test_after_an_e_stop_in_a_takeover_no_command_reaches_the_arms_also_not_from_the_hold_of_the_teleop_client(
    tmp_path, teleop
):
    service, console = teleop
    e_stop = tmp_path / 'e_stop'

    def embodiment() -> Embodiment:
        return rigs.fake_embodiment(_ARMS, simulated=False, e_stops={keys.LEFT_ARM: e_stop})

    rig = HardwareRig(embodiment, _RigOperator, Teleoperator(console, 'test'), {})
    # The second episode keeps the arms in the world after the e-stop of the first one
    task = Task('lift the cube', 30.0, prepare_args={eval_keys.SCENE: 'Put the cube on the table.'})
    output = tmp_path / 'rounds'

    with Headset(service):
        run.override(
            rig=rig,
            tasks=[task, task],
            model=_NO_MODEL,
            rounds=1,
            episodes=2,
            output_dir=str(output),
            round_0_license='test',
            training_licenses=['test'],
        ).instantiate()

    assert e_stop.exists(), 'the arm got too few commands for its e-stop'
    late = [float(line) for line in e_stop.read_text().split()]
    assert all(seconds < _IN_FLIGHT_SEC for seconds in late), late
    records = LocalDataset(output / 'round_0' / 'records')
    assert [record.static[eval_keys.ENDED_BY] for record in records] == [eval_keys.EndedBy.OPERATOR] * 2


@pytest.mark.timeout(60.0)
def test_the_collect_step_of_round_0_with_no_takeover_records_each_episode_with_no_command_and_has_no_train_step(
    tmp_path,
):
    rig = HardwareRig(_embodiment, _RigOperator, Teleoperator(RoundZeroPolicy('test'), 'test'), {})
    task = Task('hold the arms still', 0.5, prepare_args={eval_keys.SCENE: 'Clear the table.'})
    output = tmp_path / 'check'

    collect_round_0(rig, [task, task], str(output), 'test')

    records = LocalDataset(output / 'round_0' / 'records')
    assert len(records) == 2
    commands = tuple(_embodiment().commands)
    assert [name for record in records for name in record.signals if name.startswith(commands)] == []
    assert [path.name for path in output.iterdir()] == ['round_0']
    assert [path.name for path in (output / 'round_0').iterdir()] == ['records']


def test_the_yambox_check_closes_each_gripper_in_two_episodes_longer_than_the_idle_park_and_states_no_license():
    config = dagger.yambox_check
    assert config.kwargs['round_0_license'] == NO_LICENSE
    rig = config.kwargs['rig'].override(**{'embodiment.cameras': {}}).instantiate()
    with rig.station() as station:
        assert station.teleoperator.meta()[policy_keys.LICENSE] == NO_LICENSE
    tasks = config.kwargs['tasks'].instantiate()
    park_after_idle_s = positronic.cfg.embodiment.yam_bimanual.kwargs['park_after_idle_s']
    assert len(tasks) == 2
    for task in tasks:
        assert task.timeout_sec > park_after_idle_s
        assert {task.prepare_args[keys.arm_channel(eval_keys.GRIPPER, arm)] for arm in keys.BIMANUAL_ARMS} == {
            CLOSED_GRIP
        }


def test_a_hardware_rig_refuses_a_simulated_embodiment():
    def simulated() -> Embodiment:
        return Embodiment('sim', {}, {}, {}, {}, None, simulated=True)

    rig = HardwareRig(simulated, _RigOperator, Teleoperator(RoundZeroPolicy('test'), 'test'), {})
    with pytest.raises(ValueError, match='the embodiment is simulated'), rig.station():
        pass


def test_the_yambox_config_builds_a_hardware_rig_of_two_arms_and_the_bottles_task_of_the_rig_operator():
    rig = dagger.yambox_rig.override(**{'teleoperator.license': 'internal', 'embodiment.cameras': {}}).instantiate()
    assert isinstance(rig, HardwareRig)
    with rig.station() as station:
        commands = station.embodiment.commands
    assert sorted(commands) == sorted(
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
