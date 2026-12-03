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
from positronic import keys
from positronic.cfg import dagger
from positronic.dagger import keys as dagger_keys
from positronic.dagger.hardware import HardwareRig
from positronic.dagger.license import RECORDED_CONTROL_SOURCE
from positronic.dagger.presigned import PresignedTrainer, write_rig_urls
from positronic.dagger.rounds import ModelCommands, RoundZeroPolicy, run
from positronic.dagger.takeover import ControlObservation, Driver
from positronic.dagger.teleoperator import Teleoperator
from positronic.dagger.tests import rigs
from positronic.dagger.tests.headset import Headset
from positronic.dataset.local_dataset import LocalDataset
from positronic.eval import Embodiment, Task
from positronic.eval import keys as eval_keys
from positronic.policy import keys as policy_keys
from positronic.policy.base import Policy, PolicyRun, Runtime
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
    """``console``, which sets ``drives`` once an observation names the teleoperator as the driver."""

    def __init__(self, console: Policy, drives: threading.Event):
        self._console = console
        self._drives = drives

    def meta(self) -> dict[str, Any]:
        return self._console.meta()

    def run(self, runtime: Runtime) -> PolicyRun:
        with closing(runtime.start(self._console)) as console:
            obs = yield
            while True:
                if ControlObservation.model_validate(obs[dagger_keys.CONTROL]).source is Driver.TELEOPERATOR:
                    self._drives.set()
                try:
                    step = console.send(obs)
                except StopIteration as end:
                    return end.value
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
    # The record has the switch when the teleoperator observes that it drives, in the step after the switch. The
    # headset counts the takeover only while the trial runs.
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
    sources = list(record[RECORDED_CONTROL_SOURCE].values())
    assert sources == [Driver.POLICY, Driver.TELEOPERATOR]
    assert record.static[f'{policy_keys.POLICY_META}.{Driver.TELEOPERATOR}.{policy_keys.LICENSE}'] == 'test'
    server_type = f'{policy_keys.POLICY_META}.{Driver.TELEOPERATOR}.{policy_keys.SERVER}.{policy_keys.TYPE}'
    assert record.static[server_type] == 'teleop'
    assert len(LocalDataset(output / 'round_0' / 'training_data')) == 1


def test_a_hardware_rig_refuses_a_simulated_embodiment():
    def simulated() -> Embodiment:
        return Embodiment('sim', {}, {}, {}, {}, None, simulated=True)

    rig = HardwareRig(simulated, _RigOperator, Teleoperator(RoundZeroPolicy('test', ()), 'test'), {})
    with pytest.raises(ValueError, match='the embodiment is simulated'), rig.station():
        pass


def test_the_yambox_config_builds_a_hardware_rig_of_two_arms_and_the_bottles_task_of_the_rig_operator():
    rig = dagger.yambox_rig.override(**{'teleoperator.license': 'internal', 'embodiment.cameras': {}}).instantiate()
    assert isinstance(rig, HardwareRig)
    assert rig.round_0_driver is Driver.POLICY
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
