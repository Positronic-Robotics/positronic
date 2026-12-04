import json
import logging
import socket
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pimm
from positronic import geom, keys
from positronic.dagger import DAGGER_ROUND, RECORD_UID
from positronic.dagger.license import NO_LICENSE
from positronic.dagger.rounds import (
    LocalTrainer,
    ModelCommands,
    Rig,
    RoundZeroPolicy,
    Station,
    Trainer,
    round_folders,
    run,
)
from positronic.dagger.tests import rigs, stub_model
from positronic.dagger.tests.records import owners
from positronic.dataset.episode import META_UID
from positronic.dataset.local_dataset import LocalDataset
from positronic.drivers.roboarm.command import CartesianPosition
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, ee_frames_entry
from positronic.eval import InferenceCharge, Task
from positronic.policy import keys as policy_keys
from positronic.policy.base import Obs, Policy, PolicyRun, Runtime, Step
from positronic.policy.dagger import BASE, MANAGER
from positronic.policy.executor import Executor

_LABELS = (keys.TARGET_EE_POSE, keys.TARGET_GRIP)
_STUB = (sys.executable, '-m', 'positronic.dagger.tests.stub_model')
_STUB_MODEL = ModelCommands(
    labels=_LABELS,
    convert=(*_STUB, 'convert', '--training_data={training_data}', '--output_dir={converted}'),
    train=(*_STUB, 'train', '--input_path={converted}', '--output_dir={checkpoint}'),
    serve=(
        *(*_STUB, 'serve', '--model.checkpoint={checkpoint}', '--model.license={license}'),
        *('--websocket.served_address.host={host}', '--websocket.served_address.port={port}'),
    ),
    license='test',
)
_NO_MODEL = ModelCommands(labels=_LABELS, convert=('true',), train=('true',), serve=('true',), license='test')
_LOCAL_TRAINER = LocalTrainer()
_ROUND_0 = RoundZeroPolicy('test')


def test_the_round_0_policy_sends_no_command_and_steps_at_its_period():
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    policy_run = runtime.start(RoundZeroPolicy('test', period_ns=5_000_000))
    obs = {keys.JOINTS: np.array([0.1, 0.2]), keys.GRIP: 0.3}
    for _ in range(3):
        assert policy_run.send(obs) == Step({}, 5_000_000)


def test_a_model_command_that_does_not_fill_fails_when_the_config_is_made():
    with pytest.raises(
        ValueError, match=r"The serve command gets only checkpoint, host, port, license, but: KeyError\('checkpoints'\)"
    ):
        ModelCommands(labels=_LABELS, convert=(), train=(), serve=('--model={checkpoints}',), license='test')
    with pytest.raises(ValueError, match=r'The train command .* KeyError\(\'port\'\)'):
        ModelCommands(labels=_LABELS, convert=(), train=('--port={port}',), serve=(), license='test')
    with pytest.raises(ValueError, match=r"The train command .* AttributeError.*'parnt'"):
        ModelCommands(labels=_LABELS, convert=(), train=('--output_dir={checkpoint.parnt}',), serve=(), license='test')


def _holds(obs: Obs) -> dict[str, Any]:
    """The commands of the measured pose and grip of the one arm of ``rigs.fake_embodiment``."""
    pose = geom.Transform3D.from_vector(np.asarray(obs[keys.EE_POSE]), geom.Rotation.Representation.QUAT)
    return {keys.ROBOT_COMMAND: CartesianPosition(pose), keys.TARGET_GRIP: float(obs[keys.GRIP])}


class _Holds(Policy):
    """A teleoperator of the one arm of ``rigs.fake_embodiment``, which states the license ``license``. It commands
    the measured pose and grip at each step. At the start of each episode it calls ``each_episode`` with the runtime
    of the episode."""

    def __init__(self, each_episode: Callable[[Runtime], None] = lambda runtime: None, license: str = 'test'):
        self._each_episode = each_episode
        self._license = license

    def meta(self) -> dict[str, Any]:
        frames: dict[str, EEFrame] = dict.fromkeys((keys.EE_POSE, keys.TARGET_EE_POSE), EEFrame(site=GRIPPER_SITE))
        return {policy_keys.TYPE: 'holds', policy_keys.LICENSE: self._license, **ee_frames_entry(frames)}

    def run(self, runtime: Runtime) -> PolicyRun:
        obs = yield
        self._each_episode(runtime)
        while True:
            obs = yield Step(_holds(obs), runtime.time_ns + 20_000_000)


class _TakesOver(_Holds):
    """As ``_Holds``, but it sends commands only at each of its steps ``k`` where ``drives(k)`` is true."""

    def __init__(self, drives: Callable[[int], bool]):
        super().__init__()
        self._drives = drives

    def run(self, runtime: Runtime) -> PolicyRun:
        obs = yield
        step = 0
        while True:
            commands = _holds(obs) if self._drives(step) else {}
            obs = yield Step(commands, runtime.time_ns + 20_000_000)
            step += 1


class _Rig(Rig):
    """A simulated rig of one ``FakeArm``, whose teleoperator is ``teleoperator``, and whose station runs
    ``control_systems`` beside the harness. No signal ends an episode before its time limit."""

    def __init__(self, teleoperator: Policy, control_systems: Sequence[pimm.ControlSystem] = ()):
        self._teleoperator = teleoperator
        self._control_systems = control_systems

    def station(self) -> Station:
        embodiment = rigs.fake_embodiment({None: [0.4, 0.0, 0.3]}, simulated=True)
        return Station(embodiment, self._teleoperator, control_systems=self._control_systems)


def _run(
    tmp_path: Path,
    rig: Rig,
    *,
    tasks: int = 2,
    rounds: int = 2,
    episodes: int = 1,
    model: ModelCommands = _NO_MODEL,
    round_0: RoundZeroPolicy = _ROUND_0,
    training_licenses=('test',),
    trainer: Trainer = _LOCAL_TRAINER,
) -> Path:
    output = tmp_path / 'rounds'
    run.override(
        rig=rig,
        tasks=[Task('lift the cube', 0.2)] * tasks,
        model=model,
        rounds=rounds,
        episodes=episodes,
        output_dir=str(output),
        round_0=round_0,
        training_licenses=training_licenses,
        trainer=trainer,
    ).instantiate()
    return output


def test_a_run_refuses_a_folder_that_has_files(tmp_path):
    (tmp_path / 'rounds').mkdir()
    (tmp_path / 'rounds' / 'notes.txt').touch()

    with pytest.raises(ValueError, match='has files'):
        _run(tmp_path, _Rig(_Holds()))
    assert not (tmp_path / 'rounds' / 'round_0').exists()


@pytest.mark.parametrize(
    ('teleoperator', 'change', 'error'),
    [
        (_Holds(), {'training_licenses': ('test', NO_LICENSE)}, 'missing license'),
        (_Holds(), {'training_licenses': ()}, 'No license allows training'),
        (_Holds(), {'round_0': RoundZeroPolicy('gpl-3.0')}, "not have 'gpl-3.0', the license of the round 0 policy"),
        (_Holds(), {'round_0': RoundZeroPolicy(NO_LICENSE)}, 'The round 0 policy states no license'),
        (_Holds(license='gpl-3.0'), {}, "not have 'gpl-3.0', the license of the teleoperator"),
        (_Holds(license=NO_LICENSE), {}, 'The teleoperator states no license'),
        (_Holds(), {'model': replace(_NO_MODEL, license='gpl-3.0')}, "not have 'gpl-3.0', the license of the model"),
    ],
)
def test_a_run_refuses_licenses_that_allow_no_training_data_before_the_first_episode(
    tmp_path, teleoperator, change, error
):
    with pytest.raises(ValueError, match=error):
        _run(tmp_path, _Rig(teleoperator), **change)
    assert not (tmp_path / 'rounds' / 'round_0' / 'records').exists()


def test_the_training_data_leaves_out_each_record_that_the_license_rule_drops_and_the_run_logs_it(tmp_path, caplog):
    licenses = iter(['test', 'gpl-3.0'])

    def each_episode(runtime: Runtime) -> None:
        runtime.set_metadata(policy_keys.LICENSE, next(licenses))

    with caplog.at_level(logging.INFO):
        output = _run(tmp_path, _Rig(_Holds(each_episode)), rounds=1, episodes=2)

    kept, dropped = LocalDataset(output / 'round_0' / 'records')
    training = LocalDataset(output / 'round_0' / 'training_data')
    assert [episode[RECORD_UID] for episode in training] == [kept.meta[META_UID]]
    messages = [record.message for record in caplog.records]
    refused = {MANAGER: 'gpl-3.0'}
    assert [message for message in messages if 'The license rule drops the record' in message] == [
        f'The license rule drops the record {dropped.meta[META_UID]}: {refused}'
    ]
    assert 'Round 0: 2 episodes, 0 did the task, the license rule drops 1; 1 teleoperator runs' in ' '.join(messages)


def test_too_few_tasks_stop_the_run_before_the_collect_step_of_that_round(tmp_path):
    episodes = []

    with pytest.raises(ValueError, match='Round 1 has 1 episodes, but the tasks gave only 0'):
        _run(tmp_path, _Rig(_Holds(episodes.append)), tasks=1)
    assert len(episodes) == 1
    assert not (tmp_path / 'rounds' / 'round_1').exists()


class _Trainer(Trainer):
    """A trainer that keeps the round, the commands and the folders of each train step, and trains nothing."""

    def __init__(self):
        self.steps = []

    def train(self, index, commands, folders):
        self.steps.append((index, tuple(map(tuple, commands)), dict(folders)))


def test_the_trainer_of_the_run_gets_the_convert_and_the_train_commands_of_the_model_and_the_folders_of_the_round(
    tmp_path,
):
    trainer = _Trainer()

    output = _run(tmp_path, _Rig(_Holds()), rounds=1, trainer=trainer)

    assert trainer.steps == [(0, (_NO_MODEL.convert, _NO_MODEL.train), round_folders(output, 0))]


def test_an_episode_error_ends_the_run(tmp_path):
    def each_episode(runtime: Runtime) -> None:
        raise RuntimeError('the rig stopped')

    with pytest.raises(RuntimeError, match='the rig stopped'):
        _run(tmp_path, _Rig(_Holds(each_episode)))
    assert not (tmp_path / 'rounds' / 'round_0' / 'training_data').exists()


class _Returns(pimm.ControlSystem):
    """A control system of the station that returns at its first step, as the console of a rig operator who quits."""

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Command]:
        yield from ()


def test_a_world_that_stops_before_the_last_episode_ends_ends_the_run(tmp_path):
    with pytest.raises(RuntimeError, match='stopped before the last episode ended'):
        _run(tmp_path, _Rig(_Holds(), control_systems=[_Returns()]))
    assert not (tmp_path / 'rounds' / 'round_0' / 'training_data').exists()


def _accepts(port: int) -> bool:
    try:
        socket.create_connection(('localhost', port), timeout=1.0).close()
    except OSError:
        return False
    return True


# Write to the file ``argv[2]`` whether the port in the file ``argv[1]`` accepts, when that file exists, then run the
# command of the rest of the arguments.
_PROBE_THEN_RUN = """
import os, socket, sys
from pathlib import Path
port_file, probes, *command = sys.argv[1:]
if Path(port_file).exists():
    try:
        socket.create_connection(('localhost', int(Path(port_file).read_text())), timeout=1.0).close()
        state = 'up'
    except OSError:
        state = 'down'
    with open(probes, 'a') as file:
        file.write(state + chr(10))
os.execvp(command[0], command)
"""


@pytest.mark.timeout(300.0)
def test_the_policy_server_runs_for_the_collect_step_of_round_1_and_stops_before_its_convert_step(tmp_path):
    port_file, probes = tmp_path / 'port', tmp_path / 'probes'
    serve = ('sh', '-c', f'echo {{port}} > {port_file}; exec "$@"', 'sh', *_STUB_MODEL.serve)
    convert = (sys.executable, '-c', _PROBE_THEN_RUN, str(port_file), str(probes), *_STUB_MODEL.convert)
    model = replace(_STUB_MODEL, convert=convert, serve=serve)
    up_in_collect = []

    def each_episode(runtime: Runtime) -> None:
        if port_file.exists():
            up_in_collect.append(_accepts(int(port_file.read_text())))

    _run(tmp_path, _Rig(_Holds(each_episode)), model=model)

    assert up_in_collect == [True]
    assert probes.read_text().split() == ['down']


class _Counter(pimm.ControlSystem):
    """Emits 0, 1, 2 and on, one number at each of its steps."""

    def __init__(self):
        self.count = pimm.ControlSystemEmitter[int](self)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Command]:
        count = 0
        while not should_stop.value:
            self.count.emit(count)
            count += 1
            yield pimm.Sleep(0.01)


class _ReadsTruth(_Holds):
    """As ``_Holds``, and it keeps each value that it reads from ``truth``."""

    def __init__(self, truth: pimm.SignalReceiver[int]):
        super().__init__()
        self._truth = truth
        self.read: list[int] = []

    def run(self, runtime: Runtime) -> PolicyRun:
        obs = yield
        while True:
            if (message := self._truth.read()) is not None:
                self.read.append(message.data)
            obs = yield Step(_holds(obs), runtime.time_ns + 20_000_000)


class _CountingRig(Rig):
    """A simulated rig of one ``FakeArm`` and a ``_Counter``. The station connects the count to the teleoperator, a
    ``_ReadsTruth``, and the record keeps it as the privileged signal ``count``. ``teleoperators`` holds the
    teleoperator of each station."""

    def __init__(self):
        self.teleoperators: list[_ReadsTruth] = []

    def station(self) -> Station:
        counter = _Counter()
        truth = pimm.ControlSystemReceiver[int](counter)
        teleoperator = _ReadsTruth(truth)
        self.teleoperators.append(teleoperator)
        return Station(
            rigs.fake_embodiment({None: [0.4, 0.0, 0.3]}, simulated=True),
            teleoperator,
            privileged={'count': counter.count},
            control_systems=(counter,),
            connections=((counter.count, truth),),
        )


def test_the_teleoperator_reads_a_signal_that_the_station_connects_and_the_record_keeps_the_privileged_signal(tmp_path):
    rig = _CountingRig()

    output = _run(tmp_path, rig, rounds=1)

    [teleoperator] = rig.teleoperators
    assert len(teleoperator.read) > 1
    assert teleoperator.read == sorted(teleoperator.read)
    [record] = LocalDataset(output / 'round_0' / 'records')
    recorded = [int(value) for value in record['count'].values()]
    assert len(recorded) > 1
    assert recorded == sorted(recorded)


# The steps of the teleoperator in which it drives, in round 0 and in round 1. A ``RemotePolicy`` drives the other steps
# of round 1.
_ROUND_0_DRIVES = range(5, 1_000)
_ROUND_1_DRIVES = (*range(5, 15), *range(25, 35))


class _DrivesInWindows(Rig):
    """A simulated rig of one ``FakeArm``, whose teleoperator in round ``k`` is ``_TakesOver`` in the steps of
    ``windows[k]``."""

    def __init__(self, windows: Sequence[Sequence[int]]):
        self._windows = iter(windows)

    def station(self) -> Station:
        drives = frozenset(next(self._windows))
        return Station(rigs.fake_embodiment({None: [0.4, 0.0, 0.3]}, simulated=True), _TakesOver(drives.__contains__))


@pytest.fixture(scope='module')
def rounds(tmp_path_factory) -> Path:
    """Two DAgger rounds of one episode each, on a simulated ``FakeArm``, with the stub model. The teleoperator takes
    over once in round 0 and twice in round 1. The folder of the rounds."""
    output = tmp_path_factory.mktemp('dagger') / 'rounds'
    run.override(
        rig=_DrivesInWindows([_ROUND_0_DRIVES, _ROUND_1_DRIVES]),
        tasks=[Task('lift the cube', 1.0)] * 2,
        model=_STUB_MODEL,
        rounds=2,
        episodes=1,
        output_dir=str(output),
        round_0=_ROUND_0,
        training_licenses=['test'],
        trainer=_LOCAL_TRAINER,
    ).instantiate()
    return output


def _record(rounds: Path, index: int):
    [record] = LocalDataset(rounds / f'round_{index}' / 'records')
    return record


def _checkpoint(rounds: Path, index: int) -> str:
    return json.loads((rounds / f'round_{index}' / 'checkpoint' / stub_model.CHECKPOINT).read_text())['id']


@pytest.mark.timeout(300.0)
def test_in_round_0_the_teleoperator_takes_over_from_the_round_0_policy_once(rounds):
    record = _record(rounds, 0)

    base = f'{policy_keys.POLICY_META}.{BASE}'
    assert record[f'{base}.{policy_keys.TYPE}'] == RoundZeroPolicy.WIRE_NAME
    assert record[f'{base}.{policy_keys.LICENSE}'] == 'test'
    assert owners(record) == [BASE, MANAGER]


@pytest.mark.timeout(300.0)
def test_round_1_runs_the_checkpoint_that_trained_on_the_training_data_of_round_0(rounds):
    trained_on = [{'round': 0, 'record_uid': _record(rounds, 0).meta[META_UID]}]
    record = _record(rounds, 1)

    assert _checkpoint(rounds, 0) == stub_model.checkpoint_id(trained_on)
    server = f'{policy_keys.POLICY_META}.{BASE}.{policy_keys.SERVER}'
    assert record[f'{server}.{policy_keys.TYPE}'] == stub_model.WIRE_NAME
    assert record[f'{server}.{policy_keys.CHECKPOINT_ID}'] == _checkpoint(rounds, 0)


@pytest.mark.timeout(300.0)
def test_the_training_data_of_round_1_holds_the_teleoperator_runs_of_round_0_and_the_corrections_of_round_1(rounds):
    first, second = _record(rounds, 0), _record(rounds, 1)
    [round_0] = LocalDataset(rounds / 'round_0' / 'training_data')
    training = list(LocalDataset(rounds / 'round_1' / 'training_data'))

    assert owners(second).count(MANAGER) == 2
    listed = [(episode[DAGGER_ROUND], episode[RECORD_UID]) for episode in training]
    assert listed == [(0, first.meta[META_UID])] + [(1, second.meta[META_UID])] * 2
    for label in _LABELS:
        np.testing.assert_array_equal(list(training[0][label].values()), list(round_0[label].values()))
    for episode in training[1:]:
        assert len(episode[_LABELS[0]]) > 0
    converted = stub_model.episodes(rounds / 'round_1' / 'converted')
    assert [(each['round'], each['record_uid']) for each in converted] == listed
    assert _checkpoint(rounds, 1) == stub_model.checkpoint_id(converted)
