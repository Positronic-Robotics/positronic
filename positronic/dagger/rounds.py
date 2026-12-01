"""The round driver: a command that runs DAgger rounds, and the driver of round 0, ``RoundZeroPolicy``::

    run(
        rig=rig,
        tasks=tasks,
        model=model,
        rounds=3,
        episodes=20,
        output_dir='~/dagger/1',
        round_0_license='internal',
        training_licenses=['internal', 'apache-2.0'],
    )

Each round ``k`` writes to the folder ``output_dir/round_k``: ``records``, ``training_data``, ``converted`` and
``checkpoint``. The ``trainer`` of ``run`` runs the convert and the train steps of each round: ``LocalTrainer`` on the
host of the round driver, or ``PresignedTrainer`` (``positronic.dagger.presigned``) on a GPU job of another host.
"""

import logging
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Protocol

import configuronic as cfn
import numpy as np
from positronic_wire.wire import SESSION_PATH, HostPortAddress

import pimm
from positronic import keys, wire
from positronic.cli.eval.run import TaskDriver
from positronic.dagger.keys import NO_LICENSE
from positronic.dagger.license import LicenseRule
from positronic.dagger.reader import DaggerDataset
from positronic.dagger.takeover import Driver, StepLimit, Takeover
from positronic.dagger.training_data import write_training_data
from positronic.dataset.dataset import DatasetWriter
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.drivers.roboarm.command import JointPosition
from positronic.eval import Embodiment, Task
from positronic.eval import keys as eval_keys
from positronic.policy.base import Commands, Obs, Policy, PolicyRun, Runtime, Step
from positronic.policy.harness import Harness
from positronic.policy.keys import LICENSE, TYPE
from positronic.policy.remote import RemotePolicy
from positronic.simulator.env_server.launcher import serve_subprocess

# The time between two steps of ``RoundZeroPolicy``.
PERIOD_NS = 20_000_000
# The folders of a DAgger round. The converter and the trainer get them by these names.
RECORDS = 'records'
TRAINING_DATA = 'training_data'
CONVERTED = 'converted'
CHECKPOINT = 'checkpoint'
ROUND_FOLDERS = (RECORDS, TRAINING_DATA, CONVERTED, CHECKPOINT)


def _hold(commands: Collection[str], obs: Obs) -> Commands:
    """The commands on the channels ``commands`` that keep each arm at the joints and the grip that ``obs`` gives."""
    held: Commands = {}
    for channel in commands:
        base, _, name = channel.partition('.')
        arm = name or None
        if base == keys.ROBOT_COMMAND:
            joints = obs[f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.JOINTS_SUFFIX}']
            held[channel] = JointPosition(positions=np.asarray(joints))
        elif base == keys.TARGET_GRIP:
            held[channel] = float(obs[keys.arm_channel(keys.GRIP, arm)])
        else:
            raise ValueError(
                f'The round 0 policy commands only {keys.ROBOT_COMMAND} and {keys.TARGET_GRIP}, not {channel}'
            )
    return held


class RoundZeroPolicy(Policy):
    """The driver of DAgger round 0. At each step it commands the joints and the grip of the first observation, on
    the command channels ``commands`` of the rig."""

    WIRE_NAME = 'dagger_round_0'

    def __init__(self, license: str, commands: Collection[str]):
        self._license = license
        self._commands = tuple(commands)

    def meta(self) -> dict[str, Any]:
        return {TYPE: self.WIRE_NAME, LICENSE: self._license}

    def run(self, runtime: Runtime) -> PolicyRun:
        obs = yield
        commands = _hold(self._commands, obs)
        while True:
            yield Step(dict(commands), runtime.time_ns + PERIOD_NS)


@dataclass(frozen=True)
class Station:
    """The rig in the world of one Collect step: the embodiment, the teleoperator, the signal that ends an episode, the
    privileged signals that the record keeps, and the control systems beside the embodiment, which run in the process
    of the world."""

    world: pimm.World
    embodiment: Embodiment
    teleoperator: Policy
    done: pimm.ControlSystemEmitter
    privileged: Mapping[str, pimm.ControlSystemEmitter] = field(default_factory=dict)
    control_systems: Sequence[pimm.ControlSystem] = ()


class Rig(ABC):
    """The rig of the Collect step and its teleoperator. In simulation, a simulator and a scripted expert, or a person
    at a teleop device. On a rig with no platform, the drivers and a teleop device."""

    @property
    def step_limits(self) -> Mapping[str | None, StepLimit]:
        """The step limit of each arm, by the arm name of its channels. After a switch, the rig keeps the commands that
        it got last while the commands of the new driver are over the step limit of an arm. None by default."""
        return {}

    @property
    def round_0_driver(self) -> Driver:
        """The driver of the first step of round 0, where the policy only holds the arms: the teleoperator by default,
        so that a scripted expert drives from the start."""
        return Driver.TELEOPERATOR

    @abstractmethod
    def station(self) -> AbstractContextManager[Station]:
        """Make the station of one Collect step, in a new world, for the context. The station connects in its world
        each part that ``wire_embodiment`` does not."""


class MakeTeleoperator(Protocol):
    """Makes the scripted expert of a simulated rig, which reads the ground truth of the sim through ``truth``."""

    def __call__(self, truth: pimm.SignalReceiver[Mapping[str, Any]]) -> Policy: ...


def collect(station: Station, tasks: Sequence[Task], policy: Policy, writer: DatasetWriter) -> None:
    """Run each of ``tasks`` as an episode of ``policy`` on the harness of ``station``, one after another, and record
    each with ``writer``. A simulated embodiment runs in the process of the world, and the drivers of a real
    embodiment each in a process of its own, as in ``run_world``."""
    # TODO: Run the Collect step with ``run_world``. It cannot pair the receiver of the ground truth that a scripted
    # expert reads, or run the control systems of the station in its process.
    ended = False

    def plan() -> Iterator[Task]:
        # ``TaskDriver`` asks for the next task only after the episode before ends, and returns early when the world
        # stops. So the plan ends only after the last episode.
        nonlocal ended
        yield from tasks
        ended = True

    task_driver = TaskDriver(plan, policy, writer)
    harness = Harness(station.embodiment)
    world = station.world
    wire.wire_embodiment(world, harness, station.embodiment, privileged=dict(station.privileged), done=station.done)
    world.connect(task_driver.instruction, harness.instruction)
    world.connect(task_driver.perform_task, harness.perform_task)
    producers = station.embodiment.control_systems
    if station.embodiment.simulated:
        world.run([task_driver, harness, *producers, *station.control_systems])
    else:
        world.run([task_driver, harness, *station.control_systems], [*producers])
    if not ended:
        raise RuntimeError('The world of the rig stopped before the last episode ended')


@dataclass(frozen=True)
class ModelCommands:
    """The model that the DAgger rounds train: the labels that it learns, and the commands of its converter, its
    trainer and its policy server. Each command is a list of arguments, which ``str.format`` fills. The converter and
    the trainer get the ``ROUND_FOLDERS`` of the round. The server gets the ``checkpoint`` of the round before, the
    ``host`` and the ``port`` that it binds, and ``license``, the license of each checkpoint. The server runs on the
    machine of the round driver, which connects to it at ``host``."""

    labels: tuple[str, ...]
    convert: tuple[str, ...]
    train: tuple[str, ...]
    serve: tuple[str, ...]
    license: str
    # The wire of the policy server, as ``RemotePolicy`` names it.
    wire: str = 'websocket'
    host: str = 'localhost'

    def __post_init__(self):
        if not self.labels:
            raise ValueError('The model learns at least one label')
        folders = round_folders(Path('output'), 0)
        server = _server_values(folders[CHECKPOINT], self.host, 0, self.license)
        for name, command, values in (
            ('convert', self.convert, folders),
            ('train', self.train, folders),
            ('serve', self.serve, server),
        ):
            try:
                _arguments(command, values)
            except (KeyError, AttributeError, IndexError, ValueError) as error:
                raise ValueError(f'The {name} command gets only {", ".join(values)}, but: {error!r}') from error


def round_folders(output: Path, index: int) -> dict[str, Path]:
    """The folders of DAgger round ``index``, by the names that the commands of the model give them."""
    return {name: output / f'round_{index}' / name for name in ROUND_FOLDERS}


def _server_values(checkpoint: Path, host: str, port: int, license: str) -> dict[str, Any]:
    return {CHECKPOINT: checkpoint, 'host': host, 'port': port, 'license': license}


def _arguments(command: Sequence[str], values: Mapping[str, Any]) -> list[str]:
    return [argument.format(**values) for argument in command]


def _run(command: Sequence[str], values: Mapping[str, Any]) -> None:
    arguments = _arguments(command, values)
    logging.info('Running %s', ' '.join(arguments))
    subprocess.run(arguments, check=True)


class Trainer(ABC):
    """The host of the convert and the train steps of each round."""

    @abstractmethod
    def train(self, index: int, commands: Sequence[Sequence[str]], folders: Mapping[str, Path]) -> None:
        """Run ``commands``, the convert and the train command of the model, in turn for DAgger round ``index`` in the
        ``ROUND_FOLDERS`` ``folders``. Return when the checkpoint is in ``folders[CHECKPOINT]``."""


class LocalTrainer(Trainer):
    """Runs the commands on the host of the round driver."""

    def train(self, index: int, commands: Sequence[Sequence[str]], folders: Mapping[str, Path]) -> None:
        for command in commands:
            _run(command, folders)


@contextmanager
def _served(model: ModelCommands, checkpoint: Path) -> Iterator[RemotePolicy]:
    """The policy server of ``model`` for ``checkpoint``, for the context, and a remote policy that it serves."""

    def spawn(host: str, port: int) -> subprocess.Popen:
        arguments = _arguments(model.serve, _server_values(checkpoint, host, port, model.license))
        logging.info('Starting %s', ' '.join(arguments))
        return subprocess.Popen(arguments)

    with serve_subprocess(spawn, model.host) as (host, port):
        policy = RemotePolicy(model.wire, HostPortAddress(host, port, SESSION_PATH, ''))
        policy.wait_for_server()
        yield policy


def _policy(
    index: int, embodiment: Embodiment, round_0_license: str, model: ModelCommands, output: Path
) -> AbstractContextManager[Policy]:
    """The policy of DAgger round ``index`` for the context: ``RoundZeroPolicy`` on the command channels of
    ``embodiment`` in round 0, and in a later round the policy server of ``model`` for the checkpoint of the round
    before."""
    if index == 0:
        return nullcontext(RoundZeroPolicy(round_0_license, embodiment.commands))
    return _served(model, round_folders(output, index - 1)[CHECKPOINT])


def _check_license(rule: LicenseRule, source: str, license: str) -> None:
    """Raise when ``rule`` does not allow ``license``, the license of ``source``."""
    if license == NO_LICENSE:
        raise ValueError(
            f'{source.capitalize()} states no license, so the license rule drops each record in which it drives. Give '
            f'{source} a license'
        )
    if not rule.allows(license):
        raise ValueError(
            f'The licenses that allow training do not have {license!r}, the license of {source}. The license rule '
            f'drops each record in which {source} drives, so the round gives no training data. Add it to '
            'training_licenses'
        )


def _round(
    index: int,
    rig: Rig,
    tasks: Sequence[Task],
    model: ModelCommands,
    trainer: Trainer,
    output: Path,
    round_0_license: str,
    license_rule: LicenseRule,
    data: Sequence[DaggerDataset],
) -> list[DaggerDataset]:
    """DAgger round ``index`` in ``output``: the Collect step of ``tasks`` on ``rig``, where the teleoperator of the rig
    can take over from the policy of the round, the training data of ``data`` and of this round, and the convert and
    the train steps of ``model`` on ``trainer``. The value is ``data`` with the data of this round."""
    folders = round_folders(output, index)
    with rig.station() as station, _policy(index, station.embodiment, round_0_license, model, output) as policy:
        teleoperator = station.teleoperator
        _check_license(license_rule, 'the teleoperator', teleoperator.meta().get(LICENSE, NO_LICENSE))
        serializers = {name: command.serializer for name, command in station.embodiment.commands.items()}
        first_driver = rig.round_0_driver if index == 0 else Driver.POLICY
        takeover = Takeover(policy, teleoperator, serializers, rig.step_limits, driver=first_driver)
        collect(station, tasks, takeover, LocalDatasetWriter(folders[RECORDS]))
    records = LocalDataset(folders[RECORDS])
    this_round = DaggerDataset(records, station.embodiment.observations.keys(), model.labels, license_rule)
    data = [*data, this_round]
    write_training_data(data, folders[TRAINING_DATA])
    logging.info(
        'Round %d: %d episodes, %d did the task, the license rule drops %d; %d teleoperator runs of %d steps in '
        'all; steps with no shadow action: %s. The training data has %d episodes of rounds 0 to %d.',
        index,
        len(records),
        sum(bool(record.static.get(eval_keys.SUCCESS)) for record in records),
        this_round.dropped_records,
        len(this_round),
        sum(len(each.episode[model.labels[0]]) for each in this_round.runs),
        dict(this_round.steps_without_shadow),
        sum(len(each) for each in data),
        index,
    )
    trainer.train(index, (model.convert, model.train), folders)
    return data


@cfn.config(trainer=cfn.Config(LocalTrainer))
def run(
    rig: Rig,
    tasks: Iterable[Task],
    model: ModelCommands,
    rounds: int,
    episodes: int,
    output_dir: str,
    round_0_license: str,
    training_licenses: Collection[str],
    trainer: Trainer,
) -> None:
    """Run ``rounds`` DAgger rounds of ``episodes`` episodes each on ``rig``, with the teleoperator of ``rig`` as the
    second source. Each episode takes the next task of ``tasks``. ``round_0_license`` is the license of
    ``RoundZeroPolicy``. The training data holds the teleoperator runs of each record that the license rule keeps with
    ``training_licenses``. ``trainer`` runs the convert and the train steps of each round."""
    if rounds < 1 or episodes < 1:
        raise ValueError(f'A run has at least one round of at least one episode, not {rounds} of {episodes}')
    license_rule = LicenseRule(training_licenses)
    _check_license(license_rule, 'the round 0 policy', round_0_license)
    if rounds > 1:
        _check_license(license_rule, 'the model', model.license)
    output = Path(output_dir).expanduser()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'The DAgger rounds go to a new folder, but {output} has files')
    plan = iter(tasks)
    data: list[DaggerDataset] = []
    for index in range(rounds):
        round_tasks = list(islice(plan, episodes))
        if len(round_tasks) < episodes:
            raise ValueError(f'Round {index} has {episodes} episodes, but the tasks gave only {len(round_tasks)}')
        data = _round(index, rig, round_tasks, model, trainer, output, round_0_license, license_rule, data)
    logging.info(
        'The checkpoint of the last round, the result of the run, is in %s',
        round_folders(output, rounds - 1)[CHECKPOINT],
    )
