import threading
from collections.abc import Callable, Iterator
from contextlib import closing, nullcontext
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import pytest
from positronic_model_server.websocket_wire import ServedUnixSocket
from positronic_wire.wire import SESSION_PATH, UnixSocketAddress

import pimm
from positronic import keys
from positronic.cfg import dagger
from positronic.dagger.hardware import HardwareRig
from positronic.dagger.hold import SwitchHold
from positronic.dagger.rounds import Idle, ModelCommands, run
from positronic.dagger.tests import rigs
from positronic.dagger.tests.headset import Headset
from positronic.dagger.tests.records import owners
from positronic.dataset.local_dataset import LocalDataset
from positronic.drivers import keyboard
from positronic.drivers.rig_operator import RigOperatorKeys
from positronic.eval import Embodiment, Task
from positronic.eval import keys as eval_keys
from positronic.policy import keys as policy_keys
from positronic.policy.base import Policy, PolicyRun, Runtime
from positronic.policy.codecs.metadata import Metadata
from positronic.policy.dagger import BASE, MANAGER
from positronic.policy.remote import RemotePolicy
from positronic.policy.sequential import Sequential
from positronic.teleop.protocol import session_query
from positronic.teleop.service import TeleopService
from positronic.tests.testing_coutils import drive_scheduler

_ARMS: dict[str | None, list[float]] = {keys.LEFT_ARM: [0.3, 0.3, 0.4], keys.RIGHT_ARM: [0.3, -0.3, 0.4]}
_LABELS = (
    *(f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.POSE_SUFFIX}' for arm in _ARMS),
    *(keys.arm_channel(keys.TARGET_GRIP, arm) for arm in _ARMS),
)
_NO_MODEL = ModelCommands(labels=_LABELS, convert=('true',), train=('true',), serve=('true',), license='test')


def _embodiment() -> Embodiment:
    return rigs.fake_embodiment(_ARMS, simulated=False)


def _teleoperator(console: Policy) -> Policy:
    """The teleoperator of a test rig, with the license ``test``, as ``positronic.cfg.dagger.teleoperator`` makes it."""
    return Sequential(Metadata({policy_keys.LICENSE: 'test'}), console)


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
    record names the manager in ``policy.control.source``."""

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
    rig = HardwareRig(_embodiment, rig_operator, _teleoperator(_WatchedConsole(console, drives)), {})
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
            round_0=Idle('test'),
            training_licenses=['test'],
        ).instantiate()

    assert headset.takeovers == 1
    [record] = LocalDataset(output / 'round_0' / 'records')
    assert owners(record) == [BASE, MANAGER]
    manager = f'{policy_keys.POLICY_META}.{MANAGER}'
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

    rig = HardwareRig(embodiment, _RigOperator, _teleoperator(console), {})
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
            round_0=Idle('test'),
            training_licenses=['test'],
        ).instantiate()

    assert e_stop.exists(), 'the arm got too few commands for its e-stop'
    late = [float(line) for line in e_stop.read_text().split()]
    assert all(seconds < _IN_FLIGHT_SEC for seconds in late), late
    records = LocalDataset(output / 'round_0' / 'records')
    assert [record.static[eval_keys.ENDED_BY] for record in records] == [eval_keys.EndedBy.OPERATOR] * 2


def test_a_hardware_rig_refuses_a_simulated_embodiment():
    rig = HardwareRig(partial(rigs.fake_embodiment, _ARMS, simulated=True), _RigOperator, Idle('test'), {})
    with pytest.raises(ValueError, match='the embodiment is simulated'):
        rig.station()


class _SceneAndEnds(pimm.ControlSystem):
    """Asks ``scene`` for one scene, and keeps each answer and each payload of ``done`` until ``ends`` payloads
    came."""

    def __init__(self, ends: int):
        self._ends = ends
        self.scene = pimm.calls.ControlSystemCaller[Any, None](self)
        self.done = pimm.ControlSystemReceiver[dict[str, Any]](self)
        self.answer: pimm.calls.Answer[None] | None = None
        self.payloads: list[dict[str, Any]] = []

    def run(self, should_stop, clock):
        self.answer = self.scene('Put the cube on the table.')
        while not should_stop.value and len(self.payloads) < self._ends:
            if (message := pimm.read_updated(self.done)) is not None:
                self.payloads.append(message.data)
            yield pimm.Sleep(0.01)


def test_the_keys_of_the_rig_operator_answer_the_scene_at_r_and_end_an_episode_with_success_at_s_or_failure_at_f(
    monkeypatch,
):
    operator = _SceneAndEnds(ends=2)

    def typed() -> Iterator[str | None]:
        while operator.answer is None:
            yield None
        yield from [None] * 5
        assert not operator.answer.done(), 'the scene is ready only at r'
        yield 'r'
        while not operator.answer.done():
            yield None
        yield from ('s', 'f')

    keys_typed = typed()
    monkeypatch.setattr(keyboard, 'key_reader', partial(nullcontext, lambda: next(keys_typed, None)))
    rig_operator = RigOperatorKeys()
    with pimm.World(virtual_time=True) as world:
        world.connect(operator.scene, rig_operator.scene)
        world.connect(rig_operator.done, operator.done)
        drive_scheduler(world.start([rig_operator, operator]), steps=1000)
    assert operator.answer is not None and operator.answer.done()
    assert operator.payloads == [{eval_keys.SUCCESS: True}, {eval_keys.SUCCESS: False}]


def test_the_yambox_config_builds_a_hardware_rig_of_two_arms_and_the_bottles_task_of_the_rig_operator():
    rig = dagger.yambox_rig.override(**{'teleoperator.license': 'internal', 'embodiment.cameras': {}}).instantiate()
    assert isinstance(rig, HardwareRig)
    commands = rig.station().embodiment.commands
    assert sorted(commands) == sorted(
        f'{base}.{arm}' for base in (keys.ROBOT_COMMAND, keys.TARGET_GRIP) for arm in keys.BIMANUAL_ARMS
    )
    task = next(iter(dagger.bottles.instantiate()))
    assert eval_keys.SCENE in task.prepare_args
    assert {keys.arm_channel(eval_keys.ARM, arm) for arm in keys.BIMANUAL_ARMS} <= task.prepare_args.keys()


def test_the_policy_of_the_yambox_rig_holds_at_each_switch_and_its_teleoperator_opens_a_takeover_session():
    config = dagger.yambox_rig.override(**{'teleoperator.license': 'internal', 'embodiment.cameras': {}})
    query = config.kwargs['teleoperator'].kwargs['console'].kwargs['address'].kwargs['query'].instantiate()
    assert parse_qs(query)['takeover'] == ['true']
    rig = config.instantiate()
    policy = rig.dagger(rig.station(), Idle('internal'))
    assert isinstance(policy, SwitchHold)
    meta = policy.meta()
    assert meta[policy_keys.TYPE] == 'dagger'
    assert meta[MANAGER] == {policy_keys.TYPE: 'remote', policy_keys.LICENSE: 'internal'}
    assert set(rig.step_limits) == set(keys.BIMANUAL_ARMS)
