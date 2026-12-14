"""The pi0.5 bottles server, run against a stand-in for the author's openpi server in the fork's interpreter."""

import bisect
import json
import logging
import os
import socket
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from positronic_model_server import server_wire, websocket_wire
from positronic_model_server.protocol import AUTH_HEADER, bearer
from positronic_wire import websocket, wire

from positronic import keys
from positronic.drivers.roboarm import command
from positronic.offboard import roboarena
from positronic.offboard import server as offboard_server
from positronic.offboard.client import InferenceClient
from positronic.offboard.server import PolicyServer
from positronic.policy import keys as policy_keys
from positronic.policy import spec
from positronic.policy.base import Step
from positronic.policy.executor import Executor
from positronic.policy.tests.fakes import DueAnswer
from positronic.vendors import pi05_abc
from positronic.vendors.pi05_abc import codecs, server
from positronic.vendors.pi05_abc.tests import author_server_stand_in

TOKEN = 'run-token'
LOG = 'backend.jsonl'


def _fork(directory: Path) -> Path:
    """A fork checkout whose interpreter runs the stand-in in place of the author's server."""
    fork = directory / 'fork'
    (fork / server.FORK_OPENPI).mkdir(parents=True)
    python = fork / server.FORK_PYTHON
    python.parent.mkdir(parents=True)
    stand_in = author_server_stand_in.__file__
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{stand_in}" "{directory / LOG}" "$@"\n')
    python.chmod(0o755)
    return fork


def _log(directory: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (directory / LOG).read_text().splitlines()]


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _infer_in_a_session(policy_server: PolicyServer, obs: dict[str, Any], query: str = '') -> list[dict[str, Any]]:
    """The commands one session on `query` gets for `obs`, from `policy_server` behind the run's token."""
    wires = [websocket_wire.WebsocketWire(server_wire.ServedHostPort('127.0.0.1', 0))]
    ready = threading.Event()
    thread = threading.Thread(target=policy_server.serve, args=(wires, ready.set), daemon=True)
    thread.start()
    try:
        assert ready.wait(timeout=30)
        served = wires[0].served_address
        assert isinstance(served, server_wire.ServedHostPort)
        address = wire.HostPortAddress('127.0.0.1', served.port, wire.SESSION_PATH, query)
        client = InferenceClient(websocket.WebsocketClientWire(), address, headers={AUTH_HEADER: bearer(TOKEN)})
        client.keepalive()
        session = client.new_session()
        try:
            return session.infer(obs)
        finally:
            session.close()
    finally:
        policy_server.shutdown()
        thread.join(timeout=30)
        assert not thread.is_alive()


def _obs(task: str = codecs.TASK) -> dict[str, Any]:
    return {
        keys.arm_channel(keys.ROBOT_STATE, keys.LEFT_ARM) + keys.JOINTS_SUFFIX: np.arange(6, dtype=np.float32),
        keys.arm_channel(keys.ROBOT_STATE, keys.RIGHT_ARM) + keys.JOINTS_SUFFIX: np.arange(6, 12, dtype=np.float32),
        keys.arm_channel(keys.GRIP, keys.LEFT_ARM): 0.0,
        keys.arm_channel(keys.GRIP, keys.RIGHT_ARM): 1.0,
        keys.EXTERIOR_IMAGE: np.full((300, 400, 3), 40, dtype=np.uint8),
        keys.WRIST_LEFT_IMAGE: np.full((300, 400, 3), 120, dtype=np.uint8),
        keys.WRIST_RIGHT_IMAGE: np.full((300, 400, 3), 200, dtype=np.uint8),
        keys.TASK: task,
    }


def test_a_session_reaches_the_authors_server_in_its_fields_and_gets_the_whole_chunk(tmp_path):
    checkpoint = tmp_path / 'pi05-abc-130k-task-finetune-16000'
    fork = _fork(tmp_path)
    port = _free_port()
    model = server.pi05_abc_model.override(checkpoint=str(checkpoint), fork=str(fork), port=port)

    actions = _infer_in_a_session(PolicyServer(model, server.pipeline, auth_token=TOKEN), _obs(), 'crop=none')

    assert len(actions) == len(author_server_stand_in.CHUNK)
    for action, expected in zip(actions, author_server_stand_in.CHUNK, strict=True):
        np.testing.assert_allclose(action[keys.arm_channel(keys.ROBOT_COMMAND, keys.LEFT_ARM)].positions, expected[:6])
        np.testing.assert_allclose(
            action[keys.arm_channel(keys.ROBOT_COMMAND, keys.RIGHT_ARM)].positions, expected[7:13]
        )
        assert action[keys.arm_channel(keys.TARGET_GRIP, keys.LEFT_ARM)] == pytest.approx(1.0 - expected[6])
        assert action[keys.arm_channel(keys.TARGET_GRIP, keys.RIGHT_ARM)] == pytest.approx(1.0 - expected[13])
    # One warm-up request comes before the session's own.
    started, _, request = _log(tmp_path)
    fields = request[author_server_stand_in.REQUEST]
    # rules-allow: hardcoded-keys — the fields and flags of the author's server as its code spells them, pinned apart
    # from the package constants so a typo in a constant fails here.
    images = fields.pop('images')
    assert fields == {
        'state': [*range(6), 1.0, *range(6, 12), 0.0],
        'prompt': 'put the plastic bottles in the bin',
        roboarena.ENDPOINT: roboarena.INFER,
    }
    # The 4:3 views fill ABC's 224x168 view, channels first, which openpi pads to its square input.
    assert {name: view['shape'] for name, view in images.items()} == dict.fromkeys(
        ('top', 'left', 'right'), [3, 168, 224]
    )
    assert {name: round(view['mean']) for name, view in images.items()} == {'top': 40, 'left': 120, 'right': 200}
    assert started[author_server_stand_in.CWD] == str(fork / 'third_party/policy/openpi')
    script, *flags = started[author_server_stand_in.ARGV]
    assert script == str(fork / 'yam_abc_reproduce/deploy/servers/openpi_server.py')
    assert dict(zip(flags[::2], flags[1::2], strict=True)) == {
        '--host': '127.0.0.1',
        '--port': str(port),
        '--config': 'pi05_abc130k',
        '--checkpoint': str(checkpoint),
        '--norm-stats-path': str(checkpoint / 'assets/put_the_plastic_bottles_in_the_bin/norm_stats.json'),
        '--prompt': 'put the plastic bottles in the bin',
        '--image-key-map': 'top=image,left=left_wrist,right=right_wrist',
        '--flatten-prefix': 'observation/',
        '--state-key': 'observation/state',
    }
    assert not _alive(started[author_server_stand_in.PID]), 'the server left the backend running after it stopped'


def test_a_task_other_than_the_bottles_goes_as_its_own_prompt():
    task = 'sweep away paper scraps from the table'
    assert server.pipeline().codec.encode(_obs(task))[pi05_abc.PROMPT] == task


def test_without_any_task_a_task_other_than_the_bottles_is_refused():
    codec = server.pipeline(any_task=False).codec
    assert codec.meta[codecs.ANY_TASK_META] is False
    with pytest.raises(ValueError, match='has no prompt for the task'):
        codec.encode(_obs('sweep away paper scraps from the table'))


# rules-allow: hardcoded-keys — the task instructions of ABC's sim and the task strings of ABC's real data, pinned apart
# from the package constants so a typo in a constant fails here.
ABC4_INSTRUCTION_PROMPTS = [
    ('put the plastic bottles in the bin', 'put the plastic bottles in the bin'),
    ('sweep away paper scraps from the table', 'sweep away the paper scraps from the table'),
    ('turn mug right side up', 'turn the mug right side up'),
    ('load plates into tabletop dish rack', 'load the plates into the dish rack'),
]
# rules-allow: hardcoded-keys — pinned apart from the package constants, as above.
ABC11_INSTRUCTION_PROMPTS = [
    *ABC4_INSTRUCTION_PROMPTS,
    ('unload the plates from the dish rack', 'unload the plates from the dish rack'),
    ('load the cups into the dish rack', 'load the cups into the dish rack'),
    ('put the screwdriver in the bin', 'put the screwdriver in the bin'),
    ('place and organize the fake fruits in the fruit bowl', 'place and organize the fake fruits in the fruit bowl'),
    ('build the wood block tower', 'build the wood block tower'),
    ('place the snacks into the paper bag', 'place the snacks into the paper bag'),
    ('take the snacks out of the paper bag', 'take the snacks out of the paper bag'),
]
# rules-allow: hardcoded-keys — pinned apart from the package constants, as above.
ABC15_INSTRUCTION_PROMPTS = [
    *ABC11_INSTRUCTION_PROMPTS,
    ('unload the cups from the dish rack', 'unload the cups from the dish rack'),
    ('set the dinner table for one person', 'set the dinner table for one person'),
    ('turn the large container upside down', 'turn the large container upside down'),
    ('unscrew the bottle caps', 'unscrew the bottle caps'),
]


@dataclass(frozen=True)
class MultiTaskCommand:
    """A serve command of a checkpoint trained on several tasks, and what it must send and load."""

    pipeline: Any
    model: Any
    prompts: list[tuple[str, str]]
    norm_stats: str


def _multi_task_command(name: str, prompts: list[tuple[str, str]], norm_stats: str) -> MultiTaskCommand:
    command = server.COMMANDS[name]
    return MultiTaskCommand(command.kwargs['pipeline'], command.kwargs['model'], prompts, norm_stats)


MULTI_TASK_COMMANDS = {
    'abc4_30k': _multi_task_command('abc4_30k', ABC4_INSTRUCTION_PROMPTS, 'assets/abc4_yam/norm_stats.json'),
    'abc11_30k': _multi_task_command('abc11_30k', ABC11_INSTRUCTION_PROMPTS, 'assets/abc11_yam/norm_stats.json'),
    'abc15_30k': _multi_task_command('abc15_30k', ABC15_INSTRUCTION_PROMPTS, 'assets/abc15_yam/norm_stats.json'),
    'abc11_last_command': _multi_task_command(
        'abc11_last_command', ABC11_INSTRUCTION_PROMPTS, 'assets/abc11_yam_last_command_and_measured/norm_stats.json'
    ),
}
COMMAND_PROMPTS = [
    (name, instruction, prompt)
    for name, command in MULTI_TASK_COMMANDS.items()
    for instruction, prompt in command.prompts
]


@pytest.mark.parametrize(('name', 'instruction', 'prompt'), COMMAND_PROMPTS)
def test_a_multi_task_command_sends_the_real_data_prompt_of_each_task(name, instruction, prompt):
    codec = MULTI_TASK_COMMANDS[name].pipeline().codec
    assert codec.encode(_obs(instruction))[pi05_abc.PROMPT] == prompt


# The commands whose prompt table is the eleven-task table.
ABC11_COMMANDS = ('abc11_30k', 'abc11_last_command', 'abc11_last_command_rtc')
# rules-allow: hardcoded-keys — rig task texts as the console sends them, in no prompt table.
UNTABLED_TASK = 'juggle three oranges'
OTHER_UNTABLED_TASK = 'hang mug on mug rack'


def _codec(name: str):
    return server.COMMANDS[name].kwargs['pipeline']().codec


@pytest.mark.parametrize('name', list(MULTI_TASK_COMMANDS))
def test_without_any_task_a_multi_task_command_refuses_a_task_it_did_not_train_on(name):
    command = MULTI_TASK_COMMANDS[name]
    codec = command.pipeline(any_task=False).codec
    assert codec.meta[codecs.PROMPTS_META] == dict(command.prompts)
    assert codec.meta[codecs.ANY_TASK_META] is False
    with pytest.raises(ValueError, match='has no prompt for the task'):
        codec.encode(_obs(OTHER_UNTABLED_TASK))


@pytest.mark.parametrize('name', list(server.COMMANDS))
def test_each_command_sends_an_untabled_task_text_stripped_as_the_prompt(name):
    codec = _codec(name)
    assert codec.meta[codecs.ANY_TASK_META] is True
    assert codec.encode(_obs(f'  {UNTABLED_TASK}\n'))[pi05_abc.PROMPT] == UNTABLED_TASK


@pytest.mark.parametrize('name', ABC11_COMMANDS)
def test_an_abc11_command_keeps_the_prompt_of_each_tabled_task(name):
    codec = _codec(name)
    prompts = [codec.encode(_obs(instruction))[pi05_abc.PROMPT] for instruction, _ in ABC11_INSTRUCTION_PROMPTS]
    assert prompts == [prompt for _, prompt in ABC11_INSTRUCTION_PROMPTS]


@pytest.mark.parametrize('name', list(server.COMMANDS))
@pytest.mark.parametrize('task', ['', '  '])
def test_each_command_refuses_an_empty_task(name, task):
    with pytest.raises(ValueError, match='has no prompt for the task'):
        _codec(name).encode(_obs(task))


def test_an_explicit_any_task_flag_parses_as_the_default():
    config = server.COMMANDS['abc4_30k'].override(**{'pipeline.any_task': True}).kwargs['pipeline']
    assert config().codec.meta[codecs.ANY_TASK_META] is True


def test_an_any_task_codec_logs_each_untabled_task_once(caplog):
    codec = _codec('abc11_30k')
    with caplog.at_level(logging.INFO, logger=codecs.__name__):
        for task in (UNTABLED_TASK, f'{UNTABLED_TASK} ', OTHER_UNTABLED_TASK):
            codec.encode(_obs(task))
    logged = [record.getMessage() for record in caplog.records if record.name == codecs.__name__]
    assert len(logged) == 2
    assert repr(UNTABLED_TASK) in logged[0] and repr(OTHER_UNTABLED_TASK) in logged[1]


def test_an_untabled_task_text_reaches_the_authors_server_as_the_prompt(tmp_path):
    command = server.COMMANDS['abc11_30k'].kwargs
    checkpoint, port = tmp_path / 'checkpoint', _free_port()
    model = command['model'].override(checkpoint=str(checkpoint), fork=str(_fork(tmp_path)), port=port)

    actions = _infer_in_a_session(
        PolicyServer(model, command['pipeline'], auth_token=TOKEN), _obs(UNTABLED_TASK), 'crop=none'
    )

    assert len(actions) == len(author_server_stand_in.CHUNK)
    _, _, request = _log(tmp_path)
    # rules-allow: hardcoded-keys — the prompt field of the author's server as its code spells it.
    assert request[author_server_stand_in.REQUEST]['prompt'] == UNTABLED_TASK


@pytest.mark.parametrize('name', list(MULTI_TASK_COMMANDS))
def test_a_multi_task_command_loads_its_own_norm_stats(name, tmp_path):
    command = MULTI_TASK_COMMANDS[name]
    command.model(checkpoint=str(tmp_path / 'checkpoint'), fork=str(_fork(tmp_path)), port=_free_port()).close()

    argv = _log(tmp_path)[0][author_server_stand_in.ARGV]
    assert argv[argv.index('--norm-stats-path') + 1] == str(tmp_path / 'checkpoint' / command.norm_stats)


@pytest.mark.parametrize('crop', list(codecs.Crop))
def test_a_session_crop_names_the_boxes_of_that_set(crop):
    meta = server.pipeline(crop=crop.value).codec.meta
    crops = codecs.CROPS[crop]
    assert meta[codecs.CROPS_META] == {key: [b.left, b.top, b.right, b.bottom] for key, b in crops.items()}


def test_an_unknown_crop_is_refused():
    with pytest.raises(ValueError, match='Unknown crop'):
        server.pipeline(crop='center')


def test_the_default_crop_keeps_the_whole_exterior_frame():
    assert server.pipeline().codec.meta[codecs.CROPS_META][keys.EXTERIOR_IMAGE] == [0.0, 0.0, 1.0, 1.0]


def test_a_load_with_relative_paths_reaches_the_server_with_absolute_ones(tmp_path, monkeypatch):
    _fork(tmp_path)
    monkeypatch.chdir(tmp_path)

    server.pi05_abc_model(checkpoint='checkpoint', fork='fork', port=_free_port()).close()

    argv = _log(tmp_path)[0][author_server_stand_in.ARGV]
    assert argv[0] == str(tmp_path / 'fork/yam_abc_reproduce/deploy/servers/openpi_server.py')
    assert argv[argv.index('--checkpoint') + 1] == str(tmp_path / 'checkpoint')
    assert argv[argv.index('--norm-stats-path') + 1].startswith(str(tmp_path / 'checkpoint'))


def test_a_port_another_server_listens_on_fails_the_load_before_the_backend_starts(tmp_path):
    fork = _fork(tmp_path)
    with socket.create_server(('127.0.0.1', 0)) as occupant:
        with pytest.raises(OSError, match='Address already in use'):
            server.pi05_abc_model(
                checkpoint=str(tmp_path / 'checkpoint'), fork=str(fork), port=occupant.getsockname()[1]
            )
    assert not (tmp_path / LOG).exists()


def test_the_default_backend_port_is_free_for_the_standard_wires():
    backend_port = server.pi05_abc_model.kwargs['port']
    wires = (offboard_server.websocket, offboard_server.grpc)
    assert backend_port not in {served.kwargs['served_address'].kwargs['port'] for served in wires}


# One inference of the rig round trip: 72 ms in the model and about 125 ms on the network.
ROUND_TRIP_NS = 197_000_000
PERIOD_NS = round(1e9 / codecs.FPS)
MOTOR = 'motor'


class _Answer(DueAnswer):
    """A `DueAnswer` that knows whether its result was read."""

    read = False

    def result(self):
        self.read = True
        return super().result()


class _Model:
    """Answers each call with a 50-action chunk after `latency_ns`, and records when each call read its observation.

    Action `i` of call `c` is `(c, i)`."""

    def __init__(self, runtime: Executor, latency_ns: int):
        self._runtime = runtime
        self._latency_ns = latency_ns
        self._answers: list[_Answer] = []
        self.observed_ns: list[int] = []
        self.plans: list[Any] = []

    def submit(self, function, obs):
        call = len(self.observed_ns)
        self.observed_ns.append(self._runtime.time_ns)
        self.plans.append(obs.get(policy_keys.RTC.ACTION_PREFIX))
        chunk = [{MOTOR: (call, i)} for i in range(len(author_server_stand_in.CHUNK))]
        self._answers.append(_Answer(self._runtime, chunk, self._runtime.time_ns + self._latency_ns))
        return self._answers[-1]

    def has_ready_answers(self) -> bool:
        return any(answer.done() and not answer.read for answer in self._answers)


def _play(
    latency_ns: int, duration_ns: int = 3_000_000_000, *, last_command: bool = False, chunked: bool = False
) -> tuple[list[tuple[int, Any]], _Model]:
    """The command that the arm holds after each millisecond, while the rig runs the stack that a session declares.

    The stack goes through its wire description, as on the rig. As the harness does, the clock steps by 1 ms, a ready
    answer calls the stack again at the same time, and of two commands at one time the arm keeps the second."""
    now = [0]
    runtime = Executor(lambda: now[0], simulated=True, charge_inference_time=False)
    model = _Model(runtime, latency_ns)
    runtime.submit = model.submit
    runtime.has_ready_answers = model.has_ready_answers
    local = server.pipeline(crop='none', last_command=last_command, chunked=chunked).local
    run = runtime.start(spec.from_spec(local.to_spec()), lambda obs: [])
    emitted: dict[int, Any] = {}
    try:
        for now[0] in range(0, duration_ns, 1_000_000):
            step = run.send({})
            while model.has_ready_answers():
                step = Step({**step.commands, **run.send({}).commands}, step.resume_at_ns)
            if MOTOR in step.commands:
                emitted[now[0]] = step.commands[MOTOR]
    finally:
        run.close()
        runtime.close()
    return sorted(emitted.items()), model


def test_the_arm_never_waits_for_the_next_chunk_on_a_rig_round_trip():
    emitted, model = _play(ROUND_TRIP_NS)

    gaps = np.diff([time for time, _ in emitted])
    assert gaps.max() <= PERIOD_NS + 1_000_000
    # One request for each 15 actions, as the author's evaluation asks.
    assert set(np.diff(model.observed_ns[1:]).tolist()) == {round(server.ACTIONS_PER_REQUEST / codecs.FPS * 1e9)}


def test_each_action_of_a_later_chunk_plays_at_its_time_after_the_observation():
    emitted, model = _play(ROUND_TRIP_NS)

    later = [(time, call, index) for time, (call, index) in emitted if call > 0]
    assert later
    for time, call, index in later:
        assert 0 <= time - (model.observed_ns[call] + index * PERIOD_NS) < PERIOD_NS
    # The actions that the round trip made stale are skipped: a new chunk starts at the action due when it arrives.
    firsts = {call: index for _, call, index in reversed(later)}
    assert set(firsts.values()) == {ROUND_TRIP_NS // PERIOD_NS}


def test_an_instant_answer_plays_the_first_actions_of_each_chunk_as_the_authors_evaluation():
    emitted, _ = _play(latency_ns=0)

    played = [command for _, command in emitted]
    chunks = len(played) // server.ACTIONS_PER_REQUEST
    assert played[: chunks * server.ACTIONS_PER_REQUEST] == [
        (call, index) for call in range(chunks) for index in range(server.ACTIONS_PER_REQUEST)
    ]


def test_a_last_command_session_sends_the_state_as_the_last_command_before_the_first_chunk(tmp_path):
    command = server.COMMANDS['abc11_last_command'].kwargs
    checkpoint, port = tmp_path / 'checkpoint', _free_port()
    model = command['model'].override(checkpoint=str(checkpoint), fork=str(_fork(tmp_path)), port=port)

    _infer_in_a_session(PolicyServer(model, command['pipeline'], auth_token=TOKEN), _obs(), 'crop=none')

    started, warm, request = _log(tmp_path)
    # rules-allow: hardcoded-keys — the field and the flags of the author's server as its code spells them.
    state = request[author_server_stand_in.REQUEST]['state']
    assert request[author_server_stand_in.REQUEST]['last_command'] == state
    assert warm[author_server_stand_in.REQUEST]['last_command'] == [0.0] * codecs.BIMANUAL_SIZE
    flags = started[author_server_stand_in.ARGV][1:]
    options = dict(zip(flags[::2], flags[1::2], strict=True))
    assert options['--config'] == 'pi05_abc130k_last_command_and_measured'
    assert options['--norm-stats-path'] == str(
        checkpoint.resolve() / 'assets/abc11_yam_last_command_and_measured/norm_stats.json'
    )
    assert options['--last-command-key'] == 'observation/last_command'


def test_a_command_without_the_last_command_does_not_send_it(tmp_path):
    port = _free_port()
    model = server.pi05_abc_model.override(checkpoint=str(tmp_path / 'c'), fork=str(_fork(tmp_path)), port=port)

    _infer_in_a_session(PolicyServer(model, server.pipeline, auth_token=TOKEN), _obs(), 'crop=none')

    started, warm, request = _log(tmp_path)
    assert pi05_abc.LAST_COMMAND not in request[author_server_stand_in.REQUEST]
    assert pi05_abc.LAST_COMMAND not in warm[author_server_stand_in.REQUEST]
    assert '--last-command-key' not in started[author_server_stand_in.ARGV]


def _last_command_session(tmp_path: Path, query: str) -> list[dict[str, Any]]:
    command = server.COMMANDS['abc11_last_command'].kwargs
    model = command['model'].override(checkpoint=str(tmp_path / 'c'), fork=str(_fork(tmp_path)), port=_free_port())
    return _infer_in_a_session(PolicyServer(model, command['pipeline'], auth_token=TOKEN), _obs(), query)


def _joints(actions: list[dict[str, Any]], arm: str) -> np.ndarray:
    return np.array([action[keys.arm_channel(keys.ROBOT_COMMAND, arm)].positions for action in actions])


def test_a_gripper_wait_session_holds_the_arm_whose_chunk_closes_its_gripper(tmp_path):
    # The open left gripper holds the command 1 - 0 = 1, and each width of the stand-in chunk is below 0.9: the left
    # arm stays at the first action. The closed right gripper holds 0, and the chunk does not close it more.
    actions = _last_command_session(tmp_path, 'crop=none&gripper_wait=true')

    np.testing.assert_allclose(_joints(actions, keys.LEFT_ARM), np.tile(author_server_stand_in.CHUNK[0, :6], (50, 1)))
    np.testing.assert_allclose(_joints(actions, keys.RIGHT_ARM), author_server_stand_in.CHUNK[:, 7:13])
    grips = [action[keys.arm_channel(keys.TARGET_GRIP, keys.LEFT_ARM)] for action in actions]
    np.testing.assert_allclose(grips, 1.0 - author_server_stand_in.CHUNK[:, 6], rtol=1e-6)
    _, warm, request = _log(tmp_path)
    assert pi05_abc.GRIPPER_WAIT not in request[author_server_stand_in.REQUEST]


def test_a_session_without_the_gripper_wait_gets_the_chunk_unchanged(tmp_path):
    actions = _last_command_session(tmp_path, 'crop=none')

    np.testing.assert_allclose(_joints(actions, keys.LEFT_ARM), author_server_stand_in.CHUNK[:, :6])
    np.testing.assert_allclose(_joints(actions, keys.RIGHT_ARM), author_server_stand_in.CHUNK[:, 7:13])
    assert server.COMMANDS['abc11_last_command'].kwargs['pipeline']().codec.meta[codecs.GRIPPER_WAIT_META] is False


def test_a_gripper_wait_needs_the_last_command():
    with pytest.raises(ValueError, match='needs the last command'):
        server.pipeline(gripper_wait=True)


def test_the_plan_of_each_later_request_starts_with_the_command_that_the_arm_holds_at_its_observation():
    emitted, model = _play(ROUND_TRIP_NS, last_command=True)

    times = [time for time, _ in emitted]
    later = list(zip(model.observed_ns, model.plans, strict=True))[1:]
    assert later
    for observed_ns, plan in later:
        held = emitted[bisect.bisect_right(times, observed_ns) - 1][1]
        assert plan[policy_keys.RTC.PREFIX_ACTIONS][0] == {MOTOR: held}


def test_without_the_last_command_the_client_sends_no_plan():
    _, model = _play(ROUND_TRIP_NS)

    assert model.plans == [None] * len(model.plans)


def test_a_chunked_arm_plays_each_chunk_from_its_first_action_after_the_old_one():
    emitted, _ = _play(ROUND_TRIP_NS, last_command=True, chunked=True)

    played = [command for _, command in emitted]
    chunks = len(played) // server.ACTIONS_PER_REQUEST
    assert chunks >= 3
    assert played[: chunks * server.ACTIONS_PER_REQUEST] == [
        (call, index) for call in range(chunks) for index in range(server.ACTIONS_PER_REQUEST)
    ]


def test_each_chunked_request_sends_the_last_old_command_that_the_arm_holds_until_the_answer():
    emitted, model = _play(ROUND_TRIP_NS, last_command=True, chunked=True)

    times = [time for time, _ in emitted]
    later = list(enumerate(zip(model.observed_ns, model.plans, strict=True)))[1:]
    assert len(later) >= 3
    for call, (observed_ns, plan) in later:
        held = emitted[bisect.bisect_right(times, observed_ns) - 1][1]
        assert held == (call - 1, server.ACTIONS_PER_REQUEST - 1)
        assert plan[policy_keys.RTC.PREFIX_ACTIONS][0] == {MOTOR: held}
        first_new = next(time for time, (c, _) in emitted if c == call)
        assert emitted[bisect.bisect_right(times, first_new) - 2][1] == held


def test_the_chunked_command_runs_the_last_command_pipeline_with_the_chunked_schedule():
    command = server.COMMANDS['abc11_last_command_chunked'].kwargs
    expected = server.pipeline(crop='none', last_command=True, chunked=True).local.to_spec()

    assert command['pipeline'](crop='none').local.to_spec() == expected
    assert command['model'].kwargs == server.COMMANDS['abc11_last_command'].kwargs['model'].kwargs


def test_a_committed_prefix_is_refused_with_the_chunked_schedule():
    with pytest.raises(ValueError, match='committed prefix needs the RTC schedule'):
        server.pipeline(crop='none', last_command=True, committed_prefix=True, chunked=True)


def test_the_committed_length_covers_the_longest_recent_call_in_actions():
    committed = server.CommittedLength(fps=30.0, max_actions=20, window=3)

    assert committed.update([], available=40) == 0
    assert committed.update([0.2], available=40) == 6
    assert committed.update([0.1], available=40) == 6
    # Exactly 10 periods is 10 actions, not 11.
    assert committed.update([1 / 3], available=40) == 10
    assert committed.update([0.1, 0.1], available=40) == 10
    # The 1/3 s call has left the window of 3.
    assert committed.update([0.1], available=40) == 3


def test_the_committed_length_is_at_most_the_trained_delay_and_the_plan():
    committed = server.CommittedLength(fps=30.0, max_actions=20)

    assert committed.update([2.0], available=40) == 20
    assert committed.update([], available=4) == 4


def _planned_command(value: float) -> dict[str, Any]:
    joints = value + np.arange(6, dtype=np.float32) / 10
    return {
        **{
            keys.arm_channel(keys.ROBOT_COMMAND, arm): command.JointPosition(positions=joints)
            for arm in keys.BIMANUAL_ARMS
        },
        **{keys.arm_channel(keys.TARGET_GRIP, arm): 0.0 for arm in keys.BIMANUAL_ARMS},
    }


def test_an_rtc_session_commits_the_planned_commands_of_the_longest_recent_call(tmp_path):
    command = server.COMMANDS['abc11_last_command_rtc'].kwargs
    port = _free_port()
    model = command['model'].override(checkpoint=str(tmp_path / 'c'), fork=str(_fork(tmp_path)), port=port)
    plan = [_planned_command(0.1 * i) for i in range(8)]
    obs = {
        **_obs(),
        policy_keys.RTC.ACTION_PREFIX: {
            policy_keys.RTC.PREFIX_ACTIONS: plan,
            policy_keys.RTC.CHUNK_OFFSET_SEC: 0.5,
            policy_keys.RTC.OBSERVATION_OFFSET_SEC: 0.0,
        },
        policy_keys.CALL_TIMINGS: [{policy_keys.CALL_ID: 0, policy_keys.ELAPSED_SEC: 0.1}],
    }

    _infer_in_a_session(PolicyServer(model, command['pipeline'], auth_token=TOKEN), obs, 'crop=none')

    started, warm, request = _log(tmp_path)
    # rules-allow: hardcoded-keys — the fields and the flags of the author's server as its code spells them.
    sent = request[author_server_stand_in.REQUEST]
    assert sent['prefix_length'] == 3
    # The plan after the held command, per arm the joints and then the gripper width (1 - 0 for an open grip).
    expected = [[*(0.1 * i + np.arange(6) / 10), 1.0] * 2 for i in (1, 2, 3)]
    np.testing.assert_allclose(sent['action_prefix'], expected, atol=1e-6)
    assert 'call_elapsed_sec' not in sent
    assert 'planned_after_held' not in sent
    assert warm[author_server_stand_in.REQUEST]['prefix_length'] == 0
    assert warm[author_server_stand_in.REQUEST]['action_prefix'] == []
    flags = started[author_server_stand_in.ARGV][1:]
    assert '--action-prefix' in flags
    assert flags[flags.index('--config') + 1] == server.RTC_CONFIG


class _CommittedModel(_Model):
    """Answers as a checkpoint with a committed prefix does: the first `d` actions of each chunk are the planned
    commands after the held one, unchanged, and `d` comes from the call durations as the server sets it."""

    def __init__(self, runtime: Executor, latency_ns: int):
        super().__init__(runtime, latency_ns)
        self._committed = server.CommittedLength(codecs.FPS, server.RTC_MAX_DELAY)
        self.lengths: list[int] = []

    def submit(self, function, obs):
        call = len(self.observed_ns)
        self.observed_ns.append(self._runtime.time_ns)
        prefix = obs.get(policy_keys.RTC.ACTION_PREFIX)
        self.plans.append(prefix)
        after_held = prefix[policy_keys.RTC.PREFIX_ACTIONS][1:] if prefix else []
        elapsed = [timing[policy_keys.ELAPSED_SEC] for timing in obs.get(policy_keys.CALL_TIMINGS, ())]
        length = self._committed.update(elapsed, len(after_held))
        self.lengths.append(length)
        chunk = [dict(command) for command in after_held[:length]]
        chunk += [{MOTOR: (call, i)} for i in range(length, len(author_server_stand_in.CHUNK))]
        self._answers.append(_Answer(self._runtime, chunk, self._runtime.time_ns + self._latency_ns))
        return self._answers[-1]


def test_a_committed_prefix_keeps_the_arm_on_the_old_plan_until_the_new_actions():
    now = [0]
    runtime = Executor(lambda: now[0], simulated=True, charge_inference_time=False)
    model = _CommittedModel(runtime, ROUND_TRIP_NS)
    runtime.submit = model.submit
    runtime.has_ready_answers = model.has_ready_answers
    local = server.pipeline(crop='none', last_command=True, committed_prefix=True).local
    run = runtime.start(spec.from_spec(local.to_spec()), lambda obs: [])
    emitted: list[tuple[int, Any]] = []
    try:
        for now[0] in range(0, 3_000_000_000, 1_000_000):
            step = run.send({})
            while model.has_ready_answers():
                step = Step({**step.commands, **run.send({}).commands}, step.resume_at_ns)
            if MOTOR in step.commands and (not emitted or emitted[-1][1] != step.commands[MOTOR]):
                emitted.append((now[0], step.commands[MOTOR]))
    finally:
        run.close()
        runtime.close()

    # 197 ms is 5.9 periods: from the second call on, each chunk commits 6 planned commands.
    assert model.lengths[0] == 0
    assert set(model.lengths[1:]) == {6}
    played = [value for _, value in emitted]
    for before, after in zip(played, played[1:], strict=False):
        (call, index), (next_call, next_index) = before, after
        # Each command follows the one before it in its own chunk, or a new chunk takes over after its prefix: the
        # arm plays every committed command and no new action that a committed one replaced.
        assert (next_call, next_index) == (call, index + 1) or (next_call > call and next_index == 6)
    # Each command of a later chunk plays within one period of the time its own chunk planned it. The first chunk
    # starts when it arrives.
    assert any(call > 0 for _, (call, _) in emitted)
    for time, (call, index) in emitted:
        if call == 0:
            continue
        assert abs(time - (model.observed_ns[call] + index * PERIOD_NS)) < PERIOD_NS


def _bare_model(rtc_max_delay: int | None) -> server.Pi05AbcModel:
    """A model whose backend has exited: a request that passes the field checks would fail to connect."""
    backend = subprocess.Popen([sys.executable, '-c', ''])
    backend.wait()
    return server.Pi05AbcModel(backend, _free_port(), {}, rtc_max_delay)


@pytest.mark.parametrize(
    ('rtc_max_delay', 'request_fields'),
    [(20, {}), (None, {pi05_abc.PLANNED_AFTER_HELD: np.zeros((0, codecs.BIMANUAL_SIZE))})],
    ids=['model without a plan', 'plan without the model'],
)
def test_a_committed_prefix_needs_the_pipeline_and_the_model_together(rtc_max_delay, request_fields):
    with pytest.raises(ValueError, match='needs both a pipeline'):
        _bare_model(rtc_max_delay)({pi05_abc.STATE: np.zeros(codecs.BIMANUAL_SIZE), **request_fields}, session_id='s')
