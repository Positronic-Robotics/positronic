"""The Optimist server, run against a stand-in for Optimist's policy server and a stand-in checker."""

import base64
import io
import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from positronic import geom, keys
from positronic.offboard.client import InferenceClient
from positronic.policy import keys as policy_keys
from positronic.vendors import optimist
from positronic.vendors.optimist import PLANNER, TASK_GRAPHS, codecs, server, wire
from positronic.vendors.optimist.codecs import Camera, Rig
from positronic.vendors.optimist.episode import HISTORY_SECONDS, HistorySweep, Settle, frame_offsets_s
from positronic.vendors.optimist.task_graph import CheckerError
from positronic.vendors.optimist.tests.optimist_stand_in import (
    BROKER_LABEL,
    DONE,
    LAGS,
    METADATA,
    BrokerStandIn,
    CheckerStandIn,
    OptimistStandIn,
    policy,
    policy_until,
)
from positronic.vendors.optimist.wire import OptimistError, OptimistServer, Timeouts, server_metadata

TASK = 'put the cup on the plate'
_QUAT = geom.Rotation.Representation.QUAT
LEFT_POSE = geom.Transform3D(np.array([0.3, 0.2, 0.1]), geom.Rotation.from_euler([0.1, -0.4, 0.7]))
RIGHT_POSE = geom.Transform3D(np.array([0.35, -0.25, 0.15]), geom.Rotation.from_euler([-0.6, 0.2, 1.9]))
PERIOD_NS = round(1e9 / server.SAMPLE_FPS)
# The calls that sample the first 1.5 s; the next one asks for the first chunk.
FIRST_CHUNK_CALL = int(np.ceil(HISTORY_SECONDS * server.SAMPLE_FPS))
# How long the client reports that each chunk call took.
CALL_SEC = 0.1


def _frame(red: int) -> np.ndarray:
    frame = np.empty((480, 640, 3), dtype=np.uint8)
    frame[...] = (red, 100, 200)
    return frame


@contextmanager
def _model(stand_in: OptimistStandIn, **settings) -> Iterator[server.OptimistModel]:
    """The model on `stand_in` with `settings`, and with no history sweep unless `settings` gives one."""
    with stand_in.serve() as url:
        model = server.optimist_model(url=url, **{'sweep': None, **settings})
        try:
            yield model
        finally:
            model.close()


class _Client:
    """A client stack in short: one sample each `period_ns`, and the time that each answered call took in the next
    call. `lift_m` moves `arm` up by that much at each call, so the arms never settle. With `call_s`, each answered
    call takes `call_s`, and the next sample comes that much later; otherwise each call reports `CALL_SEC`, and the
    samples stay on the grid."""

    def __init__(
        self,
        session,
        lift_m: float = 0.0,
        arm: str = keys.LEFT_ARM,
        period_ns: int = PERIOD_NS,
        call_s: float | None = None,
    ):
        self._session = session
        self._lift_m = lift_m
        self._arm = arm
        self._period_ns = period_ns
        self._call_s = call_s
        self.call = 0
        self.time_ns = 0
        self._finished: list[dict[str, Any]] = []

    def obs(self, **changes) -> dict[str, Any]:
        poses = {keys.LEFT_ARM: LEFT_POSE, keys.RIGHT_ARM: RIGHT_POSE}
        poses[self._arm] = geom.Transform3D(np.array([0.0, 0.0, self._lift_m * self.call])) * poses[self._arm]
        obs = {
            **{keys.arm_signal(keys.EE_POSE, arm): pose.as_vector(_QUAT) for arm, pose in poses.items()},
            keys.arm_channel(keys.GRIP, keys.LEFT_ARM): 0.0,
            keys.arm_channel(keys.GRIP, keys.RIGHT_ARM): 1.0,
            # The red channel of the top view numbers the call.
            keys.EXTERIOR_IMAGE: _frame(self.call),
            keys.WRIST_LEFT_IMAGE: _frame(0),
            keys.WRIST_RIGHT_IMAGE: _frame(0),
            keys.TASK: TASK,
            policy_keys.OBS_TIME_NS: self.time_ns,
            policy_keys.CALL_ID: self.call,
            policy_keys.CALL_TIMINGS: self._finished,
        }
        return {**obs, **changes}

    def step(self, **changes) -> Any:
        reply = self._session.infer(self.obs(**changes))
        call_s = CALL_SEC if self._call_s is None else self._call_s
        self._finished = [] if reply is None else [{policy_keys.CALL_ID: self.call, policy_keys.ELAPSED_SEC: call_s}]
        self.call += 1
        self.time_ns += self._period_ns
        if reply is not None and self._call_s is not None:
            self.time_ns += round(self._call_s * 1e9) - self._period_ns
        return reply

    def until_reply(self, limit: int = 200) -> Any:
        """Step until a call answers, and give its answer."""
        for _ in range(limit):
            if (reply := self.step()) is not None:
                return reply
        raise AssertionError(f'No answer in {limit} calls')


@contextmanager
def _session(start_server, model, query: str = '') -> Iterator[Any]:
    served = start_server(model, server.pipeline)
    session = InferenceClient(*served.ws(query)).new_session()
    try:
        yield session
    finally:
        session.close()


def _session_requests(stand_in: OptimistStandIn) -> list[dict[str, Any]]:
    """The requests of the sessions: the load sends the first one."""
    return stand_in.requests[1:]


def test_the_first_chunk_waits_for_one_and_a_half_seconds_of_history(start_server):
    stand_in = OptimistStandIn()
    with _model(stand_in) as model, _session(start_server, model) as session:
        client = _Client(session)
        replies = [client.step() for _ in range(FIRST_CHUNK_CALL + 1)]

    assert replies[:FIRST_CHUNK_CALL] == [None] * FIRST_CHUNK_CALL
    assert len(replies[-1]) == 45
    (sent,) = _session_requests(stand_in)
    assert sent['prompt'] == f'Now: {TASK}.'
    assert sent['observation/composite_rgb'].shape == (192, 768, 3)
    assert sent['observation/history/composite_rgb'].shape == (16, 192, 768, 3)
    assert sent['observation/state'].shape == (16,) and sent['observation/state'].dtype == np.float32
    np.testing.assert_array_equal(sent['observation/state_history_lag_seconds'], LAGS)
    assert sent['observation/state_history'].shape == (15, 16)
    assert not sent['observation/state_history_is_pad'].any()
    assert sent['observation/expert_history_contract_version'] == 2


def test_the_instruction_prompt_holds_the_words_of_the_task_with_single_spaces(start_server):
    stand_in = OptimistStandIn()
    with _model(stand_in) as model, _session(start_server, model) as session:
        client = _Client(session)
        for _ in range(FIRST_CHUNK_CALL + 1):
            client.step(**{keys.TASK: '  put the cup\non  the plate '})

    (sent,) = _session_requests(stand_in)
    assert sent['prompt'] == 'Now: put the cup on the plate.'


def test_the_history_holds_the_sample_nearest_each_offset_and_ties_go_to_the_earlier_one(start_server):
    stand_in = OptimistStandIn()
    with _model(stand_in) as model, _session(start_server, model) as session:
        _Client(session).until_reply()

    (sent,) = _session_requests(stand_in)
    now_ns = FIRST_CHUNK_CALL * PERIOD_NS
    sample_ns = np.arange(FIRST_CHUNK_CALL + 1) * PERIOD_NS
    expected, ties = [], 0
    for query in now_ns + frame_offsets_s() * 1e9:
        distances = np.abs(sample_ns - query)
        nearest = np.flatnonzero(distances == distances.min())
        ties += len(nearest) > 1
        expected.append(int(nearest[0]))
    assert ties > 0
    history = sent['observation/history/composite_rgb']
    assert [int(composite[0, 0, 0]) for composite in history] == expected
    assert sent['observation/composite_rgb'][0, 0, 0] == FIRST_CHUNK_CALL


def test_the_history_of_a_request_skips_the_hold_while_the_last_chunk_call_ran(start_server):
    # The arms stand still. Each chunk plays 0.5 s, and each chunk call takes 1 s, with no sample while it runs.
    stand_in = OptimistStandIn()
    with _model(stand_in, executed_actions=15) as model, _session(start_server, model) as session:
        client = _Client(session, call_s=1.0)
        client.until_reply()
        client.until_reply()
        asked = client.call - 1

    sent = _session_requests(stand_in)[-1]
    # The history time stops at the first request at 1.5 s, while its call runs. It runs on from the start of the chunk
    # at 2.5 s, with no sample at that start, and the samples while the chunk plays come every 50 ms.
    calls = [*range(FIRST_CHUNK_CALL + 1), *range(FIRST_CHUNK_CALL + 2, asked + 1)]
    history_s = [0.05 * call if call <= FIRST_CHUNK_CALL else 0.05 * (call - 1) for call in calls]
    now_s = history_s[-1]
    expected = []
    for query in now_s + frame_offsets_s():
        distances = np.round(np.abs(np.asarray(history_s) - query), 9)
        expected.append(calls[int(np.flatnonzero(distances == distances.min())[0])])
    history = sent['observation/history/composite_rgb']
    assert [int(composite[0, 0, 0]) for composite in history] == expected
    assert FIRST_CHUNK_CALL + 1 not in expected
    assert sent['observation/composite_rgb'][0, 0, 0] == asked


def test_each_state_history_row_holds_the_sample_at_its_lag_oldest_first(start_server):
    stand_in = OptimistStandIn()
    with _model(stand_in) as model, _session(start_server, model) as session:
        _Client(session, lift_m=0.003).until_reply()

    (sent,) = _session_requests(stand_in)
    lifts = sent['observation/state_history'][:, 2] - LEFT_POSE.translation[2]
    calls = FIRST_CHUNK_CALL - np.asarray(LAGS) * server.SAMPLE_FPS
    np.testing.assert_allclose(lifts, 0.003 * calls, atol=1e-6)


def test_a_state_history_row_between_two_samples_reads_the_pose_at_its_lag(start_server):
    # The ABC sim steps every 34 ms, so most lags fall between two samples. The arm rises at a steady speed.
    period_ns = 34_000_000
    stand_in = OptimistStandIn()
    with _model(stand_in) as model, _session(start_server, model) as session:
        client = _Client(session, lift_m=0.002, period_ns=period_ns)
        client.until_reply()
        asked = client.call - 1

    (sent,) = _session_requests(stand_in)
    lifts = sent['observation/state_history'][:, 2] - LEFT_POSE.translation[2]
    calls = asked - np.asarray(LAGS) * 1e9 / period_ns
    assert not np.allclose(calls, np.round(calls))
    np.testing.assert_allclose(lifts, 0.002 * calls, atol=1e-6)


def test_a_state_lag_longer_than_the_composite_history_reads_the_sample_at_its_lag(start_server):
    contract = METADATA['expert_history_contract']
    segment = {**contract['segments'][0], 'row_seconds_before_now': [2.0, 0.1]}
    stand_in = OptimistStandIn(metadata={**METADATA, 'expert_history_contract': {**contract, 'segments': [segment]}})
    with _model(stand_in) as model, _session(start_server, model) as session:
        client = _Client(session, lift_m=0.003)
        client.until_reply()
        client.until_reply()
        asked = client.call - 1

    sent = _session_requests(stand_in)[-1]
    lifts = sent['observation/state_history'][:, 2] - LEFT_POSE.translation[2]
    calls = asked - np.array([2.0, 0.1]) * server.SAMPLE_FPS
    assert calls[0] > 0
    np.testing.assert_allclose(lifts, 0.003 * calls, atol=1e-6)
    assert not sent['observation/state_history_is_pad'].any()


def test_a_chunk_plays_its_first_45_actions_as_pose_commands(start_server):
    stand_in = OptimistStandIn()
    with _model(stand_in) as model, _session(start_server, model) as session:
        chunk = _Client(session).until_reply()

    for index, row in enumerate(chunk):
        left = row[keys.arm_channel(keys.ROBOT_COMMAND, keys.LEFT_ARM)].pose
        right = row[keys.arm_channel(keys.ROBOT_COMMAND, keys.RIGHT_ARM)].pose
        np.testing.assert_allclose(left.translation, LEFT_POSE.translation + [0, 0, 0.001 * (index + 1)], atol=1e-6)
        np.testing.assert_allclose(left.rotation.as_rotation_matrix, LEFT_POSE.rotation.as_rotation_matrix, atol=1e-6)
        np.testing.assert_allclose(right.translation, RIGHT_POSE.translation, atol=1e-6)
        assert row[keys.arm_channel(keys.TARGET_GRIP, keys.LEFT_ARM)] == pytest.approx(0.0)
        assert row[keys.arm_channel(keys.TARGET_GRIP, keys.RIGHT_ARM)] == pytest.approx(1.0)


def _pose_commands(row: dict[str, Any]) -> list[geom.Transform3D]:
    return [row[keys.arm_channel(keys.ROBOT_COMMAND, arm)].pose for arm in keys.BIMANUAL_ARMS]


def test_the_history_sweep_moves_the_grippers_back_and_forward_along_their_approach_before_the_first_chunk(
    start_server,
):
    stand_in = OptimistStandIn()
    with _model(stand_in, sweep=HistorySweep()) as model, _session(start_server, model) as session:
        client = _Client(session)
        back = client.step()
        back_end_ns = round((CALL_SEC + 1.5) * 1e9)
        forward = client.until_reply()
        forward_call = client.call - 1
        chunk = client.until_reply()
        asked = client.call - 1

    assert len(back) == len(forward) == 46
    # The `gripper` site's z axis is the approach axis of the ABC sim's gripper. The test client's arms stand still,
    # so the forward move starts where the back move started.
    for move, sign in ((back, -1), (forward, 1)):
        for index in (0, 45):
            for pose, start in zip(_pose_commands(move[index]), (LEFT_POSE, RIGHT_POSE), strict=True):
                approach = start.rotation.as_rotation_matrix[:, 2]
                expected = start.translation + sign * index / 45 * 0.05 * approach
                np.testing.assert_allclose(pose.translation, expected, atol=1e-6)
                np.testing.assert_allclose(
                    pose.rotation.as_rotation_matrix, start.rotation.as_rotation_matrix, atol=1e-6
                )
        assert move[-1][keys.arm_channel(keys.TARGET_GRIP, keys.LEFT_ARM)] == pytest.approx(0.0)
        assert move[-1][keys.arm_channel(keys.TARGET_GRIP, keys.RIGHT_ARM)] == pytest.approx(1.0)
    # Each move plays 1.5 s, and the next one waits until the arms settle.
    assert forward_call == int(np.ceil(back_end_ns / PERIOD_NS))
    forward_end_ns = forward_call * PERIOD_NS + round((CALL_SEC + 1.5) * 1e9)
    assert asked == int(np.ceil(forward_end_ns / PERIOD_NS))
    assert len(chunk) == 45
    # The history of the first request starts with the forward move.
    (sent,) = _session_requests(stand_in)
    assert min(int(composite[0, 0, 0]) for composite in sent['observation/history/composite_rgb']) > forward_call
    assert not sent['observation/state_history_is_pad'].any()


@pytest.mark.parametrize('query, left_grip', [('', 0.5), ('grasp=model', 0.5), ('grasp=full_close', 1.0)])
def test_with_the_full_close_grasp_a_close_below_full_is_a_full_close(start_server, query, left_grip):
    # The stand-in commands the grips of the state: a half close on the left, a grip under the close limit on the right.
    grips = {keys.arm_channel(keys.GRIP, keys.LEFT_ARM): 0.5, keys.arm_channel(keys.GRIP, keys.RIGHT_ARM): 0.05}
    with _model(OptimistStandIn()) as model, _session(start_server, model, query) as session:
        client = _Client(session)
        while (chunk := client.step(**grips)) is None:
            pass

    for row in chunk:
        assert row[keys.arm_channel(keys.TARGET_GRIP, keys.LEFT_ARM)] == pytest.approx(left_grip)
        assert row[keys.arm_channel(keys.TARGET_GRIP, keys.RIGHT_ARM)] == pytest.approx(0.05)


def test_the_next_chunk_waits_until_the_last_one_plays_and_the_arms_settle(start_server):
    stand_in = OptimistStandIn()
    with _model(stand_in) as model, _session(start_server, model) as session:
        client = _Client(session)
        client.until_reply()
        asked = client.call - 1
        client.until_reply()
        again = client.call - 1

    # The chunk starts when the client reads it and plays 1.5 s; the arms stand still, so they are settled.
    end_ns = asked * PERIOD_NS + round((CALL_SEC + 45 / 30) * 1e9)
    assert again == int(np.ceil(end_ns / PERIOD_NS))
    assert len(_session_requests(stand_in)) == 2


@pytest.mark.parametrize('arm', keys.BIMANUAL_ARMS)
def test_an_arm_that_does_not_settle_waits_for_the_settle_timeout(start_server, arm):
    stand_in = OptimistStandIn()
    with _model(stand_in) as model, _session(start_server, model) as session:
        # 3 mm per sample at 20 Hz is 60 mm/s, faster than a settled arm.
        client = _Client(session, lift_m=0.003, arm=arm)
        client.until_reply()
        asked = client.call - 1
        client.until_reply()
        again = client.call - 1

    end_ns = asked * PERIOD_NS + round((CALL_SEC + 45 / 30 + 2.0) * 1e9)
    assert again == int(np.ceil(end_ns / PERIOD_NS))


def test_a_dropped_plan_asks_for_a_chunk_at_once(start_server):
    stand_in = OptimistStandIn()
    with _model(stand_in) as model, _session(start_server, model) as session:
        client = _Client(session)
        client.until_reply()
        client.step()
        replanned = client.step(**{policy_keys.REPLAN_NOW: True})

    assert len(replanned) == 45
    assert len(_session_requests(stand_in)) == 2


def test_the_load_compiles_optimist_with_one_request_of_the_full_history():
    stand_in = OptimistStandIn()
    with _model(stand_in) as model:
        meta = model.meta()

    (warm,) = stand_in.requests
    assert warm['prompt'] == server.WARM_PROMPT
    assert warm['observation/history/composite_rgb'].shape == (16, 192, 768, 3)
    np.testing.assert_array_equal(warm['observation/state_history_lag_seconds'], LAGS)
    assert meta[policy_keys.TYPE] == 'optimist'
    assert meta[TASK_GRAPHS] == []


@pytest.mark.parametrize(
    'change, error',
    [
        ({'prompt_style': {'episode_prompt': 'task'}}, 'Now/Next'),
        ({'expert_history_contract': {**METADATA['expert_history_contract'], 'version': 3}}, 'history contract 3'),
    ],
    ids=['prompt_style', 'history_contract'],
)
def test_a_server_of_another_wire_fails_the_load(change, error):
    stand_in = OptimistStandIn(metadata={**METADATA, **change})
    with pytest.raises(ValidationError, match=error), _model(stand_in):
        pass


def test_a_text_frame_in_place_of_the_metadata_raises_with_its_text():
    stand_in = OptimistStandIn(metadata='Server busy: the router has no free server.')
    with stand_in.serve() as url, pytest.raises(OptimistError, match='no free server'):
        server_metadata(url, timeout_s=5.0)


def _infer_once(stand_in: OptimistStandIn) -> np.ndarray:
    """Infer the warm-up request once from a new `OptimistServer` on `stand_in`."""
    with stand_in.serve() as url:
        optimist = OptimistServer(url, Timeouts())
        try:
            return optimist.infer(server.warm_request(optimist.metadata))
        finally:
            optimist.close()


@pytest.mark.parametrize(
    'change',
    [
        {'observation/expert_history_contract_version': 2.0},
        {'observation/state_history_lag_seconds': np.asarray(LAGS, dtype=np.float32)},
        {'observation/state_history_is_pad': np.zeros(len(LAGS), dtype=np.int8)},
        {'observation/state_history': np.zeros((len(LAGS), 16), dtype=np.int32)},
        {'observation/state': np.full(16, np.nan, dtype=np.float32)},
        {'observation/action_history/is_pad': np.zeros(4, dtype=bool)},
    ],
    ids=['version', 'lags', 'is_pad', 'rows', 'state', 'action_history'],
)
def test_the_stand_in_refuses_a_request_that_optimist_refuses(change):
    stand_in = OptimistStandIn()
    with stand_in.serve() as url:
        policy_server = OptimistServer(url, Timeouts())
        with pytest.raises(OptimistError, match='Traceback'):
            policy_server.infer({**server.warm_request(policy_server.metadata), **change})
        policy_server.close()


def test_a_refused_request_fails_and_the_next_one_opens_a_new_connection():
    stand_in = OptimistStandIn()
    with stand_in.serve() as url:
        optimist = OptimistServer(url, Timeouts())
        request = server.warm_request(optimist.metadata)
        stand_in.refusals = 1
        with pytest.raises(OptimistError, match='refused'):
            optimist.infer(request)
        actions = optimist.infer(request)
        optimist.close()

    assert actions.shape == (90, 20)
    # The metadata probe, the refused connection and the new one.
    assert stand_in.connections == 3


def test_a_busy_server_gets_the_request_again_on_the_same_connection(monkeypatch):
    monkeypatch.setattr(wire, 'BUSY_WAIT_S', 0.0)
    stand_in = OptimistStandIn(busy=2)

    actions = _infer_once(stand_in)

    assert actions.shape == (90, 20)
    assert len(stand_in.requests) == 3
    # The metadata probe and the one connection of the requests.
    assert stand_in.connections == 2


def test_a_server_that_stays_busy_fails_the_request_after_the_busy_timeout(monkeypatch):
    monkeypatch.setattr(wire, 'BUSY_WAIT_S', 0.05)
    stand_in = OptimistStandIn(busy=1000)
    with stand_in.serve() as url:
        optimist = OptimistServer(url, Timeouts(busy_s=0.3))
        started = time.monotonic()
        with pytest.raises(OptimistError, match='Server busy'):
            optimist.infer(server.warm_request(optimist.metadata))
        waited_s = time.monotonic() - started
        optimist.close()

    assert 0.3 <= waited_s < 2.0
    assert len(stand_in.requests) > 1


def test_a_request_on_a_connection_that_the_server_closed_goes_on_a_new_one():
    stand_in = OptimistStandIn(hang_ups=1)
    with stand_in.serve() as url:
        optimist = OptimistServer(url, Timeouts())
        request = server.warm_request(optimist.metadata)
        optimist.infer(request)
        assert stand_in.hung_up.wait(timeout=10)
        actions = optimist.infer(request)
        optimist.close()

    assert actions.shape == (90, 20)
    assert len(stand_in.requests) == 2
    # The metadata probe, the closed connection and the new one.
    assert stand_in.connections == 3


def test_the_warm_up_waits_for_the_compile_timeout_and_a_request_for_the_reply_timeout():
    stand_in = OptimistStandIn(reply_delay_s=0.5)
    with stand_in.serve() as url:
        optimist = OptimistServer(url, Timeouts(reply_s=0.1, compile_s=5.0))
        request = server.warm_request(optimist.metadata)
        actions = optimist.warm(request)
        with pytest.raises(TimeoutError):
            optimist.infer(request)
        optimist.close()

    assert actions.shape == (90, 20)


# A graph of two steps, as Optimist's `bake.py` writes it, with fields that this package does not read.
GRAPH = {
    'task': TASK,
    'step_style': 'flora',
    'start': 'lift',
    'steps': [
        {
            'id': 'lift',
            'now': 'lift the cup',
            'next': 'place the cup',
            'view': 'top',
            'until': 'Is the cup in the air?',
            'fail_if': None,
            'on_yes': 'place',
            'on_limit': 'place',
            'on_failure': None,
            'max_visits': 2,
            'on_exhausted': 'place',
            'why': 'The cup must leave the table first.',
        },
        {
            'id': 'place',
            'now': 'place the cup',
            'next': None,
            'view': 'both_wrists',
            'until': 'Is the cup on the plate?',
            'on_yes': 'done',
            'on_limit': 'done',
            'max_visits': 1,
            'on_exhausted': 'done',
        },
    ],
    'notes': '',
    'source': {'kind': 'task_only'},
}
YES, NO = json.dumps({'answer': 'yes'}), json.dumps({'answer': 'no'})


def _checker(*replies: str | None | int) -> CheckerStandIn:
    """A checker stand-in that answers the question of the load, then each of `replies`."""
    return CheckerStandIn([NO, *replies])


def _session_questions(checker: CheckerStandIn) -> list[dict[str, Any]]:
    """The questions of the sessions: the load asks the first one."""
    return checker.requests[1:]


@pytest.fixture
def graphs_dir(tmp_path) -> Path:
    (tmp_path / 'put_the_cup_on_the_plate-0a1b2c3d.json').write_text(json.dumps(GRAPH))
    (tmp_path / 'lessons.json').write_text(json.dumps({'lessons': []}))
    return tmp_path


@pytest.mark.parametrize(
    'files, error',
    [
        (None, 'no task graph directory'),
        ({'lessons.json': {'lessons': []}}, 'holds no task graph'),
        ({'put_the_cup.json': {**GRAPH, 'start': 'fly'}}, 'put_the_cup.json is not a valid task graph'),
    ],
    ids=['missing', 'empty', 'invalid'],
)
def test_a_bad_graphs_dir_fails_the_load_before_it_waits_for_optimist(tmp_path, monkeypatch, files, error):
    monkeypatch.setattr(server, 'WARMUP_DEADLINE_S', 0.1)
    graphs = tmp_path / 'graphs'
    if files is not None:
        graphs.mkdir()
        for name, content in files.items():
            (graphs / name).write_text(json.dumps(content))

    # Port 1 refuses the connection, so a load that waits for Optimist fails on its deadline.
    with pytest.raises((FileNotFoundError, ValueError), match=error):
        server.optimist_model(url='ws://127.0.0.1:1', graphs_dir=str(graphs))


def test_a_checker_that_does_not_serve_the_model_fails_the_load_and_logs_why(graphs_dir, monkeypatch, caplog):
    monkeypatch.setattr(server, 'WARMUP_DEADLINE_S', 0.1)
    checker = CheckerStandIn([], model='another-model')
    with checker.serve() as checker_url, pytest.raises(RuntimeError, match='did not become ready'):
        with (
            caplog.at_level(logging.INFO),
            _model(OptimistStandIn(), graphs_dir=str(graphs_dir), checker_url=checker_url),
        ):
            pass

    assert any("serves ['another-model']" in record.getMessage() for record in caplog.records)


def test_the_load_warms_the_checker_with_one_question_about_a_top_picture(graphs_dir):
    checker = CheckerStandIn([NO])
    with checker.serve() as checker_url, _model(OptimistStandIn(), graphs_dir=str(graphs_dir), checker_url=checker_url):
        pass

    (question,) = checker.requests
    text, picture, _ = question['messages'][0]['content']
    assert '(top camera).\nQuestion: ' in text['text']
    assert picture['image_url']['url'].startswith('data:image/jpeg;base64,')


def test_a_checker_that_fails_its_first_question_fails_the_load(graphs_dir):
    checker = CheckerStandIn([500])
    with checker.serve() as checker_url, pytest.raises(CheckerError, match='500'):
        with _model(OptimistStandIn(), graphs_dir=str(graphs_dir), checker_url=checker_url):
            pass


def test_the_task_graph_mode_moves_to_the_next_step_when_the_checker_answers_yes(start_server, graphs_dir):
    stand_in = OptimistStandIn()
    checker = _checker(NO, 'the cup is hidden', YES, YES)
    with checker.serve() as checker_url, _model(stand_in, graphs_dir=str(graphs_dir), checker_url=checker_url) as model:
        with _session(start_server, model, 'rig=yam&mode=task_graph') as session:
            client = _Client(session)
            replies = [client.until_reply() for _ in range(5)]

    prompts = [sent['prompt'] for sent in _session_requests(stand_in)]
    lift, place = 'Now: lift the cup. Next: place the cup.', 'Now: place the cup.'
    # The checker answers no, then gives no answer, which runs the step again, then yes twice.
    assert prompts == [lift, lift, lift, place, f'Now: {TASK}.']
    assert [len(reply) for reply in replies] == [45] * 5
    questions = [body['messages'][0]['content'] for body in _session_questions(checker)]
    assert [len(content) for content in questions] == [3, 3, 3, 4]
    assert questions[0][0]['text'].endswith(
        'The picture is [attached frame 1] (top camera).\nQuestion: Is the cup in the air?\nAnswer yes or no.'
    )
    assert '(left wrist camera), [attached frame 2] (right wrist camera)' in questions[3][0]['text']
    assert questions[0][1]['image_url']['url'].startswith('data:image/jpeg;base64,')
    assert _session_questions(checker)[0]['response_format']['json_schema']['strict'] is True


def test_on_the_yam_rig_after_the_graph_is_done_the_task_is_the_prompt_for_the_rest_of_the_episode(
    start_server, graphs_dir
):
    stand_in = OptimistStandIn()
    checker = _checker(YES, YES)
    with checker.serve() as checker_url, _model(stand_in, graphs_dir=str(graphs_dir), checker_url=checker_url) as model:
        with _session(start_server, model, 'rig=yam&mode=task_graph') as session:
            client = _Client(session)
            replies = [client.until_reply() for _ in range(5)]
            replanned = client.step(**{policy_keys.REPLAN_NOW: True})

    lift, place, task = 'Now: lift the cup. Next: place the cup.', 'Now: place the cup.', f'Now: {TASK}.'
    assert [sent['prompt'] for sent in _session_requests(stand_in)] == [lift, place, task, task, task, task]
    assert [len(reply) for reply in [*replies, replanned]] == [45] * 6
    assert len(_session_questions(checker)) == 2


def test_a_chunk_that_the_client_cuts_short_runs_its_step_again_with_no_question(start_server, graphs_dir):
    stand_in = OptimistStandIn()
    checker = _checker()
    with checker.serve() as checker_url, _model(stand_in, graphs_dir=str(graphs_dir), checker_url=checker_url) as model:
        with _session(start_server, model, 'mode=task_graph') as session:
            client = _Client(session)
            client.until_reply()
            replanned = [client.step(**{policy_keys.REPLAN_NOW: True}) for _ in range(2)]

    assert [len(reply) for reply in replanned] == [45, 45]
    # The step `lift` runs at most two loops, then goes to `place`.
    lift, place = 'Now: lift the cup. Next: place the cup.', 'Now: place the cup.'
    assert [sent['prompt'] for sent in _session_requests(stand_in)] == [lift, lift, place]
    assert _session_questions(checker) == []


def test_on_the_abc_sim_rig_after_the_graph_is_done_the_arms_hold_their_targets(start_server, graphs_dir):
    stand_in = OptimistStandIn()
    checker = _checker(YES, YES)
    with checker.serve() as checker_url, _model(stand_in, graphs_dir=str(graphs_dir), checker_url=checker_url) as model:
        assert model.meta()[TASK_GRAPHS] == [TASK]
        with _session(start_server, model, 'mode=task_graph') as session:
            client = _Client(session)
            client.until_reply()
            client.until_reply()
            held = [client.step() for _ in range(80)]

    assert held == [None] * 80
    assert len(_session_requests(stand_in)) == 2
    assert len(_session_questions(checker)) == 2


def test_the_task_graph_mode_refuses_a_task_with_no_graph(start_server, graphs_dir):
    checker = _checker()
    stand_in = OptimistStandIn()
    with checker.serve() as checker_url, _model(stand_in, graphs_dir=str(graphs_dir), checker_url=checker_url) as model:
        with _session(start_server, model, 'mode=task_graph') as session, pytest.raises(RuntimeError, match='graph'):
            _Client(session).step(**{keys.TASK: 'fold the towel'})


def test_a_server_with_no_graphs_refuses_the_task_graph_mode(start_server):
    with _model(OptimistStandIn()) as model, _session(start_server, model, 'mode=task_graph') as session:
        with pytest.raises(RuntimeError, match='graphs_dir'):
            _Client(session).step()


@pytest.mark.parametrize('query', ['mode=oracle', 'grasp=firm'])
def test_a_session_query_with_an_unknown_setting_is_refused(start_server, query):
    with _model(OptimistStandIn()) as model, pytest.raises(RuntimeError, match='Server error'):
        with _session(start_server, model, query) as session:
            _Client(session).step()


def test_the_checker_sees_the_camera_frame_after_the_chunk(start_server, graphs_dir):
    stand_in = OptimistStandIn()
    checker = _checker(YES, YES)
    with checker.serve() as checker_url, _model(stand_in, graphs_dir=str(graphs_dir), checker_url=checker_url) as model:
        with _session(start_server, model, 'mode=task_graph') as session:
            client = _Client(session)
            client.until_reply()
            client.until_reply()
            checked = client.call - 1

    (question,) = _session_questions(checker)
    data = question['messages'][0]['content'][1]['image_url']['url'].removeprefix('data:image/jpeg;base64,')
    picture = np.asarray(Image.open(io.BytesIO(base64.b64decode(data))))
    # The window of the top camera's tile on the ABC sim, in a frame of 640x480: 360x480 rows and columns at 1.33.
    _, _, height, width = codecs.TOP_CROPS[Rig.ABC_SIM].instantiate().window((360, 480))
    assert picture.shape == (round(height * 4 / 3), round(width * 4 / 3), 3)
    # The red channel of the top view numbers the call, through JPEG.
    assert abs(int(picture[height // 2, width // 2, 0]) - checked) <= 3


@pytest.mark.parametrize('rig', list(Rig))
def test_the_top_crop_is_a_setting_of_each_rig(rig):
    frame = {keys.EXTERIOR_IMAGE: np.zeros((260, 416, 3), dtype=np.uint8)}
    obs = {**_Client(None).obs(), **frame}
    default = server.pipeline.override(rig=rig.value).instantiate()
    narrow = server.pipeline.override(**{'rig': rig.value, f'top_crops.{rig.value}.scale': 0.5}).instantiate()

    for deployment, crop in ((default, codecs.TOP_CROPS[rig].instantiate()), (narrow, codecs.CameraCrop(scale=0.5))):
        assert deployment.codec is not None
        picture = deployment.codec.encode(obs)[optimist.FRAMES][Camera.TOP]
        assert picture.shape == crop.window_of(frame[keys.EXTERIOR_IMAGE]).shape


def test_on_the_abc_sim_rig_a_replan_after_the_graph_is_done_keeps_the_hold(start_server, graphs_dir):
    stand_in = OptimistStandIn()
    checker = _checker(YES, YES)
    with checker.serve() as checker_url, _model(stand_in, graphs_dir=str(graphs_dir), checker_url=checker_url) as model:
        with _session(start_server, model, 'mode=task_graph') as session:
            client = _Client(session)
            client.until_reply()
            client.until_reply()
            held = [client.step() for _ in range(80)]
            replanned = client.step(**{policy_keys.REPLAN_NOW: True})

    assert held == [None] * 80
    assert replanned is None
    assert len(_session_requests(stand_in)) == 2


def test_the_settle_timeout_is_a_setting_of_the_model(start_server):
    stand_in = OptimistStandIn()
    with _model(stand_in, settle=Settle(timeout_s=0.5)) as model, _session(start_server, model) as session:
        client = _Client(session, lift_m=0.003)
        client.until_reply()
        asked = client.call - 1
        client.until_reply()
        again = client.call - 1

    end_ns = asked * PERIOD_NS + round((CALL_SEC + 45 / 30 + 0.5) * 1e9)
    assert again == int(np.ceil(end_ns / PERIOD_NS))


def test_a_settle_window_longer_than_the_history_sees_a_move_at_its_start(start_server):
    stand_in = OptimistStandIn()
    settle = Settle(window_s=3.0, timeout_s=10.0)
    moved = geom.Transform3D(np.array([0.0, 0.0, 0.1])) * LEFT_POSE
    with _model(stand_in, settle=settle) as model, _session(start_server, model) as session:
        client = _Client(session)
        client.until_reply()
        asked = client.call - 1
        # The left arm moves 10 cm at the next call and then stands still: 33 mm/s over 3 s, until that move is 3 s old.
        changes = {keys.arm_signal(keys.EE_POSE, keys.LEFT_ARM): moved.as_vector(_QUAT)}
        while client.step(**changes) is None:
            pass
        again = client.call - 1

    assert again == asked + 1 + round(settle.window_s * server.SAMPLE_FPS)


def test_on_the_yam_rig_the_planner_mode_plays_the_prompts_of_the_planner_then_the_task_after_done(start_server):
    stand_in = OptimistStandIn()
    lift = policy_until('lift the cup', 'Is the cup in the air?', next_step='place the cup')
    broker = BrokerStandIn([lift, policy('place the cup'), DONE], answers=[{'answer': 'no'}, {'answer': 'yes'}])
    with broker.serve() as path, _model(stand_in, planner_socket=str(path)) as model:
        assert model.meta()[PLANNER] == BROKER_LABEL
        with _session(start_server, model, 'rig=yam&mode=planner') as session:
            client = _Client(session)
            replies = [client.until_reply() for _ in range(5)]

    prompts = [sent['prompt'] for sent in _session_requests(stand_in)]
    lift_prompt, task = 'Now: lift the cup. Next: place the cup.', f'Now: {TASK}.'
    assert prompts == [lift_prompt] * 2 + ['Now: place the cup.', task, task]
    assert [len(reply) for reply in replies] == [45] * 5
    assert broker.requests[0] == {'kind': 'settings', 'set': {}}
    assert len(broker.decision_requests) == 3 and len(broker.checker_requests) == 2
    assert {request['task'] for request in broker.decision_requests} == {TASK}


def test_on_the_abc_sim_rig_after_the_planner_is_done_the_arms_hold_their_targets(start_server):
    stand_in = OptimistStandIn()
    broker = BrokerStandIn([policy('place the cup'), DONE])
    with broker.serve() as path, _model(stand_in, planner_socket=str(path)) as model:
        with _session(start_server, model, 'rig=abc_sim&mode=planner') as session:
            client = _Client(session)
            client.until_reply()
            held = [client.step() for _ in range(80)]

    assert held == [None] * 80
    assert [sent['prompt'] for sent in _session_requests(stand_in)] == ['Now: place the cup.']
    assert len(broker.decision_requests) == 2


def test_the_planner_mode_moves_the_grippers_in_the_history_sweep_before_the_first_decision(start_server):
    stand_in = OptimistStandIn()
    broker = BrokerStandIn([policy('place the cup')])
    with broker.serve() as path, _model(stand_in, planner_socket=str(path), sweep=HistorySweep()) as model:
        with _session(start_server, model, 'rig=yam&mode=planner') as session:
            client = _Client(session)
            back = client.until_reply()
            forward = client.until_reply()
            decided_after = len(broker.decision_requests)
            chunk = client.until_reply()

    assert len(back) == len(forward) == 46
    assert decided_after == 0
    assert len(chunk) == 45
    assert [sent['prompt'] for sent in _session_requests(stand_in)] == ['Now: place the cup.']


def test_a_planner_that_fails_holds_the_arms_and_asks_again_after_the_retry_wait(start_server):
    stand_in = OptimistStandIn()
    broker = BrokerStandIn([{'error': 'RuntimeError: The planner exhausted its tool turns'}, policy('place the cup')])
    with broker.serve() as path, _model(stand_in, planner_socket=str(path), planner_retry_s=1.0) as model:
        with _session(start_server, model, 'mode=planner') as session:
            client = _Client(session)
            client.until_reply()
            answered = client.call - 1

    assert answered == FIRST_CHUNK_CALL + round(1.0 * server.SAMPLE_FPS)
    assert len(broker.decision_requests) == 2
    assert [sent['prompt'] for sent in _session_requests(stand_in)] == ['Now: place the cup.']


def test_a_server_with_no_planner_refuses_the_planner_mode(start_server):
    with _model(OptimistStandIn()) as model, _session(start_server, model, 'mode=planner') as session:
        assert model.meta()[PLANNER] is None
        with pytest.raises(RuntimeError, match='planner_socket'):
            _Client(session).step()


def test_a_call_budget_with_no_time_left_for_the_planner_fails_the_load(tmp_path):
    with pytest.raises(ValueError, match='call_budget_s'):
        with _model(OptimistStandIn(), planner_socket=str(tmp_path / 'none.sock'), call_budget_s=60.0):
            pass


def test_a_broker_that_does_not_answer_fails_the_load(tmp_path, monkeypatch):
    monkeypatch.setattr(server, 'WARMUP_DEADLINE_S', 0.1)
    with pytest.raises(RuntimeError, match='did not become ready'):
        with _model(OptimistStandIn(), planner_socket=str(tmp_path / 'none.sock')):
            pass


@pytest.mark.parametrize('mode', ['task_graph', 'planner'])
def test_the_full_close_grasp_holds_in_each_walk_mode(start_server, graphs_dir, mode):
    grips = {keys.arm_channel(keys.GRIP, keys.LEFT_ARM): 0.5, keys.arm_channel(keys.GRIP, keys.RIGHT_ARM): 0.05}
    checker, broker = _checker(), BrokerStandIn([policy('place the cup')])
    with checker.serve() as checker_url, broker.serve() as path:
        settings = {'graphs_dir': str(graphs_dir), 'checker_url': checker_url, 'planner_socket': str(path)}
        with _model(OptimistStandIn(), **settings) as model:
            with _session(start_server, model, f'mode={mode}&grasp=full_close') as session:
                client = _Client(session)
                while (chunk := client.step(**grips)) is None:
                    pass

    for row in chunk:
        assert row[keys.arm_channel(keys.TARGET_GRIP, keys.LEFT_ARM)] == pytest.approx(1.0)
        assert row[keys.arm_channel(keys.TARGET_GRIP, keys.RIGHT_ARM)] == pytest.approx(0.05)
