"""The Ora server, run against a stand-in for Ora's model server and a stand-in checkout of Ora's kinematics."""

import socket
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from positronic import keys
from positronic.offboard.client import InferenceClient
from positronic.policy import keys as policy_keys
from positronic.vendors.ora import codecs, server
from positronic.vendors.ora.episode import JPEG_ENCODING, Field, MessageType, OraError, Sampling
from positronic.vendors.ora.tests import ora_stand_in
from positronic.vendors.ora.tests.ora_stand_in import Logged, OraStandIn

TASK = 'put the plastic bottles in the bin'
LEFT_JOINTS = np.arange(6) / 10
RIGHT_JOINTS = np.arange(6, 12) / 10
# The joints of both arms as Ora reads them: per arm 6 joints, then the grip.
JOINTS = np.concatenate([LEFT_JOINTS, [0.0], RIGHT_JOINTS, [0.5]])


@pytest.fixture
def checkout(tmp_path, monkeypatch) -> Path:
    """A stand-in checkout of Ora, whose kinematics log to `kinematics.jsonl` beside it."""
    root = tmp_path / 'ora'
    ora_stand_in.write_checkout(root)
    monkeypatch.setenv('ORA_STAND_IN_LOG', str(tmp_path / 'kinematics.jsonl'))
    return root


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


@contextmanager
def _model(stand_in: OraStandIn, checkout: Path, **settings) -> Iterator[server.OraModel]:
    with stand_in.serve() as url:
        model = server.ora_model(
            url=url, ora_python=sys.executable, ora_root=str(checkout), backend_port=_free_port(), **settings
        )
        try:
            yield model
        finally:
            model.close()


def _obs(width: int = 600, height: int = 450, **changes) -> dict[str, Any]:
    frame = np.full((height, width, 3), 90, dtype=np.uint8)
    obs = {
        keys.arm_signal(keys.JOINTS, keys.LEFT_ARM): LEFT_JOINTS,
        keys.arm_signal(keys.JOINTS, keys.RIGHT_ARM): RIGHT_JOINTS,
        keys.arm_channel(keys.GRIP, keys.LEFT_ARM): 0.0,
        keys.arm_channel(keys.GRIP, keys.RIGHT_ARM): 0.5,
        keys.EXTERIOR_IMAGE: frame,
        keys.WRIST_LEFT_IMAGE: frame,
        keys.WRIST_RIGHT_IMAGE: frame,
        keys.TASK: TASK,
    }
    return {**obs, **changes}


def _session(start_server, model, observations: list[dict[str, Any]], query: str = ''):
    """The metadata and the replies of one session that sends `observations`, and then ends."""
    served = start_server(model, server.pipeline)
    session = InferenceClient(*served.ws(query)).new_session()
    try:
        return session.metadata, [session.infer(obs) for obs in observations]
    finally:
        session.close()


def _session_episode(stand_in: OraStandIn) -> ora_stand_in.Episode:
    """The last episode that the server opened: the probes before the load send nothing."""
    return [episode for episode in stand_in.episodes if episode.messages][-1]


def _kinematics_log(checkout: Path) -> list[dict[str, Any]]:
    return ora_stand_in.read_log(checkout.parent / 'kinematics.jsonl')


def _plans(checkout: Path) -> list[dict[str, Any]]:
    return [entry[Logged.PLAN] for entry in _kinematics_log(checkout) if Logged.PLAN in entry]


def _sampling(message: dict[str, Any]) -> Sampling:
    """The decode settings that `message` sends."""
    return Sampling(**{setting.name: message[setting.name] for setting in fields(Sampling)})


def _arm(row: dict[str, Any], arm: str) -> tuple[np.ndarray, float]:
    return row[keys.arm_channel(keys.ROBOT_COMMAND, arm)].positions, row[keys.arm_channel(keys.TARGET_GRIP, arm)]


def test_a_session_follows_the_reasoning_turn_and_plays_oras_chunk_as_joint_targets(start_server, checkout):
    stand_in = OraStandIn()
    with _model(stand_in, checkout) as model:
        meta, (first, second) = _session(start_server, model, [_obs(), _obs()])

    assert meta[codecs.RIG_META] == codecs.RigName.ABC_SIM
    assert len(first) == len(ora_stand_in.CHUNK)
    for index, row in enumerate(first):
        left, left_grip = _arm(row, keys.LEFT_ARM)
        right, right_grip = _arm(row, keys.RIGHT_ARM)
        np.testing.assert_allclose(left, LEFT_JOINTS + 0.01 * (index + 1))
        # The chunk leaves the right arm still, so it keeps the joints it had.
        np.testing.assert_allclose(right, RIGHT_JOINTS)
        assert (left_grip, right_grip) == pytest.approx((1.0, 0.0))

    messages = _session_episode(stand_in).messages
    start, reasoned, acted, *later, close = messages
    assert start[Field.TYPE] == MessageType.START_EPISODE and start[Field.PROMPT] == TASK
    assert start[Field.CAMERA_SHAPES] == [[450, 600, 3]] * 3
    assert start[Field.ACTION_SPACE_ID] == ora_stand_in.ACTION_SPACE
    # The first observation turns to reasoning, and the same frames and state go again.
    assert [m[Field.TYPE] for m in (reasoned, acted, *later)] == [MessageType.OBSERVATION] * 3
    assert [m[Field.OBSERVATION_SEQ] for m in (reasoned, acted, *later)] == [1, 2, 3]
    assert reasoned[Field.IMAGES] == acted[Field.IMAGES]
    np.testing.assert_array_equal(acted[Field.STATE], ora_stand_in.fake_forward_kinematics(JOINTS))
    assert acted[Field.STATE].dtype == np.float32
    assert [ora_stand_in.jpeg_shape(image) for image in acted[Field.IMAGES]] == [(450, 600)] * 3
    assert acted[Field.IMAGE_ENCODING] == JPEG_ENCODING and acted[Field.MANUAL] is True
    assert _sampling(acted) == Sampling(text_temperature=0.0, text_top_k=10, action_temperature=0.05, action_top_k=25)
    assert close[Field.TYPE] == MessageType.CLOSE_EPISODE

    plans = _plans(checkout)
    # The second chunk starts from the last two targets of the first: the right arm's are the held joints.
    np.testing.assert_allclose(plans[-2][Logged.SEED], JOINTS)
    assert plans[-2][Logged.PREVIOUS] is None
    np.testing.assert_allclose(plans[-1][Logged.SEED][:6], LEFT_JOINTS + 0.05)
    np.testing.assert_allclose(plans[-1][Logged.SEED][7:13], RIGHT_JOINTS)
    np.testing.assert_allclose(plans[-1][Logged.PREVIOUS][:6], LEFT_JOINTS + 0.04)
    np.testing.assert_allclose(plans[-1][Logged.ANCHOR], ora_stand_in.fake_forward_kinematics(JOINTS))


def test_the_load_warms_an_episode_of_each_rig_and_names_oras_checkpoint(start_server, checkout):
    stand_in = OraStandIn()
    with _model(stand_in, checkout) as model:
        meta = model.meta()

    assert meta[policy_keys.CHECKPOINT_ID] == ora_stand_in.CHECKPOINT
    starts = [episode.messages[0] for episode in stand_in.episodes if episode.messages]
    assert [start[Field.CAMERA_SHAPES] for start in starts] == [
        [[*view.shape, 3] for view in rig.views] for rig in codecs.RIGS.values()
    ]


@pytest.mark.parametrize(
    ('rig', 'station', 'height', 'continuity', 'action_temperature'),
    [
        (codecs.RigName.YAM, 'yam_station_visual.xml', 0.75, 0.3, 0.6),
        (codecs.RigName.YAM_BOX, 'yam_box_visual.xml', 0.78, 0.2, 0.6),
    ],
)
def test_a_session_query_names_the_rig_of_the_views_and_the_kinematics(
    start_server, checkout, rig, station, height, continuity, action_temperature
):
    stand_in = OraStandIn()
    with _model(stand_in, checkout) as model:
        meta, _ = _session(start_server, model, [_obs(1280, 720)], query=f'rig={rig.value}')

    assert meta[codecs.RIG_META] == rig
    start, _, acted, *_ = _session_episode(stand_in).messages
    assert start[Field.CAMERA_SHAPES] == [[*view.shape, 3] for view in codecs.RIGS[rig].views]
    assert _sampling(acted).action_temperature == action_temperature
    *_, opened, controller = (
        entry for entry in _kinematics_log(checkout) if Logged.STATION in entry or Logged.CONTROLLER in entry
    )
    assert opened[Logged.STATION].endswith(f'/data/mujoco/yam/{station}')
    settings = controller[Logged.CONTROLLER]
    assert [origin[2] for origin in settings['ik_frame_origins']] == [height, height]
    assert settings['continuity_cost'] == pytest.approx(continuity)


def test_a_session_query_with_an_unknown_rig_is_refused(start_server, checkout):
    with _model(OraStandIn(), checkout) as model, pytest.raises(RuntimeError, match='Server error'):
        _session(start_server, model, [_obs()], query='rig=mars')


def test_on_a_real_rig_after_ora_ends_the_episode_as_done_each_reply_ends_the_run(start_server, checkout):
    stand_in = OraStandIn(chunks_before_done=1)
    frames = _obs(640, 480)
    with _model(stand_in, checkout) as model:
        _, (played, ended, again) = _session(start_server, model, [frames] * 3, query='rig=yam')

    assert len(played) == len(ora_stand_in.CHUNK)
    assert ended == again == [{policy_keys.END: 'complete'}]
    messages = _session_episode(stand_in).messages
    # Ora closed the episode, so the end of the session sends no close and no more observations.
    assert [m[Field.TYPE] for m in messages] == [MessageType.START_EPISODE, *[MessageType.OBSERVATION] * 3]


def test_on_the_abc_sim_rig_after_ora_ends_the_episode_as_done_each_reply_holds_the_last_targets(
    start_server, checkout
):
    # The sim scores the episode at its own end, so a policy end would lose its verdict.
    stand_in = OraStandIn(chunks_before_done=1)
    with _model(stand_in, checkout) as model:
        _, (played, held, again) = _session(start_server, model, [_obs(), _obs(), _obs()])

    last = played[-1]
    for reply in (held, again):
        assert len(reply) == len(ora_stand_in.CHUNK)
        for row in reply:
            assert policy_keys.END not in row
            for arm in keys.BIMANUAL_ARMS:
                positions, grip = _arm(row, arm)
                np.testing.assert_array_equal(positions, _arm(last, arm)[0])
                assert grip == _arm(last, arm)[1]
    messages = _session_episode(stand_in).messages
    assert [m[Field.TYPE] for m in messages] == [MessageType.START_EPISODE, *[MessageType.OBSERVATION] * 3]


def test_on_the_abc_sim_rig_a_done_before_the_first_chunk_holds_the_measured_joints(start_server, checkout):
    stand_in = OraStandIn(chunks_before_done=0)
    with _model(stand_in, checkout) as model:
        _, (held,) = _session(start_server, model, [_obs()])

    assert len(held) == len(ora_stand_in.CHUNK)
    for row in held:
        np.testing.assert_allclose(_arm(row, keys.LEFT_ARM)[0], LEFT_JOINTS)
        np.testing.assert_allclose(_arm(row, keys.RIGHT_ARM)[0], RIGHT_JOINTS)
        assert (_arm(row, keys.LEFT_ARM)[1], _arm(row, keys.RIGHT_ARM)[1]) == pytest.approx((0.0, 0.5))


def test_a_new_instruction_goes_to_ora_as_a_chat_about_the_frames(start_server, checkout):
    stand_in = OraStandIn()
    instruction = 'turn mug right side up'
    with _model(stand_in, checkout) as model:
        _session(start_server, model, [_obs(), _obs(**{keys.TASK: instruction})])

    chat, *_ = _session_episode(stand_in).of_type(MessageType.USER_CHAT)
    assert chat[Field.TEXT] == codecs.ORA_PROMPTS[instruction]
    observation = chat[Field.OBSERVATION]
    assert observation[Field.TYPE] == MessageType.OBSERVATION
    np.testing.assert_array_equal(observation[Field.STATE], ora_stand_in.fake_forward_kinematics(JOINTS))


def test_a_dropped_plan_starts_the_next_chunk_from_the_measured_joints(start_server, checkout):
    stand_in = OraStandIn()
    with _model(stand_in, checkout) as model:
        _session(start_server, model, [_obs(), _obs(**{policy_keys.REPLAN_NOW: True})])

    log = _kinematics_log(checkout)
    *_, reset, last = (entry for entry in log if Logged.PLAN in entry or Logged.RESET in entry)
    assert reset == {Logged.RESET: True}
    np.testing.assert_allclose(last[Logged.PLAN][Logged.SEED], JOINTS)
    assert last[Logged.PLAN][Logged.PREVIOUS] is None


def _timings(elapsed: dict[int, float]) -> dict[str, Any]:
    """The timings of the calls that `elapsed` maps to their seconds, as the client sends them."""
    return {
        policy_keys.CALL_TIMINGS: [
            {policy_keys.CALL_ID: call, policy_keys.ELAPSED_SEC: seconds} for call, seconds in elapsed.items()
        ]
    }


@pytest.mark.parametrize(
    ('later', 'rows'),
    [
        ([(0.1, 0.1, 0.1)], 5),
        ([(0.3, 0.3, 0.1, 0.3)], 5),
        ([(0.3, 0.3, 0.3)], 10),
        ([(0.3, 0.3, 0.3), (0.1, 0.1, 0.1)], 10),
        ([(0.3, 0.3, 0.3), (0.5, 0.5, 0.5)], 17),
        ([(2.0, 2.0, 2.0)], 20),
    ],
)
def test_after_three_late_chunks_in_a_row_the_chunks_play_slower_and_never_faster(start_server, checkout, later, rows):
    # A chunk plays 167 ms at the full speed: 0.3 s is late and sets the speed to 0.5, 0.5 s after that sets 0.3 (17
    # rows), and 2 s meets the lowest speed.
    observations = [_obs(), *(_obs(**_timings(dict(enumerate(elapsed)))) for elapsed in later)]
    with _model(OraStandIn(), checkout) as model:
        _, replies = _session(start_server, model, observations)

    assert len(replies[-1]) == rows


def test_a_call_with_a_reasoning_turn_does_not_count_as_late(start_server, checkout):
    # Ora reasons in the first two calls, and answers the third in time for a speed of 0.5.
    elapsed = {0: 1.2, 1: 0.6, 2: 0.3}
    calls = [_obs(**{policy_keys.CALL_ID: 0})]
    calls += [_obs(**{policy_keys.CALL_ID: call + 1}, **_timings({call: elapsed[call]})) for call in elapsed]
    calls.append(_obs(**{policy_keys.CALL_ID: 4}, **_timings({3: 0.3})))
    calls.append(_obs(**{policy_keys.CALL_ID: 5}, **_timings({4: 0.3})))
    with _model(OraStandIn(reasons_before=(0, 1)), checkout) as model:
        _, replies = _session(start_server, model, calls)

    assert [len(reply) for reply in replies] == [5, 5, 5, 5, 5, 10]


def _away(joint: int, gap: float, **changes) -> dict[str, Any]:
    """An observation of the real rig with one joint of the left arm `gap` below its first position."""
    joints = LEFT_JOINTS - gap * (np.arange(6) == joint)
    return _obs(640, 480, **{keys.arm_signal(keys.JOINTS, keys.LEFT_ARM): joints}, **changes)


def _ends(replies: list[list[dict[str, Any]]]) -> list[str | None]:
    return [reply[-1].get(policy_keys.END) for reply in replies]


FAR = 2 * server.ora_model.kwargs['stall_gap_rad']
# The requests of the stand-in's 5-row chunks that fill the stall time.
STALLED_REQUESTS = round(server.ora_model.kwargs['stall_seconds'] * codecs.FPS) // len(ora_stand_in.CHUNK)


def test_an_arm_that_stays_away_from_its_targets_gives_up_the_run_and_holds_the_measured_joints(start_server, checkout):
    away = _away(2, FAR)
    with _model(OraStandIn(), checkout) as model:
        _, replies = _session(start_server, model, [_obs(640, 480), *[away] * (STALLED_REQUESTS + 1)], query='rig=yam')

    assert _ends(replies) == [None] * STALLED_REQUESTS + ['give_up'] * 2
    for reply in replies[-2:]:
        (row,) = reply
        left, left_grip = _arm(row, keys.LEFT_ARM)
        right, right_grip = _arm(row, keys.RIGHT_ARM)
        np.testing.assert_allclose(left, away[keys.arm_signal(keys.JOINTS, keys.LEFT_ARM)])
        np.testing.assert_allclose(right, RIGHT_JOINTS)
        # The grippers keep their last targets, so that a held object stays held.
        assert (left_grip, right_grip) == pytest.approx((1.0, 0.0))


ALMOST_STALLED = [_away(2, FAR)] * (STALLED_REQUESTS - 1)


@pytest.mark.parametrize(
    'observations',
    [
        [*ALMOST_STALLED, _away(2, 0.0), *ALMOST_STALLED],
        [*ALMOST_STALLED, _away(2, FAR, **{policy_keys.REPLAN_NOW: True}), *ALMOST_STALLED],
    ],
    ids=['the arm comes back to its targets', 'the client drops its plan'],
)
def test_two_short_stalls_do_not_add_up_to_a_stop(start_server, checkout, observations):
    with _model(OraStandIn(), checkout) as model:
        _, replies = _session(start_server, model, [_obs(640, 480), *observations], query='rig=yam')

    assert set(_ends(replies)) == {None}


@pytest.mark.parametrize('settings', [{'stall_gap_rad': 2 * FAR}, {'stall_seconds': 60.0}], ids=['gap', 'time'])
def test_a_server_with_wider_stall_limits_plays_on(start_server, checkout, settings):
    observations = [_obs(640, 480), *[_away(2, FAR)] * (STALLED_REQUESTS + 1)]
    with _model(OraStandIn(), checkout, **settings) as model:
        _, replies = _session(start_server, model, observations, query='rig=yam')

    assert set(_ends(replies)) == {None}


# The stand-in's kinematics turns each joint by 0.01 rad per row, which is 0.3 rad/s at 30 Hz.
SLOW_BASE = {'base_speed_rad_s': 0.25, 'base_speed_seconds': 0.5}


def test_a_chunk_that_turns_a_base_too_fast_gives_up_the_run_and_holds_the_last_targets(start_server, checkout):
    with _model(OraStandIn(), checkout, **SLOW_BASE) as model:
        _, replies = _session(start_server, model, [_obs(640, 480)] * 5, query='rig=yam')

    # The limit is 0.125 rad in 0.5 s. Two chunks turn 0.1 rad, and the third passes the limit.
    assert _ends(replies) == [None, None, 'give_up', 'give_up', 'give_up']
    last = replies[1][-1]
    for reply in replies[2:]:
        (row,) = reply
        for arm in keys.BIMANUAL_ARMS:
            np.testing.assert_allclose(_arm(row, arm)[0], _arm(last, arm)[0])
            assert _arm(row, arm)[1] == pytest.approx(_arm(last, arm)[1])


def test_a_dropped_plan_starts_the_base_turn_again(start_server, checkout):
    observations = [_obs(640, 480), _obs(640, 480), _obs(640, 480, **{policy_keys.REPLAN_NOW: True}), _obs(640, 480)]
    with _model(OraStandIn(), checkout, **SLOW_BASE) as model:
        _, replies = _session(start_server, model, observations, query='rig=yam')

    assert set(_ends(replies)) == {None}


def test_the_abc_sim_rig_never_stops_a_fast_base_turn(start_server, checkout):
    with _model(OraStandIn(), checkout, **SLOW_BASE) as model:
        _, replies = _session(start_server, model, [_obs()] * 5)

    assert set(_ends(replies)) == {None}


SWING_REVERSALS = server.ora_model.kwargs['swing_reversals']
# The chunks of the stand-in that make one swing, and the limit that its short steps pass.
SWING_CHUNKS = SWING_REVERSALS + 1
SHORT_SWINGS = {'swing_step_rad': 0.02}


def test_a_swing_holds_the_last_targets_for_one_chunk_and_the_run_goes_on_from_them(start_server, checkout):
    with _model(OraStandIn(swings=True), checkout, **SHORT_SWINGS) as model:
        _, replies = _session(start_server, model, [_obs(640, 480)] * (SWING_CHUNKS + 1), query='rig=yam')
    *_, before, held, after = replies
    last, _ = _arm(before[-1], keys.LEFT_ARM)
    assert len(held) == len(ora_stand_in.CHUNK)
    for row in held:
        np.testing.assert_allclose(_arm(row, keys.LEFT_ARM)[0], last)
    assert not np.allclose(_arm(after[-1], keys.LEFT_ARM)[0], last)
    np.testing.assert_allclose(_plans(checkout)[-1][Logged.SEED][:6], last)
    np.testing.assert_allclose(_plans(checkout)[-1][Logged.PREVIOUS][:6], last)


def test_a_swing_after_the_held_ones_gives_up_the_run(start_server, checkout):
    swings = server.ora_model.kwargs['swings_held'] + 1
    with _model(OraStandIn(swings=True), checkout, **SHORT_SWINGS) as model:
        _, replies = _session(start_server, model, [_obs(640, 480)] * (swings * SWING_CHUNKS + 1), query='rig=yam')
    assert _ends(replies) == [None] * (swings * SWING_CHUNKS - 1) + ['give_up'] * 2


def test_the_abc_sim_rig_never_holds_a_swing(start_server, checkout):
    with _model(OraStandIn(swings=True), checkout, **SHORT_SWINGS) as model:
        _, replies = _session(start_server, model, [_obs()] * (SWING_CHUNKS + 1))
    assert all(len({tuple(_arm(row, keys.LEFT_ARM)[0]) for row in rows}) == len(rows) for rows in replies)


def test_a_gripper_that_an_object_holds_open_does_not_stop_the_run(start_server, checkout):
    # The stand-in closes the left gripper, and the measured gripper stays open.
    with _model(OraStandIn(), checkout) as model:
        _, replies = _session(start_server, model, [_obs(640, 480)] * (STALLED_REQUESTS + 2), query='rig=yam')

    assert set(_ends(replies)) == {None}


def test_the_abc_sim_rig_never_stops_a_stalled_arm(start_server, checkout):
    # The sim scores the episode at its own end, so a policy end would lose its verdict.
    away = {keys.arm_signal(keys.JOINTS, keys.LEFT_ARM): LEFT_JOINTS - FAR}
    with _model(OraStandIn(), checkout) as model:
        _, replies = _session(start_server, model, [_obs(), *[_obs(**away)] * (STALLED_REQUESTS + 2)])

    assert set(_ends(replies)) == {None}


def test_a_slower_chunk_follows_a_line_from_the_last_target_through_each_target_of_oras_chunk(start_server, checkout):
    with _model(OraStandIn(), checkout) as model:
        _, (first, slower) = _session(start_server, model, [_obs(), _obs(**_timings({0: 0.3, 1: 0.3, 2: 0.3}))])

    # At half the speed each target of Ora's chunk takes two rows, and the row between two targets is their middle.
    last = _arm(first[-1], keys.LEFT_ARM)[0]
    assert len(slower) == 2 * len(ora_stand_in.CHUNK)
    for index, row in enumerate(slower):
        left, left_grip = _arm(row, keys.LEFT_ARM)
        right, right_grip = _arm(row, keys.RIGHT_ARM)
        np.testing.assert_allclose(left, last + 0.005 * (index + 1))
        np.testing.assert_allclose(right, RIGHT_JOINTS)
        assert (left_grip, right_grip) == pytest.approx((1.0, 0.0))


def test_a_server_with_fixed_camera_shapes_fails_the_load_on_a_rig_of_other_shapes(checkout):
    with (
        pytest.raises(OraError, match='takes only the camera shapes'),
        _model(OraStandIn(flexible_shapes=False), checkout),
    ):
        pass


def test_a_backend_that_exits_fails_the_load(tmp_path):
    exits = tmp_path / 'python'
    exits.write_text('#!/bin/sh\nexit 3\n')
    exits.chmod(0o755)
    with OraStandIn().serve() as url, pytest.raises(RuntimeError, match='exited with code 3'):
        server.ora_model(url=url, ora_python=str(exits), ora_root=str(tmp_path), backend_port=_free_port())


def test_a_backend_port_another_server_listens_on_fails_the_load_before_the_backend_starts(checkout):
    with OraStandIn().serve() as url, socket.create_server(('127.0.0.1', 0)) as occupant:
        with pytest.raises(OSError, match='Address already in use'):
            server.ora_model(
                url=url, ora_python=sys.executable, ora_root=str(checkout), backend_port=occupant.getsockname()[1]
            )
    assert not (checkout.parent / 'kinematics.jsonl').exists()
