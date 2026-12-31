import io
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from pydantic_ai.messages import (
    BinaryContent,
    CachePoint,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.settings import ModelSettings

from pimm.world import VirtualClock
from positronic import geom, keys, telemetry
from positronic.cfg.hardware.roboarm import DROID_IMPEDANCE
from positronic.drivers.roboarm import RobotStatus
from positronic.eval import InferenceCharge
from positronic.policy import keys as policy_keys
from positronic.policy.base import At, Obs, OnAnswer, PolicyEnd, PolicyRun, Sample, Step
from positronic.policy.episode_log import EpisodeLog
from positronic.policy.executor import Executor, WaitStatus
from positronic.policy.tests.fakes import start_policy
from positronic.vendors.llm.client import Endpoint
from positronic.vendors.llm.motion import Motion, MoveArmsPath, MovePath, Waypoint
from positronic.vendors.llm.policy import Conversation, Images, LLMPolicy, Tool, llm, llm_bimanual


def observation(x=0.0):
    return {
        keys.EE_POSE: np.array([x, 0, 0, 1, 0, 0, 0]),
        keys.GRIP: 0.0,
        keys.TASK: 'Move the cube.',
        keys.WRIST_IMAGE: np.zeros((10, 20, 3), dtype=np.uint8),
        keys.EXTERIOR_IMAGE: np.ones((10, 20, 3), dtype=np.uint8),
        keys.ROBOT_STATUS: RobotStatus.AVAILABLE,
        'sim_state': 'privileged-value-never-send',
    }


def move(*xs: float | str):
    waypoints = [{'x': x, 'y': 0, 'z': 0, 'roll': 0, 'pitch': 0, 'yaw': 0, 'gripper': 0} for x in xs or (0.01,)]
    return ModelResponse([
        ToolCallPart(Tool.MOVE_PATH.value, {'waypoints': waypoints, 'note': 'Approach the cube.'}, tool_call_id='move')
    ])


def finish():
    return ModelResponse([
        ToolCallPart(
            Tool.DONE.value,
            {'reason': 'Attempt ended.', 'hindsight': 'Inspect the final image.'},
            tool_call_id='finish',
        )
    ])


@pytest.fixture
def model(monkeypatch):
    requests, replies = [], []

    def request(endpoint, runner, model, messages, tools):
        requests.append((messages, tools))
        response = replies.pop(0)
        return response() if callable(response) else response

    monkeypatch.setattr(Endpoint, 'request', request)
    return requests, replies


@dataclass
class _Episode:
    run: PolicyRun
    runtime: Executor
    clock: VirtualClock
    statics: dict[str, Any]

    def complete(self, obs: Obs) -> Step | PolicyEnd:
        """The step after the model's next decision, or the end that the run returns."""
        start = len(self.statics[policy_keys.TRANSCRIPT])
        for _ in range(1000):
            try:
                step = self.run.send(obs)
            except StopIteration as end:
                return end.value
            if any(e['event'] == 'accepted' for e in self.statics[policy_keys.TRANSCRIPT][start:]):
                return step
            result = self.runtime.wait(5)
            assert result.status is not WaitStatus.TIMED_OUT
            if result.status is WaitStatus.CAN_ADVANCE:
                assert step.wake.at_ns is not None
                self.clock.advance_to_ns(max(self.clock.now_ns(), step.wake.at_ns))
        pytest.fail('The model did not reach a decision')


@contextmanager
def execution(policy: LLMPolicy) -> Iterator[_Episode]:
    clock = VirtualClock()
    runtime = Executor(clock.now_ns, simulated=True, charge=InferenceCharge.ZERO)
    log = EpisodeLog()
    with telemetry.records_to(log):
        offered = observation().keys() | bimanual_observation().keys() | set(policy.camera_keys)
        run = start_policy(runtime, policy, offered=offered)
        try:
            yield _Episode(run, runtime, clock, log.statics)
        finally:
            runtime.close()
            run.close()


def frames(messages):
    return [
        item
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and not isinstance(part.content, str)
        for item in part.content
        if isinstance(item, BinaryContent)
    ]


Transcript = list[dict[str, Any]]


@pytest.fixture
def transcript() -> Iterator[Callable[[], Transcript]]:
    log = EpisodeLog()
    with telemetry.records_to(log):
        yield lambda: log.statics[policy_keys.TRANSCRIPT]


def test_published_transcript_does_not_grow_with_the_conversation(transcript: Callable[[], Transcript]):
    conversation = Conversation(llm(model='test', image_size=8))
    conversation.request(observation(), 0)
    requested = transcript()
    conversation.respond(finish())
    assert [event['event'] for event in requested] == ['instructions', 'observation', 'request']
    assert transcript()[:-1] == requested
    assert transcript()[-1]['event'] == 'response'


def test_history_keeps_the_frames_of_the_last_observations_and_reports_actual_pose(model):
    requests, replies = model
    replies.extend([move(), move(), move(), finish()])
    policy = LLMPolicy(Endpoint('test'), Motion(), image_size=8)
    with execution(policy) as episode:
        assert episode.run.signature is not None
        assert episode.run.signature.ee_frames.keys() == {keys.EE_POSE, keys.TARGET_EE_POSE}
        assert episode.statics[policy_keys.MODEL] == policy.endpoint.model_id
        decisions = []
        for second in range(4):
            episode.clock.advance_to_ns(second * 1_000_000_000)
            obs = observation()
            for name in (keys.EE_POSE, keys.GRIP, keys.WRIST_IMAGE):
                obs[name] = Sample(obs[name], episode.clock.now_ns(), None)
            decisions.append(episode.complete(obs))
        assert decisions[-1] is PolicyEnd.COMPLETE
        assert episode.statics[policy_keys.STOP_REASON] == 'done'
        assert episode.statics[policy_keys.HINDSIGHT] == 'Inspect the final image.'
        events = episode.statics[policy_keys.TRANSCRIPT]
    assert [len(frames(messages)) for messages, _ in requests] == [2, 4, 6, 6]
    assert str(requests[-1][0]).count('[older camera frame omitted]') == 2
    states = [e for e in events if e['event'] == 'observation']
    assert states[1]['remaining_translation_m'] == [0.01, 0.0, 0.0]
    assert 'privileged-value-never-send' not in str(requests)
    assert Image.open(io.BytesIO(frames(requests[-1][0])[0].data)).size == (8, 4)
    assert [e[policy_keys.OBS_TIME_NS] for e in states] == [0, 1_000_000_000, 2_000_000_000, 3_000_000_000]
    assert [e['call'] for e in events if e['event'] == 'accepted'] == [1, 2, 3, 4]
    assert len([e for e in events if e['event'] == 'instructions']) == 1
    assert 'privileged-value-never-send' not in json.dumps(events)
    with execution(policy) as episode:
        assert episode.statics[policy_keys.TRANSCRIPT] == []
        replies.append(finish())
        assert episode.complete(observation()) is PolicyEnd.COMPLETE
        assert len(frames(requests[-1][0])) == 2
        assert 'Inspect the final image.' not in str(requests[-1][0])
        assert [e['call'] for e in episode.statics[policy_keys.TRANSCRIPT] if e['event'] == 'request'] == [1]


def test_image_horizon_must_be_positive():
    with pytest.raises(ValueError, match='image horizon'):
        LLMPolicy(Endpoint('test'), Motion(), image_horizon=0)


def test_cache_ttl_must_be_one_of_the_ttls_that_providers_accept():
    with pytest.raises(ValueError, match='cache_ttl'):
        LLMPolicy(Endpoint('test'), Motion(), cache_ttl='2h')


@pytest.mark.parametrize(
    'setting',
    ['anthropic_cache_tool_definitions', 'anthropic_cache', 'bedrock_cache_messages', 'openrouter_cache_instructions'],
)
def test_policy_refuses_a_provider_cache_setting(setting):
    with pytest.raises(ValueError, match=f'provider caching.*{setting}'):
        LLMPolicy(Endpoint('test', settings=cast(ModelSettings, {setting: True})), Motion())


def test_on_demand_pictures_reveal_only_requested_cameras(model):
    requests, replies = model
    picture = ModelResponse([
        ToolCallPart(Tool.REVEAL_FRAMES.value, {'cameras': [keys.WRIST_IMAGE], 'note': 'Inspect wrist.'})
    ])
    replies.extend([picture, picture, finish()])
    with execution(LLMPolicy(Endpoint('test'), Motion(), images=Images.ON_DEMAND)) as episode:
        assert episode.complete(observation()) is PolicyEnd.COMPLETE
        events = episode.statics[policy_keys.TRANSCRIPT]
    assert [len(frames(messages)) for messages, _ in requests] == [0, 1, 1]
    assert 'already revealed' in str(requests[-1][0])
    assert Tool.REVEAL_FRAMES.value in [tool.name for tool in requests[0][1]]
    assert [e['cameras'] for e in events if e['event'] == 'request'] == [[], [keys.WRIST_IMAGE], [keys.WRIST_IMAGE]]
    assert len([e for e in events if e['event'] == 'observation']) == 1
    assert [e['call'] for e in events if e['event'] == 'rejected'] == [2]


def prompt(requests) -> str:
    """The system prompt of the first request."""
    return requests[0][0][0].parts[0].content


@pytest.mark.parametrize('images', list(Images))
def test_the_prompt_names_reveal_frames_only_when_frames_are_revealed_on_demand(model, images):
    requests, replies = model
    replies.append(finish())
    with execution(LLMPolicy(Endpoint('test'), Motion(), images=images)) as episode:
        episode.complete(observation())
    assert (Tool.REVEAL_FRAMES.value in prompt(requests)) == (images is Images.ON_DEMAND)


WRIST_MOUNT = {
    'camera': keys.WRIST_IMAGE,
    'position_m': (-0.074, 0.031, -0.126),
    'view': (0.313, 0.008, 0.95),
    'image_up': (-0.95, -0.016, 0.313),
}


def test_a_camera_mount_is_stated_with_its_hand_position_and_directions(model):
    requests, replies = model
    replies.extend([finish(), finish(), finish()])
    left = {**WRIST_MOUNT, 'camera': keys.WRIST_LEFT_IMAGE, 'arm': keys.LEFT_ARM}
    for policy, obs in [
        (llm(model='test', camera_mounts=[WRIST_MOUNT]), observation()),
        (llm_bimanual(model='test', camera_mounts=[left]), bimanual_observation()),
        (llm(model='test'), observation()),
    ]:
        with execution(policy) as episode:
            episode.complete(obs)
    one, named, bare = (str(messages[0]) for messages, _ in requests)
    position = 'its lens is at [-0.074, 0.031, -0.126] m, it looks along [0.313, 0.008, 0.95], and the top of its '
    assert f'Camera {keys.WRIST_IMAGE} is attached to the hand. In the axes of the hand, {position}' in one
    left_hand = f'hand {keys.LEFT_ARM}'
    assert f'Camera {keys.WRIST_LEFT_IMAGE} is attached to {left_hand}. In the axes of {left_hand}, {position}' in named
    assert 'lens' not in bare
    assert all('The axes of a hand start at its measured position' in text for text in (one, named, bare))
    assert not any('grip point' in text for text in (one, named, bare))
    assert llm(model='test', camera_mounts=[WRIST_MOUNT]).meta()['camera_mounts'] == [
        {
            'camera': keys.WRIST_IMAGE,
            'arm': None,
            'position_m': [-0.074, 0.031, -0.126],
            'view': [0.313, 0.008, 0.95],
            'image_up': [-0.95, -0.016, 0.313],
        }
    ]


@pytest.mark.parametrize(
    'change, match',
    [
        ({'camera_mounts': (WRIST_MOUNT, WRIST_MOUNT)}, 'distinct cameras'),
        ({'camera_mounts': ({**WRIST_MOUNT, 'camera': 'image.side'},)}, 'distinct cameras'),
        ({'camera_mounts': ({**WRIST_MOUNT, 'arm': keys.LEFT_ARM},)}, 'must name no arm'),
        ({'camera_mounts': ({**WRIST_MOUNT, 'view': (0, 0, 2), 'image_up': (1, 0, 0)},)}, 'unit'),
        ({'camera_mounts': ({**WRIST_MOUNT, 'image_up': (0.313, 0.008, 0.95)},)}, 'perpendicular'),
        ({'camera_mounts': ({**WRIST_MOUNT, 'position_m': (np.inf, 0, 0)},)}, 'finite'),
    ],
)
def test_camera_mounts_are_checked(change, match):
    with pytest.raises(ValueError, match=match):
        llm(model='test', **change)


def test_a_camera_mount_of_named_arms_must_name_one_of_them():
    with pytest.raises(ValueError, match=r"must name one of the arms \['left', 'right'\]"):
        llm_bimanual(model='test', camera_mounts=[{**WRIST_MOUNT, 'camera': keys.WRIST_LEFT_IMAGE}])


def test_rig_notes_are_added_to_the_prompt_and_change_nothing_else_in_it(model):
    requests, replies = model
    replies.extend([finish(), finish()])
    notes = 'Keep the hands apart.'
    for policy in (llm_bimanual(model='test'), llm_bimanual(model='test', rig_notes=notes)):
        with execution(policy) as episode:
            episode.complete(bimanual_observation())
    bare, noted = (messages[0].parts[0].content for messages, _ in requests)
    assert notes not in bare
    assert noted.replace(f'{notes} ', '') == bare
    assert policy.meta()['rig_notes'] == notes


def test_the_call_limit_does_not_change_the_prompt(model):
    requests, replies = model
    replies.extend([finish(), finish()])
    for max_calls in (1, 40):
        with execution(llm(model='test', max_calls=max_calls)) as episode:
            episode.complete(observation())
    first, second = requests
    assert prompt([first]) == prompt([second])


def without_cache_points(messages):
    """The indices of the messages that end with a cache point, and the request as the stored history holds it."""
    marked, stored = [], []
    for index, message in enumerate(messages):
        *parts, part = message.parts
        if isinstance(part, UserPromptPart) and not isinstance(part.content, str) and part.content[-1] == CachePoint():
            marked.append(index)
            *content, _ = part.content
            text = content[0] if len(content) == 1 and isinstance(content[0], str) else content
            message = replace(message, parts=[*parts, replace(part, content=text)])
        stored.append(message)
    assert 'CachePoint' not in str(stored)
    return marked, stored


@pytest.mark.parametrize('images', list(Images))
def test_each_request_keeps_the_previous_request_up_to_its_newest_stub(model, images):
    requests, replies = model
    policy = LLMPolicy(Endpoint('test'), Motion(), images=images, image_horizon=2)
    pictured, motion_replies = [], []
    with execution(policy) as episode:
        for second in range(1, 7):
            episode.clock.advance_to_ns(second * 1_000_000_000)
            pictured.append(images is Images.ALWAYS or second != 3)
            if images is Images.ON_DEMAND and second != 3:
                replies.extend(
                    ModelResponse([
                        ToolCallPart(Tool.REVEAL_FRAMES.value, {'cameras': [camera], 'note': 'Inspect camera.'})
                    ])
                    for camera in policy.camera_keys
                )
            reply = move()
            reply.parts = [ThinkingPart('Check the scene.', signature='native-signature'), *reply.parts]
            reply.provider_response_id = f'reply-{second}'
            motion_replies.append(reply)
            replies.append(reply)
            episode.complete(observation())
            assert len(frames(requests[-1][0])) == 2 * sum(pictured[-2:])
        assert all(reply in requests[-1][0] for reply in motion_replies[:-1])
    sent = [without_cache_points(messages) for messages, _ in requests]
    assert all(len(marked) <= 2 and marked[-1] == len(stored) - 1 for marked, stored in sent)
    for (marked, earlier), (_, later) in pairwise(sent):
        anchor = marked[0] if len(marked) == 2 else -1
        pairs = zip(earlier, later, strict=False)
        changed = next((i for i, (old, new) in enumerate(pairs) if old != new), len(earlier))
        assert changed > anchor
        assert changed == len(earlier) or (frames([earlier[changed]]) and not frames([later[changed]]))
    assert any(len(marked) == 2 for marked, _ in sent)


@pytest.mark.parametrize(
    'reply',
    [
        ModelResponse([TextPart('I will move.')]),
        ModelResponse([ToolCallPart(Tool.REVEAL_FRAMES.value, {'cameras': [], 'note': 'Look.'})]),
    ],
)
def test_follow_up_needs_another_tick_and_uses_the_frozen_observation(model, reply):
    requests, replies = model
    replies.extend([reply, finish()])
    with execution(LLMPolicy(Endpoint('test'), Motion(), images=Images.ON_DEMAND)) as episode:
        episode.clock.advance_to_ns(1)
        step = episode.run.send(observation())
        (answer,) = episode.runtime.wait(5).completed
        assert step == Step({}, OnAnswer(answer))
        assert len(requests) == 1
        later = observation(x=0.1)
        later[keys.WRIST_IMAGE][:] = 255
        episode.clock.advance_to_ns(2)
        step = episode.run.send(later)
        (answer,) = episode.runtime.wait(5).completed
        assert step == Step({}, OnAnswer(answer))
        assert len(requests) == 2
        with pytest.raises(StopIteration) as end:
            episode.run.send(later)
        assert end.value.value is PolicyEnd.COMPLETE
        events = episode.statics[policy_keys.TRANSCRIPT]
    assert [e[policy_keys.OBS_TIME_NS] for e in events if e['event'] == 'request'] == [1, 1]
    assert len([e for e in events if e['event'] == 'observation']) == 1
    if reply.tool_calls:
        pictures = frames(requests[1][0])
        assert len(pictures) == 2
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(pictures[0].data))), 0)


@pytest.mark.parametrize(
    'bad',
    [
        move('invalid'),
        ModelResponse([TextPart('I will move.')]),
        ModelResponse([ToolCallPart(Tool.MOVE_PATH.value, '{broken')]),
        move(*[0.01] * 6),
        ModelResponse([ToolCallPart(Tool.DONE.value, {}), ToolCallPart(Tool.DONE.value, {})]),
        ModelResponse([ToolCallPart('give_up', {'reason': 'x', 'hindsight': 'x'})]),
        ModelResponse([ToolCallPart('run_code', {'code': 'print(1)'})]),
        ModelResponse([ToolCallPart('done', {'reason': 'x', 'hindsight': 'x'})], finish_reason='length'),
    ],
)
def test_invalid_reply_gets_correction_and_has_finite_retry_budget(model, bad):
    requests, replies = model
    replies.extend([bad, bad, bad])
    with execution(LLMPolicy(Endpoint('test'), Motion())) as episode:
        with pytest.raises(RuntimeError, match='3 consecutive invalid'):
            episode.complete(observation())
    assert len(requests) == 3
    assert 'Rejected' in str(requests[-1][0])


@pytest.mark.parametrize('ending,end', [('done', PolicyEnd.COMPLETE), ('call_budget', PolicyEnd.GIVE_UP)])
def test_a_finished_run_returns_its_end_and_a_new_run_starts_fresh(model, ending, end):
    requests, replies = model
    replies.append(
        ModelResponse([ToolCallPart(Tool.REVEAL_FRAMES.value, {'cameras': [], 'note': 'Look.'})])
        if ending == 'call_budget'
        else finish()
    )
    policy = llm(model='test', images='on_demand', max_calls=1)
    with execution(policy) as episode:
        assert episode.complete(observation()) is end
        assert episode.statics[policy_keys.STOP_REASON] == ending
    assert len(requests) == 1
    replies.append(finish())
    with execution(policy) as episode:
        assert policy_keys.STOP_REASON not in episode.statics
        assert episode.statics[policy_keys.TRANSCRIPT] == []
        assert episode.complete(observation()) is PolicyEnd.COMPLETE
        assert [e['call'] for e in episode.statics[policy_keys.TRANSCRIPT] if e['event'] == 'request'] == [1]
    assert len(requests) == 2


@pytest.mark.parametrize('status', [RobotStatus.BUSY, RobotStatus.ERROR])
def test_unavailable_arm_does_not_pause_inference_or_commands(model, status):
    requests, replies = model
    entered, release = threading.Event(), threading.Event()

    def delayed():
        entered.set()
        assert release.wait(5)
        return move(0.04)

    replies.append(delayed)
    with execution(llm(model='test')) as episode:
        obs = observation(x=0.02) | {keys.ROBOT_STATUS: status}
        assert not episode.run.send(obs).commands
        try:
            assert entered.wait(5)
            assert not episode.run.send(obs).commands
        finally:
            release.set()
        episode.runtime.wait(5)
        first = episode.run.send(obs)
        assert first == Step({}, At(40_000_000))
        episode.clock.advance_to_ns(first.wake.at_ns)
        command = episode.run.send(obs).commands[keys.ROBOT_COMMAND]
        assert 0.02 < command.pose.translation[0] <= 0.04
        accepted = [e for e in episode.statics[policy_keys.TRANSCRIPT] if e['event'] == 'accepted']
        assert accepted[0]['waypoints'][-1]['x'] == 0.04
    assert len(requests) == 1


@pytest.mark.parametrize('error', [TimeoutError('API timed out'), RuntimeError('API unavailable')])
def test_active_request_failure_propagates(model, error):
    requests, replies = model
    replies.append(Mock(side_effect=error))
    with execution(LLMPolicy(Endpoint('test'), Motion())) as episode:
        with pytest.raises(type(error), match=str(error)):
            episode.complete(observation())
    assert len(requests) == 1


@pytest.mark.parametrize(
    'late_response',
    [
        move(),
        ModelResponse([TextPart('I will move.')]),
        ModelResponse([ToolCallPart(Tool.REVEAL_FRAMES.value, {'cameras': [], 'note': 'Look.'})]),
    ],
)
def test_close_drains_request_without_processing_reply(model, late_response):
    requests, replies = model
    entered, release = threading.Event(), threading.Event()

    def delayed():
        entered.set()
        assert release.wait(5)
        return late_response

    replies.append(delayed)
    with execution(LLMPolicy(Endpoint('test'), Motion(), images=Images.ON_DEMAND)) as episode:
        try:
            assert not episode.run.send(observation()).commands
            assert entered.wait(5)
            snapshot = episode.statics.copy()
        finally:
            release.set()
    assert episode.statics == snapshot
    assert len(requests) == 1
    assert [e['event'] for e in snapshot[policy_keys.TRANSCRIPT]] == ['instructions', 'observation', 'request']


@pytest.mark.parametrize('bad', [move('invalid'), ModelResponse([TextPart('I will move.')])])
def test_corrected_replies_are_preserved_in_transcript(model, bad):
    _, replies = model
    replies.extend([bad, finish()])
    with execution(LLMPolicy(Endpoint('test'), Motion())) as episode:
        episode.clock.advance_to_ns(123)
        assert episode.complete(observation()) is PolicyEnd.COMPLETE
        events = episode.statics[policy_keys.TRANSCRIPT]
    assert [e['call'] for e in events if e['event'] == 'response'] == [1, 2]
    assert [e['call'] for e in events if e['event'] == 'rejected'] == [1]
    assert [e['call'] for e in events if e['event'] == 'accepted'] == [2]
    assert [e[policy_keys.OBS_TIME_NS] for e in events if e['event'] == 'request'] == [123, 123]


@pytest.mark.parametrize('requested_x,current_x,expected_x', [(0.2, 0, 0.05), (0.04, -0.1, -0.05), (0.2, 0.18, 0.2)])
def test_motion_uses_delivery_pose_and_waits_for_final_period_before_observing(
    model, requested_x, current_x, expected_x
):
    requests, replies = model
    replies.extend([move(requested_x), finish()])
    with execution(LLMPolicy(Endpoint('test'), Motion(max_translation=0.05))) as episode:
        step = episode.run.send(observation())
        (answer,) = episode.runtime.wait(5).completed
        assert step == Step({}, OnAnswer(answer))
        episode.clock.advance_to_ns(5_000_000_000)
        step = episode.run.send(observation(x=current_x))
        assert step == Step({}, At(5_040_000_000))
        accepted = [e for e in episode.statics[policy_keys.TRANSCRIPT] if e['event'] == 'accepted'][0]
        assert accepted['waypoints'][-1]['x'] == pytest.approx(expected_x)
        assert accepted['clamped'] is (requested_x != expected_x)
        end_ns = 5_000_000_000 + round(accepted['duration_s'] * 1e9)
        episode.clock.advance_to_ns(end_ns - 40_000_000)
        final = episode.run.send(observation(x=current_x))
        assert final.commands[keys.ROBOT_COMMAND].pose.translation[0] == pytest.approx(expected_x)
        assert final.wake.at_ns == end_ns
        assert len(requests) == 1
        episode.clock.advance_to_ns(end_ns - 1)
        assert episode.run.send(observation(x=expected_x)) == Step({}, At(end_ns))
        assert len(requests) == 1
        episode.clock.advance_to_ns(end_ns)
        assert episode.complete(observation(x=expected_x)) is PolicyEnd.COMPLETE
        events = episode.statics[policy_keys.TRANSCRIPT]
    assert len(requests) == 2
    assert not any(e['event'] == 'rejected' for e in events)
    result = next(
        part
        for message in requests[-1][0]
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    )
    content = result.model_response_object()
    assert content['waypoints'] == accepted['waypoints']
    assert content['duration_s'] == accepted['duration_s']
    state = [e for e in events if e['event'] == 'observation'][-1]
    assert state['previous_target'] == accepted['waypoints'][-1]
    assert state['remaining_translation_m'] == pytest.approx([0, 0, 0])


def test_late_resume_emits_final_command_before_requesting_next_decision(model):
    requests, replies = model
    replies.extend([move(), finish()])
    with execution(LLMPolicy(Endpoint('test'), Motion())) as episode:
        episode.complete(observation())
        episode.clock.advance_to_ns(10_000_000_000)
        step = episode.run.send(observation())
        assert step.commands[keys.ROBOT_COMMAND].pose.translation[0] == pytest.approx(0.01)
        assert len(requests) == 1
        assert episode.complete(observation(x=0.01)) is PolicyEnd.COMPLETE
        assert len(requests) == 2


def test_a_late_step_does_not_combine_commands_past_a_waypoint(model):
    requests, replies = model
    replies.extend([move(0.04, 0.0), finish()])
    with execution(LLMPolicy(Endpoint('test'), Motion(linear_speed=0.05))) as episode:
        episode.complete(observation())
        episode.clock.advance_to_ns(10_000_000_000)
        step = episode.run.send(observation())
        assert step.commands[keys.ROBOT_COMMAND].pose.translation[0] == pytest.approx(0.04)
        assert step.wake.at_ns == 10_040_000_000
        episode.clock.advance_to_ns(20_000_000_000)
        step = episode.run.send(observation())
        assert step.commands[keys.ROBOT_COMMAND].pose.translation[0] == pytest.approx(0)
        assert len(requests) == 1


def test_a_gripper_hold_after_a_late_step_lasts_its_full_duration(model):
    requests, replies = model
    waypoints = [{'x': x, 'y': 0, 'z': 0, 'roll': 0, 'pitch': 0, 'yaw': 0, 'gripper': 1} for x in (0.04, 0.0)]
    replies.extend([
        ModelResponse([
            ToolCallPart(Tool.MOVE_PATH.value, {'waypoints': waypoints, 'note': 'Grasp.'}, tool_call_id='m')
        ]),
        finish(),
    ])
    motion = Motion(linear_speed=0.05)
    with execution(LLMPolicy(Endpoint('test'), motion)) as episode:
        episode.complete(observation())
        episode.clock.advance_to_ns(10_000_000_000)
        assert episode.run.send(observation()).commands[keys.TARGET_GRIP] == 1
        episode.clock.advance_to_ns(10_040_000_000)
        assert episode.run.send(observation()).commands[keys.ROBOT_COMMAND].pose.translation[0] == pytest.approx(0.04)
        episode.clock.advance_to_ns(10_040_000_000 + round(motion.grip_hold * 1e9 / 2))
        step = episode.run.send(observation())
        assert step.commands[keys.ROBOT_COMMAND].pose.translation[0] == pytest.approx(0.04)
        assert len(requests) == 1


def test_a_path_plays_every_waypoint_before_the_next_decision(model):
    requests, replies = model
    replies.extend([move(0.04, 0.0), finish()])
    motion = Motion(linear_speed=0.05)
    with execution(LLMPolicy(Endpoint('test'), motion)) as episode:
        step = episode.complete(observation())
        xs = []
        while step.commands or len(requests) == 1:
            xs.extend([step.commands[keys.ROBOT_COMMAND].pose.translation[0]] if step.commands else [])
            episode.clock.advance_to_ns(step.wake.at_ns)
            step = episode.run.send(observation())
            assert episode.runtime.wait(5).status is not WaitStatus.TIMED_OUT
        assert len(requests) == 2
        accepted = [e for e in episode.statics[policy_keys.TRANSCRIPT] if e['event'] == 'accepted'][0]
    assert max(xs) == pytest.approx(0.04)
    assert xs[-1] == pytest.approx(0)
    assert [waypoint['x'] for waypoint in accepted['waypoints']] == [0.04, 0.0]
    assert accepted['duration_s'] == pytest.approx(0.08 / motion.linear_speed + 1 / motion.fps)


def bimanual_observation(left_x=0.0, right_x=0.0):
    poses = {keys.LEFT_ARM: [left_x, 0.3, 0.1, 1, 0, 0, 0], keys.RIGHT_ARM: [right_x, -0.3, 0.1, 1, 0, 0, 0]}
    return {
        **{f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}': np.array(p) for arm, p in poses.items()},
        **{keys.arm_channel(keys.GRIP, arm): 0.0 for arm in keys.BIMANUAL_ARMS},
        keys.TASK: 'Pass the cube.',
        **{
            name: np.zeros((10, 20, 3), dtype=np.uint8)
            for name in (keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE)
        },
    }


def move_arms(*waypoints: dict[str, tuple[float, float]]):
    path = [
        {arm: {'x': x, 'y': y, 'z': 0.1, 'roll': 0, 'pitch': 0, 'yaw': 0, 'gripper': 0} for arm, (x, y) in w.items()}
        for w in waypoints
    ]
    return ModelResponse([ToolCallPart(Tool.MOVE_PATH.value, {'waypoints': path, 'note': 'Reach.'}, tool_call_id='m')])


def decide(conversation: Conversation, obs, response):
    conversation.request(obs, 0)
    decision = conversation.respond(response)
    assert decision is not None
    return conversation.accept(*decision, obs, 0)


def right_hand(parts) -> list[np.ndarray]:
    channel = keys.arm_channel(keys.ROBOT_COMMAND, keys.RIGHT_ARM)
    return [command[channel].pose.translation for part in parts for command in part]


def test_an_arm_that_a_waypoint_leaves_out_holds_its_previous_target_or_else_its_measured_pose(
    transcript: Callable[[], Transcript],
):
    conversation = Conversation(llm_bimanual(model='test', image_size=8))
    parts = decide(conversation, bimanual_observation(right_x=0.01), move_arms({'left': (0.05, 0.3)}))
    np.testing.assert_allclose(right_hand(parts), [[0.01, -0.3, 0.1]] * len(right_hand(parts)))
    decide(conversation, bimanual_observation(left_x=0.05), move_arms({'left': (0.05, 0.3), 'right': (0.02, -0.3)}))
    parts = decide(conversation, bimanual_observation(left_x=0.05, right_x=0.015), move_arms({'left': (0.08, 0.3)}))
    np.testing.assert_allclose(right_hand(parts)[-1], [0.02, -0.3, 0.1])
    observed = [e for e in transcript() if e['event'] == 'observation'][-1]
    assert list(observed['arms']) == [keys.LEFT_ARM, keys.RIGHT_ARM]
    assert observed['arms']['right']['position_m'] == pytest.approx([0.015, -0.3, 0.1])
    assert observed['arms']['right']['previous_target']['x'] == pytest.approx(0.02)
    assert observed['cameras'] == [keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE]
    accepted = [e for e in transcript() if e['event'] == 'accepted'][-1]
    assert [(w['left']['x'], w['right']['x']) for w in accepted['waypoints']] == [(0.08, 0.02)]


@pytest.mark.parametrize('arm', [None, keys.LEFT_ARM])
def test_an_observation_reports_the_remaining_rotation_and_its_twist_about_hand_z(
    arm: str | None, transcript: Callable[[], Transcript]
):
    tilt = geom.Rotation.from_euler([0.0, 1.0, 0.5])
    # The target turns the hand by 0.1 rad about its x axis and by 0.2 rad about its z axis.
    turned = Waypoint.at(geom.Transform3D([0, 0.3, 0.1], tilt * geom.Rotation.from_euler([0.1, 0, 0.2])), 0)
    if arm is None:
        conversation = Conversation(llm(model='test', image_size=8))
        obs, path = observation(), [turned.model_dump()]
    else:
        conversation = Conversation(llm_bimanual(model='test', image_size=8))
        obs, path = bimanual_observation(), [{arm: turned.model_dump()}]
    pose_key = f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}'
    obs[pose_key] = np.array([0, 0.3, 0.1, *tilt.as_quat])
    call = ToolCallPart(Tool.MOVE_PATH.value, {'waypoints': path, 'note': 'Turn.'}, tool_call_id='turn')
    decide(conversation, obs, ModelResponse([call]))
    conversation.request(obs, 0)
    observed = [e for e in transcript() if e['event'] == 'observation'][-1]
    hand = observed if arm is None else observed['arms'][arm]
    assert hand['remaining_rotation_rad'] == pytest.approx(2 * np.arccos(np.cos(0.05) * np.cos(0.1)))
    assert hand['remaining_twist_rad'] == pytest.approx(0.2)
    if arm is not None:
        held = observed['arms'][keys.RIGHT_ARM]
        assert (held['remaining_rotation_rad'], held['remaining_twist_rad']) == pytest.approx((0, 0))


@pytest.mark.parametrize('mode', [None, DROID_IMPEDANCE])
def test_every_arm_command_of_a_path_and_its_gripper_hold_carries_the_control_mode(mode):
    policy = llm_bimanual(model='test', control_mode=mode)
    path = move_arms({'left': (0.01, 0.3), 'right': (0.01, -0.3)}, {'left': (0.02, 0.3)})
    for waypoint in path.parts[0].args['waypoints']:
        waypoint['left']['gripper'] = 1
    parts = decide(Conversation(policy), bimanual_observation(), path)
    channels = [keys.arm_channel(keys.ROBOT_COMMAND, arm) for arm in keys.BIMANUAL_ARMS]
    assert len(parts) == 3
    assert all(command[channel].mode == mode for part in parts for command in part for channel in channels)
    assert parts[-1][-1][keys.arm_channel(keys.TARGET_GRIP, 'left')] == 1


def test_a_path_with_an_unknown_arm_is_rejected(transcript: Callable[[], Transcript]):
    conversation = Conversation(llm_bimanual(model='test', image_size=8))
    conversation.request(bimanual_observation(), 0)
    assert conversation.respond(move_arms({'left': (0.0, 0.3), 'middle': (0.0, 0.0)})) is None
    (rejected,) = [e for e in transcript() if e['event'] == 'rejected']
    assert "Unknown arms ['middle']" in rejected['reason']


def hands_at(obs, positions: dict[str, tuple[float, float]]):
    for arm, (x, y) in positions.items():
        obs[f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}'][:2] = [x, y]
    return obs


@pytest.mark.parametrize(
    'start,path,accepted',
    [
        ({'left': (0.0, 0.3), 'right': (0.0, -0.3)}, {'left': (0.0, 0.05), 'right': (0.0, -0.03)}, False),
        ({'left': (0.0, 0.3), 'right': (0.0, -0.3)}, {'left': (0.0, 0.15), 'right': (0.0, -0.15)}, True),
        ({'left': (0.0, 0.04), 'right': (0.0, -0.04)}, {'left': (0.0, 0.3), 'right': (0.0, -0.3)}, True),
        ({'left': (0.054, 0.042), 'right': (0.094, -0.042)}, {'left': (0.004, 0.042), 'right': (0.044, -0.042)}, True),
        ({'left': (0.0, 0.04), 'right': (0.0, -0.04)}, {'left': (0.0, 0.03), 'right': (0.0, -0.03)}, False),
        ({'left': (0.0, 0.04), 'right': (0.0, -0.04)}, {'left': (0.0, 0.04), 'right': (0.0, -0.039995)}, False),
    ],
)
def test_a_path_that_brings_hands_closer_than_the_limit_or_than_they_start_plays_nothing(
    start: dict[str, tuple[float, float]],
    path: dict[str, tuple[float, float]],
    accepted: bool,
    transcript: Callable[[], Transcript],
):
    conversation = Conversation(llm_bimanual(model='test', image_size=8))
    obs = hands_at(bimanual_observation(), start)
    parts = decide(conversation, obs, move_arms(path))
    rejected = [e for e in transcript() if e['event'] == 'rejected']
    assert (parts != [[]]) is accepted
    assert (not rejected) is accepted
    if not accepted:
        assert 'Rejected: The path brings hands left and right' in str(conversation.request(obs, 1))


@pytest.mark.parametrize(
    'y,target,measured,path',
    [
        (0.04, {}, {'left': (0.0, 0.0405)}, {'right': (0.0, -0.04)}),
        (0.04, {}, {'left': (0.0, 0.0395)}, {'left': (0.0, 0.0395), 'right': (0.0, -0.04)}),
        (0.04, {'left': (-0.002, 0.04)}, {'left': (0.002, 0.04)}, {'left': (0.028, 0.04), 'right': (0.03, -0.04)}),
        (
            0.01,
            {'left': (-0.002, 0.01), 'right': (0.002, -0.01)},
            {'left': (0.002, 0.01), 'right': (-0.002, -0.01)},
            {'left': (0.028, 0.01), 'right': (0.032, -0.01)},
        ),
    ],
)
def test_hands_inside_the_limit_can_keep_their_gap_while_a_hand_trails_its_target(y, target, measured, path):
    conversation = Conversation(llm_bimanual(model='test', image_size=8))
    close = {'left': (0.0, y), 'right': (0.0, -y)}
    assert decide(conversation, hands_at(bimanual_observation(), close), move_arms(close | target)) != [[]]
    off = hands_at(bimanual_observation(), close | measured)
    assert decide(conversation, off, move_arms(path)) != [[]]


@pytest.mark.parametrize('arm,x', [('left', -0.003), ('right', 0.003)])
@pytest.mark.parametrize('max_tracking_error,accepted', [(0.0061, True), (0.0059, False)])
def test_hands_come_closer_than_both_of_their_gaps_only_within_the_tracking_error(
    arm: str, x: float, max_tracking_error: float, accepted: bool, transcript: Callable[[], Transcript]
):
    policy = llm_bimanual(model='test', image_size=8, max_tracking_error=max_tracking_error)
    conversation = Conversation(policy)
    close = {'left': (0.0, 0.04), 'right': (0.0, -0.04)}
    y = close[arm][1]
    assert decide(conversation, hands_at(bimanual_observation(), close), move_arms({arm: (x, y)})) != [[]]
    off = hands_at(bimanual_observation(), close | {arm: (-x, y)})
    assert (decide(conversation, off, move_arms({'left': (0.027, 0.04), 'right': (0.03, -0.04)})) != [[]]) is accepted
    assert f'within {max_tracking_error} m of its previous target' in str(conversation.request(off, 2))
    reasons = [e['reason'] for e in transcript() if e['event'] == 'rejected']
    assert reasons == (
        []
        if accepted
        else [
            'The path brings hands left and right 0.0800 m apart. They are 0.0801 m apart, and their previous '
            f'targets are 0.0801 m apart. Hand {arm} is more than {max_tracking_error} m off its previous target'
        ]
    )


@pytest.mark.parametrize(
    'y,measured,path,reason',
    [
        (
            0.04,
            {'left': (0.0, 0.0405)},
            {'right': (0.0, -0.03)},
            '0.0700 m apart. They are 0.0805 m apart, and their previous targets are 0.0800 m apart',
        ),
        (
            0.04,
            {'left': (0.0, 0.07)},
            {'right': (0.0, -0.03)},
            '0.0700 m apart. They are 0.1100 m apart, and their previous targets are 0.0800 m apart',
        ),
        (
            0.06,
            {'left': (0.0, 0.02)},
            {'right': (0.0, 0.0)},
            '0.0600 m apart. They are 0.0800 m apart, and their previous targets are 0.1200 m apart',
        ),
        (
            0.05,
            {'left': (0.1, -0.05)},
            {'left': (0.0995, -0.05)},
            '0.0995 m apart. Keep them at least 0.1000 m apart. Hand left is more than 0.005 m off its previous target',
        ),
    ],
)
def test_hands_off_their_targets_may_not_come_closer_than_the_limit_or_both_of_their_gaps(
    y: float,
    measured: dict[str, tuple[float, float]],
    path: dict[str, tuple[float, float]],
    reason: str,
    transcript: Callable[[], Transcript],
):
    conversation = Conversation(llm_bimanual(model='test', image_size=8))
    targets = {'left': (0.0, y), 'right': (0.0, -y)}
    assert decide(conversation, hands_at(bimanual_observation(), targets), move_arms(targets)) != [[]]
    off = hands_at(bimanual_observation(), targets | measured)
    assert decide(conversation, off, move_arms(path)) == [[]]
    (rejected,) = [e for e in transcript() if e['event'] == 'rejected']
    assert rejected['reason'] == f'The path brings hands left and right {reason}'


def test_a_rejected_path_leaves_the_held_targets_as_they_were(transcript: Callable[[], Transcript]):
    conversation = Conversation(llm_bimanual(model='test', image_size=8))
    obs = bimanual_observation()
    decide(conversation, obs, move_arms({'left': (0.0, 0.15), 'right': (0.0, -0.15)}))
    assert decide(conversation, obs, move_arms({'left': (0.0, 0.05), 'right': (0.0, -0.03)})) == [[]]
    parts = decide(conversation, obs, move_arms({'right': (0.01, -0.15)}))
    left = keys.arm_channel(keys.ROBOT_COMMAND, keys.LEFT_ARM)
    np.testing.assert_allclose(parts[-1][-1][left].pose.translation, [0.0, 0.15, 0.1])
    observed = [e for e in transcript() if e['event'] == 'observation'][-1]
    assert observed['arms']['left']['previous_target']['y'] == pytest.approx(0.15)


def test_each_pair_of_hands_keeps_its_own_distance(transcript: Callable[[], Transcript]):
    policy = LLMPolicy(Endpoint('test'), Motion(), arms=('a', 'b', 'c'), camera_keys=(keys.EXTERIOR_IMAGE,))
    conversation = Conversation(policy)
    obs = {
        **{
            f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}': np.array([0, y, 0.1, 1, 0, 0, 0])
            for arm, y in (('a', 0.01), ('b', -0.01), ('c', 0.3))
        },
        **{keys.arm_channel(keys.GRIP, arm): 0.0 for arm in 'abc'},
        keys.TASK: 'Pass the cube.',
        keys.EXTERIOR_IMAGE: np.zeros((10, 20, 3), dtype=np.uint8),
    }
    assert decide(conversation, obs, move_arms({'c': (0.0, 0.04)})) == [[]]
    (rejected,) = [e for e in transcript() if e['event'] == 'rejected']
    assert 'hands a and c' in rejected['reason']


def test_an_arm_off_its_target_keeps_the_relief_of_a_pair_it_is_not_in():
    policy = LLMPolicy(Endpoint('test'), Motion(), arms=('a', 'b', 'c'), camera_keys=(keys.EXTERIOR_IMAGE,))
    conversation = Conversation(policy)

    def obs(positions):
        return {
            **{
                f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}': np.array([x, y, 0.1, 1, 0, 0, 0])
                for arm, (x, y) in positions.items()
            },
            **{keys.arm_channel(keys.GRIP, arm): 0.0 for arm in 'abc'},
            keys.TASK: 'Pass the cube.',
            keys.EXTERIOR_IMAGE: np.zeros((10, 20, 3), dtype=np.uint8),
        }

    start = {'a': (0.0, 0.01), 'b': (0.0, -0.01), 'c': (0.0, 0.3)}
    assert decide(conversation, obs(start), move_arms({'a': (-0.002, 0.01), 'b': (0.002, -0.01)})) != [[]]
    off = obs({'a': (0.002, 0.01), 'b': (-0.002, -0.01), 'c': (0.05, 0.3)})
    assert decide(conversation, off, move_arms({'a': (0.028, 0.01), 'b': (0.032, -0.01)})) != [[]]


def test_named_arms_get_the_arm_path_and_their_names_and_one_arm_keeps_its_own(model):
    requests, replies = model
    replies.extend([finish(), finish()])
    for policy, obs in [(llm_bimanual(model='test'), bimanual_observation()), (llm(model='test'), observation())]:
        with execution(policy) as episode:
            episode.complete(obs)
    (named, named_tools), (one, one_tools) = requests
    schemas = {tool.name: tool.parameters_json_schema for tool in named_tools}
    assert schemas[Tool.MOVE_PATH.value] == MoveArmsPath.model_json_schema()
    assert {t.name: t.parameters_json_schema for t in one_tools}[Tool.MOVE_PATH.value] == MovePath.model_json_schema()
    for fact in (*keys.BIMANUAL_ARMS, '0.1 m', '0.005 m'):
        assert fact in str(named[0])
        assert fact not in str(one[0])


@pytest.mark.parametrize(
    'change',
    [
        {'arms': ()},
        {'arms': ('left', 'left')},
        {'arms': (None, 'left')},
        {'arms': ('',)},
        {'arms': ('a.b',)},
        {'arms': (1,)},
    ],
)
def test_arms_are_one_arm_or_distinct_names(change):
    with pytest.raises(ValueError, match='arms'):
        LLMPolicy(Endpoint('test'), Motion(), **change)
    assert LLMPolicy(Endpoint('test'), Motion()).arms == keys.ONE_ARM


@pytest.mark.parametrize(
    'change',
    [
        {'min_hand_distance': 0},
        {'min_hand_distance': np.inf},
        {'max_tracking_error': -0.001},
        {'max_tracking_error': np.inf},
        {'max_tracking_error': 0.1},
    ],
)
def test_the_hand_distance_and_the_tracking_error_are_checked(change):
    with pytest.raises(ValueError, match=next(iter(change))):
        LLMPolicy(Endpoint('test'), Motion(), arms=keys.BIMANUAL_ARMS, **change)
    assert LLMPolicy(Endpoint('test'), Motion(), arms=keys.BIMANUAL_ARMS, max_tracking_error=0).max_tracking_error == 0
