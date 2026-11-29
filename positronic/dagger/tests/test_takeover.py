import json
import re
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from positronic_model_server.websocket_wire import ServedUnixSocket
from positronic_wire.wire import SESSION_PATH, UnixSocketAddress

from positronic.dagger.keys import (
    CONTROL,
    CONTROL_EVENT,
    CONTROL_GRIP,
    CONTROL_SOURCE,
    CONTROL_USES,
    HELPER_HAND_BACK,
    HELPER_TAKE_OVER,
    POLICY,
    SHADOW,
    TELEOPERATOR,
)
from positronic.dagger.takeover import Event, EventKind, StepLimit, Takeover, decode_uses, encode_uses, helper_commands
from positronic.dagger.teleoperator import Teleoperator
from positronic.dataset.serializers import Serializers
from positronic.drivers.roboarm.command import CartesianDelta, CartesianPosition, JointDelta, JointPosition
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, ee_frames_entry
from positronic.drivers.webxr import RIGHT, ControllerButtons
from positronic.eval import InferenceCharge
from positronic.geom import Rotation, Transform3D
from positronic.keys import (
    EE_POSE,
    EE_POSE_SUFFIX,
    GRIP,
    JOINTS_SUFFIX,
    POSE_SUFFIX,
    ROBOT_COMMAND,
    ROBOT_STATE,
    TARGET_EE_POSE,
    TARGET_GRIP,
    TASK,
)
from positronic.policy.base import Policy, PolicyEnd, Step
from positronic.policy.codecs import PolicyCommandError
from positronic.policy.executor import Executor
from positronic.policy.keys import LICENSE, SERVER, TYPE
from positronic.policy.remote import RemotePolicy
from positronic.teleop.protocol import session_query
from positronic.teleop.service import Button, Phase, TeleopService

MOTOR = 'motor'
SERIALIZERS = {MOTOR: None, ROBOT_COMMAND: Serializers.robot_command}
POLICY_COMMANDS = {MOTOR: 1}
HELPER_COMMANDS = {MOTOR: 2}
SHADOW_MOTOR = f'{SHADOW}.{POLICY}.{MOTOR}'
TAKE_OVER = Event(kind=EventKind.SWITCH, from_=POLICY, to=TELEOPERATOR, cause=HELPER_TAKE_OVER)
HAND_BACK = Event(kind=EventKind.SWITCH, from_=TELEOPERATOR, to=POLICY, cause=HELPER_HAND_BACK)
RIG_FRAMES = {signal: EEFrame(site=GRIPPER_SITE) for signal in (EE_POSE, TARGET_EE_POSE)}


class Source(Policy):
    """A source whose ``i``-th step has the commands ``elements[i]``, or the last element after them, and the outputs
    ``outputs``. It keeps each observation, asks for the next call ``period_ns`` later, and records its close. Its run
    returns ``PolicyEnd.COMPLETE`` at the call ``returns_at``."""

    def __init__(
        self,
        elements: Sequence[dict[str, Any]],
        *,
        period_ns: int = 100,
        meta: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        returns_at: int | None = None,
    ):
        self.elements = elements
        self.period_ns = period_ns
        self._meta = meta or {}
        self.outputs = outputs or {}
        self.returns_at = returns_at
        self.observations: list[Any] = []
        self.closed = False

    def meta(self):
        return self._meta

    def run(self, runtime):
        try:
            obs = yield
            call = 0
            while call != self.returns_at:
                self.observations.append(obs)
                element = self.elements[min(call, len(self.elements) - 1)]
                obs = yield Step(element, runtime.time_ns + self.period_ns, outputs=self.outputs)
                call += 1
            return PolicyEnd.COMPLETE
        finally:
            self.closed = True


def _element(take_over: int | None = None, hand_back: int | None = None, **commands: Any) -> dict[str, Any]:
    return {**(commands or HELPER_COMMANDS), HELPER_TAKE_OVER: take_over, HELPER_HAND_BACK: hand_back}


def _steps(
    helper: Sequence[dict[str, Any]] | Source, policy: Sequence[dict[str, Any]] | Source = (POLICY_COMMANDS,)
) -> list[Step]:
    """The steps of a ``Takeover`` run of ``policy`` and ``helper``, one for each element of the helper."""
    helper = helper if isinstance(helper, Source) else Source(helper)
    policy = policy if isinstance(policy, Source) else Source(policy)
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(Takeover(policy, helper, SERIALIZERS))
    steps = []
    try:
        for call in range(len(helper.elements)):
            step = run.send({'position': call})
            assert step is not None
            steps.append(step)
    finally:
        runtime.close()
        run.close()
    return steps


def _sources(steps: list[Step]) -> list[str | None]:
    """The ``CONTROL_SOURCE`` output of each of ``steps``, or ``None`` for a step that leaves it out."""
    return [step.outputs.get(CONTROL_SOURCE) for step in steps]


def _events(steps: list[Step]) -> list[Event | None]:
    return [
        Event.model_validate_json(step.outputs[CONTROL_EVENT]) if CONTROL_EVENT in step.outputs else None
        for step in steps
    ]


def test_the_policy_drives_from_the_start_and_the_outputs_have_no_shadow_action():
    [step] = _steps([_element()])
    assert step.commands == POLICY_COMMANDS
    assert step.outputs == {CONTROL_SOURCE: POLICY, CONTROL_USES: encode_uses(frozenset({POLICY}))}


def test_take_over_gives_the_rig_the_helper_commands_in_the_step_of_the_press_and_shadows_the_policy():
    _, step = _steps([_element(), _element(take_over=5)])
    assert step.commands == HELPER_COMMANDS
    assert step.outputs == {
        CONTROL_SOURCE: TELEOPERATOR,
        CONTROL_USES: encode_uses(frozenset({TELEOPERATOR})),
        CONTROL_EVENT: TAKE_OVER.encode(),
        SHADOW_MOTOR: 1,
    }


def test_hand_back_gives_the_rig_back_to_the_policy_in_the_step_of_the_press():
    *_, step = _steps([_element(), _element(take_over=5), _element(take_over=5, hand_back=9)])
    assert step.commands == POLICY_COMMANDS
    assert step.outputs == {
        CONTROL_SOURCE: POLICY,
        CONTROL_USES: encode_uses(frozenset({POLICY})),
        CONTROL_EVENT: HAND_BACK.encode(),
    }


def test_a_control_value_goes_in_the_outputs_once_and_again_only_when_it_changes():
    steps = _steps([_element(), _element(), _element(take_over=5), _element(take_over=5), _element(5, 9)])
    assert _sources(steps) == [POLICY, None, TELEOPERATOR, None, POLICY]
    assert [step.outputs.get(CONTROL_USES) for step in steps] == [
        encode_uses(frozenset({POLICY})),
        None,
        encode_uses(frozenset({TELEOPERATOR})),
        None,
        encode_uses(frozenset({POLICY})),
    ]
    assert _events(steps) == [None, None, TAKE_OVER, None, HAND_BACK]


def test_the_presses_of_the_first_element_are_not_new():
    first, later = _steps([_element(take_over=5), _element(take_over=5)])
    assert first.commands == later.commands == POLICY_COMMANDS
    assert _events([first, later]) == [None, None]


@pytest.mark.parametrize('first', [{}, HELPER_COMMANDS], ids=['no element', 'no press field'])
def test_when_the_first_element_has_no_press_field_the_first_later_press_is_new(first):
    _, step = _steps([first, _element(take_over=5)])
    assert step.commands == HELPER_COMMANDS
    assert _events([step]) == [TAKE_OVER]


def test_an_element_with_no_press_field_keeps_the_last_presses():
    steps = _steps([_element(take_over=5), HELPER_COMMANDS, _element(take_over=5), {}, _element(take_over=7)])
    assert [step.commands for step in steps] == [POLICY_COMMANDS] * 4 + [HELPER_COMMANDS]


def test_while_the_helper_drives_a_step_with_no_element_gives_the_rig_the_commands_of_the_newest_element():
    *_, step = _steps([_element(), _element(take_over=5), {}])
    assert step.commands == HELPER_COMMANDS
    assert CONTROL_EVENT not in step.outputs
    assert step.outputs[SHADOW_MOTOR] == 1


def test_a_step_with_no_element_repeats_the_absolute_targets_of_the_newest_element_but_not_its_deltas():
    delta = JointDelta(velocities=np.ones(7))
    newest = {**_element(take_over=5), ROBOT_COMMAND: delta}
    _, sent, repeated = _steps([_element(), newest, {}])
    assert sent.commands == {MOTOR: 2, ROBOT_COMMAND: delta}
    assert repeated.commands == {MOTOR: 2}


def test_while_the_helper_drives_an_element_with_only_press_fields_gives_the_rig_no_commands():
    *_, step = _steps([_element(), _element(take_over=5), {HELPER_TAKE_OVER: 5}, {}])
    assert step.commands == {}


def test_a_press_for_the_source_that_drives_switches_nothing():
    steps = _steps([_element(), _element(hand_back=3), _element(take_over=5, hand_back=3), _element(6, 3)])
    assert [step.commands for step in steps] == [POLICY_COMMANDS, POLICY_COMMANDS, HELPER_COMMANDS, HELPER_COMMANDS]
    assert _events(steps) == [None, None, TAKE_OVER, None]


@pytest.mark.parametrize(
    'take_over, hand_back, commands', [(5, 9, POLICY_COMMANDS), (9, 5, HELPER_COMMANDS), (5, 5, POLICY_COMMANDS)]
)
def test_when_both_presses_are_new_the_later_press_wins_and_at_one_time_hand_back_wins(take_over, hand_back, commands):
    _, step = _steps([_element(), _element(take_over, hand_back)])
    assert step.commands == commands


def test_the_policy_with_no_commands_has_no_shadow_action():
    _, step = _steps([_element(), _element(take_over=5)], policy=[{}])
    assert not any(name.startswith(f'{SHADOW}.') for name in step.outputs)


@pytest.mark.parametrize('press', [1.5, '5', True])
def test_a_press_that_is_not_a_time_fails_the_step(press):
    with pytest.raises(PolicyCommandError, match='press fields'):
        _steps([{HELPER_TAKE_OVER: press}])


def test_a_shadow_action_goes_through_the_serializer_of_its_channel():
    pose = Transform3D(translation=np.array([0.1, 0.2, 0.3]))
    policy = [{ROBOT_COMMAND: CartesianPosition(pose), MOTOR: 0.5}]
    _, step = _steps([_element(), _element(take_over=5)], policy=policy)
    shadow = {name: value for name, value in step.outputs.items() if name.startswith(f'{SHADOW}.')}
    assert shadow.keys() == {f'{SHADOW}.{POLICY}.{ROBOT_COMMAND}', SHADOW_MOTOR}
    np.testing.assert_allclose(
        shadow[f'{SHADOW}.{POLICY}.{ROBOT_COMMAND}'][POSE_SUFFIX], Serializers.transform_3d(pose)
    )
    assert shadow[SHADOW_MOTOR] == 0.5


@pytest.mark.parametrize(
    ('source', 'policy', 'helper'),
    [(POLICY, [{'wheels': 1.0}], [_element()]), (TELEOPERATOR, [POLICY_COMMANDS], [_element(wheels=1.0)])],
)
def test_a_command_on_a_channel_that_the_embodiment_does_not_take_fails_the_first_step_whoever_drives(
    source, policy, helper
):
    with pytest.raises(PolicyCommandError, match=f"The {source} commands \\['wheels'\\]"):
        _steps(helper, policy=policy)


def test_the_helper_gets_the_control_observation_and_the_policy_does_not():
    policy, helper = Source([POLICY_COMMANDS]), Source([_element(), _element(), _element(take_over=5), _element()])
    _steps(helper, policy)
    assert all(CONTROL not in obs for obs in policy.observations)
    assert [obs['position'] for obs in helper.observations] == [0, 1, 2, 3]
    switch = {'kind': EventKind.SWITCH, 'from': POLICY, 'to': TELEOPERATOR, 'cause': HELPER_TAKE_OVER}
    assert [obs[CONTROL] for obs in helper.observations] == [
        {'source': POLICY, 'event': None},
        {'source': POLICY, 'event': None},
        {'source': POLICY, 'event': None},
        {'source': TELEOPERATOR, 'event': switch},
    ]


def test_a_step_comes_at_the_earlier_wake_up_time_of_the_policy_and_the_helper():
    [step] = _steps(Source([_element()], period_ns=20), Source([POLICY_COMMANDS], period_ns=30))
    assert step.resume_at_ns == 20
    [step] = _steps(Source([_element()], period_ns=50), Source([POLICY_COMMANDS], period_ns=30))
    assert step.resume_at_ns == 30


def test_the_outputs_of_the_policy_and_the_helper_pass_on_beside_the_control_record():
    policy, helper = Source([POLICY_COMMANDS], outputs={'policy.probe': 1}), Source([_element()], outputs={'expert': 2})
    [step] = _steps(helper, policy)
    assert step.outputs['policy.probe'] == 1
    assert step.outputs['expert'] == 2
    assert step.outputs[CONTROL_SOURCE] == POLICY


def test_an_output_of_the_policy_or_the_helper_that_another_source_also_names_fails_the_step():
    policy = Source([POLICY_COMMANDS], outputs={'probe': 1})
    with pytest.raises(PolicyCommandError, match=re.escape("['probe']")):
        _steps(Source([_element()], outputs={'probe': 2}), policy)
    with pytest.raises(PolicyCommandError, match=re.escape(f"['{CONTROL_SOURCE}']")):
        _steps(Source([_element()]), Source([POLICY_COMMANDS], outputs={CONTROL_SOURCE: 'mine'}))


class _SetsMetadata(Source):
    """A ``Source`` that sets the episode metadata ``metadata`` as it starts, as a remote run does."""

    def __init__(self, elements: Sequence[dict[str, Any]], metadata: dict[str, Any]):
        super().__init__(elements)
        self.metadata = metadata

    def run(self, runtime):
        for name, value in self.metadata.items():
            runtime.set_metadata(name, value)
        return (yield from super().run(runtime))


def test_the_episode_metadata_of_the_helper_goes_under_its_name_and_leaves_that_of_the_policy():
    policy = _SetsMetadata([POLICY_COMMANDS], {SERVER: {LICENSE: 'apache-2.0'}})
    helper = _SetsMetadata([_element()], {SERVER: {LICENSE: 'internal'}})
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(Takeover(policy, helper, SERIALIZERS))
    run.close()
    runtime.close()

    assert runtime.metadata_snapshot() == {
        SERVER: {LICENSE: 'apache-2.0'},
        f'{TELEOPERATOR}.{SERVER}': {LICENSE: 'internal'},
    }


def _run_frames(policy: dict[str, EEFrame], helper: dict[str, EEFrame]) -> dict[str, Any]:
    """The episode metadata of a ``Takeover`` whose policy and helper state ``policy`` and ``helper`` as they run."""
    policy_source = _SetsMetadata([POLICY_COMMANDS], ee_frames_entry(policy) if policy else {})
    helper_source = _SetsMetadata([_element()], ee_frames_entry(helper) if helper else {})
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    try:
        runtime.start(Takeover(policy_source, helper_source, SERIALIZERS)).close()
    finally:
        runtime.close()
    return runtime.metadata_snapshot()


def test_the_frames_that_the_policy_and_the_helper_state_as_they_run_go_in_one_entry_of_the_episode():
    policy, helper = {EE_POSE: RIG_FRAMES[EE_POSE]}, {TARGET_EE_POSE: RIG_FRAMES[TARGET_EE_POSE]}
    assert _run_frames(policy, helper) == ee_frames_entry(RIG_FRAMES)
    assert _run_frames({}, RIG_FRAMES) == ee_frames_entry(RIG_FRAMES)
    assert _run_frames(RIG_FRAMES, {}) == ee_frames_entry(RIG_FRAMES)


def test_a_policy_and_a_helper_that_state_different_frames_of_one_pose_as_they_run_are_refused():
    other = {EE_POSE: EEFrame(site='wrist')}
    with pytest.raises(ValueError, match=f'different {EE_FRAMES} for \\[{EE_POSE!r}\\] as they run'):
        _run_frames(RIG_FRAMES, other)


class _FailsToClose(Source):
    def run(self, runtime):
        try:
            return (yield from super().run(runtime))
        finally:
            raise RuntimeError('the helper failed to close')


def test_the_policy_run_closes_when_the_helper_run_fails_to_close():
    policy = Source([POLICY_COMMANDS])
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(Takeover(policy, _FailsToClose([_element()]), SERIALIZERS))
    run.send({})
    with pytest.raises(RuntimeError, match='failed to close'):
        run.close()
    runtime.close()
    assert policy.closed


def test_a_policy_run_that_returns_ends_the_takeover_with_its_end_and_closes_both_runs():
    policy, helper = Source([POLICY_COMMANDS], returns_at=1), Source([_element()])
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(Takeover(policy, helper, SERIALIZERS))
    run.send({})
    with pytest.raises(StopIteration) as end:
        run.send({})
    runtime.close()
    assert end.value.value is PolicyEnd.COMPLETE
    assert policy.closed and helper.closed


def test_a_helper_run_that_returns_fails_the_takeover():
    with pytest.raises(ValueError, match='The helper run returned'):
        _steps(Source([_element()] * 3, returns_at=2))


def test_the_metadata_is_the_policy_metadata_with_the_helper_under_its_name_and_the_frames_of_both():
    policy = Source([POLICY_COMMANDS], meta={TYPE: 'remote', LICENSE: 'apache-2.0'})
    helper = Source([_element()], meta={TYPE: 'expert', LICENSE: 'internal', **ee_frames_entry(RIG_FRAMES)})
    assert Takeover(policy, helper, SERIALIZERS).meta() == {
        TYPE: 'remote',
        LICENSE: 'apache-2.0',
        TELEOPERATOR: helper.meta(),
        **ee_frames_entry(RIG_FRAMES),
    }
    assert EE_FRAMES not in Takeover(Source([{}]), Source([{}]), SERIALIZERS).meta()


def test_a_takeover_with_a_person_as_the_helper_is_real_time():
    assert Takeover(Source([POLICY_COMMANDS]), Teleoperator(Source([{}]), 'cc-by-4.0'), SERIALIZERS).real_time
    assert not Takeover(Source([POLICY_COMMANDS]), Source([{}]), SERIALIZERS).real_time


def test_a_policy_and_a_helper_that_state_different_frames_of_one_pose_are_refused():
    offset = Transform3D(translation=np.array([0.0, 0.0, 0.1]))
    policy = Source([{}], meta=ee_frames_entry({EE_POSE: EEFrame(site=GRIPPER_SITE, offset=offset)}))
    helper = Source([{}], meta=ee_frames_entry(RIG_FRAMES))
    with pytest.raises(ValueError, match=f'different {EE_FRAMES}'):
        Takeover(policy, helper, SERIALIZERS).meta()


def test_the_commands_of_an_element_leave_out_the_press_fields():
    assert helper_commands(_element(take_over=5)) == HELPER_COMMANDS


def test_an_event_encodes_as_one_json_object_with_only_the_parts_that_it_has():
    assert json.loads(TAKE_OVER.encode()) == {
        'kind': EventKind.SWITCH,
        'from': POLICY,
        'to': TELEOPERATOR,
        'cause': HELPER_TAKE_OVER,
    }
    assert json.loads(Event(kind=EventKind.SWITCH).encode()) == {'kind': EventKind.SWITCH}
    assert Event.model_validate_json(TAKE_OVER.encode()) == TAKE_OVER


def test_the_uses_encode_as_one_sorted_json_list_and_decode_back():
    uses = frozenset({TELEOPERATOR, POLICY})
    assert json.loads(encode_uses(uses)) == [POLICY, TELEOPERATOR]
    assert decode_uses(encode_uses(uses)) == uses


def _send(run, obs: dict[str, Any]) -> Step:
    step = run.send(obs)
    assert step is not None
    return step


def test_the_teleoperator_gives_the_elements_of_its_console_and_the_takeover_switches_on_their_presses():
    console = Source([{MOTOR: 50}, _element(3, motor=60), {}, _element(3, 9, motor=70)])
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(Takeover(Source([POLICY_COMMANDS]), Teleoperator(console, 'cc-by-4.0'), SERIALIZERS))
    try:
        steps = [_send(run, {}) for _ in console.elements]
    finally:
        runtime.close()
        run.close()
    assert [step.commands for step in steps] == [POLICY_COMMANDS, {MOTOR: 60}, {MOTOR: 60}, POLICY_COMMANDS]
    assert console.observations[0][CONTROL] == {'source': POLICY, 'event': None}


def test_the_teleoperator_states_its_license_and_the_frames_of_its_console_as_a_policy_does():
    framed = Source([{}], meta={TYPE: 'remote', **ee_frames_entry(RIG_FRAMES)})
    assert Teleoperator(framed, 'cc-by-4.0').meta() == {
        TYPE: TELEOPERATOR,
        LICENSE: 'cc-by-4.0',
        **ee_frames_entry(RIG_FRAMES),
    }
    assert Teleoperator(Source([{}]), 'cc-by-4.0').meta() == {TYPE: TELEOPERATOR, LICENSE: 'cc-by-4.0'}


def test_the_teleoperator_states_the_frames_that_its_console_states_as_it_runs():
    console = _SetsMetadata([_element()], ee_frames_entry(RIG_FRAMES))
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    try:
        runtime.start(Takeover(Source([POLICY_COMMANDS]), Teleoperator(console, 'cc-by-4.0'), SERIALIZERS)).close()
    finally:
        runtime.close()
    assert runtime.metadata_snapshot() == ee_frames_entry(RIG_FRAMES)


def _sample(service: TeleopService, b_presses: int) -> None:
    """Pass one sample of the right controller with B pressed ``b_presses`` times since the page loaded."""
    presses = [0] * (max(Button) + 1)
    presses[Button.B] = b_presses
    buttons = ControllerButtons((0.0,) * len(presses), tuple(presses))
    service.take_sample({RIGHT: Transform3D(np.array([0.1, 0.2, 1.0]), Rotation.identity)}, {RIGHT: buttons})


def test_the_teleop_service_in_a_takeover_session_is_the_console_of_the_teleoperator(socket_path: Path):
    """The policy drives until B on the headset, and then the rig gets the target of the service at the arm pose."""
    arm = Transform3D(np.array([0.4, 0.0, 0.3]), Rotation.from_quat([0.0, 1.0, 0.0, 0.0]))
    obs = {EE_POSE: arm.as_vector(Rotation.Representation.QUAT), GRIP: 0.0, TASK: 'pick up the cube'}
    serializers = {ROBOT_COMMAND: Serializers.robot_command, TARGET_GRIP: None}
    with TeleopService(ServedUnixSocket(socket_path), ready_limit=10.0, silence_limit=60.0, hold_sec=0.2) as service:
        console = RemotePolicy(
            'websocket_unix', UnixSocketAddress(socket_path, SESSION_PATH, session_query(takeover=True))
        )
        takeover = Takeover(Source([{TARGET_GRIP: 1.0}]), Teleoperator(console, 'cc-by-4.0'), serializers)

        def ready() -> None:
            deadline = time.monotonic() + 10
            while service.phase is not Phase.READY_WAIT:
                assert time.monotonic() < deadline, 'the session never waited for Ready'
                time.sleep(0.005)
            _sample(service, 0)
            _sample(service, 1)

        pressing = threading.Thread(target=ready, daemon=True)
        pressing.start()
        runtime = Executor(time.monotonic_ns, simulated=False, charge=InferenceCharge.NONE)
        run = runtime.start(takeover)
        pressing.join()
        try:
            assert _send(run, obs).commands == {TARGET_GRIP: 1.0}
            stated = ee_frames(runtime.metadata_snapshot())
            assert stated and all(frame == EEFrame(site=GRIPPER_SITE) for frame in stated.values())
            assert f'{ROBOT_COMMAND}{POSE_SUFFIX}' in stated
            assert runtime.metadata_snapshot()[f'{TELEOPERATOR}.{SERVER}'][TYPE] == 'teleop'
            for _ in range(5):
                run.send(obs)
            _sample(service, 2)
            deadline = time.monotonic() + 10
            while CONTROL_EVENT not in (step := _send(run, obs)).outputs:
                assert time.monotonic() < deadline, 'the takeover never switched'
                time.sleep(0.005)
            assert Event.model_validate_json(step.outputs[CONTROL_EVENT]) == TAKE_OVER
            np.testing.assert_allclose(step.commands[ROBOT_COMMAND].pose.translation, arm.translation, atol=1e-6)
            # The teleoperator keeps the grip that the policy commanded, not the grip that the rig measures
            assert step.commands[TARGET_GRIP] == 1.0
        finally:
            run.close()
            runtime.close()


LIMIT = StepLimit(joints=0.05, position=0.02, rotation=0.1, grip=0.2)
LIMITED_SERIALIZERS = {ROBOT_COMMAND: Serializers.robot_command, TARGET_GRIP: None}
_Q = f'{ROBOT_STATE}{JOINTS_SUFFIX}'
_POSE = f'{ROBOT_STATE}{EE_POSE_SUFFIX}'


def _joints(*positions: float) -> JointPosition:
    return JointPosition(positions=np.array(positions))


def _held_steps(
    policy: dict[str, Any] | Sequence[dict[str, Any]],
    helper: Sequence[dict[str, Any]],
    observations: Sequence[dict[str, Any]],
) -> list[Step]:
    """The steps of a ``Takeover`` with the step limit ``LIMIT`` on the one arm, one for each element of the helper,
    each with the observation of the same index. ``policy`` gives the commands of each step of the policy, and its
    last ones after them."""
    source = Source([policy] if isinstance(policy, dict) else policy)
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(Takeover(source, Source(helper), LIMITED_SERIALIZERS, {None: LIMIT}))
    try:
        return [_send(run, obs) for obs in observations]
    finally:
        runtime.close()
        run.close()


def _commanded(steps: list[Step]) -> list[np.ndarray]:
    return [np.asarray(step.commands[ROBOT_COMMAND].positions) for step in steps]


def test_after_hand_back_the_rig_keeps_the_last_commands_until_the_policy_is_within_the_step_limit_of_the_arm():
    teleop = _joints(1.0, 1.0)
    helper = [
        _element(robot_command=teleop),
        _element(3, robot_command=teleop),
        {},
        _element(3, 5, robot_command=teleop),
    ]
    helper += [{}, {}]
    at_teleop, near_policy = {_Q: [1.0, 1.0]}, {_Q: [0.03, 0.0]}
    observations = [{_Q: [0.0, 0.0]}, at_teleop, at_teleop, at_teleop, at_teleop, near_policy]
    steps = _held_steps({ROBOT_COMMAND: _joints(0.0, 0.0)}, helper, observations)

    np.testing.assert_allclose(_commanded(steps), [[0, 0], [1, 1], [1, 1], [1, 1], [1, 1], [0, 0]])
    assert _events(steps)[3] == HAND_BACK
    # The source of the record is the source whose commands pass to the rig
    assert _sources(steps) == [POLICY, TELEOPERATOR, None, None, None, POLICY]


def test_a_take_over_at_the_measured_state_of_the_arm_passes_at_once_with_no_hold():
    helper = [_element(robot_command=_joints(0.5, 0.5)), _element(3, robot_command=_joints(0.5, 0.5), target_grip=0.1)]
    observations = [{_Q: [0.5, 0.5], GRIP: 0.0}] * 2
    steps = _held_steps({ROBOT_COMMAND: _joints(0.0, 0.0), TARGET_GRIP: 0.0}, helper, observations)
    np.testing.assert_allclose(_commanded(steps)[1], [0.5, 0.5])
    assert _sources(steps) == [POLICY, TELEOPERATOR]


def test_a_grip_over_the_step_limit_holds_the_rig_after_a_switch():
    helper = [_element(robot_command=_joints(0.0, 0.0)), _element(3, robot_command=_joints(0.0, 0.0), target_grip=1.0)]
    observations = [{_Q: [0.0, 0.0], GRIP: 0.0}] * 2
    steps = _held_steps({ROBOT_COMMAND: _joints(0.0, 0.0), TARGET_GRIP: 0.0}, helper, observations)
    assert steps[1].commands[TARGET_GRIP] == 0.0
    assert _sources(steps) == [POLICY, None]


@pytest.mark.parametrize(
    ('measured', 'passes'),
    [
        (Transform3D(np.array([0.41, 0.0, 0.3])), True),
        (Transform3D(np.array([0.45, 0.0, 0.3])), False),
        (Transform3D(np.array([0.4, 0.0, 0.3]), Rotation.from_euler([0.0, 0.0, 0.2])), False),
    ],
    ids=['within', 'too-far', 'turned-too-far'],
)
def test_a_pose_command_passes_after_a_switch_only_within_the_position_and_the_rotation_limits(measured, passes):
    target = CartesianPosition(pose=Transform3D(np.array([0.4, 0.0, 0.3])))
    helper = [_element(robot_command=target), _element(3, robot_command=target)]
    observations = [{_POSE: measured.as_vector(Rotation.Representation.QUAT)}] * 2
    steps = _held_steps({ROBOT_COMMAND: _joints(0.0, 0.0)}, helper, observations)
    assert isinstance(steps[1].commands[ROBOT_COMMAND], CartesianPosition) is passes


@pytest.mark.parametrize('limit', [0.0, -0.1, float('nan'), float('inf')])
def test_a_step_limit_that_is_not_finite_and_positive_is_refused(limit):
    with pytest.raises(ValueError, match='joints'):
        StepLimit(joints=limit, position=0.02, rotation=0.1, grip=0.2)


def test_the_helper_gets_the_grip_that_the_rig_got_last_or_the_measured_grip_before_the_first_command():
    helper = Source([_element(robot_command=_joints(0.0, 0.0))])
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(Takeover(Source([{TARGET_GRIP: 0.7}]), helper, LIMITED_SERIALIZERS))
    try:
        _send(run, {GRIP: 0.1})
        _send(run, {GRIP: 0.1})
    finally:
        runtime.close()
        run.close()
    assert [obs[CONTROL_GRIP] for obs in helper.observations] == [0.1, 0.7]


def test_a_policy_step_with_no_command_keeps_the_hold_while_the_newest_target_of_the_policy_is_over_the_limit():
    teleop = _joints(1.0, 1.0)
    helper = [_element(robot_command=teleop), _element(3, robot_command=teleop), _element(3, 5, robot_command=teleop)]
    helper += [{}, {}]
    at_teleop, near_policy = {_Q: [1.0, 1.0]}, {_Q: [0.03, 0.0]}
    # After its first step the policy gives no command, as a trajectory player does between waypoints
    steps = _held_steps([{ROBOT_COMMAND: _joints(0.0, 0.0)}, {}], helper, [at_teleop] * 4 + [near_policy])
    np.testing.assert_allclose(_commanded(steps[:4]), [[0, 0], [1, 1], [1, 1], [1, 1]])
    assert ROBOT_COMMAND not in steps[4].commands
    assert _sources(steps) == [POLICY, TELEOPERATOR, None, None, POLICY]


def test_a_take_over_that_keeps_the_grip_that_the_rig_got_last_passes_when_an_object_holds_the_gripper_open():
    joints = _joints(0.0, 0.0)
    helper = [_element(robot_command=joints), _element(3, robot_command=joints, target_grip=1.0)]
    observations = [{_Q: [0.0, 0.0], GRIP: 0.6}] * 2
    steps = _held_steps({ROBOT_COMMAND: joints, TARGET_GRIP: 1.0}, helper, observations)
    assert _sources(steps) == [POLICY, TELEOPERATOR]
    assert steps[1].commands[TARGET_GRIP] == 1.0


def test_the_helper_gets_the_grip_that_the_rig_got_last_after_a_policy_step_with_no_grip_command():
    helper = Source([_element(robot_command=_joints(0.0, 0.0))])
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(Takeover(Source([{TARGET_GRIP: 0.7}, {}]), helper, LIMITED_SERIALIZERS))
    try:
        for _ in range(3):
            _send(run, {GRIP: 0.1})
    finally:
        runtime.close()
        run.close()
    assert [obs[CONTROL_GRIP] for obs in helper.observations] == [0.1, 0.7, 0.7]


@pytest.mark.parametrize(
    ('delta', 'passes'),
    [(JointDelta(velocities=np.array([0.01, 0.0])), True), (JointDelta(velocities=np.array([1.0, 0.0])), False)],
    ids=['small', 'large'],
)
def test_a_delta_command_after_a_switch_passes_only_when_its_size_is_within_the_step_limit(delta, passes):
    teleop = _joints(1.0, 1.0)
    helper = [_element(robot_command=teleop), _element(3, robot_command=teleop), _element(3, 5, robot_command=teleop)]
    steps = _held_steps({ROBOT_COMMAND: delta}, helper, [{_Q: [1.0, 1.0]}] * 3)
    assert isinstance(steps[2].commands[ROBOT_COMMAND], JointDelta) is passes
    assert _sources(steps) == [POLICY, TELEOPERATOR, POLICY if passes else None]


def test_a_pose_delta_in_a_frame_of_its_own_is_checked_by_the_move_of_the_arm_that_it_gives():
    # The frame is 0.1 m from the control point, so its small turn moves the control point about 0.028 m
    delta = CartesianDelta(
        delta=Transform3D(np.array([0.0, -0.019, 0.0]), Rotation.from_euler([0.0, 0.0, 0.09])),
        frame=Transform3D(np.array([0.1, 0.0, 0.0])),
    )
    teleop = CartesianPosition(pose=Transform3D.identity)
    helper = [_element(robot_command=teleop), _element(3, robot_command=teleop), _element(3, 5, robot_command=teleop)]
    observations = [{_POSE: Transform3D.identity.as_vector(Rotation.Representation.QUAT)}] * 3
    steps = _held_steps({ROBOT_COMMAND: delta}, helper, observations)
    assert isinstance(steps[2].commands[ROBOT_COMMAND], CartesianPosition)
    assert _sources(steps) == [POLICY, TELEOPERATOR, None]


def test_a_delta_of_the_policy_in_an_earlier_step_does_not_hold_the_rig_after_hand_back():
    teleop = _joints(1.0, 1.0)
    helper = [_element(robot_command=teleop), _element(3, robot_command=teleop), _element(3, robot_command=teleop)]
    helper += [_element(3, 5, robot_command=teleop)]
    # The policy gives an over-limit delta while the helper drives, and then no command
    policy = [{}, {ROBOT_COMMAND: JointDelta(velocities=np.array([1.0, 0.0]))}, {}]
    steps = _held_steps(policy, helper, [{_Q: [1.0, 1.0]}] * 4)
    assert steps[3].commands == {}
    assert _sources(steps) == [POLICY, TELEOPERATOR, None, POLICY]


def test_a_delta_of_the_helper_in_an_earlier_element_does_not_hold_the_rig_after_take_over():
    delta = JointDelta(velocities=np.array([1.0, 0.0]))
    helper = [{ROBOT_COMMAND: delta, HELPER_TAKE_OVER: None, HELPER_HAND_BACK: None}, {}]
    helper += [{HELPER_TAKE_OVER: 3, HELPER_HAND_BACK: None}]
    steps = _held_steps({ROBOT_COMMAND: _joints(0.0, 0.0)}, helper, [{_Q: [0.0, 0.0]}] * 3)
    assert steps[2].commands == {}
    assert _sources(steps) == [POLICY, None, TELEOPERATOR]
