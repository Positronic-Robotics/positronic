import json
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from positronic_model_server.websocket_wire import ServedUnixSocket
from positronic_wire.wire import SESSION_PATH, UnixSocketAddress

from positronic.dagger.hold import StepLimit, SwitchHold
from positronic.dagger.rounds import RoundZeroPolicy
from positronic.dagger.teleoperator import Teleoperator
from positronic.drivers.roboarm.command import CartesianDelta, CartesianPosition, JointDelta, JointPosition
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, ee_frames_entry
from positronic.drivers.webxr import RIGHT, ControllerButtons
from positronic.eval import InferenceCharge
from positronic.geom import Rotation, Transform3D
from positronic.keys import (
    CONTROL_GRIP,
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
from positronic.policy.control import CONTROL_EVENT, CONTROL_SOURCE, NO_SOURCE
from positronic.policy.dagger import Dagger
from positronic.policy.executor import Executor
from positronic.policy.keys import LICENSE, SERVER, TYPE
from positronic.policy.remote import RemotePolicy
from positronic.teleop.protocol import session_query
from positronic.teleop.service import Button, Phase, TeleopService

CHANNELS = (ROBOT_COMMAND, TARGET_GRIP)
LIMIT = StepLimit(joints=0.05, position=0.02, rotation=0.1, grip=0.2)
RIG_FRAMES = {signal: EEFrame(site=GRIPPER_SITE) for signal in (EE_POSE, TARGET_EE_POSE)}
# The frames that the sources of ``_held_steps`` state, so that each of them can send a pose command
POSE_FRAMES = ee_frames_entry(RIG_FRAMES)
_Q = f'{ROBOT_STATE}{JOINTS_SUFFIX}'
_POSE = f'{ROBOT_STATE}{EE_POSE_SUFFIX}'
B, M = Dagger.Role.BASE, Dagger.Role.MANAGER
# The cause of a hold of joints that are 1 rad from the command
_FAR = f'a joint of {ROBOT_STATE} is 1.000 rad from its command'


class Source(Policy):
    """A source whose ``i``-th step has the commands ``elements[i]``, or the last element after them. It keeps each
    observation, asks for the next call ``period_ns`` later, and records its close. Its run returns ``end`` at the call
    ``returns_at``."""

    def __init__(
        self,
        elements: Sequence[dict[str, Any]],
        *,
        period_ns: int = 100,
        meta: dict[str, Any] | None = None,
        returns_at: int | None = None,
        end: PolicyEnd = PolicyEnd.COMPLETE,
    ):
        self.elements = elements
        self.period_ns = period_ns
        self._meta = meta or {}
        self.returns_at = returns_at
        self.end = end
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
                obs = yield Step(element, runtime.time_ns + self.period_ns)
                call += 1
            return self.end
        finally:
            self.closed = True


class _SetsMetadata(Source):
    """A ``Source`` that sets the episode metadata ``metadata`` as it starts, as a remote run does."""

    def __init__(self, elements: Sequence[dict[str, Any]], metadata: dict[str, Any]):
        super().__init__(elements)
        self.metadata = metadata

    def run(self, runtime):
        for name, value in self.metadata.items():
            runtime.set_metadata(name, value)
        return (yield from super().run(runtime))


def _joints(*positions: float) -> JointPosition:
    return JointPosition(positions=np.array(positions))


def _send(run, obs: dict[str, Any]) -> Step:
    step = run.send(obs)
    assert step is not None
    return step


def _held_steps(
    base: Policy | Sequence[dict[str, Any]],
    manager: Sequence[dict[str, Any]],
    observations: Sequence[dict[str, Any]],
    step_limits: dict[str | None, StepLimit] | None = None,
) -> list[Step]:
    """The steps of a ``SwitchHold`` of a ``Dagger`` of ``base`` and ``manager``, one for each of ``observations``, with
    the step limit ``LIMIT`` on the one arm unless ``step_limits`` gives others. ``manager`` gives the commands of each
    step of the manager, and ``base`` those of the base, with their last ones after them."""
    base = Source(base, meta=POSE_FRAMES) if isinstance(base, Sequence) else base
    limits: dict[str | None, StepLimit] = {None: LIMIT} if step_limits is None else step_limits
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(SwitchHold(Dagger(base, Source(manager, meta=POSE_FRAMES)), CHANNELS, limits))
    try:
        return [_send(run, obs) for obs in observations]
    finally:
        runtime.close()
        run.close()


def _commanded(steps: list[Step]) -> list[np.ndarray]:
    return [np.asarray(step.commands[ROBOT_COMMAND].positions) for step in steps]


def _sources(steps: list[Step]) -> list[str]:
    return [step.outputs[CONTROL_SOURCE] for step in steps]


def _events(steps: list[Step]) -> dict[int, list[dict[str, str]]]:
    """The events of each of ``steps`` that has events, by its index."""
    return {i: json.loads(step.outputs[CONTROL_EVENT]) for i, step in enumerate(steps) if CONTROL_EVENT in step.outputs}


def test_after_hand_back_the_rig_keeps_the_last_commands_until_the_base_is_within_the_step_limit_of_the_arm():
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    at_teleop, near_base = {_Q: [1.0, 1.0]}, {_Q: [0.03, 0.0]}
    observations = [{_Q: [0.0, 0.0]}, at_teleop, at_teleop, at_teleop, at_teleop, near_base]
    steps = _held_steps([{ROBOT_COMMAND: _joints(0.0, 0.0)}], [{}, teleop, teleop, {}], observations)

    np.testing.assert_allclose(_commanded(steps), [[0, 0], [1, 1], [1, 1], [1, 1], [1, 1], [0, 0]])
    assert _sources(steps) == [B, M, M, NO_SOURCE, NO_SOURCE, B]
    assert _events(steps) == {3: [{'kind': 'hold', 'role': B, 'cause': _FAR}]}


def test_a_hold_gives_the_source_none_the_shadow_of_the_owner_and_one_hold_event_at_its_start():
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    observations = [{_Q: [0.0, 0.0]}] * 3 + [{_Q: [1.0, 1.0]}] * 2
    steps = _held_steps([{ROBOT_COMMAND: _joints(0.0, 0.0)}], [{}, teleop], observations)

    np.testing.assert_allclose(_commanded(steps), [[0, 0], [0, 0], [0, 0], [1, 1], [1, 1]])
    assert _sources(steps) == [B, NO_SOURCE, NO_SOURCE, M, M]
    assert _events(steps) == {1: [{'kind': 'hold', 'role': M, 'cause': _FAR}]}
    shadows = [{name for name in step.outputs if name.startswith(f'shadow.{M}.{ROBOT_COMMAND}')} for step in steps]
    assert [bool(names) for names in shadows] == [False, True, True, False, False]


@pytest.mark.parametrize('step_limits', [{None: LIMIT}, {}], ids=['step-limit', 'no-step-limit'])
def test_a_hand_back_to_the_round_0_policy_holds_the_arms_where_the_teleoperator_left_them(step_limits):
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0), TARGET_GRIP: 0.6}
    observations = [{_Q: [0.0, 0.0], GRIP: 0.0}] + [{_Q: [1.0, 1.0], GRIP: 0.6}] * 4
    steps = _held_steps(RoundZeroPolicy('test'), [{}, teleop, teleop, {}], observations, step_limits)

    assert _sources(steps) == [B, M, M, *([NO_SOURCE] * 2 if step_limits else [B] * 2)]
    # The rig does not send the arms back to the start pose: with a step limit it holds the last commands of the
    # teleoperator, and with none it gets no new target
    held = teleop if step_limits else {}
    assert [step.commands for step in steps] == [{}, teleop, teleop, held, held]


def test_a_take_over_at_the_measured_state_of_the_arm_passes_at_once_with_no_hold():
    teleop = {ROBOT_COMMAND: _joints(0.5, 0.5), TARGET_GRIP: 0.1}
    observations = [{_Q: [0.5, 0.5], GRIP: 0.0}] * 2
    steps = _held_steps([{ROBOT_COMMAND: _joints(0.0, 0.0), TARGET_GRIP: 0.0}], [{}, teleop], observations)
    np.testing.assert_allclose(_commanded(steps)[1], [0.5, 0.5])
    assert _sources(steps) == [B, M]


def test_a_grip_over_the_step_limit_holds_the_rig_after_a_switch():
    teleop = {ROBOT_COMMAND: _joints(0.0, 0.0), TARGET_GRIP: 1.0}
    observations = [{_Q: [0.0, 0.0], GRIP: 0.0}] * 2
    steps = _held_steps([{ROBOT_COMMAND: _joints(0.0, 0.0), TARGET_GRIP: 0.0}], [{}, teleop], observations)
    assert steps[1].commands[TARGET_GRIP] == 0.0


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
    observations = [{_POSE: measured.as_vector(Rotation.Representation.QUAT)}] * 2
    steps = _held_steps([{ROBOT_COMMAND: _joints(0.0, 0.0)}], [{}, {ROBOT_COMMAND: target}], observations)
    assert isinstance(steps[1].commands[ROBOT_COMMAND], CartesianPosition) is passes


@pytest.mark.parametrize('limit', [0.0, -0.1, float('nan'), float('inf')])
def test_a_step_limit_that_is_not_finite_and_positive_is_refused(limit):
    with pytest.raises(ValueError, match='joints'):
        StepLimit(joints=limit, position=0.02, rotation=0.1, grip=0.2)


def test_a_base_step_with_no_command_keeps_the_hold_while_the_newest_target_of_the_base_is_over_the_limit():
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    at_teleop, near_base = {_Q: [1.0, 1.0]}, {_Q: [0.03, 0.0]}
    # After its first step the base gives no command, as a trajectory player does between waypoints
    base = [{ROBOT_COMMAND: _joints(0.0, 0.0)}, {}]
    steps = _held_steps(base, [{}, teleop, {}], [at_teleop] * 4 + [near_base])
    np.testing.assert_allclose(_commanded(steps[:4]), [[0, 0], [1, 1], [1, 1], [1, 1]])
    assert ROBOT_COMMAND not in steps[4].commands
    assert _sources(steps) == [B, M, NO_SOURCE, NO_SOURCE, B]


def test_a_hand_back_to_a_base_with_no_command_yet_holds_until_its_first_command_is_within_the_step_limit():
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    at_teleop, near_base = {_Q: [1.0, 1.0]}, {_Q: [0.03, 0.0]}
    # The base gives its first command after the hand back, as a trajectory player does between waypoints
    base = [{}, {}, {}, {}, {ROBOT_COMMAND: _joints(0.0, 0.0)}]
    steps = _held_steps(base, [{}, teleop, teleop, {}], [at_teleop] * 5 + [near_base])
    np.testing.assert_allclose(_commanded(steps[1:]), [[1, 1], [1, 1], [1, 1], [1, 1], [0, 0]])
    assert _sources(steps) == [B, M, M, NO_SOURCE, NO_SOURCE, B]
    # The cause changes at step 4, to the over-limit command, and the hold keeps its one event
    assert _events(steps) == {3: [{'kind': 'hold', 'role': B, 'cause': 'it has no command yet'}]}


def test_a_grip_command_of_the_new_owner_within_the_step_limit_does_not_let_its_first_pose_command_pass_unchecked():
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0), TARGET_GRIP: 0.6}
    grip = {TARGET_GRIP: 0.6}
    base = [{}, {}, {}, grip, {**grip, ROBOT_COMMAND: _joints(0.0, 0.0)}]
    steps = _held_steps(base, [{}, teleop, teleop, {}], [{_Q: [1.0, 1.0], GRIP: 0.6}] * 5)
    assert steps[3].commands == grip
    np.testing.assert_allclose(_commanded(steps[4:]), [[1, 1]])
    assert steps[4].commands[TARGET_GRIP] == 0.6
    assert _sources(steps) == [B, M, M, B, NO_SOURCE]
    assert _events(steps) == {4: [{'kind': 'hold', 'role': B, 'cause': _FAR}]}


def test_a_take_over_that_keeps_the_grip_that_the_rig_got_last_passes_when_an_object_holds_the_gripper_open():
    joints = _joints(0.0, 0.0)
    observations = [{_Q: [0.0, 0.0], GRIP: 0.6}] * 2
    base = [{ROBOT_COMMAND: joints, TARGET_GRIP: 1.0}]
    steps = _held_steps(base, [{}, {ROBOT_COMMAND: joints, TARGET_GRIP: 1.0}], observations)
    assert _sources(steps) == [B, M]
    assert steps[1].commands[TARGET_GRIP] == 1.0


def _observed_grips(base: Sequence[dict[str, Any]], steps: int) -> tuple[list[float], list[float]]:
    """The ``CONTROL_GRIP`` that the base and the manager observe at each of ``steps`` steps, with a measured grip of
    0.1. The manager sends no command."""
    base_source, manager = Source(base), Source([{}])
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(SwitchHold(Dagger(base_source, manager), CHANNELS, {}))
    try:
        for _ in range(steps):
            _send(run, {GRIP: 0.1})
    finally:
        runtime.close()
        run.close()
    return [obs[CONTROL_GRIP] for obs in base_source.observations], [obs[CONTROL_GRIP] for obs in manager.observations]


def test_the_policies_observe_the_grip_that_the_rig_got_last_or_the_measured_grip_before_the_first_command():
    assert _observed_grips([{TARGET_GRIP: 0.7}], 2) == ([0.1, 0.7], [0.1, 0.7])


def test_the_policies_observe_the_grip_that_the_rig_got_last_after_a_step_with_no_grip_command():
    assert _observed_grips([{TARGET_GRIP: 0.7}, {}], 3) == ([0.1, 0.7, 0.7], [0.1, 0.7, 0.7])


@pytest.mark.parametrize(
    ('delta', 'passes'),
    [(JointDelta(velocities=np.array([0.01, 0.0])), True), (JointDelta(velocities=np.array([1.0, 0.0])), False)],
    ids=['small', 'large'],
)
def test_a_delta_command_after_a_switch_passes_only_when_its_size_is_within_the_step_limit(delta, passes):
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    steps = _held_steps([{ROBOT_COMMAND: delta}], [{}, teleop, {}], [{_Q: [1.0, 1.0]}] * 3)
    assert isinstance(steps[2].commands[ROBOT_COMMAND], JointDelta) is passes
    assert _sources(steps) == [B, M, B if passes else NO_SOURCE]


def test_a_pose_delta_in_a_frame_of_its_own_is_checked_by_the_move_of_the_arm_that_it_gives():
    # The frame is 0.1 m from the control point, so its small turn moves the control point about 0.028 m
    delta = CartesianDelta(
        delta=Transform3D(np.array([0.0, -0.019, 0.0]), Rotation.from_euler([0.0, 0.0, 0.09])),
        frame=Transform3D(np.array([0.1, 0.0, 0.0])),
    )
    teleop = {ROBOT_COMMAND: CartesianPosition(pose=Transform3D.identity)}
    observations = [{_POSE: Transform3D.identity.as_vector(Rotation.Representation.QUAT)}] * 3
    steps = _held_steps([{ROBOT_COMMAND: delta}], [{}, teleop, {}], observations)
    assert isinstance(steps[2].commands[ROBOT_COMMAND], CartesianPosition)


def test_a_delta_of_the_base_in_an_earlier_step_does_not_hold_the_rig_after_hand_back():
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    # The base gives an over-limit delta while it drives, then no command, and then a grip within the limit
    base = [{ROBOT_COMMAND: JointDelta(velocities=np.array([1.0, 0.0]))}, {}, {}, {TARGET_GRIP: 0.0}]
    steps = _held_steps(base, [{}, teleop, teleop, {}], [{_Q: [1.0, 1.0], GRIP: 0.0}] * 4)
    assert steps[3].commands == {TARGET_GRIP: 0.0}
    assert _sources(steps) == [B, M, M, B]


def test_the_hold_ends_with_the_end_of_its_policy_and_closes_its_run():
    base, manager = Source([{ROBOT_COMMAND: _joints(0.0, 0.0)}], returns_at=1), Source([{}])
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(SwitchHold(Dagger(base, manager), CHANNELS, {None: LIMIT}))
    try:
        _send(run, {_Q: [0.0, 0.0]})
        with pytest.raises(StopIteration) as stop:
            run.send({_Q: [0.0, 0.0]})
        assert stop.value.value is PolicyEnd.COMPLETE
    finally:
        runtime.close()
        run.close()
    assert base.closed and manager.closed


def _rollout(base: Source, manager: Source, obs: dict[str, Any]) -> tuple[list[Step], PolicyEnd]:
    """The steps of a ``SwitchHold`` of a ``Dagger`` of ``base`` and ``manager`` with the step limit ``LIMIT``, with the
    observation ``obs`` at each step, and the end of its run."""
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(SwitchHold(Dagger(base, manager), CHANNELS, {None: LIMIT}))
    steps = []
    try:
        while True:
            try:
                steps.append(_send(run, obs))
            except StopIteration as stop:
                return steps, stop.value
    finally:
        runtime.close()
        run.close()


@pytest.mark.parametrize('end', list(PolicyEnd))
@pytest.mark.parametrize('manager_drives', [False, True], ids=['base-drives', 'manager-drives'])
def test_an_end_of_the_manager_ends_the_rollout_at_once(end, manager_drives):
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)} if manager_drives else {}
    base = Source([{ROBOT_COMMAND: _joints(0.0, 0.0)}])
    steps, ended = _rollout(base, Source([{}, teleop], returns_at=2, end=end), {_Q: [0.0, 0.0]})
    assert ended is end
    assert len(steps) == 2
    # The commands of the manager are over the step limit, so the rig holds at its last step
    assert _sources(steps) == [B, NO_SOURCE if manager_drives else B]


def test_an_end_of_the_base_during_an_intervention_ends_the_rollout_at_the_hand_back():
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    base = Source([{ROBOT_COMMAND: _joints(0.0, 0.0)}], returns_at=2, end=PolicyEnd.GIVE_UP)
    manager = Source([{}, teleop, teleop, teleop, {}])
    steps, ended = _rollout(base, manager, {_Q: [1.0, 1.0]})
    assert ended is PolicyEnd.GIVE_UP
    assert _sources(steps) == [B, M, M, M, NO_SOURCE]
    np.testing.assert_allclose(_commanded(steps), [[0, 0], [1, 1], [1, 1], [1, 1], [1, 1]])


def test_the_hold_states_the_metadata_of_its_policy():
    policy = Dagger(Source([{}], meta={TYPE: 'model'}), Teleoperator(Source([{}]), 'cc-by-4.0'))
    assert SwitchHold(policy, CHANNELS, {}).meta() == policy.meta()


def test_the_teleoperator_states_its_license_and_the_frames_of_its_console_as_a_policy_does():
    framed = Source([{}], meta={TYPE: 'remote', **ee_frames_entry(RIG_FRAMES)})
    assert Teleoperator(framed, 'cc-by-4.0').meta() == {
        TYPE: Teleoperator.WIRE_NAME,
        LICENSE: 'cc-by-4.0',
        **ee_frames_entry(RIG_FRAMES),
    }
    assert Teleoperator(Source([{}]), 'cc-by-4.0').meta() == {TYPE: Teleoperator.WIRE_NAME, LICENSE: 'cc-by-4.0'}


def test_the_frames_that_the_console_of_the_teleoperator_states_as_it_runs_go_in_one_entry_of_the_episode():
    console = _SetsMetadata([{}], {**ee_frames_entry(RIG_FRAMES), SERVER: {LICENSE: 'internal'}})
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    try:
        policy = Dagger(Source([{}]), Teleoperator(console, 'cc-by-4.0'))
        runtime.start(SwitchHold(policy, CHANNELS, {})).close()
    finally:
        runtime.close()
    metadata = runtime.metadata_snapshot()
    assert ee_frames({EE_FRAMES: metadata[EE_FRAMES]}) == RIG_FRAMES
    assert metadata[f'{Dagger.Role.MANAGER}.{SERVER}'] == {LICENSE: 'internal'}


def _sample(service: TeleopService, presses: dict[Button, int]) -> None:
    """Pass one sample of the right controller with the press count of each button since the page loaded."""
    counts = [0] * (max(Button) + 1)
    for button, count in presses.items():
        counts[button] = count
    buttons = ControllerButtons((0.0,) * len(counts), tuple(counts))
    service.take_sample({RIGHT: Transform3D(np.array([0.1, 0.2, 1.0]), Rotation.identity)}, {RIGHT: buttons})


def test_the_teleop_service_in_a_takeover_session_is_the_manager_and_its_clutch_takes_over_at_the_arm(
    socket_path: Path,
):
    """The base drives until the clutch on the headset, and then the rig gets the target of the service at the arm
    pose, with the grip that the base commanded."""
    arm = Transform3D(np.array([0.4, 0.0, 0.3]), Rotation.from_quat([0.0, 1.0, 0.0, 0.0]))
    obs = {EE_POSE: arm.as_vector(Rotation.Representation.QUAT), GRIP: 0.0, TASK: 'pick up the cube'}
    with TeleopService(ServedUnixSocket(socket_path), ready_limit=10.0, silence_limit=60.0, hold_sec=0.2) as service:
        console = RemotePolicy(
            'websocket_unix', UnixSocketAddress(socket_path, SESSION_PATH, session_query(takeover=True))
        )
        dagger = SwitchHold(Dagger(Source([{TARGET_GRIP: 1.0}]), Teleoperator(console, 'cc-by-4.0')), CHANNELS, {})

        def ready() -> None:
            deadline = time.monotonic() + 10
            while service.phase is not Phase.READY_WAIT:
                assert time.monotonic() < deadline, 'the session never waited for Ready'
                time.sleep(0.005)
            _sample(service, {})
            _sample(service, {Button.B: 1})

        pressing = threading.Thread(target=ready, daemon=True)
        pressing.start()
        runtime = Executor(time.monotonic_ns, simulated=False, charge=InferenceCharge.NONE)
        run = runtime.start(dagger)
        pressing.join()
        try:
            assert _send(run, obs).commands == {TARGET_GRIP: 1.0}
            stated = ee_frames(runtime.metadata_snapshot())
            assert stated and all(frame == EEFrame(site=GRIPPER_SITE) for frame in stated.values())
            assert f'{ROBOT_COMMAND}{POSE_SUFFIX}' in stated
            assert runtime.metadata_snapshot()[f'{Dagger.Role.MANAGER}.{SERVER}'][TYPE] == 'teleop'
            # The clutch takes over only after the first frame of the trial
            deadline = time.monotonic() + 10
            while 'The policy drives' not in service.view_text().lines:
                assert time.monotonic() < deadline, 'the trial never answered a frame'
                assert _send(run, obs).outputs[CONTROL_SOURCE] == B
                time.sleep(0.005)
            _sample(service, {Button.B: 1, Button.A: 1})
            deadline = time.monotonic() + 10
            while (step := _send(run, obs)).outputs[CONTROL_SOURCE] != M:
                assert time.monotonic() < deadline, 'the clutch never took over'
                time.sleep(0.005)
            np.testing.assert_allclose(step.commands[ROBOT_COMMAND].pose.translation, arm.translation, atol=1e-6)
            # The teleoperator keeps the grip that the base commanded, not the grip that the rig measures
            assert step.commands[TARGET_GRIP] == 1.0
        finally:
            run.close()
            runtime.close()
