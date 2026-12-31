import json
from collections.abc import Sequence
from contextlib import closing
from typing import Any

import numpy as np
import pytest

from positronic.dagger.hold import StepLimit, SwitchHold
from positronic.drivers.roboarm.command import CartesianDelta, CartesianPosition, JointDelta, JointPosition
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame
from positronic.eval import InferenceCharge
from positronic.geom import Rotation, Transform3D
from positronic.keys import (
    EE_POSE,
    EE_POSE_SUFFIX,
    GRIP,
    JOINTS_SUFFIX,
    ROBOT_COMMAND,
    ROBOT_STATE,
    TARGET_EE_POSE,
    TARGET_GRIP,
)
from positronic.policy.base import (
    At,
    Capabilities,
    Policy,
    PolicyEnd,
    PolicyGenerator,
    Runtime,
    Sample,
    Signature,
    Step,
    prepare,
)
from positronic.policy.control import CONTROL_EVENT, CONTROL_GRIP, CONTROL_HELD, CONTROL_SOURCE, NO_SOURCE, SHADOW
from positronic.policy.dagger import BASE, MANAGER, Dagger
from positronic.policy.executor import Executor
from positronic.policy.help import AnswerPress, Help, HelpAnswer, HelpKind
from positronic.policy.keys import OBS
from positronic.policy.tests.fakes import start_policy

CHANNELS = (ROBOT_COMMAND, TARGET_GRIP)
LIMIT = StepLimit(joints=0.05, position=0.02, rotation=0.1, grip=0.2)
RIG_FRAMES = {signal: EEFrame(site=GRIPPER_SITE) for signal in (EE_POSE, TARGET_EE_POSE)}
_Q = f'{ROBOT_STATE}{JOINTS_SUFFIX}'
_POSE = f'{ROBOT_STATE}{EE_POSE_SUFFIX}'
B, M = BASE, MANAGER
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
        frames: dict[str, EEFrame] | None = None,
        returns_at: int | None = None,
        end: PolicyEnd = PolicyEnd.COMPLETE,
    ):
        self.elements = elements
        self.period_ns = period_ns
        self._frames = frames
        self.returns_at = returns_at
        self.end = end
        self.observations: list[Any] = []
        self.closed = False

    def run(self, runtime, capabilities: Capabilities):
        try:
            obs = yield Signature(optional=capabilities.observations, ee_frames=self._frames) if self._frames else None
            call = 0
            while call != self.returns_at:
                self.observations.append(obs)
                element = self.elements[min(call, len(self.elements) - 1)]
                obs = yield Step(element, At(obs[OBS.TIME_NS] + self.period_ns))
                call += 1
            return self.end
        finally:
            self.closed = True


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
    *,
    shadow_base: bool = True,
) -> list[Step]:
    """The steps of a ``SwitchHold`` of a ``Dagger`` of ``base`` and ``manager``, one for each of ``observations``, with
    the step limit ``LIMIT`` on the one arm unless ``step_limits`` gives others. ``manager`` gives the commands of each
    step of the manager, and ``base`` those of the base, with their last ones after them."""
    base = Source(base, frames=RIG_FRAMES) if isinstance(base, Sequence) else base
    limits: dict[str | None, StepLimit] = {None: LIMIT} if step_limits is None else step_limits
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    policy = Dagger(base, Source(manager, frames=RIG_FRAMES), shadow_base=shadow_base)
    run = start_policy(runtime, SwitchHold(policy, CHANNELS, limits))
    try:
        return [_send(run, obs) for obs in observations]
    finally:
        runtime.close()
        run.close()


def _rig_joints(steps: list[Step]) -> list[np.ndarray]:
    """The joint target of the rig after each of ``steps``: the newest joint command that the rig got."""
    targets, target = [], None
    for step in steps:
        if ROBOT_COMMAND in step.commands:
            target = step.commands[ROBOT_COMMAND].positions
        targets.append(np.asarray(target))
    return targets


def _sources(steps: list[Step]) -> list[str]:
    return [step.outputs[CONTROL_SOURCE] for step in steps]


def _events(steps: list[Step]) -> dict[int, list[dict[str, str]]]:
    """The events of each of ``steps`` that has events, by its index."""
    return {i: json.loads(step.outputs[CONTROL_EVENT]) for i, step in enumerate(steps) if CONTROL_EVENT in step.outputs}


@pytest.mark.parametrize('shadow_base', [True, False])
def test_handback_holds_until_the_base_target_is_within_the_step_limit(shadow_base: bool):
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    at_teleop, near_base = {_Q: [1.0, 1.0]}, {_Q: [0.03, 0.0]}
    observations = [{_Q: [0.0, 0.0]}, at_teleop, at_teleop, at_teleop, at_teleop, near_base]
    steps = _held_steps(
        [{ROBOT_COMMAND: _joints(0.0, 0.0)}], [{}, teleop, teleop, {}], observations, shadow_base=shadow_base
    )
    for step in steps[1:3]:
        assert any(name.startswith(f'{SHADOW}.{B}.{ROBOT_COMMAND}') for name in step.outputs) is shadow_base

    np.testing.assert_allclose(_rig_joints(steps), [[0, 0], [1, 1], [1, 1], [1, 1], [1, 1], [0, 0]])
    assert _sources(steps) == [B, M, M, NO_SOURCE, NO_SOURCE, B]
    assert _events(steps) == {3: [{'kind': 'hold', 'source': B, 'cause': _FAR}]}


def test_a_hold_gives_the_source_none_the_shadow_of_the_owner_and_one_hold_event_at_its_start():
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    observations = [{_Q: [0.0, 0.0]}] * 3 + [{_Q: [1.0, 1.0]}] * 2
    steps = _held_steps([{ROBOT_COMMAND: _joints(0.0, 0.0)}], [{}, teleop], observations)

    np.testing.assert_allclose(_rig_joints(steps), [[0, 0], [0, 0], [0, 0], [1, 1], [1, 1]])
    assert _sources(steps) == [B, NO_SOURCE, NO_SOURCE, M, M]
    assert _events(steps) == {1: [{'kind': 'hold', 'source': M, 'cause': _FAR}]}
    shadows = [{name for name in step.outputs if name.startswith(f'shadow.{M}.{ROBOT_COMMAND}')} for step in steps]
    assert [bool(names) for names in shadows] == [False, True, True, False, False]


@pytest.mark.parametrize(
    'last', [_joints(0.0, 0.0), JointDelta(velocities=np.array([0.01, 0.0]))], ids=['position', 'delta']
)
def test_a_held_step_gives_the_rig_no_command_so_the_driver_keeps_its_last_target(last):
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    steps = _held_steps([{ROBOT_COMMAND: last}], [{}, teleop, teleop], [{_Q: [0.0, 0.0]}] * 3)
    assert [step.commands for step in steps[1:]] == [{}, {}]
    assert _sources(steps) == [B, NO_SOURCE, NO_SOURCE]


def test_a_withheld_command_of_the_new_owner_reaches_the_rig_when_it_comes_within_the_step_limit():
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    # After the hand back the base sends one command and then none, as a trajectory player does between waypoints
    base = [{ROBOT_COMMAND: _joints(0.0, 0.0)}, {}, {}, {ROBOT_COMMAND: _joints(0.5, 0.5)}, {}]
    observations = [{_Q: [0.0, 0.0]}] + [{_Q: [1.0, 1.0]}] * 4 + [{_Q: [0.5, 0.5]}]
    steps = _held_steps(base, [{}, teleop, teleop, {}], observations)
    assert _sources(steps) == [B, M, M, NO_SOURCE, NO_SOURCE, B]
    np.testing.assert_allclose(steps[5].commands[ROBOT_COMMAND].positions, [0.5, 0.5])


def test_a_help_request_that_the_manager_answers_with_no_take_over_is_no_switch_and_holds_nothing():
    asks = Help(kind=HelpKind.APPROVE, reason='Is the cup in the gripper?').to_commands()
    yes = AnswerPress(answer=HelpAnswer.YES, time=1, n=1).to_commands()
    base = [{ROBOT_COMMAND: _joints(0.5, 0.5)}, asks, asks, {ROBOT_COMMAND: _joints(1.0, 1.0)}]
    # The arm moves to the target of the base while the request waits
    observations = [{_Q: [0.0, 0.0]}, {_Q: [0.2, 0.2]}, {_Q: [0.3, 0.3]}, {_Q: [0.4, 0.4]}]
    steps = _held_steps(base, [{}, {}, yes, {}], observations)
    assert _sources(steps) == [B, NO_SOURCE, B, B]
    np.testing.assert_allclose(_rig_joints(steps), [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [1, 1]])
    assert _events(steps) == {}


def test_a_help_request_during_a_hold_gives_the_rig_no_command_until_its_answer():
    asks = Help(kind=HelpKind.APPROVE, reason='Is the cup in the gripper?').to_commands()
    yes = AnswerPress(answer=HelpAnswer.YES, time=1, n=1).to_commands()
    teleop, base = {ROBOT_COMMAND: _joints(1.0, 1.0)}, {ROBOT_COMMAND: _joints(0.0, 0.0)}
    at_teleop, near_base = {_Q: [1.0, 1.0]}, {_Q: [0.03, 0.0]}
    steps = _held_steps(
        [base] * 4 + [asks, asks, base], [{}, teleop, teleop, {}, {}, yes, {}], [at_teleop] * 4 + [near_base] * 3
    )
    assert _sources(steps) == [B, M, M, NO_SOURCE, NO_SOURCE, B, B]
    # The arm comes within the limit of the target of the base while the request waits
    assert steps[4].commands == {}
    np.testing.assert_allclose(_rig_joints(steps), [[0, 0], [1, 1], [1, 1], [1, 1], [1, 1], [0, 0], [0, 0]])
    assert _events(steps) == {3: [{'kind': 'hold', 'source': B, 'cause': _FAR}]}


def test_at_the_end_of_a_hold_the_rig_gets_the_commands_that_the_owner_sent_during_it_on_a_checked_channel():
    base = [{ROBOT_COMMAND: _joints(0.0, 0.0), TARGET_GRIP: 0.0}]
    manager = [{}, {ROBOT_COMMAND: _joints(0.0, 0.0)}, {ROBOT_COMMAND: _joints(0.02, 0.0), TARGET_GRIP: 1.0}]
    manager.append({TARGET_GRIP: 1.0})
    observations = [{_Q: [0.0, 0.0], GRIP: 0.0}] * 3 + [{_Q: [0.0, 0.0], GRIP: 0.9}]
    steps = _held_steps(base, manager, observations)
    assert _sources(steps) == [B, M, NO_SOURCE, M]
    np.testing.assert_allclose(_rig_joints(steps), [[0, 0], [0, 0], [0, 0], [0.02, 0]])
    assert steps[3].commands[TARGET_GRIP] == 1.0


@pytest.mark.parametrize('step_limits', [{None: LIMIT}, {}], ids=['step-limit', 'no-step-limit'])
def test_a_hand_back_to_a_base_that_sends_no_command_holds_the_arms_where_the_teleoperator_left_them(step_limits):
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0), TARGET_GRIP: 0.6}
    observations = [{_Q: [0.0, 0.0], GRIP: 0.0}] + [{_Q: [1.0, 1.0], GRIP: 0.6}] * 4
    steps = _held_steps([{}], [{}, teleop, teleop, {}], observations, step_limits)

    assert _sources(steps) == [B, M, M, *([NO_SOURCE] * 2 if step_limits else [B] * 2)]
    # The rig gets no new target, so it does not send the arms back to the start pose
    assert [step.commands for step in steps] == [{}, teleop, teleop, {}, {}]


def test_a_take_over_at_the_measured_state_of_the_arm_passes_at_once_with_no_hold():
    teleop = {ROBOT_COMMAND: _joints(0.5, 0.5), TARGET_GRIP: 0.1}
    observations = [{_Q: [0.5, 0.5], GRIP: 0.0}] * 2
    steps = _held_steps([{ROBOT_COMMAND: _joints(0.0, 0.0), TARGET_GRIP: 0.0}], [{}, teleop], observations)
    np.testing.assert_allclose(_rig_joints(steps)[1], [0.5, 0.5])
    assert _sources(steps) == [B, M]


def test_a_grip_over_the_step_limit_holds_the_rig_after_a_switch():
    teleop = {ROBOT_COMMAND: _joints(0.0, 0.0), TARGET_GRIP: 1.0}
    observations = [{_Q: [0.0, 0.0], GRIP: 0.0}] * 2
    steps = _held_steps([{ROBOT_COMMAND: _joints(0.0, 0.0), TARGET_GRIP: 0.0}], [{}, teleop], observations)
    assert steps[1].commands == {}
    assert _sources(steps) == [B, NO_SOURCE]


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
    assert isinstance(steps[1].commands.get(ROBOT_COMMAND), CartesianPosition) is passes


def test_a_pose_command_after_a_switch_with_no_measured_pose_fails_with_the_name_of_the_pose():
    target = {ROBOT_COMMAND: CartesianPosition(pose=Transform3D(np.array([0.4, 0.0, 0.3])))}
    with pytest.raises(ValueError, match=f'needs the measured pose {_POSE}'):
        _held_steps([{ROBOT_COMMAND: _joints(0.0, 0.0)}], [{}, target], [{_Q: [0.0, 0.0]}] * 2)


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
    # At the end of the hold, the rig gets the target of the base that came within the limit
    np.testing.assert_allclose(_rig_joints(steps), [[0, 0], [1, 1], [1, 1], [1, 1], [0, 0]])
    assert _sources(steps) == [B, M, NO_SOURCE, NO_SOURCE, B]


def test_a_hand_back_to_a_base_with_no_command_yet_holds_until_its_first_command_is_within_the_step_limit():
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    at_teleop, near_base = {_Q: [1.0, 1.0]}, {_Q: [0.03, 0.0]}
    # The base gives its first command after the hand back, as a trajectory player does between waypoints
    base = [{}, {}, {}, {}, {ROBOT_COMMAND: _joints(0.0, 0.0)}]
    steps = _held_steps(base, [{}, teleop, teleop, {}], [at_teleop] * 5 + [near_base])
    np.testing.assert_allclose(_rig_joints(steps)[1:], [[1, 1], [1, 1], [1, 1], [1, 1], [0, 0]])
    assert _sources(steps) == [B, M, M, NO_SOURCE, NO_SOURCE, B]
    # The cause changes at step 4, to the over-limit command, and the hold keeps its one event
    assert _events(steps) == {3: [{'kind': 'hold', 'source': B, 'cause': 'it has no command yet'}]}


def test_a_grip_command_of_the_new_owner_within_the_step_limit_does_not_let_its_first_pose_command_pass_unchecked():
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0), TARGET_GRIP: 0.6}
    grip = {TARGET_GRIP: 0.6}
    base = [{}, {}, {}, grip, {**grip, ROBOT_COMMAND: _joints(0.0, 0.0)}]
    steps = _held_steps(base, [{}, teleop, teleop, {}], [{_Q: [1.0, 1.0], GRIP: 0.6}] * 5)
    assert steps[3].commands == grip
    assert steps[4].commands == {}
    np.testing.assert_allclose(_rig_joints(steps)[4], [1, 1])
    assert _sources(steps) == [B, M, M, B, NO_SOURCE]
    assert _events(steps) == {4: [{'kind': 'hold', 'source': B, 'cause': _FAR}]}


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
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    run = start_policy(runtime, SwitchHold(Dagger(base_source, manager), CHANNELS, {}), offered=(GRIP,))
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


def test_during_a_hold_the_policies_observe_the_grip_that_the_rig_got_last():
    base, manager = Source([{TARGET_GRIP: 0.0}]), Source([{}, {TARGET_GRIP: 1.0}])
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    run = start_policy(runtime, SwitchHold(Dagger(base, manager), CHANNELS, {None: LIMIT}), offered=(_Q, GRIP))
    try:
        grip = Sample(0.3, 0, 0)
        steps = [_send(run, {_Q: [0.0, 0.0], GRIP: grip}) for _ in range(3)]
    finally:
        runtime.close()
        run.close()
    assert _sources(steps) == [B, NO_SOURCE, NO_SOURCE]
    assert [obs[CONTROL_GRIP] for obs in manager.observations] == [0.3, 0.0, 0.0]
    assert all(obs[GRIP] is grip for obs in manager.observations)


def test_the_policies_observe_whose_commands_the_rig_did_not_get_until_the_hold_ends():
    base, manager = (
        Source([{TARGET_GRIP: 0.0}]),
        Source([{}, {TARGET_GRIP: 1.0}, {TARGET_GRIP: 1.0}, {TARGET_GRIP: 0.1}]),
    )
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    run = start_policy(runtime, SwitchHold(Dagger(base, manager), CHANNELS, {None: LIMIT}))
    try:
        steps = [_send(run, {_Q: [0.0, 0.0], GRIP: 0.0}) for _ in range(5)]
    finally:
        runtime.close()
        run.close()
    assert _sources(steps) == [B, NO_SOURCE, NO_SOURCE, M, M]
    for source in (base, manager):
        assert [obs.get(CONTROL_HELD) for obs in source.observations] == [None, None, M, M, None]


@pytest.mark.parametrize(
    ('delta', 'passes'),
    [(JointDelta(velocities=np.array([0.01, 0.0])), True), (JointDelta(velocities=np.array([1.0, 0.0])), False)],
    ids=['small', 'large'],
)
def test_a_delta_command_after_a_switch_passes_only_when_its_size_is_within_the_step_limit(delta, passes):
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    steps = _held_steps([{ROBOT_COMMAND: delta}], [{}, teleop, {}], [{_Q: [1.0, 1.0]}] * 3)
    assert isinstance(steps[2].commands.get(ROBOT_COMMAND), JointDelta) is passes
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
    assert steps[2].commands == {}
    assert _sources(steps) == [B, M, NO_SOURCE]


def test_a_delta_of_the_base_in_an_earlier_step_does_not_hold_the_rig_after_hand_back():
    teleop = {ROBOT_COMMAND: _joints(1.0, 1.0)}
    # The base gives an over-limit delta while it drives, then no command, and then a grip within the limit
    base = [{ROBOT_COMMAND: JointDelta(velocities=np.array([1.0, 0.0]))}, {}, {}, {TARGET_GRIP: 0.0}]
    steps = _held_steps(base, [{}, teleop, teleop, {}], [{_Q: [1.0, 1.0], GRIP: 0.0}] * 4)
    assert steps[3].commands == {TARGET_GRIP: 0.0}
    assert _sources(steps) == [B, M, M, B]


def test_the_hold_includes_measurements_for_its_step_limits():
    initial = Signature(required=(GRIP,))

    class Wrapped(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            yield initial
            return PolicyEnd.COMPLETE

    policy = SwitchHold(Wrapped(), CHANNELS, {None: LIMIT})
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(policy.run(runtime, Capabilities())) as run:
            assert run.signature is not None
            assert run.signature.required == initial.required
            assert run.signature.resolve([GRIP, _Q, _POSE]) == {GRIP, _Q, _POSE}


def test_the_hold_ends_with_the_end_of_its_policy_and_closes_its_run():
    base, manager = Source([{ROBOT_COMMAND: _joints(0.0, 0.0)}], returns_at=1), Source([{}])
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    run = start_policy(runtime, SwitchHold(Dagger(base, manager), CHANNELS, {None: LIMIT}))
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
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    run = start_policy(runtime, SwitchHold(Dagger(base, manager), CHANNELS, {None: LIMIT}))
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
    np.testing.assert_allclose(_rig_joints(steps), [[0, 0], [1, 1], [1, 1], [1, 1], [1, 1]])


@pytest.mark.parametrize(
    ('target', 'obs'),
    [
        ({ROBOT_COMMAND: _joints(5.0, 0.0)}, {_Q: [0.0, float('nan')]}),
        ({ROBOT_COMMAND: _joints(float('nan'), 0.0)}, {_Q: [0.0, 0.0]}),
        ({TARGET_GRIP: float('nan')}, {GRIP: 0.0}),
    ],
)
def test_a_switch_holds_when_the_distance_cannot_be_measured(target, obs):
    steps = _held_steps([{}], [{}, target], [obs] * 2)
    assert steps[1].commands == {}
    assert _sources(steps) == [B, NO_SOURCE]


@pytest.mark.parametrize('delayed', [5.0, float('nan')])
def test_releasing_a_hold_rechecks_an_arm_target_withheld_while_only_the_grip_was_unchecked(delayed):
    near = {ROBOT_COMMAND: _joints(0.0, 0.0)}
    manager = [{}, near, {TARGET_GRIP: 1.0, ROBOT_COMMAND: _joints(delayed, 0.0)}, {TARGET_GRIP: 0.0}, near]
    steps = _held_steps([near], manager, [{_Q: [0.0, 0.0], GRIP: 0.0}] * 5)
    assert _sources(steps) == [B, M, NO_SOURCE, NO_SOURCE, M]
    assert steps[3].commands == {}
    assert steps[4].commands[TARGET_GRIP] == 0.0
    np.testing.assert_allclose(_rig_joints(steps), np.zeros((5, 2)))


@pytest.mark.parametrize('measured', [True, False])
def test_switch_hold_offers_feedback_to_the_suspended_source_only_with_measured_grip(measured: bool):
    class Base(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            assert (CONTROL_GRIP in capabilities.observations) == measured
            yield
            return PolicyEnd.COMPLETE

    manager = Source([{TARGET_GRIP: 0.3}])
    policy = SwitchHold(Dagger(Base(), manager, shadow_base=False), CHANNELS, {})
    offered = Capabilities(frozenset({GRIP, *OBS.TIME_KEYS} if measured else OBS.TIME_KEYS))
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(policy.run(runtime, offered)) as run:
            obs = {GRIP: 0.2} if measured else {}
            assert run.send({**obs, **runtime.start_resumption()}).commands == {TARGET_GRIP: 0.3}


def test_the_hold_translates_required_control_grip_to_measured_grip():
    seen = []

    class Wrapped(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield Signature(required=(CONTROL_GRIP,))
            seen.append(dict(obs))
            return PolicyEnd.COMPLETE

    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(SwitchHold(Wrapped(), CHANNELS, {}).run(runtime, Capabilities(frozenset({GRIP})))) as run:
            assert run.signature is not None
            assert run.signature.resolve([GRIP]) == {GRIP}
            with pytest.raises(StopIteration):
                run.send({GRIP: 0.4})
    assert seen == [{CONTROL_GRIP: 0.4}]


@pytest.mark.parametrize('step_limits', [{None: LIMIT}, {}])
def test_switch_hold_offers_the_held_source_only_with_a_step_limit(step_limits: dict[str | None, StepLimit]):
    class Base(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            assert (CONTROL_HELD in capabilities.observations) == bool(step_limits)
            yield
            return PolicyEnd.COMPLETE

    policy = SwitchHold(Dagger(Base(), Source([{}])), CHANNELS, step_limits)
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(policy.run(runtime, Capabilities())):
            pass


def test_switch_hold_gives_the_held_source_to_a_policy_that_declares_it_and_asks_its_parent_for_none():
    seen = []

    class Manager(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield Signature(required=OBS.TIME_KEYS, optional=(CONTROL_HELD,))
            for commands in ({}, {TARGET_GRIP: 1.0}, {TARGET_GRIP: 1.0}):
                seen.append(obs.get(CONTROL_HELD))
                obs = yield Step(commands, At(obs[OBS.TIME_NS]))
            return PolicyEnd.COMPLETE

    policy = SwitchHold(Dagger(Source([{TARGET_GRIP: 0.0}]), Manager()), CHANNELS, {None: LIMIT})
    offered = Capabilities(frozenset({GRIP, _Q, *OBS.TIME_KEYS}))
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(policy.run(runtime, offered)) as run:
            assert run.signature is not None
            assert CONTROL_HELD not in run.signature.required | run.signature.optional
            for _ in range(3):
                run.send({_Q: [0.0, 0.0], GRIP: 0.0, **runtime.start_resumption()})
    assert seen == [None, None, M]
