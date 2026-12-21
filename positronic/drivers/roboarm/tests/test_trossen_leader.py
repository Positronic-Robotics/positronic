"""What a Trossen leader arm sends while a hand moves it, and what it asks of its controller."""

import logging

import numpy as np
import pytest

import pimm
from pimm.tests.testing import MockClock, wire_call
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.drivers.roboarm.tests.test_trossen import GRIP_TRAVEL_M, FakeArm
from positronic.drivers.roboarm.trossen import controller as trossen_controller
from positronic.drivers.roboarm.trossen import leader as trossen_leader
from positronic.drivers.roboarm.trossen.pace import DEFAULT_PACE_LIMITS, MIN_MOVE_TIME_S, MOVE_TIMEOUT_S
from positronic.drivers.utils import MoveStatus
from positronic.tests.testing_coutils import RecordingEmitter

TICK_S = 0.01
HELD = np.array([0.3, 1.2, 0.9, 0.2, -0.1, 0.4])
START = np.array([0.0, 1.571, 1.178, 0.0, 0.0, 0.0])
Mode = trossen_leader.trossen_arm.Mode


class HandHeldArm(FakeArm):
    """The fake controller with a hand on the arm: ``hold_at`` puts the joints and the trigger where the hand is."""

    def __init__(self, joints: np.ndarray = HELD, trigger_m: float = GRIP_TRAVEL_M / 2):
        super().__init__(position=np.append(joints, trigger_m))

    def hold_at(self, joints: np.ndarray, trigger_m: float = GRIP_TRAVEL_M / 2) -> None:
        self._position = np.append(np.asarray(joints, dtype=np.float64), trigger_m)


class Bench:
    """A leader over ``arm``, with recorders on its ports, its loop, and the clock and the stop it runs on."""

    def __init__(self, arm: HandHeldArm, world: pimm.World | None = None):
        self.arm, self.clock, self.stop = arm, MockClock(), StopFlag()
        self.leader = trossen_leader.Leader('192.168.1.3', connect=lambda _ip: arm)
        self.joints, self.grips = RecordingEmitter(), RecordingEmitter()
        self.leader.joints._bind(self.joints, clock=self.clock)
        self.leader.grip._bind(self.grips, clock=self.clock)
        self.loop = self.leader.run(self.stop, self.clock)
        if world is not None:
            self.move = pimm.calls.ControlSystemCaller[command.JointPosition, MoveStatus](self.leader)
            wire_call(world, self.move, self.leader.sync_move)

    def tick(self, count: int = 1) -> None:
        for _ in range(count):
            next(self.loop)
            self.clock.advance(TICK_S)

    def until_done(self, answer: pimm.calls.Answer, ticks: int = 3000) -> None:
        for _ in range(ticks):
            if answer.done():
                return
            self.tick()
        raise AssertionError('the move was not answered')

    def finish(self) -> None:
        """Stop the run and let it finish its way out."""
        self.stop.stopped = True
        for _ in self.loop:
            self.clock.advance(TICK_S)

    def faults(self, recorder: RecordingEmitter) -> list[DeviceFault]:
        return [data for _, data in recorder.emitted if isinstance(data, DeviceFault)]


def test_a_leader_opens_its_controller_with_the_leader_end_effector(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(trossen_leader.trossen_arm, 'TrossenArmDriver', HandHeldArm)

    arm = trossen_leader._connect('192.168.1.3')

    assert arm.end_effector is trossen_leader.trossen_arm.StandardEndEffector.wxai_v0_leader


def test_the_arm_is_free_in_the_hand_from_the_first_tick():
    """Zero external effort is gravity compensation: the controller holds the weight, and the hand moves the arm."""
    bench = Bench(HandHeldArm())

    bench.tick()

    assert bench.arm.mode is Mode.external_effort
    assert bench.arm.gripper_mode is Mode.external_effort
    assert bench.arm.external_efforts == [[0.0] * 7]
    assert not bench.arm.arm_goals and not bench.arm.goals


def test_the_leader_sends_the_joints_that_the_hand_moves_it_to_on_each_tick():
    bench = Bench(HandHeldArm())
    bench.tick(3)

    bench.arm.hold_at(START)
    bench.tick(2)

    assert len(bench.joints.emitted) == 5
    np.testing.assert_allclose(bench.joints.emitted[0][1], HELD)
    np.testing.assert_allclose(bench.joints.emitted[-1][1], START)
    assert not bench.arm.arm_goals, 'the leader drove an arm that nobody asked it to move'


@pytest.mark.parametrize(
    ('trigger_m', 'grip'),
    [(0.0, 1.0), (GRIP_TRAVEL_M, 0.0), (GRIP_TRAVEL_M / 4, 0.75), (-0.0004, 1.0), (GRIP_TRAVEL_M + 0.001, 0.0)],
    ids=['closed', 'open', 'quarter open', 'past closed', 'past open'],
)
def test_the_trigger_goes_out_as_a_grip_where_1_is_closed(trigger_m: float, grip: float):
    bench = Bench(HandHeldArm(trigger_m=trigger_m))

    bench.tick()

    assert bench.grips.emitted[-1][1] == pytest.approx(grip)


def test_a_move_drives_the_arm_joints_at_the_pace_of_a_planned_move_and_frees_them_on_arrival(world: pimm.World):
    bench = Bench(HandHeldArm(), world)
    bench.tick()

    answer = bench.move(command.JointPosition(START))
    bench.tick(3)
    assert bench.arm.mode is Mode.position
    assert bench.arm.gripper_mode is Mode.external_effort, 'the trigger was taken out of the hand'
    bench.until_done(answer)

    assert answer.result() is MoveStatus.ARRIVED
    np.testing.assert_allclose(bench.arm.arm_goals[-1], START)
    assert bench.arm.goal_times[-1] == pytest.approx(
        max(MIN_MOVE_TIME_S, np.max(np.abs(START - HELD)) / DEFAULT_PACE_LIMITS.move_speed)
    )
    np.testing.assert_allclose(bench.joints.emitted[-1][1], START, atol=0.1)
    assert bench.arm.mode is Mode.external_effort
    assert bench.arm.external_efforts[-1] == [0.0] * 7
    assert not bench.arm.goals and not bench.arm.gripper_goals


def test_a_move_past_the_joint_limits_of_the_leader_goes_to_the_limit_and_answers_bounded(world: pimm.World):
    bench = Bench(HandHeldArm(), world)
    bench.tick()
    past = START.copy()
    past[2] = 3.0  # joint 2 of the arm reaches 2.356 rad

    answer = bench.move(command.JointPosition(past))
    bench.until_done(answer)

    assert answer.result() is MoveStatus.BOUNDED
    assert bench.arm.arm_goals[-1][2] == pytest.approx(2.356194)


@pytest.mark.parametrize('asked', [[0.0] * 5, [0.0, np.nan, 0.0, 0.0, 0.0, 0.0]], ids=['five joints', 'nan'])
def test_a_move_to_joints_that_are_not_six_finite_numbers_is_refused_and_the_arm_stays_free(
    world: pimm.World, asked: list[float]
):
    bench = Bench(HandHeldArm(), world)
    bench.tick()

    answer = bench.move(command.JointPosition(np.array(asked)))
    bench.until_done(answer)

    with pytest.raises(ValueError):
        answer.result()
    assert not bench.arm.arm_goals
    assert bench.arm.mode is Mode.external_effort


def test_a_move_that_does_not_arrive_in_time_raises_a_timeout_and_frees_the_arm(world: pimm.World):
    arm = HandHeldArm()
    bench = Bench(arm, world)
    bench.tick()
    arm.blocked = True  # the hand holds the arm where it is

    answer = bench.move(command.JointPosition(START))
    bench.until_done(answer)

    with pytest.raises(TimeoutError):
        answer.result()
    assert bench.clock.now() >= MOVE_TIMEOUT_S
    assert arm.mode is Mode.external_effort


def test_a_link_that_stops_answering_sends_one_arm_fault_on_both_ports_and_no_reading_after_it(
    caplog: pytest.LogCaptureFixture,
):
    arm = HandHeldArm()
    bench = Bench(arm)
    bench.tick(2)

    arm.raises = trossen_leader.trossen_arm.RuntimeError('Broken pipe')
    with caplog.at_level(logging.ERROR):
        bench.tick(5)

    for recorder in (bench.joints, bench.grips):
        assert len(recorder.emitted) == 3
        [fault] = bench.faults(recorder)
        assert fault.kind is FaultKind.ARM
    assert 'Broken pipe' in caplog.text


def test_telemetry_that_stands_still_counts_as_a_dropped_link():
    """A link that drops leaves the stream to repeat its last reading, and the controller clock stands still."""
    arm = HandHeldArm()
    bench = Bench(arm)
    bench.tick()

    arm.frozen = True
    stall_ticks = round(trossen_controller.STALE_AFTER_S / TICK_S)
    bench.tick(stall_ticks - 2)
    assert not bench.faults(bench.joints), 'a stream that stalls for less than the limit counted as a dropped link'
    bench.tick(4)

    [fault] = bench.faults(bench.joints)
    assert fault.kind is FaultKind.ARM


def test_a_move_after_a_dropped_link_opens_a_new_leader_session_and_the_leader_sends_again(world: pimm.World):
    arm = HandHeldArm()
    bench = Bench(arm, world)
    bench.tick()
    arm.raises = trossen_leader.trossen_arm.RuntimeError('Broken pipe')
    bench.tick()
    arm.raises = None
    sessions = arm.sessions

    answer = bench.move(command.JointPosition(START))
    bench.until_done(answer)

    assert answer.result() is MoveStatus.ARRIVED
    assert arm.sessions == sessions + 1
    assert arm.end_effector is trossen_leader.trossen_arm.StandardEndEffector.wxai_v0_leader
    bench.tick()
    np.testing.assert_allclose(bench.joints.emitted[-1][1], START, atol=0.1)


def test_a_move_on_a_leader_still_out_of_reach_answers_the_error_and_the_leader_keeps_its_fault(world: pimm.World):
    arm = HandHeldArm()
    bench = Bench(arm, world)
    bench.tick()
    arm.raises = trossen_leader.trossen_arm.RuntimeError('Broken pipe')
    bench.tick()
    arm.configure_raises = trossen_leader.trossen_arm.RuntimeError('No route to host')
    sent = len(bench.joints.emitted)

    answer = bench.move(command.JointPosition(START))
    bench.until_done(answer)
    bench.tick(3)

    with pytest.raises(trossen_leader.trossen_arm.RuntimeError, match='No route to host'):
        answer.result()
    assert len(bench.joints.emitted) == sent
    assert not arm.arm_goals


def test_a_run_that_stops_parks_the_arm_at_rest_and_then_sets_it_idle():
    """The arm stays up in idle mode only at rest, so the run takes it there first."""
    arm = HandHeldArm()
    bench = Bench(arm)
    bench.tick()

    bench.finish()

    np.testing.assert_allclose(arm.arm_goals[-1], np.zeros(6))
    np.testing.assert_allclose(bench.joints.emitted[-1][1], np.zeros(6), atol=0.1)
    assert arm.mode is Mode.idle
    assert arm.cleaned_up


def test_a_world_that_stops_waits_for_the_leader_to_reach_rest():
    """A loop that the World closes sets the arm idle where the hand left it, and idle holds the arm up only at rest."""
    arm = HandHeldArm()
    leader = trossen_leader.Leader('192.168.1.3', connect=lambda _ip: arm)
    with pimm.World(virtual_time=True) as world:
        loop = world.start([leader])
        next(loop)

    np.testing.assert_allclose(arm.arm_goals[-1], np.zeros(6))
    assert arm.mode is Mode.idle
    assert arm.cleaned_up


def test_a_run_that_stops_with_the_link_down_does_not_drive_the_arm_and_still_closes_the_session():
    arm = HandHeldArm()
    bench = Bench(arm)
    bench.tick()
    arm.raises = trossen_leader.trossen_arm.RuntimeError('Broken pipe')
    bench.tick()

    bench.finish()

    assert not arm.arm_goals
    assert arm.cleaned_up


def test_a_stop_during_a_move_answers_the_move_with_an_error_and_parks_the_arm(world: pimm.World):
    arm = HandHeldArm()
    bench = Bench(arm, world)
    bench.tick()
    answer = bench.move(command.JointPosition(START))
    bench.tick(3)

    bench.finish()

    with pytest.raises(RuntimeError, match='stopped'):
        answer.result()
    np.testing.assert_allclose(arm.arm_goals[-1], np.zeros(6))
    assert arm.mode is Mode.idle


def test_a_move_that_pins_a_control_mode_is_refused_and_the_arm_stays_free(world: pimm.World):
    """The leader runs only its native position law, so a move under another law is not a move it can make."""
    bench = Bench(HandHeldArm(), world)
    bench.tick()

    answer = bench.move(
        command.JointPosition(
            START, mode=command.Impedance(kq=(1.0,) * 6, kqd=(0.1,) * 6, kx=(1.0,) * 6, kxd=(0.1,) * 6)
        )
    )
    bench.until_done(answer)

    with pytest.raises(NotImplementedError):
        answer.result()
    assert not bench.arm.arm_goals
    assert bench.arm.mode is Mode.external_effort


def test_a_move_that_waits_behind_a_move_that_a_stop_ends_is_refused_and_does_not_drive_the_arm(world: pimm.World):
    arm = HandHeldArm()
    bench = Bench(arm, world)
    bench.tick()
    first = bench.move(command.JointPosition(START))
    second = bench.move(command.JointPosition(HELD))
    bench.tick(3)

    bench.finish()

    for answer in (first, second):
        with pytest.raises(RuntimeError, match='stop'):
            answer.result()
    assert [goal for goal in arm.arm_goals if not np.allclose(goal, np.zeros(6))] == [START.tolist()]


def test_a_move_whose_arm_does_not_go_free_on_arrival_answers_the_fault(world: pimm.World):
    """An arm left in position mode fights the hand on it, so the move is not a success."""
    arm = HandHeldArm()
    bench = Bench(arm, world)
    bench.tick()
    answer = bench.move(command.JointPosition(START))
    bench.tick()
    arm.write_raises = trossen_leader.trossen_arm.RuntimeError('Broken pipe')

    bench.until_done(answer)

    with pytest.raises(DeviceFault):
        answer.result()
    [fault] = bench.faults(bench.joints)
    assert fault.kind is FaultKind.ARM
