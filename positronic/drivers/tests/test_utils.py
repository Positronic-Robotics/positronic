"""When a device counts as arrived, and what a caller waiting on it hears."""

import logging
import pickle
import time

import numpy as np
import pytest

import pimm
from pimm.tests.testing import FakeCall, MockClock, Passive, wire_call
from pimm.time import EMITTED_WALL, EMITTED_WORLD
from positronic import telemetry
from positronic.drivers.utils import (
    _GRIP_TIMEOUT_S,
    ButtonHold,
    MoveAbandoned,
    Moves,
    MoveStatus,
    StallRefusal,
    grip_setpoint,
)
from positronic.telemetry_keys import ATTR_COMMAND_AGE_MS, ATTR_COMMAND_SYNC, SPAN_DRIVER_COMMAND
from positronic.tests.testing_coutils import ManualCommandReceiver

TOL = 0.05


def _accepted(
    target: float | np.ndarray, tol: float = TOL, timeout_s: float = 3.0
) -> tuple[Moves[float], FakeCall[float, MoveStatus]]:
    moves = _unasked()
    call = FakeCall[float, MoveStatus](0.0)
    moves.accept(call, target, tol, now=0.0, timeout_s=timeout_s)
    return moves, call


def test_an_abandoned_move_survives_the_trip_to_another_process():
    """A driver in a background process answers over a pipe, and an exception is rebuilt from its args."""
    assert isinstance(pickle.loads(pickle.dumps(MoveAbandoned())), MoveAbandoned)


def test_a_device_within_tolerance_has_arrived():
    moves, call = _accepted(0.0)

    assert moves.settle(TOL / 2, now=0.1) is MoveStatus.ARRIVED
    assert not moves.active and not moves.errored
    moves.answer()
    assert call.answered and call.exception is None
    assert call.result is MoveStatus.ARRIVED


def test_a_settled_move_waits_for_the_driver_to_publish_before_it_is_answered():
    """Answering before the state that says so is out hands the caller the sample from mid-travel."""
    moves, call = _accepted(0.0)

    assert moves.settle(TOL / 2, now=0.1) is MoveStatus.ARRIVED
    assert not call.answered, 'settling is not answering'
    assert not moves.active, 'the device is free, whatever its asker has been told'

    moves.answer()
    assert call.answered


def test_a_device_still_moving_keeps_the_caller_waiting():
    moves, call = _accepted(1.0)

    assert moves.settle(0.0, now=0.1) is MoveStatus.MOVING
    assert not call.answered
    assert moves.active


def test_a_device_that_never_arrives_fails_the_caller_rather_than_holding_it():
    """Fingers stopped by what they are holding never reach their target."""
    moves, call = _accepted(1.0)

    assert moves.settle(0.4, now=3.0) is MoveStatus.GAVE_UP
    moves.answer()
    assert isinstance(call.exception, TimeoutError)
    assert 'stopped at 0.4' in str(call.exception)
    assert not moves.active and moves.errored


def test_a_device_out_of_time_but_at_its_target_has_arrived():
    """Arrival is judged before the clock: a move that lands on the deadline succeeded."""
    moves, call = _accepted(1.0)

    assert moves.settle(1.0, now=3.0) is MoveStatus.ARRIVED
    moves.answer()
    assert call.exception is None
    assert not moves.errored


def test_an_arm_arrives_only_once_every_joint_is_within_tolerance():
    """A move is over when the whole arm is there, not when most of it is."""
    moves, call = _accepted(np.zeros(5), tol=0.02)

    assert moves.settle(np.array([0.0, 0.0, 0.0, 0.0, 0.5]), now=0.1) is MoveStatus.MOVING
    assert moves.settle(np.full(5, 0.01), now=0.2) is MoveStatus.ARRIVED
    moves.answer()
    assert call.answered and call.exception is None


def test_a_move_that_arrives_clears_the_error_left_by_one_that_did_not():
    """ERROR stands until a move genuinely lands, so a caller cannot read the arm as sound in between."""
    moves, _ = _accepted(1.0)
    moves.settle(0.4, now=3.0)
    assert moves.errored

    moves.accept(FakeCall[float, MoveStatus](0.0), 1.0, TOL, now=3.0, timeout_s=3.0)
    assert moves.settle(1.0, now=3.1) is MoveStatus.ARRIVED
    assert not moves.errored


def _unasked() -> Moves[float]:
    """Moves driven by hand rather than asked for: nothing is bound to either way of asking."""
    handler = pimm.calls.ControlSystemHandler[float, MoveStatus](Passive())
    return Moves[float](handler, ManualCommandReceiver())


@pytest.fixture
def asking():
    """The two ways a gripper is asked for a width: a caller wired to the moves it serves, so a test asks
    the way a client does, and the stream its setpoints arrive on."""
    caller = pimm.calls.ControlSystemCaller[float, MoveStatus](Passive())
    handler = pimm.calls.ControlSystemHandler[float, MoveStatus](Passive())
    stream = ManualCommandReceiver()
    with pimm.World() as world:
        wire_call(world, caller, handler)
        yield caller, Moves[float](handler, stream), stream


def test_a_grip_target_that_is_no_width_is_refused_rather_than_saturated(asking):
    """``min``/``max`` turn NaN into a bound, so an unchecked target would close the fingers at full force."""
    ask, moves, _ = asking
    answer = ask(float('nan'))

    assert grip_setpoint(moves, grip=0.0, now=0.0) is None
    assert not moves.active
    with pytest.raises(ValueError, match='not a grip width'):
        answer.result()


def test_a_streamed_grip_target_that_is_no_width_leaves_the_fingers_alone(asking):
    """A command stream cannot end the run, so a malformed target is dropped and the last one stands."""
    _, moves, stream = asking
    stream.push(float('inf'))

    assert grip_setpoint(moves, grip=0.4, now=0.0) is None


def test_a_grip_call_takes_the_fingers_until_it_arrives(asking):
    ask, moves, _ = asking
    answer = ask(0.7)

    assert grip_setpoint(moves, grip=0.0, now=0.0) == 0.7
    assert moves.active
    assert grip_setpoint(moves, grip=0.3, now=0.1) is None, 'commanded again mid-travel'
    assert grip_setpoint(moves, grip=0.7, now=0.2) is None
    assert not moves.active
    moves.answer()
    assert answer.result() is MoveStatus.ARRIVED


def test_a_grip_that_gives_up_hands_back_the_width_the_fingers_stopped_at(asking):
    """The answer waits for the driver to write the width handed back here, so the fingers stop first."""
    ask, moves, _ = asking
    answer = ask(1.0)
    grip_setpoint(moves, grip=0.0, now=0.0)

    assert grip_setpoint(moves, grip=0.42, now=_GRIP_TIMEOUT_S) == 0.42
    assert not moves.active and moves.errored
    assert not answer.done(), 'the fingers are still on the width they missed'

    moves.answer()
    with pytest.raises(TimeoutError, match='stopped at 0.42'):
        answer.result()


def test_a_grip_asked_for_past_the_range_is_tracked_against_a_width_the_fingers_report(asking):
    """The fingers read back 0..1, so a move aimed past that would sit at the endpoint until its deadline."""
    ask, moves, _ = asking
    answer = ask(1.5)

    assert grip_setpoint(moves, grip=0.0, now=0.0) == 1.0
    assert grip_setpoint(moves, grip=1.0, now=0.1) is None
    moves.answer()
    assert answer.result() is MoveStatus.ARRIVED


def test_a_streamed_grip_waits_for_the_call_queue_to_be_empty(asking):
    """A signal holds only its latest value, so a stream read in the same tick as a call would be lost."""
    ask, moves, stream = asking
    stream.push(0.25)
    ask(0.9)

    assert grip_setpoint(moves, grip=0.0, now=0.0) == 0.9
    assert grip_setpoint(moves, grip=0.9, now=0.1) is None  # the call arrives
    moves.answer()
    assert grip_setpoint(moves, grip=0.9, now=0.2) == 0.25  # the stream, still waiting
    assert grip_setpoint(moves, grip=0.25, now=0.3) is None


def test_how_long_a_move_gets_is_the_driver_s_to_say():
    """An arm ramping to a capped speed needs longer for a longer trip than fingers closing on an object."""
    brief, brief_call = _accepted(1.0, timeout_s=1.0)
    patient, patient_call = _accepted(1.0, timeout_s=10.0)

    assert brief.settle(0.0, now=2.0) is MoveStatus.GAVE_UP
    brief.answer()
    assert isinstance(brief_call.exception, TimeoutError)
    assert patient.settle(0.0, now=2.0) is MoveStatus.MOVING
    assert not patient_call.answered


def test_a_run_that_dies_hands_what_killed_it_to_the_move_in_flight():
    """The asker is blocked on an answer, and a driver that stops looping will never produce one."""
    moves, call = _accepted(1.0)

    moves.fail(RuntimeError('the bus went away'))

    assert isinstance(call.exception, RuntimeError)
    assert not moves.active and moves.errored


def test_a_run_that_dies_with_nothing_in_flight_has_nobody_to_tell():
    moves = _unasked()

    moves.fail(RuntimeError('the bus went away'))

    assert not moves.active and not moves.errored


def test_a_settled_move_holds_the_device_against_the_next_one(asking):
    """Taking another move first would put BUSY over the state the settled move's asker is owed."""
    ask, moves, _ = asking
    ask(0.0)
    accepted = moves.next_request()
    assert isinstance(accepted, pimm.calls.Call)
    moves.accept(accepted, 0.0, TOL, now=0.0, timeout_s=3.0)
    ask(1.0)

    assert moves.settle(TOL / 2, now=0.1) is MoveStatus.ARRIVED
    assert moves.next_request() is None, 'settled, and its asker not yet told'

    moves.answer()
    assert isinstance(moves.next_request(), pimm.calls.Call)


def test_a_device_still_travelling_is_asked_for_nothing(asking):
    """A setpoint applied mid-travel fights the move, and its asker is owed the arrival it was promised."""
    ask, moves, stream = asking
    ask(1.0)
    travelling = moves.next_request()
    assert isinstance(travelling, pimm.calls.Call)
    moves.accept(travelling, 1.0, TOL, now=0.0, timeout_s=3.0)

    stream.push(0.25)
    ask(0.5)

    assert moves.next_request() is None
    assert moves.settle(0.0, now=0.1) is MoveStatus.MOVING


def test_a_run_that_dies_with_one_move_settled_and_another_in_flight_answers_both():
    """One outcome each: the settled move earned its answer, the travelling one is owed what killed it."""
    moves, landed = _accepted(0.0)
    moves.settle(TOL / 2, now=0.1)
    travelling = FakeCall[float, MoveStatus](0.0)
    moves.accept(travelling, 1.0, TOL, now=0.1, timeout_s=3.0)

    moves.fail(RuntimeError('the bus went away'))

    assert landed.answered and landed.exception is None
    assert isinstance(travelling.exception, RuntimeError)


def test_a_run_that_dies_after_a_move_settled_still_hands_over_the_outcome():
    """The move is over; what killed the run afterwards did not change that."""
    moves, call = _accepted(0.0)
    moves.settle(TOL / 2, now=0.1)

    moves.fail(RuntimeError('the bus went away'))

    assert call.answered and call.exception is None


def _command_spans(tmp_path):
    return [s for s in telemetry.read_spans(telemetry.spans_path(tmp_path, 'arm')) if s.name == SPAN_DRIVER_COMMAND]


def test_a_streamed_setpoint_is_timed_from_its_read_to_its_apply_with_its_age_at_the_read(asking, tmp_path):
    _, moves, stream = asking
    stream.push(0.25, ts=time.monotonic_ns() - 5_000_000)  # emitted 5 ms before the driver reads it
    with telemetry.bind(tmp_path, 'arm', 'run'):
        before = time.time_ns()
        assert moves.next_request() == 0.25
        receipt = moves.take()
        assert receipt is not None
        time.sleep(0.002)
        receipt.applied()
        after = time.time_ns()

    (span,) = _command_spans(tmp_path)
    assert before <= span.start_ns and span.start_ns + 2_000_000 <= span.end_ns <= after
    assert span.attrs[ATTR_COMMAND_SYNC] is False
    assert 5.0 <= span.attrs[ATTR_COMMAND_AGE_MS] < 1000.0


def test_a_call_is_timed_from_its_read_to_its_apply_and_carries_no_age(asking, tmp_path):
    ask, moves, _ = asking
    ask(0.7)
    with telemetry.bind(tmp_path, 'arm', 'run'):
        assert isinstance(moves.next_request(), pimm.calls.Call)
        receipt = moves.take()
        assert receipt is not None
        receipt.applied()

    (span,) = _command_spans(tmp_path)
    assert span.attrs[ATTR_COMMAND_SYNC] is True
    assert ATTR_COMMAND_AGE_MS not in span.attrs


def test_a_read_of_nothing_hands_over_no_receipt_of_the_request_before(asking):
    """A driver that takes a receipt after a read of nothing must not time the request it read before."""
    _, moves, stream = asking
    stream.push(0.25)
    moves.next_request()
    assert moves.next_request() is None

    assert moves.take() is None


def test_a_receipt_is_handed_over_once(asking):
    """Two paths of one driver that each take the receipt must not each time the request."""
    _, moves, stream = asking
    stream.push(0.25)
    moves.next_request()

    assert moves.take() is not None
    assert moves.take() is None


def test_a_receipt_applied_twice_records_one_span(asking, tmp_path):
    """A driver can write one target to the device more than once, and each write applies its receipt."""
    _, moves, stream = asking
    stream.push(0.25)
    with telemetry.bind(tmp_path, 'arm', 'run'):
        moves.next_request()
        receipt = moves.take()
        assert receipt is not None
        receipt.applied()
        receipt.applied()

    assert len(_command_spans(tmp_path)) == 1


def test_a_call_and_a_setpoint_that_waited_through_a_stall_of_the_loop_are_refused(asking):
    """Their askers may have given up on them while the loop did not run."""
    ask, moves, stream = asking
    moves.resumed(now=0.0)
    late = ask(0.9)
    stream.push(0.25)
    stalled = RuntimeError('stalled')

    assert moves.refuse_after_stall(now=Moves.STALL_S + 1, stalled=stalled) is StallRefusal.REFUSED
    with pytest.raises(RuntimeError, match='stalled'):
        late.result()
    assert moves.next_request() is None
    assert moves.refuse_after_stall(now=Moves.STALL_S + 2, stalled=stalled) is StallRefusal.NO_STALL


def test_a_call_after_a_short_stall_of_the_loop_is_taken(asking):
    ask, moves, _ = asking
    moves.resumed(now=0.0)
    ask(0.9)

    assert moves.refuse_after_stall(now=Moves.STALL_S - 1, stalled=RuntimeError('stalled')) is StallRefusal.NO_STALL
    assert grip_setpoint(moves, grip=0.0, now=Moves.STALL_S - 1) == 0.9


def test_the_calls_behind_a_move_in_flight_through_a_stall_are_refused_when_it_ends(asking):
    ask, moves, _ = asking
    moves.resumed(now=0.0)
    ask(0.9)
    assert grip_setpoint(moves, grip=0.0, now=0.0) == 0.9
    late = ask(0.1)
    moves.yielded(now=Moves.STALL_S + 1)

    stalled = RuntimeError('stalled')
    assert moves.refuse_after_stall(now=Moves.STALL_S + 1, stalled=stalled) is StallRefusal.WAITS_FOR_MOVE
    assert grip_setpoint(moves, grip=0.9, now=Moves.STALL_S + 1) is None  # the move in flight arrives
    moves.answer()
    assert moves.refuse_after_stall(now=Moves.STALL_S + 2, stalled=stalled) is StallRefusal.REFUSED
    with pytest.raises(RuntimeError, match='stalled'):
        late.result()


@pytest.mark.parametrize('age_s', [0.0, ButtonHold.HOLD_S + 0.2, 5.0], ids=['fresh', 'just past', 'long ago'])
def test_a_true_beat_holds_the_button_only_within_hold_s_of_its_emit(age_s):
    """A beat that waited, behind a stalled sender or a driver that did not read, is no hold when it is read."""
    beats = ManualCommandReceiver[bool]()
    beats.push(True, ts=time.monotonic_ns() - int(age_s * 1e9))

    assert ButtonHold(beats).held(MockClock(100.0)) is (age_s <= ButtonHold.HOLD_S)


class _OneMessage(pimm.SignalReceiver[bool]):
    def __init__(self, message: pimm.Message[bool]) -> None:
        self._message = message

    def read(self) -> pimm.Message[bool]:
        return self._message


def test_a_true_beat_with_no_emit_stamp_is_no_hold_and_logs_an_error(caplog):
    unstamped = pimm.Message(True, pimm.Time(**{EMITTED_WORLD: time.monotonic_ns()}))

    with caplog.at_level(logging.ERROR, logger='positronic.drivers.utils'):
        assert ButtonHold(_OneMessage(unstamped)).held(MockClock(100.0)) is False

    assert any(EMITTED_WALL in record.getMessage() for record in caplog.records)
