"""Completion delivery and time accounting without a control-system dependency."""

import concurrent.futures
import contextvars
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace
from typing import cast

import pytest

from pimm.time import Time
from positronic import telemetry, telemetry_keys
from positronic.eval import InferenceCharge
from positronic.policy import executor as module
from positronic.policy.base import Capabilities, NotAnswered, Policy, PolicyEnd, QueueFull, Step, prepare
from positronic.policy.episode_log import EpisodeLog
from positronic.policy.executor import ExecutionRuntime, Executor, WaitResult, WaitStatus, _UnchargedAnswer
from positronic.policy.keys import OBS


@pytest.fixture
def executors():
    created = []

    def make(*, simulated=True, charge=InferenceCharge.NONE, max_real_time_factor=None, max_in_flight=16):
        now = [0]
        runtime = Executor(
            lambda: now[0],
            simulated=simulated,
            charge=charge,
            max_real_time_factor=max_real_time_factor,
            max_in_flight=max_in_flight,
        )
        created.append(runtime)
        return runtime, now

    yield make
    for runtime in created:
        runtime.close()


def test_worker_span_keeps_parent_after_processor_yields(executors, tmp_path):
    runtime, _ = executors()
    release = threading.Event()

    def work():
        assert release.wait(timeout=5)
        with telemetry.span('worker_child'):
            return 42

    class Submit(Policy):
        @telemetry.instrument(profile=telemetry.Level.STEP)
        def run(self, runtime, capabilities: Capabilities):
            yield
            answer = runtime.submit(work)
            yield Step({}, 1)
            assert answer.result() == 42
            yield Step({}, 2)
            return PolicyEnd.COMPLETE

    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'async-stack'):
        with prepare(Submit().run(runtime, Capabilities())) as run, closing(runtime):
            try:
                assert run.send(runtime.start_resumption()) == Step({}, 1)
                release.set()
                assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
                assert run.send(runtime.start_resumption()) == Step({}, 2)
            finally:
                release.set()

    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    calls = sorted((s for s in spans if s.name == 'submit'), key=lambda s: s.start_ns)
    [worker] = [s for s in spans if s.name == telemetry_keys.SPAN_POLICY_SUBMIT]
    [child] = [s for s in spans if s.name == 'worker_child']
    assert len(calls) == 2
    assert all(s.parent_id is None for s in calls)
    assert telemetry_keys.ATTR_SAMPLE_AGE_MS not in worker.attrs
    assert worker.parent_id == calls[0].span_id
    assert child.parent_id == worker.span_id
    assert calls[0].end_ns <= child.start_ns <= child.end_ns <= worker.end_ns <= calls[1].start_ns


@pytest.mark.parametrize('read_first', [False, True])
def test_completion_is_delivered_once_independently_of_result_reads(executors, read_first):
    runtime, _ = executors()
    answer = cast(_UnchargedAnswer[int], runtime.submit(lambda: 42))
    assert answer.call.result(timeout=1) == 42
    runtime.start_resumption()
    assert runtime.has_ready_answers()
    if read_first:
        assert answer.result() == 42
    assert runtime.has_ready_answers() is not read_first
    assert runtime.has_pending
    assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    assert not runtime.has_pending
    assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.CAN_ADVANCE)
    assert runtime.has_ready_answers() is not read_first
    assert answer.result() == 42
    assert not runtime.has_ready_answers()
    assert runtime.take_completed() == ()


def test_submission_and_bounded_wait_do_not_wait_out_a_worker(executors):
    runtime, now = executors()
    release = threading.Event()
    try:
        answer = runtime.submit(lambda: release.wait(timeout=2))
        assert not answer.done()
        assert not runtime.has_ready_answers()
        assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.TIMED_OUT)
        assert runtime.take_completed() == ()
        assert now == [0]
        with pytest.raises(NotAnswered):
            answer.result()
        with pytest.raises(NotAnswered):
            _ = answer.elapsed_sec
        with pytest.raises(NotAnswered):
            _ = answer.execution_sec
    finally:
        release.set()
    assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.CAN_ADVANCE)


def test_uncharged_completion_during_polling_wakes_before_time_can_advance(
    executors: Callable[[], tuple[Executor, list[int]]], monkeypatch: pytest.MonkeyPatch
):
    runtime, _ = executors()
    release = threading.Event()
    answer = cast(_UnchargedAnswer[bool], runtime.submit(release.wait, 2))
    done = answer.call.done

    def finish_after_poll():
        finished = done()
        release.set()
        assert answer.call.result(timeout=1)
        return finished

    monkeypatch.setattr(answer.call, 'done', finish_after_poll)
    assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    runtime.start_resumption()
    assert answer.result()


def test_fast_call_completes_while_another_worker_is_pending(executors):
    runtime, _ = executors(max_in_flight=2)
    release = threading.Event()
    slow = runtime.submit(lambda: release.wait(timeout=2))
    try:
        fast = cast(_UnchargedAnswer[int], runtime.submit(lambda: 42))
        assert fast.call.result(timeout=1) == 42
        assert not runtime.has_ready_answers()
        assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.ANSWERS_READY, (fast,))
        assert not fast.done()
        assert not runtime.has_ready_answers()
        with pytest.raises(NotAnswered):
            fast.result()
        runtime.start_resumption()
        assert runtime.has_ready_answers()
        with pytest.raises(QueueFull):
            runtime.submit(lambda: None)
        assert fast.result() == 42
        assert not runtime.has_ready_answers()
        assert runtime.has_pending
        assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.TIMED_OUT)
    finally:
        release.set()
    assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.ANSWERS_READY, (slow,))


def test_charged_completion_is_hidden_until_its_episode_time(executors, monkeypatch):
    wall = [0]
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic_ns=lambda: wall[0]))
    runtime, now = executors(charge=InferenceCharge.WALL)

    def work():
        wall[0] = 20_000_000
        return 42

    answer = cast(_UnchargedAnswer[int], runtime.submit(work))
    assert answer.call.result(timeout=1) == 42
    for instant in (0, 19_999_999):
        now[0] = instant
        assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.CAN_ADVANCE)
        assert runtime.has_pending
        assert not answer.done()
        assert not runtime.has_ready_answers()
        with pytest.raises(NotAnswered):
            _ = answer.elapsed_sec
        with pytest.raises(NotAnswered):
            _ = answer.execution_sec
    now[0] = 20_000_000
    assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    runtime.start_resumption()
    assert runtime.has_ready_answers()
    assert answer.elapsed_sec == answer.execution_sec == 0.02
    assert answer.result() == 42
    assert not runtime.has_ready_answers()


@pytest.mark.parametrize(
    'simulated, charge',
    [
        (False, InferenceCharge.NONE),
        (False, InferenceCharge.WALL),
        (True, InferenceCharge.WALL),
        (True, InferenceCharge.NONE),
    ],
)
def test_durations_measure_the_call_and_ignore_late_reads(executors, monkeypatch, simulated, charge):
    wall = [0]
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic_ns=lambda: wall[0]))
    runtime, now = executors(simulated=simulated, charge=charge)
    started, release = threading.Event(), threading.Event()

    def work():
        started.set()
        assert release.wait(timeout=2)
        wall[0] = 50_000_000
        return 42

    answer = cast(_UnchargedAnswer[int], runtime.submit(work))
    try:
        assert started.wait(timeout=1)
    finally:
        release.set()
    assert answer.call.result(timeout=1) == 42
    now[0] = 50_000_000
    expected = 0.0 if simulated and charge is InferenceCharge.NONE else 0.05
    runtime.start_resumption()
    assert answer.elapsed_sec == answer.execution_sec == expected
    runtime.take_completed()
    assert runtime.has_ready_answers()
    wall[0] = now[0] = 1_000_000_000
    assert answer.elapsed_sec == answer.execution_sec == expected
    assert answer.result() == 42
    assert not runtime.has_ready_answers()
    assert answer.elapsed_sec == answer.execution_sec == expected


def _stub_futures_wait(monkeypatch, wait) -> None:
    """Replace the ``concurrent.futures.wait`` of the executor module with ``wait``."""
    futures = SimpleNamespace(wait=wait, FIRST_COMPLETED=concurrent.futures.FIRST_COMPLETED)
    monkeypatch.setattr(module, 'concurrent', SimpleNamespace(futures=futures))


def test_charged_wait_is_bounded_by_the_time_still_owed(executors, monkeypatch):
    wall = [0]
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic_ns=lambda: wall[0]))
    runtime, now = executors(charge=InferenceCharge.WALL)
    release = threading.Event()
    runtime.submit(lambda: release.wait(timeout=2))
    waits = []

    def wait(futures, *, timeout, return_when):
        waits.append(timeout)
        wall[0] += round(timeout * 1e9)

    _stub_futures_wait(monkeypatch, wait)
    try:
        now[0] = 10_000_000
        assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.TIMED_OUT)
        assert runtime.wait(timeout_sec=0.003) == WaitResult(WaitStatus.TIMED_OUT)
        assert runtime.wait(timeout_sec=0.1) == WaitResult(WaitStatus.CAN_ADVANCE)
        assert waits == pytest.approx([0.003, 0.007])
        assert now == [10_000_000]
    finally:
        release.set()


def _fake_wall(monkeypatch) -> list[int]:
    """A wall clock that only a sleep of the executor module moves."""
    wall = [0]

    def sleep(seconds: float) -> None:
        wall[0] += round(seconds * 1e9)

    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic_ns=lambda: wall[0], sleep=sleep))
    return wall


def test_a_paced_clock_waits_until_the_wall_clock_allows_its_time(executors, monkeypatch):
    wall = _fake_wall(monkeypatch)
    runtime, now = executors(max_real_time_factor=0.5)
    now[0] = 3_000_000_000
    runtime.hold_pace()
    assert wall == [6_000_000_000]
    runtime.hold_pace()
    assert wall == [6_000_000_000]


def test_a_paced_clock_under_its_rate_never_waits(executors, monkeypatch):
    wall = _fake_wall(monkeypatch)
    runtime, now = executors(max_real_time_factor=0.5)
    for step in range(1, 5):
        wall[0] = step * 1_000_000_000
        now[0] = step * 400_000_000
        runtime.hold_pace()
        assert wall == [step * 1_000_000_000]


def test_a_paced_clock_runs_ahead_of_its_rate_by_its_credit_and_no_more(executors, monkeypatch):
    wall = _fake_wall(monkeypatch)
    runtime, now = executors(max_real_time_factor=0.5)
    wall[0] = 100_000_000_000
    now[0] = 1_000_000_000
    runtime.hold_pace()
    assert wall == [100_000_000_000]
    for clock_ns in (1_500_000_000, 2_000_000_000):
        now[0] = clock_ns
        runtime.hold_pace()
        assert wall == [100_000_000_000]
    now[0] = 2_500_000_000
    runtime.hold_pace()
    assert wall == [101_000_000_000]


def test_a_paced_clock_that_jumps_past_its_credit_after_a_slow_stretch_waits(executors, monkeypatch):
    wall = _fake_wall(monkeypatch)
    runtime, now = executors(max_real_time_factor=0.5)
    wall[0] = 100_000_000_000
    now[0] = 1_000_000_000
    runtime.hold_pace()
    now[0] = 4_000_000_000
    runtime.hold_pace()
    assert wall == [104_000_000_000]


def test_a_paced_clock_counts_the_wall_time_of_a_long_tick_toward_its_rate(executors, monkeypatch):
    wall = _fake_wall(monkeypatch)
    runtime, now = executors(max_real_time_factor=1.0)
    for step in range(1, 4):
        wall[0] = step * 3_000_000_000
        now[0] = step * 2_000_000_000
        runtime.hold_pace()
        assert wall == [step * 3_000_000_000]


def test_a_paced_clock_counts_the_charged_time_of_a_call(executors, monkeypatch):
    wall = _fake_wall(monkeypatch)
    runtime, now = executors(charge=InferenceCharge.WALL, max_real_time_factor=0.5)

    def work():
        wall[0] = 20_000_000
        return 42

    answer = runtime.submit(work)
    assert answer.call.result(timeout=1) == 42
    now[0] = 20_000_000
    runtime.hold_pace()
    assert wall == [40_000_000]
    assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))


@pytest.mark.parametrize('simulated, factor', [(False, 0.5), (True, None)])
def test_a_clock_with_no_cap_on_its_rate_never_waits(executors, monkeypatch, simulated, factor):
    wall = _fake_wall(monkeypatch)
    runtime, now = executors(simulated=simulated, max_real_time_factor=factor)
    now[0] = 3_000_000_000
    runtime.hold_pace()
    assert wall == [0]


@pytest.mark.parametrize('factor', [0.0, -1.0, float('nan'), float('inf')])
def test_a_cap_on_the_clock_rate_is_positive_and_finite(factor):
    with pytest.raises(ValueError, match='max_real_time_factor'):
        Executor(lambda: 0, simulated=True, charge=InferenceCharge.WALL, max_real_time_factor=factor)


def _run_server_charged(executors, monkeypatch, *, wall_ns, reports, charge=InferenceCharge.SERVER):
    """Submit a call that takes ``wall_ns`` of wall time and reports each of ``reports`` seconds of server time."""
    wall = [0]
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic_ns=lambda: wall[0]))
    runtime, now = executors(charge=charge)

    def work():
        for seconds in reports:
            module.report_server_time(seconds)
        wall[0] = wall_ns
        return 42

    answer = cast(_UnchargedAnswer[int], runtime.submit(work))
    assert answer.call.result(timeout=1) == 42
    return runtime, now, answer


def test_server_charge_shows_the_answer_after_the_reported_server_time(executors, monkeypatch):
    runtime, now, answer = _run_server_charged(executors, monkeypatch, wall_ns=2_000_000_000, reports=[0.25, 0.05])
    now[0] = 299_999_999
    assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.CAN_ADVANCE)
    assert not answer.done()
    now[0] = 300_000_000
    assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    runtime.start_resumption()
    assert answer.elapsed_sec == answer.execution_sec == pytest.approx(0.3)
    assert answer.result() == 42


def test_server_charge_takes_the_wall_time_of_a_call_that_reports_none(executors, monkeypatch):
    runtime, now, answer = _run_server_charged(executors, monkeypatch, wall_ns=20_000_000, reports=[])
    now[0] = 19_999_999
    runtime.start_resumption()
    assert not answer.done()
    now[0] = 20_000_000
    assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    runtime.start_resumption()
    assert answer.elapsed_sec == answer.execution_sec == 0.02


def test_server_charge_of_a_call_that_reports_none_includes_its_wait_for_a_worker(executors, monkeypatch):
    wall = [0]
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic_ns=lambda: wall[0]))
    runtime, now = executors(charge=InferenceCharge.SERVER)
    release = threading.Event()

    def occupy_the_worker():
        assert release.wait(timeout=2)
        wall[0] = 10_000_000

    def work():
        wall[0] = 30_000_000
        return 42

    with ThreadPoolExecutor(max_workers=1) as workers:
        runtime._submit_on(workers, 2, occupy_the_worker)
        answer = cast(_UnchargedAnswer[int], runtime._submit_on(workers, 2, work))
        release.set()
        assert answer.call.result(timeout=1) == 42
    now[0] = 30_000_000
    assert runtime.wait(timeout_sec=0).status is WaitStatus.ANSWERS_READY
    runtime.start_resumption()
    assert answer.elapsed_sec == answer.execution_sec == 0.03


@pytest.mark.parametrize(('reported', 'charged'), [(0.45, 0.371), (0.3, 0.371), (0.004, 0.004)])
def test_a_fixed_model_call_time_replaces_the_reported_time_of_model_calls_only(
    executors, monkeypatch, reported, charged
):
    monkeypatch.setenv(module.MODEL_CALL_MS_ENV, '371')
    runtime, now, answer = _run_server_charged(executors, monkeypatch, wall_ns=2_000_000_000, reports=[reported])
    now[0] = round(charged * 1e9)
    assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    assert answer.elapsed_sec == answer.execution_sec == pytest.approx(charged)


def test_wall_charge_ignores_a_reported_server_time(executors, monkeypatch):
    runtime, now, answer = _run_server_charged(
        executors, monkeypatch, wall_ns=20_000_000, reports=[0.005], charge=InferenceCharge.WALL
    )
    now[0] = 20_000_000
    assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    runtime.start_resumption()
    assert answer.elapsed_sec == answer.execution_sec == 0.02


def test_server_charge_holds_the_world_while_the_call_runs(executors):
    runtime, now = executors(charge=InferenceCharge.SERVER)
    release = threading.Event()

    def work():
        assert release.wait(timeout=2)
        module.report_server_time(0.01)

    answer = runtime.submit(work)
    try:
        assert runtime.wait(timeout_sec=0.05) == WaitResult(WaitStatus.TIMED_OUT)
    finally:
        release.set()
    assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.CAN_ADVANCE)
    assert now == [0]
    now[0] = 10_000_000
    assert runtime.wait(timeout_sec=0) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))


def test_worker_span_holds_the_time_that_the_server_charge_costs(executors, tmp_path):
    runtime, _ = executors(charge=InferenceCharge.SERVER)
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'charged'):
        cast(_UnchargedAnswer[None], runtime.submit(module.report_server_time, 0.125)).call.result(timeout=5)
    spans = telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS))
    [worker] = [s for s in spans if s.name == telemetry_keys.SPAN_POLICY_SUBMIT]
    assert worker.attrs[telemetry_keys.ATTR_CHARGED_MS] == pytest.approx(125.0)


@pytest.mark.parametrize('charge', list(InferenceCharge))
def test_real_execution_never_waits_for_simulated_time(executors, charge, monkeypatch):
    runtime, now = executors(simulated=False, charge=charge)

    def forbidden_wait(*args, **kwargs):
        pytest.fail('Real execution waited for simulated time')

    _stub_futures_wait(monkeypatch, forbidden_wait)
    release = threading.Event()
    try:
        answer = cast(_UnchargedAnswer[int], runtime.submit(lambda: (release.wait(timeout=2), 42)[1]))
        assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.CAN_ADVANCE)
        decision = runtime.start_resumption()
        assert not answer.done()
    finally:
        release.set()
    assert answer.call.result(timeout=1) == 42
    assert not answer.done()
    assert not runtime.has_ready_answers()
    assert runtime.start_resumption() == decision
    assert answer.done()
    assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    assert now == [0]
    assert answer.result() == 42


def test_cancelling_running_work_releases_capacity_only_when_it_finishes(executors):
    runtime, _ = executors(max_in_flight=1)
    started, release = threading.Event(), threading.Event()

    def work():
        started.set()
        assert release.wait(timeout=2)

    answer = runtime.submit(work)
    try:
        assert started.wait(timeout=1)
        answer.cancel()
        assert not answer.done()
        with pytest.raises(QueueFull):
            runtime.submit(lambda: None)
    finally:
        release.set()
    assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    assert not answer.done()
    runtime.start_resumption()
    assert answer.done()
    assert not runtime.has_ready_answers()
    runtime.submit(lambda: None)


@pytest.mark.parametrize('completed_first', [False, True])
def test_cancelled_failure_is_reported_once(executors, caplog, completed_first):
    runtime, _ = executors(max_in_flight=1)
    started, release = threading.Event(), threading.Event()

    def work():
        started.set()
        assert release.wait(timeout=2)
        raise ValueError('cancelled failure')

    answer = runtime.submit(work)
    try:
        assert started.wait(timeout=1)
        if completed_first:
            release.set()
            assert runtime.wait(timeout_sec=1).status is WaitStatus.ANSWERS_READY
        answer.cancel()
    finally:
        release.set()
    if not completed_first:
        assert runtime.wait(timeout_sec=1).status is WaitStatus.ANSWERS_READY
    assert not runtime.has_ready_answers()
    runtime.take_completed()
    runtime.close()
    assert caplog.text.count('cancelled failure') == 1


def test_failure_notifies_and_is_raised_by_result(executors, caplog):
    runtime, _ = executors()

    def fail():
        raise ValueError('model failed')

    answer = runtime.submit(fail)
    assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    runtime.start_resumption()
    assert runtime.has_ready_answers()
    assert answer.elapsed_sec == answer.execution_sec == 0.0
    assert runtime.has_ready_answers()
    with pytest.raises(ValueError, match='model failed'):
        answer.result()
    assert not runtime.has_ready_answers()
    runtime.close()
    assert 'model failed' not in caplog.text


def test_unread_failure_is_reported_on_close(executors, caplog):
    runtime, _ = executors()

    def fail():
        raise ValueError('unread failure')

    answer = runtime.submit(fail)
    assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    runtime.close()
    runtime.close()
    assert caplog.text.count('unread failure') == 1


def test_submission_preserves_context_and_keyword_arguments(executors):
    runtime, _ = executors()
    context = contextvars.ContextVar('test_context', default='missing')
    token = context.set('episode')
    try:
        answer = runtime.submit(lambda *, value: (context.get(), value), value=42)
    finally:
        context.reset(token)
    assert runtime.wait(timeout_sec=1) == WaitResult(WaitStatus.ANSWERS_READY, (answer,))
    runtime.start_resumption()
    assert answer.result() == ('episode', 42)


def test_close_waits_for_running_work_and_refuses_new_calls(executors):
    runtime, _ = executors()
    started, release, closed = threading.Event(), threading.Event(), threading.Event()
    finished = threading.Event()

    def work():
        started.set()
        assert release.wait(timeout=2)
        finished.set()

    answer = runtime.submit(work)
    assert started.wait(timeout=1)
    closer = threading.Thread(target=lambda: (runtime.close(), closed.set()))
    closer.start()
    try:
        assert not closed.wait(timeout=0.01)
    finally:
        release.set()
        closer.join(timeout=2)
    assert closed.is_set()
    assert finished.is_set()
    assert not answer.done()
    with pytest.raises(RuntimeError):
        runtime.submit(lambda: None)


def test_close_before_submission_prevents_opening_workers(executors):
    runtime, _ = executors()
    runtime.close()
    runtime.close()
    with pytest.raises(RuntimeError):
        runtime.submit(lambda: None)


@pytest.mark.parametrize('capacity', [1, 3, 20])
def test_all_admitted_calls_can_start_and_unread_answers_hold_capacity(executors, capacity):
    runtime, _ = executors(max_in_flight=capacity)
    started = [threading.Event() for _ in range(capacity)]
    release = threading.Event()

    def work(index):
        started[index].set()
        assert release.wait(timeout=5)
        return index

    answers = [runtime.submit(work, index) for index in range(capacity)]
    try:
        assert all(event.wait(timeout=2) for event in started)
        with pytest.raises(QueueFull):
            runtime.submit(lambda: pytest.fail('Rejected work ran'))
    finally:
        release.set()
    completed = 0
    while completed < capacity:
        result = runtime.wait(timeout_sec=2)
        assert result.status is WaitStatus.ANSWERS_READY
        completed += len(result.completed)
    with pytest.raises(QueueFull):
        runtime.submit(lambda: None)
    runtime.start_resumption()
    assert answers[0].result() == 0
    runtime.submit(lambda: None)
    with pytest.raises(QueueFull):
        runtime.submit(lambda: None)


def test_invisible_or_unread_answer_keeps_capacity(executors, monkeypatch):
    wall = [0]
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic_ns=lambda: wall[0]))
    runtime, now = executors(charge=InferenceCharge.WALL, max_in_flight=1)

    def work():
        wall[0] += 100_000_000
        return 42

    first = cast(_UnchargedAnswer, runtime.submit(work))
    assert first.call.result(timeout=1) == 42
    assert not first.done()
    with pytest.raises(QueueFull):
        runtime.submit(work)
    now[0] = 100_000_000
    assert runtime.take_completed() == (first,)
    assert not first.done()
    runtime.start_resumption()
    assert first.done()
    with pytest.raises(QueueFull):
        runtime.submit(work)
    assert first.result() == 42
    runtime.submit(work)


@pytest.mark.parametrize('fails', [False, True])
def test_consuming_none_or_failure_frees_capacity(executors, fails):
    runtime, _ = executors(max_in_flight=1)

    def work():
        if fails:
            raise ValueError('failed')

    answer = runtime.submit(work)
    assert runtime.wait(timeout_sec=1).status is WaitStatus.ANSWERS_READY
    runtime.start_resumption()
    with pytest.raises(QueueFull):
        runtime.submit(lambda: None)
    if fails:
        with pytest.raises(ValueError, match='failed'):
            answer.result()
    else:
        assert answer.result() is None
    runtime.submit(lambda: None)


@pytest.mark.parametrize('capacity', [0, -1, True, 1.5])
def test_capacity_must_be_a_positive_integer(executors, capacity):
    with pytest.raises(ValueError, match='max_in_flight'):
        executors(max_in_flight=capacity)
    runtime, _ = executors()
    with pytest.raises(ValueError, match='max_in_flight'):
        ExecutionRuntime(runtime, max_in_flight=capacity)


def test_execution_limits_are_independent_and_share_completions(executors):
    runtime, now = executors(max_in_flight=1)
    started = [threading.Event() for _ in range(4)]
    release = threading.Event()

    def work(index):
        started[index].set()
        assert release.wait(timeout=5)
        return index

    with closing(ExecutionRuntime(runtime, max_in_flight=1)) as first:
        with closing(ExecutionRuntime(runtime, max_in_flight=2)) as second:
            answers = []
            try:
                answers.append(runtime.submit(work, 0))
                answers.append(first.submit(work, 1))
                answers.extend(second.submit(work, index) for index in (2, 3))
                assert all(event.wait(timeout=1) for event in started)
                for execution in (runtime, first, second):
                    with pytest.raises(QueueFull):
                        execution.submit(lambda: None)
                now[0] = 123
                assert runtime.start_resumption() == {OBS.TIME_NS: 123, OBS.TICK: 0}
            finally:
                release.set()
            completed = 0
            while completed < 4:
                result = runtime.wait(timeout_sec=2)
                assert result.status is WaitStatus.ANSWERS_READY
                completed += len(result.completed)
            runtime.start_resumption()
            assert runtime.has_ready_answers() and first.has_ready_answers() and second.has_ready_answers()
            assert answers[1].result() == 1
            first.submit(lambda: None)
            with pytest.raises(QueueFull):
                second.submit(lambda: None)


@pytest.mark.parametrize('simulated', [False, True])
@pytest.mark.parametrize('charge', list(InferenceCharge))
def test_execution_inherits_episode_time_accounting(executors, monkeypatch, simulated, charge):
    wall = [0]
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic_ns=lambda: wall[0]))
    runtime, now = executors(simulated=simulated, charge=charge, max_in_flight=1)

    def work():
        wall[0] = 20_000_000
        return 42

    with closing(ExecutionRuntime(runtime, max_in_flight=1)) as execution:
        answer = cast(_UnchargedAnswer[int], execution.submit(work))
        assert answer.call.result(timeout=1) == 42
        if simulated and charge is not InferenceCharge.NONE:
            now[0] = 19_999_999
            runtime.start_resumption()
            assert not answer.done()
            now[0] = 20_000_000
        assert not answer.done()
        assert not execution.has_ready_answers()
        with pytest.raises(NotAnswered):
            answer.result()
        with pytest.raises(NotAnswered):
            _ = answer.elapsed_sec
        with pytest.raises(NotAnswered):
            _ = answer.execution_sec
        runtime.start_resumption()
        assert answer.done()
        assert runtime.has_ready_answers()
        expected = 0.0 if simulated and charge is InferenceCharge.NONE else 0.02
        assert answer.elapsed_sec == answer.execution_sec == expected
        assert answer.result() == 42
        assert not runtime.has_ready_answers()


def test_closing_runtime_drains_every_execution(executors):
    runtime, _ = executors()
    started, release, closed = threading.Event(), threading.Event(), threading.Event()
    finished = threading.Event()

    def work():
        started.set()
        assert release.wait(timeout=5)
        finished.set()

    with closing(ExecutionRuntime(runtime, max_in_flight=1)) as execution:
        answer = execution.submit(work)
        assert started.wait(timeout=1)
        closer = threading.Thread(target=lambda: (runtime.close(), closed.set()))
        closer.start()
        try:
            assert not closed.wait(timeout=0.01)
        finally:
            release.set()
            closer.join(timeout=2)
        assert closed.is_set()
        assert finished.is_set()
        assert not answer.done()
        with pytest.raises(RuntimeError):
            execution.submit(lambda: None)


def test_closing_an_execution_leaves_other_executions_usable(executors):
    runtime, _ = executors()
    first = ExecutionRuntime(runtime, max_in_flight=1)
    with closing(ExecutionRuntime(runtime, max_in_flight=1)) as second:
        first.close()
        with pytest.raises(RuntimeError):
            first.submit(lambda: None)
        answer = second.submit(lambda: 42)
        assert runtime.wait(timeout_sec=1).status is WaitStatus.ANSWERS_READY
        runtime.start_resumption()
        assert answer.result() == 42


def test_a_submitted_function_inherits_the_recording_scope():
    stamps = iter(range(1, 100))
    log = EpisodeLog(lambda: Time(world=next(stamps)))

    def report() -> None:
        telemetry.append('call', {'id': 2})
        telemetry.set_static('calls', 1)

    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)) as runtime:
        execution = ExecutionRuntime(runtime)
        try:
            with telemetry.records_to(log), telemetry.scope('base'):
                telemetry.append('plan', 1)
                answer = execution.submit(report)
            assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
            runtime.start_resumption()
            answer.result()
        finally:
            execution.close()
    written = []
    log.drain(lambda series, value, time: written.append((series, value, time['world'])))
    assert written == [('base.plan', 1, 1), ('base.call.id', 2, 2)]
    assert log.statics == {'base.calls': 1}
