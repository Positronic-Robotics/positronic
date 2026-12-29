import logging
import threading
from typing import Any

import numpy as np
import pytest

from pimm.time import Time
from positronic.policy.episode_log import ENTRY_BYTES, MAX_KEYS, EpisodeLog


class Stamps:
    """A stamp that counts up by one at each call."""

    def __init__(self):
        self.count = 0

    def __call__(self) -> Time:
        self.count += 1
        return Time(world=self.count)


def _drained(log: EpisodeLog, budget_ns: int | None = None) -> list[tuple[str, Any, Time]]:
    written = []
    log.drain(lambda series, value, time: written.append((series, value, time)), budget_ns)
    return written


def test_without_a_stamp_only_static_values_are_kept():
    log = EpisodeLog()
    log.append('plan', 1)
    log.append('invalid', object())
    log.append('label', object(), lossless=True)
    log.set_static('plan', [1])
    latest = [2]
    log.set_static('plan', latest)
    log.close()
    log.set_static('plan', [3])
    assert log.statics['plan'] is latest
    assert _drained(log) == []
    assert log.dropped == log.rejected == {}


def test_a_full_queue_does_not_drop_static_values():
    log = EpisodeLog(Stamps(), max_bytes=0)
    log.append('calls', 1)
    log.set_static('calls', 2)
    log.close()
    assert log.dropped == {'calls': 1}
    assert log.statics == {'calls': 2}


def test_a_record_into_a_full_queue_returns_while_a_drain_writes_and_counts_a_drop():
    log = EpisodeLog(Stamps(), max_bytes=2 * ENTRY_BYTES + 100)
    log.append('first', b'a' * 60)
    log.append('second', b'b' * 40)
    writing, release = threading.Event(), threading.Event()

    def slow_write(series, value, time):
        writing.set()
        assert release.wait(timeout=10)

    drain = threading.Thread(target=log.drain, args=(slow_write,))
    drain.start()
    try:
        assert writing.wait(timeout=10)
        record = threading.Thread(target=log.append, args=('third', b'c' * 70))
        record.start()
        record.join(timeout=10)
        assert not record.is_alive()
        assert drain.is_alive()
    finally:
        release.set()
        drain.join(timeout=10)
    assert len(log) == 0
    log.close()
    assert log.dropped == {'third': 1}


def test_a_drain_stops_at_its_budget_and_the_next_drain_goes_on_in_order():
    now = [0]
    log = EpisodeLog(Stamps(), clock_ns=lambda: now[0])
    for value in range(10):
        log.append('count', value)
    written = []

    def write(series, value, time):
        now[0] += 400_000
        written.append(value)

    log.drain(write, budget_ns=1_000_000)
    assert written == [0, 1, 2]
    log.drain(write, budget_ns=1_000_000)
    assert written == [0, 1, 2, 3, 4, 5]
    log.drain(write)
    assert written == list(range(10))


def test_lossless_samples_bypass_a_full_queue_and_use_the_drain_budget_first():
    now = [0]
    log = EpisodeLog(Stamps(), max_bytes=ENTRY_BYTES, clock_ns=lambda: now[0])
    log.append('latency', 1)
    log.append('label', True, lossless=True)
    log.append('label', False, lossless=True)
    log.append('latency', 2)
    written = []

    def write(series: str, value: Any, stamp: Time) -> None:
        written.append((series, value, stamp))
        now[0] += 10

    log.drain(write, budget_ns=10)
    assert written == [('label', True, Time(world=2)), ('label', False, Time(world=3))]
    log.close()
    assert _drained(log) == [('latency', 1, Time(world=1))]
    assert log.dropped == {'latency': 1}


def test_a_drain_writes_the_pending_lossless_batch_and_spends_the_remaining_budget_on_diagnostics():
    log = EpisodeLog(Stamps(), clock_ns=lambda: 0)
    log.append('latency', 1)
    log.append('label', 2, lossless=True)
    written = []

    def write(series: str, value: Any, stamp: Time) -> None:
        written.append(value)
        if value == 2:
            log.append('label', 3, lossless=True)

    log.drain(write, budget_ns=1)
    assert written == [2, 1]
    assert _drained(log, budget_ns=0) == [('label', 3, Time(world=3))]


@pytest.mark.parametrize('first_lossless', [True, False])
def test_a_series_cannot_switch_queues_even_when_appended_through_a_mapping(first_lossless: bool):
    log = EpisodeLog(Stamps())
    log.append('call', {'id': 1}, lossless=first_lossless)
    log.append('call.id', 2, lossless=not first_lossless)
    with pytest.raises(ValueError, match=r'call.id mixes'):
        _drained(log, budget_ns=0)


def test_a_lossless_append_to_a_closed_recording_raises():
    log = EpisodeLog(Stamps())
    log.close()
    with pytest.raises(RuntimeError, match='label'):
        log.append('label', 1, lossless=True)


def test_a_mapping_makes_one_series_for_each_key_with_one_stamp_and_an_array_is_copied():
    log = EpisodeLog(Stamps())
    chunk = np.zeros(3)
    log.append('call', {'id': 7, 'answer': b'\x01\x02', 'chunk': chunk})
    chunk[0] = 5.0
    written = _drained(log)
    assert [series for series, _, _ in written] == ['call.id', 'call.answer', 'call.chunk']
    assert [time for _, _, time in written] == [Time(world=1)] * 3
    np.testing.assert_array_equal(written[2][1], np.zeros(3))


@pytest.mark.parametrize('dtype', ['>f8', '<f8', '>i4', '<u2'])
def test_an_array_is_queued_in_the_native_byte_order_with_its_values(dtype):
    log = EpisodeLog(Stamps())
    log.append('vector', np.array([1, 2, 3], dtype=dtype))
    [(_, value, _)] = _drained(log)
    assert value.dtype.isnative and value.dtype == np.dtype(dtype).newbyteorder('=')
    np.testing.assert_array_equal(value, [1, 2, 3])


_NO_WIDE_FLOAT = pytest.mark.skipif(np.dtype(np.longdouble).itemsize <= 8, reason='longdouble is 64 bits here')


@pytest.mark.parametrize(
    'value',
    [
        np.zeros((4, 4, 3), dtype=np.uint8),
        np.zeros((4, 4), dtype=np.uint16),
        np.zeros((2, 3)),
        np.array(1.0),
        np.array(['text']),
        None,
        {'nested': 1},
        [1, 2],
        2**63,
        pytest.param(np.array([1.0], dtype=np.longdouble), marks=_NO_WIDE_FLOAT),
        pytest.param(np.longdouble(1.0), marks=_NO_WIDE_FLOAT),
    ],
    ids=[
        'video_frame',
        'image16',
        'two_dimensions',
        'no_dimension',
        'str_array',
        'none',
        'nested_mapping',
        'list',
        'int_beyond_int64',
        'float_array_beyond_64_bits',
        'float_beyond_64_bits',
    ],
)
def test_a_value_that_the_log_keeps_no_type_of_is_rejected_and_the_other_keys_stay(value, caplog):
    log = EpisodeLog(Stamps())
    with caplog.at_level(logging.ERROR):
        log.append('call', {'id': 1, 'bad': value})
        log.append('call', {'id': 2, 'bad': value})
    log.close()
    assert log.rejected == {'call.bad': 2}
    assert [(series, value) for series, value, _ in _drained(log)] == [('call.id', 1), ('call.id', 2)]
    assert len([r for r in caplog.records if 'call.bad' in r.getMessage()]) == 1


def test_each_value_counts_its_entry_so_empty_values_fill_the_queue_too():
    log = EpisodeLog(Stamps(), max_bytes=2 * ENTRY_BYTES)
    for value in (b'', '', np.zeros(0)):
        log.append('empty', value)
    log.close()
    assert len(log) == 2 and log.dropped == {'empty': 1}


def test_a_mapping_of_more_than_the_most_keys_is_rejected_as_one_value_of_its_name():
    log = EpisodeLog(Stamps())
    log.append('wide', {str(key): key for key in range(MAX_KEYS + 1)})
    log.append('wide', {str(key): key for key in range(MAX_KEYS)})
    log.close()
    assert log.rejected == {'wide': 1}
    assert len(log) == MAX_KEYS


def test_a_value_that_the_writer_refuses_is_rejected_and_the_drain_goes_on():
    log = EpisodeLog(Stamps())
    log.append('chunk', np.zeros(3))
    log.append('chunk', np.zeros(4))
    log.append('id', 1)
    written = []

    def write(series, value, time):
        if series == 'chunk' and written:
            raise ValueError('Data shape (4,) does not match expected shape (3,)')
        written.append((series, value.shape if isinstance(value, np.ndarray) else value))

    log.drain(write)
    log.close()
    assert written == [('chunk', (3,)), ('id', 1)]
    assert log.rejected == {'chunk': 1}


def test_a_record_after_close_is_lost_with_one_log_line_and_queued_values_still_drain(caplog):
    log = EpisodeLog(Stamps())
    log.append('id', 1)
    log.close()
    with caplog.at_level(logging.WARNING):
        log.append('id', 2)
        log.append('id', 3)
    assert [value for _, value, _ in _drained(log)] == [1]
    assert len(caplog.records) == 1
    assert log.dropped == {} and log.rejected == {}


class CountedCopies(np.ndarray):
    """An array that counts the copies of its class, by ``copy`` or ``astype``."""

    copies = 0

    def copy(self, *args, **kwargs):
        type(self).copies += 1
        return super().copy(*args, **kwargs)

    def astype(self, *args, **kwargs):
        type(self).copies += 1
        return super().astype(*args, **kwargs)


def test_only_a_value_that_the_queue_has_room_for_is_copied(monkeypatch):
    monkeypatch.setattr(CountedCopies, 'copies', 0)
    log = EpisodeLog(Stamps(), max_bytes=2 * ENTRY_BYTES + 100 * 8)
    log.append('large', np.zeros(1000).view(CountedCopies))
    log.append('call', {'first': np.zeros(100).view(CountedCopies), 'second': np.zeros(100).view(CountedCopies)})
    assert CountedCopies.copies == 1
    log.close()
    log.append('late', np.zeros(10).view(CountedCopies))
    assert CountedCopies.copies == 1
    assert log.dropped == {'large': 1, 'call.second': 1}
    assert [series for series, _, _ in _drained(log)] == ['call.first']


def test_the_loss_counts_are_read_once_the_log_is_closed():
    log = EpisodeLog(Stamps(), max_bytes=ENTRY_BYTES)
    log.append('id', 1)
    log.append('id', 2)
    with pytest.raises(RuntimeError, match='until it closes'):
        _ = log.dropped
    log.close()
    assert log.dropped == {'id': 1} and log.rejected == {}


@pytest.mark.parametrize('lossless', [False, True])
def test_values_from_many_threads_leave_in_the_order_of_their_stamps(lossless: bool):
    log = EpisodeLog(Stamps())

    def record(thread: int) -> None:
        for count in range(200):
            log.append('value', thread * 1000 + count, lossless=lossless)

    threads = [threading.Thread(target=record, args=(thread,)) for thread in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    written = _drained(log)
    assert [time['world'] for _, _, time in written] == list(range(1, 801))
    for thread in range(4):
        assert [v for _, v, _ in written if v // 1000 == thread] == [thread * 1000 + c for c in range(200)]
