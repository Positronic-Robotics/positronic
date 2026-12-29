"""How the asset fetch downloads each file and waits out the hub's rate limit."""

from types import SimpleNamespace

import pytest

from positronic.simulator.robodojo import fetch_assets


class _HubError(Exception):
    def __init__(self, status: int, headers: dict[str, str] | None = None):
        super().__init__(status)
        self.response = SimpleNamespace(status_code=status, headers=headers or {})


def test_a_limited_request_waits_the_hubs_wait_and_runs_again():
    calls, waits = [], []

    def call():
        calls.append(None)
        if len(calls) < 3:
            raise _HubError(429, {'Retry-After': '7'})
        return 'done'

    assert fetch_assets.with_rate_limit(call, waits.append) == 'done'
    assert waits == [7.0, 7.0]


def test_a_limit_with_no_named_wait_waits_the_default():
    waits = []
    outcomes = iter([_HubError(429), 'done'])

    def call():
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert fetch_assets.with_rate_limit(call, waits.append) == 'done'
    assert waits == [fetch_assets._RATE_LIMIT_WAIT]


def test_a_limit_under_another_error_waits_too():
    # The hub raises a failed HEAD request of a download as a missing local file, caused by the HTTP error.
    waits, calls = [], []

    def call():
        calls.append(None)
        if len(calls) == 1:
            raise LookupError('not in the local cache') from _HubError(429, {'Retry-After': '3'})
        return 'done'

    assert fetch_assets.with_rate_limit(call, waits.append) == 'done'
    assert waits == [3.0]


@pytest.mark.parametrize('error', [_HubError(404), ValueError('no response')])
def test_any_other_error_fails_at_once(error: Exception):
    waits = []

    def call():
        raise error

    with pytest.raises(type(error)):
        fetch_assets.with_rate_limit(call, waits.append)
    assert waits == []


def test_a_limit_that_never_lifts_fails_after_the_last_attempt():
    waits = []

    def call():
        raise _HubError(429)

    with pytest.raises(_HubError):
        fetch_assets.with_rate_limit(call, waits.append)
    assert len(waits) == fetch_assets._RATE_LIMIT_ATTEMPTS - 1


def test_each_file_downloads_once_after_its_limit_lifts():
    downloaded, limited = [], {'Assets/b.usd'}

    def download(name: str):
        if name in limited:
            limited.discard(name)
            raise _HubError(429, {'Retry-After': '0'})
        downloaded.append(name)

    count = fetch_assets.fetch(['Assets/a.usd', 'Assets/b.usd'], download, sleep=lambda wait: None)

    assert count == 2
    assert sorted(downloaded) == ['Assets/a.usd', 'Assets/b.usd']
