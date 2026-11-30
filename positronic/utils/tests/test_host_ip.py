import socket
import threading
import time
from types import SimpleNamespace

import pytest

from positronic import utils

OUTBOUND = '192.0.2.10'
RESOLVED = '192.0.2.20'
# How long a name lookup that never answers holds the caller here; a real one holds it 35 s on a macOS CI runner.
UNANSWERED_LOOKUP_S = 5.0


class _UdpSocket:
    """A UDP socket whose connect finds `outbound` as the address of the outbound interface, or no route."""

    def __init__(self, outbound: str | None):
        self._outbound = outbound

    def __enter__(self) -> '_UdpSocket':
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def connect(self, address: tuple[str, int]) -> None:
        if self._outbound is None:
            raise OSError('network is unreachable')

    def getsockname(self) -> tuple[str, int]:
        assert self._outbound is not None
        return self._outbound, 50000


def _host(monkeypatch: pytest.MonkeyPatch, *, outbound: str | None, lookup) -> None:
    monkeypatch.setattr(
        utils,
        'socket',
        SimpleNamespace(
            AF_INET=socket.AF_INET,
            SOCK_DGRAM=socket.SOCK_DGRAM,
            socket=lambda *_args: _UdpSocket(outbound),
            gethostname=lambda: 'rig-host',
            gethostbyname=lookup,
        ),
    )


def test_the_host_ip_returns_at_once_while_name_resolution_does_not_answer(monkeypatch):
    never_answers = threading.Event()

    def unanswered_lookup(name: str) -> str:
        never_answers.wait(UNANSWERED_LOOKUP_S)
        raise socket.gaierror(f'no answer for {name}')

    _host(monkeypatch, outbound=OUTBOUND, lookup=unanswered_lookup)

    start = time.monotonic()
    assert utils.resolve_host_ip() == OUTBOUND
    assert time.monotonic() - start < 1.0


def test_the_host_ip_is_the_resolved_address_of_the_host_name_when_no_outbound_route_exists(monkeypatch):
    _host(monkeypatch, outbound=None, lookup={'rig-host': RESOLVED, 'localhost': '127.0.0.1'}.__getitem__)

    assert utils.resolve_host_ip() == RESOLVED


def test_the_host_ip_falls_back_to_the_first_loopback_address_when_nothing_else_is_found(monkeypatch):
    _host(monkeypatch, outbound=None, lookup={'rig-host': '127.0.1.1', 'localhost': '127.0.0.1'}.__getitem__)

    assert utils.resolve_host_ip() == '127.0.1.1'
