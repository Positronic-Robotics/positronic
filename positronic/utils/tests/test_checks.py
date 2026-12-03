import socket
from enum import IntEnum

import numpy as np
import pytest

from positronic.utils import check_positive_int, check_rgb_frame, resolve_host_ip


@pytest.mark.parametrize('value', [1, 2, 2**100])
def test_positive_int_returns_the_value(value):
    assert check_positive_int(value) == value


class _IntEnum(IntEnum):
    ONE = 1


@pytest.mark.parametrize('value', [0, -1, True, False, 1.0, '1', None, [], {}, np.int64(1), _IntEnum.ONE])
def test_positive_int_rejects_nonpositive_values_and_other_types(value):
    with pytest.raises(ValueError, match='value must be a positive integer'):
        check_positive_int(value)


def test_positive_int_names_the_invalid_argument():
    with pytest.raises(ValueError, match='count must be a positive integer, got 0'):
        check_positive_int(0, 'count')


@pytest.mark.parametrize('shape', [(2, 4, 3), (0, 4, 3), (2, 0, 3)])
@pytest.mark.parametrize('dtype', [np.uint8, np.float32])
def test_rgb_frame_accepts_any_height_width_and_dtype(shape, dtype):
    check_rgb_frame(np.empty(shape, dtype=dtype))


@pytest.mark.parametrize('shape', [(), (3,), (2, 4), (2, 4, 1), (2, 4, 4), (1, 2, 4, 3)])
def test_rgb_frame_rejects_other_shapes_and_names_the_field(shape):
    with pytest.raises(ValueError, match='Expected wrist shape'):
        check_rgb_frame(np.empty(shape), 'wrist')


class _Route:
    """A UDP socket whose connect gives ``address`` as the outbound interface IP, or fails when it is None."""

    def __init__(self, address: str | None):
        self._address = address

    def __call__(self, *_args):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def connect(self, _target):
        if self._address is None:
            raise OSError('no route')

    def getsockname(self):
        return self._address, 0


def _names(monkeypatch, route: str | None, ips: dict[str, str]) -> list[str]:
    looked_up = []

    def gethostbyname(name):
        looked_up.append(name)
        return ips[name]

    monkeypatch.setattr(socket, 'socket', _Route(route))
    monkeypatch.setattr(socket, 'gethostname', lambda: 'host.local')
    monkeypatch.setattr(socket, 'gethostbyname', gethostbyname)
    return looked_up


def test_the_host_ip_is_the_ip_of_the_outbound_interface_with_no_host_name_lookup(monkeypatch):
    looked_up = _names(monkeypatch, '192.168.64.3', {})

    assert resolve_host_ip() == '192.168.64.3'
    assert looked_up == []


def test_the_host_ip_is_the_ip_of_the_host_name_when_the_outbound_interface_gives_none(monkeypatch):
    looked_up = _names(monkeypatch, None, {'host.local': '10.0.0.7', 'localhost': '127.0.0.1'})

    assert resolve_host_ip() == '10.0.0.7'
    assert looked_up == ['host.local']


def test_the_host_ip_is_the_first_loopback_ip_when_no_lookup_gives_another(monkeypatch):
    _names(monkeypatch, '127.0.0.1', {'host.local': '127.0.1.1', 'localhost': '127.0.0.1'})

    assert resolve_host_ip() == '127.0.0.1'
