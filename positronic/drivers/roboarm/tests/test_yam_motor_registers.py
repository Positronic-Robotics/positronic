import struct
import types

import pytest

from positronic.drivers.roboarm.yam import motor_registers

# The SocketCAN receive list of a channel with one raw socket on it, as /proc/net/can/rcvlist_all prints it
_RECEIVER_ON_CAN0 = """
receive list 'rx_all':
  device   can_id   can_mask  function  userdata   matches  ident
   can0      000    00000000  0000000000000000  0000000000000000         7  raw
  (can1: no entry)
"""
_NO_RECEIVER = """
receive list 'rx_all':
  (can0: no entry)
  (can1: no entry)
"""
# A raw socket bound to every CAN interface, as the list prints a receiver with no device
_RECEIVER_ON_EVERY_INTERFACE = """
receive list 'rx_all':
   any       000    00000000  0000000000000000  0000000000000000         7  raw
  (can0: no entry)
"""


def _reply(motor_id: int, register: int, value: float) -> bytes:
    return bytes([motor_id & 0xFF, motor_id >> 8, 0x33, register]) + struct.pack('<f', value)


def test_a_read_request_names_the_motor_the_read_command_and_the_register():
    assert motor_registers.read_request(2, 0x02) == bytes([0x02, 0x00, 0x33, 0x02, 0, 0, 0, 0])
    assert motor_registers.read_request(0x102, 0x17) == bytes([0x02, 0x01, 0x33, 0x17, 0, 0, 0, 0])


def test_a_reply_gives_the_value_of_its_register_as_a_little_endian_float():
    assert motor_registers.register_value(_reply(2, 0x02, 100.0), 2, 0x02) == 100.0
    assert motor_registers.register_value(_reply(0x102, 0x02, 100.0), 0x102, 0x02) == 100.0


@pytest.mark.parametrize(
    'data',
    [
        _reply(3, 0x02, 100.0),  # another motor
        _reply(0x102, 0x02, 100.0),  # another motor with the same low byte
        _reply(2, 0x00, 15.0),  # another register
        bytes([0x02, 0x00, 0x55, 0x02]) + struct.pack('<f', 100.0),  # a write, not a read
        _reply(2, 0x02, 100.0)[:7],
    ],
    ids=['motor', 'motor-high-byte', 'register', 'command', 'length'],
)
def test_a_frame_that_is_not_the_reply_gives_no_value(data):
    assert motor_registers.register_value(data, 2, 0x02) is None


def test_the_probe_refuses_a_channel_that_another_process_receives_on(tmp_path):
    (tmp_path / 'rcvlist_all').write_text(_RECEIVER_ON_CAN0)
    (tmp_path / 'rcvlist_fil').write_text(_NO_RECEIVER)

    with pytest.raises(motor_registers.BusNotIdle, match='Another process receives on can0') as refused:
        motor_registers.refuse_a_busy_bus('can0', tmp_path)
    assert 'rcvlist_all: can0      000    00000000' in str(refused.value)
    motor_registers.refuse_a_busy_bus('can1', tmp_path)


def test_the_probe_refuses_a_channel_while_another_process_receives_on_every_interface(tmp_path):
    (tmp_path / 'rcvlist_all').write_text(_RECEIVER_ON_EVERY_INTERFACE)

    with pytest.raises(motor_registers.BusNotIdle, match='Another process receives on can0') as refused:
        motor_registers.refuse_a_busy_bus('can0', tmp_path)
    assert 'rcvlist_all: any       000    00000000' in str(refused.value)


def test_the_probe_refuses_to_run_where_it_cannot_read_the_receive_lists(tmp_path):
    with pytest.raises(motor_registers.BusNotIdle, match='has no SocketCAN receive list'):
        motor_registers.refuse_a_busy_bus('can0', tmp_path)


class FakeBus:
    """A bus whose motor 2 answers a read of each register in ``values``, after a feedback frame of another motor."""

    def __init__(self, values: dict[int, float]):
        self.values = values
        self.sent = []
        self._inbox: list[bytes] = []

    def send(self, msg):
        self.sent.append((msg.arbitration_id, bytes(msg.data)))
        register = msg.data[3]
        self._inbox = [bytes(8)]
        if register in self.values:
            self._inbox.append(_reply(2, register, self.values[register]))

    def recv(self, timeout=None):
        return types.SimpleNamespace(data=self._inbox.pop(0)) if self._inbox else None


@pytest.mark.extra('yam')
def test_the_probe_sends_only_reads_and_gives_each_register_its_value_or_none():
    bus = FakeBus({0x02: 100.0, 0x00: 15.0})

    values = motor_registers.read_registers(bus, 2, [0x02, 0x00, 0x03], reply_s=0.01)

    assert values == {0x02: 100.0, 0x00: 15.0, 0x03: None}
    assert bus.sent == [(0x7FF, motor_registers.read_request(2, register)) for register in (0x02, 0x00, 0x03)]
