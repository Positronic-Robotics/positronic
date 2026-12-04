"""Read the registers of a DM motor of a YAM chain over raw SocketCAN. The probe only reads.

Usage
  uv run --locked --extra yam python -m positronic.drivers.roboarm.yam.motor_registers <channel> <motor> <register>...
  ... can0 2 0x02 0x00   # the OT_Value and the UV_Value of motor 2

PRECONDITION: no other process receives on the channel. Stop the arm driver first. A control loop of the chain, such as
i2rt's, reads the reply of a register as a feedback frame of the motor and raises, and the arm falls: a YAM arm has no
brakes. The probe reads the SocketCAN receive lists in /proc/net/can and refuses to run while a receiver is on the
channel or on every CAN interface. A process that opens the channel after that check is not seen.

The probe sends only the read command 0x33. It never sends a write (0x55) or a save (0xAA).

Some registers of the DM manual: 0x00 UV_Value, 0x02 OT_Value (the coil temperature cutoff, in C), 0x03 OC_Value,
0x17 TMAX.
"""

import argparse
import struct
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from positronic.drivers import vendor_import

_PARAMETER_ID = 0x7FF  # the CAN ID of a DM register command
_READ = 0x33  # the only command that the probe sends
_REPLY_S = 0.1  # the time that the probe waits for each reply
_RECEIVE_LISTS = Path('/proc/net/can')  # the SocketCAN receive lists, one file for each: rcvlist_all, rcvlist_fil, ...
_EVERY_INTERFACE = 'any'  # the device that the lists name for a receiver on every CAN interface
_YAM_EXTRA_HINT = 'Re-run with the yam extra:\n  uv run --locked --extra yam ...\n'


class _Bus(Protocol):
    """A python-can bus."""

    def send(self, msg: Any) -> None: ...

    def recv(self, timeout: float | None = None) -> Any: ...


class BusNotIdle(RuntimeError):
    """Another process can receive on the channel, so a register read can make its control loop raise."""


def read_request(motor_id: int, register: int) -> bytes:
    """The data of the frame that asks ``motor_id`` for the value of ``register``."""
    return bytes([motor_id & 0xFF, (motor_id >> 8) & 0xFF, _READ, register, 0, 0, 0, 0])


def register_value(data: bytes, motor_id: int, register: int) -> float | None:
    """The value of ``register`` in ``data``, a reply of ``motor_id``. None where ``data`` is no such reply."""
    if len(data) != 8 or data[0] != motor_id & 0xFF or data[2] != _READ or data[3] != register:
        return None
    return struct.unpack('<f', bytes(data[4:8]))[0]


def receivers(channel: str, lists: Path = _RECEIVE_LISTS) -> list[str]:
    """Each line of the SocketCAN receive lists in ``lists`` that names a receiver on ``channel`` or on every interface.

    Raise ``BusNotIdle`` where the lists cannot be read: then no receiver can be ruled out.
    """
    files = sorted(lists.glob('rcvlist_*'))
    if not files:
        raise BusNotIdle(f'{lists} has no SocketCAN receive list, so the probe cannot see who receives on {channel}')
    found = []
    for path in files:
        for line in path.read_text().splitlines():
            fields = line.split()
            if fields and fields[0] in (channel, _EVERY_INTERFACE):
                found.append(f'{path.name}: {line.strip()}')
    return found


def refuse_a_busy_bus(channel: str, lists: Path = _RECEIVE_LISTS) -> None:
    """Raise ``BusNotIdle`` where another process receives on ``channel`` or on every interface."""
    if found := receivers(channel, lists):
        raise BusNotIdle(
            f'Another process receives on {channel}, or on every CAN interface. Stop it before a register read: a '
            'control loop of the chain reads the reply as a feedback frame and raises, and the arm falls. '
            'Receivers:\n  ' + '\n  '.join(found)
        )


def read_registers(
    bus: _Bus, motor_id: int, registers: Sequence[int], reply_s: float = _REPLY_S
) -> dict[int, float | None]:
    """Ask ``motor_id`` on ``bus`` for each register of ``registers``, and return the value of each. None where no reply
    came within ``reply_s``."""
    with vendor_import('can', 'the DM motor register probe', hint=_YAM_EXTRA_HINT):
        import can  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    values: dict[int, float | None] = {}
    for register in registers:
        request = read_request(motor_id, register)
        bus.send(can.Message(arbitration_id=_PARAMETER_ID, is_extended_id=False, data=request))
        values[register] = None
        until = time.monotonic() + reply_s
        while (left := until - time.monotonic()) > 0:
            reply = bus.recv(timeout=left)
            if reply is not None and (value := register_value(bytes(reply.data), motor_id, register)) is not None:
                values[register] = value
                break
    return values


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('channel', help='the SocketCAN interface of the chain, for example can0')
    parser.add_argument('motor_id', type=int, help='the CAN ID of the motor, 1 to 7 on a YAM chain')
    parser.add_argument('registers', nargs='+', type=lambda text: int(text, 0), help='register IDs, such as 0x02')
    args = parser.parse_args(argv)
    refuse_a_busy_bus(args.channel)
    with vendor_import('can', 'the DM motor register probe', hint=_YAM_EXTRA_HINT):
        import can  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    with can.Bus(channel=args.channel, interface='socketcan') as bus:
        values = read_registers(bus, args.motor_id, args.registers)
    for register, value in values.items():
        text = 'no reply' if value is None else f'{value:.3f}'
        print(f'{args.channel} motor {args.motor_id} register {register:#04x}: {text}')


if __name__ == '__main__':
    main()
