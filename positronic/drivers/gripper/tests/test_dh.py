"""What the DH gripper driver writes to the gripper's registers."""

from types import SimpleNamespace

import numpy as np
import pytest

from pimm.tests.testing import MockClock
from positronic.drivers.gripper import dh
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter

# The gripper's registers
POSITION_REQUEST = 0x103
POSITION = 0x202
GRIPPER_STATE, ROTATION_STATE = 0x200, 0x20A
OPEN_COUNTS = 1000


class FakeClient:
    """A DH gripper on its Modbus registers, in memory: calibrated, open, and at each request by the next read."""

    def __init__(self):
        self.registers = {GRIPPER_STATE: 1, ROTATION_STATE: 1, POSITION: OPEN_COUNTS}

    def connect(self) -> bool:
        return True

    def close(self) -> None:
        pass

    def read_holding_registers(self, address: int, count: int, slave: int) -> SimpleNamespace:
        assert (count, slave) == (1, 1)
        return SimpleNamespace(registers=[self.registers[address]])

    def write_register(self, address: int, value: int, slave: int) -> None:
        assert slave == 1
        self.registers[address] = value
        if address == POSITION_REQUEST:
            self.registers[POSITION] = value


def test_the_position_request_follows_a_streamed_grip_in_proportion(monkeypatch: pytest.MonkeyPatch):
    client, clock = FakeClient(), MockClock()
    monkeypatch.setattr(dh, 'ModbusClient', SimpleNamespace(ModbusSerialClient=lambda **_kwargs: client))
    driver = dh.DHGripper(port='/dev/null')
    driver.grip._bind(RecordingEmitter(), clock=clock)
    requests = ManualCommandReceiver()
    driver.target_grip._bind(requests)
    loop = driver.run(StopFlag(), clock)
    levels = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    asked = []
    for level in levels:
        requests.push(float(level))
        next(loop)
        asked.append(client.registers[POSITION_REQUEST])

    np.testing.assert_allclose(asked, (1.0 - levels) * OPEN_COUNTS, rtol=0, atol=0.5)
