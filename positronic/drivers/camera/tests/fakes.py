"""A fake vendor extension unit of a ZED, which `fcntl.ioctl` reaches in the place of the camera, and a recorder of
stereo frames."""

import ctypes
import typing

import numpy as np

import pimm
from positronic import keys
from positronic.drivers.camera import CameraFrame, zed_isp
from positronic.tests.testing_coutils import RecordingEmitter


class FakeExtensionUnit:
    """A register file and a flash memory behind the UVC requests of `zed_isp`. A register in ``stuck`` keeps its value
    at a write. The flash memory holds the serial record of ``serial``, which the first ``blank_reads`` reads miss."""

    def __init__(
        self, length: int = 384, stuck: dict[int, int] | None = None, serial: int | None = None, blank_reads: int = 0
    ):
        self.length = length
        self.stuck = stuck or {}
        self.serial = serial
        self.blank_reads = blank_reads
        self.registers: dict[int, int] = {}
        self.sizes: list[int] = []
        self.flash_reads = 0
        self._answer = b''

    def ioctl(self, fd: int, request: int, query, *_) -> int:
        assert request == zed_isp.UVCIOC_CTRL_QUERY
        assert (query.unit, query.selector) == (zed_isp.XU_UNIT, zed_isp.XU_SELECTOR)
        if query.query == zed_isp.UVC_GET_LEN:
            assert query.size == 2
            ctypes.memmove(query.data, self.length.to_bytes(2, 'little'), 2)
            return 0
        self.sizes.append(query.size)
        data = bytearray(ctypes.string_at(query.data, query.size))
        if query.query == zed_isp.UVC_SET_CUR:
            address = int.from_bytes(data[5:9], 'big')
            if data[1] == 0xA1:
                # A read of 64 bytes of flash memory at the serial record
                assert (data[0], data[2], address) == (0x51, 0x03, zed_isp.SERIAL_RECORD)
                assert data[9:13] == bytes.fromhex('90400040')
                self.flash_reads += 1
                blank = self.serial is None or self.flash_reads <= self.blank_reads
                self._answer = b'' if blank else b'OV' + bytes.fromhex(f'{self.serial:08d}')
            else:
                assert data[1:5] == bytes([0xA2, 0x00, 0x04, 0x01])
                if data[0] == 0x50:
                    self.registers[address] = self.stuck.get(address, data[16])
                else:
                    assert data[0] == 0x51
                    self._answer = bytes([self.registers.get(address, 0)])
        else:
            assert query.query == zed_isp.UVC_GET_CUR
            data[17 : 17 + len(self._answer)] = self._answer
            ctypes.memmove(query.data, bytes(data), len(data))
        return 0


class StereoCopies(RecordingEmitter):
    """A `RecordingEmitter` that keeps a copy of the two views of each stereo frame, as a shared memory reader does."""

    def __init__(self) -> None:
        super().__init__()
        self.views: list[tuple[np.ndarray, np.ndarray]] = []

    def _emit(self, data: typing.Any, time: pimm.Time) -> None:
        super()._emit(data, time)
        if isinstance(data, CameraFrame):
            self.views.append((data.array.copy(), data.outputs[keys.RIGHT_VIEW].copy()))


def with_lost_blocks(side_by_side: np.ndarray, row: int, blocks: int) -> np.ndarray:
    """``side_by_side``, a raw frame of both eyes, as a ZED sends it when ``blocks`` blocks of 512 pixels before ``row``
    get lost: the rest of the frame comes early, and pixels of an earlier frame fill its end."""
    lost = 512 * blocks
    pixels = side_by_side.reshape(-1, side_by_side.shape[-1])
    start = row * side_by_side.shape[1] - lost
    return np.concatenate([pixels[:start], pixels[start + lost :], pixels[-lost:]]).reshape(side_by_side.shape)
