"""A fake vendor extension unit of a ZED, which `fcntl.ioctl` reaches in the place of the camera."""

import ctypes

from positronic.drivers.camera import zed_isp


class FakeExtensionUnit:
    """A register file behind the UVC requests of `zed_isp`. A register in ``stuck`` keeps its value at a write."""

    def __init__(self, length: int = 384, stuck: dict[int, int] | None = None):
        self.length = length
        self.stuck = stuck or {}
        self.registers: dict[int, int] = {}
        self.sizes: list[int] = []
        self._answer = 0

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
            assert data[1:5] == bytes([0xA2, 0x00, 0x04, 0x01])
            address = int.from_bytes(data[5:9], 'big')
            if data[0] == 0x50:
                self.registers[address] = self.stuck.get(address, data[16])
            else:
                assert data[0] == 0x51
                self._answer = self.registers.get(address, 0)
        else:
            assert query.query == zed_isp.UVC_GET_CUR
            data[17] = self._answer
            ctypes.memmove(query.data, bytes(data), len(data))
        return 0
