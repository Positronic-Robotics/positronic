"""The registers of a ZED's image processor, which the vendor extension unit of the camera's USB video function reads
and writes, and the serial number that the unit reads from the camera's flash memory.

The addresses, the request layouts and the gamma presets are those of Stereolabs' zed-open-capture (MIT).
"""

import ctypes
import errno
import fcntl
import time

# The vendor extension unit of the ZED and its one control
XU_UNIT = 0x04
XU_SELECTOR = 0x02
# The UVC requests of linux/usb/video.h
UVC_SET_CUR = 0x01
UVC_GET_CUR = 0x81
UVC_GET_LEN = 0x85

# The 16 points of the tone curve of each gamma preset, 1 to 9. A preset writes the first 15.
GAMMA_PRESETS: tuple[tuple[int, ...], ...] = (
    (7, 14, 29, 54, 66, 78, 89, 103, 114, 123, 139, 154, 183, 206, 228, 254),
    (9, 17, 34, 58, 71, 83, 89, 108, 118, 127, 143, 158, 186, 208, 229, 254),
    (10, 20, 38, 63, 75, 88, 99, 112, 123, 132, 147, 162, 189, 210, 230, 254),
    (12, 23, 43, 67, 80, 92, 103, 117, 127, 136, 151, 165, 192, 212, 231, 254),
    (13, 26, 47, 71, 84, 97, 108, 121, 131, 140, 155, 169, 195, 214, 232, 255),
    (18, 32, 54, 80, 93, 106, 117, 130, 140, 149, 164, 177, 202, 219, 236, 255),
    (24, 38, 61, 88, 102, 115, 127, 139, 148, 157, 172, 186, 209, 225, 240, 255),
    (29, 44, 68, 97, 111, 124, 136, 147, 157, 166, 181, 194, 215, 230, 243, 255),
    (34, 50, 75, 105, 120, 133, 145, 156, 165, 174, 189, 202, 222, 235, 247, 255),
)
# The first register of the tone curve of the left and the right sensor. The register 0x10 after it turns it on.
GAMMA_CURVE_LEFT = 0x80181500
GAMMA_CURVE_RIGHT = 0x80181D00
# The flash memory address of the record that holds the serial number: 'OV', then the number as 8 BCD digits
SERIAL_RECORD = 0x18000


class _XuQuery(ctypes.Structure):
    """`struct uvc_xu_control_query` of linux/uvcvideo.h."""

    _fields_ = (
        ('unit', ctypes.c_uint8),
        ('selector', ctypes.c_uint8),
        ('query', ctypes.c_uint8),
        ('size', ctypes.c_uint16),
        ('data', ctypes.c_void_p),
    )


# _IOWR('u', 0x21, struct uvc_xu_control_query)
UVCIOC_CTRL_QUERY = (3 << 30) | (ctypes.sizeof(_XuQuery) << 16) | (ord('u') << 8) | 0x21


class ZedRegisters:
    """The image processor registers of the ZED whose video node is open at the file descriptor ``fd``."""

    _TASK_SET = 0x50
    _TASK_GET = 0x51
    # The camera answers a register request this long after it takes it, and a flash request this long
    _ANSWER_SEC = 0.0003
    _FLASH_ANSWER_SEC = 0.002
    # zed-open-capture reads this many bytes of the serial record, and tries the read this many times
    _SERIAL_READ_LENGTH = 64
    _SERIAL_TRIES = 500
    # A preset writes this many points of its tone curve
    _GAMMA_POINTS = 15
    _GAMMA_ON = 0x10

    def __init__(self, fd: int):
        self.fd = fd
        self._length: int | None = None

    def _query(self, query: int, data: ctypes.Array) -> None:
        request = _XuQuery(XU_UNIT, XU_SELECTOR, query, len(data), ctypes.addressof(data))
        fcntl.ioctl(self.fd, UVCIOC_CTRL_QUERY, request)

    def _buffer(self) -> ctypes.Array:
        """A request of zeros, of the length that the camera states."""
        length = self._length
        if length is None:
            answer = (ctypes.c_uint8 * 2)()
            self._query(UVC_GET_LEN, answer)
            length = self._length = answer[0] | answer[1] << 8
        return (ctypes.c_uint8 * length)()

    def _request(self, task: int, address: int, value: int = 0) -> ctypes.Array:
        """Send one register request, and return the buffer that the camera answers in."""
        data = self._buffer()
        # Task, register access, 4 address bytes, 1 data byte, the address big-endian, 1 byte, 1 byte, the value
        data[0], data[1], data[3], data[4] = task, 0xA2, 0x04, 0x01
        data[5:9] = list(address.to_bytes(4, 'big'))
        data[10] = data[12] = 0x01
        data[16] = value
        self._query(UVC_SET_CUR, data)
        # blocking-sleep-ok: an open of the camera makes these requests, and an open blocks already
        time.sleep(self._ANSWER_SEC)
        return data

    def read(self, address: int) -> int:
        data = self._request(self._TASK_GET, address)
        self._query(UVC_GET_CUR, data)
        return data[17]

    def write(self, address: int, value: int) -> None:
        """Write ``value`` to the register at ``address``, and raise ``OSError`` when the register then reads another
        value."""
        self._request(self._TASK_SET, address, value)
        got = self.read(address)
        if got != value:
            raise OSError(errno.EIO, f'ZED register {address:#010x} reads {got} after a write of {value}')

    def stored_serial(self) -> int:
        """The serial number in the flash memory of the camera. Raises ``OSError`` when the camera answers no serial
        record."""
        record = b''
        for _ in range(self._SERIAL_TRIES):
            data = self._buffer()
            # Task, flash access, 3, the address big-endian, 0x9000 plus the length, the length
            data[0], data[1], data[2] = self._TASK_GET, 0xA1, 0x03
            data[5:9] = list(SERIAL_RECORD.to_bytes(4, 'big'))
            data[9:11] = list((0x9000 + self._SERIAL_READ_LENGTH).to_bytes(2, 'big'))
            data[11:13] = list(self._SERIAL_READ_LENGTH.to_bytes(2, 'big'))
            self._query(UVC_SET_CUR, data)
            # blocking-sleep-ok: an open of the camera makes these requests, and an open blocks already
            time.sleep(self._FLASH_ANSWER_SEC)
            self._query(UVC_GET_CUR, data)
            record = bytes(data[17:23])
            if record[:2] == b'OV' and record[2:].hex().isdigit():
                return int(record[2:].hex())
        raise OSError(errno.EIO, f'The ZED answers {record.hex()}, not its serial record')

    def set_gamma_preset(self, preset: int) -> None:
        """Write the tone curve of gamma ``preset``, 1 to 9, to both sensors, and turn it on."""
        if not 1 <= preset <= len(GAMMA_PRESETS):
            raise ValueError(f'A ZED gamma preset is 1 to {len(GAMMA_PRESETS)}, not {preset}')
        for first in (GAMMA_CURVE_LEFT, GAMMA_CURVE_RIGHT):
            for offset, point in enumerate(GAMMA_PRESETS[preset - 1][: self._GAMMA_POINTS]):
                self.write(first + offset, point)
            self.write(first + self._GAMMA_ON, 1)
