import errno
from pathlib import Path
from typing import NamedTuple

USB_DEVICES_DIR = Path('/sys/bus/usb/devices')


class UsbAddress(NamedTuple):
    """The bus and the device number of a USB device. The kernel gives a new device number at each enumeration."""

    bus: int
    device: int


def usb_address(serial: int) -> UsbAddress | None:
    """The address of the USB device with the serial ``serial``, or None while the kernel shows no such device.

    The HID half of a ZED 2 or a ZED 2i carries the camera's serial number.
    """
    for serial_file in USB_DEVICES_DIR.glob('*/serial'):
        try:
            if serial_file.read_text().strip() != str(serial):
                continue
            device = serial_file.parent
            return UsbAddress(int((device / 'busnum').read_text()), int((device / 'devnum').read_text()))
        except OSError as e:
            # A device that leaves the bus during the read removes its files: ENOENT at the open, ENODEV at the read.
            if e.errno not in (errno.ENOENT, errno.ENODEV):
                raise
    return None
