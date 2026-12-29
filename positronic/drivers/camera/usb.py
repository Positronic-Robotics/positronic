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


def _read_or_none(file: Path) -> str | None:
    """The stripped text of ``file``, or None when the device that holds it left the bus."""
    try:
        return file.read_text().strip()
    except OSError as e:
        if e.errno not in (errno.ENOENT, errno.ENODEV):
            raise
    return None


def device_with_serial(serial: str) -> Path | None:
    """The sysfs directory of the USB device with the serial ``serial``, or None while the kernel shows none."""
    for serial_file in USB_DEVICES_DIR.glob('*/serial'):
        if _read_or_none(serial_file) == serial:
            return serial_file.parent.resolve()
    return None


def vendor_id(device: Path) -> str | None:
    """The USB vendor id of ``device`` as four hex digits, or None when the device left the bus."""
    return _read_or_none(device / 'idVendor')


def product_id(device: Path) -> str | None:
    """The USB product id of ``device`` as four hex digits, or None when the device left the bus."""
    return _read_or_none(device / 'idProduct')


def devices_of_vendor(vendor: str) -> list[Path]:
    """The sysfs directories of the USB devices with the vendor id ``vendor``."""
    return [file.parent.resolve() for file in USB_DEVICES_DIR.glob('*/idVendor') if _read_or_none(file) == vendor]


def port_peer(device: Path) -> Path | None:
    """The device on the port that the kernel pairs with the port of ``device``, or None when that port is empty or
    has no pair.

    A USB 3 port has a high-speed half and a SuperSpeed half, and the kernel links the two halves as peers.
    """
    peer = device / 'port' / 'peer' / 'device'
    return peer.resolve() if peer.exists() else None


def parent_device(device: Path) -> Path | None:
    """The hub above ``device``, or None for a device on a root hub's port and for a root hub."""
    parent = device.parent
    return parent if (parent / 'port').exists() else None
