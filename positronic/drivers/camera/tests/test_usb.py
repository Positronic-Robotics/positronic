"""The USB devices that the kernel lists under sysfs, read from a fake sysfs tree."""

from pathlib import Path

import pytest

from positronic.drivers.camera import usb

SERIAL = 39567055
USB_BUS = 1
DEVICE_NUMBER = 43


def _sysfs_device(root: Path, name: str, **files: object) -> None:
    """A device directory under ``root``, with one file for each of ``files``."""
    (root / name).mkdir()
    for file, value in files.items():
        (root / name / file).write_text(f'{value}\n')


def test_the_usb_address_of_a_camera_comes_from_the_kernel_device_with_its_serial(tmp_path, monkeypatch):
    _sysfs_device(tmp_path, '1-2', busnum=1, devnum=25)
    _sysfs_device(tmp_path, '1-2.2', serial=SERIAL, busnum=USB_BUS, devnum=DEVICE_NUMBER)
    _sysfs_device(tmp_path, '1-2.2:1.0')
    _sysfs_device(tmp_path, '2-3', serial='OV0001', busnum=2, devnum=39)
    monkeypatch.setattr(usb, 'USB_DEVICES_DIR', tmp_path)

    assert usb.usb_address(SERIAL) == (USB_BUS, DEVICE_NUMBER)
    assert usb.usb_address(SERIAL + 1) is None


def test_the_usb_address_of_a_camera_whose_files_go_during_the_read_is_none(tmp_path, monkeypatch):
    # The kernel removed the device's busnum and devnum files after the serial file was read.
    _sysfs_device(tmp_path, '1-2.2', serial=SERIAL)
    monkeypatch.setattr(usb, 'USB_DEVICES_DIR', tmp_path)

    assert usb.usb_address(SERIAL) is None


def test_the_usb_address_raises_a_read_error_that_is_not_a_removed_device(tmp_path, monkeypatch):
    _sysfs_device(tmp_path, '1-2.2', serial=SERIAL)
    (tmp_path / '1-2.2' / 'busnum').mkdir()
    monkeypatch.setattr(usb, 'USB_DEVICES_DIR', tmp_path)

    with pytest.raises(IsADirectoryError):
        usb.usb_address(SERIAL)
