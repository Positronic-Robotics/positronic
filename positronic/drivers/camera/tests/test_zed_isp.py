"""The ZED's image processor registers over a fake vendor extension unit."""

import errno
import types

import pytest

from positronic.drivers.camera import zed_isp
from positronic.drivers.camera.tests.fakes import FakeExtensionUnit


def _registers(monkeypatch, unit: FakeExtensionUnit) -> zed_isp.ZedRegisters:
    monkeypatch.setattr(zed_isp, 'fcntl', types.SimpleNamespace(ioctl=unit.ioctl))
    monkeypatch.setattr(zed_isp.ZedRegisters, '_ANSWER_SEC', 0.0)
    monkeypatch.setattr(zed_isp.ZedRegisters, '_FLASH_ANSWER_SEC', 0.0)
    return zed_isp.ZedRegisters(fd=3)


def test_the_request_code_is_the_one_of_linux_uvcvideo_h():
    assert zed_isp.UVCIOC_CTRL_QUERY == 0xC0107521


def test_a_gamma_preset_writes_15_points_of_its_tone_curve_to_each_sensor_and_turns_both_curves_on(monkeypatch):
    unit = FakeExtensionUnit()
    _registers(monkeypatch, unit).set_gamma_preset(8)

    curve = zed_isp.GAMMA_PRESETS[7]
    assert curve[:3] == (29, 44, 68)
    expected = {}
    for first in (0x80181500, 0x80181D00):
        expected |= {first + offset: point for offset, point in enumerate(curve[:15])}
        expected[first + 0x10] = 1
    assert unit.registers == expected


def test_each_request_fills_the_length_that_the_camera_states(monkeypatch):
    unit = FakeExtensionUnit(length=64)
    registers = _registers(monkeypatch, unit)
    registers.write(0x80181033, 7)

    assert registers.read(0x80181033) == 7
    assert set(unit.sizes) == {64}


def test_a_register_that_reads_another_value_after_a_write_raises_an_error_that_names_it(monkeypatch):
    unit = FakeExtensionUnit(stuck={0x80181D03: 0})

    with pytest.raises(OSError, match='ZED register 0x80181d03 reads 0 after a write of 97') as raised:
        _registers(monkeypatch, unit).set_gamma_preset(8)
    assert raised.value.errno == errno.EIO


@pytest.mark.parametrize('preset', [0, 10])
def test_a_preset_outside_1_to_9_raises(monkeypatch, preset):
    with pytest.raises(ValueError, match=f'not {preset}'):
        _registers(monkeypatch, FakeExtensionUnit()).set_gamma_preset(preset)


def test_the_stored_serial_is_the_number_in_the_serial_record_of_the_flash_memory(monkeypatch):
    unit = FakeExtensionUnit(serial=10000002)

    assert _registers(monkeypatch, unit).stored_serial() == 10000002
    assert set(unit.sizes) == {384}


def test_a_stored_serial_read_tries_again_until_the_camera_answers_the_serial_record(monkeypatch):
    unit = FakeExtensionUnit(serial=10000002, blank_reads=2)

    assert _registers(monkeypatch, unit).stored_serial() == 10000002
    assert unit.flash_reads == 3


def test_a_camera_that_answers_no_serial_record_raises_after_the_last_try(monkeypatch):
    unit = FakeExtensionUnit()

    with pytest.raises(OSError, match='not its serial record') as raised:
        _registers(monkeypatch, unit).stored_serial()
    assert raised.value.errno == errno.EIO
    assert unit.flash_reads == zed_isp.ZedRegisters._SERIAL_TRIES
