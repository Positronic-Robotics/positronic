from positronic.policy.codecs.tests.stated_cameras import check_presets
from positronic.vendors.lerobot import codecs


def test_each_preset_states_each_camera_that_its_encoding_reads():
    check_presets(codecs)
