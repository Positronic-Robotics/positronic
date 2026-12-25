from positronic.policy.codecs.tests.stated_cameras import check_presets
from positronic.vendors.lerobot_0_3_3 import codecs


def test_each_preset_states_each_camera_that_its_encoding_reads():
    check_presets(codecs)
