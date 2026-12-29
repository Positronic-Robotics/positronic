from positronic.cfg import codecs
from positronic.policy.codecs.tests.stated_cameras import check_presets


def test_each_preset_states_each_camera_that_its_encoding_reads():
    check_presets(codecs)
