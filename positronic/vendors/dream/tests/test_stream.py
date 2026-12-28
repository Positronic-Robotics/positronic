from positronic.policy.needs import stated_needs
from positronic.vendors.dream.stream import CAMERAS, DreamStream


def test_the_stream_states_each_camera_that_it_uploads_as_needs():
    stream = DreamStream(video_bitrate=1_000_000, max_lead_s=1.0)

    assert stated_needs(stream.meta()).observations == CAMERAS
