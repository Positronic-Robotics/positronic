import configuronic as cfn

from positronic.drivers.webxr import Frontend, SessionMode, WebXR

webxr = cfn.Config(WebXR, port=5005)


oculus = webxr.override(frontend=Frontend.HEADSET)
# The Quest with one camera in stereo. Two eyes side by side have about 5 times the pixels of the mono view. On a
# Jetson host, libx264 keeps 30 fps at that size only with a preset as fast as `veryfast`. The VBV cap keeps a keyframe
# near 2 times the size of the other frames, so that a keyframe does not freeze a slow link. The video holds 5 Mbps,
# because the bandwidth estimate of the page can go below the bitrate that this size needs.
oculus_stereo = oculus.override(
    video_start_bitrate=5_000_000,
    video_min_bitrate=5_000_000,
    video_max_bitrate=5_000_000,
    video_preset='veryfast',
    video_vbv_frames=2.0,
)
psvr2 = webxr.override(frontend=Frontend.HEADSET, session_mode=SessionMode.VR)

# iPhone controller: open the address that the WebXR server prints, with its pairing key, on the phone in XR Browser
iphone = webxr.override(frontend=Frontend.PHONE, use_https=False, sensitivity=2.0)

# Android phones require https
android = webxr.override(frontend=Frontend.PHONE, use_https=True, sensitivity=2.0)
