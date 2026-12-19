import configuronic as cfn

from positronic.dataset.gst_video import GstH264Encoder, RawFormat
from positronic.dataset.video import LibavEncoder, preferred_or_fallback

# Jetson hardware H.264: nvvidconv converts to I420 on the VIC, and nvv4l2h264enc encodes on NVENC.
# 33_333 bits is 1 Mbit/s at 30 fps, which measured about 4.8 KiB per frame on SVGA ZED cameras.
jetson_h264 = cfn.Config(
    GstH264Encoder,
    encode=(
        *('nvvidconv', '!', 'video/x-raw(memory:NVMM),format=I420', '!'),
        *('nvv4l2h264enc', 'control-rate=1', 'bitrate={bitrate_bps}', 'iframeinterval={gop}', 'idrinterval={gop}'),
        *('insert-sps-pps=true', 'num-B-Frames=0'),
    ),
    elements=('nvvidconv', 'nvv4l2h264enc'),
    frame_bits=33_333,
    raw_format=RawFormat.BGRX,
)

# libx264 on one core, for a host without the hardware encoder
libx264_veryfast = cfn.Config(LibavEncoder, options=(('preset', 'veryfast'), ('threads', '1')))


# NVIDIA desktop GPU H.264 through h264_nvenc. At the default cq, 720p camera streams keep the quality of libx264 at its
# defaults. With adaptive quantization off, these streams take about 30 % fewer bytes at the same PSNR.
@cfn.config(cq=31.5)
def nvenc_h264(cq: float) -> LibavEncoder:
    """``cq`` is the constant quality of h264_nvenc: a lower cq writes larger files at a higher quality."""
    return LibavEncoder(
        codec='h264_nvenc',
        options=(
            ('preset', 'p4'),
            ('profile', 'high'),
            ('rc', 'vbr'),
            ('cq', str(cq)),
            ('b', '0'),
            ('bf', '3'),
            ('b_ref_mode', 'middle'),
            ('spatial_aq', '0'),
            ('temporal_aq', '0'),
            ('rc-lookahead', '20'),
        ),
    )


# Intel GPU H.264 through Quick Sync (oneVPL). At intelligent constant quality 27, 720p camera streams take about the
# bytes of libx264_veryfast, at a higher PSNR and SSIM.
qsv_h264 = cfn.Config(LibavEncoder, codec='h264_qsv', pix_fmt='nv12', options=(('global_quality', '27'),))

# Quick Sync where this host opens a session, else libx264_veryfast
qsv_h264_or_libx264_veryfast = cfn.Config(preferred_or_fallback, preferred=qsv_h264, fallback=libx264_veryfast)
