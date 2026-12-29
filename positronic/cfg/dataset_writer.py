from functools import partial

import configuronic as cfn

from positronic.cfg import video_encoder
from positronic.dataset.local_dataset import LocalDatasetWriter

local = cfn.Config(partial, LocalDatasetWriter)
jetson = local.override(video_encoder=video_encoder.jetson_h264)
nvenc = local.override(video_encoder=video_encoder.nvenc_h264)
libx264_veryfast = local.override(video_encoder=video_encoder.libx264_veryfast)
qsv = local.override(video_encoder=video_encoder.qsv_h264_or_libx264_veryfast)
