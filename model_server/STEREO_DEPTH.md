# Depth from a stereo camera in a policy server

A rig can send the right view of a stereo camera next to its left view, `image.<camera>`. A policy server then computes
the depth of the left view on its own GPU, with a stereo model of its choice. `positronic_model_server.stereo_depth`
does the steps between the observation and the depth in metres. It needs no Positronic installation.

## Ask for the right view

The client sends the right view and the camera meta only to a server that names them in the `needs` entry of its
metadata:

```python
metadata = {"needs": {"observations": ["image.exterior.right", "camera_meta.exterior"]}}
```

An entry that also names a camera, such as `image.exterior`, makes the client send only the cameras that it names ([the
table of the keys](../positronic/policy/docs/needs.md#the-check-in-a-run)). On a rig that sends no right view, the run
stops before the first command, and the error names the missing key.

## Compute the depth

Install onnxruntime 1.21 or newer in the environment of the server, with its CUDA libraries. This package does not
install it, because the version must fit the CUDA version of the server image:

```bash
pip install "onnxruntime-gpu[cuda,cudnn]"
```

Then load a model once, and call `stereo_depth` for each pair:

```python
from pathlib import Path

from positronic_model_server.server import Model, Session
from positronic_model_server.stereo_depth import OnnxStereoMatcher, StereoCamera, stereo_depth


class DepthSession(Session):
    def __init__(self, description, match):
        super().__init__(description)
        self._match = match

    def infer(self, observation):
        camera = StereoCamera.from_zed_meta(observation["camera_meta.exterior"], width=1280)
        depth = stereo_depth(
            self._match, observation["image.exterior"], observation["image.exterior.right"], camera
        )
        ...


match = OnnxStereoMatcher(Path("c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx"))
```

- The depth is a float32 array `(H, W)` of the size of the left view. It is the distance in metres along the optical
  axis of the left lens.
- `width` is the width of the left view that the camera sends. The camera matrix of the meta is in pixels of that image.
  Keep the same value where the client stack of the server shrinks the images with `restrict_image_size`. That component
  shrinks both views.
- A pixel is NaN where its match lies outside the right view, which is a band at the left side of the image. A pixel
  that an object hides from the right lens still gets a value. That value is a guess of the model.
- A camera with its own meta format needs no `from_zed_meta`: make a `StereoCamera` from the focal length, the baseline
  and the width.
- The first call at each image size also prepares the model for that size. Run one pair of the size that the server gets
  before it takes sessions.
- `match.provider` names the provider that runs the model. Without a GPU provider, the model runs on the processor,
  which takes seconds for each pair, and the log shows a warning.

## The offset between the two views

The ZED SDK gives a right view at half size, and its pixel `(u, v)` is pixel `(2u, 2v)` of the full view. A resize that
keeps the centre of the image, such as that of the client, puts the two views 0.5 pixels of the full view apart.
`StereoCamera.from_zed_meta` puts this offset in `infinity_disparity`, and `stereo_depth` removes it. Without this step,
a surface at 0.8 m reads about 5 mm too far with a focal length of 532 pixels and a baseline of 0.12 m. The error grows
with the square of the distance. The offset is measured at half size only. For another size, `from_zed_meta` applies the
same rule.

## Speed

The time of one `stereo_depth` call with C-Fast-FoundationStereo on an RTX PRO 6000 (Blackwell Server Edition), from the
images in memory to the depth in memory. Median of at least 60 calls, with onnxruntime-gpu 1.32.0:

| Size of both views | CUDA (the default) | TensorRT, FP32 | TensorRT, FP16 |
|---|---|---|---|
| 416x234 | 39 ms | 11 ms | 7.5 ms |
| 640x360 | 57 ms | 19 ms | 13 ms |
| 1280x720 | 197 ms | 68 ms | 42 ms |

With CUDA, the first call takes about 1 s. TensorRT first builds an engine for the image size, which takes 3 to 7
minutes. Save the engine, and the first call of the next start takes less than 1 s:

```python
import tensorrt  # Loads the libraries that onnxruntime needs. Import it before you make the matcher.

options = {
    "trt_fp16_enable": True,
    "trt_engine_cache_enable": True,
    "trt_engine_cache_path": "engines/640x360",  # An existing folder, one for each image size.
}
match = OnnxStereoMatcher(model, providers=[("TensorrtExecutionProvider", options), "CUDAExecutionProvider"])
```

- onnxruntime-gpu 1.32.0 needs `pip install "tensorrt-cu13>=10,<11"`. Without the TensorRT libraries, onnxruntime prints
  an error and runs the model with CUDA, and `match.provider` shows it.
- An engine fits one GPU type and one TensorRT version. Build it on the machine type that serves.
- FP16 changes the depth by 0.3 mm at the median and by 3 to 7 mm at the 99th percentile at the two smaller sizes. At
  1280x720, the 99th percentile is 102 mm: use FP32 there. FP32 stays within 1 mm of CUDA at each size. These numbers
  come from one pair.

## Models

`OnnxStereoMatcher` takes an ONNX file of the FoundationStereo family with free image sizes. The package ships no model.
Read the licence of a model before you use it:

| Model | File | Licence of the file |
|---|---|---|
| [C-Fast-FoundationStereo](https://huggingface.co/nvidia/c-fast-foundationstereo) | `onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx` | [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/). The research code of Fast-FoundationStereo has its own research-only licence, and this package does not use that code |
| [C-FoundationStereo-S](https://huggingface.co/nvidia/c-foundationstereo-s) | `onnx/deployable_foundation_stereo_s_dynamic.onnx` | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |

`stereo_depth` takes each function that gives the disparity of a pair in pixels, so a PyTorch model works too. The
function gets the left and the right view as uint8 RGB arrays `(H, W, 3)` of one size.
