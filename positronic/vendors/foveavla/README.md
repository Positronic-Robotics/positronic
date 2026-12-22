# FoveaVLA in Positronic

> **Status: Work in Progress.** The server is not validated on a robot.

## What it serves

FoveaVLA-Single, from [FoveaVLA](https://github.com/Stanford-TML/FoveaVLA) at commit `e7bfd85`. The model drives a
DROID Franka from one exterior ZED camera. Each request holds a full view, a foveal crop and metric depth for both.
FoveaVLA's server computes the depth from the stereo pair with Fast-FoundationStereo. The model answers 16 steps of
absolute joint positions and a grip, and then the box where the interaction is 8 steps ahead.

The positronic server starts FoveaVLA's own `scripts/serve.py` in a child process and speaks FoveaVLA's staged
WebSocket protocol to it on the loopback. It builds each request as FoveaVLA's DROID client (`examples/droid/main.py`)
does. Each session keeps its own connection and the last valid box, and the next request of that session is cropped
around that box. The first request of a session uses the full view as its crop.

## Install

Install positronic as its [README](../../../README.md#local-installation-via-uv) says, with its `uv venv -p 3.11` step.
Without that step `uv sync` fails on a new Ubuntu 24.04: its own Python has no headers, which `evdev` needs to compile.

Then clone FoveaVLA beside the positronic checkout and install it as its README says:

```bash
git clone https://github.com/Stanford-TML/FoveaVLA.git ../FoveaVLA
cd ../FoveaVLA
git checkout e7bfd85
uv venv --python 3.11
uv sync --locked
scripts/setup_fast_foundation_depth.sh
uv run scripts/download_checkpoint.py --model=foveavla_single
```

## Serve

```bash
uv run --locked python -m positronic.vendors.foveavla.server
```

The server serves the positronic WebSocket wire on port 8000. `--model.foveavla_root` is the FoveaVLA checkout
(default: `../FoveaVLA` from the positronic checkout). `--model.checkpoint` is relative to it (default:
`checkpoints/foveavla_single`). `--model.port` is the port of FoveaVLA's server (default: 8002).
`--model.mem_fraction` is the part of the GPU that JAX takes (default: 0.7); the depth stage uses the rest.
FoveaVLA's server binds every interface at its port, so block that port from other hosts.
The start fails where another process holds that port, such as a FoveaVLA server that outlived a killed positronic
server.

## What the rig sends

| Key | Value |
|-----|-------|
| `image.exterior` | The rectified left view, RGB, at the size the camera sends it (1280x720 on the target rig) |
| `image.exterior.right` | The rectified right view of the same frame, RGB, 640x360 |
| `camera_meta.exterior` | `camera_matrix` of the left view in pixels, and `baseline` in metres |
| `robot_state.q`, `grip`, `task` | 7 joint positions, the grip (0 = open, 1 = closed), the instruction |

The deployment states these keys as its needs, so a rig without one of them fails before the first call. The rig
sends only these keys, and the images as JPEG. The local stack does not resize them, so the server cuts the foveal crop from the full
source view. The rig plays 8 of the 16 steps at 15 Hz under DROID's impedance, and closes the gripper above 0.5, as
FoveaVLA's DROID client does.

These differ from FoveaVLA's DROID client: the images travel as JPEG, the server downscales the left view to the
640x360 stereo size by area averaging, and the ZED keeps its self-calibration on.

## Licence

FoveaVLA's code and weights are Apache-2.0. Its server imports Fast-FoundationStereo, whose code licence allows
research use only.
