# Signals of a camera with more than one output

`positronic/keys.py` names the signals of each camera. Every embodiment, codec, policy and recording uses these names.

## The names

A camera is one channel, `image.<camera>`, for example `image.exterior`. The primary output of a camera keeps the
key of the camera. Each other output puts its name after the key of the camera. For example, the depth image of
`image.exterior` is `image.exterior.depth`, and its right stereo view is `image.exterior.right`.

The name of a camera and the name of an output are each one segment: not empty, and with no dot. No output has the
name `frames`: the dataset stores the frame index of the video signal `<name>` as `<name>.frames`.

Do not write the key of an output as a literal or as an f-string. `positronic/keys.py` is the source of the names:

- `keys.camera_output(camera, output)` gives the key of `output` of `camera`. It raises `ValueError` for a name that
  does not obey the rule above.
- `keys.camera_of(name)` gives the camera key of a camera key or of an output key, and `None` for another key.
- `keys.is_camera(name)` tells if `name` is a camera key. An output key also starts with `keys.IMAGE_PREFIX`, so code
  that picks the cameras out of a set of keys uses `keys.is_camera`.
- `keys.DEPTH` and `keys.RIGHT_VIEW` are the output names that a driver and a codec share.

The name of an output follows the rule for [the signals of an arm](MULTI_ARM.md). The camera is the channel, as an
arm is, and the output is a field of that channel, as `q` is a field of `robot_state.left`. The rules differ at one
point: a robot with one arm omits the name of the arm, but each camera always has a name.

## The source of an output

A camera can send an output in the message of its channel or on a port of its own. The key of the output is the same.
In the message of its channel, a camera sends the outputs of one grab in one `CameraFrame`. A policy and the recording
then get these outputs with one time.
The DROID embodiment observes the depth of a ZED camera on its own port, because the camera computes depth only on some
frames. So the depth that a step gets can come from an earlier frame than the primary image.

The harness refuses an embodiment with an observation under `keys.IMAGE_PREFIX` that is not a camera or an output of
a camera that the embodiment observes. It fails the first step when two observations give one key.

## Who gets an output

A camera output goes to a remote server only when the server or its client stack names the key in
[`needs.observations`](offboard/README.md#observation-requirements). `image_observation` names outputs with
three colour channels, such as a right view. `encode_depth` names depth images.

Camera metadata, such as a camera matrix, also travels on request. The embodiment offers it under
`keys.camera_meta_of(camera)`, for example `camera_meta.exterior`.

The recorder stores each output as a separate signal with its own frame time. It stores metadata
once per episode, keyed by camera, including cameras that only the recorder sees.

The harness reserves `keys.camera_delivery(image)` for the delivery number of each image.
For example, `image.wrist.delivery` and `image.wrist.delivery_right` share a number when both images arrive together.
If the right view comes on a separate port, its number advances only when that port delivers a new message.
A new camera message advances it even if the pixels and the simulation time did not change. Repeated reads keep
the number. This observation travels only on request. The recorder already stores one entry per delivery.
