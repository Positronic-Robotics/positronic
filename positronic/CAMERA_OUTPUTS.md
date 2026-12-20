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
In the message of its channel, a camera sends a `CameraFrame` of `positronic.drivers.camera`: the primary output in
`array`, and each other output of the same grab under its name in `outputs`. `Serializers.camera_images` gives each
output under its key, so a policy and the recording get the outputs of one grab, with one time. The names, the shapes
and the dtypes of the outputs stay the same for the life of a channel: the shared memory pipe sends them once.
The DROID embodiment observes the depth of a ZED camera on its own port, because the camera computes depth only on some
frames. So the depth that a step gets can come from an earlier frame than the primary image.

The harness refuses an embodiment with an observation under `keys.IMAGE_PREFIX` that is not a camera or an output of
a camera that the embodiment observes. It fails the first step when two observations give one key.

## Who gets an output

An output of a camera goes to a remote server only when the needs of the server name its key.
[What a policy needs](policy/docs/needs.md#the-check-in-a-run) gives the rule. A codec that reads an output states its
key as needs. `image_observation` does this for an output with three colour channels, such as a right view.

The meta of a camera, for example its camera matrix, travels on ask too. A policy gets it under
`keys.camera_meta_of(camera)`, for example `camera_meta.exterior`. The episode statics hold the same meta under the key
of the camera. It is not a recorded signal.

The recording stores each output as a signal of its own, at the time of its frame.
