# Cameras: the `cameras` static

Each episode that the harness records on a real rig has `cameras` in its statics (`CAMERAS`). Under each image
signal, it holds the `meta` of the camera that sends that signal (`cameras_entry`). The meta of a ZED camera names its
driver (`ZedDriver`).

## `model`

Each meta holds `model`, the model of the camera, for example `realsense_d405` or `zed_x`. The camera config names it,
so the meta holds it before the camera opens. A ZED model has the lower-case name of its model in the ZED SDK
(`sl.MODEL`). `model` is null where the config names no model. A DROID sideview config names none, because a DROID rig
can have a ZED 2 or a ZED 2i on each side.

## `camera_matrix`

A camera whose driver knows the matrix of its image records it as `camera_matrix`:

- a 3x3 matrix `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`, in pixels;
- of the image that the driver sends, which is the image that the episode records;
- in the OpenCV convention: x to the right, y down, and the centre of the top-left pixel at `(0, 0)`.

The image has no lens distortion: a ZED driver sends a rectified view. A camera whose driver does not know the
matrix records no `camera_matrix`. `cameras` holds no pose of a camera.

The meta of a ZED camera states the size of that image beside the matrix as `eye_size`, `[width, height]` in pixels.

## `right_camera_matrix`

A ZED camera with a `right_size`, `[width, height]`, sends the rectified right view of each grab at that size, as
`image.<camera>.right`. `right_camera_matrix` is the camera matrix of that view, in the form of `camera_matrix`. It is
null where `right_size` is null.

Pixel `(u, v)` of the right view is pixel `(u / sx, v / sy)` of the rectified right image at `eye_size`, where `sx` and
`sy` are the scales of the width and of the height. So `right_camera_matrix` holds the `fx` and `cx` of that image times
`sx`, and its `fy` and `cy` times `sy`, with no shift of a part of a pixel.

A left view that a reader shrinks has the grid of the next section, also with `cv2.INTER_AREA`. At half size, the same
point is 0.25 pixels further left and further up in that grid than in the grid of the right view. Use the matrix of the
next section for the left view, and `right_camera_matrix` for the right view.

## The matrix of a resized image

A policy can resize each image before it goes to its server (`TransformImages`). The episode records the stack that
the server declared, with each size, under `inference.policy.server.*`. Each resize keeps the pixel centres
([codec guide](../../policy/codecs/README.md#images)). So an image of `w x h` resized to `w' x h'` has this matrix,
with `sx = w' / w` and `sy = h' / h`:

```
fx' = sx * fx        cx' = sx * (cx + 0.5) - 0.5
fy' = sy * fy        cy' = sy * (cy + 0.5) - 0.5
```

The same rule gives the matrix of a resized right view, from `right_camera_matrix` and `right_size`.

`ResizeMode.PAD` then moves the image by its padding. Add `(W - w') // 2` to `cx'` and `(H - h') // 2` to `cy'`,
where `W x H` is the size that the codec states.
