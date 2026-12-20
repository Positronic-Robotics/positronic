# Cameras: the `cameras` static

Each episode that the harness records on a real rig has `cameras` in its statics (`CAMERAS`). Under each image
signal, it holds the `meta` of the camera that sends that signal (`cameras_entry`). Each meta names its driver.

## `camera_matrix`

A camera whose driver knows the matrix of its image records it as `camera_matrix`:

- a 3x3 matrix `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`, in pixels;
- of the image that the driver sends, which is the image that the episode records;
- in the OpenCV convention: x to the right, y down, and the centre of the top-left pixel at `(0, 0)`.

The image has no lens distortion: a ZED driver sends a rectified view. A camera whose driver does not know the
matrix records no `camera_matrix`. `cameras` holds no pose of a camera.

## The matrix of a resized image

A policy can resize each image before it goes to its server (`TransformImages`). The episode records the stack that
the server declared, with each size, under `inference.policy.server.*`. Each resize keeps the pixel centres
([codec guide](../../policy/codecs/README.md#images)). So an image of `w x h` resized to `w' x h'` has this matrix,
with `sx = w' / w` and `sy = h' / h`:

```
fx' = sx * fx        cx' = sx * (cx + 0.5) - 0.5
fy' = sy * fy        cy' = sy * (cy + 0.5) - 0.5
```

`ResizeMode.PAD` then moves the image by its padding. Add `(W - w') // 2` to `cx'` and `(H - h') // 2` to `cy'`,
where `W x H` is the size that the codec states.
