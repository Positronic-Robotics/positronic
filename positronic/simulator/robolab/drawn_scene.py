"""Whether a camera draws a body of the scene, from its depth image.

A renderer can leave a body out of the image while the physics still holds it. The depth at the pixel of a point of that
body is then the depth of what stands behind it. Each function takes an ``(h, w)`` image of distances to the image
plane, not finite where the camera sees no surface, and ``(n, 3)`` points in the camera's optical frame (z forward, y
down). A body with no point in view counts as drawn.
"""

import numpy as np

# How far the drawn surface may be from a point of a body, in meters.
_NEAR_M = 0.05


def _behind(depth: np.ndarray, intrinsics: np.ndarray, points: np.ndarray) -> np.ndarray:
    """How far the drawn surface is behind each point in view, in meters."""
    height, width = depth.shape
    front = points[points[:, 2] > 0]
    pixels = front @ intrinsics.T
    u, v = np.floor(pixels[:, :2] / pixels[:, 2:]).astype(int).T
    in_view = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return depth[v[in_view], u[in_view]] - front[in_view, 2]


def body_drawn(depth: np.ndarray, intrinsics: np.ndarray, points: np.ndarray) -> bool:
    """Whether the image shows a body, from points in it: one of them has a surface at it or in front of it."""
    behind = _behind(depth, intrinsics, points)
    return behind.size == 0 or bool((behind <= _NEAR_M).any())


def surface_drawn(depth: np.ndarray, intrinsics: np.ndarray, points: np.ndarray) -> bool:
    """Whether the image shows a surface, from points on it: the camera sees past no more of them than it sees. A point
    with another body in front of it does not count."""
    behind = _behind(depth, intrinsics, points)
    past = ~(behind <= _NEAR_M)  # true for a depth that is not finite
    return bool(past.sum() <= (np.abs(behind) <= _NEAR_M).sum())
