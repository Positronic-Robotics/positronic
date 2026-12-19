import numpy as np
import pytest

from positronic.drivers.roboarm.guard import Attachment


def _part(a: tuple[float, float, float], b: tuple[float, float, float]) -> Attachment:
    return Attachment(name='part', mount_type='test', link='link', a=a, b=b, radius=0.02)


@pytest.mark.parametrize('b', [(0.0, 0.0, 0.0), (0.004, 0.0, 0.0), (0.05, 0.03, -0.04)])
def test_the_axis_points_of_an_attachment_cover_each_point_of_its_capsule(b: tuple[float, float, float]):
    part = _part((0.0, 0.0, 0.0), b)
    points, cover = part.axis_points(0.01)
    rng = np.random.default_rng(0)
    along = rng.uniform(0.0, 1.0, (2000, 1)) * np.asarray(b)
    off = rng.normal(size=(2000, 3))
    inside = along + off / np.linalg.norm(off, axis=1, keepdims=True) * part.radius * rng.uniform(0.0, 1.0, (2000, 1))
    gaps = np.linalg.norm(inside[:, None, :] - points[None, :, :], axis=2) - cover[None, :]
    assert np.all(gaps.min(axis=1) <= 1e-12)
    np.testing.assert_array_equal(points[[0, -1]], [part.a, part.b])
    assert np.all(np.linalg.norm(np.diff(points, axis=0), axis=1) <= 0.01 + 1e-12)
