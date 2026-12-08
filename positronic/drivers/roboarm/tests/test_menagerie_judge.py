"""The convex hull distance of the Menagerie judge."""

import numpy as np

from positronic.drivers.roboarm.tests.menagerie_judge import _nearest_on_simplex


def test_a_flat_simplex_off_the_origin_gives_the_point_of_its_plane_nearest_to_the_origin():
    """Rounding can make the 4-point simplex of GJK flat; the origin is then not inside it."""
    square = [np.array([x, y, 1.0]) for x, y in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))]
    nearest, held_by = _nearest_on_simplex(square)
    np.testing.assert_allclose(nearest, [0.0, 0.0, 1.0])
    assert len(held_by) == 1


def test_a_simplex_around_the_origin_gives_the_origin():
    corners = [np.array(p) for p in ((1.0, 0.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, -1.0), (0.0, 0.0, 1.0))]
    nearest, held_by = _nearest_on_simplex(corners)
    np.testing.assert_array_equal(nearest, np.zeros(3))
    assert len(held_by) == 4
