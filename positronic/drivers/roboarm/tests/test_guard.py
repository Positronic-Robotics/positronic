import numpy as np
import pytest

from positronic.drivers.roboarm import BoxSide
from positronic.drivers.roboarm.guard import (
    BOUNDS_AT_REST_S,
    Attachment,
    Guard,
    Side,
    WorkspaceBox,
    clip_to_range,
    refuse_box_while_moving,
    refuse_box_without_guard,
)

DESK = WorkspaceBox({BoxSide.DESK: Side('surface', (0.0, 0.0, 1.0), 0.0)})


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


def test_within_range_moves_each_joint_outside_its_range_to_the_nearer_limit_and_keeps_the_others():
    lower, upper = np.array([-1.0, -1.0, 0.0]), np.array([1.0, 1.0, 2.0])
    np.testing.assert_array_equal(clip_to_range(np.array([-3.0, 0.5, 2.5]), lower, upper), [-1.0, 0.5, 2.0])


def test_a_box_comes_only_after_the_joints_sent_rest():
    with pytest.raises(RuntimeError, match=f'only after {BOUNDS_AT_REST_S} s at rest'):
        refuse_box_while_moving(BOUNDS_AT_REST_S - 0.01, moving=False)
    refuse_box_while_moving(BOUNDS_AT_REST_S, moving=False)


def test_a_box_comes_only_while_the_arm_does_not_move():
    with pytest.raises(RuntimeError, match='at rest, and it moves'):
        refuse_box_while_moving(10.0, moving=True)


def test_a_box_needs_a_guard_and_no_box_needs_none():
    with pytest.raises(ValueError, match='needs a guard in the arm config'):
        refuse_box_without_guard(DESK, None)
    refuse_box_without_guard(None, None)
    refuse_box_without_guard(DESK, Guard())
