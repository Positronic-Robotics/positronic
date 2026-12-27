import numpy as np
import pytest

from positronic.drivers.roboarm.dls import Room, damped_step

FAR = np.full(3, 1.0)


def _step(error: list[float], room: Room) -> np.ndarray:
    return damped_step(np.eye(3), np.array(error), 0.05, 0.05, 0.05, room=room)


@pytest.mark.parametrize(
    'error, gradients, expected',
    [
        pytest.param([0.01, -0.1, 0.1], [[-1.0, 1.0, 0.0]], [0.0, 0.0, 0.05], id='turned-into-the-joint-range'),
        pytest.param(
            [-0.01, -0.02, 0.0], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], [0.005, -0.005, 0.0], id='one-limit-lets-go'
        ),
        pytest.param([-0.02, -0.01, 0.0], [[-1.0, 1.0, 0.0]], [0.0, 0.0, 0.0], id='both-limits-hold'),
    ],
)
def test_the_step_goes_as_near_as_the_limits_allow(
    error: list[float], gradients: list[list[float]], expected: list[float]
):
    pairs = Room(np.zeros(len(gradients)), np.array(gradients))
    step = _step(error, pairs.with_joint_range(np.array([0.0, 1.0, 1.0]), FAR))
    np.testing.assert_allclose(step, expected, atol=1e-5)


def test_no_step_beside_many_limits_passes_one_or_leaves_a_nearer_step():
    rng = np.random.default_rng(0)
    for _ in range(300):
        jacobian, gradients = rng.normal(size=(6, 6)) * 0.3, rng.normal(size=(7, 6)) * 0.3
        error = rng.normal(size=6) * 0.01
        ranges = rng.uniform(0.0, 0.03, (2, 6)) * (rng.random((2, 6)) < 0.7)
        room = Room(rng.uniform(0.0, 0.004, 7) * (rng.random(7) < 0.5), gradients).with_joint_range(*ranges)
        step = damped_step(jacobian, error, 0.05, 0.05, 10.0, room=room)
        assert np.min(room.distances + room.gradients @ step) > -1e-6

        others = step + rng.normal(size=(200, 6)) * 10 ** rng.uniform(-5, -2, (200, 1))
        others = others[np.all(room.distances + others @ room.gradients.T >= 0.0, axis=1)]
        miss = np.linalg.norm(others @ jacobian.T - error, axis=1)
        assert np.all(miss > np.linalg.norm(jacobian @ step - error) - 1e-5)
