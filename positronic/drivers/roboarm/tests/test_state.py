import numpy as np
import pytest

from positronic.drivers.roboarm import joint_limit_margin

LOWER, UPPER = np.array([-1.0, 0.0, -2.0]), np.array([1.0, 3.0, 2.0])


@pytest.mark.parametrize(
    'q, margin',
    [
        ([0.0, 1.5, 0.0], 1.0),  # joint 1 is 1 rad from both of its limits
        ([0.0, 1.5, 1.9], 0.1),  # joint 3 is 0.1 rad below its upper limit
        ([0.0, 0.0, 0.0], 0.0),  # joint 2 is at its lower limit
        ([-1.2, 1.5, 0.0], -0.2),  # joint 1 is 0.2 rad past its lower limit
    ],
)
def test_the_joint_limit_margin_is_the_least_distance_of_a_joint_to_its_limit(q: list[float], margin: float):
    assert joint_limit_margin(np.array(q), LOWER, UPPER) == pytest.approx(margin)
