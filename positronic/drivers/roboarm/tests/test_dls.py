import numpy as np

from positronic.drivers.roboarm.dls import Room, damped_step


def test_a_joint_that_the_room_turns_into_its_limit_stays_and_the_room_holds():
    def below_the_limit_of_joint_1(step: np.ndarray) -> np.ndarray:
        return np.array([step[0] < 0.0, False, False])

    room = Room(distances=np.zeros(1), gradients=np.array([[-1.0, 1.0, 0.0]]))
    step = damped_step(
        np.eye(3), np.array([0.01, -0.1, 0.1]), 0.05, 0.05, 0.05, locked=below_the_limit_of_joint_1, room=room
    )
    np.testing.assert_allclose(step, [0.0, 0.0, 0.05], atol=1e-5)
