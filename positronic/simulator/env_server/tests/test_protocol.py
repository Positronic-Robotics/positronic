import dataclasses

import numpy as np
import pytest

from positronic.simulator.env_server import protocol


@pytest.mark.parametrize('arm', [None, 'left'])
@pytest.mark.parametrize('arm_error', [False, True])
def test_an_arm_observation_round_trips_through_the_wire(arm: str | None, arm_error: bool):
    observation = protocol.ArmObs(
        joint_pos=np.arange(6, dtype=np.float32),
        joint_vel=np.full(6, 0.5),
        eef_pos=np.array([0.1, 0.2, 0.3]),
        eef_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        grip=0.25,
        arm_error=arm_error,
    )

    decoded = protocol.ArmObs.decode(protocol.decode(protocol.encode(observation.encode(arm))), arm)

    for field in dataclasses.fields(protocol.ArmObs):
        np.testing.assert_array_equal(getattr(decoded, field.name), getattr(observation, field.name))


def test_an_env_that_sends_no_arm_error_reports_an_arm_in_no_error():
    raw = protocol.ArmObs(np.zeros(7), np.zeros(7), np.zeros(3), np.array([1.0, 0, 0, 0]), 0.0).encode('right')
    del raw[protocol.arm_channel(protocol.OBS_ARM_ERROR, 'right')]

    assert protocol.ArmObs.decode(raw, 'right').arm_error is False


def test_an_observation_that_lacks_a_field_of_its_arm_names_the_field():
    raw = protocol.ArmObs(np.zeros(7), np.zeros(7), np.zeros(3), np.array([1.0, 0, 0, 0]), 0.0).encode('left')

    with pytest.raises(KeyError, match='joint_pos.right'):
        protocol.ArmObs.decode(raw, 'right')
