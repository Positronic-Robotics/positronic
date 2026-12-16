import mujoco as mj
import numpy as np
import pytest

from positronic.drivers.roboarm.motion import Motion
from positronic.drivers.roboarm.servo import Reach, Servo, ServoModel, ServoTuning

ONES = np.ones(3)

ARM = """
<mujoco>
  <worldbody>
    <body>
      <joint name="joint1" axis="0 0 1" range="-3 3"/>
      <geom type="sphere" size="0.04"/>
      <site name="tool"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_a_motion_takes_one_limit_per_joint_with_or_without_a_jerk():
    assert Motion(ONES, 2 * ONES).jerk is None
    jerk = Motion(ONES, 2 * ONES, 3 * ONES).jerk
    assert jerk is not None and np.array_equal(jerk, 3 * ONES)


@pytest.mark.parametrize(
    'limits',
    [
        {'speed': np.ones((2, 3)), 'accel': np.ones((2, 3))},
        {'speed': ONES, 'accel': np.ones(2)},
        {'speed': ONES, 'accel': ONES, 'jerk': np.ones(4)},
        {'speed': np.float64(1.0), 'accel': np.float64(1.0)},
    ],
)
def test_a_motion_refuses_limits_that_are_not_one_value_per_joint(limits):
    with pytest.raises(ValueError, match='shape'):
        Motion(**limits)


@pytest.mark.parametrize('bad', [0.0, -1.0, np.nan])
@pytest.mark.parametrize('name', ['speed', 'accel', 'jerk'])
def test_a_motion_refuses_a_limit_that_is_not_above_zero(name, bad):
    limits = {'speed': ONES.copy(), 'accel': ONES.copy(), 'jerk': ONES.copy()}
    limits[name][1] = bad
    with pytest.raises(ValueError, match=f'Motion {name} has a limit that is not above 0'):
        Motion(**limits)


def test_the_servo_refuses_a_motion_with_no_jerk():
    model = mj.MjModel.from_xml_string(ARM)
    reach = Reach(center=np.zeros(3), radius_m=0.5, wrist_offset=np.zeros(3))
    arm = ServoModel(model, 'tool', Motion(np.ones(1), np.ones(1)), reach, 0.04)
    with pytest.raises(ValueError, match='no jerk'):
        Servo(arm, ServoTuning())
