import math

import pytest

from positronic.drivers.gripper.force_cap import capped_finger_step, checked_gripper_force_cap

CAP_N = 10.0


@pytest.mark.parametrize('closing_sign', [-1.0, 1.0])
def test_a_close_at_the_cap_holds_the_setpoint_and_a_close_below_it_steps(closing_sign: float):
    at_cap, below_cap = closing_sign * CAP_N, closing_sign * (CAP_N - 0.1)
    close = closing_sign * 0.002

    assert capped_finger_step(0.02, 0.02 + close, closing_sign, at_cap, CAP_N) == 0.02
    assert capped_finger_step(0.02, 0.02 + close, closing_sign, below_cap, CAP_N) == 0.02 + close


@pytest.mark.parametrize('closing_sign', [-1.0, 1.0])
def test_an_open_steps_also_past_the_cap(closing_sign: float):
    open_ = -closing_sign * 0.002

    assert capped_finger_step(0.02, 0.02 + open_, closing_sign, closing_sign * 3 * CAP_N, CAP_N) == 0.02 + open_


def test_with_no_cap_a_close_steps_at_any_effort():
    assert capped_finger_step(0.02, 0.018, -1.0, -1000.0, None) == 0.018


def test_a_cap_of_zero_is_no_cap_and_one_that_is_no_finite_force_is_refused():
    assert checked_gripper_force_cap(0.0) is None
    assert checked_gripper_force_cap(None) is None
    assert checked_gripper_force_cap(12) == 12.0
    for cap_n in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match='gripper_force_cap_n'):
            checked_gripper_force_cap(cap_n)
