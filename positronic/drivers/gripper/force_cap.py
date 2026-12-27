"""The gripper force cap that a driver puts on a close of its gripper."""

from positronic.utils import check_finite_nonnegative


def checked_gripper_force_cap(cap_n: float | None) -> float | None:
    """``cap_n`` as the gripper force cap in newtons that a driver runs: None for no cap, also for 0. Raises ValueError
    where it is no finite force."""
    if cap_n is not None:
        check_finite_nonnegative(cap_n, 'gripper_force_cap_n')
    return float(cap_n) if cap_n else None


def capped_finger_step(sent: float, step: float, closing_sign: float, effort: float, cap_n: float | None) -> float:
    """The finger setpoint of a gripper in position mode that moves from ``sent`` to ``step``: ``sent`` where the step
    closes and ``effort`` pushes closed with ``cap_n`` or more, else ``step``. ``closing_sign`` is the sign of a close
    in the units of the setpoint and of ``effort``. None sets no cap."""
    closes = (step - sent) * closing_sign > 0
    at_cap = cap_n is not None and closing_sign * effort >= cap_n
    return sent if closes and at_cap else step
