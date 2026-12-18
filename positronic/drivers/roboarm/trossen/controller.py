"""The controller of a Trossen WidowX AI arm, as each driver of the arm meets it: the joints, the loop rate, the
session, and the grip that the gripper joint reads as.

A follower and a leader share the controller and differ in the end effector that a session opens with.
"""

import contextlib
import logging
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from positronic.drivers import vendor_import

# trossen_arm lives in the `trossen` extra, which the type-check environment does not install.
with vendor_import(
    'trossen_arm', 'Trossen arm support', hint='Re-run with the trossen extra:\n  uv run --locked --extra trossen ...\n'
):
    import trossen_arm  # pyright: ignore[reportMissingImports]

logger = logging.getLogger(__name__)

ARM_JOINTS = 6
GRIPPER_JOINT = 6
HZ = 100
MOVE_TIMEOUT_S = 15.0  # the whole range of a joint at `pace.MOVE_SPEED`, and time to settle after it
# The share of the following error the controller allows within which the arm counts as arrived. It holds
# itself up with that error, so a tolerance tighter than the droop is one no move ever meets.
ARRIVED_SHARE = 0.5
# How long the controller's clock may stand still before the link counts as down. Telemetry arrives at
# over 200 Hz, so this is many missed frames, not a scheduling hiccup.
STALE_AFTER_S = 0.25
CONNECT_TIMEOUT_S = 20.0
# A reconnect runs on the control loop, so its timeout is what the loop stands still for on a failed attempt.
RECONNECT_TIMEOUT_S = 1.0


def configure(driver: Any, ip: str, timeout_s: float, end_effector: Any) -> None:
    """Open a session with the controller, clearing an error a previous one left behind."""
    driver.configure(trossen_arm.Model.wxai_v0, end_effector, ip, True, timeout_s)


def connect(ip: str, end_effector: Any) -> Any:
    """Open the arm controller and take ownership of it.

    A configuration that fails leaves a driver holding whatever it opened, so it goes back here.
    """
    driver = trossen_arm.TrossenArmDriver()
    try:
        configure(driver, ip, CONNECT_TIMEOUT_S, end_effector)
    except BaseException:
        # rules-allow: swallowed-error — the failure to configure is the one to report, and a session that
        # never opened has nothing to say about closing
        with contextlib.suppress(Exception):
            driver.cleanup()
        raise
    return driver


@contextlib.contextmanager
def opened(connect: Callable[[str], Any], ip: str) -> Iterator[Any]:
    """The arm, left idle and its handle given back however the run ends — including one that never starts."""
    driver = connect(ip)
    try:
        yield driver
    finally:
        try:
            driver.set_all_modes(trossen_arm.Mode.idle)
        # rules-allow: swallowed-error — an arm that cannot be reached cannot be set idle either, and the
        # handle still has to go back
        except trossen_arm.RuntimeError as exc:
            logger.error(f'The arm at {ip} was not set idle: {exc}')
        finally:  # an arm that will not go idle still has a handle to give back
            try:
                driver.cleanup()
            # rules-allow: swallowed-error — this runs in a `finally`, and a session that cannot be closed
            # must not replace the reason the run is ending
            except trossen_arm.RuntimeError as exc:
                logger.error(f'The session with the arm at {ip} did not close: {exc}')


def grip_of(position: float, closed: float, travel: float) -> float:
    """How closed the fingers are at the gripper joint ``position``, where the joint is ``closed`` at its lower limit
    and moves ``travel`` to its upper limit.

    The reading sits a little outside the joint range at either end, so it saturates to the 0..1 that a ``grip``
    port carries.
    """
    return float(np.clip(1.0 - (position - closed) / travel, 0.0, 1.0))
