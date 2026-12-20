"""A Trossen WidowX AI arm that a person moves by hand, read as a leader arm of the teleop service.

The controller holds the weight of the arm in ``external_effort`` mode with zero effort, where each joint is
back-drivable. A thread reads the joints and the gripper at the control rate, and ``reading`` gives the last
reading at once.

The arm carries the leader end effector, whose fingers are shorter than the fingers of a follower. Read as a
follower, a leader reports 5.9 mm less finger travel than it holds, and the controller then refuses each mode
change.

The gripper joint has the most friction of the arm. ``gripper_friction_constant`` sets the friction constant
term that the controller cancels on that joint, for each session, and the run puts the value of the arm back at its
end.
"""

import contextlib
import logging
import threading
import time
from collections.abc import Callable, Iterator
from ipaddress import IPv4Address

import numpy as np

from positronic.drivers import vendor_import
from positronic.teleop.leader import LeaderReading

# trossen_arm lives in the `trossen` extra, which the type-check environment does not install.
with vendor_import(
    'trossen_arm', 'Trossen arm support', hint='Re-run with the trossen extra:\n  uv run --locked --extra trossen ...\n'
):
    import trossen_arm  # pyright: ignore[reportMissingImports]

logger = logging.getLogger(__name__)

_ARM_JOINTS = 6
_GRIPPER_JOINT = 6
_HZ = 100
_CONNECT_TIMEOUT_S = 20.0
# A reconnect runs on the read thread, which reads nothing while it waits
_RECONNECT_TIMEOUT_S = 1.0
_RECONNECT_EVERY_S = 2.0
# How long the controller clock may stand still before the link counts as down
_STILL_CLOCK_S = 1.0
# How often a failure that stands is worth saying again
_COMPLAIN_EVERY_S = 5.0


def _configure(driver: trossen_arm.TrossenArmDriver, ip: IPv4Address, timeout_s: float) -> None:
    """Open a session with the controller of a leader arm, clearing an error that a previous session left."""
    driver.configure(
        trossen_arm.Model.wxai_v0, trossen_arm.StandardEndEffector.wxai_v0_leader, str(ip), True, timeout_s
    )


def _connect(ip: IPv4Address) -> trossen_arm.TrossenArmDriver:
    """Open the controller of a leader arm and take ownership of it."""
    driver = trossen_arm.TrossenArmDriver()
    try:
        _configure(driver, ip, _CONNECT_TIMEOUT_S)
    except BaseException:
        # rules-allow: swallowed-error — the failure to configure is the one to report
        with contextlib.suppress(Exception):
            driver.cleanup()
        raise
    return driver


class TrossenLeader:
    """One WidowX AI arm that a person moves by hand, as a ``LeaderArm``.

    The context opens the controller and frees the arm. Its exit sets the arm idle, where the arm falls unless it
    rests, and closes the controller.
    """

    joint_count = _ARM_JOINTS

    def __init__(
        self,
        ip: IPv4Address,
        *,
        gripper_friction_constant: float | None = None,
        connect: Callable[[IPv4Address], trossen_arm.TrossenArmDriver] = _connect,
        hz: float = _HZ,
    ):
        """
        :param ip: Address of the controller of the leader arm.
        :param gripper_friction_constant: The friction constant term of the gripper joint, in N, that the controller
            cancels. None keeps the value of the arm. Too large, and the trigger moves by itself.
        :param connect: ``ip -> TrossenArmDriver`` factory. A test injects its own.
        :param hz: The read rate.
        """
        self._ip = ip
        self._friction = gripper_friction_constant
        self._connect = connect
        self._period_s = 1.0 / hz
        self._reading: LeaderReading | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # The instant of the last failed read, while the link is down
        self._failed_at: float | None = None
        self._complained_at = -_COMPLAIN_EVERY_S
        self._exits = contextlib.ExitStack()

    def reading(self) -> LeaderReading | None:
        return self._reading

    def __enter__(self) -> 'TrossenLeader':
        with contextlib.ExitStack() as exits:
            driver = exits.enter_context(self._opened())
            limit = driver.get_joint_limits()[_GRIPPER_JOINT]
            exits.enter_context(self._gripper_friction(driver))
            self._free(driver)
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._read_loop,
                args=(driver, float(limit.position_min), float(limit.position_max - limit.position_min)),
                name=f'trossen-leader-{self._ip}',
                daemon=True,
            )
            self._thread.start()
            exits.callback(self._join)
            self._exits = exits.pop_all()
        return self

    def __exit__(self, *exc: object) -> None:
        self._exits.close()

    def _join(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    @contextlib.contextmanager
    def _opened(self) -> Iterator[trossen_arm.TrossenArmDriver]:
        """The controller of the arm, set idle and closed at the end."""
        driver = self._connect(self._ip)
        try:
            yield driver
        finally:
            try:
                driver.set_all_modes(trossen_arm.Mode.idle)
            # rules-allow: swallowed-error — an arm out of reach cannot be set idle, and its handle still goes back
            except trossen_arm.RuntimeError as exc:
                logger.error(f'The leader at {self._ip} was not set idle: {exc}')
            finally:
                try:
                    driver.cleanup()
                # rules-allow: swallowed-error — this runs in a `finally`, and must not replace the cause of the end
                except trossen_arm.RuntimeError as exc:
                    logger.error(f'The session with the leader at {self._ip} did not close: {exc}')

    @staticmethod
    def _set_gripper_friction(driver: trossen_arm.TrossenArmDriver, term: float) -> None:
        characteristics = driver.get_joint_characteristics()
        characteristics[_GRIPPER_JOINT].friction_constant_term = term
        driver.set_joint_characteristics(characteristics)

    @contextlib.contextmanager
    def _gripper_friction(self, driver: trossen_arm.TrossenArmDriver) -> Iterator[None]:
        """The gripper with ``gripper_friction_constant`` as its friction constant term, and the value of the arm back
        at the end."""
        if self._friction is None:
            yield
            return
        own = driver.get_joint_characteristics()[_GRIPPER_JOINT].friction_constant_term
        self._set_gripper_friction(driver, self._friction)
        logger.info(f'The gripper friction constant of the leader at {self._ip} is {self._friction}, from {own}')
        try:
            yield
        finally:
            try:
                self._set_gripper_friction(driver, own)
            # rules-allow: swallowed-error — an arm out of reach keeps the term until its next configuration
            except trossen_arm.RuntimeError as exc:
                logger.error(f'The leader at {self._ip} keeps the gripper friction constant {self._friction}: {exc}')

    def _free(self, driver: trossen_arm.TrossenArmDriver) -> None:
        """Hold the weight of the arm and leave each joint free to move."""
        driver.set_all_modes(trossen_arm.Mode.external_effort)
        # The SDK converts a list to its VectorDouble
        driver.set_all_external_efforts([0.0] * (_ARM_JOINTS + 1), 0.0, False)  # pyright: ignore[reportArgumentType]
        logger.info(f'The leader at {self._ip} is free to move, and the controller holds its weight')

    def _read_loop(self, driver: trossen_arm.TrossenArmDriver, closed: float, travel: float) -> None:
        """Read the arm until the stop. The instant of a reading is when the controller clock last moved, so a link
        that drops gives readings that age. A clock that stands still for ``_STILL_CLOCK_S`` counts as a down link."""
        stamp, moved_at = None, time.monotonic()
        while not self._stop.wait(self._period_s):
            output = self._output(driver)
            if output is None:
                continue
            now = time.monotonic()
            if output.header.timestamp == stamp:
                if now - moved_at >= _STILL_CLOCK_S:
                    logger.error(f'The clock of the leader at {self._ip} stood still for {now - moved_at:.1f} s')
                    self._failed_at, moved_at = now, now
                continue
            stamp, moved_at = output.header.timestamp, now
            joints = np.asarray(output.joint.arm.positions, dtype=np.float64)
            grip = float(np.clip(1.0 - (output.joint.gripper.position - closed) / travel, 0.0, 1.0))
            self._reading = LeaderReading(joints, grip, time.monotonic_ns())

    def _output(self, driver: trossen_arm.TrossenArmDriver) -> trossen_arm.RobotOutput | None:
        """The last output of the controller, or None while the link is down. While it stays down, open a new session
        each ``_RECONNECT_EVERY_S``."""
        now = time.monotonic()
        if self._failed_at is not None and now - self._failed_at < _RECONNECT_EVERY_S:
            return None
        try:
            if self._failed_at is not None:
                _configure(driver, self._ip, _RECONNECT_TIMEOUT_S)
                # A configuration loads the gripper friction constant that the controller stores
                if self._friction is not None:
                    self._set_gripper_friction(driver, self._friction)
                self._free(driver)
                self._failed_at = None
            return driver.get_robot_output()
        # rules-allow: swallowed-error — the reading ages, and its age shows the loss
        except trossen_arm.RuntimeError as exc:
            self._failed_at = now
            if now - self._complained_at >= _COMPLAIN_EVERY_S:
                self._complained_at = now
                logger.error(f'The leader at {self._ip} is not read: {exc}')
            return None
