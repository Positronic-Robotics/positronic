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
import math
import threading
import time
from collections.abc import Callable, Iterator
from ipaddress import IPv4Address

import numpy as np

from pimm.logging import LogEvery
from pimm.time import SystemClock
from positronic.drivers import vendor_import
from positronic.teleop.leader import LeaderReading, RestOutcome

from ..guard import clip_to_range
from ..models import TROSSEN_REST_JOINTS
from ..motion import quintic_time
from .pace import MIN_MOVE_TIME_S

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
# The peak joint speed, in rad/s, and the peak joint acceleration, in rad/s^2, of a travel of a leader. The leader
# travels toward the hands of the operator, so it travels slower than a move of a follower.
TRAVEL_PEAK_SPEED = 0.5
TRAVEL_PEAK_ACCEL = 1.0
# A leader is at rest when each joint is this near to rest
REST_TOLERANCE_RAD = 0.05
# The time that the exit waits for the travel to rest, past the time of the travel
REST_MARGIN_S = 2.0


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

    The context opens the controller and frees the arm. Its exit drives the arm to rest, then sets it idle and closes
    the controller. The controller holds the arm only at rest, so an idle arm anywhere else falls.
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
        self._complaints = LogEvery(logger, SystemClock(), _COMPLAIN_EVERY_S)
        self._exits = contextlib.ExitStack()
        # The target that the caller asked for last, a new array at each ask, and the one that the arm runs; None frees
        # the arm
        self._asked: np.ndarray | None = None
        self._applied: np.ndarray | None = None
        # The `time.monotonic()` instant at which the running travel ends. A new target waits for it, so that each
        # travel starts from rest
        self._travel_ends = -math.inf

    def reading(self) -> LeaderReading | None:
        return self._reading

    def travel_to(self, joints: np.ndarray | None) -> None:
        """Drive the arm by its motors to ``joints`` and hold it there against the hand, until ``travel_to(None)``
        frees it again. The read thread starts the travel, and the readings go on during it."""
        if joints is not None:
            joints = np.array(joints, dtype=np.float64)
            if joints.shape != (_ARM_JOINTS,) or not np.isfinite(joints).all():
                raise ValueError(f'a leader travels to {_ARM_JOINTS} finite joint positions, not {joints}')
        self._asked = joints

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
            exits.callback(self.rest)
            self._exits = exits.pop_all()
        return self

    def __exit__(self, *exc: object) -> None:
        self._exits.close()

    def rest(self) -> RestOutcome:
        """Drive the arm to rest, and wait for the end of that travel and a reading at rest after it. Wait at most
        ``REST_MARGIN_S`` past the end of the running travel for the rest travel to start, and past its end for the
        reading."""
        if self._reading is None:
            logger.error(f'The leader at {self._ip} gave no reading, so it does not travel to rest')
            return RestOutcome.NOT_AT_REST
        self.travel_to(TROSSEN_REST_JOINTS)
        asked = self._asked
        deadline = max(time.monotonic(), self._travel_ends) + REST_MARGIN_S
        while self._applied is not asked and time.monotonic() < deadline:
            time.sleep(self._period_s)
        if self._applied is not asked:
            logger.error(f'The leader at {self._ip} did not start its travel to rest, and it can fall when idle')
            return RestOutcome.NOT_AT_REST
        deadline = self._travel_ends + REST_MARGIN_S
        while not self._rested_after(self._travel_ends) and time.monotonic() < deadline:
            time.sleep(self._period_s)
        if not self._rested_after(self._travel_ends):
            gap = self._rest_gap()
            logger.error(f'The leader at {self._ip} is {gap:.2f} rad from rest, and it can fall when it goes idle')
            return RestOutcome.NOT_AT_REST
        logger.info(f'The leader at {self._ip} is at rest')
        return RestOutcome.AT_REST

    def _rested_after(self, instant: float) -> bool:
        """Whether a reading taken after the `time.monotonic()` ``instant`` is at rest."""
        reading = self._reading
        assert reading is not None
        return reading.taken_ns >= instant * 1e9 and self._rest_gap() <= REST_TOLERANCE_RAD

    def _rest_gap(self) -> float:
        """The largest joint distance in radians of the last reading from rest."""
        reading = self._reading
        assert reading is not None
        return float(np.max(np.abs(reading.joints - TROSSEN_REST_JOINTS)))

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
            # A free needs no fresh reading
            if self._asked is None and self._applied is not None:
                self._apply(driver, None, output)
            now = time.monotonic()
            if output.header.timestamp == stamp:
                if now - moved_at >= _STILL_CLOCK_S:
                    logger.error(f'The clock of the leader at {self._ip} stood still for {now - moved_at:.1f} s')
                    self._failed_at, moved_at = now, now
                continue
            stamp, moved_at = output.header.timestamp, now
            if (asked := self._asked) is not self._applied and now >= self._travel_ends:
                self._apply(driver, asked, output)
            joints = np.asarray(output.joint.arm.positions, dtype=np.float64)
            grip = float(np.clip(1.0 - (output.joint.gripper.position - closed) / travel, 0.0, 1.0))
            self._reading = LeaderReading(joints, grip, time.monotonic_ns())

    def _apply(
        self, driver: trossen_arm.TrossenArmDriver, asked: np.ndarray | None, output: trossen_arm.RobotOutput
    ) -> None:
        """Start ``asked`` from the state in ``output``: a travel to its target, clipped to the joint limits, with the
        gripper where it is, or a free arm."""
        try:
            if asked is None:
                self._free(driver)
                self._travel_ends = -math.inf
            else:
                limits = driver.get_joint_limits()[:_ARM_JOINTS]
                lower = np.array([limit.position_min for limit in limits])
                upper = np.array([limit.position_max for limit in limits])
                target = clip_to_range(asked, lower, upper)
                if not np.array_equal(target, asked):
                    logger.warning(f'The leader at {self._ip} travels to {target}, its limits, not to {asked}')
                read = np.asarray(output.joint.arm.positions, dtype=np.float64)
                distance = float(np.max(np.abs(target - read)))
                seconds = max(MIN_MOVE_TIME_S, quintic_time(distance, TRAVEL_PEAK_SPEED, TRAVEL_PEAK_ACCEL))
                driver.set_all_modes(trossen_arm.Mode.position)
                # The SDK converts a list to its VectorDouble
                driver.set_all_positions(
                    [*target, float(output.joint.gripper.position)],  # pyright: ignore[reportArgumentType]
                    seconds,
                    False,
                )
                self._travel_ends = time.monotonic() + seconds
                logger.info(f'The leader at {self._ip} travels to its follower in {seconds:.1f} s')
            self._applied = asked
        # rules-allow: swallowed-error — the read fails on the same link, and the reconnect frees the arm and asks again
        except trossen_arm.RuntimeError as exc:
            logger.error(f'The leader at {self._ip} did not start its travel: {exc}')
            self._failed_at = time.monotonic()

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
                self._failed_at, self._applied, self._travel_ends = None, None, -math.inf
            return driver.get_robot_output()
        # rules-allow: swallowed-error — the reading ages, and its age shows the loss
        except trossen_arm.RuntimeError as exc:
            self._failed_at = now
            self._complaints.error(f'The leader at {self._ip} is not read: {exc}', key='not read')
            return None
