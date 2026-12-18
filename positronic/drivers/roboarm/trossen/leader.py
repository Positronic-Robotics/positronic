"""Driver for a Trossen WidowX AI leader arm: an arm that a person moves by hand, read as joints and a grip.

The controller holds the weight of the arm in ``external_effort`` mode with zero efforts, so every joint moves freely in
the hand. The arm carries the leader end effector: with the follower end effector, the controller reads the gripper
5.9 mm low and refuses position mode.

The trigger is the gripper joint, which the controller reports in metres. The ``grip`` port carries it as a share of
its travel where 1 is closed, as the follower driver does.

The controller holds the arm only while its session is open, and in ``idle`` mode only at rest. So a run that stops
parks the arm at rest before ``opened`` sets it idle. A link that drops ends the session and the arm falls. The driver
then sends a ``DeviceFault`` on both ports, and the next ``sync_move`` call opens a new session.
"""

import contextlib
import logging
from collections.abc import Callable, Generator, Iterator
from typing import Any, cast

import numpy as np

import pimm
from positronic.drivers import vendor_import
from positronic.drivers.faults import DeviceFault, FaultKind, device_fault
from positronic.drivers.utils import MoveStatus

from .. import command
from ..models import TROSSEN_REST_JOINTS
from .driver import opened
from .pace import Pace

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
# A new session opens on the control loop, so its timeout is what the loop stands still for on a failed attempt.
_RECONNECT_TIMEOUT_S = 1.0
# How long the controller's clock may stand still before the link counts as down. Telemetry arrives at over 200 Hz.
_STALE_AFTER_S = 0.25
_MOVE_TIMEOUT_S = 15.0  # the whole range of a joint at `pace.MOVE_SPEED`, and time to settle after it
# The share of the position tolerance that the controller reports within which a joint counts as arrived
_ARRIVED_SHARE = 0.5


def _configure(driver: Any, ip: str, timeout_s: float) -> None:
    """Open a session with the controller of a leader arm, and clear an error that a previous one left behind."""
    driver.configure(trossen_arm.Model.wxai_v0, trossen_arm.StandardEndEffector.wxai_v0_leader, ip, True, timeout_s)


def _connect(ip: str) -> Any:
    """Open the controller of a leader arm and take ownership of it."""
    driver = trossen_arm.TrossenArmDriver()
    try:
        _configure(driver, ip, _CONNECT_TIMEOUT_S)
    except BaseException:
        # rules-allow: swallowed-error — the failure to configure is the one to report, and a session that
        # never opened has nothing to say about closing
        with contextlib.suppress(Exception):
            driver.cleanup()
        raise
    return driver


class _Arm:
    """The controller handle of one leader arm, the last joints read from it, and the fault it holds."""

    def __init__(
        self,
        driver: Any,
        ip: str,
        joints: pimm.SignalEmitter[np.ndarray],
        grip: pimm.SignalEmitter[float],
        clock: pimm.Clock,
    ):
        self._driver = driver
        self._ip = ip
        self._joints = joints
        self._grip = grip
        self._clock = clock
        self.limiter = pimm.RateLimiter(clock, hz=_HZ)
        limits = driver.get_joint_limits()
        self._lower = np.array([limits[i].position_min for i in range(_ARM_JOINTS)])
        self._upper = np.array([limits[i].position_max for i in range(_ARM_JOINTS)])
        self._grip_closed = float(limits[_GRIPPER_JOINT].position_min)
        self._grip_travel = float(limits[_GRIPPER_JOINT].position_max) - self._grip_closed
        tolerance = min(limits[i].position_tolerance for i in range(_ARM_JOINTS))
        self._arrived_tol = float(tolerance) * _ARRIVED_SHARE
        self.fault: DeviceFault | None = None
        output = driver.get_robot_output()
        self.q = np.asarray(output.joint.arm.positions, dtype=np.float64)
        # The controller clock, in microseconds since the session opened. None until a new session streams.
        self._stamp: int | None = int(output.header.timestamp)
        self._stamp_at = clock.now()

    def _hold(self, message: str, cause: Exception | None = None) -> DeviceFault:
        """Keep a fault until a new session opens, and send it once on both ports in place of a reading."""
        fault = DeviceFault(message, FaultKind.ARM) if cause is None else device_fault(cause, FaultKind.ARM, message)
        logger.error(message)
        self.fault = fault
        # The Message types do not name the SignalError that any message can carry.
        self._joints.emit(cast(np.ndarray, fault))
        self._grip.emit(cast(float, fault))
        return fault

    def read(self) -> None:
        """Send the joints and the grip that the controller streams, or hold a fault when the stream stops."""
        if self.fault is not None:
            return
        now = self._clock.now()
        try:
            output = self._driver.get_robot_output()
        # rules-allow: swallowed-error — the fault goes out on both ports, and a move opens a new session
        except trossen_arm.RuntimeError as exc:
            self._hold(f'The leader at {self._ip} did not answer: {exc}', exc)
            return
        stamp = int(output.header.timestamp)
        if stamp != self._stamp:
            self._stamp, self._stamp_at = stamp, now
        elif now - self._stamp_at > _STALE_AFTER_S:
            self._hold(f'The leader at {self._ip} sent no telemetry for {now - self._stamp_at:.2f} s')
            return
        self.q = np.asarray(output.joint.arm.positions, dtype=np.float64)
        self._joints.emit(self.q)
        travelled = (float(output.joint.gripper.position) - self._grip_closed) / self._grip_travel
        # The reading sits a little outside the joint range at either end, and the port carries 0..1
        self._grip.emit(float(np.clip(1.0 - travelled, 0.0, 1.0)))

    def free(self) -> None:
        """Hold the weight of the arm, and leave each joint free in the hand."""
        self._driver.set_all_modes(trossen_arm.Mode.external_effort)
        self._driver.set_all_external_efforts([0.0] * (_ARM_JOINTS + 1), 0.0, False)

    def reopen(self) -> None:
        """Open a new session in place of the one that dropped, free the arm, and clear the fault."""
        logger.info(f'Opening a new session with the leader at {self._ip}')
        try:
            self._driver.cleanup()
        # rules-allow: swallowed-error — the session being closed is the one that failed, and the
        # replacement still has to be opened
        except trossen_arm.RuntimeError as exc:
            logger.error(f'The old session with the leader at {self._ip} did not close: {exc}')
        _configure(self._driver, self._ip, _RECONNECT_TIMEOUT_S)
        self.free()
        self.fault = None
        self._stamp, self._stamp_at = None, self._clock.now()
        self.read()
        if self.fault is not None:
            raise self.fault

    def travel_to(self, target: np.ndarray, what: str, stopped: Callable[[], bool]) -> Generator[pimm.Command]:
        """Drive the arm joints to ``target`` at the pace of a planned move, then free them again.

        Raise when the link drops, ``stopped`` turns true, or the arm does not arrive in time. The gripper joint
        stays free in the hand.
        """
        logger.info(f'The leader at {self._ip} travels to {what}')
        try:
            self._driver.set_arm_modes(trossen_arm.Mode.position)
            self._driver.set_arm_positions(target.tolist(), Pace.move_time(self.q, target), False)
            deadline = self._clock.now() + _MOVE_TIMEOUT_S
            while True:
                yield self.limiter.wait()
                self.read()
                if self.fault is not None:
                    raise self.fault
                if bool(np.all(np.abs(self.q - target) < self._arrived_tol)):
                    return
                if stopped():
                    raise RuntimeError(f'the run stopped before the leader at {self._ip} reached {what}')
                if self._clock.now() >= deadline:
                    raise TimeoutError(f'the leader at {self._ip} stopped at {np.round(self.q, 3)}, short of {what}')
        except trossen_arm.RuntimeError as exc:
            raise self._hold(f'The leader at {self._ip} did not take the move to {what}: {exc}', exc) from exc
        finally:
            self._release()

    def _release(self) -> None:
        """Free the arm after a move, unless the link is down."""
        if self.fault is not None:
            return
        try:
            self.free()
        # rules-allow: swallowed-error — the fault goes out on both ports, and a move opens a new session
        except trossen_arm.RuntimeError as exc:
            self._hold(f'The leader at {self._ip} did not go free after a move: {exc}', exc)

    def move(
        self, call: pimm.calls.Call[command.JointPosition, MoveStatus], stopped: Callable[[], bool]
    ) -> Generator[pimm.Command]:
        """Answer ``call`` with ARRIVED once the arm reads back at its joints, or BOUNDED at the joint limits that cut
        them. A move on an arm that holds a fault opens a new session first."""
        with pimm.calls.raise_to(call):
            asked = np.asarray(call.request.positions, dtype=np.float64)
            if asked.shape != (_ARM_JOINTS,) or not np.all(np.isfinite(asked)):
                raise ValueError(f'a leader takes {_ARM_JOINTS} finite joint positions, not {asked}')
            if self.fault is not None:
                self.reopen()
            target = np.clip(asked, self._lower, self._upper)
            if not np.array_equal(target, asked):
                logger.warning(
                    f'The leader at {self._ip} was asked for {asked}, outside its limits; it goes to {target}'
                )
            yield from self.travel_to(target, 'the pose it was asked for', stopped)
            call.set_result(MoveStatus.ARRIVED if np.array_equal(target, asked) else MoveStatus.BOUNDED)

    def park(self) -> Generator[pimm.Command]:
        """Travel to rest, where the arm stays up in ``idle`` mode. An arm that holds a fault has fallen already."""
        if self.fault is not None:
            logger.error(f'The leader at {self._ip} is out of reach, so it does not park')
            return
        try:
            yield from self.travel_to(TROSSEN_REST_JOINTS, 'rest', lambda: False)
        # rules-allow: swallowed-error — the run ends either way, and `opened` still sets the arm idle
        except (DeviceFault, TimeoutError) as exc:
            logger.error(f'The leader at {self._ip} did not park at rest: {exc}')


class Leader(pimm.ControlSystem):
    """One Trossen WidowX AI leader arm. It sends the arm joints and the grip of the trigger at 100 Hz.

    A ``sync_move`` call drives the arm joints to a pose at the pace of a planned move, and then frees them again.
    """

    def __init__(self, ip: str, *, connect: Callable[[str], Any] = _connect) -> None:
        """
        :param ip: Address of the arm controller.
        :param connect: ``ip -> TrossenArmDriver`` factory; a test injects a fake.
        """
        self._ip = ip
        self._connect = connect
        self.joints = pimm.ControlSystemEmitter[np.ndarray](self)
        self.grip = pimm.ControlSystemEmitter[float](self)
        self.sync_move = pimm.calls.ControlSystemHandler[command.JointPosition, MoveStatus](self)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Command]:
        with opened(self._connect, self._ip) as driver:
            arm = _Arm(driver, self._ip, self.joints, self.grip, clock)
            arm.free()
            logger.info(f'The leader at {self._ip} is free in the hand')
            while not should_stop.value:
                arm.read()
                for call in self.sync_move.incoming():
                    yield from arm.move(call, lambda: should_stop.value)
                yield arm.limiter.wait()
            for call in self.sync_move.incoming():
                call.set_exception(RuntimeError(f'the leader at {self._ip} stopped before the move'))
            yield from arm.park()
