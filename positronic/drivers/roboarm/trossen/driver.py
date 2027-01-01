"""Driver for the Trossen WidowX AI arm — one Ethernet link carrying six joints plus the gripper.

The controller firmware runs the servo loop, and this driver solves FK/IK itself with ``TrossenKinematics`` on the
vendored MJCF at ``GRIPPER_SITE``. So every command reaches the arm as joints, which is what lets the driver hold each
one to its own velocity limit before it goes out: past that limit the controller faults and drops the arm.

The firmware solves Cartesian goals too, but each one on its own, knowing nothing of the last. Near a
workspace boundary — the arm at rest sits on the lower limit of two joints — successive solutions come from
different branches and the arm tears itself between them. Solving here, warm-started from where the arm
stands, is what keeps the joints continuous.

The gripper is the 7th joint, a prismatic finger drive the controller reports in meters. positronic
speaks a normalized grip where 1 is closed, so grip converts against the travel the arm reports for that
joint instead of a constant. An open stops short of the upper limit of that joint, where ``Pace`` brakes it.

A link that drops takes the controller's TCP session with it, and the vendor driver does not open a new
one. Telemetry and commands travel separately — the controller streams the first over UDP and takes the
second over TCP — so the arm can be heard from while nothing reaches it. The driver opens a new session
itself once either half stops working, and resumes from wherever it finds the arm.
"""

import contextlib
import logging
from collections.abc import Callable, Generator, Iterator, Sequence
from enum import Enum, auto
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np

import pimm
from pimm.logging import LogEvery
from positronic import geom
from positronic.drivers import vendor_import
from positronic.drivers.faults import DeviceFault
from positronic.drivers.gripper.force_cap import capped_finger_step, checked_gripper_force_cap
from positronic.drivers.utils import (
    CommandReceipt,
    DriverRun,
    Moves,
    MoveStatus,
    RecoveryAsReady,
    RecoveryOutcome,
    grip_setpoint,
)
from positronic.teleop.leader import DEFAULT_REST_CHECK
from positronic.utils import check_finite_positive

from .. import MotorTemperatures, RobotStatus, Setpoint, command
from .. import keys as roboarm_keys
from ..arm_state import SixJointState
from ..guard import (
    Guard,
    JointSpring,
    SetpointRest,
    WorkspaceBox,
    clip_to_range,
    gripper_report,
    refuse_box_while_moving,
    refuse_box_without_guard,
)
from ..heat import Hold, Overheat, Stop, StopRule, StopWords, hold_off, open_between_holds
from ..idle_park import IdlePark, IdleTimer, ParkingArm, ParkTick, serve_then_park
from ..models import TROSSEN_JOINT_NAMES, TROSSEN_REST_JOINTS, bundled_trossen_model
from ..motion import travel_has_arrived
from ..pose_follow import DEFAULT_FOLLOW, FollowTuning, PoseFollow
from .guard import TrossenGuard
from .heat import DEFAULT_HEAT_LIMITS, HeatLimits
from .kinematics import TrossenKinematics
from .pace import DEFAULT_PACE_LIMITS, Pace, PaceLimits

if TYPE_CHECKING:
    import shared_kinematics as sk

# trossen_arm lives in the `trossen` extra, which the type-check environment does not install.
with vendor_import(
    'trossen_arm', 'Trossen arm support', hint='Re-run with the trossen extra:\n  uv run --locked --extra trossen ...\n'
):
    import trossen_arm  # pyright: ignore[reportMissingImports]

logger = logging.getLogger(__name__)

_ARM_JOINTS = 6
_GRIPPER_JOINT = 6
_HZ = 100
# Goal time for a streamed setpoint: one tick, so the firmware interpolates linearly across the gap to the
# next one. At or below 0.001 s it applies the goal as a step instead, and asks the servo for whatever
# acceleration closes the distance at once.
_STREAM_GOAL_TIME_S = 1.0 / _HZ
# The share of the following error the controller allows within which the arm counts as arrived. It holds
# itself up with that error, so a tolerance tighter than the droop is one no move ever meets.
_ARRIVED_SHARE = 0.5
# How long the controller's clock may stand still before the link counts as down. Telemetry arrives at
# over 200 Hz, so this is many missed frames, not a scheduling hiccup.
_STALE_AFTER_S = 0.25
_CONNECT_TIMEOUT_S = 20.0
# A reconnect runs on the control loop, so its timeout is what the loop stands still for on a failed attempt.
_RECONNECT_TIMEOUT_S = 1.0
_RECONNECT_AFTER_S = 0.5  # how long the link stays down before a new session is worth opening
_RECONNECT_EVERY_S = 2.0  # and how often another is tried while it stays down
# How often a failure that stands is worth saying again. A tick rate of complaints buries every other line.
_COMPLAIN_EVERY_S = 5.0
# A fault the controller latches is not cleared by opening another session, so the attempts back off rather
# than stall the loop every couple of seconds for as long as the arm stays down.
_RECONNECT_MAX_S = 30.0
# How far a streamed Cartesian target may move in one tick. At the tick rate this allows 1.5 m/s, which is
# faster than a hand moves, so it does not shape teleoperation.
_MAX_STEP_M = 0.015
_MAX_STEP_RAD = 0.08
# How far that target may sit from where the arm reads. The arm holds itself up with a following error, so
# it stands off from every pose it is asked for; this is what keeps the standoff from becoming a leash the
# target drags. Wide enough for the droop, and narrow enough that a target cannot run away from an arm.
_MAX_STANDOFF_M = 0.08
_MAX_STANDOFF_RAD = 0.4


def _configure(driver: Any, ip: str, timeout_s: float) -> None:
    """Open a session with the controller, clearing an error a previous one left behind."""
    end_effector = trossen_arm.StandardEndEffector.wxai_v0_follower
    driver.configure(trossen_arm.Model.wxai_v0, end_effector, ip, True, timeout_s)


def _connect(ip: str) -> Any:
    """Open the arm controller and take ownership of it.

    A configuration that fails leaves a driver holding whatever it opened, and nobody else has the handle
    yet, so it goes back here.
    """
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


class _Ease(Enum):
    """What the press limit does in a tick with the setpoint of a move that the controller planned."""

    KEEPS = auto()
    RAISES = auto()


class _Requests(NamedTuple):
    """The requests of one tick: a grip for the fingers, and a call or a setpoint for the arm with its receipt."""

    grip: float | None
    asked: pimm.calls.Call[command.CommandType, MoveStatus] | command.CommandType | None
    receipt: CommandReceipt | None


class _Arm(DriverRun[command.CommandType]):
    """The arm the driver drives: the controller handle, the reading it takes each tick, and the setpoint
    it holds the arm at.

    The controller reports position but not whether it is tracking a goal, so arrival is judged from the
    reading. A setpoint is written only when something has asked for a new one: a goal time re-sent every
    tick restarts the trajectory it plans, and the arm would never arrive.
    """

    def __init__(
        self,
        driver: Any,
        ip: str,
        sync_move: pimm.calls.ControlSystemHandler[command.CommandType, MoveStatus],
        async_move: pimm.SignalReceiver[command.CommandType],
        fingers: Moves[float],
        out: pimm.SignalEmitter[SixJointState],
        grip_out: pimm.SignalEmitter[float],
        setpoint_out: pimm.SignalEmitter[Setpoint],
        should_stop: pimm.SignalReceiver,
        clock: pimm.Clock,
        base_pose: geom.Transform3D,
        stops: StopRule,
        pace: PaceLimits,
        gripper_force_cap_n: pimm.SignalReceiver[float | None],
        rest_tolerance_rad: float,
        guard: TrossenGuard | None = None,
        follow: FollowTuning = DEFAULT_FOLLOW,
    ):
        super().__init__(sync_move, async_move, should_stop, clock, hz=_HZ)
        self._gripper_force_cap_input = gripper_force_cap_n
        self._follow_tuning = follow
        self._follow: PoseFollow | None = None  # None while no stream of Cartesian targets runs
        self._stops = stops
        self.fingers = fingers
        self._guard = guard
        self.driver = driver
        self.ip = ip
        self.out = out
        self.grip_out = grip_out
        self.setpoint_out = setpoint_out
        self._base_pose = base_pose
        self._sent: Setpoint | None = None  # None until the controller takes the first setpoint
        self.state = SixJointState()
        limits = driver.get_joint_limits()
        self._q_lower = np.array([limits[i].position_min for i in range(_ARM_JOINTS)])
        self._q_upper = np.array([limits[i].position_max for i in range(_ARM_JOINTS)])
        # The controller faults on a reading outside the range of a joint padded by its position tolerance
        self._fault_lower = np.array([limit.position_min - limit.position_tolerance for limit in limits])
        self._fault_upper = np.array([limit.position_max + limit.position_tolerance for limit in limits])
        self._pace = Pace(
            np.array([limits[i].velocity_max for i in range(_ARM_JOINTS)]),
            self._q_lower,
            self._q_upper,
            float(limits[_GRIPPER_JOINT].velocity_max),
            float(limits[_GRIPPER_JOINT].position_max),
            _HZ,
            pace,
        )
        # The finger travel that grip is normalized against
        self._grip_closed = float(limits[_GRIPPER_JOINT].position_min)
        self._grip_travel = self._pace.grip_open - self._grip_closed
        self._closing_sign = float(np.sign(self._grip_closed - self._pace.grip_open))
        self.gripper_force_cap_n: float | None = None  # the cap in force, in N, from the first take of requests
        tolerance = np.array([limits[i].position_tolerance for i in range(_ARM_JOINTS)])
        self._arrived_tol = float(np.min(tolerance) * _ARRIVED_SHARE)
        self._rest_tol = rest_tolerance_rad
        # What a delta still owes: a delta is consumed once, and its travel takes more than the one step a
        # streamed pose is paced to
        self._travel_to: geom.Transform3D | None = None
        # Whether the arm is in position mode. `set_all_positions` needs it, and the controller refuses a
        # goal without it -- which reads as a dead command channel and sends the run through recovery.
        self.controlled = False
        # On a travel that the driver makes on its own, home or to rest
        self.travelling = False
        self.at_home = False  # the last travel to the pose a run opens at arrived there
        self.idle = IdleTimer(None)  # counts from the end of each travel home
        self._output = driver.get_robot_output()
        self._kin = TrossenKinematics()
        self._target = np.asarray(self._output.joint.arm.positions, dtype=np.float64)
        self._wanted = self._target.copy()
        self._pace.hold_stream(self._target, clock.now())
        self._rest = SetpointRest()
        self._rest.sent(self._target, clock.now())
        self._goal_time = _STREAM_GOAL_TIME_S
        self._easing = False  # whether the setpoint is one that `_ease_the_press` raised
        self._anchor: geom.Transform3D | None = None  # the pose last asked for, which the next steps on from
        self._finger_target = float(self._output.joint.gripper.position)  # the finger joint position sent, in m
        self._grip_wanted = self._grip_at(self._finger_target)
        self._arm_unsent, self._grip_unsent = False, False
        # The receipt of the command that asked for the arm setpoint, until the controller takes it
        self._receipt: CommandReceipt | None = None
        # The two halves of the link, which fail apart. Neither is `Moves.errored`, which says the arm is
        # not where the driver put it: a link that drops says nothing about the move.
        self._stream_stale = False  # the controller's clock stands still, so its telemetry stopped arriving
        self._command_dead = False  # a write was refused, and only a new session takes another
        self._down_since: float | None = None
        self._reconnect_at = -_RECONNECT_EVERY_S
        self._reconnect_every = _RECONNECT_EVERY_S
        self._stamp = int(self._output.header.timestamp)
        self._stamp_at = clock.now()
        self.overspeed = False
        self.readings_withheld = False  # after a fault on the state, which stays there until the arm opens again
        self._complaints = LogEvery(logger, clock, _COMPLAIN_EVERY_S)

    @property
    def link_down(self) -> bool:
        """Whether the arm is out of reach, either way round."""
        return self._stream_stale or self._command_dead

    def _note_link(self, now: float) -> None:
        """Keep when the link went down, which is what a reconnect waits on."""
        if not self.link_down:
            self._down_since = None
        elif self._down_since is None:
            self._down_since = now

    def _grip_at(self, metres: float) -> float:
        """How closed the fingers are at the finger joint position ``metres``.

        A reading sits a little outside the travel at either end, so it saturates to the 0..1 the ``grip`` port
        carries.
        """
        travelled = (float(metres) - self._grip_closed) / self._grip_travel
        return float(np.clip(1.0 - travelled, 0.0, 1.0))

    @property
    def _gripper(self) -> 'sk.GripperReport':
        """What the arm reported of its fingers last, for the checks of the guard."""
        return gripper_report(self._grip_at(self._output.joint.gripper.position), self._grip_wanted, self._stamp_at)

    @property
    def _opening(self) -> 'sk.Opening':
        """The openings of the gripper move in flight."""
        return self._gripper.to_commanded(self.clock.now())

    def limit_violation(self) -> str:
        """What reads outside the range the controller faults outside of, if anything.

        The controller pads the range it reports for a joint by the position tolerance it reports. A reading within
        the padding, as of fingers closed a shade below zero, takes position mode.
        """
        readings = [*self._output.joint.arm.positions, self._output.joint.gripper.position]
        for i, (value, lower, upper) in enumerate(zip(readings, self._fault_lower, self._fault_upper, strict=True)):
            if not lower < value < upper:
                return f'joint {i} reads {value:.4f}, outside [{lower:.4f}, {upper:.4f}]'
        return ''

    def _held(self, q: np.ndarray) -> None:
        """Set the arm to ``q`` outside the stream, so the next streamed step starts there from rest."""
        self._target = self._wanted = q
        self._easing = False
        self._pace.hold_stream(q, self.clock.now())

    def _joint_stiffness(self) -> np.ndarray | None:
        """The torque with which the controller holds each arm joint in position mode per error of the joint, in Nm/rad.
        None where a loop has an integral gain: its torque then grows for as long as the error lasts."""
        loops = [motor[trossen_arm.Mode.position] for motor in self.driver.get_motor_parameters()[:_ARM_JOINTS]]
        if any(loop.position.ki or loop.velocity.ki for loop in loops):
            return None
        # The position loop asks the velocity loop for a speed, whose output is in motor units
        gains = np.array([loop.position.kp * loop.velocity.kp for loop in loops])
        return gains / np.asarray(self.driver.get_effort_corrections()[:_ARM_JOINTS], dtype=np.float64)

    def take_control(self) -> None:
        """Put the arm in position mode holding where it reads, and say so through ``controlled``.

        The mode change comes first and the setpoint immediately after, so the servo has a goal from the
        tick it starts servoing. Reading first is what makes a session opened mid-run resume without a jump:
        the arm is wherever it ended up, not where the last session was driving it.
        """
        self.read()
        if self.link_down:
            return
        if self.overspeed:
            # Position mode on a joint already past its limit is what faults the controller and drops the
            # arm. `controlled` stays false, so nothing is written and `run` asks again once it has slowed.
            self._complaints.error(f'The arm at {self.ip} runs too fast to take control of; waiting for it to slow')
            return
        if outside := self.limit_violation():
            self._complaints.error(f'The controller of the arm at {self.ip} faults on its joint limits: {outside}')
        self._held(self.q)
        self._goal_time = _STREAM_GOAL_TIME_S
        # The fingers start where they read, and `advance` paces them to the grip that the reading saturates to
        self._finger_target = float(self._output.joint.gripper.position)
        self._grip_wanted = self._grip_at(self._finger_target)
        try:
            self.driver.set_all_modes(trossen_arm.Mode.position)
            if self._guard is not None:
                self._guard.set_joint_stiffness(self._joint_stiffness())
        # rules-allow: swallowed-error — a link that refuses the mode change reads ERROR, and a new session
        # takes control again
        except trossen_arm.RuntimeError as exc:
            self._complaints.error(f'The arm at {self.ip} did not take position mode: {exc}')
            self._command_dead = True
            self._note_link(self.clock.now())
            return
        self.controlled = True
        self._anchor = self._follow = None  # wherever the arm is now is what a Cartesian target steps on from
        self._travel_to = None  # and nothing is owed the rest of a travel across a new session
        self._arm_unsent, self._grip_unsent = True, True
        self.write()

    def __enter__(self) -> '_Arm':
        self.take_control()
        return self

    def __exit__(self, exc_type, exc: BaseException | None, tb) -> None:
        """Answer whatever was waiting on a move; ``_opened`` takes the arm back to idle."""
        self.moves.abandon(exc)
        self.fingers.abandon(exc)

    def read(self) -> None:
        """Take the whole arm off the link, once a tick.

        The controller streams its telemetry and the read hands back the last of it, so a link that drops
        does not raise — it repeats itself. The controller's own clock is what says the stream stopped.
        """
        now = self.clock.now()
        try:
            self._output = self.driver.get_robot_output()
        # rules-allow: swallowed-error — a link that drops reads ERROR; the run outlives it, and a new
        # session clears it
        except trossen_arm.RuntimeError as exc:
            self._complaints.error(f'The arm at {self.ip} did not answer: {exc}')
            self._stream_stale = True
            self._note_link(now)
            return
        stamp = int(self._output.header.timestamp)
        if stamp != self._stamp:
            self._stamp, self._stamp_at = stamp, now
        self._stream_stale = now - self._stamp_at > _STALE_AFTER_S
        self._note_link(now)
        dq = np.abs(np.asarray(self._output.joint.arm.velocities, dtype=np.float64))
        tripped = self._pace.tripped(dq)
        was_overspeed, self.overspeed = self.overspeed, bool(tripped)
        if self.overspeed and not was_overspeed:
            fastest = tripped[0]
            self._complaints.error(
                f'Joint {fastest} of the arm at {self.ip} runs at {dq[fastest]:.2f} rad/s; standing down'
            )

    @property
    def q(self) -> np.ndarray:
        return np.asarray(self._output.joint.arm.positions, dtype=np.float64)

    @property
    def ee_pose(self) -> geom.Transform3D:
        """Where the joints put ``GRIPPER_SITE``, in the arm base frame, solved on the model that IK solves on."""
        return self._kin.fk(self.q)

    def settle(self) -> None:
        """Judge a move and a grip in flight against what the controller reports."""
        now = self.clock.now()
        if self.fingers.active:
            grip = self._grip_at(self._output.joint.gripper.position)
            if self.fingers.settle(grip, now) is MoveStatus.GAVE_UP:
                self._grip_wanted, self._grip_unsent = grip, True  # as `grip_setpoint` hands a grip that gave up
        if not self.moves.active:
            return
        if self.moves.settle(self.q, now) is MoveStatus.GAVE_UP:
            # Holding the target the arm stopped short of would resume the move once whatever blocked it
            # goes away, long after its asker was told it failed.
            self._held(self.q)
            self._goal_time, self._arm_unsent, self._travel_to = _STREAM_GOAL_TIME_S, True, None

    def _within_limits(self, joints: np.ndarray) -> np.ndarray:
        return clip_to_range(joints, self._q_lower, self._q_upper)

    def rest_s(self) -> float:
        """How long the setpoint sent rests; below 0 while a planned move runs to it."""
        return self._rest.seconds(self.clock.now())

    def _ease_the_press(self, spring: JointSpring | None) -> _Ease:
        """After the time of a planned move, let a stream take the setpoint off each side that a pad presses with more
        than the press cap, and again each time that the setpoint arrives and a pad still does. The next Cartesian step
        still measures from the planned pose."""
        arrived = np.allclose(self._target, self._wanted, rtol=0.0, atol=SetpointRest.REST_RAD)
        if self._guard is None or spring is None or self._arm_unsent or self.rest_s() < 0.0 or not arrived:
            return _Ease.KEEPS
        eased = self._guard.ease(self._target, self.q, spring, self._gripper.measured(self.clock.now()))
        if eased is None:
            return _Ease.KEEPS
        if not self._easing:
            self._anchor = self._kin.fk(self._target)
            self._held(self._target)
        self._wanted, self._goal_time, self._easing = self._within_limits(eased), _STREAM_GOAL_TIME_S, True
        return _Ease.RAISES

    def advance(self) -> None:
        """Move the setpoint one tick's travel towards what was last asked for, fingers included. At the gripper force
        cap, the finger setpoint stops where it is in a close; an open moves it.

        A move the firmware is planning owns the setpoint until it arrives: it is making its own trajectory
        there, and a setpoint moved under it would be a new move every tick. Once its time is over, the setpoint
        rises where a pad presses with more than the press cap.
        """
        step = self._pace.finger_step(self._finger_target, self._grip_metres(self._grip_wanted))
        effort = float(self._output.joint.gripper.effort)
        finger = capped_finger_step(self._finger_target, step, self._closing_sign, effort, self.gripper_force_cap_n)
        if finger != self._finger_target:
            self._finger_target, self._grip_unsent = finger, True
        weight = np.asarray(self._output.joint.arm.compensation_efforts, dtype=np.float64)
        spring = None if self._guard is None else self._guard.spring(weight)
        planned = self._goal_time != _STREAM_GOAL_TIME_S
        eased = self._ease_the_press(spring) if planned or self._easing else _Ease.KEEPS
        if planned and eased is _Ease.KEEPS:
            return
        top = self._follow_tuning.turn_speed_rad_s if self._follow is not None and self._follow.turning else None
        now = self.clock.now()
        opening, measured = self._gripper.to_commanded(now), self._gripper.measured(now)
        target = self._pace.stream_step(
            self.q, self._wanted, self._guard, now, top, opening, spring=spring, measured=measured
        )
        if not np.array_equal(target, self._target):
            self._target, self._arm_unsent = target, True

    @property
    def asked_pose(self) -> geom.Transform3D:
        """The pose the arm was last asked to hold, pulled back to within the standoff of the pose it reads.

        Not the pose it reads: it stands off from what it is given. A step measured from the reading and
        solved from the joints last asked for spans that standoff, and asks for a jump a step never needs.
        The standoff is bounded, so a target cannot run away from an arm that is held up.
        """
        asked = self._anchor if self._anchor is not None else self._kin.fk(self._target)
        return self._towards(self.ee_pose, asked, _MAX_STANDOFF_M, _MAX_STANDOFF_RAD)

    @staticmethod
    def _apart(frm: geom.Transform3D, to: geom.Transform3D) -> tuple[float, float]:
        """How far ``to`` stands from ``frm``: metres, and radians the short way round."""
        return float(np.linalg.norm(to.translation - frm.translation)), (frm.rotation.inv * to.rotation).angle

    @staticmethod
    def _towards(frm: geom.Transform3D, to: geom.Transform3D, max_m: float, max_rad: float) -> geom.Transform3D:
        """``to``, brought within ``max_m`` and ``max_rad`` of ``frm``."""
        step, turn = to.translation - frm.translation, (frm.rotation.inv * to.rotation).as_rotvec
        distance, angle = _Arm._apart(frm, to)
        if distance > max_m:
            step = step * (max_m / distance)
        if angle > max_rad:
            turn = turn * (max_rad / angle)
        return geom.Transform3D(frm.translation + step, frm.rotation * geom.Rotation.from_rotvec(turn))

    def _stepped(self, target: geom.Transform3D) -> geom.Transform3D:
        """``target``, one tick's travel on from the pose the arm was last asked for.

        Stepping on from the last pose asked for, rather than from the pose the arm reads, is what keeps
        this from being a loop. The arm stands off from every pose it is given, by the following error it
        holds itself up with, and that standoff grows as the arm reaches further out — so a target measured
        from the reading walks itself outwards, further every tick.

        The step goes on from ``asked_pose``, inside the standoff. While the target is out of reach of the
        posture of the arm, or the arm turns to another posture, it goes on from the last pose asked for: the
        follow holds the arm at the edge of reach, and a search of the postures needs the target itself.
        """
        follow = self._follow
        beyond = follow is not None and (follow.out_of_reach or follow.turning)
        start = self._anchor if beyond and self._anchor is not None else self.asked_pose
        return self._towards(start, target, _MAX_STEP_M, _MAX_STEP_RAD)

    # A folded turn to another posture folds joints 1 to 5 as at rest, which keeps every body of the arm within
    # 0.25 m of the axis of joint 0
    _TUCK = TROSSEN_REST_JOINTS[1:]

    # TODO(#685): take which kinematics to use as a constructor argument. The controller solves Cartesian
    # goals itself, through `set_cartesian_positions`, and a station may want that path.
    def _ik(self, pose: geom.Transform3D, *, streamed: bool) -> np.ndarray:
        """The joints that reach ``pose``.

        A streamed pose is paced to a step at a time and followed in the shape the arm holds, as near as that
        shape reaches. One somebody waits on is solved as it stands, may change shape to get there, and raises
        where no shape reaches it.
        """
        if not streamed:
            solution = self._kin.ik(pose, self.q, self._q_lower, self._q_upper)
            if solution is None:
                raise ValueError(f'{pose} is out of reach')
            return solution
        self._anchor = self._stepped(pose)
        if self._follow is None:
            self._follow = PoseFollow(
                self._kin,
                self._q_lower,
                self._q_upper,
                self._follow_tuning,
                self.clock,
                self._TUCK,
                lambda q: self._guard is not None and self._guard.blocks(q, self._opening),
                lambda warning: self._complaints.warning(warning, key='target out of reach'),
            )
        # Followed from the joints last asked for, not from the ones read back: the arm stands off from what
        # it is given, and a follow from the reading would have to cover that standoff too.
        return self._follow.step(self._anchor, self._target, True)

    def _target_of(self, cmd: command.CommandType, *, streamed: bool = True) -> np.ndarray:
        """The joints ``cmd`` asks the arm to hold, clipped to the range the controller reports."""
        # TODO: accept the modes the arm can run instead of leaving them to what a command omits. Its joints
        # are position-servoed, so `PositionControl` names the law already running.
        command.require_native_mode(cmd, 'Trossen')
        # A streamed delta adds to the last command, not to the joints read back: the arm settles below
        # its command under gravity, so a delta added to the reading lowers the command by the sag each
        # tick and walks the arm down while the operator holds still (the exception `JointDelta` states).
        target = command.joint_target(
            cmd,
            len(TROSSEN_JOINT_NAMES),
            start_q=lambda: self._target if streamed else self.q,
            start_pose=lambda: self.asked_pose if streamed else self.ee_pose,
            ik=lambda pose: self._ik(pose, streamed=streamed),
        )
        if isinstance(cmd, command.JointPosition | command.JointDelta):
            # A joint-space target moves the arm off whatever pose a Cartesian stream last asked for, so
            # the anchor the next Cartesian step measures from is where those joints put the end effector.
            self._anchor = self._follow = None
        clipped = clip_to_range(target, self._q_lower, self._q_upper)
        # The nearest joints the arm can hold are still worth moving to -- a leader pushed past the
        # follower's range should carry it as far as the range goes -- but the operator hears about it.
        if (outside := np.flatnonzero(clipped != target)).size:
            i = int(outside[0])
            self._complaints.warning(
                f'Joint {i} of the arm at {self.ip} was asked for {target[i]:.4f}, outside '
                f'[{self._q_lower[i]:.4f}, {self._q_upper[i]:.4f}]; it holds at {clipped[i]:.4f}',
                key='target clipped',
            )
        return clipped

    def _clipped(self, target: np.ndarray) -> np.ndarray:
        """``target`` of a planned move, cut where the guard stops the straight move to it from the setpoint, at every
        gripper opening: the controller plans that move whole, and a gripper command can come on the way."""
        return target if self._guard is None else self._guard.clip_plan(self._target, target)

    def _commit_plan(self, target: np.ndarray) -> np.ndarray:
        """``_clipped`` for the target of a planned move that the arm takes: the report of the guard keeps it, and
        counts its command once at each side that cuts it."""
        return target if self._guard is None else self._guard.commit_plan(self._target, target)

    def _guarded(self, target: np.ndarray, *, new_command: bool = True) -> np.ndarray:
        """The target of a stream that the arm takes, cut where the guard stops the straight move to it from the
        setpoint, at the openings of the gripper move in flight: ``advance`` checks each step of the stream again. The
        report of the guard keeps it, and counts its command once at each side that cuts it. ``new_command`` is False
        for a later target of the same command."""
        if self._guard is None:
            return target
        return self._guard.commit(self._target, target, new_command=new_command, opening=self._opening)

    def track(self, cmd: command.CommandType, receipt: CommandReceipt | None) -> None:
        """Hold the arm at the setpoint ``cmd`` asks for, with nobody waiting on the arrival.

        Held to what a joint may travel in a tick. Teleoperation is paced by the hand it follows, so this
        only bounds what one wild target can ask the arm for.
        """
        cmd = command.in_base_frame(cmd, self._base_pose)
        # Composed before `_target_of`, which steps the anchor a delta is measured from, and kept only
        # once that has taken the command: one it refuses asks the arm for no travel.
        goal = cmd.apply(self.asked_pose) if isinstance(cmd, command.CartesianDelta) else None
        self._wanted = self._guarded(self._target_of(cmd))
        self._travel_to = goal
        self._goal_time, self._easing = _STREAM_GOAL_TIME_S, False
        self._receipt = receipt

    def walk(self) -> None:
        """Take one more step of the travel a delta asked for, where one is still owed.

        A streamed pose is paced to a step a tick and a delta is consumed once, so a delta longer than that
        step would arrive as that step and lose the rest. A pose asks for no travel: the next one supersedes
        it, and an arm whose stream stops holds where it stands.
        """
        if self._travel_to is None or self._goal_time != _STREAM_GOAL_TIME_S:
            return
        distance, angle = self._apart(self.asked_pose, self._travel_to)
        goal, last = self._travel_to, distance <= _MAX_STEP_M and angle <= _MAX_STEP_RAD
        if last:
            self._travel_to = None
        try:
            self._wanted = self._guarded(self._target_of(command.CartesianPosition(goal)), new_command=False)
        # rules-allow: swallowed-error — a travel the arm cannot finish ends here, and the run outlives it
        except ValueError as exc:
            self._travel_to = None
            self._complaints.error(f'The arm at {self.ip} stopped short of {goal}: {exc}', key='travel refused')

    def follow_on(self) -> None:
        """Follow the pose that a Cartesian stream last asked for one more tick, where a stream runs and no command
        came."""
        if self._follow is None or self._anchor is None or self._goal_time != _STREAM_GOAL_TIME_S:
            return
        asked = self._within_limits(self._follow.step(self._anchor, self._target, False))
        self._wanted = self._guarded(asked, new_command=False)

    def taking_control(
        self, until: float | None = None, while_faulted: Callable[[], None] = lambda: None
    ) -> Iterator[pimm.Command]:
        """Yield until the link is up, the arm is in position mode and no joint runs too fast; call ``while_faulted``
        on each tick until then.

        It gives up when the run stops, or at the clock time ``until`` when one is given: on the way out the
        stop is set already.

        An arm still running too fast to take is left alone: a goal sent before the mode change is refused,
        and the refusal reads as a dead command channel and sends the run through link recovery. An arm
        already taken that runs too fast is held where it reads.
        """

        def go_on() -> bool:
            return not self.should_stop.value if until is None else self.clock.now() < until

        while (self.link_down or not self.controlled or self.overspeed) and go_on():
            while_faulted()
            self.publish()
            yield self.limiter.wait()
            self.read()
            if self.link_down:
                self.recover()
            elif not self.controlled:
                self.take_control()
            elif self.overspeed:
                self.stand_down()

    def going_home(
        self, joints: np.ndarray, *, once: bool = False, while_faulted: Callable[[], None] = lambda: None
    ) -> Iterator[pimm.Command]:
        """Take control and travel to ``joints``, and again if the link drops or a joint runs too fast on the way.

        ``once`` makes one travel from an arm that takes moves. ``while_faulted`` runs on each tick that waits for
        control."""
        self.travelling = True
        try:
            while not self.should_stop.value:
                if not once:
                    yield from self.taking_control(while_faulted=while_faulted)
                self.at_home = (yield from self.travel_to(joints, 'the pose it opens at')) is MoveStatus.ARRIVED
                if self.at_home:
                    self.moves.errored = False  # a move that stopped short no longer stands
                if once or not (self.link_down or self.overspeed):
                    return
        finally:
            self.travelling = False
            self.idle.commanded(self.clock.now())

    def parking(self) -> Generator[pimm.Command, None, MoveStatus]:
        """Travel to rest on the way out, and again after a link that drops or a joint that runs too fast. Answer how
        the last travel ended.

        The controller holds the arm only at rest, and the run sets it idle next, so an arm left anywhere else
        falls. A travel that times out because the arm is blocked, or that the guard cuts, is not tried again.
        """
        deadline = self.clock.now() + 2 * self._pace.move_timeout_s  # two whole travels, so a retry has time to finish
        while True:
            status = MoveStatus.GAVE_UP  # no travel while the link is down or a joint runs too fast
            if not (self.link_down or self.overspeed):
                status = yield from self.travel_to(TROSSEN_REST_JOINTS, 'rest', at_teardown=True)
            if not (self.link_down or self.overspeed) or self.clock.now() >= deadline:
                return status
            yield from self.taking_control(until=deadline)

    def take_requests(self) -> _Requests:
        """Take this tick's gripper force cap and requests for the fingers and the arm, and put the grip on the finger
        setpoint."""
        self.gripper_force_cap_n = checked_gripper_force_cap(self._gripper_force_cap_input.value)
        # `advance` walks the finger setpoint to the grip, by what the finger drive may travel in a tick
        reading = self._grip_at(self._output.joint.gripper.position)
        if (grip := grip_setpoint(self.fingers, reading, self.clock.now())) is not None:
            self._grip_wanted, self._grip_unsent = grip, True
        self.settle()
        asked = self.moves.next_request()
        return _Requests(grip, asked, self.moves.take())

    def _aim(self, joints: np.ndarray, what: str) -> tuple[np.ndarray, MoveStatus, float]:
        """Hold the arm at ``joints``, within the joint limits and the guard, for the controller to plan the move there.
        Answer the target, the status of an arrival there, and the clock time the travel times out at."""
        wanted = self._within_limits(joints)
        target = self._commit_plan(wanted)
        self._held(target)
        self._anchor = self._travel_to = self._follow = None
        self._goal_time = self._pace.move_time(self.q, target)
        self._arm_unsent = True
        logger.info(f'The arm at {self.ip} travels to {what}, in {self._goal_time:.1f} s')
        arrived = MoveStatus.ARRIVED if np.array_equal(target, joints) else MoveStatus.BOUNDED
        return target, arrived, self.clock.now() + self._pace.move_timeout_s

    def _short_of(self, what: str) -> MoveStatus:
        """Hold the arm where a travel to ``what`` timed out, and answer GAVE_UP."""
        self.hold()  # a goal left there moves the arm once nothing blocks it
        logger.error(f'The arm at {self.ip} stopped at {np.round(self.q, 3)}, short of {what}')
        return MoveStatus.GAVE_UP

    def idle_parking(self) -> Generator[pimm.Command, None, MoveStatus]:
        """Travel to rest, one step on each tick that the arm takes moves. Answer ARRIVED at rest, BOUNDED where the
        guard cuts the travel, and GAVE_UP at the move timeout, where the arm holds. A new session or a joint that runs
        too fast holds the arm where it reads, and the travel aims again from there."""
        self.travelling, self.at_home = True, False
        try:
            target, arrived, deadline = self._aim(TROSSEN_REST_JOINTS, 'rest')
            while True:
                self.write()
                yield self.limiter.wait()
                if not np.array_equal(self._target, target):
                    target, arrived, deadline = self._aim(TROSSEN_REST_JOINTS, 'rest')
                elif bool(np.all(np.abs(self.q - target) < self._arrived_tol)):
                    return arrived
                elif self.clock.now() >= deadline:
                    return self._short_of('rest')
        finally:
            self.travelling = False
            self._goal_time = _STREAM_GOAL_TIME_S

    def travel_to(
        self, joints: np.ndarray, what: str, *, at_teardown: bool = False
    ) -> Generator[pimm.Command, None, MoveStatus]:
        """Put the arm at ``joints`` and yield until it reads back there. Answer ARRIVED there, BOUNDED where the
        joint limits or the guard cut ``joints``, and GAVE_UP where the travel stops short.

        Nobody waits on this, so a travel that does not arrive is logged and the run goes on. ``at_teardown``
        is for the travel the driver makes on its way out: the stop is set by then, and heeding it would
        abandon the travel before it began. Each other step calls ``raise_stop``. The arm goes idle after that travel,
        so it arrives only once its planned time is over, within the rest tolerance.
        """
        target, arrived, deadline = self._aim(joints, what)
        tolerance = self._rest_tol if at_teardown else self._arrived_tol
        arrives_from = self.clock.now() + (self._goal_time if at_teardown else 0.0)
        try:
            while at_teardown or not self.should_stop.value:
                self.publish()  # a run says where the arm stands from its first tick, travel or no travel
                self.write()
                yield self.limiter.wait()
                self.read()
                if not at_teardown:
                    self.raise_stop()
                if travel_has_arrived(self.q, self.clock.now(), target, arrives_from, tolerance):
                    return arrived
                if self.link_down:
                    logger.error(f'The arm at {self.ip} stopped answering on its way to {what}')
                    return MoveStatus.GAVE_UP
                if self.overspeed:  # a joint past its limit faults the controller and drops the arm
                    self.stand_down()
                    logger.error(f'The arm at {self.ip} ran too fast on its way to {what}; it holds where it is')
                    return MoveStatus.GAVE_UP
                if self.clock.now() >= deadline:
                    return self._short_of(what)
            return MoveStatus.GAVE_UP
        finally:
            self._goal_time = _STREAM_GOAL_TIME_S  # what a streamed setpoint is paced by

    def sync_move(self, call: pimm.calls.Call[command.CommandType, MoveStatus], receipt: CommandReceipt | None) -> None:
        """Hold the arm where ``call`` asks; ``settle`` answers it once the controller reads back there.

        The whole move goes to the firmware with the time to make it in, so the firmware plans it: above
        0.2 s of goal time that is a quintic, which starts and stops the arm gently. Nothing this driver
        does itself is as smooth, and a move somebody waits on is exactly where that shows.
        """
        with pimm.calls.raise_to(call):
            asked = self._target_of(command.in_base_frame(call.request, self._base_pose), streamed=False)
            target = self._commit_plan(asked)
            self._goal_time = self._pace.move_time(self.q, target)
            self._held(target)
            # The arm ends this move where the plan puts it, so that is what the next Cartesian step
            # measures from, and nothing is owed the rest of a travel the move interrupted.
            self._anchor = self._travel_to = self._follow = None
            self._arm_unsent, self._receipt = True, receipt
            arrived = MoveStatus.ARRIVED if np.array_equal(target, asked) else MoveStatus.BOUNDED
            self.moves.accept(call, target, self._arrived_tol, self.clock.now(), self._pace.move_timeout_s, arrived)

    def _grip_metres(self, grip: float) -> float:
        """The gripper joint position that holds the fingers at ``grip``."""
        return self._grip_closed + (1.0 - grip) * self._grip_travel

    def _put_goal(self, setpoint: np.ndarray, move_arm: bool) -> None:
        """Hand the controller this tick's setpoint, fingers included where one call carries both.

        All seven joints are in position mode, which ``set_all_positions`` requires; the fingers take their
        own call where the arm is already being held where it is asked to be.
        """
        if move_arm:
            self.driver.set_all_positions([*setpoint, self._finger_target], self._goal_time, False)
        else:
            self.driver.set_gripper_position(self._finger_target, _STREAM_GOAL_TIME_S, False)

    def write(self) -> None:
        """Put the setpoint on the link, if anything has asked for one since it was last written."""
        if not self.controlled or not (self._arm_unsent or self._grip_unsent):
            return
        try:
            self._put_goal(self._target, self._arm_unsent)
        # rules-allow: swallowed-error — a link that refuses a write reads ERROR; the setpoint stays unsent
        # and goes out again on the next session
        except trossen_arm.RuntimeError as exc:
            self._complaints.error(f'The arm at {self.ip} did not take the setpoint: {exc}')
            self._command_dead = True
        else:
            if self._arm_unsent:  # the arm reaches the setpoint of a planned move at the end of its goal time
                planned = 0.0 if self._goal_time == _STREAM_GOAL_TIME_S else self._goal_time
                self._rest.sent(self._target, self.clock.now() + planned)
            if self._arm_unsent and self._receipt is not None:
                self._receipt.applied()
                self._receipt = None
            self._arm_unsent, self._grip_unsent = False, False
            self._sent = Setpoint(self._target.copy(), self._grip_at(self._finger_target), from_servo=False)
            self._command_dead = False
        self._note_link(self.clock.now())

    def recover(self) -> None:
        """Open a new session once the link has been down long enough, and no more often than that again.

        A session does not survive the link dropping and the vendor driver does not open another, so the
        arm stays out of reach until this does it. The attempt runs on the control loop, which stands still
        for as long as the connection takes to fail.
        """
        now = self.clock.now()
        if self._down_since is None or now - self._down_since < _RECONNECT_AFTER_S:
            return
        if now - self._reconnect_at < self._reconnect_every:
            return
        self._reconnect_at = now
        logger.info(f'Opening a new session with the arm at {self.ip}')
        try:
            try:
                self.driver.cleanup()
            # rules-allow: swallowed-error — the session being closed is the one that failed, and the
            # replacement still has to be opened
            except trossen_arm.RuntimeError as exc:
                logger.error(f'The old session with the arm at {self.ip} did not close: {exc}')
            self.controlled = False  # the controller goes idle with the session it had
            _configure(self.driver, self.ip, _RECONNECT_TIMEOUT_S)
            if self.moves.active:
                # The new session holds the arm where it reads, and a move in flight refuses every request
                # that would resend its target, so waiting out its deadline is all it could do.
                self.moves.fail(ConnectionError(f'the link to the arm at {self.ip} dropped during the move'))
            if self.fingers.active:
                self.fingers.fail(ConnectionError(f'the link to the arm at {self.ip} dropped during the grip'))
            # The new session starts with the link up; taking control says if either half is still down
            self._stream_stale = self._command_dead = False
            self._stamp_at = now
            self.take_control()
        # rules-allow: swallowed-error — an arm still out of reach reads ERROR; the next attempt tries again
        except trossen_arm.RuntimeError as exc:
            self._complaints.error(f'The arm at {self.ip} did not take a new session: {exc}')
            self._command_dead = True
        if self.link_down:  # the session failed, or taking control of it did
            self._reconnect_every = min(self._reconnect_every * 2, _RECONNECT_MAX_S)
            return
        self._reconnect_every = _RECONNECT_EVERY_S
        self._stamp, self._stamp_at = int(self._output.header.timestamp), now
        self._stream_stale = False
        self._note_link(now)
        logger.info(f'The arm at {self.ip} answers again')

    def drive(self, requests: _Requests) -> None:
        """Put the setpoint that this tick's ``requests`` ask for on the link. A request, or a move that runs, starts
        the idle time again."""
        grip, asked, receipt = requests
        if isinstance(asked, pimm.calls.Call):
            self.sync_move(asked, receipt)
        elif asked is not None:
            try:
                self.track(asked, receipt)
            # rules-allow: swallowed-error — a command stream cannot end the run; the next setpoint supersedes
            # this one
            except Exception as exc:
                self._complaints.error(f'{asked} not applied: {exc}', key='setpoint refused')
        elif self._travel_to is not None:
            self.walk()  # a delta asked for a travel, and nothing has superseded it
        else:
            self.follow_on()
        self.advance()
        self.write()
        if grip is not None or asked is not None or self.moves.active or self.fingers.active:
            self.idle.commanded(self.clock.now())

    def stand_down(self) -> None:
        """Hold the arm where it reads, so nothing is driving it while it runs too fast."""
        if self.moves.active:
            self.moves.fail(RuntimeError(f'the arm at {self.ip} ran too fast to finish the move'))
        self.hold()

    def hold(self) -> None:
        """Hold the arm where it reads, and drop whatever it was on its way to."""
        self._held(self.q)
        # Where the arm reads is what the next Cartesian step measures from: it is not where it was asked
        # to be, and nothing is owed the rest of a travel it was stopped in.
        self._anchor = self._travel_to = self._follow = None
        self._goal_time, self._arm_unsent = _STREAM_GOAL_TIME_S, True
        self.write()

    def raise_stop(self) -> None:
        """Raise the ``Stop`` of an arm that takes moves, and fail the move and the grip in flight with it."""
        if self.controlled and not (self.link_down or self.overspeed):
            try:
                self._stops.check_power_off()
                self._stops.check(self.temperatures)
            except Stop as stop:
                failure = self._stops.fault(stop) or stop
                self.moves.fail(failure)
                self.fingers.fail(failure)
                raise

    @property
    def temperatures(self) -> MotorTemperatures:
        """The temperatures of the motors as the controller last reported them."""
        motors = self._output.joint.all
        return MotorTemperatures(
            mos=np.asarray(motors.driver_temperatures, dtype=np.float64),  # a driver's MOSFET stage
            rotor=np.asarray(motors.rotor_temperatures, dtype=np.float64),
        )

    def publish(self) -> None:
        """Ship the arm as the controller last reported it, arm and fingers, unless its readings are withheld."""
        if self.readings_withheld:
            return
        if self.link_down or self.overspeed or self.moves.errored:  # out of reach, running away, or not
            # where the driver put it
            status = RobotStatus.ERROR
        elif self.moves.active or self.travelling:  # the driver owns the arm until the move settles or it arrives
            status = RobotStatus.BUSY
        else:
            status = RobotStatus.AVAILABLE
        velocities = np.asarray(self._output.joint.arm.velocities, dtype=np.float64)
        if self._guard is not None:
            self._guard.record_depth(self.q, self._gripper.measured(self.clock.now()))
        report = None if self._guard is None else self._guard.report
        effort = float(self._output.joint.gripper.effort)
        pose = self._base_pose * self.ee_pose
        self.state.encode(self.q, velocities, pose, status, report, self.temperatures, effort)
        self.out.emit(self.state)
        self.grip_out.emit(self._grip_at(self._output.joint.gripper.position))
        if self._sent is not None:
            self.setpoint_out.emit(self._sent)


@contextlib.contextmanager
def _opened(connect: Callable[[str], Any], ip: str) -> Iterator[Any]:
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


_Calls = list[pimm.calls.Call[None, None]]  # the ready and recover calls that wait


class Robot(ParkingArm):
    """Drives one Trossen WidowX AI arm over Ethernet.

    ``base_pose`` places the arm base in the world frame, so that a bimanual embodiment mounts both arms in one frame.
    The gripper shares the arm's controller, so this driver carries the ``grip``/``target_grip``/``sync_grip`` ports.
    ``arm_meta`` carries the gripper force cap in force, and the workspace box of the guard where it has one.

    The arm parks at rest before it goes idle: at the end of a run, after ``park_after_idle_s`` with no command, for a
    motor at a stop level of ``heat_limits``, and for ``power_off``.
    """

    def __init__(
        self,
        ip: str,
        home_joints: Sequence[float],
        *,
        base_pose: geom.Transform3D | None = None,
        guard: Guard | None = None,
        park_after_idle_s: float | None = 60.0,
        heat_limits: HeatLimits = DEFAULT_HEAT_LIMITS,
        pace: PaceLimits = DEFAULT_PACE_LIMITS,
        follow: FollowTuning = DEFAULT_FOLLOW,
        gripper_force_cap_n: float | None = None,
        rest_tolerance_rad: float = DEFAULT_REST_CHECK.tolerance_rad,
        connect: Callable[[str], Any] = _connect,
    ) -> None:
        """
        :param ip: Address of the arm controller.
        :param home_joints: The joints the arm travels to when a run opens, away from its rest pose.
        :param base_pose: Arm-base mount pose in the world frame; None keeps everything in the arm-base frame.
        :param guard: The workspace box and the self-collision clip of the arm. Each joint target and the travel
            home stop where the guard stops them, and a blocking move that the guard shortens answers BOUNDED. A box
            that the arm at rest breaks raises ValueError: idle anywhere but at rest, the arm falls. A travel to rest
            that the guard cuts ends at the guard, and the arm holds there as after any park short of rest. None
            guards nothing, and a ``set_bounds`` call with a box answers with an error. A guard needs
            ``shared_kinematics``.
        :param park_after_idle_s: Park at rest after this many seconds with no arm or gripper command while
            ``idle_park_on`` is on, counted from the end of the travel home, of a move, or of the moment
            ``idle_park_on`` turns on. The arm stays in position mode at rest, and parks once until the next command.
            None disables idle parking; the driver still parks on shutdown. An arm whose travel home or park did not
            arrive gets no idle park until a ``ready`` call takes it home.
        :param heat_limits: The motor temperatures at which the driver parks the arm and sets it idle, and opens it
            again: a ready or a recover call takes it home ``recheck_s`` after the stop, once each motor cools.
        :param pace: The speed of a streamed setpoint and of a planned move, and how the fingers brake short of open.
        :param follow: How the arm follows a streamed Cartesian target, holds at the edge of reach, and turns to
            the IK answer in another posture. A turn moves no joint faster than ``pace`` allows.
        :param gripper_force_cap_n: The cap in newtons on the gripper effort that a close pushes with, until the
            ``gripper_force_cap_n`` input carries another cap. Where the controller reports that effort at the cap
            or above, the finger setpoint stops closing and holds where it is. An open is never held. The cap acts
            on the reading of the last tick, so a close can pass it by one finger step. None or 0 sets no cap: the
            controller pushes up to its own effort limit. The arm meta carries the cap in force.
        :param rest_tolerance_rad: The largest distance of a joint from rest, in rad, at which the driver sets a parked
            arm idle. An arm that stops farther from rest holds there until its link drops.
        :param connect: ``ip -> TrossenArmDriver`` factory; the fake-mode smoke injects ``_FakeTrossen``.
        """
        check_finite_positive(rest_tolerance_rad, 'rest_tolerance_rad')
        self._ip = ip
        self._rest_tolerance_rad = rest_tolerance_rad
        self._follow_tuning = follow
        self._home_joints = np.asarray(home_joints, dtype=np.float64)
        if self._home_joints.shape != (_ARM_JOINTS,) or not np.all(np.isfinite(self._home_joints)):
            raise ValueError(f'home_joints {home_joints} are not six finite joints')
        # The run builds its own guard: `World.start` pickles a background control system, and a guard does not pickle
        self._guard = guard
        if guard is not None:
            TrossenGuard(guard)  # refuses a box that the arm at rest breaks here, not in the run
        self._connect = connect
        self._pace = pace
        self._base_pose = base_pose if base_pose is not None else geom.Transform3D.identity
        super().__init__(park_after_idle_s)

        self.commands = pimm.ControlSystemReceiver[command.CommandType](self)
        self.sync_move = pimm.calls.ControlSystemHandler[command.CommandType, MoveStatus](self)
        self.target_grip = pimm.ControlSystemReceiver[float](self)
        self.sync_grip = pimm.calls.ControlSystemHandler[float, MoveStatus](self)
        self.state = pimm.ControlSystemEmitter[SixJointState](self)
        self.grip = pimm.ControlSystemEmitter[float](self)
        # The joints and the grip that the controller took last, with each state the run publishes
        self.setpoint = pimm.ControlSystemEmitter[Setpoint](self)
        self.robot_meta = pimm.ControlSystemEmitter[dict[str, Any]](self)
        self.arm_meta = pimm.ControlSystemEmitter[dict[str, Any]](self)
        # Answers once the arm is home and takes moves, and with the error while the link is down or a joint runs
        # too fast, also on the way home. After a travel home or a move that stops short, each call travels home again
        # and fails until it arrives
        self.ready = pimm.calls.ControlSystemHandler[None, None](self)
        # Answered as a ready call, with CLEARED for no error
        self.recover = pimm.calls.ControlSystemHandler[None, RecoveryOutcome](self)
        # While True, the arm parks at rest and goes idle with no session, as for an overheat but with no fault
        self.power_off = pimm.DefaultingReceiver[bool](self, default=False)
        words = StopWords(f'The arm at {ip}', 'goes idle', f'the arm at {ip} is idle at rest while power_off is on')
        self._stops = StopRule(words, heat_limits, self.power_off, Overheat)
        # Gives the guard a box at rest, or no box for None, and answers the hash that the arm meta carries
        self.set_bounds = pimm.calls.ControlSystemHandler[WorkspaceBox | None, str | None](self)
        # Read on each tick that the arm takes requests. None or 0 sets no cap
        self.gripper_force_cap_n = pimm.DefaultingReceiver[float | None](
            self, default=checked_gripper_force_cap(gripper_force_cap_n)
        )
        self._meta_cap_n: float | None = None  # the gripper force cap in the last arm meta

    @property
    def base_pose(self) -> geom.Transform3D:
        """The arm-base mount pose in the world frame."""
        return self._base_pose

    def _ready(self, arm: _Arm, call: pimm.calls.Call[None, None]) -> None:
        with pimm.calls.raise_to(call):
            if arm.link_down:
                raise ConnectionError(f'the link to the arm at {self._ip} is down')
            if not arm.controlled or arm.overspeed:
                raise RuntimeError(
                    f'the arm at {self._ip} does not take moves: a joint runs too fast or it is not taken'
                )
            if not arm.at_home:
                raise RuntimeError(f'the arm at {self._ip} stopped short of the pose it opens at')
            call.set_result(None)

    def _asked(self) -> _Calls:
        """The ready calls and the recover calls that wait, each to be answered as a ready call."""
        return [*self.ready.incoming(), *(RecoveryAsReady(call) for call in self.recover.incoming())]

    def _answer_ready(self, arm: _Arm) -> None:
        for call in self._asked():
            self._ready(arm, call)

    def _open(
        self, guard: TrossenGuard | None, asked: _Calls, should_stop: pimm.SignalReceiver, clock: pimm.Clock
    ) -> Generator[pimm.Command, None, DeviceFault | None]:
        """Serve the arm in a session until the run stops or a ``Stop``, park it, and return its ``OVERHEAT`` fault. A
        session that does not open answers each of ``asked`` with its error, and raises it."""
        with contextlib.ExitStack() as session:
            try:
                driver = session.enter_context(_opened(self._connect, self._ip))
                fingers = Moves[float](self.sync_grip, self.target_grip)
                arm = _Arm(
                    driver,
                    self._ip,
                    self.sync_move,
                    self.commands,
                    fingers,
                    self.state,
                    self.grip,
                    self.setpoint,
                    should_stop,
                    clock,
                    self._base_pose,
                    self._stops,
                    self._pace,
                    self.gripper_force_cap_n,
                    self._rest_tolerance_rad,
                    guard,
                    self._follow_tuning,
                )
                session.enter_context(arm)
            except Exception as exc:
                for call in asked:
                    call.set_exception(exc)
                raise
            self.robot_meta.emit(bundled_trossen_model())
            self._emit_arm_meta(arm, guard)
            end = yield from serve_then_park(
                self._serve(arm, guard, asked, should_stop),
                lambda stop: self._park(arm, stop, should_stop),
                lambda exc: exc if isinstance(exc, Stop) else None,
                arm=f'The driver of the arm at {self._ip}',
            )
            end.raise_fault()
            arm.publish()  # last, so that the state the arm stays at goes out
            return None if end.kept is None else self._stops.fault(end.kept)

    def _park(self, arm: _Arm, stop: Stop | None, should_stop: pimm.SignalReceiver) -> Iterator[pimm.Command]:
        """Park the arm at rest as the stop rule says, with the ``OVERHEAT`` fault of an ``Overheat`` on the state."""
        if stop is not None and (fault := self._stops.fault(stop)) is not None:
            logger.error(fault)
            # The Message types do not name the SignalError that any message can carry.
            self.state.emit(cast(SixJointState, fault))
            self.grip.emit(cast(float, fault))
            arm.readings_withheld = True

        def park() -> Generator[pimm.Command, None, Hold | None]:
            return None if (yield from arm.parking()) is MoveStatus.ARRIVED else hold

        def hold() -> Iterator[pimm.Command]:
            logger.critical(
                f'The arm at {self._ip} did not reach rest, so it holds where it stopped until its link drops: a '
                'person must power it off'
            )
            arm.moves.errored = True  # the state says ERROR: the arm takes no move while it holds
            arm.moves.abandon(None)
            arm.fingers.abandon(None)
            arm.hold()
            while not arm.link_down:
                arm.read()
                arm.publish()
                yield arm.limiter.wait()

        yield from self._stops.park_then_let_go(park)

    def _hold(
        self,
        lost: DeviceFault | None,
        asked: _Calls,
        should_stop: pimm.SignalReceiver,
        clock: pimm.Clock,
        cool_until: float | None,
    ) -> Generator[pimm.Command, None, _Calls]:
        """Hold the arm off with no session, idle at rest, as ``hold_off`` does."""
        return (
            yield from hold_off(
                lost or self._stops.refusal(),
                asked,
                moves=(
                    Moves[command.CommandType](self.sync_move, self.commands),
                    Moves[float](self.sync_grip, self.target_grip),
                ),
                set_bounds=self.set_bounds,
                calls=self._asked,
                power_off=self.power_off,
                should_stop=should_stop,
                clock=clock,
                limiter=pimm.RateLimiter(clock, hz=_HZ),
                cool_until=cool_until,
                wait_for_call=lost is not None,
            )
        )

    def _emit_arm_meta(self, arm: _Arm, guard: TrossenGuard | None) -> None:
        self._meta_cap_n = arm.gripper_force_cap_n
        meta: dict[str, Any] = {roboarm_keys.GRIPPER_FORCE_CAP: self._meta_cap_n}
        if guard is not None and (box := guard.bounds_meta) is not None:
            meta[roboarm_keys.WORKSPACE_BOUNDS] = box
        self.arm_meta.emit(meta)

    def _set_bounds(
        self, arm: _Arm, guard: TrossenGuard | None, call: pimm.calls.Call[WorkspaceBox | None, str | None]
    ) -> None:
        """Give the guard the box of ``call``, send it on ``arm_meta``, and answer its hash, or None for no box. A call
        before the setpoint rests ``BOUNDS_AT_REST_S``, or that the guard refuses, answers with an error and changes
        nothing."""
        box = call.request
        with pimm.calls.raise_to(call):
            refuse_box_without_guard(box, guard)
            if arm.link_down:
                raise ConnectionError(f'the link to the arm at {self._ip} is down')
            moving = not arm.controlled or arm.overspeed or arm.moves.active or arm.travelling
            refuse_box_while_moving(arm.rest_s(), moving=moving)
            if guard is not None:
                guard.set_box(box)
            self._emit_arm_meta(arm, guard)
            call.set_result(None if guard is None else guard.box_hash)

    def _opening(self, arm: _Arm) -> Iterator[pimm.Command]:
        """Take the arm to the pose a run opens at, once each motor reads below the resume level."""
        self._stops.check_open(arm.temperatures)
        yield from arm.going_home(self._home_joints, while_faulted=lambda: self._answer_ready(arm))

    def _home_then_answer(self, arm: _Arm, calls: _Calls, travel: Iterator[pimm.Command]) -> Iterator[pimm.Command]:
        """Run ``travel``, then answer each of ``calls`` as a ready call. Where ``travel`` raises, answer each with
        that fault, and raise it."""
        try:
            yield from travel
        except Exception as exc:
            for call in calls:
                call.set_exception(self._stops.fault(exc) or exc)
            raise
        for call in calls:
            self._ready(arm, call)

    def _serve(
        self, arm: _Arm, guard: TrossenGuard | None, asked: _Calls, should_stop: pimm.SignalReceiver
    ) -> Iterator[pimm.Command]:
        """Take the arm to the pose a run opens at and answer ``asked``, then drive it each tick until the run stops,
        and step an idle park after a time with no command. Each tick, as each step of a travel, calls ``raise_stop``.
        A request, or ``idle_park_on`` off, stops the park: the arm holds where it reads and takes the request."""
        yield from self._home_then_answer(arm, asked, self._opening(arm))
        for call in self.set_bounds.incoming():
            call.set_exception(RuntimeError('the arm takes a box only at rest, and it travelled home'))
        missed = not arm.at_home  # a travel the driver chose stopped short, so no idle park moves the arm

        def parked(status: MoveStatus) -> None:
            nonlocal missed
            missed = status is not MoveStatus.ARRIVED

        with IdlePark[MoveStatus]() as parking:
            while not should_stop.value:
                arm.read()
                arm.raise_stop()
                for call in self.set_bounds.incoming():
                    self._set_bounds(arm, guard, call)
                if calls := self._asked():
                    travels = arm.controlled and not (arm.link_down or arm.overspeed)
                    travels = travels and (arm.moves.errored or not arm.at_home)
                    if travels:
                        parking.close()
                    travel = arm.going_home(self._home_joints, once=True) if travels else iter(())
                    yield from self._home_then_answer(arm, calls, travel)
                    if travels:
                        missed = not arm.at_home
                step = None
                if arm.link_down:
                    arm.recover()  # get the arm back first, so the state that goes out says where it is
                    arm.settle()
                elif not arm.controlled:  # the arm was too fast to take when the session opened
                    arm.take_control()
                elif arm.overspeed:  # a joint past its limit faults the controller and drops the arm
                    arm.stand_down()
                    arm.settle()
                else:
                    grip, request, _ = requests = arm.take_requests()
                    if arm.gripper_force_cap_n != self._meta_cap_n:
                        self._emit_arm_meta(arm, guard)
                    park_on, now = self.idle_park_on.value, arm.clock.now()
                    if parking.stop_on_request(park_on, grip, request, arm.idle, now) is ParkTick.STOPPED:
                        arm.hold()
                    if not parking.running:
                        arm.drive(requests)
                        if not missed and arm.idle.due(arm.clock.now(), self._park_after_idle_s):
                            parking.start(arm.idle_parking(), parked, arm.idle)
                    step = parking.step()
                arm.publish()
                arm.moves.answer()
                arm.fingers.answer()
                yield step or arm.limiter.wait()

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Command]:
        guard = None if self._guard is None else TrossenGuard(self._guard)  # its box holds across the sessions
        yield from open_between_holds(
            lambda asked: self._open(guard, asked, should_stop, clock),
            lambda lost, asked, cool_until: self._hold(lost, asked, should_stop, clock, cool_until),
            lambda lost: lost,
            recheck_s=self._stops.limits.recheck_s,
            power_off=self.power_off,
            should_stop=should_stop,
            clock=clock,
        )


class _FakeTrossen:
    """First-order-lag echo of the 7-joint arm, so the ``--fake`` smoke runs without hardware.

    Duck-types the slice of ``TrossenArmDriver`` the driver uses. It models the link and the servo; the
    kinematics are the driver's own, so the joints it reports are the whole of what it says.
    """

    class _Limit(NamedTuple):
        position_min: float
        position_max: float
        velocity_max: float
        position_tolerance: float

    # What the arm reports for itself, read off a wxai_v0 controller on firmware 1.11.1
    _LIMITS = [
        _Limit(-3.141593, 3.141593, 6.2832, 0.2),
        _Limit(0.0, 3.141593, 6.2832, 0.2),
        _Limit(0.0, 2.356194, 6.2832, 0.2),
        _Limit(-1.570796, 1.570796, 9.4248, 0.4),
        _Limit(-1.570796, 1.570796, 9.4248, 0.4),
        _Limit(-3.141593, 3.141593, 9.4248, 0.4),
        _Limit(0.0, 0.04, 0.25, 0.004),
    ]

    # The gains of the position loop and of the velocity loop in position mode, from the SDK 1.11 defaults
    _POSITION_KP = [16.0, 16.0, 16.0, 80.0, 40.0, 40.0, 0.0]
    _VELOCITY_KP = [8.0, 8.0, 8.0, 1.0, 1.0, 1.0, 0.0]

    _TICK_US = 5000  # the controller streams faster than the driver reads, so its clock moves every read

    def __init__(self, alpha: float = 1.0):
        self._alpha = alpha
        self._position = np.zeros(7)  # the arm boots with the fingers closed
        self._velocity = np.zeros(7)
        self._stamp = 0
        self.frozen = False  # the controller stops being heard from, as a dropped link leaves it
        self.velocity_ki = 0.0
        self.effort_corrections = [1.0] * 7
        self.compensation_efforts: np.ndarray = np.zeros(_ARM_JOINTS)  # the echo has no weight
        self.rotor_temperatures = np.full(7, 30.0)
        self.driver_temperatures = np.full(7, 30.0)
        self.sessions = 1
        self.mode: Any = None
        self.goals: list[list[float]] = []
        self.goal_times: list[float] = []
        self.gripper_goals: list[float] = []
        self._gripper_goal: float | None = None
        self.gripper_effort = 0.0  # in N, along the finger joint
        self.cleaned_up = False

    def configure(self, model: Any, end_effector: Any, serv_ip: str, clear_error: bool, timeout: float = 20.0):
        self.mode = None
        self.cleaned_up = False
        self.sessions += 1

    def get_joint_limits(self) -> list['_FakeTrossen._Limit']:
        return list(_FakeTrossen._LIMITS)

    def get_motor_parameters(self) -> list[dict[Any, Any]]:
        return [
            {
                trossen_arm.Mode.position: SimpleNamespace(
                    position=SimpleNamespace(kp=position, ki=0.0),
                    velocity=SimpleNamespace(kp=velocity, ki=self.velocity_ki),
                )
            }
            for position, velocity in zip(_FakeTrossen._POSITION_KP, _FakeTrossen._VELOCITY_KP, strict=True)
        ]

    def get_effort_corrections(self) -> list[float]:
        return list(self.effort_corrections)

    def get_robot_output(self) -> Any:
        if not self.frozen:
            self._servo()
            self._stamp += _FakeTrossen._TICK_US
        arm = SimpleNamespace(
            positions=self._position[:_ARM_JOINTS].copy(),
            velocities=self._velocity[:_ARM_JOINTS].copy(),
            compensation_efforts=self.compensation_efforts.copy(),
        )
        gripper = SimpleNamespace(position=float(self._position[_GRIPPER_JOINT]), effort=self.gripper_effort)
        motors = SimpleNamespace(
            rotor_temperatures=self.rotor_temperatures.copy(), driver_temperatures=self.driver_temperatures.copy()
        )
        return SimpleNamespace(
            joint=SimpleNamespace(all=motors, arm=arm, gripper=gripper), header=SimpleNamespace(timestamp=self._stamp)
        )

    def set_all_modes(self, mode: Any) -> None:
        self.mode = mode

    def set_gripper_position(self, goal_position, goal_time=2.0, blocking=True) -> None:
        if self.mode is not trossen_arm.Mode.position:
            raise trossen_arm.RuntimeError(f'a gripper goal needs the joint in position mode, not {self.mode}')
        self._gripper_goal = float(goal_position)
        self.gripper_goals.append(self._gripper_goal)

    def set_all_positions(self, goal_positions, goal_time=2.0, blocking=True) -> None:
        if self.mode is not trossen_arm.Mode.position:
            raise trossen_arm.RuntimeError(f'set_all_positions needs every joint in position mode, not {self.mode}')
        self.goals.append([float(v) for v in goal_positions])
        self.goal_times.append(float(goal_time))

    def _servo(self) -> None:
        """Advance the joints towards the goal they were last given, as the controller's own loop does.

        A Cartesian goal needs kinematics to follow, which this fake does not have; the fingers still move.
        """
        if not self.goals:
            return
        goal = np.asarray(self.goals[-1])
        if self._gripper_goal is not None:
            goal = np.append(goal[:_ARM_JOINTS], self._gripper_goal)
        step = self._alpha * (goal - self._position)
        # Half of what each joint may do, which is the headroom a servo keeps when it is not faulting.
        per_tick = np.array([limit.velocity_max for limit in _FakeTrossen._LIMITS]) / (2 * _HZ)
        step = np.clip(step, -per_tick, per_tick)
        self._velocity = step * _HZ
        self._position = self._position + step

    def cleanup(self, reboot_controller: bool = False) -> None:
        self.cleaned_up = True


if __name__ == '__main__':
    import argparse
    import time

    parser = argparse.ArgumentParser(description='Trossen driver smoke: joints and gripper round-trip.')
    parser.add_argument('--ip', default='192.168.1.4')
    parser.add_argument('--fake', action='store_true', help='in-process first-order-lag echo; needs no hardware')
    args = parser.parse_args()

    _ARRIVED_SLACK = 0.1  # what the checks below allow, being the tolerance the wxai_v0 controller reports
    fake = _FakeTrossen() if args.fake else None
    from positronic.cfg.hardware.roboarm import TROSSEN_NOMINAL_JOINTS

    robot = Robot(args.ip, TROSSEN_NOMINAL_JOINTS, connect=(lambda ip: fake) if args.fake else _connect)

    with pimm.World() as world:
        # `World.pair` cannot express that it returns the counterpart of the port it is given, so the four
        # payload types are named here.
        commands = world.pair(robot.commands)
        sync_move = world.pair(robot.sync_move)
        target_grip = world.pair(robot.target_grip)
        state = world.pair(robot.state)
        grip = world.pair(robot.grip)

        loop = world.start([robot])

        def pump(seconds: float):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline and not world.should_stop:
                cmd = next(loop)
                time.sleep(cmd.seconds if isinstance(cmd, pimm.Sleep) else 0)

        pump(0.2)
        assert state.read() is not None, 'the driver published no state'
        assert state.value.status == RobotStatus.AVAILABLE, state.value.status

        # Grip round-trip: polarity inverted on the way out (goal) and on the way back (reading).
        target_grip.emit(0.0)
        pump(0.5)
        if fake is not None:  # grip 0 open -> the joint a millimetre short of the far end of its travel
            assert abs(fake.gripper_goals[-1] - 0.039) < 1e-6, fake.gripper_goals[-1]
        assert abs(grip.value) < 0.02, grip.value
        target_grip.emit(1.0)
        pump(0.5)
        if fake is not None:
            assert abs(fake.gripper_goals[-1]) < 1e-6, fake.gripper_goals[-1]
        assert abs(grip.value - 1.0) < 0.02, grip.value

        # A streamed joint setpoint nobody waits on.
        jog = np.array([0.2, 0.4, 0.3, 0.0, 0.1, 0.0])
        commands.emit(command.JointPosition(jog))
        pump(0.5)
        assert np.allclose(state.value.q, jog, atol=_ARRIVED_SLACK), state.value.q

        # A target outside the joint range is clipped, not refused: joint 1 has no negative half.
        commands.emit(command.JointPosition(np.array([0.0, -1.0, 0.0, 0.0, 0.0, 0.0])))
        pump(0.5)
        assert state.value.q[1] > -_ARRIVED_SLACK, state.value.q

        # A synchronous move the firmware plans, answered once the arm reads back at the target.
        home = np.zeros(_ARM_JOINTS)
        answer = sync_move(command.JointPosition(home))
        for _ in range(100):
            if answer.done():
                break
            pump(0.1)
        answer.result()
        assert np.allclose(state.value.q, home, atol=_ARRIVED_SLACK), state.value.q
        assert state.value.status == RobotStatus.AVAILABLE, state.value.status

        print(f'ee_pose {state.value.ee_pose}')
        print('Trossen driver smoke passed')
