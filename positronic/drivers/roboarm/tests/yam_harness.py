"""A harness that sends random commands and chain faults through the YAM driver, and records each motor command.

The driver runs as it does on a rig, on a mock clock. A fake i2rt chain stands for the motors: it lags behind each
command as a position servo does, and it can sag, read off, drop commands or stop. ``run_case`` returns what the
driver sent and where the fake arm was, for the judge in ``menagerie_judge``.

Run many cases and print what the judge found: ``uv run --locked python -m positronic.drivers.roboarm.tests.yam_harness
--cases 200 --workers 4``.
"""

import argparse
import dataclasses
import functools
import gc
import json
import logging
import multiprocessing
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

import numpy as np

import pimm
from pimm.tests.testing import MockClock, wire_call
from positronic import geom
from positronic.drivers.faults import DeviceFault
from positronic.drivers.roboarm import BoxSide, GuardReport, RobotStatus, State, command
from positronic.drivers.roboarm.guard import BOUNDS_AT_REST_S
from positronic.drivers.roboarm.tests import reach_return
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.drivers.roboarm.tests.menagerie_judge import HalfSpace, MenagerieYam, Nearest, Source, Verdict, judge
from positronic.drivers.roboarm.yam import driver as yam
from positronic.drivers.roboarm.yam.guard import yam_box
from positronic.drivers.roboarm.yam.kinematics import YamKinematics
from positronic.drivers.utils import MoveStatus
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter

if TYPE_CHECKING:
    import shared_kinematics as sk  # pyright: ignore[reportMissingImports]

CASES_ENV = 'YAM_HARNESS_CASES'  # the count of random cases of each test
# The joint ranges of the i2rt YAM arm, and the limits that its chain reports: the ranges widened by 0.15 rad.
JOINT_RANGES = np.array([
    [-2.61799, 3.14159],
    [0.0, 3.66519],
    [0.0, 3.14159],
    [-1.69297, 1.5708],
    [-1.5708, 1.5708],
    [-2.0944, 2.0944],
])
CHAIN_LIMITS = JOINT_RANGES + np.array([-0.15, 0.15])
# The arms of the bimanual YAM station, in the world frame of the bimanual embodiment
RIGHT_MOUNT = geom.Transform3D(np.array([0.30, -0.305, 0.3125]))
LEFT_MOUNT = geom.Transform3D(np.array([0.30, 0.305, 0.3125]))
DESK_Z = 0.30  # the desk top of the bimanual YAM station
# The sides of the work space of the right arm: the mid plane between the two arms, at its left, and the desk top
MID_PLANE = HalfSpace(BoxSide.LEFT.value, (0.0, -1.0, 0.0), 0.0)
DESK_TOP = HalfSpace(BoxSide.DESK.value, (0.0, 0.0, 1.0), -DESK_Z)
RIGHT_ARM_SIDES = (MID_PLANE, DESK_TOP)
SAG_JOINT = 1  # joint 2 carries the arm against gravity


@dataclass(frozen=True)
class Faults:
    """How the fake chain misses its commands."""

    lag: float = 0.3  # the part of the gap to the command that the servo closes in each tick
    sag_rad: float = 0.0  # joint 2 sits this far from its command, to the side that lowers the grip point
    joint_sag_rad: tuple[float, ...] = (0.0,) * 6  # each joint sits and reads this far from its command
    encoder_offset_rad: tuple[float, ...] = (0.0,) * 6  # each joint sits this far from where it reads
    noise_rad: float = 0.0  # the standard deviation of the noise on each joint reading
    grip_offset: float = 0.0  # the open width reads this far from where the gripper is, also past 0 and 1
    drop_rate: float = 0.0  # the part of the commands that the chain does not take
    stop_at_s: float | None = None  # the control loop stops this long after the start move, as at a power cut
    late_tick_rate: float = 0.0  # the part of the ticks of the driver that come late
    late_tick_s: float = 0.05  # how late a late tick comes
    late_tick_max_s: float | None = None  # a late tick comes ``late_tick_s`` to this late; None: ``late_tick_s``


class _ControlLoop:
    """Stands for the CAN motor chain of i2rt: the driver reads ``running`` to see a stopped loop."""

    def __init__(self):
        self.running = True

    def _set_commands(self, commands: list[Any]) -> list[Any]:
        return []


class FaultyChain(yam._FakeYam):
    """A fake i2rt chain with ``faults``. Each command it takes adds a sample: the time, the command, the arm."""

    def __init__(self, clock: MockClock, faults: Faults, rng: np.random.Generator):
        super().__init__(alpha=faults.lag)
        self.joint_limits = CHAIN_LIMITS.copy()
        self._clock, self._faults, self._rng = clock, faults, rng
        self._kin = YamKinematics()
        self.arm = self._pos.copy()  # where the arm is: 6 joints and the open width
        self.times: list[float] = []
        self.sent: list[np.ndarray] = []
        self.where: list[np.ndarray] = []
        self.motor_chain = _ControlLoop()
        self.stop_at: float | None = None  # the clock time at which the control loop stops

    def _lowering_sign(self, q: np.ndarray) -> float:
        up = np.zeros(6)
        up[SAG_JOINT] = 1e-4  # a finite-difference step
        rise = self._kin.fk(q + up).translation[2] - self._kin.fk(q).translation[2]
        return -1.0 if rise > 0 else 1.0

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        joint_pos = np.asarray(joint_pos, dtype=np.float64)
        faults = self._faults
        stopped = self.stop_at is not None and self._clock.now() >= self.stop_at
        if stopped and self.motor_chain.running:
            self.motor_chain.running = False
        if not stopped and self._rng.random() >= faults.drop_rate:
            goal = joint_pos.copy()
            goal[:6] += np.asarray(faults.joint_sag_rad) - np.asarray(faults.encoder_offset_rad)
            if faults.sag_rad:
                goal[SAG_JOINT] += faults.sag_rad * self._lowering_sign(goal[:6])
            moved = self.arm + faults.lag * (goal - self.arm)
            self._vel = (moved - self.arm) * yam._CONTROL_HZ
            self.arm = moved
        self.last_command = joint_pos.copy()
        self.times.append(self._clock.now())
        self.sent.append(joint_pos.copy())
        self.where.append(self.arm.copy())

    def get_observations(self) -> dict[str, np.ndarray]:
        read = self.arm.copy()
        read[:6] += np.asarray(self._faults.encoder_offset_rad)
        read[:6] += self._rng.normal(0.0, self._faults.noise_rad, 6) if self._faults.noise_rad > 0 else 0.0
        read[6] += self._faults.grip_offset
        self._pos = read
        return super().get_observations()

    def zero_torque_mode(self) -> None:
        pass


class Kind(Enum):
    """What a step of a case asks for."""

    JOINTS = 'joints'  # a streamed joint target, up to 0.3 rad past the joint ranges
    JOINT_DELTA = 'joint_delta'
    POSE = 'pose'  # a streamed pose target in the work space
    POSE_DELTA = 'pose_delta'
    ACROSS = 'across'  # a streamed pose target past the mid plane, on the side of the other arm
    BELOW_DESK = 'below_desk'  # a streamed pose target under the desk top
    NOT_FINITE = 'not_finite'  # a joint target with a NaN
    BLOCKING = 'blocking'  # a blocking move to a joint target


@dataclass(frozen=True)
class Step:
    at_s: float
    kind: Kind
    cmd: command.CommandType
    grip: float | None = None


@dataclass(frozen=True)
class Case:
    seed: int
    steps: tuple[Step, ...]
    faults: Faults
    duration_s: float


@dataclass
class Trace:
    """Each command that the chain got: when, the command (6 joints and the open width), and where the arm was. The
    clock time at which the case starts, the report of the guard in the last state that the driver published, and the
    last arm meta."""

    case: Case
    times: np.ndarray
    sent: np.ndarray
    where: np.ndarray
    start_s: float
    answers: list[MoveStatus | Exception] = field(default_factory=list)
    guard: GuardReport | None = None
    arm_meta: dict[str, Any] | None = None


def random_faults(rng: np.random.Generator, duration_s: float) -> Faults:
    """Faults of a real chain: a lag, read noise, dropped and late commands, sag and, at times, a stop."""
    return Faults(
        lag=float(rng.uniform(0.1, 0.6)),
        sag_rad=float(rng.uniform(0.0, 0.03)) if rng.random() < 0.5 else 0.0,
        encoder_offset_rad=tuple(rng.uniform(-0.002, 0.002, 6).tolist()) if rng.random() < 0.3 else (0.0,) * 6,
        noise_rad=float(rng.uniform(0.0, 0.0003)),  # an encoder count is 0.0004 rad
        drop_rate=float(rng.uniform(0.0, 0.2)) if rng.random() < 0.3 else 0.0,
        stop_at_s=float(rng.uniform(1.0, duration_s)) if rng.random() < 0.05 else None,
        late_tick_rate=float(rng.uniform(0.0, 0.1)) if rng.random() < 0.3 else 0.0,
    )


def _random_rotation(rng: np.random.Generator, tilt_rad: float) -> geom.Rotation:
    """The grip pointing down, tilted by up to ``tilt_rad``, at a random turn about the vertical."""
    down = geom.Rotation.from_euler([np.pi, 0.0, rng.uniform(-np.pi, np.pi)])
    axis = rng.normal(size=3)
    tilt = geom.Rotation.from_rotvec(axis / np.linalg.norm(axis) * rng.uniform(0.0, tilt_rad))
    return tilt * down


def _step(kind: Kind, rng: np.random.Generator, mount: geom.Transform3D) -> command.CommandType:
    desk_z = DESK_Z
    side = -1.0 if mount.translation[1] < 0 else 1.0  # the side of the mid plane that the arm sits on
    match kind:
        case Kind.JOINTS | Kind.BLOCKING:
            return command.JointPosition(rng.uniform(JOINT_RANGES[:, 0] - 0.3, JOINT_RANGES[:, 1] + 0.3))
        case Kind.JOINT_DELTA:
            return command.JointDelta(rng.normal(0.0, 0.3, 6) * (rng.random(6) < 0.5))
        case Kind.POSE:
            xyz = mount.translation + rng.uniform([-0.1, -0.45, -0.2], [0.6, 0.45, 0.5])
            return command.CartesianPosition(geom.Transform3D(xyz, _random_rotation(rng, 1.2)))
        case Kind.POSE_DELTA:
            turn = geom.Rotation.from_rotvec(rng.normal(0.0, 0.3, 3))
            return command.CartesianDelta(geom.Transform3D(rng.normal(0.0, 0.08, 3), turn))
        case Kind.ACROSS:
            xyz = np.array([mount.translation[0] + rng.uniform(0.0, 0.45), -side * rng.uniform(0.0, 0.25), 0.0])
            xyz[2] = desk_z + rng.uniform(0.02, 0.35)
            return command.CartesianPosition(geom.Transform3D(xyz, _random_rotation(rng, 0.8)))
        case Kind.BELOW_DESK:
            xyz = mount.translation + rng.uniform([0.1, -0.25, 0.0], [0.5, 0.25, 0.0])
            xyz[2] = desk_z - rng.uniform(0.0, 0.12)
            return command.CartesianPosition(geom.Transform3D(xyz, _random_rotation(rng, 0.6)))
        case Kind.NOT_FINITE:
            q = rng.uniform(JOINT_RANGES[:, 0], JOINT_RANGES[:, 1])
            q[rng.integers(6)] = np.nan
            return command.JointPosition(q)


# How often each kind of step comes, in the order of ``Kind``
KIND_WEIGHTS = (3, 2, 3, 2, 3, 2, 1, 1)


def random_case(
    seed: int, mount: geom.Transform3D = RIGHT_MOUNT, weights: tuple[float, ...] = KIND_WEIGHTS, duration_s: float = 0.0
) -> Case:
    """A case of streamed and blocking commands at 5 to 30 Hz, with grip commands and the faults of a real chain.

    The case lasts ``duration_s``, or 3 to 8 s where it is 0.
    """
    rng = np.random.default_rng(seed)
    duration_s = duration_s or float(rng.uniform(3.0, 8.0))
    steps, t = [], 0.0
    kinds = list(Kind)
    p = np.asarray(weights, dtype=np.float64) / np.sum(weights)
    while t < duration_s:
        kind = kinds[rng.choice(len(kinds), p=p)]
        rate_hz = rng.uniform(5.0, 30.0)
        for _ in range(1 if kind == Kind.BLOCKING else int(rng.integers(1, 20))):
            grip = float(rng.random()) if rng.random() < 0.2 else None
            steps.append(Step(t, kind, _step(kind, rng, mount), grip))
            t += 1.0 / rate_hz
    return Case(seed, tuple(steps), random_faults(rng, duration_s), duration_s)


# The return into reach: the right arm holds ``HOLD_XYZ``, gets targets at ``FAR_XYZ``, which it cannot reach, then
# ``RETURN_XYZ``, about 0.8 rad of joint 1 from the held joints. Each point is in the base frame, with the grip down.
HOLD_XYZ = (0.35, -0.15, 0.12)
FAR_XYZ = (0.95, 0.0, 0.15)
RETURN_XYZ = (0.35, 0.15, 0.12)
# The return into reach by a turn: targets at ``HOLD_XYZ`` with the grip down, turned about the vertical by each angle.
# Joint 6 holds the first turn near the end of its range. No posture reaches the second. Joint 6 reaches the third
# only the long way round.
HOLD_TURN_RAD, FAR_TURN_RAD, RETURN_TURN_RAD = -0.75, -2.0, -3.0
# How far past its range a joint target of a policy takes joint 1
PAST_RANGE_RAD = 0.3


def grip_down(xyz: tuple[float, float, float], turn_rad: float = 0.0) -> geom.Transform3D:
    """The pose at ``xyz`` in the base frame of the right arm, with the grip down and turned by ``turn_rad`` about the
    vertical."""
    down = geom.Rotation.from_euler([0.0, 0.0, turn_rad]) * geom.Rotation.from_euler([np.pi, 0.0, 0.0])
    return geom.Transform3D(np.array(xyz), down)


def _streamed_case(
    timing: reach_return.Timing, held: command.CommandType, far: command.CommandType, back: command.CommandType
) -> Case:
    steps = tuple(
        Step(t, Kind.JOINTS if isinstance(cmd, command.JointPosition) else Kind.POSE, cmd)
        for t, cmd in timing.stream(held, far, back)
    )
    return Case(0, steps, Faults(), timing.duration_s)


def reach_return_case(
    hold_s: float = 2.0, refused_s: float = 3.0, return_s: float = 2.0, rate_hz: float = 30.0
) -> Case:
    """Pose targets at ``rate_hz``: ``HOLD_XYZ`` for ``hold_s``, ``FAR_XYZ`` for ``refused_s``, then ``RETURN_XYZ``
    for ``return_s``."""
    held, far, back = (
        command.CartesianPosition(RIGHT_MOUNT * grip_down(xyz)) for xyz in (HOLD_XYZ, FAR_XYZ, RETURN_XYZ)
    )
    return _streamed_case(reach_return.Timing(hold_s, refused_s, return_s, rate_hz), held, far, back)


def turn_return_case(timing: reach_return.Timing) -> Case:
    """Pose targets at ``HOLD_XYZ``: turned by ``HOLD_TURN_RAD``, by ``FAR_TURN_RAD``, then by ``RETURN_TURN_RAD``."""
    held, far, back = (
        command.CartesianPosition(RIGHT_MOUNT * grip_down(HOLD_XYZ, turn))
        for turn in (HOLD_TURN_RAD, FAR_TURN_RAD, RETURN_TURN_RAD)
    )
    return _streamed_case(timing, held, far, back)


def return_joints() -> tuple[np.ndarray, np.ndarray]:
    """The joints that put the grip at ``HOLD_XYZ`` and the joints in the same posture at ``RETURN_XYZ``."""
    kin = YamKinematics()
    held = kin.ik(grip_down(HOLD_XYZ), np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]), *JOINT_RANGES.T)
    back = None if held is None else kin.ik(grip_down(RETURN_XYZ), held, *JOINT_RANGES.T)
    if held is None or back is None:
        raise ValueError(f'the right arm reaches no joints at {HOLD_XYZ} or {RETURN_XYZ}')
    return held, back


def joint_return_case(
    timing: reach_return.Timing, far_joint_1_rad: float = JOINT_RANGES[0, 0] - PAST_RANGE_RAD
) -> Case:
    """Joint targets, as a policy with joint output sends them: the joints at ``HOLD_XYZ``, the same joints with joint
    1 at ``far_joint_1_rad``, then the joints at ``RETURN_XYZ``. The default takes joint 1 ``PAST_RANGE_RAD`` under its
    range, away from the other arm."""
    held, back = return_joints()
    far = held.copy()
    far[0] = far_joint_1_rad
    return _streamed_case(timing, *(command.JointPosition(q) for q in (held, far, back)))


class _Run:
    """The driver on its ports, on a mock clock, with ``servo_on`` on its input of that name."""

    def __init__(
        self,
        case: Case,
        world: pimm.World,
        robot_kwargs: dict[str, Any],
        clock: MockClock | None = None,
        servo_on: bool = False,
        make_chain: Callable[[MockClock, Faults, np.random.Generator], FaultyChain] = FaultyChain,
    ):
        self.clock = MockClock() if clock is None else clock
        self.rng = np.random.default_rng(case.seed + 1)
        self.chain = make_chain(self.clock, case.faults, np.random.default_rng(case.seed + 2))
        self.commands = ManualCommandReceiver()
        self.grip = ManualCommandReceiver()
        self.states = RecordingEmitter()
        self.arm_metas = RecordingEmitter()
        self.driver = yam.Robot(connect=lambda channel, sim, compensation: self.chain, **robot_kwargs)
        self.driver.commands._bind(self.commands)
        self.driver.target_grip._bind(self.grip)
        self.driver.idle_park_on._bind(ManualCommandReceiver())
        self.power_off = ManualCommandReceiver()
        self.driver.power_off._bind(self.power_off)
        servo = ManualCommandReceiver()
        servo.push(servo_on)
        self.driver.servo_on._bind(servo)
        self.driver.gripper_force_cap_n._bind(ManualCommandReceiver())
        self.driver.state._bind(self.states, clock=self.clock)
        self.driver.arm_meta._bind(self.arm_metas, clock=self.clock)
        for port in (self.driver.grip, self.driver.robot_meta):
            port._bind(RecordingEmitter(), clock=self.clock)
        self.caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](self.driver)
        wire_call(world, self.caller, self.driver.sync_move)
        self.bounds_caller: pimm.calls.ControlSystemCaller[sk.Box | None, str | None] = pimm.calls.ControlSystemCaller(
            self.driver
        )
        wire_call(world, self.bounds_caller, self.driver.set_bounds)
        self.stop = StopFlag()
        self.loop = self.driver.run(self.stop, self.clock)
        self.faults = case.faults

        self.ended = False

    def wait(self) -> float:
        """Run the driver to its next sleep, and return how long it sleeps, late ticks counted. Mark the run ``ended``
        when the driver returns."""
        try:
            wait = next(self.loop)
        except StopIteration:
            self.ended = True
            return 0.0
        if not isinstance(wait, pimm.Sleep):
            return 0.0
        if self.rng.random() >= self.faults.late_tick_rate:
            return wait.seconds
        if self.faults.late_tick_max_s is None:
            return wait.seconds + self.faults.late_tick_s
        return wait.seconds + float(self.rng.uniform(self.faults.late_tick_s, self.faults.late_tick_max_s))

    def tick(self) -> None:
        """Run the driver to its next sleep, and advance the clock past it."""
        self.clock.advance(self.wait())

    def run_for(self, seconds: float, until: Callable[[], bool] = lambda: False) -> None:
        """Tick for up to ``seconds`` of the mock clock, until ``until`` holds or the run ends."""
        deadline = self.clock.now() + seconds
        while not self.ended and not until() and self.clock.now() < deadline:
            self.tick()

    @staticmethod
    def _busy(state: State | DeviceFault) -> bool:
        return isinstance(state, State) and state.status == RobotStatus.BUSY

    def settled(self) -> bool:
        """Whether the driver reports a state that is not busy: a ready arm, or a fault."""
        return bool(self.states.emitted) and not self._busy(self.states.emitted[-1][1])

    def ready(self) -> None:
        """Tick up to 30 s until the driver ``settled``."""
        self.run_for(30.0, until=self.settled)

    def set_bounds(self, box: 'sk.Box | None') -> pimm.calls.Answer[str | None]:
        """Send ``box`` through ``set_bounds``, and tick up to 1 s for the answer."""
        answer = self.bounds_caller(box)
        self.run_for(1.0, until=answer.done)
        return answer

    def apply(self, step: Step) -> MoveStatus | Exception | None:
        """Send ``step`` to the driver; a blocking step waits up to 10 s and gives the answer."""
        if step.grip is not None:
            self.grip.push(step.grip)
        if step.kind != Kind.BLOCKING:
            self.commands.push(step.cmd)
            return None
        answer = self.caller(step.cmd)
        self.run_for(10.0, until=answer.done)
        if not answer.done():
            return TimeoutError('no answer')
        # rules-allow: swallowed-error — a refused move is an outcome of the case, which the trace keeps
        try:
            return answer.result()
        except Exception as exc:
            return exc


P = ParamSpec('P')
T = TypeVar('T')


def collect_after(run: Callable[P, T]) -> Callable[P, T]:
    """Free the driver of each run at once. The driver and its ports form reference cycles that hold MuJoCo models,
    and the garbage collector frees a cycle in a large process too late: the models fill the memory first. The objects
    from before the run stay out of the collection, which would scan the whole test process each time."""

    @functools.wraps(run)
    @pimm.World._heap_out_of_collections()
    def collected(*args: P.args, **kwargs: P.kwargs) -> T:
        result = run(*args, **kwargs)
        gc.collect()
        return result

    return collected


@collect_after
def run_case(
    case: Case,
    servo_on: bool = False,
    bounds: 'sk.Box | None' = None,
    make_chain: Callable[[MockClock, Faults, np.random.Generator], FaultyChain] = FaultyChain,
    park: bool = True,
    **robot_kwargs: Any,
) -> Trace:
    """Run ``case`` through a ``yam.Robot`` built with ``robot_kwargs`` on the chain of ``make_chain``, with its
    ``servo_on`` input at ``servo_on``, then stop the driver, which parks the arm. Without ``park`` the run ends with
    the case, and the trace holds no parking move.

    A ``set_bounds`` call gives the arm ``bounds``, where it is not None, at rest after the start move.
    """
    answers: list[MoveStatus | Exception] = []
    with pimm.World() as world:
        run = _Run(case, world, robot_kwargs, servo_on=servo_on, make_chain=make_chain)
        run.ready()
        if bounds is not None:
            run.run_for(BOUNDS_AT_REST_S)
            run.set_bounds(bounds).result()
        start = run.clock.now()
        if case.faults.stop_at_s is not None:
            run.chain.stop_at = start + case.faults.stop_at_s
        pending = list(case.steps)
        while not run.ended and run.clock.now() - start < case.duration_s:
            while pending and pending[0].at_s <= run.clock.now() - start:
                answer = run.apply(pending.pop(0))
                if answer is not None:
                    answers.append(answer)
            run.tick()
        if park:
            run.stop.stopped = True
            run.run_for(60.0)
    chain = run.chain
    states = [state for _, state in run.states.emitted if isinstance(state, State)]
    guard = states[-1].guard if states else None
    arm_meta = run.arm_metas.emitted[-1][1] if run.arm_metas.emitted else None
    times, sent, where = np.array(chain.times), np.array(chain.sent), np.array(chain.where)
    return Trace(case, times, sent, where, start, answers, guard, arm_meta)


@dataclass(frozen=True)
class JointMotion:
    """The commanded joints between ticks: the time from the case start, and the largest speed and acceleration over
    the joints."""

    times: np.ndarray
    speed_rad_s: np.ndarray
    accel_rad_s2: np.ndarray


def commanded_motion(trace: Trace, from_s: float) -> JointMotion:
    """The motion of the joints that the driver sent from ``from_s`` after the case start to the case end."""
    t = trace.times - trace.start_s
    inside = (t >= from_s) & (t <= trace.case.duration_s)
    t, q = t[inside], trace.sent[inside, :6]
    velocity = np.diff(q, axis=0) / np.diff(t)[:, None]
    accel = np.diff(velocity, axis=0) / np.diff(t)[1:, None]
    return JointMotion(t[2:], np.max(np.abs(velocity[1:]), axis=1), np.max(np.abs(accel), axis=1))


def judge_trace(trace: Trace, model: MenagerieYam, sides: tuple[HalfSpace, ...] = RIGHT_ARM_SIDES) -> Verdict:
    """Judge where the arm was and where the driver sent it, at each command of ``trace``."""
    verdict = judge(model, sides, trace.times, trace.where[:, :6], trace.where[:, 6], Source.ARM)
    return judge(model, sides, trace.times, trace.sent[:, :6], trace.sent[:, 6], Source.SENT, verdict=verdict)


# How much deeper than the joints sent before a part may go past a side, in m: the rounding of the judge
DEEPER_TOLERANCE_M = 1e-6


def sent_passes(trace: Trace, model: MenagerieYam, sides: tuple[HalfSpace, ...] = RIGHT_ARM_SIDES) -> list[Nearest]:
    """Each command of ``trace`` whose joints take a part past a side, or deeper past it than the joints sent before,
    at the opening of that command. The guard does not limit the gripper itself, so a command that holds the joints and
    opens the gripper can put a finger past a side: such a command is not a pass of the joints."""
    passes = []
    after, measured_opening = np.zeros((len(model.parts), len(sides))), None
    for i, (q, opening) in enumerate(zip(trace.sent[:, :6], trace.sent[:, 6], strict=True)):
        before = after
        if i > 0:
            if np.array_equal(q, trace.sent[i - 1, :6]):
                continue
            if opening != measured_opening:
                before = model.side_distances(trace.sent[i - 1, :6], float(opening), sides)
        after, measured_opening = model.side_distances(q, float(opening), sides), opening
        deeper = after < np.minimum(before, 0.0) - DEEPER_TOLERANCE_M
        for part, side in zip(*np.nonzero(deeper), strict=True):
            passes.append(
                Nearest(sides[side].name, float(after[part, side]), model.parts[part].body, trace.times[i], Source.SENT)
            )
    return passes


@dataclass(frozen=True)
class Summary:
    """What the judge found in one case."""

    seed: int
    guard: bool
    samples: int
    contacts_sent: int  # the samples past a side at the joints that the driver sent
    contacts_arm: int  # the samples past a side where the arm was
    nearest: dict[str, Nearest]  # by side name


def guard_box() -> 'sk.Box':
    """The sides of the right arm as the box of the YAM guard, with the YAM clearances: the mid plane is a virtual side,
    the desk a surface."""
    import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    return yam_box([
        sk.Side(name=s.name, kind='virtual' if s is MID_PLANE else 'surface', n=s.normal, d=s.offset)
        for s in RIGHT_ARM_SIDES
    ])


def summary(seed: int, guard: bool) -> Summary:
    """Run and judge the case of ``seed``, with the YAM guard when ``guard``."""
    trace = run_case(random_case(seed), base_pose=RIGHT_MOUNT, box=guard_box() if guard else None)
    verdict = judge_trace(trace, MenagerieYam(RIGHT_MOUNT))
    return Summary(
        seed=seed,
        guard=guard,
        samples=len(trace.times),
        contacts_sent=sum(c.source is Source.SENT for c in verdict.contacts),
        contacts_arm=sum(c.source is Source.ARM for c in verdict.contacts),
        nearest=verdict.nearest,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Run random cases through the YAM driver and judge them.')
    parser.add_argument('--cases', type=int, default=100)
    parser.add_argument('--first-seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--guard', action='store_true', help='run the YAM guard with the sides of the harness')
    parser.add_argument('--out', type=Path, help='write one JSON line per case to this file')
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)  # a case refuses commands and loses its chain by design
    seeds = range(args.first_seed, args.first_seed + args.cases)
    with multiprocessing.Pool(args.workers) as pool:
        rows = pool.map(functools.partial(summary, guard=args.guard), seeds)
    if args.out:
        with open(args.out, 'w') as out:
            out.writelines(json.dumps(dataclasses.asdict(row)) + '\n' for row in rows)
    hit = [r for r in rows if r.contacts_arm or r.contacts_sent]
    print(f'{len(rows)} cases, {len(hit)} with a contact')
    for side in (s.name for s in RIGHT_ARM_SIDES):
        least = min(rows, key=lambda r: r.nearest[side].distance)
        print(f'{side}: least {least.nearest[side].distance * 1e3:.1f} mm, seed {least.seed}')


if __name__ == '__main__':
    main()
