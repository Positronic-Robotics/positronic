import logging
import os
from collections.abc import Iterator
from typing import Any

import numpy as np

import pimm
from positronic import geom
from positronic.drivers.roboarm import RobotStatus, State, command
from positronic.drivers.roboarm.kinova.api import KinovaAPI
from positronic.drivers.roboarm.kinova.base import JointCompliantController, KinematicsSolver, wrap_joint_angle
from positronic.drivers.utils import CommandReceipt, DriverRun, MoveStatus, log_failure
from positronic.eval import NO_MODEL_ROBOT_META

logger = logging.getLogger(__name__)


def _set_realtime_priority():
    try:
        # Set realtime scheduling priority
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(os.sched_get_priority_max(os.SCHED_FIFO)))
        logger.info('Successfully set realtime scheduling priority')
    except (OSError, PermissionError) as e:
        logger.warning(f'Warning: Could not set realtime scheduling priority: {e}')
        logger.warning("Run `sudo setcap 'cap_sys_nice=eip' $(which python3)` to enable this")
        logger.warning('Control loop will run with normal scheduling')


class KinovaState(State, pimm.shared_memory.NumpySMAdapter):
    def __init__(self):
        super().__init__(shape=(7 + 7 + 7 + 1,), dtype=np.float32)

    def instantiation_params(self) -> tuple[Any, ...]:
        return ()

    @property
    def q(self) -> np.ndarray:
        return self.array[:7]

    @property
    def dq(self) -> np.ndarray:
        return self.array[7:14]

    @property
    def ee_pose(self) -> geom.Transform3D:
        return geom.Transform3D(
            translation=self.array[14 : 14 + 3], rotation=geom.Rotation.from_quat(self.array[14 + 3 : 14 + 7])
        )

    @property
    def status(self) -> RobotStatus:
        return RobotStatus(int(self.array[14 + 7]))

    def encode(self, q, dq, ee_pose, status: RobotStatus):
        self.array[:7] = q
        self.array[7:14] = dq
        self.array[14 : 14 + 3] = ee_pose.translation
        self.array[14 + 3 : 14 + 7] = ee_pose.rotation.as_quat
        self.array[14 + 7] = status.value


class _Arm(DriverRun[command.CommandType]):
    """The arm the driver drives: the API it commands current through, and the controller that decides it.

    Torque-controlled, so the arm only travels while the loop steps it and cannot be held for a move.
    """

    # Radians; the arm reports joints but no goal, so arrival is judged from the joints it reads
    _ARRIVED_TOL = 0.02
    # On top of the travel itself: the controller ramps in and out of its speed cap, and the arm settles late
    _MOVE_GRACE_S = 3.0
    # Per actuator: the controller decides a torque, the API takes the current that produces it
    _TORQUE_CONSTANT = np.array([11.0, 11.0, 11.0, 11.0, 7.6, 7.6, 7.6])

    def __init__(
        self,
        api: KinovaAPI,
        sync_move: pimm.calls.ControlSystemHandler[command.CommandType, MoveStatus],
        async_move: pimm.SignalReceiver[command.CommandType],
        out: pimm.SignalEmitter[KinovaState],
        dynamics_factor: float,
        should_stop: pimm.SignalReceiver,
        clock: pimm.Clock,
    ):
        super().__init__(sync_move, async_move, should_stop, clock, hz=1000)
        actuators = api.actuator_count
        assert actuators is not None, 'the arm counts its actuators on connect, and this one is not connected'
        self.api = api
        self.out = out
        self.state = KinovaState()
        self.solver = KinematicsSolver()
        self.controller = JointCompliantController(actuator_count=actuators, relative_dynamics_factor=dynamics_factor)
        self._current = np.zeros(actuators, dtype=np.float32)
        # Read here rather than left empty: every setpoint below is solved from where the arm is now
        self.q, self.dq, self.tau = api.apply_current_command(None)
        self.controller.compute_torque(self.q, self.dq, self.tau)

    def settle(self) -> None:
        """Judge a move in flight against the joints the arm reads."""
        if not self.moves.active:
            return
        # The actuators report 0..2pi, so a move across the boundary reads a turn from its target
        # until the reading is put on the same branch the controller tracks.
        settled = self.moves.settle(wrap_joint_angle(self.q, self.moves.target), self.clock.now())
        if settled is MoveStatus.GAVE_UP:
            # Leaving the controller on the target the arm stopped short of would resume the move
            # once whatever blocked it goes away, long after its asker was told it failed.
            self.controller.set_target_qpos(self.q)

    def _to_joints(self, cmd: command.CommandType) -> np.ndarray:
        """The joints ``cmd`` asks the arm to hold, solved from the joints it reports now."""
        # `JointCompliantController` is a compliance law, not a position servo: `PositionControl` would pin
        # a rule the arm does not run.
        # TODO: a joint-only `Impedance` is refused for want of plumbing, not capability: the controller runs
        # at the fixed `K_p`/`K_d` in `base.py` off Ruckig-shaped references; accepting one means feeding
        # `kq`/`kqd` through and stepping the references.
        command.require_native_mode(cmd, 'Kinova')
        match cmd:
            case command.CartesianPosition(pose):
                return self.solver.inverse(pose, self.q)
            case command.CartesianDelta() as delta_cmd:
                target = delta_cmd.apply(self.solver.forward(self.controller.q_s))
                return self.solver.inverse(target, self.q)
            case command.JointPosition(positions):
                return np.array(positions, dtype=np.float32)
            case other:
                raise NotImplementedError(f'Unsupported command {other}')

    def track(self, cmd: command.CommandType) -> None:
        """Put the controller on the setpoint ``cmd`` asks for, with nobody waiting on the arrival."""
        self.controller.set_target_qpos(self._to_joints(cmd))

    def _travel_s(self, target: np.ndarray) -> float:
        """How long the arm may take to reach ``target``, from the speed its controller is capped at."""
        return self._MOVE_GRACE_S + float(np.max(np.abs(target - self.q)) / np.min(self.controller.max_velocity))

    def sync_move(self, call: pimm.calls.Call[command.CommandType, MoveStatus]) -> bool:
        """Put the controller where ``call`` asks; ``settle`` answers it once the arm reads back there.

        Return whether the controller took the target: a malformed command answers ``call`` with its error.
        """
        with pimm.calls.raise_to(call):
            target = self._to_joints(call.request)
            self.controller.set_target_qpos(target)
            # The branch the controller tracks: it wraps the target once, when it is set
            wrapped = wrap_joint_angle(target, self.q)
            self.moves.accept(call, wrapped, self._ARRIVED_TOL, self.clock.now(), self._travel_s(wrapped))
            return True
        return False

    def step(self, receipt: CommandReceipt | None) -> None:
        """Drive one cycle: the controller's torque as current, and what the actuators report back.

        ``receipt`` is of the command whose target the controller took this tick; the current applies it.
        """
        torque = self.controller.compute_torque(self.q, self.dq, self.tau)
        np.divide(torque, self._TORQUE_CONSTANT, out=self._current)
        self.q, self.dq, self.tau = self.api.apply_current_command(self._current)
        if receipt is not None:
            receipt.applied()

    def publish(self) -> None:
        """Ship the arm as it reads now."""
        if self.moves.active:  # the driver owns the arm until the move settles, and reads no command meanwhile
            status = RobotStatus.BUSY
        elif self.moves.errored:  # the controller reports its trajectory, not whether the arm got there
            status = RobotStatus.ERROR
        else:  # a streamed setpoint still in flight is one the arm is tracking, not one it owns
            status = RobotStatus.AVAILABLE
        self.state.encode(self.q, self.dq, self.solver.forward(self.controller.q_s), status)
        self.out.emit(self.state)

    def __enter__(self) -> '_Arm':
        return self

    def __exit__(self, exc_type, exc: BaseException | None, tb) -> None:
        """The loop stepping the arm is what makes it travel, so a stop halts it; answer what was waiting."""
        self.moves.abandon(exc)


class Robot(pimm.ControlSystem):
    def __init__(self, ip: str, relative_dynamics_factor=0.2) -> None:
        # A zero factor caps every joint at zero speed: the arm would never travel and no move could land
        assert 0 < relative_dynamics_factor <= 1, relative_dynamics_factor
        self.ip = ip
        self.relative_dynamics_factor = relative_dynamics_factor
        self.commands = pimm.ControlSystemReceiver[command.CommandType](self)
        self.sync_move = pimm.calls.ControlSystemHandler[command.CommandType, MoveStatus](self)
        self.state = pimm.ControlSystemEmitter[KinovaState](self)
        self.robot_meta = pimm.ControlSystemEmitter(self)

    def _arm(self, api: KinovaAPI, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> _Arm:
        """The arm this run drives, built from the driver's configuration."""
        return _Arm(api, self.sync_move, self.commands, self.state, self.relative_dynamics_factor, should_stop, clock)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Command]:
        _set_realtime_priority()
        with KinovaAPI(self.ip) as api:
            with self._arm(api, should_stop, clock) as arm:
                self.robot_meta.emit(NO_MODEL_ROBOT_META)
                while not should_stop.value:
                    arm.settle()
                    asked = arm.moves.next_request()
                    receipt = arm.moves.take()
                    taken: CommandReceipt | None = None  # the receipt of a target the controller took this tick
                    if isinstance(asked, pimm.calls.Call):
                        if arm.sync_move(asked):
                            taken = receipt
                    elif asked is not None:
                        with log_failure(asked):
                            arm.track(asked)
                            taken = receipt

                    arm.step(taken)
                    arm.publish()
                    arm.moves.answer()  # the state a settled move is answered with is out

                    yield arm.limiter.wait()
