"""The servo of a streamed Cartesian target: the shared core that moves an arm toward a stream of poses.

Each tick of the loop of the arm runs one ``Servo.step``. The step clamps the newest target to the reach of the arm and
to a lead cap from the pose of the IK state. It takes one differential IK step (a mink QP) from the IK state toward that
target, and samples a Ruckig plan from the state sent last toward the IK state. After a step that the driver changed,
it steps toward the straight joint line to the IK state instead. The IK moves the joints continuously, so the arm keeps
the posture it starts in. ``ServoTuning.hold_after_s`` after the last target the IK stops, and the arm comes to rest on
the IK state.

The driver keeps its guards: ``step`` takes a guard of the joint goal, and ``record_sent`` gets the joints that the
guards of the driver let through.
"""

import enum
import logging
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import mink
import mujoco as mj
import numpy as np
import ruckig

from positronic import geom

from .motion import Motion

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Reach:
    """Where a streamed target may lie in the arm-base frame: its wrist point within ``radius_m`` of ``center``. The
    site lies at ``wrist_offset`` from the wrist point, in the site frame."""

    center: np.ndarray
    radius_m: float
    wrist_offset: np.ndarray


@dataclass(frozen=True)
class ServoModel:
    """What an arm adapter gives the servo. ``model`` has the arm joints only, in the order of the driver, each with the
    range that the driver sends. ``tick_s`` is the shortest tick of the loop of the driver. A tick later than
    ``stall_after_s`` is a stall: the arm held the joints sent, so the plan starts again from rest there."""

    model: mj.MjModel
    site: str
    motion: Motion
    reach: Reach
    tick_s: float
    stall_after_s: float

    @property
    def lower(self) -> np.ndarray:
        return self.model.jnt_range[:, 0]

    @property
    def upper(self) -> np.ndarray:
        return self.model.jnt_range[:, 1]


@dataclass(frozen=True)
class ServoTuning:
    """How the servo follows a stream.

    The target of one IK step lies at most ``lead_m`` and ``lead_rad`` ahead of the pose of the IK state, and its wrist
    point lies on the line to the wrist point of the streamed target. In the IK, a turn of 1 rad about the tool axis
    (the z axis of the site) weighs as ``turn_cost_m_per_rad`` m, and a tilt of the tool axis by 1 rad weighs as
    ``tilt_cost_m_per_rad`` m. So the IK gives up the turn about the tool axis first, then the tilt, then the point.
    The IK state moves a joint no faster than ``ik_speed_rad_s`` and keeps each joint ``limit_margin_rad`` inside its
    range.
    """

    lead_m: float = 0.02
    lead_rad: float = float(np.radians(20.0))
    hold_after_s: float = 0.3
    turn_cost_m_per_rad: float = 0.05
    tilt_cost_m_per_rad: float = 0.1
    posture_cost: float = 1e-3
    limit_margin_rad: float = 0.05
    ik_speed_rad_s: float = 30.0
    damping: float = 1e-3
    # The IK state is near a singular pose where the smallest singular value of its Jacobian, weighted as in the IK,
    # is below this
    singular_m: float = 0.015


class Limit(enum.Flag):
    """What holds the arm back from the streamed target in a tick."""

    NONE = 0
    OUT_OF_REACH = enum.auto()  # the target lies past the reach of the arm
    LEAD_CAPPED = enum.auto()  # the target leads the IK state by more than the cap
    JOINT_LIMIT = enum.auto()  # a joint of the IK state is at its limit
    SINGULAR = enum.auto()  # the IK state is near a singular pose
    HELD = enum.auto()  # the stream stopped, so the IK does not step


@dataclass(frozen=True)
class ServoOutput:
    """The joints to send, their speed and acceleration, the joint goal, the limits of this tick, the time in s of the
    plan that the step covers, and whether the step follows a stall, so that it starts from rest."""

    q: np.ndarray
    dq: np.ndarray
    ddq: np.ndarray
    goal: np.ndarray
    limits: Limit
    elapsed: float
    stalled: bool


@dataclass(frozen=True)
class _Sent:
    """The output state that the arm was sent last, when, and whether the driver changed the step to it."""

    q: np.ndarray
    dq: np.ndarray
    ddq: np.ndarray
    at: float
    changed: bool = False


class Servo:
    """Moves one arm toward a stream of arm-base poses, one tick at a time."""

    _SOLVER = 'daqp'
    # A joint state part below this is zero: Ruckig finds no plan for some states of residues near 1e-14
    _TINY = 1e-9
    # The float error of a step that the driver sends unchanged, in rad
    _SEND_ROUNDING_RAD = 1e-7
    # The usual tick is the median of this many ticks, so fewer than half of them can be slow without a longer step
    _USUAL_TICK_OF = 15

    def _turn_weights(self) -> np.ndarray:
        """The IK weight of a turn about each axis of the site frame: x and y tilt the tool axis, z turns about it."""
        tuning = self.tuning
        return np.array([tuning.tilt_cost_m_per_rad, tuning.tilt_cost_m_per_rad, tuning.turn_cost_m_per_rad])

    def __init__(self, arm: ServoModel, tuning: ServoTuning):
        self.arm, self.tuning = arm, tuning
        model = arm.model
        self._dofs = model.nv
        self._config = mink.Configuration(model)
        self._frame = mink.FrameTask(
            arm.site, 'site', position_cost=1.0, orientation_cost=self._turn_weights(), lm_damping=1.0
        )
        self._posture = mink.PostureTask(model, cost=tuning.posture_cost)
        names = [model.joint(i).name for i in range(model.njnt)]
        self._limits: list[mink.Limit] = [
            mink.ConfigurationLimit(model, min_distance_from_limits=tuning.limit_margin_rad),
            mink.VelocityLimit(model, dict.fromkeys(names, tuning.ik_speed_rad_s)),
        ]
        self._site = model.site(arm.site).id
        self._jacobian = np.empty((6, model.nv))
        self._weights = np.concatenate([np.ones(3), self._turn_weights()])[:, None]
        self._otg = ruckig.Ruckig(self._dofs)
        self._input = ruckig.InputParameter(self._dofs)
        self._input.max_velocity = arm.motion.speed.tolist()
        self._input.max_acceleration = arm.motion.accel.tolist()
        self._input.max_jerk = arm.motion.jerk.tolist()
        self._input.target_velocity = [0.0] * self._dofs
        self._input.target_acceleration = [0.0] * self._dofs
        self._trajectory = ruckig.Trajectory(self._dofs)
        self._sent: _Sent | None = None  # None until the servo starts
        self._ticks = deque([arm.tick_s] * self._USUAL_TICK_OF, maxlen=self._USUAL_TICK_OF)  # the last ticks, in s
        self._longest_step_s = arm.tick_s
        self._ik = np.zeros(self._dofs)
        self._target: geom.Transform3D | None = None  # None until the stream sends a target
        self._aimed_at = -np.inf  # when the stream last sent a target, new or repeated

    def start(self, q: np.ndarray, now: float, speed: np.ndarray | None = None) -> None:
        """Start the servo at the joints ``q`` that the arm was sent last, at the joint ``speed``, or at rest."""
        q = np.array(q, dtype=np.float64)
        zeros = np.zeros(self._dofs)
        speed = zeros if speed is None else np.clip(speed, -self.arm.motion.speed, self.arm.motion.speed)
        self._sent = _Sent(q.copy(), speed, zeros, now)
        self._ik = q.copy()
        self._posture.set_target(q)
        self._target, self._aimed_at = None, -np.inf

    @property
    def speed(self) -> np.ndarray:
        """The joint speed of the plan at the joints sent last, after the guards of the driver cut the step."""
        if self._sent is None:
            raise RuntimeError('the servo has not started')
        return self._sent.dq

    def aim(self, target: geom.Transform3D, now: float) -> None:
        """Take a streamed target, in the arm-base frame."""
        self._target, self._aimed_at = target, now

    def fk(self, q: np.ndarray) -> geom.Transform3D:
        """The pose of the site at the joints ``q``, in the arm-base frame."""
        self._config.update(q)
        pose = self._config.get_transform_frame_to_world(self.arm.site, 'site')
        return geom.Transform3D(pose.translation(), geom.Rotation.from_rotation_matrix(pose.rotation().as_matrix()))

    def _clamped(self, target: geom.Transform3D, ik_pose: geom.Transform3D) -> tuple[geom.Transform3D, Limit]:
        """``target`` within the reach, and within the lead cap of ``ik_pose``, the pose of the IK state."""
        limits = Limit.NONE
        reach = self.arm.reach
        wrist = target.translation - target.rotation.as_rotation_matrix @ reach.wrist_offset
        out = wrist - reach.center
        if (far := float(np.linalg.norm(out))) > reach.radius_m:
            wrist, limits = reach.center + out * (reach.radius_m / far), limits | Limit.OUT_OF_REACH
        ik_wrist = ik_pose.translation - ik_pose.rotation.as_rotation_matrix @ reach.wrist_offset
        turn = (ik_pose.rotation.inv * target.rotation).angle
        # The site moves by the shift of the wrist plus the arc of the offset at most
        ahead = float(np.linalg.norm(wrist - ik_wrist)) + turn * float(np.linalg.norm(reach.wrist_offset))
        # One fraction for the shift and the turn keeps their ratio, so the IK settles where the weighted error is least
        fraction = min(1.0, self.tuning.lead_m / max(ahead, 1e-12), self.tuning.lead_rad / max(turn, 1e-12))
        if fraction < 1.0:
            rotation, limits = ik_pose.rotation.interpolate(target.rotation, fraction), limits | Limit.LEAD_CAPPED
            # The wrist stays on the line between two wrist points in the reach, so it stays in the reach
            wrist = ik_wrist + fraction * (wrist - ik_wrist)
        else:
            rotation = target.rotation
        return geom.Transform3D(wrist + rotation.as_rotation_matrix @ reach.wrist_offset, rotation), limits

    def _smallest_singular_value(self, q: np.ndarray) -> float:
        """The smallest singular value of the Jacobian of the site at ``q``, with the turn rows in the site frame,
        weighted as in the IK."""
        config = self._config
        config.update(q)
        mj.mj_jacSite(config.model, config.data, self._jacobian[:3], self._jacobian[3:], self._site)
        local = self._jacobian.copy()
        local[3:] = config.data.site_xmat[self._site].reshape(3, 3).T @ self._jacobian[3:]
        return float(np.linalg.svd(self._weights * local, compute_uv=False)[-1])

    def _ik_step(self, target: geom.Transform3D, dt: float) -> Limit:
        """Take one QP step of the IK state toward ``target``, and return the limits of the new IK state."""
        config = self._config
        config.update(self._ik)
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = target.rotation.as_rotation_matrix, target.translation
        self._frame.set_target(mink.SE3.from_matrix(matrix))
        # The speed limit of the IK lets a joint in the limit margin step out of it in one step
        dt = max(dt, self.tuning.limit_margin_rad / self.tuning.ik_speed_rad_s)
        velocity = mink.solve_ik(
            config, [self._frame, self._posture], dt, self._SOLVER, damping=self.tuning.damping, limits=self._limits
        )
        self._ik = np.clip(self._ik + velocity * dt, self.arm.lower, self.arm.upper)
        limits = Limit.NONE
        margin = self.tuning.limit_margin_rad + 1e-3
        if np.any((self._ik <= self.arm.lower + margin) | (self._ik >= self.arm.upper - margin)):
            limits |= Limit.JOINT_LIMIT
        if self._smallest_singular_value(self._ik) < self.tuning.singular_m:
            limits |= Limit.SINGULAR
        return limits

    def _range_brake(
        self, sent: _Sent, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Brake at the acceleration limit each joint that cannot stop inside its range, and stop a joint at its limit:
        Ruckig Community takes no position limits."""
        accel, lower, upper = self.arm.motion.accel, self.arm.lower, self.arm.upper
        stop_up = np.sqrt(2 * accel * np.maximum(upper - q, 0.0))
        stop_down = np.sqrt(2 * accel * np.maximum(q - lower, 0.0))
        over = (dq > stop_up) | (dq < -stop_down) | (q > upper) | (q < lower)
        if not np.any(over):
            return q, dq, ddq
        braking = -np.sign(sent.dq) * accel
        slower = sent.dq + braking * dt
        stopped = np.sign(slower) != np.sign(sent.dq)
        braked_dq = np.where(stopped, 0.0, slower)
        braked_q = sent.q + 0.5 * (sent.dq + braked_dq) * dt
        at_rest = stopped | (braked_q >= upper) | (braked_q <= lower)
        braked_q = np.clip(braked_q, lower, upper)
        braked_dq = np.where(at_rest, 0.0, braked_dq)
        braked_ddq = np.where(at_rest, 0.0, braking)
        return np.where(over, braked_q, q), np.where(over, braked_dq, dq), np.where(over, braked_ddq, ddq)

    def _toward_zero_acceleration(
        self, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The state ``dt`` after ``q``, ``dq`` and ``ddq``, with the acceleration of each joint moved toward zero at
        the jerk limit."""
        limit = self.arm.motion.jerk
        jerk = -np.sign(ddq) * limit
        t = np.minimum(np.abs(ddq) / limit, dt)
        end_dq = dq + ddq * t + jerk * t**2 / 2
        end_q = q + dq * t + ddq * t**2 / 2 + jerk * t**3 / 6 + end_dq * (dt - t)
        return end_q, end_dq, np.where(t < dt, 0.0, ddq + jerk * t)

    def _line_step(self, sent: _Sent, goal: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The state ``dt`` after ``sent`` on the way to the straight joint line to rest at ``goal``. One fraction of
        the change to the joint speeds of that line keeps the acceleration limit of each joint, and an acceleration
        grows by the jerk limit at most."""
        motion, turn = self.arm.motion, goal - sent.q
        far = np.maximum(np.abs(turn), self._TINY)
        # The speed of each joint that still stops at the goal within the acceleration limit, and within the jerk limit
        stops = np.minimum(2 * far / (dt + np.sqrt(dt**2 + 2 * far / motion.accel)), np.cbrt(motion.jerk * far**2))
        change = turn * np.min(np.minimum(motion.speed, stops) / far) - sent.dq
        most = np.minimum(motion.accel, np.abs(sent.ddq) + motion.jerk * dt) * dt
        change *= min(1.0, float(np.min(most / np.maximum(np.abs(change), self._TINY))))
        return sent.q + (sent.dq + change / 2) * dt, sent.dq + change, change / dt

    def _plan(self, sent: _Sent, goal: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The state ``dt`` after ``sent`` on the way to rest at ``goal``, braked inside the joint range: a sample of a
        Ruckig plan, or a ``_line_step`` after a step that the driver changed. Ruckig plans each joint alone. At the
        side of a box, joints that all speed up at their limits can push the hand only into the side, and a guard that
        takes that part off each step leaves no motion along the side."""
        dq, ddq = (np.where(np.abs(x) < self._TINY, 0.0, x) for x in (sent.dq, sent.ddq))
        goal = np.where(np.abs(goal - sent.q) < self._TINY, sent.q, goal)
        if not (np.any(goal != sent.q) or np.any(dq) or np.any(ddq)):
            return sent.q, dq, ddq
        if sent.changed:
            return self._range_brake(sent, *self._line_step(sent, goal, dt), dt)
        inp = self._input
        inp.current_position, inp.current_velocity = sent.q.tolist(), dq.tolist()
        inp.current_acceleration = ddq.tolist()
        inp.target_position = goal.tolist()
        try:
            result = self._otg.calculate(inp, self._trajectory)
        except ruckig.RuckigError as error:
            # Ruckig Community finds no plan from some valid states with an acceleration, near the end of a stop.
            # The move toward zero acceleration keeps the motion limits, and the next tick plans again.
            if not np.any(ddq):
                raise
            logger.error(
                'Ruckig found no plan from the joints %s at the speed %s and the acceleration %s (%s); the '
                'acceleration moves toward zero at the jerk limit',
                sent.q,
                dq,
                ddq,
                error,
            )
            return self._range_brake(sent, *self._toward_zero_acceleration(sent.q, dq, ddq, dt), dt)
        if result not in (ruckig.Result.Working, ruckig.Result.Finished):
            raise RuntimeError(f'Ruckig found no plan: {result}')
        q, dq, ddq = (np.asarray(v, dtype=np.float64) for v in self._trajectory.at_time(dt))
        return self._range_brake(sent, q, dq, ddq, dt)

    def step(self, now: float, guard: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> ServoOutput:
        """One tick: the joints to send now. ``guard`` takes the joints sent last and the joint goal, and gives the
        goal that the guards of the driver let through. The step covers the time since the joints sent, up to the usual
        tick, the median of the last ticks. The driver sends at the end of a tick, so the step after a slow tick goes
        out about one usual tick after the last send, and a step that caught up would pass the motion limits."""
        sent = self._sent
        if sent is None:
            raise RuntimeError('the servo has not started')
        stalled = now - sent.at > self.arm.stall_after_s
        if stalled:
            rest = np.zeros(self._dofs)
            sent = self._sent = _Sent(sent.q, rest, rest, sent.at)
        dt = min(now - sent.at, self._longest_step_s)
        if self._target is None or now - self._aimed_at > self.tuning.hold_after_s:
            limits = Limit.HELD
        else:
            target, limits = self._clamped(self._target, self.fk(self._ik))
            limits |= self._ik_step(target, dt)
        goal = self._ik if guard is None else guard(sent.q, self._ik)
        q, dq, ddq = self._plan(sent, goal, dt) if dt > 0 else (sent.q, sent.dq, sent.ddq)
        return ServoOutput(q, dq, ddq, goal, limits, dt, stalled)

    def _state_at(
        self, sent: _Sent, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray, taken: np.ndarray, elapsed: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The speed and acceleration at the joints ``taken`` in place of ``q``, of the speed ``dq`` and the
        acceleration ``ddq``, ``elapsed`` s after ``sent``. The speed of a changed joint changes by the mean speed that
        the change took off the step, and the acceleration stays; the joint rests where that speed turns back against
        the step. The next step then changes the mean speed of the step taken by no more than the acceleration limit
        allows."""
        cut = taken != q
        if elapsed > 0:
            top = self.arm.motion.speed
            speed = np.clip(dq + (taken - q) / elapsed, -top, top)
            rest = cut & (speed * (taken - sent.q) <= 0)
        else:
            speed, rest = dq, cut
        return np.where(rest, 0.0, speed), np.where(rest, 0.0, ddq)

    def _next_longest_step_s(self, dq: np.ndarray) -> float:
        """The longest step that keeps the acceleration limit after a step at the joint speeds ``dq``, up to the usual
        tick.

        In ticks of ``usual`` s, a step of ``u`` s of the plan at the speed v moves the arm at the speed v * u / usual.
        When ``u`` grows to ``u2``, that speed changes by v * (u2 - u) / usual, and by the acceleration of the plan
        times u2**2 / usual at most. The sum stays within the limit times ``usual`` for u2**2 + k * u2 <= usual**2 +
        k * u, where k is v over the acceleration limit."""
        usual = max(self.arm.tick_s, float(np.median(self._ticks)))
        longest = self._longest_step_s
        if usual <= longest:
            return usual
        k = float(np.max(np.abs(dq) / self.arm.motion.accel))
        return min(usual, (math.sqrt(k**2 + 4 * (usual**2 + k * longest)) - k) / 2)

    def record_sent(self, q: np.ndarray, out: ServoOutput, now: float) -> None:
        """Keep the joints ``q`` that the arm was sent for ``out``; a joint that a guard of the driver changed goes on
        at the state that ``_state_at`` gives."""
        q = np.asarray(q, dtype=np.float64)
        sent = self._sent
        if sent is None:
            raise RuntimeError('the servo has not started')
        dq, ddq = self._state_at(sent, out.q, out.dq, out.ddq, q, out.elapsed)
        if now > sent.at and not out.stalled:
            self._ticks.append(now - sent.at)
            self._longest_step_s = self._next_longest_step_s(dq)
        changed = not np.allclose(q, out.q, rtol=0.0, atol=self._SEND_ROUNDING_RAD)
        self._sent = _Sent(q.copy(), dq, ddq, now, changed)
