"""The servo of a streamed Cartesian target: the shared core that moves an arm toward a stream of poses.

Each tick of the loop of the arm runs one ``Servo.step``. The step clamps the newest target to the reach of the arm and
to a lead cap from the pose of the IK state. It takes one differential IK step (a mink QP) from the IK state toward that
target, and samples a Ruckig plan from the state sent last toward the IK state. The IK moves the joints continuously,
so the arm keeps the posture it starts in. ``ServoTuning.hold_after_s`` after the last target the IK stops, and the arm
comes to rest on the IK state.

The driver keeps its guards: ``step`` takes a guard of the joint goal, and ``record_sent`` gets the joints that the
guards of the driver let through.
"""

import enum
import logging
from collections.abc import Callable
from dataclasses import dataclass

import mink
import mujoco as mj
import numpy as np
import ruckig

from positronic import geom

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Reach:
    """Where a streamed target may lie in the arm-base frame: its wrist point within ``radius_m`` of ``center``, and
    its site at least ``axis_radius_m`` from the vertical axis of the base. The site lies at ``wrist_offset`` from the
    wrist point, in the site frame."""

    center: np.ndarray
    radius_m: float
    axis_radius_m: float
    wrist_offset: np.ndarray


@dataclass(frozen=True)
class Motion:
    """The speed, acceleration and jerk limit of each joint, in rad/s, rad/s^2 and rad/s^3."""

    speed: np.ndarray
    accel: np.ndarray
    jerk: np.ndarray


@dataclass(frozen=True)
class ServoModel:
    """What an arm adapter gives the servo. ``model`` has the arm joints only, in the order of the driver, each with the
    range that the driver sends."""

    model: mj.MjModel
    site: str
    motion: Motion
    reach: Reach

    @property
    def lower(self) -> np.ndarray:
        return self.model.jnt_range[:, 0]

    @property
    def upper(self) -> np.ndarray:
        return self.model.jnt_range[:, 1]


@dataclass(frozen=True)
class ServoTuning:
    """How the servo follows a stream.

    The target of one IK step lies on the way from the pose of the IK state to the streamed target, at most ``lead_m``
    and ``lead_rad`` ahead. In the IK, a turn of 1 rad about the tool axis (the z axis of the site) weighs as
    ``turn_cost_m_per_rad`` m, and a tilt of the tool axis by 1 rad weighs as ``tilt_cost_m_per_rad`` m. So the IK
    gives up the turn about the tool axis first, then the tilt, then the point. While the target lies past the reach,
    both weigh ``past_reach_rotation_scale`` times as much, so the arm keeps the grip and gives up the point. The IK
    state moves a joint no faster than ``ik_speed_rad_s`` and keeps each joint ``limit_margin_rad`` inside its range. A
    late tick moves the output on by ``max_catch_up_s`` at most.
    """

    lead_m: float = 0.02
    lead_rad: float = float(np.radians(20.0))
    hold_after_s: float = 0.3
    turn_cost_m_per_rad: float = 0.02
    tilt_cost_m_per_rad: float = 0.1
    past_reach_rotation_scale: float = 10.0
    posture_cost: float = 1e-3
    limit_margin_rad: float = 0.05
    ik_speed_rad_s: float = 30.0
    damping: float = 1e-3
    max_catch_up_s: float = 0.1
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
    """The joints to send, their speed and acceleration, the joint goal, and the limits of this tick. ``target`` is the
    pose that the IK stepped toward, in the arm-base frame: the streamed target within the reach and the lead cap, or
    None in a hold."""

    q: np.ndarray
    dq: np.ndarray
    ddq: np.ndarray
    goal: np.ndarray
    limits: Limit
    target: geom.Transform3D | None = None


@dataclass(frozen=True)
class _Sent:
    """The output state that the arm was sent last, and when."""

    q: np.ndarray
    dq: np.ndarray
    ddq: np.ndarray
    at: float


class _AxisLimit(mink.Limit):
    """A QP step moves the site toward the vertical axis of the base by at most ``gain`` of its gap to ``radius``, to
    first order. A site nearer than ``radius`` comes no nearer."""

    def __init__(self, model: mj.MjModel, site: int, radius: float, gain: float):
        self._model, self._site, self._radius, self._gain = model, site, radius, gain
        self._jacobian = np.empty((3, model.nv))

    def compute_qp_inequalities(self, configuration: mink.Configuration, dt: float) -> mink.Constraint:
        del dt  # the bound is on the step
        point = configuration.data.site_xpos[self._site]
        distance = float(np.linalg.norm(point[:2]))
        if distance < 1e-9:
            return mink.Constraint()
        mj.mj_jacSite(self._model, configuration.data, self._jacobian, None, self._site)
        outward = np.array([point[0], point[1], 0.0]) / distance
        gap = max(distance - self._radius, 0.0)
        return mink.Constraint(-(outward @ self._jacobian)[None, :], np.array([self._gain * gap]))


class Servo:
    """Moves one arm toward a stream of arm-base poses, one tick at a time."""

    _SOLVER = 'daqp'
    # A joint state part below this is zero: Ruckig finds no plan for some states of residues near 1e-14
    _TINY = 1e-9
    # The halvings of a step that keep the site off the axis: the step keeps all but 2**-12 of the part that keeps it
    _AXIS_HALVINGS = 12
    # An IK step closes at most this part of the gap of the site to the axis radius
    _AXIS_GAIN = 0.5

    def __init__(self, arm: ServoModel, tuning: ServoTuning):
        self.arm, self.tuning = arm, tuning
        model = arm.model
        self._dofs = model.nv
        self._config = mink.Configuration(model)
        self._frame = mink.FrameTask(
            arm.site, 'site', position_cost=1.0, orientation_cost=self._turn_weights(1.0), lm_damping=1.0
        )
        self._posture = mink.PostureTask(model, cost=tuning.posture_cost)
        names = [model.joint(i).name for i in range(model.njnt)]
        self._limits: list[mink.Limit] = [
            mink.ConfigurationLimit(model, min_distance_from_limits=tuning.limit_margin_rad),
            mink.VelocityLimit(model, dict.fromkeys(names, tuning.ik_speed_rad_s)),
        ]
        self._site = model.site(arm.site).id
        self._limits.append(_AxisLimit(model, self._site, arm.reach.axis_radius_m, self._AXIS_GAIN))
        self._jacobian = np.empty((6, model.nv))
        self._weights = np.concatenate([np.ones(3), self._turn_weights(1.0)])[:, None]
        self._otg = ruckig.Ruckig(self._dofs)
        self._input = ruckig.InputParameter(self._dofs)
        self._input.max_velocity = arm.motion.speed.tolist()
        self._input.max_acceleration = arm.motion.accel.tolist()
        self._input.max_jerk = arm.motion.jerk.tolist()
        self._input.target_velocity = [0.0] * self._dofs
        self._input.target_acceleration = [0.0] * self._dofs
        self._trajectory = ruckig.Trajectory(self._dofs)
        self._sent: _Sent | None = None  # None until the servo starts
        self._ik = np.zeros(self._dofs)
        self._target: geom.Transform3D | None = None  # None until the stream sends a target
        self._aimed_at = -np.inf  # when the stream last sent a target, new or repeated

    def _turn_weights(self, scale: float) -> np.ndarray:
        """The IK weight of a turn about each axis of the site frame: x and y tilt the tool axis, z turns about it."""
        tuning = self.tuning
        return scale * np.array([tuning.tilt_cost_m_per_rad, tuning.tilt_cost_m_per_rad, tuning.turn_cost_m_per_rad])

    def start(self, q: np.ndarray, now: float, speed: np.ndarray | None = None) -> None:
        """Start the servo at the joints ``q`` that the arm was sent last, at the joint ``speed``, or at rest."""
        q = np.array(q, dtype=np.float64)
        zeros = np.zeros(self._dofs)
        speed = zeros if speed is None else np.clip(speed, -self.arm.motion.speed, self.arm.motion.speed)
        self._sent = _Sent(q.copy(), speed, zeros, now)
        self._ik = q.copy()
        self._posture.set_target(q)
        self._target, self._aimed_at = None, -np.inf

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
        p = np.array(target.translation, dtype=np.float64)
        offset = target.rotation.as_rotation_matrix @ reach.wrist_offset
        out = p - offset - reach.center
        if (far := float(np.linalg.norm(out))) > reach.radius_m:
            p, limits = reach.center + out * (reach.radius_m / far) + offset, limits | Limit.OUT_OF_REACH
        if float(np.linalg.norm(p[:2])) < reach.axis_radius_m:
            # Out from the axis on the side of the target, else of the IK pose, else along x
            sides = (p[:2], ik_pose.translation[:2], np.array([1.0, 0.0]))
            side = next(side for side in sides if np.linalg.norm(side) > 1e-6)
            p[:2] = side * (reach.axis_radius_m / float(np.linalg.norm(side)))
            limits |= Limit.OUT_OF_REACH
        clamped = geom.Transform3D(p, target.rotation)
        ahead = float(np.linalg.norm(p - ik_pose.translation))
        turn = (ik_pose.rotation.inv * target.rotation).angle
        # One fraction for the shift and the turn keeps their ratio, so the IK settles where the weighted error is least
        fraction = min(1.0, self.tuning.lead_m / max(ahead, 1e-12), self.tuning.lead_rad / max(turn, 1e-12))
        if fraction < 1.0:
            clamped, limits = ik_pose.interpolate(clamped, fraction), limits | Limit.LEAD_CAPPED
            if float(np.linalg.norm(clamped.translation[:2])) < reach.axis_radius_m:
                lead = self._around_axis(ik_pose.translation, p, clamped.translation)
                clamped = geom.Transform3D(lead, clamped.rotation)
        return clamped, limits

    @staticmethod
    def _around_axis(start: np.ndarray, target: np.ndarray, lead: np.ndarray) -> np.ndarray:
        """The point ``lead`` on the way from ``start`` to ``target``, moved round the axis in place of across it: on
        the circle of ``start`` about the axis, toward the side of ``target``, an arc as long as the level part of the
        lead, at the height of ``lead``. A chord is no longer than its arc, so it is no farther from ``start`` than
        ``lead``, and no nearer to the axis than ``start``."""
        radius = float(np.linalg.norm(start[:2]))
        if radius < 1e-9:
            return lead
        here = float(np.arctan2(start[1], start[0]))
        turn = (float(np.arctan2(target[1], target[0])) - here + np.pi) % (2 * np.pi) - np.pi
        angle = here + np.sign(turn) * min(abs(turn), float(np.linalg.norm(lead[:2] - start[:2])) / radius)
        return np.array([radius * np.cos(angle), radius * np.sin(angle), lead[2]])

    def _off_axis(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """The joints nearest to ``end`` on the line from ``start`` whose site keeps the axis radius of the reach, or
        comes no nearer to the axis than at ``start``."""
        least = min(self.arm.reach.axis_radius_m, self._axis_distance(start))
        if self._axis_distance(end) >= least:
            return end
        low, high = 0.0, 1.0
        for _ in range(self._AXIS_HALVINGS):
            middle = (low + high) / 2
            if self._axis_distance(start + middle * (end - start)) >= least:
                low = middle
            else:
                high = middle
        return start + low * (end - start)

    def _axis_distance(self, q: np.ndarray) -> float:
        """The distance of the site at the joints ``q`` from the vertical axis of the base."""
        return float(np.linalg.norm(self.fk(q).translation[:2]))

    def _ik_step(self, target: geom.Transform3D, dt: float, past_reach: bool) -> Limit:
        """Take one QP step of the IK state toward ``target``, and return the limits of the new IK state."""
        config = self._config
        config.update(self._ik)
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = target.rotation.as_rotation_matrix, target.translation
        self._frame.set_target(mink.SE3.from_matrix(matrix))
        self._frame.set_orientation_cost(
            self._turn_weights(self.tuning.past_reach_rotation_scale if past_reach else 1.0)
        )
        # The speed limit of the IK lets a joint in the limit margin step out of it in one step
        dt = max(dt, self.tuning.limit_margin_rad / self.tuning.ik_speed_rad_s)
        velocity = mink.solve_ik(
            config, [self._frame, self._posture], dt, self._SOLVER, damping=self.tuning.damping, limits=self._limits
        )
        self._ik = self._off_axis(self._ik, np.clip(self._ik + velocity * dt, self.arm.lower, self.arm.upper))
        limits = Limit.NONE
        margin = self.tuning.limit_margin_rad + 1e-3
        if np.any((self._ik <= self.arm.lower + margin) | (self._ik >= self.arm.upper - margin)):
            limits |= Limit.JOINT_LIMIT
        if self._smallest_singular_value(self._ik) < self.tuning.singular_m:
            limits |= Limit.SINGULAR
        return limits

    def _smallest_singular_value(self, q: np.ndarray) -> float:
        """The smallest singular value of the Jacobian of the site at ``q``, with the turn rows in the site frame,
        weighted as in the IK."""
        config = self._config
        config.update(q)
        mj.mj_jacSite(config.model, config.data, self._jacobian[:3], self._jacobian[3:], self._site)
        local = self._jacobian.copy()
        local[3:] = config.data.site_xmat[self._site].reshape(3, 3).T @ self._jacobian[3:]
        return float(np.linalg.svd(self._weights * local, compute_uv=False)[-1])

    def step(self, now: float, guard: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> ServoOutput:
        """One tick: the joints to send now. ``guard`` takes the joints sent last and the joint goal, and gives the
        goal that the guards of the driver let through. The site keeps the axis radius of the reach, or comes no
        nearer to the axis than before, after each part of the step: the clamp, the lead cap, the IK step, the guard,
        and the Ruckig sample with its range brake. A hold runs the last two."""
        sent = self._sent
        if sent is None:
            raise RuntimeError('the servo has not started')
        dt = min(max(now - sent.at, 1e-4), self.tuning.max_catch_up_s)
        if self._target is None or now - self._aimed_at > self.tuning.hold_after_s:
            target, limits = None, Limit.HELD
        else:
            target, limits = self._clamped(self._target, self.fk(self._ik))
            limits |= self._ik_step(target, dt, past_reach=bool(limits & Limit.OUT_OF_REACH))
        goal = self._ik if guard is None else self._off_axis(sent.q, guard(sent.q, self._ik))
        q, dq, ddq = self._plan(sent, goal, dt)
        # A plan between two joint states off the axis can pass near it
        kept = self._off_axis(sent.q, q)
        if np.any(kept != q):
            dq, ddq = self._state_at(sent, q, dq, ddq, kept, dt)
            q, limits = kept, limits | Limit.OUT_OF_REACH
        return ServoOutput(q, dq, ddq, goal, limits, target)

    def _plan(self, sent: _Sent, goal: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample at ``dt`` a Ruckig plan from ``sent`` to rest at ``goal``, braked inside the joint range."""
        dq, ddq = (np.where(np.abs(x) < self._TINY, 0.0, x) for x in (sent.dq, sent.ddq))
        goal = np.where(np.abs(goal - sent.q) < self._TINY, sent.q, goal)
        if not (np.any(goal != sent.q) or np.any(dq) or np.any(ddq)):
            return sent.q, dq, ddq
        inp = self._input
        inp.current_position, inp.current_velocity = sent.q.tolist(), dq.tolist()
        inp.current_acceleration = ddq.tolist()
        inp.target_position = goal.tolist()
        try:
            result = self._otg.calculate(inp, self._trajectory)
        except ruckig.RuckigError:
            # Ruckig finds no plan from some states near the goal; the same state at zero acceleration plans
            logger.warning('Ruckig found no plan from the joints %s; it plans again at zero acceleration', sent.q)
            inp.current_acceleration = [0.0] * self._dofs
            result = self._otg.calculate(inp, self._trajectory)
        if result not in (ruckig.Result.Working, ruckig.Result.Finished):
            raise RuntimeError(f'Ruckig found no plan: {result}')
        q, dq, ddq = (np.asarray(v, dtype=np.float64) for v in self._trajectory.at_time(dt))
        return self._range_brake(sent, q, dq, ddq, dt)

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

    def record_sent(self, q: np.ndarray, out: ServoOutput, now: float) -> None:
        """Keep the joints ``q`` that the arm was sent for ``out``; a joint that a guard of the driver changed goes on
        at the state that ``_state_at`` gives."""
        q = np.asarray(q, dtype=np.float64)
        sent = self._sent
        if sent is None:
            raise RuntimeError('the servo has not started')
        dq, ddq = self._state_at(sent, out.q, out.dq, out.ddq, q, now - sent.at)
        self._sent = _Sent(q.copy(), dq, ddq, now)
