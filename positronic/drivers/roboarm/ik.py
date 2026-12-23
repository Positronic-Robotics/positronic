"""Frame algebra and IK solvers, both using MuJoCo for FK/Jacobian computation.

Three solvers for reconstructing joint-space targets from recorded EE targets:
- LMIKSolver: Levenberg-Marquardt on the site pose with nullspace damping (for sim data)
- DLSIKSolver: DLS with nullspace bias and line search (ports inverse_kinematics_q0)
- DLSIKSolverWithLimits: one bounded, damped solve per command (ports inverse_kinematics_with_limits)
"""

import xml.etree.ElementTree as ET
from collections.abc import Callable, Generator
from functools import lru_cache, partial
from typing import Any, TypeVar

import mujoco as mj
import numpy as np
from eval_vocabulary.timeline import recording_timeline

from positronic import geom, keys
from positronic.dataset import transforms
from positronic.dataset.episode import Episode
from positronic.dataset.transforms.episode import Derive, EpisodeTransform, FromValue, Group, Identity
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry, parse_ee_frames
from positronic.eval import keys as eval_keys

_QUAT = geom.Rotation.Representation.QUAT


def _ensure_site(spec: mj.MjSpec, frame: str) -> None:  # pyright: ignore[reportAttributeAccessIssue]
    """Ensure ``frame`` is a site in ``spec``, adding one at the body origin when it names a body."""
    for b in spec.bodies:
        for s in b.sites:
            if s.name == frame:
                return
    for b in spec.bodies:
        if b.name == frame:
            site = b.add_site()
            site.name = frame
            return
    raise ValueError(f'Frame {frame!r} not found as site or body in model')


def _prepare_spec(urdf_xml: str, *frames: str) -> mj.MjSpec:  # pyright: ignore[reportAttributeAccessIssue]
    """Parse URDF or MJCF into an MjSpec, stripping meshes and resolving each of ``frames`` to a site."""
    root = ET.fromstring(urdf_xml)
    if root.tag == 'robot':
        for link in root.findall('.//link'):
            for elem in link.findall('visual') + link.findall('collision'):
                link.remove(elem)
        urdf_xml = ET.tostring(root, encoding='unicode')
    spec = mj.MjSpec.from_string(urdf_xml)
    for frame in frames:
        _ensure_site(spec, frame)
    return spec


def _ancestry(model: mj.MjModel, body_id: int) -> list[int]:  # pyright: ignore[reportAttributeAccessIssue]
    """Body ids from ``body_id`` up to the world, inclusive."""
    chain = [body_id]
    while chain[-1] != 0:
        chain.append(model.body_parentid[chain[-1]])
    return chain


def _assert_rigidly_connected(
    model: mj.MjModel,  # pyright: ignore[reportAttributeAccessIssue]
    from_frame: str,
    to_frame: str,
    from_body: int,
    to_body: int,
) -> None:
    """Raise unless every joint between the two bodies is fixed, which is what makes one transform stand for all."""
    up_from, up_to = _ancestry(model, from_body), _ancestry(model, to_body)
    common = set(up_from) & set(up_to)
    legs = [b for chain in (up_from, up_to) for b in chain[: min(i for i, x in enumerate(chain) if x in common)]]
    movable = [b for b in legs if model.body_jntnum[b] > 0]
    if movable:
        names = sorted({
            mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, b)  # pyright: ignore[reportAttributeAccessIssue]
            for b in movable
        })
        raise ValueError(
            f'Frames {from_frame!r} and {to_frame!r} are separated by movable joints on {names}, so their relative '
            f'pose changes with the configuration and no constant transform describes it'
        )


def _site_transform(data: mj.MjData, site_id: int) -> geom.Transform3D:  # pyright: ignore[reportAttributeAccessIssue]
    """The world pose of a site as a ``Transform3D``."""
    rotation = geom.Rotation.from_rotation_matrix(data.site_xmat[site_id].reshape(3, 3))
    return geom.Transform3D(data.site_xpos[site_id].copy(), rotation)


@lru_cache(maxsize=8)
def frame_transform(urdf_xml: str, from_frame: str, to_frame: str) -> geom.Transform3D:
    """The rigid transform expressing ``to_frame`` relative to ``from_frame`` in a robot model.

    A pose measured in ``from_frame`` composes to ``to_frame`` via ``pose * frame_transform(...)``. Read at the
    zero configuration, which stands for every configuration only while the two frames are rigidly connected.
    """
    model = _prepare_spec(urdf_xml, from_frame, to_frame).compile()
    data = mj.MjData(model)  # pyright: ignore[reportAttributeAccessIssue]
    mj.mj_forward(model, data)  # pyright: ignore[reportAttributeAccessIssue]
    from_site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, from_frame)  # pyright: ignore[reportAttributeAccessIssue]
    to_site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, to_frame)  # pyright: ignore[reportAttributeAccessIssue]
    _assert_rigidly_connected(model, from_frame, to_frame, model.site_bodyid[from_site], model.site_bodyid[to_site])
    return _site_transform(data, from_site).inv * _site_transform(data, to_site)


def change_frame(value: Any, transform: geom.Transform3D) -> Any:
    """Re-express a pose vector or arm command through the given frame transform."""
    match value:
        case command.CartesianPosition(pose, mode):
            return command.CartesianPosition(pose=pose * transform, mode=mode)
        case command.CartesianDelta(delta, frame, mode):
            return command.CartesianDelta(delta=delta, frame=transform.inv * frame, mode=mode)
        case command.JointPosition() | command.JointDelta():
            return value
        case _:
            return (geom.Transform3D.from_vector(np.asarray(value, dtype=np.float64), _QUAT) * transform).as_vector(
                _QUAT
            )


def ee_frames(statics) -> dict[str, EEFrame]:
    """Where each pose signal of a rig, a recording or a policy sits, from its ``EE_FRAMES`` entry.

    Raise when a ``POSE_SIGNALS`` entry has no frame, or when the carried model has no site that a frame names.
    """
    frames = parse_ee_frames(statics[roboarm_keys.EE_FRAMES]) if roboarm_keys.EE_FRAMES in statics else {}
    pose_signals = statics[eval_keys.POSE_SIGNALS] if eval_keys.POSE_SIGNALS in statics else []
    unstated = [name for name in pose_signals if name not in frames]
    if unstated:
        raise ValueError(f'Pose signals {unstated} state no {roboarm_keys.EE_FRAMES} entry')
    if roboarm_keys.URDF in statics:
        for frame in frames.values():
            frame_transform(statics[roboarm_keys.URDF], frame.site, frame.site)
    return frames


def _moved_signal(episode: Episode, key: str, move: Callable[[Any], Any]) -> Any:
    return transforms.Elementwise(episode[key], transforms.lazy_sequence(move))


def _move_delta_frame(vector, site_to_frame: geom.Transform3D) -> np.ndarray:
    """A ``CartesianDelta`` frame vector, restated from the site that the targets move to."""
    return (site_to_frame * geom.Transform3D.from_vector(np.asarray(vector, dtype=np.float64), _QUAT)).as_vector(_QUAT)


class MoveToSite(EpisodeTransform):
    """Re-express every pose signal of an episode at ``site`` of the model it carries, and state them there.

    Each signal that ``EE_FRAMES`` names moves by the transform from ``site`` to its frame. A recorded
    ``CartesianDelta`` frame moves with the targets. An episode with every signal at ``site`` stays as it is.
    """

    def __init__(self, site: str):
        self._site = site

    def __call__(self, episode: Episode) -> Episode:
        frames = ee_frames(episode)
        if all(frame.site == self._site and frame.offset == geom.Transform3D.identity for frame in frames.values()):
            return episode
        urdf = episode[roboarm_keys.URDF]
        site_to_frame = {
            name: frame_transform(urdf, self._site, frame.site) * frame.offset for name, frame in frames.items()
        }
        moved = {
            name: partial(_moved_signal, key=name, move=partial(change_frame, transform=transform.inv))
            for name, transform in site_to_frame.items()
            if name in episode
        }
        if keys.TARGET_EE_POSE_DELTA_FRAME in episode and keys.TARGET_EE_POSE in site_to_frame:
            move = partial(_move_delta_frame, site_to_frame=site_to_frame[keys.TARGET_EE_POSE])
            moved[keys.TARGET_EE_POSE_DELTA_FRAME] = partial(
                _moved_signal, key=keys.TARGET_EE_POSE_DELTA_FRAME, move=move
            )
        stated = ee_frames_entry(dict.fromkeys(frames, EEFrame(site=self._site)))
        statics = {name: FromValue(value) for name, value in stated.items()}
        return Group(Derive(meta=None, **statics, **moved), Identity())(episode)


def _parse_target(target_ee_pose_vec):
    """Parse [tx,ty,tz,w,x,y,z] into position and rotation matrix."""
    R = np.zeros(9)
    quat = np.asarray(target_ee_pose_vec[3:7], dtype=np.float64)
    mj.mju_quat2Mat(R, quat / np.linalg.norm(quat))
    return target_ee_pose_vec[:3], R.reshape(3, 3)


def _cartesian_error(pos_cur, R_cur, t_tgt, R_tgt):
    """6D Cartesian error matching cartesian_error_ from positronic-franka robot.hpp."""
    from scipy.spatial.transform import Rotation as ScipyRotation  # noqa: PLC0415

    e_pos = pos_cur - t_tgt
    e_rot = -R_cur @ ScipyRotation.from_matrix(R_cur.T @ R_tgt).as_rotvec()
    return np.concatenate([e_pos, e_rot])


def _nullspace_method(jac_joints, delta, regularization_strength):
    """Joint velocities for an end-effector delta via damped least squares."""
    hess_approx = jac_joints.T @ jac_joints
    joint_delta = jac_joints.T @ delta
    if regularization_strength > 0:
        hess_approx += np.eye(hess_approx.shape[0]) * regularization_strength
        return np.linalg.solve(hess_approx, joint_delta)
    return np.linalg.lstsq(hess_approx, joint_delta, rcond=-1)[0]


T = TypeVar('T')


def run_to_end(steps: Generator[Any, None, T]) -> T:
    """Run ``steps`` to its end and return its value."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def qpos_from_site_pose(model, data, site_id, dof_indices, target_pos, target_quat, **options: Any):
    """``site_pose_steps`` run to its end, with ``options`` as its keyword arguments."""
    return run_to_end(site_pose_steps(model, data, site_id, dof_indices, target_pos, target_quat, **options))


def _site_kinematics(model, data) -> None:
    """Compute the site poses and the Jacobian inputs of ``data`` from its ``qpos``."""
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)


def site_pose_steps(
    model,
    data,
    site_id,
    dof_indices,
    target_pos,
    target_quat,
    *,
    tol=1e-14,
    rot_weight=0.5,
    regularization_threshold=0.1,
    regularization_strength=3e-2,
    max_update_norm=2.0,
    progress_thresh=20.0,
    max_steps=100,
) -> Generator[int, None, tuple[np.ndarray, float, bool]]:
    """Levenberg-Marquardt IK for a site's 6-DoF pose, searched in place on ``data``. It yields 1 after each step.

    Warm-starts from ``data.qpos`` and perturbs only ``dof_indices`` until site ``site_id``
    reaches ``target_pos``/``target_quat``. Returns ``(qpos, err_norm, success)``: ``qpos`` is the
    ``data.qpos`` view, set to the iterate with the lowest ``err_norm``, and ``success`` is whether
    that ``err_norm`` is below ``tol``. ``data`` holds the kinematics and the centers of mass of that
    iterate, which the Jacobian needs, and no other computed field.
    """
    dof_indices = np.asarray(dof_indices)
    jac = np.empty((6, model.nv))
    jac_pos, jac_rot = jac[:3], jac[3:]
    err = np.empty(6)
    err_pos, err_rot = err[:3], err[3:]
    update_nv = np.zeros(model.nv)
    site_xquat = np.empty(4)
    neg_site_xquat = np.empty(4)
    err_rot_quat = np.empty(4)

    _site_kinematics(model, data)
    site_xpos = data.site_xpos[site_id]
    site_xmat = data.site_xmat[site_id]

    best_qpos = data.qpos.copy()
    best_err = np.inf
    for step in range(max_steps + 1):
        err_pos[:] = target_pos - site_xpos
        err_norm = np.linalg.norm(err_pos)
        mj.mju_mat2Quat(site_xquat, site_xmat)
        mj.mju_negQuat(neg_site_xquat, site_xquat)
        mj.mju_mulQuat(err_rot_quat, target_quat, neg_site_xquat)
        mj.mju_quat2Vel(err_rot, err_rot_quat, 1.0)
        err_norm += np.linalg.norm(err_rot) * rot_weight
        if err_norm < best_err:
            best_err = err_norm
            best_qpos[:] = data.qpos

        if err_norm < tol or step == max_steps:
            break

        mj.mj_jacSite(model, data, jac_pos, jac_rot, site_id)
        reg = regularization_strength if err_norm > regularization_threshold else 0.0
        update_joints = _nullspace_method(jac[:, dof_indices], err, reg)

        update_norm = np.linalg.norm(update_joints)
        if err_norm / update_norm > progress_thresh:
            break
        if update_norm > max_update_norm:
            update_joints *= max_update_norm / update_norm

        update_nv[dof_indices] = update_joints
        mj.mj_integratePos(model, data.qpos, update_nv, 1.0)
        _site_kinematics(model, data)
        yield 1

    if not np.array_equal(data.qpos, best_qpos):
        data.qpos[:] = best_qpos
        _site_kinematics(model, data)
    return data.qpos, float(best_err), bool(best_err < tol)


class _SolverBase:
    """Base for MuJoCo-based IK solvers. Handles model loading, FK, and Jacobian.

    MuJoCo objects are built lazily on first use so that the solver stays
    naturally picklable (only urdf_xml, joint_names, site, and
    solver params are stored as instance state).
    """

    def __init__(self, urdf_xml, joint_names, site):
        self.urdf_xml = urdf_xml
        self.joint_names = tuple(joint_names)
        self.site = site
        self._mj = None  # backing for _model property

    @property
    def _model(self):
        if self._mj is not None:
            return self._mj
        spec = _prepare_spec(self.urdf_xml, self.site)
        self._mj = spec.compile()
        self._data = mj.MjData(self._mj)
        self._site_id = mj.mj_name2id(self._mj, mj.mjtObj.mjOBJ_SITE, self.site)
        self._jqpos = np.array([self._mj.joint(n).qposadr.item() for n in self.joint_names])
        self._joint_dof_ids = np.array([self._mj.joint(n).dofadr.item() for n in self.joint_names])
        jnt_ids = [mj.mj_name2id(self._mj, mj.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        self._jlower = self._mj.jnt_range[jnt_ids, 0].copy()
        self._jupper = self._mj.jnt_range[jnt_ids, 1].copy()
        self._init_extra(spec)
        return self._mj

    @property
    def _joint_qpos_ids(self):
        _ = self._model
        return self._jqpos

    @property
    def _joint_lower(self):
        _ = self._model
        return self._jlower

    @property
    def _joint_upper(self):
        _ = self._model
        return self._jupper

    def _init_extra(self, spec):
        """Override in subclasses that need additional setup after model loading."""

    def _fk_jac(self, q):
        """Forward kinematics + Jacobian at joint positions q."""
        model = self._model
        self._data.qpos[self._jqpos] = q
        mj.mj_forward(model, self._data)
        pos = self._data.site_xpos[self._site_id].copy()
        R = self._data.site_xmat[self._site_id].reshape(3, 3).copy()
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mj.mj_jacSite(model, self._data, jacp, jacr, self._site_id)
        J = np.vstack([jacp[:, self._joint_dof_ids], jacr[:, self._joint_dof_ids]])
        return pos, R, J

    def __getstate__(self):
        # MuJoCo objects (_mj, _data, etc.) are not picklable; exclude all
        # _-prefixed attrs so properties rebuild lazily after unpickling.
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._mj = None


class LMIKSolver(_SolverBase):
    """IK via Levenberg-Marquardt on the site pose. For sim data.

    Ports qpos_from_site_pose from dm_control.
    """

    def solve(self, current_q, target_ee_pose_vec):
        model = self._model
        self._data.qpos[self._joint_qpos_ids] = current_q
        qpos, _, _ = qpos_from_site_pose(
            model,
            self._data,
            self._site_id,
            self._joint_dof_ids,
            target_ee_pose_vec[:3],
            target_ee_pose_vec[3:7],
            rot_weight=0.5,
        )
        return qpos[self._joint_qpos_ids]


class DLSIKSolver(_SolverBase):
    """DLS IK with nullspace bias and backtracking line search.

    Ports inverse_kinematics_q0 from positronic-franka robot.hpp.
    """

    def __init__(
        self,
        urdf_xml,
        joint_names,
        site,
        *,
        tol=1e-4,
        max_iters=150,
        min_step=1e-8,
        pinv_reg=0.03,
        nullspace_gain=0.002,
        line_search_alpha=1.0,
        line_search_beta=0.5,
        line_search_max_steps=20,
    ):
        super().__init__(urdf_xml, joint_names, site)
        self.tol = tol
        self.max_iters = max_iters
        self.min_step = min_step
        self.pinv_reg = pinv_reg
        self.nullspace_gain = nullspace_gain
        self.line_search_alpha = line_search_alpha
        self.line_search_beta = line_search_beta
        self.line_search_max_steps = line_search_max_steps

    def solve(self, current_q, target_ee_pose_vec):  # noqa: C901
        t_tgt, R_tgt = _parse_target(target_ee_pose_vec)
        q = current_q.astype(np.float64).copy()
        n = len(q)

        for _ in range(self.max_iters):
            pos, R_cur, J = self._fk_jac(q)
            e = _cartesian_error(pos, R_cur, t_tgt, R_tgt)
            err_norm = np.linalg.norm(e)
            if err_norm < self.tol:
                break

            # DLS pseudoinverse + nullspace bias toward zero
            J_pinv = J.T @ np.linalg.inv(J @ J.T + self.pinv_reg * np.eye(6))
            dq = -J_pinv @ e + (np.eye(n) - J_pinv @ J) @ (-self.nullspace_gain * np.exp(err_norm) * q)

            # Backtracking line search
            step = self.line_search_alpha
            best_err, best_q = err_norm, q.copy()
            for _ in range(self.line_search_max_steps):
                q_trial = q + step * dq
                pos_t, R_t, _ = self._fk_jac(q_trial)
                err_trial = np.linalg.norm(_cartesian_error(pos_t, R_t, t_tgt, R_tgt))
                if err_trial < best_err:
                    best_err = err_trial
                    best_q = q_trial
                step *= self.line_search_beta
                if step < self.min_step:
                    break

            if best_err >= err_norm - 1e-9:
                break
            q = best_q

        return q


# Mirrors of the positronic-franka IK constants, in src/pose_ik.hpp.
IK_DAMPING_SINGULAR_VALUE = 0.1
IK_MAX_JOINT_STEP = 0.5


class DLSIKSolverWithLimits(_SolverBase):
    """IK that puts the tool as close as the bounds allow to the target, in one solve per command.

    Ports inverse_kinematics_with_limits from positronic-franka pose_ik.hpp: each joint stays within the model's
    limits and within ``max_step`` of the current joints, and the move is damped near a singularity. The driver's
    posture row is left out: it holds a seven-joint Franka pose, and it only moves the joints in the null space.
    """

    _ITERATIONS = 60
    _STEP_TOLERANCE = 1e-9
    _LEVENBERG = 1e-4

    def __init__(self, urdf_xml, joint_names, site, *, max_step=IK_MAX_JOINT_STEP):
        super().__init__(urdf_xml, joint_names, site)
        self.max_step = max_step

    def solve(self, current_q, target_ee_pose_vec):
        from scipy.optimize import lsq_linear  # noqa: PLC0415

        t_tgt, R_tgt = _parse_target(target_ee_pose_vec)
        q0 = current_q.astype(np.float64)
        n = len(q0)

        s_min = np.linalg.svd(self._fk_jac(q0)[2], compute_uv=False)[-1]
        # Chiaverini's law; mu_max = S0 / sqrt(2) keeps the weak-direction gain s / (s^2 + mu^2) at or below 1 / S0.
        S0 = IK_DAMPING_SINGULAR_VALUE
        mu = np.sqrt(0.5 * S0**2 * (1.0 - (s_min / S0) ** 2)) if s_min < S0 else 0.0

        lower = np.maximum(q0 - self.max_step, self._joint_lower)
        upper = np.minimum(q0 + self.max_step, self._joint_upper)
        if not np.all(lower <= upper):
            raise ValueError('No joints are within max_step of current_q and inside the joint limits')
        q = np.clip(q0, lower, upper)

        # min |e(q)|^2 + mu^2 |q - q0|^2 on the box, by Gauss-Newton on q.
        damping_rows = np.vstack([mu * np.eye(n), np.sqrt(self._LEVENBERG) * np.eye(n)])
        for _ in range(self._ITERATIONS):
            pos, R_cur, J = self._fk_jac(q)
            e = _cartesian_error(pos, R_cur, t_tgt, R_tgt)
            A = np.vstack([J, damping_rows])
            b = np.concatenate([-e, -mu * (q - q0), np.zeros(n)])
            d = lsq_linear(A, b, bounds=(lower - q - 1e-12, upper - q + 1e-12), method='bvls').x
            q = np.clip(q + d, lower, upper)
            if np.linalg.norm(d) < self._STEP_TOLERANCE:
                break
        return q


# The IK solver that a codec config names.
SOLVERS = {'lm': LMIKSolver, 'dls': DLSIKSolver, 'dls_limits': DLSIKSolverWithLimits}


def ik_joints_from_episode(episode, solver_cls, tgt_ee_pose_key, current_q_key):
    """Episode -> Signal. Computes target joints from EE targets via IK.

    Reads the robot model from episode statics and solves at the site the targets' ``EE_FRAMES`` entry names, so
    targets a codec has moved off that site come back to it first.
    """
    frames = ee_frames(episode)
    if tgt_ee_pose_key not in frames:
        raise ValueError(f'{tgt_ee_pose_key!r} states no {roboarm_keys.EE_FRAMES} entry, so no site to solve at')
    frame = frames[tgt_ee_pose_key]
    solver = solver_cls(episode[roboarm_keys.URDF], episode[roboarm_keys.JOINT_NAMES], frame.site)
    move = partial(change_frame, transform=frame.offset.inv)
    targets = transforms.Elementwise(episode[tgt_ee_pose_key], transforms.lazy_sequence(move))
    current_q = episode[current_q_key]
    timeline = recording_timeline(current_q.timelines + targets.timelines)
    return transforms.pairwise(current_q, targets, solver.solve, timelines=(timeline,))
