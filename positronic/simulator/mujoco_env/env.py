"""The MuJoCo env server: the robot of any robot spec on the task scenes of ``scene``.

This module must work in an isolated interpreter without positronic installed. ``launcher.py`` runs it there::

    python env.py --robot my_robot.robot.yaml --port 8765

Every pose on the wire is in the rig's world frame, which is the world frame of the scene. Each camera sends its
image, and the depth and the pose that the reset token names. The ``robot_meta`` of a reset holds the intrinsics of
each camera and the pose of each camera on the robot's root, which does not move. ``protocol.GT_STATE`` holds the pose
of each cube, whether a moving body of a gripper touches it, and the progress of each condition of the task, which has
one subtask. The moving bodies of a gripper are the bodies below the body of an arm's site that a joint moves, with the
joint on the body or on a body between it and the body of the site.
"""

import argparse
import functools
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

if __package__:
    from positronic.simulator.env_server import arm_action, dls_ik, mujoco_ik, mujoco_state, protocol, wire_values
    from positronic.simulator.env_server.server import EnvProtocol, EnvServer
    from positronic.simulator.mujoco_env import build, mujoco_spec, scene
    from positronic.simulator.robot_spec import spec as robot_spec
else:
    import arm_action
    import build
    import dls_ik
    import mujoco_ik
    import mujoco_spec
    import mujoco_state
    import protocol
    import scene
    import spec as robot_spec
    import wire_values
    from server import EnvProtocol, EnvServer

logger = logging.getLogger(__name__)

# The wire names of this server beside those of ``protocol``.
SELECT_TASKS = 'task'  # the task or the tasks that a ``tasks`` spec names; all tasks when absent
TASK_NAME = 'name'
TOKEN_SEED = 'seed'  # sets where the cubes start; None draws a new place each reset
META_TASK = 'task'
OBS_SIM_STATE = 'sim_state'  # MuJoCo's mjSTATE_INTEGRATION vector
GT_STATE_SUBTASK = 0  # the index of the one subtask of each task, in the progress keys of ``gt_state``

CONTROL_DT = 0.02  # s, the time that one step advances, rounded to whole physics steps
# The bodies that do not move in a scene. The root body has no joint, so a camera on it has a constant pose.
FIXED_LINKS = frozenset({build.ROOT})


def _hold_ctrl(model: mujoco.MjModel, actuators: np.ndarray, length: np.ndarray) -> np.ndarray:
    """The control values that hold the affine-bias ``actuators`` at ``length``."""
    gain, bias = model.actuator_gainprm[actuators, 0], model.actuator_biasprm[actuators]
    return -(bias[:, 0] + bias[:, 1] * length) / gain


@dataclass(frozen=True)
class _Grip:
    actuator: int
    open: float  # the control value of grip 0: the end of the control range farther from ``closed``
    closed: float  # the control value of grip 1

    def ctrl(self, grip: float) -> float:
        return self.open + float(np.clip(grip, 0.0, 1.0)) * (self.closed - self.open)

    def observed(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        held = _hold_ctrl(model, np.array([self.actuator]), data.actuator_length[[self.actuator]])[0]
        return float(np.clip((held - self.open) / (self.closed - self.open), 0.0, 1.0))


class _Arm:
    """The parts of one arm in the compiled scene."""

    def __init__(self, model: mujoco.MjModel, arm: robot_spec.ArmChannels, binding: build.Binding, grip: _Grip | None):
        self.channels = arm
        self.kind = binding.kind
        joints = []
        for actuator, joint in zip(binding.actuators, binding.joints, strict=True):
            if joint is None:
                raise ValueError(f'the actuator {actuator!r} of {arm.command} moves no joint')
            joints.append(model.joint(joint))
        self.qpos_ids = np.array([joint.qposadr[0] for joint in joints])
        self.dof_ids = np.array([joint.dofadr[0] for joint in joints])
        limited = np.array([bool(model.jnt_limited[joint.id]) for joint in joints])
        ranges = np.array([joint.range for joint in joints])
        self.lower = np.where(limited, ranges[:, 0], -np.inf)
        self.upper = np.where(limited, ranges[:, 1], np.inf)
        self.actuators = np.array([model.actuator(actuator).id for actuator in binding.actuators])
        self.site_id = model.site(binding.site).id
        self.grip = grip
        self.refusal: str | None = None  # why the env refused the last command; the server warns when it changes

    def channel(self, channel: str) -> str:
        return protocol.arm_channel(channel, self.channels.channel_arm)


@dataclass(frozen=True)
class _Camera:
    id: int  # the id of the camera in the model
    name: str  # the name of the camera in the model
    renderer: mujoco.Renderer

    def pose(self, data: mujoco.MjData) -> np.ndarray:
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, data.cam_xmat[self.id])
        return wire_values.camera_pose(quat, data.cam_xpos[self.id])


class _Scene:
    """The robot of a spec built on the scene of one task, compiled, with a renderer for each camera."""

    @staticmethod
    def _grip(model: mujoco.MjModel, binding: build.Binding, command: mujoco_spec.MujocoCommand) -> _Grip:
        actuator = model.actuator(binding.actuators[0]).id
        low, high = model.actuator_ctrlrange[actuator]
        closed = high if command.closed is None else command.closed
        return _Grip(actuator, low if abs(closed - low) > abs(closed - high) else high, closed)

    @staticmethod
    def _moving_gripper_bodies(model: mujoco.MjModel, site_body: int) -> set[int]:
        """The bodies below ``site_body`` with a joint on the body or on a body between it and ``site_body``."""
        below, moving = {site_body}, set()
        for body in range(site_body + 1, model.nbody):  # a body comes after its parent
            parent = int(model.body_parentid[body])
            if parent in below:
                below.add(body)
                if model.body_jntnum[body] or parent in moving:
                    moving.add(body)
        return moving

    def __init__(
        self,
        spec: robot_spec.DataSpec,
        name: str,
        directory: Path,
        task: scene.Task,
        origin: tuple[float, float, float],
    ):
        """``origin`` is where the robot's frame is in the rig's world frame."""
        self.task = task
        self.origin = origin
        built = scene.task_scene(task, self.origin)
        robot = build.build(spec, name, directory, built)
        sizes = [camera.size for camera in spec.cameras.values()]
        if sizes:  # the offscreen buffer holds the largest camera
            built.visual.global_.offwidth = max(width for width, _ in sizes)
            built.visual.global_.offheight = max(height for _, height in sizes)
        self.model = built.compile()
        self.data = mujoco.MjData(self.model)
        self.substeps = max(1, round(CONTROL_DT / self.model.opt.timestep))
        self.arms = []
        grips = robot_spec.grip_arms(spec)
        for arm in robot_spec.arm_channels(spec):
            grip = None
            if arm.channel_arm in grips:
                grip = self._grip(self.model, robot.bindings[arm.grip], robot.entry.commands[arm.grip])
            self.arms.append(_Arm(self.model, arm, robot.bindings[arm.command], grip))
        site_bodies = [self.model.site_bodyid[arm.site_id] for arm in self.arms]
        self.moving_gripper_bodies = frozenset(
            body for site_body in site_bodies for body in self._moving_gripper_bodies(self.model, site_body)
        )
        self.cubes = {self.model.body(scene.CUBE_PREFIX + cube.name).id: cube.name for cube in task.cubes}
        self.home_qpos = [(self.model.joint(name).qposadr[0], values) for name, values in robot.home_qpos.items()]
        self.home_actuators = np.array([self.model.actuator(name).id for name in robot.home_ctrl], dtype=int)
        self.home_ctrl = np.array(list(robot.home_ctrl.values()))
        # MuJoCo renders the far plane where a camera sees no surface. The margin covers the float32 depth buffer.
        self.far_m = self.model.vis.map.zfar * self.model.stat.extent * (1 - 1e-4)
        self.cameras = {}
        for key, camera in spec.cameras.items():
            name, (width, height) = build.CAMERA_PREFIX + key, camera.size
            renderer = mujoco.Renderer(self.model, height, width)
            self.cameras[camera.wire] = _Camera(self.model.camera(name).id, name, renderer)

    def reset(self, seed: int | None) -> None:
        model, data = self.model, self.data
        mujoco.mj_resetData(model, data)
        for address, values in self.home_qpos:
            data.qpos[address : address + len(values)] = values
        data.ctrl[self.home_actuators] = self.home_ctrl
        for arm in self.arms:
            arm.refusal = None
        scene.place_cubes(self.task, self.origin, model, data, np.random.default_rng(seed))
        mujoco.mj_forward(model, data)
        for arm in self.arms:
            data.ctrl[arm.actuators] = _hold_ctrl(model, arm.actuators, data.actuator_length[arm.actuators])
            if arm.grip is not None:
                held = _hold_ctrl(model, np.array([arm.grip.actuator]), data.actuator_length[[arm.grip.actuator]])
                data.ctrl[arm.grip.actuator] = held[0]
        # A filtered actuator applies its activation, which `mj_resetData` sets to 0, and not its control value.
        filtered = np.isin(
            model.actuator_dyntype, (mujoco.mjtDyn.mjDYN_FILTER.value, mujoco.mjtDyn.mjDYN_FILTEREXACT.value)
        )
        data.act[model.actuator_actadr[filtered]] = data.ctrl[filtered]
        mujoco.mj_forward(model, data)

    def touched_cubes(self) -> set[str]:
        """The names of the cubes that a moving body of a gripper touches."""
        contact = self.data.contact
        touched = set()
        for first, second in self.model.geom_bodyid[contact.geom[contact.dist <= 0]]:
            for gripper, cube in ((first, second), (second, first)):
                if gripper in self.moving_gripper_bodies and cube in self.cubes:
                    touched.add(self.cubes[cube])
        return touched

    def close(self) -> None:
        for camera in self.cameras.values():
            camera.renderer.close()


class MujocoSpecEnv(EnvProtocol):
    """The robot of a robot spec on the task scenes of ``scene``, one scene at a time."""

    def __init__(self, spec: robot_spec.DataSpec, name: str, directory: Path):
        """``name`` is the spec name, and ``directory`` is where the relative model paths of the spec start."""
        x, y, z = spec.root_in_rig_world
        # A spec that the model check refuses stops the server before it serves.
        self._spec = spec
        self._scenes = {task: _Scene(spec, name, directory, scene.TASKS[task], (x, y, z)) for task in scene.TASKS}
        self._reset_scene: _Scene | None = None  # the scene of the last reset
        self._extras: frozenset[str] = frozenset()  # the ``protocol.TOKEN_EXTRAS`` of the last reset token
        self._robot_meta = wire_values.robot_meta(spec, None)
        self._fixed_cameras = wire_values.fixed_cameras(spec, mujoco_spec.ENGINE, None, FIXED_LINKS)

    def tasks(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        selection = spec.get(SELECT_TASKS)
        names = list(scene.TASKS) if selection is None else [selection] if isinstance(selection, str) else selection
        unknown = [name for name in names if name not in scene.TASKS]
        if unknown:
            raise ValueError(f'no task {", ".join(map(repr, unknown))}; the tasks are {", ".join(scene.TASKS)}')
        return [{TASK_NAME: name, protocol.TASK_INSTRUCTION: scene.TASKS[name].instruction} for name in names]

    def reset(self, token: dict[str, Any], slots: int | None = None) -> dict[str, Any]:
        if protocol.TOKEN_TASK not in token:
            raise ValueError(
                f'a reset token has the field {protocol.TOKEN_TASK!r} and, if you set them, {TOKEN_SEED!r} and '
                f'{protocol.TOKEN_EXTRAS!r}; this token has no {protocol.TOKEN_TASK!r}: {sorted(token)}'
            )
        (record,) = self.tasks({SELECT_TASKS: token[protocol.TOKEN_TASK]})
        name = record[TASK_NAME]
        extras = frozenset(token.get(protocol.TOKEN_EXTRAS, ()))
        wire_values.check_extras(self._spec, mujoco_spec.ENGINE, None, FIXED_LINKS, extras)
        self._reset_scene, self._extras = self._scenes[name], extras
        self._reset_scene.reset(token.get(TOKEN_SEED))
        cameras, data = self._reset_scene.cameras, self._reset_scene.data
        fixed_poses = {wire + protocol.POSE_SUFFIX: cameras[wire].pose(data).tolist() for wire in self._fixed_cameras}
        return {
            protocol.SLOTS: [{protocol.FRAME_OBS: self._observe()}],
            protocol.FRAME_META: {META_TASK: name},
            protocol.FRAME_ROBOT_META: {**self._robot_meta, **fixed_poses},
            protocol.FRAME_CONTROL_DT: self._control_dt(),
        }

    @property
    def _scene(self) -> _Scene:
        if self._reset_scene is None:
            raise RuntimeError('the env has no scene before the first reset')
        return self._reset_scene

    def step(self, actions: dict[int, dict[str, Any]]) -> dict[str, Any]:
        (action,) = actions.values()  # one scene, so one slot
        self._act(action)
        model, data = self._scene.model, self._scene.data
        for _ in range(self._scene.substeps):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        obs = self._observe()
        success = self._scene.task.succeeded(scene.cube_positions(self._scene.task, data), self._scene.origin[2])
        return {
            protocol.SLOTS: [{protocol.FRAME_OBS: obs, protocol.FRAME_DONE: success, protocol.FRAME_SUCCESS: success}],
            protocol.FRAME_CONTROL_DT: self._control_dt(),
        }

    def _control_dt(self) -> float:
        return self._scene.substeps * float(self._scene.model.opt.timestep)

    @staticmethod
    def _joint_ctrl(model: mujoco.MjModel, actuators: np.ndarray, q: np.ndarray) -> np.ndarray:
        """The control values that hold the position ``actuators`` at the joint positions ``q``."""
        return _hold_ctrl(model, actuators, model.actuator_gear[actuators, 0] * q)

    def _act(self, action: dict[str, Any]) -> None:
        wire_values.check_channels(self._spec, action)
        arms = self._scene.arms
        hold = {protocol.COMMAND_TYPE: protocol.HOLD}
        commands = [action.get(arm.channel(protocol.ROBOT_COMMAND), hold) for arm in arms]
        model, data = self._scene.model, self._scene.data
        for arm, command in zip(arms, commands, strict=True):
            grip = action.get(arm.channel(protocol.TARGET_GRIP))
            if arm.grip is not None and grip is not None and np.isfinite(grip):
                data.ctrl[arm.grip.actuator] = arm.grip.ctrl(grip)
            if command[protocol.COMMAND_TYPE] == protocol.HOLD:
                continue  # the actuators keep their targets; targets at the measured joints let the arm sag
            targets = arm_action.arm_targets(
                command,
                data.qpos[arm.qpos_ids],
                ik=functools.partial(self._ik, arm),
                read_eef=functools.partial(self._eef, arm),
            )
            if targets.refusal is not None and targets.refusal != arm.refusal:
                logger.warning(
                    f'{command[protocol.COMMAND_TYPE]} command not applied, '
                    f'the {arm.channels.channel_arm or "one"} arm keeps its last targets: '
                    f'{targets.refusal}; the same refusal again logs no warning'
                )
            arm.refusal = targets.refusal
            if targets.refusal is None:
                data.ctrl[arm.actuators] = self._joint_ctrl(model, arm.actuators, targets.q.astype(np.float64))

    def _eef(self, arm: _Arm) -> tuple[np.ndarray, np.ndarray]:
        data = self._scene.data
        return data.site_xpos[arm.site_id].copy(), data.site_xmat[arm.site_id].reshape(3, 3).copy()

    def _ik(self, arm: _Arm, target_pos: np.ndarray, target_rot: np.ndarray) -> np.ndarray | None:
        """The arm's joints at the target, or a near solution (``dls_ik.solve``), solved without moving the live scene;
        None where the solve misses."""
        live_qpos = self._scene.data.qpos
        kinematics = mujoco_ik.kinematics(
            self._scene.model, live_qpos=live_qpos, site_id=arm.site_id, qpos_ids=arm.qpos_ids, dof_ids=arm.dof_ids
        )
        solution = dls_ik.solve(
            kinematics,
            measured_q=live_qpos[arm.qpos_ids],
            lower=arm.lower,
            upper=arm.upper,
            target_pos=target_pos,
            target_rot=target_rot,
        )
        if solution.fit is not dls_ik.Fit.MISS:
            return solution.q
        logger.debug(
            f'IK for the {arm.channels.channel_arm or "one"} arm missed from either start: '
            f'{np.linalg.norm(solution.residual[:3]):.2e} m and {np.linalg.norm(solution.residual[3:]):.2e} rad '
            f'short of {target_pos.tolist()} from the measured joints'
        )
        return None

    def _observe(self) -> dict[str, Any]:
        model, data = self._scene.model, self._scene.data
        obs: dict[str, Any] = {
            OBS_SIM_STATE: mujoco_state.integration_state(model, data),
            protocol.GT_STATE: self._gt_state(),
        }
        readings = {}
        for arm in self._scene.arms:
            pos, rot = self._eef(arm)
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rot).reshape(9))
            grip = None if arm.grip is None else arm.grip.observed(model, data)
            readings[arm.channels.name] = wire_values.ArmReading(
                data.qpos[arm.qpos_ids], data.qvel[arm.dof_ids], pos, quat, grip
            )
        obs.update(wire_values.arm_fields(self._spec, readings))
        for wire, camera in self._scene.cameras.items():
            renderer = camera.renderer
            renderer.update_scene(data, camera=camera.name)
            obs[wire] = renderer.render()
            if wire + protocol.DEPTH_SUFFIX in self._extras:
                renderer.enable_depth_rendering()
                depth_m = renderer.render()
                renderer.disable_depth_rendering()
                obs[wire + protocol.DEPTH_SUFFIX] = wire_values.depth_mm(depth_m, self._scene.far_m)
            if wire + protocol.POSE_SUFFIX in self._extras:
                obs[wire + protocol.POSE_SUFFIX] = camera.pose(data)
        return obs

    def _gt_state(self) -> dict[str, Any]:
        task, data = self._scene.task, self._scene.data
        touched = self._scene.touched_cubes()
        state: dict[str, Any] = {}
        for name, pose in scene.cube_poses(task, data).items():
            state[protocol.object_key(name, protocol.GT_STATE_POSE)] = pose.astype(np.float32)
            state[protocol.object_key(name, protocol.GT_STATE_GRIPPER_CONTACT)] = name in touched
        cubes, table_top = scene.cube_positions(task, data), self._scene.origin[2]
        indices: dict[str, int] = {}  # the index of each condition among the conditions of its cube
        for condition in task.conditions:
            index = indices[condition.cube] = indices.get(condition.cube, -1) + 1
            key = f'.{protocol.GT_STATE_PROGRESS}.{GT_STATE_SUBTASK}.{condition.cube}.{index}.{condition.name}'
            state[key] = condition.met(cubes, table_top)
        return state

    def close(self) -> None:
        for built in self._scenes.values():
            built.close()
        self._scenes.clear()
        self._reset_scene = None


def main() -> None:
    parser = argparse.ArgumentParser(description='Serve the robot of a robot spec on MuJoCo task scenes.')
    parser.add_argument('--robot', required=True, type=Path, help='a spec file that ends in .robot.yaml')
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    env = MujocoSpecEnv(robot_spec.load(args.robot), str(args.robot), args.robot.parent)
    EnvServer(env, args.host, args.port).serve_forever()


if __name__ == '__main__':
    main()
