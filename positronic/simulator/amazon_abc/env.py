"""The env server for ABC's bimanual YAM tasks.

Runs in ABC's own interpreter, which the launcher builds.
"""

import argparse
import functools
import importlib.util
import json
import logging
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import abc_sim  # pyright: ignore[reportMissingImports] -- installed only in ABC's own venv
import aperture
import arm_action
import camera_fit
import dls_ik
import mapping
import mujoco
import mujoco_ik
import mujoco_state
import numpy as np
import protocol
from server import EnvProtocol, EnvServer

logger = logging.getLogger(__name__)

# `make_env` lays out one scene from an unseeded draw, which fails for about 1 draw in 150 on put_relative.
# The seeded reset replaces that scene, so another build leaves the trial's scene as its seed names it.
_BUILD_ATTEMPTS = 3


class _Arm:
    """One YAM chain of the ABC scene."""

    def __init__(self, model: Any, name: str):
        self.name = name
        joints = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mapping.JOINT.format(arm=name, index=i + 1))
            for i in range(mapping.ARM_JOINTS)
        ]
        self.qpos_ids = np.array([model.jnt_qposadr[j] for j in joints])
        self.dof_ids = np.array([model.jnt_dofadr[j] for j in joints])
        ranges = np.array([model.jnt_range[j] for j in joints])
        self.lower, self.upper = ranges[:, 0], ranges[:, 1]
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, mapping.CONTROL_SITE.format(arm=name))
        self.base_body_id = model.body_parentid[model.jnt_bodyid[joints[0]]]


def load_scene_hook(hook: str, kwargs: dict[str, Any]) -> Callable[[Any], Any]:
    """The function ``hook`` names as ``<file>.py:<function>``, bound to ``kwargs``: the server calls it with each ABC
    env it builds."""
    path, sep, name = hook.rpartition(':')
    if not sep or not path.endswith('.py'):
        raise ValueError(f'A scene hook is <file>.py:<function>, not {hook!r}')
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    if spec is None or spec.loader is None:
        raise ValueError(f'The scene hook file {path} cannot be loaded')
    if spec.name in sys.modules:
        raise ValueError(f'The scene hook file {path} has the name of the loaded module {spec.name}; rename it')
    module = importlib.util.module_from_spec(spec)
    # A dataclass finds the globals of its module in sys.modules.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[spec.name]
        raise
    return functools.partial(getattr(module, name), **kwargs)


class AbcEnv(EnvProtocol):
    def __init__(self, scene_hook: Callable[[Any], Any] | None = None):
        """``scene_hook`` changes each env right after ``abc_sim.make_env`` builds it, such as a layout of its own
        that the seeded reset then draws."""
        self._scene_hook = scene_hook
        self._key: tuple[Any, ...] | None = None
        self._env: Any = None
        self._arms: list[_Arm] = []
        self._measured_grips = np.zeros(0)
        self._scored = False
        self._goal: str | None = None

    def tasks(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        """ABC's own catalogue, or the tasks ``spec`` names in it."""
        names = mapping.task_names(spec.get(mapping.SELECT_TASKS))
        specs = abc_sim.list_task_specs() if names is None else [abc_sim.get_task_spec(name) for name in names]
        return [{mapping.TASK_NAME: s.name, protocol.TASK_INSTRUCTION: s.prompt} for s in specs]

    def _build(self, token: dict[str, Any]) -> None:
        key = (
            token[mapping.TOKEN_TASK],
            token[mapping.TOKEN_CAMERA_HEIGHT],
            token[mapping.TOKEN_CAMERA_WIDTH],
            token[mapping.TOKEN_EPISODE_STEPS],
        )
        if key == self._key:
            return
        self.close()
        spec = abc_sim.get_task_spec(token[mapping.TOKEN_TASK])
        for attempt in range(1, _BUILD_ATTEMPTS + 1):
            try:
                # ABC attaches a task's evaluator and prompt by its name; several tasks share one `env_task` scene.
                self._env = abc_sim.make_env(
                    task=spec.name,
                    prompt=spec.prompt,
                    render_cameras=True,
                    camera_height=token[mapping.TOKEN_CAMERA_HEIGHT],
                    camera_width=token[mapping.TOKEN_CAMERA_WIDTH],
                    max_episode_steps=token[mapping.TOKEN_EPISODE_STEPS],
                )
                break
            except RuntimeError as error:
                if attempt == _BUILD_ATTEMPTS:
                    raise
                logger.warning(f'Building the ABC env for {spec.name} failed ({error}); building it again')
        if self._scene_hook is not None:
            self._scene_hook(self._env)
        self._key = key

    def reset(self, token: dict[str, Any], draws: dict[int, Any], slots: int | None = None) -> dict[str, Any]:
        self._build(token)
        self._env.forget_arm_state()  # ABC otherwise starts each episode where the last one left the arms
        self._env.reset(seed=draws[0][mapping.DRAW_SEED], randomize=True)
        # A reset recompiles the scene and renumbers every joint and site.
        self._arms = [_Arm(self._env.model, name) for name in self._env.robot_names]
        control_dt = self._control_dt()
        # The eval converts its timeout to the steps of the token at this period.
        if not math.isclose(control_dt, mapping.ABC_CONTROL_DT):
            raise RuntimeError(
                f'The ABC scene of {token[mapping.TOKEN_TASK]} steps every {control_dt}s, but the eval converts its '
                f'timeout to steps at {mapping.ABC_CONTROL_DT}s'
            )
        camera_fit.keep_near_clip(self._env.model)
        if mapping.CameraView(token[mapping.TOKEN_CAMERA_VIEW]) is mapping.CameraView.ZED_X:
            camera_fit.place_cameras(
                camera_fit.ZED_X_FIT, self._env.model, self._env.data, [arm.base_body_id for arm in self._arms]
            )
        obs = self._env.get_obs()  # The reset rendered the scene before the cameras changed.
        self._goal = None
        return {
            protocol.SLOTS: [{protocol.FRAME_OBS: self._observe(obs, self._task_eval()), **self._advance_goal(obs)}],
            protocol.FRAME_META: self._meta(obs),
            protocol.FRAME_ROBOT_META: {protocol.MOUNTS: self._mounts()},
            protocol.FRAME_CONTROL_DT: self._control_dt(),
        }

    def _task_eval(self) -> dict[str, Any]:
        """ABC's task metrics now, or none for a task that ships no evaluator."""
        result = self._env.evaluate_task()
        self._scored = result is not None
        return {} if result is None else result.to_info(squeeze=True)

    def _step_task_eval(self, info: dict[str, Any]) -> dict[str, Any]:
        if not self._scored:
            return {}
        if mapping.ABC_INFO_TASK_EVAL not in info:
            raise RuntimeError(f'ABC reported no task metrics for a step of a scored task: {sorted(info)}')
        return info[mapping.ABC_INFO_TASK_EVAL]

    def _ever_success(self, task_eval: dict[str, Any]) -> bool:
        """ABC's verdict: its own eval reads ``ever_success`` at the trial's last step, for every scored task.

        A maintenance task sets it to ``not ever_failed``, and a count task to the count at that step."""
        # A task with no evaluator reports no metrics: ABC rolls it out to its horizon and counts no success.
        return bool(task_eval[mapping.ABC_EVAL_EVER_SUCCESS]) if self._scored else False

    def _trial_over(self, task_eval: dict[str, Any]) -> bool:
        """Whether the trial ends before its time limit, as ABC's own eval ends it.

        A task that reports ``ever_failed`` ends on it: a maintenance task when it fails, a count task never.
        Every other task ends at its first success."""
        if mapping.ABC_EVAL_EVER_FAILED in task_eval:
            return bool(task_eval[mapping.ABC_EVAL_EVER_FAILED])
        return self._ever_success(task_eval)

    def step(self, actions: dict[int, dict[str, Any]]) -> dict[str, Any]:
        (action,) = actions.values()  # ABC runs one scene per server, so this server serves one slot
        obs, reward, terminated, truncated, info = self._env.step(self._joint_action(action))
        task_eval = self._step_task_eval(info)
        step_reward, step_terminated, step_truncated = float(reward), bool(terminated), bool(truncated)
        # Keep ``task_eval.reward`` owned solely by ABC's task evaluator (unscored tasks omit it, and ABC's
        # labeler reads it). Record the native step reward, termination, and truncation under separate keys
        # without overwriting evaluator metrics.
        recorded_eval = {
            mapping.TASK_EVAL_NATIVE_REWARD: step_reward,
            mapping.TASK_EVAL_NATIVE_TERMINATED: step_terminated,
            mapping.TASK_EVAL_NATIVE_TRUNCATED: step_truncated,
            **task_eval,
        }
        return {
            protocol.SLOTS: [
                {
                    protocol.FRAME_OBS: self._observe(obs, recorded_eval),
                    protocol.FRAME_DONE: bool(step_truncated or self._trial_over(task_eval)),
                    protocol.FRAME_SUCCESS: self._ever_success(task_eval),
                    protocol.FRAME_REWARD: step_reward,
                    protocol.FRAME_TERMINATED: step_terminated,
                    protocol.FRAME_TRUNCATED: step_truncated,
                    **self._advance_goal(obs),
                }
            ],
            protocol.FRAME_CONTROL_DT: self._control_dt(),
        }

    @staticmethod
    def _meta(obs: dict[str, Any]) -> dict[str, Any]:
        return {mapping.META_TASK: obs[mapping.ABC_OBS_PROMPT]}

    def _advance_goal(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Return the reset prompt and each later change on the frame's goal field.

        A seeded reset draws the prompt of some tasks, such as count_box, and multi_drawer_search moves its prompt to
        the next target as it goes.
        """
        prompt = obs[mapping.ABC_OBS_PROMPT]
        if prompt == self._goal:
            return {}
        self._goal = prompt
        return {protocol.FRAME_GOAL: prompt}

    def _control_dt(self) -> float:
        # The scene sets the physics step and how many of them one action spans; ABC exposes neither.
        return float(self._env.model.opt.timestep * self._env._control_decimation)

    def _joint_action(self, action: dict[str, Any]) -> np.ndarray:
        """ABC's ``[joints(6), grip]`` per arm, in the order its robots are named."""
        self._sync_sites()
        per_arm = []
        for index, arm in enumerate(self._arms):
            command = action[protocol.arm_channel(protocol.ROBOT_COMMAND, arm.name)]
            measured = self._measured_q(arm)
            targets = arm_action.arm_targets(
                command,
                measured,
                ik=functools.partial(self._ik, arm),
                read_eef=functools.partial(self._measured_eef, arm),
            )
            if targets.refusal is not None:
                kind = command[protocol.COMMAND_TYPE]
                logger.warning(f'{kind} command not applied, the {arm.name} arm holds: {targets.refusal}')
            joints = targets.q
            grip = action[protocol.arm_channel(protocol.TARGET_GRIP, arm.name)]
            opening = aperture.flip_grip(arm_action.applied_grip(grip, self._measured_grips[index]))
            per_arm.append(np.append(joints, opening))
        return np.concatenate(per_arm).astype(np.float32)

    def _mounts(self) -> dict[str, list[float]]:
        """The pose of the base frame of the bundled YAM model under each arm, keyed by the joint signal the recording
        names it by."""
        self._sync_sites()
        mounts = {}
        for arm in self._arms:
            signal = protocol.arm_channel(protocol.ROBOT_STATE, arm.name) + protocol.JOINTS_SUFFIX
            base = self._env.data.xmat[arm.base_body_id].reshape(3, 3) @ np.asarray(mapping.BUNDLED_YAM_BASE)
            position = self._env.data.xpos[arm.base_body_id] + base
            mounts[signal] = protocol.mount(position, self._env.data.xquat[arm.base_body_id])
        return mounts

    def _sync_sites(self) -> None:
        # A site pose lags ``qpos`` by one forward pass after a reset or a step.
        mujoco.mj_kinematics(self._env.model, self._env.data)

    def _measured_q(self, arm: _Arm) -> np.ndarray:
        return np.asarray(self._env.data.qpos[arm.qpos_ids], dtype=np.float32)

    def _measured_eef(self, arm: _Arm) -> tuple[np.ndarray, np.ndarray]:
        data = self._env.data
        return data.site_xpos[arm.site_id].copy(), data.site_xmat[arm.site_id].reshape(3, 3).copy()

    def _ik(self, arm: _Arm, target_pos: np.ndarray, target_rot: np.ndarray) -> np.ndarray | None:
        """The arm's joints at the target, or a near solution (``dls_ik.solve``), solved without moving the live scene;
        None where the solve misses."""
        kinematics = mujoco_ik.kinematics(
            self._env.model,
            live_qpos=self._env.data.qpos,
            site_id=arm.site_id,
            qpos_ids=arm.qpos_ids,
            dof_ids=arm.dof_ids,
        )
        solution = dls_ik.solve(
            kinematics,
            measured_q=self._measured_q(arm),
            lower=arm.lower,
            upper=arm.upper,
            target_pos=target_pos,
            target_rot=target_rot,
        )
        if solution.fit is not dls_ik.Fit.MISS:
            return solution.q
        logger.debug(
            f'IK for the {arm.name} arm missed from either start: '
            f'{np.linalg.norm(solution.residual[:3]):.2e} m and {np.linalg.norm(solution.residual[3:]):.2e} rad '
            f'short of {target_pos.tolist()} from the measured joints'
        )
        return None

    def _observe(self, obs: dict[str, Any], task_eval: dict[str, Any]) -> dict[str, Any]:
        self._sync_sites()
        per_arm = np.asarray(obs[mapping.ABC_OBS_STATE]).reshape(len(self._arms), mapping.ARM_JOINTS + 1)
        self._measured_grips = np.array([aperture.flip_grip(opening) for opening in per_arm[:, -1]])
        payload: dict[str, Any] = {
            mapping.OBS_SIM_STATE: mujoco_state.integration_state(self._env.model, self._env.data),
            mapping.OBS_TASK_EVAL: protocol.numeric_signals(task_eval),
        }
        for index, arm in enumerate(self._arms):
            pos, rot = self._measured_eef(arm)
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rot).reshape(9))
            payload.update({
                protocol.arm_channel(protocol.OBS_JOINT_POS, arm.name): self._measured_q(arm),
                protocol.arm_channel(protocol.OBS_JOINT_VEL, arm.name): np.asarray(
                    self._env.data.qvel[arm.dof_ids], dtype=np.float32
                ),
                protocol.arm_channel(protocol.OBS_EEF_POS, arm.name): pos.astype(np.float32),
                protocol.arm_channel(protocol.OBS_EEF_QUAT, arm.name): quat.astype(np.float32),
                protocol.arm_channel(protocol.OBS_GRIP, arm.name): np.float32(self._measured_grips[index]),
            })
        payload.update({name: np.ascontiguousarray(frame) for name, frame in obs[mapping.ABC_OBS_IMAGES].items()})
        return payload

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
            self._key = None


def main() -> None:
    parser = argparse.ArgumentParser(description='Serve ABC over the env-server protocol.')
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--scene-hook', help='<file>.py:<function> to call with each ABC env after it is built')
    parser.add_argument('--scene-hook-kwargs', default='{}', help="JSON object of the hook's keyword arguments")
    args = parser.parse_args()
    hook = None if args.scene_hook is None else load_scene_hook(args.scene_hook, json.loads(args.scene_hook_kwargs))
    EnvServer(AbcEnv(hook), args.host, args.port).serve_forever()


if __name__ == '__main__':
    main()
