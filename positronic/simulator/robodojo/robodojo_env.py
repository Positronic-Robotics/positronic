"""The env server's binding to RoboDojo: one RoboDojo eval episode per reset, in one slot.

This module must work in RoboDojo's own interpreter without Positronic installed. It imports no RoboDojo module:
``serve.py`` builds RoboDojo's ``EvalEnv`` and gives this env a builder.

The env drives the ``EvalEnv`` as RoboDojo's own eval client does. A reset runs ``EvalEnv.reset`` on the draw's
layout, and then the hooks that RoboDojo's ``run_eval`` runs before the first action. A step is one
``take_action_batch``: RoboDojo moves each arm to its joint target over one control period and checks the task. The
episode ends at RoboDojo's own verdict: the task succeeds, the episode reaches the task's step limit, or RoboDojo marks
the episode unstable. The privileged fields of an observation come from RoboDojo's state with no check evaluated again,
because a check can change that state.

The env measures and drives each arm at link 6, in the env frame. A reset gives the root of each arm in that frame as
its mount. A step is RoboDojo's pose action when that action takes the command of each arm, and RoboDojo's joint action
otherwise. RoboDojo's IK solves each pose in both actions.
"""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from positronic.simulator.env_server import arm_action, arm_fault, protocol, telemetry
    from positronic.simulator.env_server.server import EnvProtocol
    from positronic.simulator.robodojo import keys, task_catalog
else:
    import arm_action
    import arm_fault
    import keys
    import protocol
    import task_catalog
    import telemetry
    from server import EnvProtocol

logger = logging.getLogger(__name__)


def object_poses(native: Any, env: int) -> dict[str, np.ndarray]:
    """The ``keys.OBJECT_POSE`` field of the episode in slot ``env`` of RoboDojo's ``native`` env: the pose of each
    object of the layout, read as RoboDojo's checks read it."""
    # The fields of an object's record in RoboDojo's layout. Clutter has no label.
    label, instance = 'label', 'inst_name'
    layout = native.scene_manager.layout_manager
    poses: dict[str, np.ndarray] = {}
    for records in layout.object_records_by_type.values():
        for record in records.layout_records_by_env[env]:
            name = f'.{record.get(label, record[instance])}'
            if name in poses:
                raise ValueError(f'two objects of the layout have the name {name[1:]!r}')
            pos, quat = layout.get_instance_pose(env, inst_name=record[instance])
            # RoboDojo gives no pose for a fluid or a dynamic object.
            if pos is not None:
                poses[name] = np.concatenate([pos, quat]).astype(np.float32)
    return poses


class RobodojoEnv(EnvProtocol):
    """RoboDojo's tasks, one episode at a time.

    ``eval_env`` builds RoboDojo's ``EvalEnv`` for a task and a layout set. The env builds one when a reset names
    another task or layout set than the env it holds. ``unstable_layout`` is the exception of RoboDojo's stability
    check. The env resets a layout that fails the check again, up to ``_LAYOUT_ATTEMPTS`` attempts. A layout that fails
    each attempt ends its episode at the first step with ``keys.FAULT_UNSTABLE_LAYOUT``. An episode that RoboDojo marks
    unstable after a step ends with the same fault.
    """

    # The slot of the one episode that the env runs, as RoboDojo indexes its envs.
    _ENV = 0
    # The most resets of one layout. The check can fail a layout in one reset and pass it in the next.
    _LAYOUT_ATTEMPTS = 3
    # The fields of the result of RoboDojo's IK, and its status for a solution.
    _IK_STATUS, _IK_SOLVED, _IK_JOINTS = 'status', 'Success', 'joint_value'

    def __init__(self, root: Path, eval_env: Callable[[str, int], Any], unstable_layout: type[Exception]):
        self._root = root
        self._eval_env = eval_env
        self._unstable_layout = unstable_layout
        self._key: tuple[str, int] | None = None
        self._native: Any = None
        self._fault: str | None = None
        self._attempts = 0
        self._grips = self._open_grips()

    def tasks(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        return task_catalog.tasks(self._root, spec)

    @staticmethod
    def _open_grips() -> dict[str, float]:
        """The grip of each arm at the start of an episode."""
        return dict.fromkeys(keys.ARMS, 0.0)

    @staticmethod
    def _numpy(tensor: Any) -> np.ndarray:
        """An Isaac Lab tensor on the host, as RoboDojo reads its articulation data."""
        return np.asarray(tensor.cpu(), dtype=np.float32)

    def _arms(self) -> list[tuple[str, Any]]:
        """The wire name and the RoboDojo robot of each arm that the policy drives."""
        # RoboDojo's type of a robot that the policy drives. A support arm, which the task drives, has another type.
        target_robot = 'target'
        robots = self._native.robot_manager.robot_list
        return [(robot.arm_name.split('_')[0], robot) for robot in robots if robot.type == target_robot]

    def _articulation(self, robot: Any) -> Any:
        manager = self._native.robot_manager
        return manager.robot_key[manager.robot_list.index(robot)].data

    def _joints(self, robot: Any) -> tuple[np.ndarray, np.ndarray]:
        data, joints = self._articulation(robot), robot.arm_joint_indices
        return self._numpy(data.joint_pos[self._ENV])[joints], self._numpy(data.joint_vel[self._ENV])[joints]

    @classmethod
    def _log_ik_failures(cls, manager: Any) -> None:
        """Make RoboDojo's IK log each pose that it cannot solve. RoboDojo's pose action then keeps the last target of
        the arm, and logs nothing."""
        solve_ik = manager.solve_ik

        def logged(target_pose: Any, env_idx: int, robot: Any, **kwargs: Any) -> dict[str, Any]:
            result = solve_ik(target_pose=target_pose, env_idx=env_idx, robot=robot, **kwargs)
            if result[cls._IK_STATUS] != cls._IK_SOLVED:
                pose = np.round(np.asarray(target_pose, dtype=np.float64), 4).tolist()
                logger.warning(f'RoboDojo IK has no solution for the {robot.arm_name} at {pose}, the arm holds')
            return result

        manager.solve_ik = logged

    def _native_env(self, task: str, layout_set: int) -> Any:
        if self._key != (task, layout_set):
            self.close()
            self._native = self._eval_env(task, layout_set)
            self._log_ik_failures(self._native.robot_manager)
            self._key = (task, layout_set)
        return self._native

    def _start_episode(self, native: Any) -> None:
        """The hooks that RoboDojo's ``run_eval`` runs before the first action, on a task that has them."""
        native.run_reward()
        if hasattr(native, 'get_score'):
            native.get_score()
        # A task with a support arm plans that arm's motion before the first action.
        if getattr(native, 'interact', False) and hasattr(native, 'query_support_arm_traj'):
            native.query_support_arm_traj(env_idx=self._ENV)

    @staticmethod
    def _closure(robot: Any, gripper_q: float) -> float:
        """The measured closure of the gripper in [0, 1]: the inverse of how RoboDojo maps a gripper command."""
        # RoboDojo maps a gripper command of 1 to its open end, and the sign of the gripper says which end of the joint
        # that is.
        gripper_sign, opens_up = 'sign', 1
        low, high = robot.gripper_scale
        opening = (gripper_q - low) / (high - low)
        if robot.gripper_move[gripper_sign] != opens_up:
            opening = 1.0 - opening
        return float(np.clip(1.0 - opening, 0.0, 1.0))

    def _checks(self) -> dict[str, Any]:
        """The ``keys.CHECKS`` field: the counters of RoboDojo's reward manager."""
        rewards, env = self._native.reward_manager, self._ENV
        # RoboDojo holds a query as [checks, target, count].
        # It holds a triggered query as (condition, checks, mode, status, target, count).
        queries, trigger_queries = rewards.query_list[env], rewards.trigger_query_list[env]
        return protocol.numeric_signals({
            keys.CHECKS_LEFT: len(rewards.check_list[env]),
            keys.CHECKS_TRIGGER_LEFT: len(rewards.trigger_check_list[env]),
            keys.CHECKS_FINAL_LEFT: len(rewards.final_check_list[env]),
            keys.CHECKS_QUERY_COUNTS: [query[2] for query in queries],
            keys.CHECKS_QUERY_TARGETS: [query[1] for query in queries],
            keys.CHECKS_TRIGGER_QUERY_COUNTS: [query[5] for query in trigger_queries],
            keys.CHECKS_TRIGGER_QUERY_TARGETS: [query[4] for query in trigger_queries],
        })

    def _commanded_grips(self, obs: dict[str, Any]) -> dict[str, np.float32]:
        """The ``keys.COMMANDED_GRIP`` field, from the last command of each joint group in a RoboDojo observation."""
        commands = obs['action']
        manager = self._native.robot_manager
        grips = {}
        for arm, robot in self._arms():
            # RoboDojo has no command before the robot's initial state, which a layout that fails the check never gets.
            if (command := commands.get(manager.process_name(robot.gripper_name))) is not None:
                grips[f'.{arm}'] = np.float32(command[0])
        return grips

    def _flange_pose(self, robot: Any) -> np.ndarray:
        """Link 6 of ``robot`` in the env frame, as [x, y, z, qw, qx, qy, qz]. RoboDojo measures and drives an arm
        there."""
        manager = self._native.robot_manager
        return np.asarray(manager.get_real_endpose(robot, env_idx_list=[self._ENV], is_relative=True)[self._ENV])

    def _observe(self, obs: dict[str, Any]) -> dict[str, Any]:
        """The wire observation: each arm's state and measured grip, the colour frame of each camera, and the
        privileged fields."""
        # The key of the camera frames in a RoboDojo observation, and of the colour image of each camera.
        vision, color = 'vision', 'color'
        payload: dict[str, Any] = {
            keys.OBJECT_POSE: object_poses(self._native, self._ENV),
            keys.CHECKS: self._checks(),
            keys.PROCESS_SCORE: np.float32(self._native.reward_manager.get_score()[self._ENV]),
            keys.COMMANDED_GRIP: self._commanded_grips(obs),
        }
        for arm, robot in self._arms():
            q, dq = self._joints(robot)
            pose = self._flange_pose(robot)
            gripper_q = self._numpy(self._articulation(robot).joint_pos[self._ENV])[robot.gripper_joint_indices[0]]
            payload.update({
                protocol.arm_channel(protocol.OBS_JOINT_POS, arm): q,
                protocol.arm_channel(protocol.OBS_JOINT_VEL, arm): dq,
                protocol.arm_channel(protocol.OBS_EEF_POS, arm): pose[:3].astype(np.float32),
                protocol.arm_channel(protocol.OBS_EEF_QUAT, arm): pose[3:7].astype(np.float32),
                protocol.arm_channel(protocol.OBS_GRIP, arm): np.float32(self._closure(robot, float(gripper_q))),
            })
        for camera, frames in obs[vision].items():
            payload[camera] = np.ascontiguousarray(frames[color])
        return payload

    def _control_dt(self) -> float:
        # Each action spans ``collect_interval`` physics steps (``EvalEnv.process_control_info``).
        return float(self._native.obs_manager.collect_interval * self._native.dt)

    def _robot_meta(self) -> dict[str, Any]:
        """The root of each arm in the env frame, as its mount."""
        origin = self._numpy(self._native.robot_manager.scene.env_origins[self._ENV])
        mounts = {}
        for arm, robot in self._arms():
            root = self._numpy(self._articulation(robot).root_link_pose_w[self._ENV])
            signal = protocol.arm_channel(protocol.ROBOT_STATE, arm) + protocol.JOINTS_SUFFIX
            mounts[signal] = protocol.mount(root[:3] - origin, root[3:7])
        return {protocol.MOUNTS: mounts}

    def _reset_layout(self, native: Any, layout: int) -> None:
        """Reset ``native`` to ``layout``, and again while RoboDojo finds it unstable. ``_fault`` holds the outcome."""
        for attempt in range(1, self._LAYOUT_ATTEMPTS + 1):
            self._attempts = attempt
            # RoboDojo's eval closes the env after each episode, and the next reset launches the scene again.
            if native.sim is not None:
                native.close()
            try:
                native.reset(seed=[layout])
            except self._unstable_layout:
                self._fault = keys.FAULT_UNSTABLE_LAYOUT
                logger.warning(f'layout {layout} is unstable in attempt {attempt} of {self._LAYOUT_ATTEMPTS}')
            else:
                self._fault = None
                return

    @telemetry.traced(telemetry.SPAN_ENV_RESET)
    def reset(self, token: dict[str, Any], draws: dict[int, Any], slots: int | None = None) -> dict[str, Any]:
        # The key of the text that the layout draws, in a RoboDojo observation.
        instruction = 'instruction'
        native = self._native_env(token[keys.TOKEN_TASK], int(token[keys.TOKEN_LAYOUT_SET]))
        self._grips = self._open_grips()
        self._reset_layout(native, int(draws[self._ENV][keys.DRAW_LAYOUT]))
        if self._fault is None:
            self._start_episode(native)
        obs = native.get_obs_batch(env_idx_list=[self._ENV])[0]
        return {
            protocol.SLOTS: [{protocol.FRAME_OBS: self._observe(obs), protocol.FRAME_GOAL: obs[instruction]}],
            protocol.FRAME_META: {},
            protocol.FRAME_ROBOT_META: self._robot_meta(),
            protocol.FRAME_CONTROL_DT: self._control_dt(),
        }

    @staticmethod
    def _native_pose(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """A pose as RoboDojo takes it: [x, y, z, qw, qx, qy, qz]."""
        return np.concatenate([pos, Rotation.from_matrix(rot).as_quat(scalar_first=True)])

    def _read_flange(self, robot: Any) -> tuple[np.ndarray, np.ndarray]:
        pose = self._flange_pose(robot)
        return pose[:3], Rotation.from_quat(pose[3:7], scalar_first=True).as_matrix()

    def _pose_action(self, commands: dict[str, dict[str, Any]]) -> dict[str, np.ndarray] | None:
        """RoboDojo's pose action: the target of link 6 of each arm in the env frame. None when an arm has a command
        of another type, or a pose that the env refuses."""
        native = {}
        for arm, robot in self._arms():
            command = commands[arm]
            if command[protocol.COMMAND_TYPE] not in (protocol.CARTESIAN, protocol.CARTESIAN_DELTA):
                return None
            try:
                pos, rot = arm_action.pose_target(command, lambda robot=robot: self._read_flange(robot))
            except arm_action.Refused:
                return None
            native[keys.POSE_TARGET.format(arm=arm)] = self._native_pose(pos, rot)
        return native

    def _solve(self, robot: Any, pos: np.ndarray, rot: np.ndarray) -> np.ndarray | None:
        """The joints at which RoboDojo's IK puts link 6 of ``robot`` at the pose, or None with no solution."""
        manager = self._native.robot_manager
        result = manager.solve_ik(target_pose=self._native_pose(pos, rot), env_idx=self._ENV, robot=robot)
        return np.asarray(result[self._IK_JOINTS]) if result[self._IK_STATUS] == self._IK_SOLVED else None

    def _joint_action(self, commands: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
        """RoboDojo's joint action: the joint targets of each arm. RoboDojo's IK solves a pose."""
        manager = self._native.robot_manager
        native = {}
        for arm, robot in self._arms():
            command = commands[arm]
            targets = arm_action.arm_targets(
                command,
                self._joints(robot)[0],
                ik=lambda pos, rot, robot=robot: self._solve(robot, pos, rot),
                read_eef=lambda robot=robot: self._read_flange(robot),
            )
            if targets.refusal is not None:
                kind = command[protocol.COMMAND_TYPE]
                logger.warning(f'{kind} command not applied, the {arm} arm holds: {targets.refusal}')
            native[manager.process_name(robot.arm_name)] = targets.q.astype(np.float64)
        return native

    def _native_action(self, action: dict[str, Any]) -> dict[str, np.ndarray]:
        """RoboDojo's action: the pose action when it takes the command of each arm, else the joint action, and the
        gripper command of each arm with 1 for open."""
        arms = self._arms()
        channels = {
            protocol.arm_channel(channel, arm)
            for arm, _ in arms
            for channel in (protocol.ROBOT_COMMAND, protocol.TARGET_GRIP)
        }
        if extra := sorted(set(action) - channels):
            raise ValueError(f'the RoboDojo env has no action channels {extra}')
        commands = {arm: action[protocol.arm_channel(protocol.ROBOT_COMMAND, arm)] for arm, _ in arms}
        native = self._pose_action(commands)
        if native is None:
            native = self._joint_action(commands)
        manager = self._native.robot_manager
        for arm, robot in arms:
            grip = arm_action.applied_grip(action[protocol.arm_channel(protocol.TARGET_GRIP, arm)], self._grips[arm])
            self._grips[arm] = grip
            native[manager.process_name(robot.gripper_name)] = np.array([np.clip(1.0 - grip, 0.0, 1.0)])
        return native

    def _arm_fault(self) -> str | None:
        """The fault of the arm state after a step, over every joint of the arms that the policy drives."""
        joint_pos, joint_vel, limits = [], [], []
        for _, robot in self._arms():
            q, dq = self._joints(robot)
            joint_pos.append(q)
            joint_vel.append(dq)
            limits.append(self._numpy(self._articulation(robot).joint_pos_limits[self._ENV])[robot.arm_joint_indices])
        (fault,) = arm_fault.arm_faults(
            np.concatenate(joint_pos)[None],
            np.concatenate(joint_vel)[None],
            np.concatenate(limits)[None],
            self._control_dt(),
        )
        return fault

    @telemetry.traced(telemetry.SPAN_ENV_STEP)
    def step(self, actions: dict[int, dict[str, Any]]) -> dict[str, Any]:
        (action,) = actions.values()  # the env runs one episode, so the server serves one slot
        native = self._native
        if self._fault is None:
            native.take_action_batch([self._native_action(action)], env_idx_list=[self._ENV])
            # RoboDojo's ``run_eval`` leaves an env that it marks unstable out of its count, as it does at reset.
            self._fault = keys.FAULT_UNSTABLE_LAYOUT if self._ENV in native.unstable_envs else self._arm_fault()
        ended = bool(native.end_flag[self._ENV]) or self._fault is not None
        slot = {
            protocol.FRAME_OBS: self._observe(native.get_obs_batch(env_idx_list=[self._ENV])[0]),
            protocol.FRAME_DONE: ended,
            protocol.FRAME_SUCCESS: ended and self._fault is None and bool(native.success[self._ENV]),
            keys.LAYOUT_ATTEMPTS: self._attempts,
        }
        if self._fault is not None:
            slot[protocol.FRAME_FAULT] = self._fault
        return {protocol.SLOTS: [slot], protocol.FRAME_CONTROL_DT: self._control_dt()}

    def close(self) -> None:
        # An env that never launched its scene has nothing to release, and RoboDojo's close expects a scene.
        if self._native is not None and self._native.sim is not None:
            self._native.close()
        self._native = None
        self._key = None
