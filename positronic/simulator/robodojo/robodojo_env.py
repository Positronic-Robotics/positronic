"""The env server's binding to RoboDojo: the RoboDojo eval episodes of one scene, one in each slot.

This module must work in RoboDojo's own interpreter without Positronic installed. It imports no RoboDojo module:
``serve.py`` builds RoboDojo's ``EvalEnv`` and gives this env a builder.

The slots of a batch share a task and a layout set, and one ``EvalEnv`` steps them together. Each slot has a layout and
a seed of its own. A slot whose episode ended repeats its last frame while the others go on.

The env drives the ``EvalEnv`` as RoboDojo's own eval client does. A reset runs ``EvalEnv.reset`` on the layout
and the seed of each draw, and then the hooks that RoboDojo's ``run_eval`` runs before the first action. A step is one
``take_action_batch`` over the slots whose episode goes on: RoboDojo moves each arm to its joint target over one control
period and checks the task. An episode ends at RoboDojo's own verdict: the task succeeds, the episode reaches the task's
step limit, or RoboDojo marks the episode unstable. The privileged fields of an observation come from RoboDojo's state
with no check evaluated again, because a check can change that state.

The env measures and drives each arm at link 6, in the env frame. A reset gives the root of each arm in that frame as
its mount. A step is RoboDojo's pose action when that action takes the command of each arm, and RoboDojo's joint action
otherwise. RoboDojo's IK solves each pose in both actions.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from positronic.simulator.env_server import arm_action, arm_fault, protocol, telemetry
    from positronic.simulator.env_server.server import EnvLost, EnvProtocol
    from positronic.simulator.robodojo import keys, task_catalog
else:
    import arm_action
    import arm_fault
    import keys
    import protocol
    import task_catalog
    import telemetry
    from server import EnvLost, EnvProtocol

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


@dataclass
class _Slot:
    """What the env keeps of the episode in one slot. ``grips`` holds the last grip applied to each arm.
    ``attempts`` is the number of the attempt that the slot is in, of ``max_attempts``: a reset for the layout of
    another slot does not count."""

    obs: dict[str, Any] = field(default_factory=dict)
    fault: str | None = None
    grips: dict[str, float] = field(default_factory=lambda: dict.fromkeys(keys.ARMS, 0.0))
    attempts: int = 1
    max_attempts: int = 1


class RobodojoEnv(EnvProtocol):
    """RoboDojo's tasks, at most ``max_envs`` episodes at a time.

    ``eval_env`` builds RoboDojo's ``EvalEnv`` for a task, a layout set and a count of slots. The env builds one when a
    reset asks for another of these than the env it holds. ``unstable_layout`` is the exception of RoboDojo's stability
    check, which RoboDojo raises when no slot is stable. The check can fail a layout in one reset and pass it in the
    next, so the env resets the batch again while a layout fails the check, up to ``DRAW_MAX_ATTEMPTS`` of the draw.
    An attempt of the draw above 1 leaves fewer resets. Each layout that fails the last reset ends its episode at the
    first step with ``keys.FAULT_UNSTABLE_LAYOUT``. An episode that RoboDojo marks unstable after a step ends with the
    same fault. The other slots go on.

    ``physics_failure`` gives why PhysX can simulate no more, or None. RoboDojo does not see such a failure, so the env
    asks after each reset and each step, and raises ``EnvLost``.
    """

    # The fields of the result of RoboDojo's IK, and its status for a solution.
    _IK_STATUS, _IK_SOLVED, _IK_JOINTS = 'status', 'Success', 'joint_value'
    # The most episodes at a time of a task. With 10 toasters in one scene, the GPU solver of Isaac Sim 6.0.1 crashes at
    # the first reset, and larger PhysX buffers do not help.
    _TASK_LIMITS = {'make_toast': 5}

    def __init__(
        self,
        root: Path,
        eval_env: Callable[[str, int, int], Any],
        unstable_layout: type[Exception],
        physics_failure: Callable[[], str | None],
        max_envs: int = 1,
    ):
        if max_envs < 1:
            raise ValueError(f'a server steps at least one episode, not {max_envs}')
        self._root = root
        self._eval_env = eval_env
        self._unstable_layout = unstable_layout
        self._physics_failure = physics_failure
        self._max_envs = max_envs
        self._key: tuple[str, int, int] | None = None
        self._native: Any = None
        self._slots: list[_Slot] = []

    @property
    def num_slots(self) -> int:
        return self._max_envs

    def tasks(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        return task_catalog.tasks(self._root, spec)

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

    def _joints(self, robot: Any, slot: int) -> tuple[np.ndarray, np.ndarray]:
        data, joints = self._articulation(robot), robot.arm_joint_indices
        return self._numpy(data.joint_pos[slot])[joints], self._numpy(data.joint_vel[slot])[joints]

    @staticmethod
    def _find_layouts_by_number(seed_manager: Any) -> None:
        """Make RoboDojo's ``SeedManager`` find the layout of an ``_EpisodeSeed`` by its ``layout``, not by the seed."""
        layout_of = seed_manager.get_seed_scene_info
        seed_manager.get_seed_scene_info = lambda seed: layout_of(seed.layout)

    @classmethod
    def _log_ik_failures(cls, manager: Any) -> None:
        """Make RoboDojo's IK log each pose that it cannot solve. RoboDojo's pose action then keeps the last target of
        the arm, and logs nothing."""
        solve_ik = manager.solve_ik

        def logged(target_pose: Any, env_idx: int, robot: Any, **kwargs: Any) -> dict[str, Any]:
            result = solve_ik(target_pose=target_pose, env_idx=env_idx, robot=robot, **kwargs)
            if result[cls._IK_STATUS] != cls._IK_SOLVED:
                pose = np.round(np.asarray(target_pose, dtype=np.float64), 4).tolist()
                logger.warning(
                    f'RoboDojo IK has no solution for the {robot.arm_name} of slot {env_idx} at {pose}, the arm holds'
                )
            return result

        manager.solve_ik = logged

    def _native_env(self, task: str, layout_set: int, num_envs: int) -> Any:
        key = (task, layout_set, num_envs)
        if self._key != key:
            self.close()
            self._native = self._eval_env(*key)
            self._find_layouts_by_number(self._native.seed_manager)
            self._log_ik_failures(self._native.robot_manager)
            self._key = key
        return self._native

    def _start_episode(self, native: Any) -> None:
        """The hooks that RoboDojo's ``run_eval`` runs before the first action, on a task that has them."""
        native.run_reward()
        if hasattr(native, 'get_score'):
            native.get_score()
        # A task with a support arm plans that arm's motion before the first action.
        if getattr(native, 'interact', False) and hasattr(native, 'query_support_arm_traj'):
            for slot in range(len(self._slots)):
                if not native.end_flag[slot]:
                    native.query_support_arm_traj(env_idx=slot)

    def _checks(self, slot: int) -> dict[str, Any]:
        """The ``keys.CHECKS`` field: the counters of RoboDojo's reward manager."""
        rewards = self._native.reward_manager
        # RoboDojo holds a query as [checks, target, count].
        # It holds a triggered query as (condition, checks, mode, status, target, count).
        queries, trigger_queries = rewards.query_list[slot], rewards.trigger_query_list[slot]
        return protocol.numeric_signals({
            keys.CHECKS_LEFT: len(rewards.check_list[slot]),
            keys.CHECKS_TRIGGER_LEFT: len(rewards.trigger_check_list[slot]),
            keys.CHECKS_FINAL_LEFT: len(rewards.final_check_list[slot]),
            keys.CHECKS_QUERY_COUNTS: [query[2] for query in queries],
            keys.CHECKS_QUERY_TARGETS: [query[1] for query in queries],
            keys.CHECKS_TRIGGER_QUERY_COUNTS: [query[5] for query in trigger_queries],
            keys.CHECKS_TRIGGER_QUERY_TARGETS: [query[4] for query in trigger_queries],
        })

    def _measured_grip(self, robot: Any, slot: int) -> float:
        """The measured closure of the gripper in [0, 1]: the inverse of how RoboDojo maps a gripper command."""
        gripper_q = float(self._numpy(self._articulation(robot).joint_pos[slot])[robot.gripper_joint_indices[0]])
        # RoboDojo maps a gripper command of 1 to its open end, and the sign of the gripper says which end of the joint
        # that is.
        gripper_sign, opens_up = 'sign', 1
        low, high = robot.gripper_scale
        opening = (gripper_q - low) / (high - low)
        if robot.gripper_move[gripper_sign] != opens_up:
            opening = 1.0 - opening
        return float(np.clip(1.0 - opening, 0.0, 1.0))

    def _commanded_grips(self, obs: dict[str, Any], slot: int) -> dict[str, np.float32]:
        """The ``keys.COMMANDED_GRIP`` field, from the last command of each joint group in a RoboDojo observation."""
        commands = obs['action']
        manager = self._native.robot_manager
        grips = {}
        for arm, robot in self._arms():
            name = manager.process_name(robot.gripper_name)
            if self._native.end_flag[slot] and name not in commands:
                # RoboDojo has no command before the robot's initial state, which a layout that fails the check never
                # gets. A policy still gets the observation of that layout, so it holds the measured opening.
                opening = 1.0 - self._measured_grip(robot, slot)
            else:
                opening = commands[name][0]
            grips[f'.{arm}'] = np.float32(opening)
        return grips

    def _flange_pose(self, robot: Any, slot: int) -> np.ndarray:
        """Link 6 of ``robot`` in the env frame, as [x, y, z, qw, qx, qy, qz]. RoboDojo measures and drives an arm
        there."""
        manager = self._native.robot_manager
        return np.asarray(manager.get_real_endpose(robot, env_idx_list=[slot], is_relative=True)[slot])

    def _observe(self, obs: dict[str, Any], slot: int) -> dict[str, Any]:
        """The wire observation of ``slot`` from its RoboDojo observation: each arm's state and measured grip, the
        last gripper command, the colour frame of each camera, and the privileged fields."""
        # The key of the camera frames in a RoboDojo observation, and of the colour image of each camera.
        vision, color = 'vision', 'color'
        payload: dict[str, Any] = {
            keys.OBJECT_POSE: object_poses(self._native, slot),
            keys.CHECKS: self._checks(slot),
            keys.PROCESS_SCORE: np.float32(self._native.reward_manager.get_score()[slot]),
            keys.COMMANDED_GRIP: self._commanded_grips(obs, slot),
        }
        for arm, robot in self._arms():
            q, dq = self._joints(robot, slot)
            pose = self._flange_pose(robot, slot)
            payload.update({
                protocol.arm_channel(protocol.OBS_JOINT_POS, arm): q,
                protocol.arm_channel(protocol.OBS_JOINT_VEL, arm): dq,
                protocol.arm_channel(protocol.OBS_EEF_POS, arm): pose[:3].astype(np.float32),
                protocol.arm_channel(protocol.OBS_EEF_QUAT, arm): pose[3:7].astype(np.float32),
                protocol.arm_channel(protocol.OBS_GRIP, arm): np.float32(self._measured_grip(robot, slot)),
            })
        for camera, frames in obs[vision].items():
            payload[camera] = np.ascontiguousarray(frames[color])
        return payload

    def _control_dt(self) -> float:
        # Each action spans ``collect_interval`` physics steps (``EvalEnv.process_control_info``).
        return float(self._native.obs_manager.collect_interval * self._native.dt)

    def _robot_meta(self) -> dict[str, Any]:
        """The root of each arm in the env frame, as its mount. Every slot has the same mounts."""
        first = 0
        origin = self._numpy(self._native.robot_manager.scene.env_origins[first])
        mounts = {}
        for arm, robot in self._arms():
            root = self._numpy(self._articulation(robot).root_link_pose_w[first])
            signal = protocol.arm_channel(protocol.ROBOT_STATE, arm) + protocol.JOINTS_SUFFIX
            mounts[signal] = protocol.mount(root[:3] - origin, root[3:7])
        return {protocol.MOUNTS: mounts}

    def _end_with_fault(self, slot: int, fault: str) -> None:
        """End the episode of ``slot``. RoboDojo gives an ended slot no action and no check."""
        self._slots[slot].fault = fault
        self._native.end_flag[slot], self._native.success[slot] = True, False

    def _check_physics(self) -> None:
        if (failure := self._physics_failure()) is not None:
            raise EnvLost(f'PhysX stopped: {failure}')

    class _EpisodeSeed(int):
        """The seed of an episode for ``EvalEnv.reset``, with the ``layout`` of the episode.

        RoboDojo takes one number for the layout file and for its random choices. ``_find_layouts_by_number`` gives the
        layout file its own number.
        """

        layout: int

        def __new__(cls, seed: int, layout: int) -> 'RobodojoEnv._EpisodeSeed':
            episode_seed = super().__new__(cls, seed)
            episode_seed.layout = layout
            return episode_seed

    def _reset_layouts(self, native: Any, seeds: dict[int, _EpisodeSeed]) -> None:
        """Reset ``native`` to the layout of each slot, and the whole batch again while RoboDojo finds one unstable."""
        resets = min(self._slots[slot].max_attempts - self._slots[slot].attempts + 1 for slot in seeds)
        for resets_left in reversed(range(resets)):
            # RoboDojo's eval closes the env after each episode, and the next reset launches the scene again.
            if native.sim is not None:
                native.close()
            try:
                # RoboDojo ends a slot with no seed at once.
                native.reset(seed=[seeds.get(slot) for slot in range(len(self._slots))])
            except self._unstable_layout:
                unstable = set(seeds)
            else:
                unstable = set(native.unstable_envs)
            finally:
                self._check_physics()
            if not unstable:
                return
            layouts = [seeds[slot].layout for slot in sorted(unstable)]
            logger.warning(f'layouts {layouts} are unstable after a reset, with {resets_left} more resets allowed')
            for slot in unstable:
                if resets_left:
                    self._slots[slot].attempts += 1
                else:
                    self._end_with_fault(slot, keys.FAULT_UNSTABLE_LAYOUT)

    @telemetry.traced(telemetry.SPAN_ENV_RESET)
    def reset(self, token: dict[str, Any], draws: dict[int, Any], slots: int | None = None) -> dict[str, Any]:
        # The key of the text that the layout draws, in a RoboDojo observation.
        instruction = 'instruction'
        num_envs = self._max_envs if slots is None else slots
        if not 1 <= num_envs <= self._max_envs:
            raise ValueError(f'{num_envs} slots asked for, but this server steps 1 to {self._max_envs}')
        task = token[keys.TOKEN_TASK]
        if num_envs > (limit := self._TASK_LIMITS.get(task, num_envs)):
            raise ValueError(f'Isaac Sim steps at most {limit} episodes of {task} at once, not {num_envs}')
        native = self._native_env(task, int(token[keys.TOKEN_LAYOUT_SET]), num_envs)
        self._slots = [_Slot() for _ in range(num_envs)]
        for slot, draw in draws.items():
            self._slots[slot].attempts = draw[keys.DRAW_ATTEMPT]
            self._slots[slot].max_attempts = draw[keys.DRAW_MAX_ATTEMPTS]
        self._reset_layouts(
            native,
            {slot: self._EpisodeSeed(draw[keys.DRAW_SEED], draw[keys.DRAW_LAYOUT]) for slot, draw in draws.items()},
        )
        if any(self._slots[slot].fault is None for slot in draws):
            self._start_episode(native)
        observations = native.get_obs_batch(env_idx_list=list(range(num_envs)))
        for slot, obs in enumerate(observations):
            self._slots[slot].obs = self._observe(obs, slot)
        return {
            protocol.SLOTS: [
                {protocol.FRAME_OBS: slot.obs, protocol.FRAME_GOAL: obs[instruction]}
                for slot, obs in zip(self._slots, observations, strict=True)
            ],
            protocol.FRAME_META: {},
            protocol.FRAME_ROBOT_META: self._robot_meta(),
            protocol.FRAME_CONTROL_DT: self._control_dt(),
        }

    @staticmethod
    def _native_pose(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """A pose as RoboDojo takes it: [x, y, z, qw, qx, qy, qz]."""
        return np.concatenate([pos, Rotation.from_matrix(rot).as_quat(scalar_first=True)])

    def _read_flange(self, robot: Any, slot: int) -> tuple[np.ndarray, np.ndarray]:
        pose = self._flange_pose(robot, slot)
        return pose[:3], Rotation.from_quat(pose[3:7], scalar_first=True).as_matrix()

    def _pose_action(self, commands: dict[str, dict[str, Any]], slot: int) -> dict[str, np.ndarray] | None:
        """RoboDojo's pose action: the target of link 6 of each arm in the env frame. None when an arm has a command
        of another type, or a pose that the env refuses."""
        native = {}
        for arm, robot in self._arms():
            command = commands[arm]
            if command[protocol.COMMAND_TYPE] not in (protocol.CARTESIAN, protocol.CARTESIAN_DELTA):
                return None
            try:
                pos, rot = arm_action.pose_target(command, lambda robot=robot: self._read_flange(robot, slot))
            except arm_action.Refused:
                return None
            native[keys.POSE_TARGET.format(arm=arm)] = self._native_pose(pos, rot)
        return native

    def _solve(self, robot: Any, slot: int, pos: np.ndarray, rot: np.ndarray) -> np.ndarray | None:
        """The joints at which RoboDojo's IK puts link 6 of ``robot`` at the pose, or None with no solution."""
        manager = self._native.robot_manager
        result = manager.solve_ik(target_pose=self._native_pose(pos, rot), env_idx=slot, robot=robot)
        return np.asarray(result[self._IK_JOINTS]) if result[self._IK_STATUS] == self._IK_SOLVED else None

    def _joint_action(self, commands: dict[str, dict[str, Any]], slot: int) -> dict[str, np.ndarray]:
        """RoboDojo's joint action: the joint targets of each arm. RoboDojo's IK solves a pose."""
        manager = self._native.robot_manager
        native = {}
        for arm, robot in self._arms():
            command = commands[arm]
            targets = arm_action.arm_targets(
                command,
                self._joints(robot, slot)[0],
                ik=lambda pos, rot, robot=robot: self._solve(robot, slot, pos, rot),
                read_eef=lambda robot=robot: self._read_flange(robot, slot),
            )
            if targets.refusal is not None:
                kind = command[protocol.COMMAND_TYPE]
                logger.warning(f'{kind} command not applied, the {arm} arm of slot {slot} holds: {targets.refusal}')
            native[manager.process_name(robot.arm_name)] = targets.q.astype(np.float64)
        return native

    def _native_action(self, action: dict[str, Any], slot: int) -> dict[str, np.ndarray]:
        """RoboDojo's action for ``slot``: the pose action when it takes the command of each arm, else the joint action,
        and the gripper command of each arm with 1 for open."""
        arms = self._arms()
        channels = {
            protocol.arm_channel(channel, arm)
            for arm, _ in arms
            for channel in (protocol.ROBOT_COMMAND, protocol.TARGET_GRIP)
        }
        if extra := sorted(set(action) - channels):
            raise ValueError(f'the RoboDojo env has no action channels {extra}')
        commands = {arm: action[protocol.arm_channel(protocol.ROBOT_COMMAND, arm)] for arm, _ in arms}
        native = self._pose_action(commands, slot)
        if native is None:
            native = self._joint_action(commands, slot)
        manager, grips = self._native.robot_manager, self._slots[slot].grips
        for arm, robot in arms:
            # RoboDojo refuses a whole batch for one gripper command that is not finite.
            grips[arm] = arm_action.applied_grip(action[protocol.arm_channel(protocol.TARGET_GRIP, arm)], grips[arm])
            native[manager.process_name(robot.gripper_name)] = np.array([np.clip(1.0 - grips[arm], 0.0, 1.0)])
        return native

    def _arm_faults(self, slots: list[int]) -> list[str | None]:
        """The fault of the arm state of each of ``slots`` after a step, over every joint of the arms that the policy
        drives."""
        joint_pos, joint_vel, limits = [], [], []
        for _, robot in self._arms():
            data, joints = self._articulation(robot), np.ix_(slots, robot.arm_joint_indices)
            joint_pos.append(self._numpy(data.joint_pos)[joints])
            joint_vel.append(self._numpy(data.joint_vel)[joints])
            limits.append(self._numpy(data.joint_pos_limits)[joints])
        return arm_fault.arm_faults(
            np.concatenate(joint_pos, axis=1),
            np.concatenate(joint_vel, axis=1),
            np.concatenate(limits, axis=1),
            self._control_dt(),
        )

    def _advance(self, actions: dict[int, dict[str, Any]]) -> None:
        """Apply ``actions`` to their slots for one control period, and keep the new observation of each."""
        native, slots = self._native, list(actions)
        native_actions = [self._native_action(action, slot) for slot, action in actions.items()]
        native.take_action_batch(native_actions, env_idx_list=slots)
        self._check_physics()
        for slot, arm_state_fault in zip(slots, self._arm_faults(slots), strict=True):
            # RoboDojo's ``run_eval`` leaves an env that it marks unstable out of its count, as it does at reset.
            fault = keys.FAULT_UNSTABLE_LAYOUT if slot in native.unstable_envs else arm_state_fault
            if fault is not None:
                self._end_with_fault(slot, fault)
        # RoboDojo can fail to observe an arm state that is not finite, so a slot with a fault keeps its last
        # observation.
        observed = [slot for slot in slots if self._slots[slot].fault is None]
        if observed:
            for slot, obs in zip(observed, native.get_obs_batch(env_idx_list=observed), strict=True):
                self._slots[slot].obs = self._observe(obs, slot)

    def _step_frame(self, index: int) -> dict[str, Any]:
        slot, ended = self._slots[index], bool(self._native.end_flag[index])
        frame = {
            protocol.FRAME_OBS: slot.obs,
            protocol.FRAME_DONE: ended,
            protocol.FRAME_SUCCESS: ended and bool(self._native.success[index]),
            keys.LAYOUT_ATTEMPTS: slot.attempts,
        }
        if slot.fault is not None:
            frame[protocol.FRAME_FAULT] = slot.fault
        return frame

    @telemetry.traced(telemetry.SPAN_ENV_STEP)
    def step(self, actions: dict[int, dict[str, Any]]) -> dict[str, Any]:
        running = {slot: action for slot, action in actions.items() if not self._native.end_flag[slot]}
        if running:
            self._advance(running)
        return {
            protocol.SLOTS: [self._step_frame(slot) for slot in range(len(self._slots))],
            protocol.FRAME_CONTROL_DT: self._control_dt(),
        }

    def close(self) -> None:
        # An env that never launched its scene has nothing to release, and RoboDojo's close expects a scene.
        if self._native is not None and self._native.sim is not None:
            self._native.close()
        self._native = None
        self._key = None
