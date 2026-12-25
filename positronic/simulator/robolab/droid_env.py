"""The DROID rig in RoboLab's task scenes, as a robot module of the env server: ``env.py`` names the contract.

The env steps RoboLab's 8 joint-position values at 15 Hz. ``joint_pos`` passes through bit-identically, ``joint_vel``
anchors on the measured joints, ``hold`` re-commands them, and a pose solves through ``pose_ik`` once per step. Poses
are in the eef control frame (``eef_frame``): position env-local, rotation world. The camera sets that the
``cameras.py`` of a task library returns join RoboLab's presets for the reset token.
"""

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

import arm_action  # pyright: ignore[reportMissingImports]
import fr3_motion  # pyright: ignore[reportMissingImports]
import keys
import motion_fault  # pyright: ignore[reportMissingImports]
import motion_guard  # pyright: ignore[reportMissingImports]
import numpy as np
import pose_ik
import protocol  # pyright: ignore[reportMissingImports]
import torch  # pyright: ignore[reportMissingImports]

# ``env`` launches the Isaac app, so it comes before every isaaclab and robolab import.
from env import RobolabEnv, args
from isaaclab.utils.math import (  # pyright: ignore[reportMissingImports]
    matrix_from_quat,
    quat_from_matrix,
    quat_inv,
    quat_mul,
    subtract_frame_transforms,
)
from task_catalog import camera_sets

from robolab.core.utils.isaaclab_compat import as_torch, quat_wxyz_to_isaaclab  # pyright: ignore[reportMissingImports]
from robolab.registrations.droid import camera_presets  # pyright: ignore[reportMissingImports]
from robolab.registrations.droid.auto_env_registrations_jointpos import (  # pyright: ignore[reportMissingImports]
    auto_register_droid_envs,
)
from robolab.robots.droid import EEF_OFFSET_ROT, DroidCfg  # pyright: ignore[reportMissingImports]

logger = logging.getLogger(__name__)


@contextmanager
def _no_table_fixture() -> Iterator[None]:
    """Register a task library's task on no robot table fixture: its scene holds the robot base.

    RoboLab spawns the table fixture that the robot cfg names (``DroidCfg.table_fixture``) into every task scene
    when the task registers.
    """
    fixture, DroidCfg.table_fixture = DroidCfg.table_fixture, None
    try:
        yield
    finally:
        DroidCfg.table_fixture = fixture


class DroidEnv(RobolabEnv):
    """The DROID rig in a RoboLab task: one Franka arm with a Robotiq 2F-85 gripper, and the 8-dim jointpos action."""

    def __init__(self, max_envs: int = 1):
        super().__init__(max_envs)
        self._body_idx = None
        self._link0_idx = None
        self._eef_frame_idx = None
        self._eef_offset_rot = None
        self._far_past_limit_solves: list[int] = []  # per slot, this episode's IK solves with a joint far past a limit
        self._motion_guard = motion_guard.MotionGuard(0, fr3_motion.FR3_LIMITS)
        presets = {
            keys.WRIST_LEFT_RIGHT: camera_presets.WRIST_LEFT_RIGHT,
            keys.WRIST_LEFT: camera_presets.WRIST_LEFT,
            keys.WRIST_RIGHT: camera_presets.WRIST_RIGHT,
        }
        self._camera_sets = camera_sets(args.task_lib, presets, keys.CAMERA_SETS)

    def _register(self, task: str, cameras: str) -> None:
        if cameras not in self._camera_sets:
            sets = sorted(self._camera_sets)
            raise ValueError(f'no task library gives the camera set {cameras!r}; this server has {sets}')
        # A library task registers by its file path; RoboLab names the env by the Task class in that file.
        with _no_table_fixture() if task in self._catalog.library else nullcontext():
            auto_register_droid_envs(task=[self._catalog.register_target(task)], cameras=self._camera_sets[cameras])

    def _bind_robot(self) -> None:
        robot = self._robot
        self._joint_ids = [i for i, name in enumerate(robot.data.joint_names) if name.startswith('panda_joint')]
        self._body_idx = robot.data.body_names.index('base_link')  # the Robotiq gripper mount flange
        self._link0_idx = robot.data.body_names.index('panda_link0')
        self._eef_frame_idx = self._env.scene['frames'].data.target_frame_names.index('eef_frame')
        # One row per slot: isaaclab's quat ops require both operands to share a shape. RoboLab gives the offset as
        # wxyz, and the quat ops take Isaac Lab's own order.
        self._eef_offset_rot = quat_wxyz_to_isaaclab(
            torch.tensor([EEF_OFFSET_ROT] * self._num_envs, dtype=torch.float32, device=self._env.device)
        )
        self._grip = torch.zeros(self._num_envs, dtype=torch.float32, device=self._env.device)
        (self._gripper,) = self._env_cfg.contact_gripper
        self._far_past_limit_solves = [0] * self._num_envs
        self._motion_guard = motion_guard.MotionGuard(self._num_envs, fr3_motion.FR3_LIMITS)

    def _robot_meta(self) -> dict[str, Any]:
        return {}

    def _end_episode(self, slots: list[int] | None = None) -> None:
        """Print the count of this episode's IK solves with a joint far past a limit of each slot of ``slots``, or of
        every slot, then zero those counts and the target jumps of the motion guard."""
        self._motion_guard.reset(slots)
        for slot in range(len(self._far_past_limit_solves)) if slots is None else slots:
            solves, self._far_past_limit_solves[slot] = self._far_past_limit_solves[slot], 0
            if solves:
                print(
                    f'{self._episode_task} episode {self._episode} slot {slot}: {solves} IK solves with a joint '
                    f'more than {pose_ik.MAX_JOINT_STEP} rad past a limit',
                    file=sys.stderr,
                )

    def _arm_faults(self) -> list[str | None]:
        """Per slot, the fault of its arm state, or else the fault of its motion (``motion_fault.motion_faults``)."""
        faults = super()._arm_faults()
        data = self._robot.data
        motion = motion_fault.motion_faults(
            self._motion_guard,
            self._measured_q().cpu().numpy(),
            as_torch(data.joint_vel)[:, self._joint_ids].cpu().numpy(),
        )
        return [fault or moved for fault, moved in zip(faults, motion, strict=True)]

    def _action(self, actions: dict[int, dict[str, Any]]) -> torch.Tensor:
        wires = {slot: protocol.single_arm(action) for slot, action in actions.items()}
        for slot, wire in wires.items():
            self._grip[slot] = arm_action.applied_grip(wire[protocol.TARGET_GRIP], float(self._grip[slot]))
        act = torch.zeros(self._num_envs, 8, device=self._env.device)
        act[:, :7] = self._joint_targets({slot: wire[protocol.ROBOT_COMMAND] for slot, wire in wires.items()})
        slots = list(wires)
        self._motion_guard.command(act[slots, :7].cpu().numpy(), slots)
        # The binary gripper term closes above 0.5, so the wire grip ([0, 1], 1 = closed) feeds it as-is.
        act[:, 7] = self._grip
        return act

    def _arm_observations(self, proprio: dict[str, Any]) -> list[dict[str, Any]]:
        # The eef pose is reported in the control frame Cartesian commands arrive in (``eef_frame``: env-local
        # position, world quat wxyz), so the observed and commanded pose share a frame. The proprio group has
        # no joint velocities, so they read straight from the articulation.
        joint_vel = as_torch(self._robot.data.joint_vel)[:, self._joint_ids].cpu().numpy()
        return [
            {
                protocol.OBS_JOINT_POS: proprio['arm_joint_pos'][slot].cpu().numpy(),
                protocol.OBS_JOINT_VEL: joint_vel[slot],
                protocol.OBS_EEF_POS: proprio['eef_pos'][slot].cpu().numpy(),
                protocol.OBS_EEF_QUAT: proprio['eef_quat'][slot].cpu().numpy(),
                protocol.OBS_GRIP: float(proprio['gripper_pos'][slot, 0]),
            }
            for slot in range(self._num_envs)
        ]

    def _joint_targets(self, commands: dict[int, dict[str, Any]]) -> torch.Tensor:
        """The ``(num_envs, 7)`` absolute joint targets the substrate steps, from each slot's wire command.

        A slot with no command, with a command that ``arm_action.refusal`` names, or with targets that are not finite
        holds its measured joints.
        """
        measured = self._measured_q()
        targets = measured.clone()  # what ``hold`` commands, and the neutral row for every other case
        cur_pos, cur_quat = self._eef_pose()
        pose_pos, pose_quat = cur_pos.clone(), cur_quat.clone()
        pose_slots = []
        for slot, command in commands.items():
            if (reason := arm_action.refusal(command, len(self._joint_ids))) is not None:
                logger.warning(f'{command[protocol.COMMAND_TYPE]} command not applied, slot {slot} holds: {reason}')
                continue
            match command[protocol.COMMAND_TYPE]:
                case protocol.JOINT_POS:  # pass through untouched — bit-identical to RoboLab's own leaderboard stack
                    targets[slot] = torch.as_tensor(
                        command[protocol.COMMAND_JOINT_POS], dtype=torch.float32, device=self._env.device
                    )
                case protocol.JOINT_DELTA:  # a per-step joint delta (positronic applies ``JointDelta`` as q + dq)
                    dq = torch.as_tensor(
                        command[protocol.COMMAND_JOINT_DELTA], dtype=torch.float32, device=self._env.device
                    )
                    targets[slot] = measured[slot] + dq
                case protocol.HOLD:  # re-command the measured joints; a zero action drives the arm to zero
                    pass
                case protocol.CARTESIAN:
                    pose_pos[slot], pose_quat[slot] = self._wire_pose(command[protocol.COMMAND_POSE])
                    pose_slots.append(slot)
                case protocol.CARTESIAN_DELTA:
                    delta_pos, delta_quat = self._wire_pose(command[protocol.COMMAND_DELTA])
                    # The world-frame compose of positronic's ``CartesianDelta.apply``: translation adds and
                    # rotation left-multiplies onto the measured eef pose.
                    pose_pos[slot] = cur_pos[slot] + delta_pos
                    pose_quat[slot] = quat_mul(delta_quat.unsqueeze(0), cur_quat[slot].unsqueeze(0)).squeeze(0)
                    pose_slots.append(slot)
        if pose_slots:
            # ``pose_ik`` cannot solve from a faulted arm state or towards a pose that is not finite, so the slot holds.
            finite = torch.isfinite(pose_pos).all(dim=1) & torch.isfinite(pose_quat).all(dim=1)
            solvable = [slot for slot in pose_slots if finite[slot] and self._faults[slot] is None]
            if solvable:
                targets[solvable] = self._solve_ik(pose_pos, pose_quat, solvable)
        # The rig's driver refuses a command that is not finite. Holding it here keeps the clone's physics finite.
        # The row of a slot with a nonfinite fault stays not finite, because its measured joints are not finite.
        refused = ~torch.isfinite(targets).all(dim=1)
        targets[refused] = measured[refused]
        return targets

    def _solve_ik(self, target_pos: torch.Tensor, target_quat: torch.Tensor, slots: list[int]) -> torch.Tensor:
        """The ``(len(slots), 7)`` joint targets of ``pose_ik`` towards each slot's eef-control-frame pose.

        The solve tracks base_link in the panda_link0 frame. The commanded eef_frame orientation is un-offset first
        (``q_base = q_eef ⊗ R_offset⁻¹``, the ``run_abs_ik_demo.py`` conversion; positions are shared — the offset
        translation is zero). The flange-to-base_link transform comes from the measured joints and base_link pose.
        """
        robot = self._robot
        body_pos_w, body_quat_w = as_torch(robot.data.body_pos_w), as_torch(robot.data.body_quat_w)
        link0_pos_w = body_pos_w[:, self._link0_idx]
        link0_quat_w = body_quat_w[:, self._link0_idx]
        target = self._link0_poses(
            link0_pos_w,
            link0_quat_w,
            target_pos + self._env.scene.env_origins,
            quat_mul(target_quat, quat_inv(self._eef_offset_rot)),
        )
        measured = self._link0_poses(
            link0_pos_w, link0_quat_w, body_pos_w[:, self._body_idx], body_quat_w[:, self._body_idx]
        )
        joint_pos = self._measured_q().double().cpu().numpy()
        limits = as_torch(robot.data.joint_pos_limits)[:, self._joint_ids].double().cpu().numpy()
        targets = []
        for slot in slots:
            flange_to_tool = np.linalg.inv(pose_ik.panda_flange(joint_pos[slot])) @ measured[slot]
            lower, upper = limits[slot, :, 0], limits[slot, :, 1]
            past = np.maximum(np.maximum(lower - joint_pos[slot], joint_pos[slot] - upper), 0.0)
            if past.max() > pose_ik.MAX_JOINT_STEP:
                # The solve clamps such a joint to its limit. Print it, so that a physics fault stays visible.
                self._far_past_limit_solves[slot] += 1
                if self._far_past_limit_solves[slot] == 1:
                    print(
                        f'{self._episode_task} episode {self._episode} slot {slot}: joints '
                        f'{np.round(past, 3).tolist()} rad past their limits; the count of such solves follows at the '
                        'episode end',
                        file=sys.stderr,
                    )
            targets.append(pose_ik.joint_targets(target[slot], joint_pos[slot], flange_to_tool, lower, upper))
        return torch.as_tensor(np.stack(targets), dtype=torch.float32, device=self._env.device)

    @staticmethod
    def _link0_poses(link0_pos_w: torch.Tensor, link0_quat_w: torch.Tensor, pos_w: Any, quat_w: Any) -> np.ndarray:
        """World poses as ``(num_envs, 4, 4)`` poses in the panda_link0 frame."""
        pos, quat = subtract_frame_transforms(link0_pos_w, link0_quat_w, pos_w, quat_w)
        poses = np.tile(np.eye(4), (len(pos), 1, 1))
        poses[:, :3, :3] = matrix_from_quat(quat).double().cpu().numpy()
        poses[:, :3, 3] = pos.double().cpu().numpy()
        return poses

    def _eef_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Every slot's measured eef control-frame pose: env-local position ``(num_envs, 3)``, world-frame
        quat ``(num_envs, 4)`` in Isaac Lab's order."""
        frames = self._env.scene['frames'].data
        pos = as_torch(frames.target_pos_w)[:, self._eef_frame_idx] - self._env.scene.env_origins
        return pos, as_torch(frames.target_quat_w)[:, self._eef_frame_idx]

    def _wire_pose(self, vec: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """One slot's flat ``[translation(3), rotation_matrix(9)]`` wire pose as ``(pos (3,), quat (4,))``."""
        vec = torch.as_tensor(vec, dtype=torch.float32, device=self._env.device)
        return vec[:3], quat_from_matrix(vec[3:].reshape(1, 3, 3)).squeeze(0)
