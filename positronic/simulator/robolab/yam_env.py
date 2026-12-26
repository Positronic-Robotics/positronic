"""The two-arm YAM robot of ``yam_spec`` in RoboLab's task scenes, as a robot module of the env server: ``env.py``
names the contract.

The env steps the 14 values of ``yam_spec.ACTION_TERMS``, from one command and one grip per arm on the
``protocol.arm_channel`` channels. A pose solves to the joints of its arm through ``dls_ik`` once per step. Every
pose is in the world frame of the env's station (``yam_spec.Station.root_in_world``), and ``robot_meta`` carries the
arm mounts in that frame. The YAM renders its own three cameras, also for a task library's task, and keeps its stand
fixture there. ``YamEnv`` stands at the YAM rig (``yam_spec.YAMBOX``), ``YamAbcEnv`` at the station of Amazon ABC's
scenes (``yam_spec.ABC``).
"""

import functools
import tempfile
from pathlib import Path
from typing import Any

import keys
import numpy as np
import protocol  # pyright: ignore[reportMissingImports]
import torch  # pyright: ignore[reportMissingImports]
import yam_spec

# ``env`` launches the Isaac app, so it comes before ``yam_robolab`` and its isaaclab and robolab imports.
from env import RobolabEnv
from yam_robolab import apply_look, convert, register_envs

from robolab.core.utils.isaaclab_compat import as_torch  # pyright: ignore[reportMissingImports]


class YamEnv(RobolabEnv):
    """The two-arm YAM robot of ``yam_spec`` at ``STATION`` in a RoboLab task, with the 14-value joint position action.

    The robot root is at the env origin, so the server adds ``STATION.root_in_world`` to every position.
    """

    STATION = yam_spec.YAMBOX

    def __init__(self, max_envs: int = 1):
        super().__init__(max_envs)
        self._ENV_IN_WORLD = np.asarray(self.STATION.root_in_world, dtype=np.float32)
        # The robot USD is converted once per server, into a directory of its own.
        robot_usd, stand_usd = convert(Path(tempfile.mkdtemp(prefix='robolab-yam-')), self.STATION)
        self._register_envs = functools.partial(
            register_envs, robot_usd=robot_usd, stand_usd=stand_usd, station=self.STATION
        )

    def _register(self, task: str, cameras: str) -> None:
        keys.camera_set(keys.YAM, cameras)  # a set of another robot fails; the YAM renders its own cameras
        # A library task registers by its file path, and keeps the YAM stand fixture.
        self._register_envs([self._catalog.register_target(task)])

    def _build(
        self, task: str, instruction_type: str, episode_length_s: float | None, cameras: str, num_envs: int
    ) -> None:
        super()._build(task, instruction_type, episode_length_s, cameras, num_envs)
        apply_look(self.STATION)

    def _bind_robot(self) -> None:
        names = self._robot.data.joint_names
        self._joint_ids = [names.index(f'{side}_{joint}') for side in yam_spec.SIDES for joint in yam_spec.ARM_JOINTS]
        self._grip = torch.zeros(self._num_envs, len(yam_spec.SIDES), dtype=torch.float32, device=self._env.device)
        self._gripper = yam_spec.CONTACT_GRIPPERS

    def _robot_meta(self) -> dict[str, Any]:
        # The client holds the arm model, so the meta holds only where each arm stands. No station turns an arm base.
        return {
            protocol.MOUNTS: {
                protocol.arm_channel(protocol.ROBOT_STATE, side) + protocol.JOINTS_SUFFIX: protocol.mount(
                    np.add(yam_spec.mount_xyz(side, self.STATION), self._ENV_IN_WORLD), (1.0, 0.0, 0.0, 0.0)
                )
                for side in yam_spec.SIDES
            }
        }

    def _action(self, actions: dict[int, dict[str, Any]]) -> torch.Tensor:
        # Every slot's measured joints per arm, (num_envs, arms, 6).
        measured = self._measured_q().cpu().numpy().reshape(self._num_envs, len(yam_spec.SIDES), -1)
        # A slot with no wire action holds its measured joints and its grips.
        rows = np.concatenate([measured, self._grip.cpu().numpy()[:, :, None]], axis=2).reshape(self._num_envs, -1)
        for slot, wire in actions.items():
            act = yam_spec.action(wire, measured[slot], self._grip[slot].cpu().numpy(), self.STATION)
            rows[slot] = act.values
            self._grip[slot] = torch.as_tensor(act.grips, device=self._env.device)
        return torch.as_tensor(rows, dtype=torch.float32, device=self._env.device)

    def _arm_observations(self, proprio: dict[str, Any]) -> list[dict[str, Any]]:
        # The proprio group holds no joint velocities, so they come from the articulation.
        joint_vel = as_torch(self._robot.data.joint_vel)[:, self._joint_ids].cpu().numpy()
        joint_vel = joint_vel.reshape(self._num_envs, len(yam_spec.SIDES), -1)
        observations: list[dict[str, Any]] = [{} for _ in range(self._num_envs)]
        for arm, side in enumerate(yam_spec.SIDES):
            terms = (
                yam_spec.PROPRIO_JOINT_POS,
                yam_spec.PROPRIO_GRIP,
                yam_spec.PROPRIO_EE_POS,
                yam_spec.PROPRIO_EE_QUAT,
            )
            joint_pos, grip, ee_pos, ee_quat = (proprio[yam_spec.proprio_term(side, t)].cpu().numpy() for t in terms)
            ee_pos = ee_pos + self._ENV_IN_WORLD
            for slot, observation in enumerate(observations):
                observation.update({
                    protocol.arm_channel(protocol.OBS_JOINT_POS, side): joint_pos[slot],
                    protocol.arm_channel(protocol.OBS_JOINT_VEL, side): joint_vel[slot, arm],
                    protocol.arm_channel(protocol.OBS_EEF_POS, side): ee_pos[slot],
                    protocol.arm_channel(protocol.OBS_EEF_QUAT, side): ee_quat[slot],
                    protocol.arm_channel(protocol.OBS_GRIP, side): float(grip[slot, 0]),
                })
        return observations


class YamAbcEnv(YamEnv):
    """The two-arm YAM at the station of the ABC scenes with the arm bases at z 0.76 (``yam_spec.ABC``): ABC's arm
    mounts, start pose, ZED-X cameras and control period, with every pose in ABC's world frame."""

    STATION = yam_spec.ABC
