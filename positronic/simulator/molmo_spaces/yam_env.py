"""Serve the two-arm YAM of the yambox rig in MolmoSpaces benchmark scenes, over the env-server protocol.

Runs in MolmoSpaces' isolated interpreter as ``env.py`` does, and takes its flags. The server puts
``yam_rig.RigYamRobot`` where the episode puts its robot, with the rig values of ``robolab/yam_spec.py``. The wire is
the one of the RoboLab YAM (``robolab/yam_env.py``):

- An action holds one command and one grip per arm, on the ``protocol.arm_channel`` channels. ``yam_spec.action``
  maps it to joint targets: a pose solves through ``dls_ik`` on the i2rt chain of ``yam_spec``.
- Every pose is of ``<side>_gripper`` in the rig world frame (``yam_spec.ROOT_IN_RIG_WORLD``), and quaternions are
  w, x, y, z. A grip is in [0, 1], 1 closed.
- The observation holds the cameras of ``yam_spec.CAMERAS`` under their names, at ``yam_spec.CAMERA_WIDTH`` by
  ``yam_spec.CAMERA_HEIGHT``.
- ``robot_meta`` carries the arm mounts in the rig world frame.

The episode's own robot start and cameras belong to the Franka that recorded it, so the server replaces them.
"""

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

# env.py installs the CGL stub before loading MolmoSpaces; import it before any other molmo_spaces import.
import env
import mapping
import numpy as np
import protocol
import yam_rig

from molmo_spaces.configs.camera_configs import (  # pyright: ignore[reportMissingImports]
    CameraSystemConfig,
    MjcfCameraConfig,
)
from molmo_spaces.configs.policy_configs import DummyPolicyConfig  # pyright: ignore[reportMissingImports]
from molmo_spaces.configs.robot_configs import ActionNoiseConfig  # pyright: ignore[reportMissingImports]
from molmo_spaces.evaluation.configs.evaluation_configs import (  # pyright: ignore[reportMissingImports]
    JsonBenchmarkEvalConfig,
)
from molmo_spaces.tasks.json_eval_task_sampler import JsonEvalTaskSampler  # pyright: ignore[reportMissingImports]

_ROBOLAB_DIR = Path(__file__).resolve().parents[1] / 'robolab'


def _load_robolab_module(name: str) -> types.ModuleType:
    """The RoboLab module ``name``, loaded from its file as a top-level module, as RoboLab's interpreter loads it."""
    # HACK: ``yam_spec`` imports RoboLab's ``keys`` as a top-level module, and the server's PYTHONPATH puts this
    # directory first, whose ``keys.py`` is another module. This interpreter never imports this directory's ``keys``,
    # so RoboLab's takes the name.
    spec = importlib.util.spec_from_file_location(name, _ROBOLAB_DIR / f'{name}.py')
    assert spec is not None and spec.loader is not None  # a .py file of positronic's checkout
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_load_robolab_module('keys')
yam_spec = _load_robolab_module('yam_spec')

# The height of the plate bottom above the floor of a scene: upstream's base height. The rig values do not fix it.
STAND_HEIGHT = 0.7
# The robot namespace that MolmoSpaces gives the first robot of a scene.
_NAMESPACE = 'robot_0/'
_ARM_GROUP = '{side}_arm'
_GRIPPER_GROUP = '{side}_gripper'
# The upstream finger joint that the gripper actuator drives, and its travel when open: the joint's upper limit.
_FINGER_JOINT = '{side}_left_finger'
FINGER_OPEN = 0.037524
_ROOT_IN_RIG_WORLD = np.asarray(yam_spec.ROOT_IN_RIG_WORLD, dtype=np.float64)


def _home_qpos() -> dict[str, list[float]]:
    """The start of each move group: the arms at ``yam_spec.HOME_JOINTS``, the grippers open."""
    qpos: dict[str, list[float]] = {}
    for side in yam_spec.SIDES:
        qpos[_ARM_GROUP.format(side=side)] = list(yam_spec.HOME_JOINTS)
        # The right finger mirrors the left one.
        qpos[_GRIPPER_GROUP.format(side=side)] = [FINGER_OPEN, -FINGER_OPEN]
    return qpos


def rig_robot_config() -> yam_rig.RigYamRobotConfig:
    """The YAM of ``yam_spec`` on a stand of ``STAND_HEIGHT``, with the cameras of ``yam_spec.CAMERAS``."""
    cameras = {
        name: yam_rig.RigCamera(
            parent=camera.parent,
            pos=camera.pos,
            rot_wxyz=camera.rot_wxyz,
            focal_length=yam_spec.CAMERA_FOCAL_LENGTH,
            vertical_aperture=camera.vertical_aperture,
        )
        for name, camera in yam_spec.CAMERAS.items()
    }
    return yam_rig.RigYamRobotConfig(
        mount_y=yam_spec.MOUNT_Y,
        plate_size=yam_spec.PLATE_SIZE,
        plate_thickness=yam_spec.PLATE_THICKNESS,
        plate_center_x=yam_spec.PLATE_CENTER_X,
        base_under_plate_top=yam_spec.BASE_UNDER_PLATE_TOP,
        stand_x=yam_spec.STAND_X,
        stand_y=yam_spec.STAND_Y,
        stand_height=STAND_HEIGHT,
        cameras=cameras,
        init_qpos=_home_qpos(),
        robot_namespace=_NAMESPACE,
        action_noise_config=ActionNoiseConfig(enabled=False),
    )


class _YamEvalConfig(JsonBenchmarkEvalConfig):
    """The eval config of a benchmark episode with the rig YAM, with policy inference supplied by the client."""

    robot_config: yam_rig.RigYamRobotConfig
    policy_config: DummyPolicyConfig = DummyPolicyConfig()

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        # As env._DroidEvalConfig: no island sleep and no grasp probe.
        self.task_sampler_config.enable_scene_sleep = False
        self.task_sampler_config.add_grasp_probe = False


class _YamTaskSampler(JsonEvalTaskSampler):
    """The episode's sampler, rendering the YAM cameras in place of the cameras that the episode records."""

    def _build_camera_config_from_spec(self, episode_spec: Any) -> CameraSystemConfig:
        return CameraSystemConfig(
            img_resolution=(yam_spec.CAMERA_WIDTH, yam_spec.CAMERA_HEIGHT),
            cameras=[
                MjcfCameraConfig(name=name, mjcf_name=name, robot_namespace=_NAMESPACE) for name in yam_spec.CAMERAS
            ],
        )


class MolmoSpacesYamEnv(env.MolmoSpacesEnv):
    """A MolmoSpaces benchmark episode with the rig YAM in place of its Franka, and the wire of the RoboLab YAM.

    A hook changes the eval config and the task as for the Franka; the grip mapping of a hook does not apply.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._grips = np.zeros(len(yam_spec.SIDES), dtype=np.float32)  # The last grip of each arm.

    def _new_eval_config(self) -> JsonBenchmarkEvalConfig:
        return _YamEvalConfig(robot_config=rig_robot_config())

    def _new_sampler(self, cfg: JsonBenchmarkEvalConfig, episode: Any) -> JsonEvalTaskSampler:
        return _YamTaskSampler(cfg, episode)

    def _episode(self, bench: mapping.BenchmarkPath, episode_index: int, with_right_shoulder: bool) -> Any:
        if with_right_shoulder:
            raise ValueError('the YAM renders its own cameras, so it adds no right shoulder camera')
        episode = super()._episode(bench, episode_index, with_right_shoulder)
        robot = episode.robot.model_copy(update={'init_qpos': _home_qpos()})
        return episode.model_copy(update={'robot': robot})

    def _assert_bundled_arm(self) -> None:
        """Require the six joints of the YAM in each arm."""
        for side in yam_spec.SIDES:
            joints = len(self._robot_view.get_move_group(_ARM_GROUP.format(side=side)).joint_pos)
            if joints != len(yam_spec.ARM_JOINTS):
                raise ValueError(f'the {side} arm has {joints} joints, not the {len(yam_spec.ARM_JOINTS)} of the YAM')

    def reset(self, token: dict[str, Any], slots: int | None = None) -> dict[str, Any]:
        self._grips[:] = 0.0  # The grippers start open.
        return super().reset(token, slots)

    def _robot_meta(self) -> dict[str, Any]:
        # The client holds the arm model, so the meta holds only where each arm stands.
        return {
            protocol.MOUNTS: {
                protocol.arm_channel(protocol.ROBOT_STATE, side) + protocol.JOINTS_SUFFIX: [
                    float(v) for v in np.add(yam_spec.mount_xyz(side), _ROOT_IN_RIG_WORLD)
                ]
                for side in yam_spec.SIDES
            }
        }

    def _arm_q(self, side: str) -> np.ndarray:
        return np.asarray(self._robot_view.get_move_group(_ARM_GROUP.format(side=side)).joint_pos, dtype=np.float64)

    def _molmo_action(self, action: dict[str, Any]) -> tuple[dict[str, np.ndarray], bool]:
        measured = np.stack([self._arm_q(side) for side in yam_spec.SIDES])
        act = yam_spec.action(action, measured, self._grips)
        self._grips[:] = act.grips
        values = act.values.reshape(len(yam_spec.SIDES), -1)  # Per arm: the joints, then the grip.
        molmo_action: dict[str, np.ndarray] = {}
        for side, (*joints, grip) in zip(yam_spec.SIDES, values, strict=True):
            molmo_action[_ARM_GROUP.format(side=side)] = np.asarray(joints, dtype=np.float64)
            molmo_action[_GRIPPER_GROUP.format(side=side)] = np.array([(1.0 - grip) * FINGER_OPEN])
        return molmo_action, any(act.refused)

    def _arm_payload(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for side, chain in yam_spec.arm_chains().items():
            arm = self._robot_view.get_move_group(_ARM_GROUP.format(side=side))
            q = np.asarray(arm.joint_pos, dtype=np.float64)
            pos, rot, _ = chain.kinematics(q)
            quat = yam_rig.quat_wxyz(rot)
            finger = self._robot_view.mj_data.joint(f'{_NAMESPACE}{_FINGER_JOINT.format(side=side)}').qpos[0]
            payload.update({
                protocol.arm_channel(protocol.OBS_JOINT_POS, side): q.astype(np.float32),
                protocol.arm_channel(protocol.OBS_JOINT_VEL, side): np.asarray(arm.joint_vel, dtype=np.float32),
                protocol.arm_channel(protocol.OBS_EEF_POS, side): (pos + _ROOT_IN_RIG_WORLD).astype(np.float32),
                protocol.arm_channel(protocol.OBS_EEF_QUAT, side): quat.astype(np.float32),
                protocol.arm_channel(protocol.OBS_GRIP, side): np.float32(
                    np.clip(1.0 - finger / FINGER_OPEN, 0.0, 1.0)
                ),
            })
        return payload


if __name__ == '__main__':
    env.main(MolmoSpacesYamEnv)
