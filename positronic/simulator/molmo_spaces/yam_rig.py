"""The two-arm YAM of MolmoSpaces, on the plate and at the mounts of the yambox rig.

Runs in MolmoSpaces' isolated interpreter, where positronic does not import. The rig values are fields of
``RigYamRobotConfig`` without defaults: the caller copies them from ``positronic.simulator.robolab.yam_spec``.

Frames:

- The robot body ``<prefix>base`` is on the floor, under the centre of the bottom face of the plate. x points forward
  from the arms, y to the left arm, z up.
- The stand is a box from the floor to the bottom face of the plate.
- Upstream's arm model and the i2rt model of RoboLab have the same joints, with the same zeros and directions. At equal
  joints, upstream's ``<side>_link_6`` is where the i2rt ``link6`` is when upstream's arm frame is
  ``ARM_FRAME_ABOVE_I2RT_BASE`` above the i2rt base frame. Its axes are those of the i2rt ``link6`` turned by
  ``I2RT_LINK6_IN_LINK_6``. ``tests/test_yam_rig.py`` checks both at random joints.
- A camera names its parent as ``yam_spec.CameraSpec`` does: ``base_plate``, the robot root at the centre of the bottom
  face of the plate, or ``<side>_link6``, the i2rt wrist link. ``RigYamRobot`` adds it as a MuJoCo camera.
"""

import math
from typing import Any

import mujoco as mj
import numpy as np
from pydantic import BaseModel

from molmo_spaces.configs.robot_configs import (  # pyright: ignore[reportMissingImports]
    BimanualYamRobotConfig,
)
from molmo_spaces.robots.bimanual_yam import BimanualYamRobot  # pyright: ignore[reportMissingImports]

LEFT, RIGHT = 'left', 'right'
# The names in upstream's bimanual_yam.xml.
_ARM_FRAME = '{side}_arm_frame'
_LINK6_BODY = '{side}_link_6'
_PLATE_RGBA = (0.75, 0.75, 0.78, 1.0)
_STAND_RGBA = (0.3, 0.2, 0.1, 1.0)

# Measured by comparing the forward kinematics of upstream's yam.xml with the i2rt URDF at random joints.
ARM_FRAME_ABOVE_I2RT_BASE = 0.0095
# The rotation from the i2rt ``link6`` axes to upstream's ``link_6`` axes: a column holds an i2rt axis in link_6.
I2RT_LINK6_IN_LINK_6 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
# The parent names of a camera, as ``yam_spec.CameraSpec`` gives them.
PLATE_PARENT = 'base_plate'
LINK6_PARENT = '{side}_link6'


def quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    quat = np.zeros(4)
    mj.mju_mat2Quat(quat, np.ascontiguousarray(rotation, dtype=np.float64).reshape(9))
    return quat


def _rotation(quat_wxyz: Any) -> np.ndarray:
    rotation = np.zeros(9)
    mj.mju_quat2Mat(rotation, np.asarray(quat_wxyz, dtype=np.float64))
    return rotation.reshape(3, 3)


def _vertical_fov_degrees(focal_length: float, vertical_aperture: float) -> float:
    return math.degrees(2.0 * math.atan(vertical_aperture / (2.0 * focal_length)))


class RigYamRobot(BimanualYamRobot):
    """The upstream two-arm YAM, on a stand and a plate with the sizes of the rig."""

    @classmethod
    def add_robot_to_scene(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls,
        robot_config: 'RigYamRobotConfig',
        spec: mj.MjSpec,
        prefix: str,
        pos: list[float],
        quat: list[float],
        randomize_textures: bool = False,
        strip_meshes: bool = False,
    ) -> None:
        pos = [*pos, 0.0] if len(pos) == 2 else pos
        robot_body = spec.worldbody.add_body(name=f'{prefix}base', pos=pos, quat=quat, mocap=True)
        stand_height = robot_config.stand_height
        (x0, x1), (y0, y1) = robot_config.stand_x, robot_config.stand_y
        robot_body.add_geom(
            name=f'{prefix}stand',
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[(x1 - x0) / 2, (y1 - y0) / 2, stand_height / 2],
            pos=[(x0 + x1) / 2, (y0 + y1) / 2, stand_height / 2],
            rgba=_STAND_RGBA,
        )
        plate_x, plate_y = robot_config.plate_size
        thickness = robot_config.plate_thickness
        robot_body.add_geom(
            name=f'{prefix}plate',
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[plate_x / 2, plate_y / 2, thickness / 2],
            pos=[robot_config.plate_center_x, 0.0, stand_height + thickness / 2],
            rgba=_PLATE_RGBA,
        )
        plate_top = stand_height + thickness

        robot_spec = cls._load_robot_spec(robot_config, strip_meshes=strip_meshes)
        arm_z = plate_top - robot_config.base_under_plate_top + ARM_FRAME_ABOVE_I2RT_BASE
        for side, y in ((LEFT, robot_config.mount_y), (RIGHT, -robot_config.mount_y)):
            robot_spec.frame(_ARM_FRAME.format(side=side)).pos = [0.0, y, arm_z]
        for name, camera in robot_config.cameras.items():
            parent, pos, quat = cls._camera_mount(camera, stand_height)
            fovy = _vertical_fov_degrees(camera.focal_length, camera.vertical_aperture)
            if parent is None:  # The attach below prefixes only the names of the robot model.
                robot_body.add_camera(name=f'{prefix}{name}', pos=pos, quat=quat, fovy=fovy)
            else:
                robot_spec.body(parent).add_camera(name=name, pos=pos, quat=quat, fovy=fovy)
        robot_root = robot_spec.body(cls.robot_model_root_name())
        robot_body.add_frame().attach_body(robot_root, prefix, '')

    @staticmethod
    def _camera_mount(camera: 'RigCamera', stand_height: float) -> tuple[str | None, list[float], list[float]]:
        """The body of upstream's model that carries ``camera``, None for the robot body, and its pose in that body."""
        pos, quat = np.asarray(camera.pos, dtype=np.float64), np.asarray(camera.rot_wxyz, dtype=np.float64)
        if camera.parent == PLATE_PARENT:
            return None, (pos + [0.0, 0.0, stand_height]).tolist(), quat.tolist()
        for side in (LEFT, RIGHT):
            if camera.parent == LINK6_PARENT.format(side=side):
                rotation = I2RT_LINK6_IN_LINK_6 @ _rotation(quat)
                return (
                    _LINK6_BODY.format(side=side),
                    (I2RT_LINK6_IN_LINK_6 @ pos).tolist(),
                    quat_wxyz(rotation).tolist(),
                )
        sides = [LINK6_PARENT.format(side=side) for side in (LEFT, RIGHT)]
        raise ValueError(f'a camera parent is one of {[PLATE_PARENT, *sides]}, not {camera.parent!r}')


class RigCamera(BaseModel):
    """A pinhole camera of ``yam_spec.CAMERAS``: its parent, its pose there, and its lens. Axes: x right, y up, look
    along -z, as in MuJoCo."""

    parent: str
    pos: tuple[float, float, float]
    rot_wxyz: tuple[float, float, float, float]
    focal_length: float
    vertical_aperture: float
    """In the unit of ``focal_length``."""


class RigYamRobotConfig(BimanualYamRobotConfig):
    """The upstream two-arm YAM config, with the plate, the mounts and the stand of the rig. Lengths are in metres."""

    robot_cls: Any = RigYamRobot
    robot_factory: Any = RigYamRobot
    # The stand and the plate replace upstream's base box.
    base_size: list[float] | None = None

    mount_y: float
    """The y of the left arm base; the right arm base is at ``-mount_y``."""
    plate_size: tuple[float, float]
    """The plate depth along x and width along y."""
    plate_thickness: float
    plate_center_x: float
    base_under_plate_top: float
    """The depth of the i2rt arm base frame under the plate top."""
    stand_x: tuple[float, float]
    stand_y: tuple[float, float]
    stand_height: float
    """The height of the plate bottom above the floor."""
    cameras: dict[str, RigCamera]
