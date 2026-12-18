"""The two-arm YAM of MolmoSpaces, on the plate and at the mounts of the yambox rig.

Runs in MolmoSpaces' isolated interpreter, where positronic does not import. The rig values are fields of
``RigYamRobotConfig`` without defaults: the caller copies them from ``positronic.simulator.robolab.yam_spec``.

Frames:

- The robot body ``<prefix>base`` is on the floor, under the centre of the bottom face of the plate. x points forward
  from the arms, y to the left arm, z up.
- The stand is a box from the floor to the bottom face of the plate.
- Upstream's arm model is not the i2rt model of RoboLab: its joint2 axis is 9.5 mm lower above the arm frame. So each
  arm is put at the height that sets its joint2 axis ``joint2_above_plate_top`` above the plate top, as on the rig.
  The joint1 axis is vertical, so its height does not move a link.
- Upstream's finger colliders cover one edge of each finger, 14 to 50 mm off the wrist axis. So the fingers collide
  with the pad and carriage boxes of the i2rt model, ``finger_boxes``, in their place. The upstream link_6 frame
  turns by ``_WRIST_TURN`` from the i2rt link6 frame.
"""

import math
from enum import StrEnum
from typing import Any

import mujoco as mj
import numpy as np
from pydantic import BaseModel, Field

# MolmoSpaces is available only in the server's isolated interpreter.
from molmo_spaces.configs.robot_configs import (  # pyright: ignore[reportMissingImports]
    BimanualYamRobotConfig,
)
from molmo_spaces.robots.bimanual_yam import BimanualYamRobot  # pyright: ignore[reportMissingImports]

LEFT, RIGHT = 'left', 'right'
# The names in upstream's bimanual_yam.xml.
_ARM_FRAME = '{side}_arm_frame'
_JOINT1_BODY = '{side}_link_1'
_JOINT2_BODY = '{side}_link_2'
_WRIST_BODY = '{side}_link_6'
# The finger bodies of each hand, and the body that carries the pad of each i2rt finger, with the sign of its mirror.
_FINGER_BODIES = ('link_left_finger', 'lf_rot', 'lf_down', 'link_right_finger', 'rf_rot', 'rf_down')
_PAD_BODIES = (('lf_down', 1.0), ('rf_down', -1.0))
# A vector in the upstream link_6 frame is this matrix times the vector in the i2rt link6 frame, and the reverse.
_WRIST_TURN = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
_PLATE_RGBA = (0.75, 0.75, 0.78, 1.0)
_STAND_RGBA = (0.3, 0.2, 0.1, 1.0)


def quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    quat = np.zeros(4)
    mj.mju_mat2Quat(quat, np.ascontiguousarray(rotation, dtype=np.float64).reshape(9))
    return quat


class CameraParent(StrEnum):
    PLATE = 'base_plate'
    LEFT_WRIST = 'left_link6'
    RIGHT_WRIST = 'right_link6'


class RigYamRobot(BimanualYamRobot):
    """The upstream two-arm YAM, on a stand and a plate with the sizes of the rig."""

    @staticmethod
    def _put_i2rt_fingers(robot_spec: mj.MjSpec, finger_boxes: dict[str, dict[str, Any]]) -> None:
        """Replace the finger colliders of ``robot_spec`` with ``finger_boxes``, at the closed fingers."""
        model = robot_spec.copy().compile()
        data = mj.MjData(model)
        mj.mj_kinematics(model, data)
        for side in (LEFT, RIGHT):
            for name in _FINGER_BODIES:
                for geom in robot_spec.body(f'{side}_{name}').geoms:
                    geom.contype = geom.conaffinity = 0
            wrist = data.body(_WRIST_BODY.format(side=side))
            wrist_rot = wrist.xmat.reshape(3, 3) @ _WRIST_TURN
            for name, mirror in _PAD_BODIES:
                body = data.body(f'{side}_{name}')
                body_rot = body.xmat.reshape(3, 3)
                quat = np.zeros(4)
                mj.mju_mat2Quat(quat, (body_rot.T @ wrist_rot).ravel())
                for part, box in finger_boxes.items():
                    cx, cy, cz = box['center']
                    center = wrist.xpos + wrist_rot @ np.array([cx, mirror * cy, cz])
                    robot_spec.body(f'{side}_{name}').add_geom(
                        name=f'{side}_{name}_{part}',
                        type=mj.mjtGeom.mjGEOM_BOX,
                        size=[v / 2 for v in box['size']],
                        pos=(body_rot.T @ (center - body.xpos)).tolist(),
                        quat=quat.tolist(),
                        group=4,
                        density=0.0,
                    )

    @classmethod
    def add_robot_to_scene(
        cls,
        robot_config: BimanualYamRobotConfig,
        spec: mj.MjSpec,
        prefix: str,
        pos: list[float],
        quat: list[float],
        randomize_textures: bool = False,
        strip_meshes: bool = False,
    ) -> None:
        if not isinstance(robot_config, RigYamRobotConfig):
            raise TypeError('The rig plate and arm mounts require a RigYamRobotConfig')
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
        for side, y in ((LEFT, robot_config.mount_y), (RIGHT, -robot_config.mount_y)):
            # link_1 turns only about z in the arm frame, so the joint2 height is the sum of the two body heights.
            joint2_height = (
                robot_spec.body(_JOINT1_BODY.format(side=side)).pos[2]
                + robot_spec.body(_JOINT2_BODY.format(side=side)).pos[2]
            )
            robot_spec.frame(_ARM_FRAME.format(side=side)).pos = [
                0.0,
                y,
                plate_top + robot_config.joint2_above_plate_top - joint2_height,
            ]
        cls._put_i2rt_fingers(robot_spec, robot_config.finger_boxes)
        for name, camera in robot_config.cameras.items():
            parent, pos, quat = cls._camera_mount(camera, stand_height)
            fovy = math.degrees(2.0 * math.atan(camera.vertical_aperture / (2.0 * camera.focal_length)))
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
        if camera.parent is CameraParent.PLATE:
            return None, (pos + [0.0, 0.0, stand_height]).tolist(), quat.tolist()
        side = LEFT if camera.parent is CameraParent.LEFT_WRIST else RIGHT
        rotation = np.zeros(9)
        mj.mju_quat2Mat(rotation, quat)
        return (
            _WRIST_BODY.format(side=side),
            (_WRIST_TURN @ pos).tolist(),
            quat_wxyz(_WRIST_TURN @ rotation.reshape(3, 3)).tolist(),
        )


class RigCamera(BaseModel):
    """A pinhole camera of ``yam_spec.CAMERAS``: its parent, its pose there, and its lens. Axes: x right, y up, look
    along -z, as in MuJoCo."""

    parent: CameraParent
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
    joint2_above_plate_top: float
    """The height of the joint2 axis above the plate top."""
    stand_x: tuple[float, float]
    stand_y: tuple[float, float]
    stand_height: float
    """The height of the plate bottom above the floor."""
    finger_boxes: dict[str, dict[str, Any]]
    """The collision boxes of the i2rt tip_left finger in the i2rt link6 frame at the closed fingers: each a
    ``center`` and a ``size``. The other finger is the mirror in y."""
    cameras: dict[str, RigCamera] = Field(default_factory=dict)
    """Only the benchmark server renders cameras. The replay twin needs no images."""
