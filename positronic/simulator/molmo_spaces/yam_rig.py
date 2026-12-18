"""The two-arm YAM of MolmoSpaces, on the plate and at the mounts of the yambox rig.

Runs in MolmoSpaces' isolated interpreter, where positronic does not import. The rig values are fields of
``RigYamRobotConfig`` without defaults: the caller copies them from ``positronic.simulator.robolab.yam_spec``.

Frames:

- The robot body ``<prefix>base`` is on the floor, under the centre of the bottom face of the plate. x points forward
  from the arms, y to the left arm, z up.
- The stand is a box from the floor to the bottom face of the plate.
- Upstream's arm model is not the i2rt model of RoboLab: its joint1 is 4.9 mm lower above the arm frame. So each arm
  is put at the height that sets its joint1 axis ``joint1_above_plate_top`` above the plate top, as on the rig.
"""

from typing import Any

import mujoco as mj

# MolmoSpaces is available only in the server's isolated interpreter.
from molmo_spaces.configs.robot_configs import (  # pyright: ignore[reportMissingImports]
    BimanualYamRobotConfig,
)
from molmo_spaces.robots.bimanual_yam import BimanualYamRobot  # pyright: ignore[reportMissingImports]

LEFT, RIGHT = 'left', 'right'
# The names in upstream's bimanual_yam.xml.
_ARM_FRAME = '{side}_arm_frame'
_JOINT1_BODY = '{side}_link_1'
_PLATE_RGBA = (0.75, 0.75, 0.78, 1.0)
_STAND_RGBA = (0.3, 0.2, 0.1, 1.0)


class RigYamRobot(BimanualYamRobot):
    """The upstream two-arm YAM, on a stand and a plate with the sizes of the rig."""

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
            joint1_height = robot_spec.body(_JOINT1_BODY.format(side=side)).pos[2]
            robot_spec.frame(_ARM_FRAME.format(side=side)).pos = [
                0.0,
                y,
                plate_top + robot_config.joint1_above_plate_top - joint1_height,
            ]
        robot_root = robot_spec.body(cls.robot_model_root_name())
        robot_body.add_frame().attach_body(robot_root, prefix, '')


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
    joint1_above_plate_top: float
    """The height of the joint1 axis above the plate top."""
    stand_x: tuple[float, float]
    stand_y: tuple[float, float]
    stand_height: float
    """The height of the plate bottom above the floor."""
