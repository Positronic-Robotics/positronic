"""A one-arm code spec for the tests of the robot seam."""

from pathlib import Path

from positronic.simulator.mujoco_env import mujoco_spec
from positronic.simulator.robot_spec import Arm, Command, CommandKind


class OneArmSpec:
    descriptor = 'fake.one_arm'
    models = {mujoco_spec.ENGINE: mujoco_spec.MujocoModel(arm=Path('models/fake_arm.xml'))}
    root_in_rig_world = (0.0, 0.0, 0.0)
    arms = {'main': Arm(mount=(0.0, 0.0, 0.0), site='tip')}
    commands = {'robot_command': Command(kind=CommandKind.POSE)}
    cameras = {}
    camera_sets = {}
    static_meta = 'positronic.drivers.roboarm.models:bundled_franka_model'


ONE_ARM = OneArmSpec()
