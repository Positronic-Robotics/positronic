"""The fakes and helpers that the tests of the MuJoCo env server share: the fake robot specs, a renderer with no GL and
the fixture that installs it, and the commands and the reset of a test."""

from pathlib import Path

import numpy as np
import pytest

from positronic import geom
from positronic.simulator.env_server import protocol
from positronic.simulator.mujoco_env import env
from positronic.simulator.robot_spec import load
from positronic.simulator.robot_spec import tests as robot_spec_tests

FAKE = Path(robot_spec_tests.__file__).with_name('fake.robot.yaml')  # two arms: left joints, right pose
ONE_ARM = FAKE.with_name('fake_one_arm.robot.yaml')  # one pose arm with no grip and no camera
HOLD = {protocol.COMMAND_TYPE: protocol.HOLD}
ROTMAT = geom.Rotation.Representation.ROTATION_MATRIX


def fake_env(path: Path = FAKE) -> env.MujocoSpecEnv:
    return env.MujocoSpecEnv(load(path), str(path), path.parent)


def token(task: str = 'lift_cube', seed: int | None = 3, extras: tuple[str, ...] = ()) -> dict:
    return {protocol.TOKEN_TASK: task, env.TOKEN_SEED: seed, protocol.TOKEN_EXTRAS: list(extras)}


def reset(served: env.MujocoSpecEnv, reset_token: dict | None = None) -> dict:
    """The frame of slot 0 after a reset with ``reset_token``."""
    return protocol.slot_frame(served.reset(reset_token or token()), 0)


def joints_command(q) -> dict:
    return {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: np.asarray(q, dtype=np.float64)}


class FakeRenderer:
    """A stand-in for ``mujoco.Renderer`` that renders black images, and depth of ``DEPTH_M`` everywhere, and never
    opens a GL context."""

    DEPTH_M = 1.25

    def __init__(self, _model, height, width):
        self.height = height
        self.width = width
        self._depth = False

    def update_scene(self, _data, camera=None):
        pass

    def enable_depth_rendering(self):
        self._depth = True

    def disable_depth_rendering(self):
        self._depth = False

    def render(self):
        if self._depth:
            return np.full((self.height, self.width), self.DEPTH_M, dtype=np.float32)
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def close(self):
        pass


@pytest.fixture
def fake_renderer(monkeypatch):
    """The MuJoCo env server renders black images with no GL context."""
    monkeypatch.setattr(env.mujoco, 'Renderer', FakeRenderer)
