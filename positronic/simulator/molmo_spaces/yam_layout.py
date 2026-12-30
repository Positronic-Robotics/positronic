"""Rig dimensions shared by the bottle replay and the isolated MolmoSpaces benchmark server."""

import importlib.util
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

if __package__:
    from positronic.simulator.env_server.urdf_chain import UrdfChain
    from positronic.simulator.robolab import yam_spec
else:
    from urdf_chain import UrdfChain  # pyright: ignore[reportMissingImports]

    _ROBOLAB_DIR = Path(__file__).resolve().parents[1] / 'robolab'

    def _load_robolab_module(name: str) -> types.ModuleType:
        """Load a RoboLab module under the same name as in its own interpreter."""
        # The isolated server puts the MolmoSpaces directory first. Its keys.py would mask RoboLab's.
        spec = importlib.util.spec_from_file_location(name, _ROBOLAB_DIR / f'{name}.py')
        assert spec is not None and spec.loader is not None  # a .py file of positronic's checkout
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    _load_robolab_module('keys')
    yam_spec = _load_robolab_module('yam_spec')


def _joint2_above_base_frame() -> float:
    pos, _, _ = UrdfChain(ET.parse(yam_spec.I2RT_URDF).getroot(), 'link2').kinematics([0.0, 0.0])
    return float(pos[2])


def rig_fields(stand_height: float) -> dict[str, Any]:
    """The rig fields of ``RigYamRobotConfig``, with the plate bottom ``stand_height`` above the floor."""
    return {
        'mount_y': yam_spec.MOUNT_Y,
        'plate_size': yam_spec.PLATE_SIZE,
        'plate_thickness': yam_spec.PLATE_THICKNESS,
        'plate_center_x': yam_spec.PLATE_CENTER_X,
        'joint2_above_plate_top': _joint2_above_base_frame() - yam_spec.BASE_UNDER_PLATE_TOP,
        'stand_x': yam_spec.STAND_X,
        'stand_y': yam_spec.STAND_Y,
        'stand_height': stand_height,
        'finger_boxes': yam_spec.FINGER_BOXES,
    }
