"""Keep the images and the start states of the LIBERO scenes on MuJoCo 4 as they are on MuJoCo 3.2."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

_SUNK_DEPTH = 1e-3  # metres; an object at rest sinks less than this into its support
_UPRIGHT_NORMAL = 0.7  # the z part of a contact normal within 45 degrees of vertical
_RAISE_ROUNDS = 20


def keep_texture_brightness(xml: str) -> str:
    """``xml`` with each texture file read as linear color, as MuJoCo did before 3.3.3.

    MuJoCo now follows the sRGB flag of a PNG file, which makes some LIBERO floors about 28% darker.
    """
    root = ET.fromstring(xml)
    for texture in root.iter('texture'):
        if texture.get('file') is not None:
            texture.set('colorspace', 'linear')
    return ET.tostring(root, encoding='unicode')


def raise_sunk_objects(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    """Raise each free object that starts inside a fixed body until it rests on that body. False if none does.

    Some saved LIBERO start states hold objects up to 15 mm inside the table. From MuJoCo 3.4, the contact of two
    boxes reports twice that depth, and the first steps throw the object up to 0.6 m into the air.
    """
    free_joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    free = {int(model.jnt_bodyid[joint]): int(model.jnt_qposadr[joint]) for joint in free_joints}
    raised = False
    for _ in range(_RAISE_ROUNDS):
        depth: dict[int, float] = {}
        for contact in data.contact:
            roots = [int(model.body_rootid[model.geom_bodyid[geom]]) for geom in contact.geom]
            sunk = [root for root in roots if root in free]
            points_up = abs(contact.frame[2]) > _UPRIGHT_NORMAL
            if len(sunk) == 1 and points_up and contact.dist < -_SUNK_DEPTH:
                depth[sunk[0]] = max(depth.get(sunk[0], 0.0), -contact.dist)
        if not depth:
            break
        raised = True
        for body, sunk_by in depth.items():
            # Half of the depth, because the depth of two boxes can read double.
            data.qpos[free[body] + 2] += sunk_by / 2
        mujoco.mj_forward(model, data)
    return raised
