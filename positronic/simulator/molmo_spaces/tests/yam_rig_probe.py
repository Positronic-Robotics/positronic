"""Print where the rig YAM of ``yam_env`` puts the arms, the plate, the stand and the cameras in an empty scene.

Runs in the MolmoSpaces interpreter with the launcher's subprocess environment. The first argument is the JSON of the
arm joints, ``{"left": [...], "right": [...]}``. Prints one JSON object with the world poses at those joints, and the
arm contacts with the plate and the stand at the initial joints.
"""

import json
import sys

# yam_env imports env, which installs the CGL stub before loading MolmoSpaces.
import mujoco
import numpy as np
import yam_env
import yam_rig

_SCENE_XML = '<mujoco><worldbody><geom name="floor" type="plane" size="3 3 0.1"/></worldbody></mujoco>'
_PREFIX = 'robot_0/'


def _arm_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> list[list[str]]:
    arm_body_ids = {
        i for i in range(model.nbody) if model.body(i).name.startswith((f'{_PREFIX}left_', f'{_PREFIX}right_'))
    }
    table_geoms = {model.geom(f'{_PREFIX}plate').id, model.geom(f'{_PREFIX}stand').id}
    return [
        [model.geom(int(g)).name for g in contact.geom]
        for contact in data.contact
        if table_geoms & {int(g) for g in contact.geom}
        and arm_body_ids & {int(model.geom_bodyid[g]) for g in contact.geom}
    ]


def main() -> None:
    joints = json.loads(sys.argv[1])
    config = yam_env.rig_robot_config()
    spec = mujoco.MjSpec.from_string(_SCENE_XML)
    yam_rig.RigYamRobot.add_robot_to_scene(config, spec, prefix=_PREFIX, pos=[0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0])
    model = spec.compile()
    data = mujoco.MjData(model)
    robot = yam_rig.RigYamRobot(data, config)
    robot.reset()
    mujoco.mj_forward(model, data)
    arm_contacts = _arm_contacts(model, data)

    for side, q in joints.items():
        robot.robot_view.get_move_group(f'{side}_arm').joint_pos = np.asarray(q)
    mujoco.mj_forward(model, data)
    plate = model.geom(f'{_PREFIX}plate')
    stand = model.geom(f'{_PREFIX}stand')
    link6 = {}
    for side in joints:
        body = model.body(f'{_PREFIX}{side}_link_6').id
        link6[side] = {'pos': data.xpos[body].tolist(), 'rot': data.xmat[body].reshape(3, 3).tolist()}
    cameras = {}
    for name in config.cameras:
        camera = model.camera(f'{_PREFIX}{name}').id
        cameras[name] = {
            'pos': data.cam_xpos[camera].tolist(),
            'rot': data.cam_xmat[camera].reshape(3, 3).tolist(),
            'fovy': float(model.cam_fovy[camera]),
        }
    print(
        json.dumps({
            'link6': link6,
            'i2rt_link6_in_link_6': yam_rig.I2RT_LINK6_IN_LINK_6.tolist(),
            'cameras': cameras,
            'stand_height': yam_env.STAND_HEIGHT,
            'plate_center': data.geom_xpos[plate.id].tolist(),
            'plate_size': (2 * np.asarray(model.geom_size[plate.id])).tolist(),
            'stand_size': (2 * np.asarray(model.geom_size[stand.id])).tolist(),
            'arm_contacts': arm_contacts,
            'move_groups': sorted(robot.robot_view.move_group_ids()),
        })
    )


if __name__ == '__main__':
    main()
