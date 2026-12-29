"""Print the positions of the YAM arms, finger boxes and cameras in an empty scene.

The MolmoSpaces interpreter reads a JSON list of joint sets and prints one object with all the measured poses.
"""

import json
import sys

import mujoco
import numpy as np

# env.py installs the CGL stub before loading MolmoSpaces; import it before any other molmo_spaces import.
import yam_env
import yam_rig

_SCENE_XML = '<mujoco><worldbody><geom name="floor" type="plane" size="3 3 0.1"/></worldbody></mujoco>'
_PREFIX = 'robot_0/'


def main() -> None:
    config = yam_env.rig_robot_config()
    spec = mujoco.MjSpec.from_string(_SCENE_XML)
    yam_rig.RigYamRobot.add_robot_to_scene(config, spec, prefix=_PREFIX, pos=[0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0])
    model = spec.compile()
    data = mujoco.MjData(model)
    robot = yam_rig.RigYamRobot(data, config)
    robot.reset()
    mujoco.mj_forward(model, data)

    plate = model.geom(f'{_PREFIX}plate')
    stand = model.geom(f'{_PREFIX}stand')
    sides = (yam_rig.LEFT, yam_rig.RIGHT)
    joints = {side: data.xanchor[model.joint(f'{_PREFIX}{side}_joint1').id].tolist() for side in sides}
    arm_body_ids = {i for i in range(model.nbody) if model.body(i).name.startswith(f'{_PREFIX}left_')}
    arm_body_ids |= {i for i in range(model.nbody) if model.body(i).name.startswith(f'{_PREFIX}right_')}
    table_geoms = {plate.id, stand.id}
    arm_contacts = [
        [model.geom(int(g)).name for g in contact.geom]
        for contact in data.contact
        if table_geoms & {int(g) for g in contact.geom}
        and arm_body_ids & {int(model.geom_bodyid[g]) for g in contact.geom}
    ]
    wrists = []
    cameras = []
    for arm_joints in json.loads(sys.argv[1]):
        pose = {}
        for side in sides:
            for i, value in enumerate(arm_joints):
                data.joint(f'{_PREFIX}{side}_joint{i + 1}').qpos = value
            for finger in ('left_finger', 'right_finger'):
                data.joint(f'{_PREFIX}{side}_{finger}').qpos = 0.0
            mujoco.mj_kinematics(model, data)
            body = data.body(f'{_PREFIX}{side}_link_6')
            rot = body.xmat.reshape(3, 3)
            # The finger box centres in the upstream link_6 frame, at the closed fingers.
            boxes = {
                f'{pad}_{part}': (rot.T @ (data.geom(f'{_PREFIX}{side}_{pad}_{part}').xpos - body.xpos)).tolist()
                for pad in ('lf_down', 'rf_down')
                for part in ('pad', 'carriage')
            }
            pose[side] = {'pos': body.xpos.tolist(), 'rot': rot.tolist(), 'finger_boxes': boxes}
        wrists.append(pose)
        mujoco.mj_forward(model, data)
        cameras.append({
            name: {
                'pos': data.camera(f'{_PREFIX}{name}').xpos.tolist(),
                'rot': data.camera(f'{_PREFIX}{name}').xmat.reshape(3, 3).tolist(),
                'fovy': float(model.camera(f'{_PREFIX}{name}').fovy[0]),
            }
            for name in config.cameras
        })
    print(
        json.dumps({
            'joint1': joints,
            'plate_center': data.geom_xpos[plate.id].tolist(),
            'plate_size': (2 * np.asarray(model.geom_size[plate.id])).tolist(),
            'stand_center': data.geom_xpos[stand.id].tolist(),
            'stand_size': (2 * np.asarray(model.geom_size[stand.id])).tolist(),
            'arm_contacts': arm_contacts,
            'move_groups': sorted(robot.robot_view.move_group_ids()),
            'wrists': wrists,
            'cameras': cameras,
        })
    )


if __name__ == '__main__':
    main()
