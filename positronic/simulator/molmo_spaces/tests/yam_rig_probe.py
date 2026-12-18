"""Print where ``yam_rig.RigYamRobot`` puts the arms, the plate and the stand in an empty scene.

Runs in the MolmoSpaces interpreter with the launcher's subprocess environment. The first argument is the JSON of the
``RigYamRobotConfig`` rig fields. Prints one JSON object with the world positions at the initial joint positions.
"""

import json
import sys

# env.py installs the CGL stub before loading MolmoSpaces; import it before any other molmo_spaces import.
import env  # noqa: F401
import mujoco
import numpy as np
import yam_rig

_SCENE_XML = '<mujoco><worldbody><geom name="floor" type="plane" size="3 3 0.1"/></worldbody></mujoco>'
_PREFIX = 'robot_0/'


def main() -> None:
    config = yam_rig.RigYamRobotConfig(**json.loads(sys.argv[1]))
    spec = mujoco.MjSpec.from_string(_SCENE_XML)
    yam_rig.RigYamRobot.add_robot_to_scene(config, spec, prefix=_PREFIX, pos=[0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0])
    model = spec.compile()
    data = mujoco.MjData(model)
    robot = yam_rig.RigYamRobot(data, config)
    robot.reset()
    mujoco.mj_forward(model, data)

    plate = model.geom(f'{_PREFIX}plate')
    stand = model.geom(f'{_PREFIX}stand')
    joints = {
        side: data.xanchor[model.joint(f'{_PREFIX}{side}_joint1').id].tolist() for side in (yam_rig.LEFT, yam_rig.RIGHT)
    }
    arm_body_ids = {i for i in range(model.nbody) if model.body(i).name.startswith(f'{_PREFIX}left_')}
    arm_body_ids |= {i for i in range(model.nbody) if model.body(i).name.startswith(f'{_PREFIX}right_')}
    table_geoms = {plate.id, stand.id}
    arm_contacts = [
        [model.geom(int(g)).name for g in contact.geom]
        for contact in data.contact
        if table_geoms & {int(g) for g in contact.geom}
        and arm_body_ids & {int(model.geom_bodyid[g]) for g in contact.geom}
    ]
    print(
        json.dumps({
            'joint1': joints,
            'plate_center': data.geom_xpos[plate.id].tolist(),
            'plate_size': (2 * np.asarray(model.geom_size[plate.id])).tolist(),
            'stand_center': data.geom_xpos[stand.id].tolist(),
            'stand_size': (2 * np.asarray(model.geom_size[stand.id])).tolist(),
            'arm_contacts': arm_contacts,
            'move_groups': sorted(robot.robot_view.move_group_ids()),
        })
    )


if __name__ == '__main__':
    main()
