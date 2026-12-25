"""Print how far each hand of ``yambox_twin`` opens, how the bottles settle, and where dropped bottles come to rest.

Runs in the MolmoSpaces interpreter with the launcher's subprocess environment. The arguments are the JSON of the
``RigYamRobotConfig`` rig fields, the finger travel of the open hand in metres, and the layout paths. Prints one JSON
object with a result for each layout.
"""

import json
import sys
from pathlib import Path

# env.py installs the CGL stub before loading MolmoSpaces; import it before any other molmo_spaces import.
import env  # noqa: F401
import mujoco
import numpy as np
import yam_rig
import yambox_twin

_HOME = (0.0, 1.047, 1.047, 0.0, 0.0, 0.0)
_OPEN_S = 1.0
_SETTLE_S = 2.0
_DROP_S = 3.0
# The drop heights of the bottle centres above the tote bottom; the bottles lie along the long side of the tote.
_DROP_Z = (0.10, 0.17, 0.24)


def _steps(seconds: float) -> int:
    return round(seconds / yambox_twin.TIMESTEP)


def _probe(layout: dict, rig: yam_rig.RigYamRobotConfig, finger_open: float) -> dict:
    twin = yambox_twin.YamboxTwin(layout, rig, finger_open)
    twin.reset(_HOME, dict.fromkeys(yambox_twin.SIDES, 0.0))
    twin.act(dict.fromkeys(yambox_twin.SIDES, _HOME), dict.fromkeys(yambox_twin.SIDES, finger_open))
    twin.step(_steps(_OPEN_S))
    opened = {
        side: [
            abs(float(twin.data.joint(f'{yambox_twin.PREFIX}{side}_{finger}_finger').qpos[0]))
            for finger in ('left', 'right')
        ]
        for side in yambox_twin.SIDES
    }
    twin.reset(_HOME, dict.fromkeys(yambox_twin.SIDES, 0.03))
    start = {bottle: twin.bottle_center(bottle) for bottle in twin.bottles}
    at_reset = {'items': twin.items_in_tote(), 'success': twin.success()}
    twin.step(_steps(_SETTLE_S))
    settle = {
        bottle: {
            'moved_m': float(np.linalg.norm(twin.bottle_center(bottle) - start[bottle])),
            'speed_mps': float(np.linalg.norm(twin.data.body(bottle).cvel[3:])),
        }
        for bottle in twin.bottles
    }
    tote_pos, tote_rot = twin.pose(twin.tote)
    along = tote_rot[:, 0]
    for bottle, z in zip(twin.bottles, _DROP_Z, strict=True):
        center = tote_pos + tote_rot @ np.array([0.0, 0.0, z])
        # The bottle axis lies along the long side of the tote, with the flats of the octagon up.
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack([-tote_rot[:, 2], np.cross(-tote_rot[:, 2], along), along]).ravel())
        joint = twin.data.joint(f'{bottle}_free')
        joint.qpos = [*(center - along * yambox_twin.BOTTLE_LENGTH / 2), *quat]
        joint.qvel = 0.0
    twin.step(_steps(_DROP_S))
    dropped = {'items': twin.items_in_tote(), 'success': twin.success()}
    model = twin.model
    pairs = []
    for a, b, solref in zip(model.pair_geom1, model.pair_geom2, model.pair_solref, strict=True):
        for obj, finger in ((a, b), (b, a)):
            bottle = model.body(int(model.geom_bodyid[obj])).name
            if bottle in twin.bottles:
                pairs.append({
                    'bottle': bottle,
                    'collides': bool(model.geom_contype[obj] or model.geom_conaffinity[obj]),
                    'finger': model.geom(int(finger)).name,
                    'solref': solref.tolist(),
                })
    return {'opened': opened, 'at_reset': at_reset, 'settle': settle, 'dropped': dropped, 'pairs': pairs}


def main() -> None:
    rig = yam_rig.RigYamRobotConfig(**json.loads(sys.argv[1]))
    finger_open = float(sys.argv[2])
    print(
        json.dumps({
            Path(path).stem: _probe(json.loads(Path(path).read_text()), rig, finger_open) for path in sys.argv[3:]
        })
    )


if __name__ == '__main__':
    main()
