"""Mix a base pose and a manager pose at the manager weights 0, 0.5 and 1, and print the rig's commands.

    uv run --locked python positronic/policy/examples/mix.py

The base sends a pose and a grip, and the manager sends a pose only. At 0.5 the grip keeps the base's command.
At 1 the rig gets the manager's commands only, so it gets no grip.
"""

from __future__ import annotations

import numpy as np

from positronic import geom
from positronic.drivers.roboarm.command import CartesianPosition
from positronic.keys import ROBOT_COMMAND, TARGET_GRIP
from positronic.policy.blend import mix

BASE = {ROBOT_COMMAND: CartesianPosition(geom.Transform3D(translation=np.array([0.4, 0.0, 0.3]))), TARGET_GRIP: 1.0}
MANAGER = {
    ROBOT_COMMAND: CartesianPosition(
        geom.Transform3D(np.array([0.4, 0.2, 0.5]), geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.pi / 2])))
    )
}
WEIGHTS = (0.0, 0.5, 1.0)


def main() -> None:
    for weight in WEIGHTS:
        commands = mix(BASE, MANAGER, weight)
        pose = commands[ROBOT_COMMAND].pose
        yaw = np.degrees(pose.rotation.as_rotvec[2])
        grip = commands.get(TARGET_GRIP)
        print(f'weight {weight}: position {pose.translation.round(3)}, yaw {yaw:.0f} deg, grip {grip}')


if __name__ == '__main__':
    main()
