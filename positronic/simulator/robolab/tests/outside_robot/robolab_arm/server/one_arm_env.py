"""The robot module of the one-arm robot, in RoboLab's interpreter: it imports only the env server's modules."""

import keys
from droid_env import DroidEnv

# The name of the one camera set, as ``robolab_arm.robot.WRIST_AND_EXTERIOR`` names it on the client.
_WRIST_AND_EXTERIOR = 'wrist_and_exterior'


class OneArmEnv(DroidEnv):
    """The DROID rig, with the wrist camera and the left exterior as its one camera set."""

    def __init__(self, max_envs: int = 1):
        super().__init__(max_envs)
        self._camera_sets = {_WRIST_AND_EXTERIOR: self._camera_sets[keys.WRIST_LEFT]}
