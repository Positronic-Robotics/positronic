"""LeRobot codecs (observation encoder | action decoder pairs)."""

import configuronic as cfn

from positronic import keys
from positronic.cfg import codecs
from positronic.drivers.roboarm.models import EEFrame
from positronic.policy.codecs import Metadata
from positronic.policy.keys import ACTION_FPS

ee = codecs.compose.override(obs=codecs.eepose_obs, action=codecs.absolute_pos_action)
phail_v1 = ee.override(action=codecs.phail_v1_execution.override(action=codecs.absolute_pos_action))
joints = ee.override(obs=codecs.joints_obs)


@cfn.config(obs=codecs.bimanual_eepose_obs, action=codecs.bimanual_pos_action, training_fps=15.0, ee_frame=None)
def ee_bimanual(obs, action, training_fps: float, ee_frame: EEFrame | None):
    """``ee`` of the two-arm YAM: the pose and the grip command of each arm, left arm first."""
    return Metadata({ACTION_FPS: training_fps}) | codecs.compose_bimanual_data(
        obs=obs, action=action, ee_frame=ee_frame
    )


# Trajectory variants: use actual robot trajectory as action target instead of commanded targets
ee_traj = ee.override(action=codecs.traj_ee_action, binarize_grip=(keys.GRIP,))

# Pure joint-based trajectory variant (no commanded joint targets in recordings)
joints_traj = codecs.compose.override(
    obs=codecs.joints_obs,
    action=codecs.absolute_joints_action.override(tgt_joints_key=keys.JOINTS, tgt_grip_key=keys.GRIP),
    binarize_grip=(keys.GRIP,),
)

# IK variants: reconstruct joint targets from recorded EE targets via IK
joints_ik = ee.override(obs=codecs.joints_obs, action=codecs.ik_joints_action)
joints_ik_sim = joints_ik.override(**{'action.solver': 'lm'})
