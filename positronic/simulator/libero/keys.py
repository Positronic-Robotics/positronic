"""LIBERO scene settings, privileged observation names, and the env server's config variable."""

SIM_STATE = 'sim_state'

# OSC_POSE scales a normalized [-1, 1] action to this per-step pose delta: metres, then a rotation vector in radians
# (robosuite osc_pose.json).
OSC_SCALE = (0.05, 0.05, 0.05, 0.5, 0.5, 0.5)

# The environment variable LIBERO reads its config dir from.
CONFIG_PATH_ENV = 'LIBERO_CONFIG_PATH'

# The fields of a reset draw. The seed selects a saved init-state and re-randomizes the scene, and None draws one at
# random. The state is a recorded full physics state that the reset restores, with no seed beside it.
DRAW_SEED = 'seed'
DRAW_STATE = 'state'

# The scene a trial runs: the task, as ``task_params`` names it from the env's task records, plus the render
# and control settings the eval config owns; ``_reset_token`` reads them back. The server caches an env by
# ``(suite, task_id, camera_resolution, control_mode)``.
SUITE = 'libero.suite'
TASK_ID = 'libero.task_id'
CAMERA_RESOLUTION = 'libero.camera_resolution'
CONTROL_MODE = 'libero.control_mode'
SETTLE_STEPS = 'libero.settle_steps'
