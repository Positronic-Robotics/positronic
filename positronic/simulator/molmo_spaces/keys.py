"""MolmoSpaces trial parameter keys."""

# The trial params that name the benchmark, one per component of ``mapping.BenchmarkPath``.
SUITE = 'molmo.suite'
SCENE_DATASET = 'molmo.scene_dataset'
TASK_CONFIG = 'molmo.task_config'
BENCHMARK = 'molmo.benchmark'
EPISODE_INDEX = 'molmo.episode_index'
TASK_HORIZON = 'molmo.task_horizon'  # Simulator horizon in seconds.
# The horizon in seconds that replaces the horizon of the benchmark. It is absent when the benchmark sets it.
TASK_HORIZON_OVERRIDE = 'molmo.task_horizon_override'
EXTERIOR_SIDES = 'molmo.exterior_sides'  # The shoulder in each exterior slot, ``image.exterior`` first.
# The episode camera that the env serves under each image key in place of its default camera.
EPISODE_CAMERAS = 'molmo.episode_cameras'
# The file name and content digest of the hook file that the env server runs, or None without a hook.
ENV_HOOK = 'molmo.env_hook'
# The ``success_profile.SuccessProfile`` value that the env server judges the trial by.
SUCCESS_PROFILE = 'molmo.success_profile'
# Whether the env server adds the right shoulder camera, which the exterior sides then draw from.
WITH_RIGHT_SHOULDER = 'molmo.with_right_shoulder'
# Whether the env server keeps the object image points sensor of MolmoSpaces.
WITH_OBJECT_IMAGE_POINTS = 'molmo.with_object_image_points'
