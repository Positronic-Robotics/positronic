# Menagerie YAM model

`yam_linear_4310.xml`, `LICENSE` and the files in `assets/` come from
[google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) at commit
`79a68d43c43bf2a2b281495be4c0fe7759506db2`, directory `i2rt_yam`, under the MIT licence in `LICENSE`. The files are
copied without change.

The model is the YAM arm with the `linear_4310` gripper and a wrist D405 camera. Menagerie derives it from i2rt
v1.3.6 and an earlier i2rt URDF. The YAM driver solves on a different copy: `positronic/assets/i2rt_yam`, from i2rt
v1.2.4. So the harness judge (`menagerie_judge.py`) does not share a model with the driver or with a guard.

The base body `arm` of this model is 9.5 mm above the base frame of the bundled YAM model. With that offset, the two
models put the grip point at the same place within 0.01 mm over the joint ranges
(`test_the_judge_puts_the_grip_point_where_the_driver_puts_it`).

The judge leaves out the `wrist_camera` body: the YAM rigs carry ZED X One wrist cameras, not the D405.
