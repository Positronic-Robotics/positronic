# Trossen WidowX AI Description

Robot description (MJCF) of the Trossen WidowX AI arm, from
[trossen_arm_mujoco](https://github.com/TrossenRobotics/trossen_arm_mujoco)
(`trossen_arm_mujoco/assets/wxai/wxai_follower.xml` at revision
[`8d9389b`](https://github.com/TrossenRobotics/trossen_arm_mujoco/commit/8d9389b46ba02bdbf6d5e086e09d20717ccfed68)),
BSD 3-Clause, see [LICENSE](./LICENSE).

`wxai_follower.urdf` is the same arm as URDF, from
[trossen_arm_description](https://github.com/TrossenRobotics/trossen_arm_description)
(`urdf/generated/wxai/wxai_follower.urdf`), BSD 3-Clause. `assets` holds the meshes of both models.

Changes from the source:

- Each mesh `filename` of the URDF is the file name only. The source names it by its ROS package path.
- The material `trossen_black` of the URDF is the color of the MJCF material, `0.1 0.1 0.1 1`. The source
  gives it the texture `trossen_black.png`.
- `wxai_follower.xml` has no `ee_site`. That site is the tool frame of the `trossen_arm` SDK for the
  `wxai_v0` end effector, at the tips of the fingers, 0.156 m along x of `link_6`. The URDF names the same
  point `ee_gripper_link`.
- `wxai_follower.xml` has the site `gripper` in the body `link_6`, and names the fingertip pads
  `left_pad` and `right_pad`.

## The `gripper` site

`gripper` is the middle of the two fingertip pads of the MJCF when the fingers are closed: 0.1487 m along x
of `link_6` and 1.05 mm along -z of `link_6`. That is 7.4 mm short of `ee_gripper_link` along the approach
axis. The z axis of `gripper` is the approach axis, x of `link_6`. The fingers close along its y axis.
`models.bundled_trossen_model()` reads this site and adds the link `gripper` to the URDF at the same pose.
`test_ik.py` pins the site to the pads and the URDF to the MJCF.

No arm measured this point. It comes from the pad geometry of the MJCF only.
