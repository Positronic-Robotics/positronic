# Robot arms: the frame contract

Every arm driver here reports one end-effector pose (`robot_state.ee_pose`) and accepts Cartesian commands
against it. Which point that is, is a choice; this file states the choice and what a new embodiment owes.

## `gripper`

**Every Franka embodiment's model declares a site named `gripper` (`models.GRIPPER_SITE`), reports
`robot_state.ee_pose` at it, and accepts Cartesian commands at it.** The model is the `urdf` the driver
publishes in its `robot_meta`. `gripper` is the grip point, with the axes of the flange `link8`, so z is the
approach axis. On the FR3 with the 2F-85 it is 155 mm along that axis, where the closed pads meet. On the MuJoCo
panda it is 103.65 mm, the midpoint of the fingertip pads.

**Every rig, recording and pose-reading policy states where each pose signal sits, as `ee_frames`.** The entry is
`{signal: {site, offset}}` (`models.EEFrame`): the pose is `offset` from `site`, a site of the model. The
embodiment states it in its static meta for each entry of `pose_signals`, so a recording carries it.
`ik.ee_frames` reads it, and refuses a pose signal with no entry and a site that a carried model does not have.
An arm that publishes no model, such as Kinova, states no frame for any pose signal and no `pose_signals` in its
`robot_meta` (`eval.NO_MODEL_ROBOT_META`). Its rig runs joint-only policies only: the harness refuses a policy that
states frames there.

`Impedance.frame` is the stiffness point, measured from the rig site. The Franka driver accepts an offset only, and
refuses a turned frame. `DROID_IMPEDANCE` puts it at the flange.

## Declaring pose frames in a policy

Declare the frame of each pose the run reads or commands in its [signature](../../policy/DESIGN.md#observation-signatures).
For example, a policy that reads the measured pose and drives the hand at the rig's grip point starts with:

```python
from positronic import keys
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame
from positronic.policy import Signature
from positronic.policy.keys import OBS

frame = EEFrame(site=GRIPPER_SITE)
obs = yield Signature(
    required=(OBS.TIME_NS, keys.EE_POSE),
    ee_frames={keys.EE_POSE: frame, keys.TARGET_EE_POSE: frame},
)
```

`keys.TARGET_EE_POSE` (`robot_command.pose`) is the pose of a Cartesian command on `keys.ROBOT_COMMAND`.
Declaring its frame lets the policy command the hand without asking to observe the last target.

A remote policy combines the frames declared by its server and client stack when the session opens.
Before the first step, the harness and replay check the declared sites against the rig's. They reject a
site mismatch, withhold undeclared poses and refuse Cartesian commands on channels whose pose the policy
has not declared. The harness records the declarations under `inference.policy.ee_frames`.

`Signature.merge` requires agreement on shared frames. `Signature.remap` translates frame keys along
with input names. For a checkpoint trained in another frame, use
[`ChangeEEFrame`](../../policy/codecs/README.md#end-effector-frames) to declare and convert the pose.

## Old recordings

Recordings made before `gripper` state their poses at `default`, the point each model now names `end_effector` (the
first YAM recordings name it `grasp_site`), or before `ee_frames` at the site that `control_frame` names, with a
codec offset in `ee_frame`. `cfg.ds.internal.REAL_ROBOT_TRANSFORM`, `SIM_ROBOT_TRANSFORM` and `YAM_ROBOT_TRANSFORM`
relabel these as `ee_frames`, and then re-express every pose signal at `gripper` from the model the recording
carries (`ik.MoveToSite`). A model with no `gripper` gets one at the grip point of its gripper. A YAM recording with
no model gets the bundled YAM model, and each of its mounts moves 9.5 mm down to the base frame of that model
(`models.YAM_BASE_IN_EARLIER_BASE`).

Checkpoints trained on those recordings speak the old frame. They state it as an offset from `gripper`:
`models.FRANKA_HAND_FRAME` (the FR3's `F_T_EE`, 51.6 mm short of `gripper` and −45°), `models.PANDA_HAND_FRAME`
(the sim panda's `end_effector`, 45.25 mm short of `gripper` and −45°) and `models.YAM_GRASP_SITE_FRAME` (the
`grasp_site` of the earlier YAM model, on the wrist axis, 40.8 mm to the side of `gripper`, 3.3 mm short of it and
−90°). Each model names that old point `end_effector`. `test_ik.py` pins each constant to the model, and `test_yam.py`
pins the YAM constant to poses of the earlier model.

| Embodiment | Reports at | Note |
| --- | --- | --- |
| Franka FR3 (`franka.py`) | `gripper` | The driver publishes the flange pose times the 2F-85 grip offset, and solves IK at the flange. The `F_T_EE` setting in Desk changes no pose. |
| MuJoCo panda (`simulator/mujoco/sim.py`) | `gripper` | The site in `panda.xml` and `franka_table.xml`. The sim adds it to an older scene that lacks it. |
| RoboLab (`simulator/robolab/`) | `gripper` | Ships the FR3 model unchanged. The env measures and drives at `robolab_eef`; `RobolabDroidAdapter` converts, and `robolab/droid_validate.py` checks that conversion against RoboLab's own scene. |
| RoboLab YAM (`simulator/robolab/yam_spec.py`) | `gripper` | Each arm of the two-arm model carries a `<side>_gripper` link at the site of the i2rt model. `YamEnv` reports every pose in the world frame of the rig recordings, `YamAbcEnv` in ABC's world frame. |
| MolmoSpaces (`simulator/molmo_spaces/`) | `gripper` | Ships the FR3 model unchanged. The env measures and drives at the 2F-85 grasp site, in the arm base `fr3_link0`. MolmoSpaces' own robot base is at the bottom of the stand below it. |
| RoboDojo (`simulator/robodojo/`) | `gripper` | The bundled ARX X5 model (`assets/arx_x5`) carries the link `gripper` between the inner faces of the closed fingers. The env measures and drives at `link6`; `RobodojoAdapter` converts, and `robodojo/x5_validate.py` checks the model against RoboDojo's own scene. |
| LIBERO (`simulator/libero/`) | `gripper` | `LiberoAdapter` takes the env's grip site to be the panda's `end_effector` (`PANDA_HAND_FRAME`); it is not ([#557](https://github.com/Positronic-Robotics/positronic/issues/557)). |
| YAM (`yam/driver.py`) | `gripper` | The site in `yam.xml` and the link in the bundled URDF, 40.8 mm off the wrist axis, where the fingertips of the crank gripper meet. The linear gripper of the model closes on the axis. Each mount puts the arm-base frame 9.5 mm below the one of ABC's arm, so the same joints report the same `ee_pose` in both. The single arm is mounted there too, and records its mount. |
| SO-101 (`so101/driver.py`) | `gripper` | Coincident with `gripper_frame_link`. |
| Trossen WidowX AI (`trossen/driver.py`) | `gripper` | The site in `wxai_follower.xml` and the link in the bundled URDF, where the closed fingertip pads meet. That is 7.4 mm short of the tool frame that the controller reports (`ee_gripper_link`). The driver solves FK and IK itself, and no arm has checked this point. |

## Adding an embodiment

1. Ship a model: `robot_meta` carries `urdf`, `joint_names`, and the meshes the viewer needs.
2. Declare `gripper` in that URDF at the grip point, with the flange axes — `models.attach_frame` adds it.
3. State `ee_frames` at `models.GRIPPER_SITE` for each pose signal in the embodiment's static meta.
   `eval.ROBOT_STATIC_META` does this for one arm.
4. Report `robot_state.ee_pose` at that site and drive `CartesianPosition` to it.
5. For `CartesianDelta`, compose through `CartesianDelta.apply`, which applies the command's own `frame`
   before anchoring on the pose the delta starts from: the measured pose, or the last commanded pose on an arm
   that stands off its command (`JointDelta` says why).

An arm whose controller runs settings of its own emits them: the values that the controller reports, else the values
that the driver gives it. The embodiment names that emitter in `arm_meta_sources`, keyed by the arm's joint signal,
and the harness records each key as `{key: {joint signal: value}}`.

For a remote benchmark env that measures somewhere else, give `WireCommandAdapter` a control frame
for each arm — the transform from `gripper` to what the env uses for that arm — and it converts both paths
(`RobolabDroidAdapter`).

An arm mounted away from the world origin reports poses in its own base frame, and the model carries no base
pose, so nothing downstream can reconcile the two. Keep the report and the URDF in the same frame.

# TODO: Describe what else is needed to add new robot's driver
