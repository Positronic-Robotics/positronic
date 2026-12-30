# Integrating a simulator

positronic drives a simulator as an embodiment: the same signals, commands and recordings as a physical rig.
`env_server/adapter.py` maps between the two. Some of what the adapter needs is known only to the simulator;
this file states those, and each is a claim to check against the running env.

## What a new integration provides

- **Privileged data.** Record every numeric ground-truth signal the simulator reports, through
  `Eval.privileged`: its physics state and its task evaluator's metrics, partial progress included. A recorded
  signal holds a scalar, a 1-D vector or a 2-D uint16 image (such as depth) per step, so flatten a value with more
  dimensions.
- **Seeded scenes.** The trial seed reaches the simulator's reset as its [draw](#the-token-and-the-draw-of-a-reset) and
  draws the whole scene. The task, the seed and the pinned simulator version then rebuild an episode, so the scene is
  not recorded apart.
- **Independent episodes.** Each reset starts the robot from its initial pose. Some simulators carry the
  robot's state into the next reset unless told not to.
- **The simulator's own budget.** The trial timeout covers the simulator's own episode budget, so a trial is
  not shorter than the simulator's evaluation assumes.
- **Camera size.** Render each camera in the shape of the rig's camera, with at least 256 pixels on the short
  side.
- **Unreachable poses.** When the solver cannot reach a Cartesian command, log it and hold the arm, as the
  rig's driver does. The episode goes on.
- **Success.** The simulator's own evaluator decides success, and the adapter passes its verdict through.

## The control frame of each arm

positronic reports `robot_state.ee_pose` at the site its model calls `gripper` (see
[the frame contract](../drivers/roboarm/README.md)). A simulator measures and drives each arm at a frame of its own.
`WireCommandAdapter` converts with one constant per arm, its control frame, which places the env's frame of that arm
relative to `gripper`. The adapter owns these constants (`control_frame(arm)`) and names the arms (`arms`, `grip_arms`)
that `remote_embodiment` makes channels for.

**State each constant against a body both models carry, and check it against the running env.** Use the
flange: it is a mounting face, so the hardware dictates where it sits rather than whoever authored the model.

    gripper -> env frame  =  (gripper -> flange, ours)  ∘  (flange -> env frame, the env's)

Naming a gripper frame instead assumes both projects chose the same gripper geometry.

A wrong constant cancels inside the loop — the env drives where the policy asked and reports it back — so the
simulator behaves correctly while the policy sees poses anchored where it was not trained. The symptom is a
lower eval score.

The env's own frame round-tripping (`robolab/droid_validate.py:_check_eef_offset`, `libero/e2e.py`) is a separate
claim, and holds whether or not the constant is right.

| Integration | Control frame of each arm | Checked against the model |
| --- | --- | --- |
| RoboLab, DROID | `models.ROBOLAB_EE_FRAME` | `robolab/droid_validate.py:_check_flange_to_eef`, against RoboLab's own scene |
| RoboLab, YAM | identity on both arms — the env measures at the `<side>_gripper` link, at the i2rt `gripper` site | `robolab/tests/test_yam_spec.py`, against the i2rt MJCF; `robolab/yam_validate.py:_check_yam_eef_pose`, against the running env |
| ABC, YAM | `models.YAM_GRASP_SITE_FRAME` on both arms — the env measures at `<arm>_grasp_site` of the earlier bundled YAM MJCF | `drivers/roboarm/tests/test_yam.py:test_the_yam_legacy_frame_is_the_grasp_site_of_the_earlier_model`, against poses of that MJCF |
| RoboDojo, ARX X5 | `models.ARX_X5_FLANGE_FRAME` on both arms — the env measures and drives at `link6` | `drivers/roboarm/tests/test_ik.py`, against the finger meshes; `robodojo/x5_validate.py`, against the running env |
| MolmoSpaces | identity — the env drives the 2F-85 grip point | |
| LIBERO | `models.PANDA_HAND_FRAME` — the grip site is taken to be the panda's `end_effector` | `libero/validate.py:_check_flange_to_eef`, and it diverges: 38.1 mm and 90° ([#557](https://github.com/Positronic-Robotics/positronic/issues/557)) |

TODO: have the env report the offset itself, so positronic stops restating it from a robot model that is not
the env's.

## The env-server wire

The env server and its harness send raw frames, and neither end accepts permessage-deflate. A sim usually runs on
the harness's machine, where deflate saves no time and costs ~140 ms of CPU per step on two 720p frames. A sim on
another machine needs an image codec, as the policy wire has (`compress_images` sends JPEG frames,
`positronic/policy/remote.py`): deflate shrinks camera frames only to about half.

### The token and the draw of a reset

A reset has two parts, and the adapter states both:

- **The token** (`EnvAdapter.reset_token`) names the scene. It is a function of the eval's config and its arguments, so
  all trials of one scene give the same token.
- **The draw** (`EnvAdapter.reset_draw`) is what one trial alone draws in that scene, such as its episode index and its
  seed.

The slots that reset together are one batch. The server refuses a batch whose slots send different tokens. In a
later reset of the batch, the slots that send its token again go first, and the others wait. Each slot sends its
own draw, so trials that differ only in their draw can share a batch. An env that reads no draw, such as RoboLab,
has the draw `None`, and its client sends none.

For each adapter, write a test that two trials of one scene give the same token.

### The instruction of a task

Each task record that an env lists carries `instruction`. By default, the driver publishes that text at episode
start. An eval can wire the simulator's instruction signal to the harness instead. That simulator sends the initial
text as `goal` in its reset frame and sends a new `goal` whenever the instruction changes.
