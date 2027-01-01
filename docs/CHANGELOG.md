# Changelog

## [Unreleased]
### Teleoperation
- [Phone touch controls](../positronic/teleop/README.md#touch-controls-on-a-phone) now work the same with and without DAgger. **Pause** holds the arm, **Resume** re-anchors at the robot, and **Release control** stops sending commands. Tracking loss ends the trial. Update the client and service together and reload the phone page.
- Teleop records the pause state of each reply as `policy.log.hold` (`policy.log.manager.hold` in DAgger). The [DAgger reader](../positronic/dagger/README.md) also reads older `policy.manager.hold` step markers. Custom managers must record `teleop.protocol.HOLD` with `telemetry.append(..., lossless=True)` instead of sending `dagger.HOLD` as a command.
- During a [headset takeover](../positronic/teleop/README.md#take-over-from-a-model), press A to take over, pause or resume. Tap B to return control to the model on release. Holding B for Complete keeps control away from the model, including with leader arms. Update the service, console and scripted headset together. Earlier services hand back on A.
- For leader-arm trials, keep the whole station prompt in view before pressing a pedal. A hidden prompt cannot start alignment. Press Space again to cancel a key hold. Resuming then needs a fresh pedal press.
- Keep the full headset panel in view. The controls require a prompt that fits on screen and matches a live frame. If a prompt is missing, you can still press A to pause a moving arm or hold the stick to give up.
- In phone pose mode, keep the question in view on the station to answer an approval request.

### Inference
- [Policy steps](../positronic/policy/DESIGN.md#the-policy-step) request the next call with `Step(commands, At(time_ns))`, `Step(commands, OnAnswer(answer))` or a combination with `|`. `Step.wake` replaces `resume_at_ns`. An unrelated completion no longer requests a call. Use `answer.done()` or `step.wake.ready(now_ns)` instead of `runtime.has_ready_answers()`. Use `result, obs = yield from wait_for(answer, obs)` to yield empty command mappings until the answer is visible.

- **Simulation timing.** The default `WALL` charge includes inline policy work. The previous command stays active until the decision finishes. The harness checks the trial verdict after emission. Submitted work overlaps with inline work from the point of submission. Synchronous `HoldLatestCommands` now supports `WALL`. See [evaluation](evaluation.md).

#### Python API

- **Simulation timing.** Use `InferenceCharge.ZERO` instead of `InferenceCharge.NONE` in Python. The CLI flag `--inference_charge=none` and recorded value `none` are unchanged.
- **Processor runs.** Pass `Capabilities` after `runtime` in `Processor.run` and its overrides. Annotate generators with `PolicyGenerator` or `ProcessorGenerator`. `PolicyRun` and `ProcessorRun` now describe prepared runs.
- **Composition.** In `Sequential`, a parent receives a child processor. Start it with `with prepare(child.run(runtime, offered)) as run:` and read `run.signature` instead of unpacking a pair. Delegate directly with `return (yield from child.run(runtime, offered))` or delegate a prepared run with `result, obs = yield from run.delegate(obs)`.
- **Observation inputs.** Local policies [declare inputs](../positronic/policy/DESIGN.md#observation-signatures) with `obs = yield Signature(required=..., optional=...)`. Include any decision clock keys you read. Both fields accept iterables and now expose `frozenset`s instead of tuples. A bare yield leaves selection to the caller; `Signature()` selects nothing. Declare expanding observation sources with `Observation(..., suffixes=...)`.
- **[Submitted work](../positronic/policy/DESIGN.md#submitted-work).** All processors see the same completed answers throughout one outer resumption. Yield before reading a new answer, even if the worker has already finished. Direct drivers must use `executor.start_resumption()` for the snapshot before each outer `send()`. `start_tick()` and `finish_tick()` bracket the timed call in the harness. A completion notification alone no longer makes an answer readable.
- **Pose frames.** Declare the [frame](../positronic/drivers/roboarm/README.md#declaring-pose-frames-in-a-policy) of each pose you read or command with `Signature(ee_frames=...)`. Declaring a command frame does not request the target as an observation.
- **Episode metadata.** `Runtime.set_metadata()` and `Executor.metadata_snapshot()` are removed. The harness and replay read requirements from the run signature. Report episode settings with [`telemetry.set_static(name, value)`](#telemetry).
- **Codecs.** `Codec` is a `Processor`. Use `prepare(codec.run(runtime, capabilities, child))` around a child processor. `codec.wrap()` takes synchronous functions only. Implement `capabilities(parent)` to describe encoded fields and `signature(parent, child)` to declare encoder inputs. By default, inputs are unspecified.
- **Missing predictions.** `Codec.run` and `Codec.wrap` pass missing predictions to `decode(None)`. The default decoder returns `None`; custom decoders decide how to handle it.
- **[Selectors](../positronic/policy/PROCESSORS.md#selectors).** Replace `Needs.pause_while_not_driving=True` with `Dagger(base, manager, shadow_base=False)` or `Source(..., shadow=False)` on the parent. `Needs.helpers` and the `helpers` argument to `check` and `unmet` are removed. Selector roles and help requests are unchanged.

#### Deployment and compatibility

- The Python signature changes preserve published `needs` and `ee_frames` entries. `Processor.meta()` still supplies deployment settings. Implement `codec.meta()` as a method; training transforms still expose `.meta` as a property.
- Clients accept `pause_while_not_driving=False` and an empty `helpers` list in legacy metadata. They reject explicit pause requirements and named helpers.
- `TransformImages` takes `crop`, a `CropBox` that cuts each frame before the resize. `crop` publishes version 3 of `transform_images`, so a client that predates it refuses the stack with the versions it supports. Without `crop` the codec publishes version 1 or 2, as before. `CropBox` moves from the ABC-DiT codecs to `positronic.dataset.transforms.image`.
- `SelectObservationFields` takes `optional`, a list of output fields from `mapping`. The codec leaves out an optional field when its source is absent from the observation, and sends it when the source is present. Every other field is required, and an absent source raises `KeyError`. `optional` publishes version 2 of `select_observation_fields`, so a client that predates it refuses the stack with the versions it supports. Without `optional` the codec publishes version 1.

#### Serving Ora

- The `ora` vendor serves Ora, the bimanual YAM policy of Amazon FAR, through Ora's own model server ([#1826](https://github.com/Positronic-Robotics/positronic/pull/1826))
- `docker/Dockerfile.serve-ora` builds a serving image of Ora for two YAM arms, with Ora's model server, its mixed-precision checkpoint and its drafter inside, so it starts with no network. It needs a Blackwell GPU

### Telemetry
- `Runtime.record` was removed. Use `telemetry.append(name, value)` for timestamped samples under `policy.log.<name>` and `telemetry.set_static(name, value)` for the latest value under `inference.policy.<name>`. Recording works without profiling.
- Selector outcomes, schedule statistics, remote session details and LLM usage and transcripts are reported through static telemetry. Publish a new value when it changes rather than mutating one already published.
- Use [`telemetry.scope(name)`](telemetry.md#scopes-and-recording) to prefix series and static names and label profiling spans. Submitted work inherits the scope and recorder. `telemetry.records_to(recorder)` binds a recorder outside the harness.
- `Runtime.start` was removed. Decorate `run` with `@telemetry.instrument(profile=telemetry.Level.STEP)` to time each generator resumption without counting time suspended at `yield`.
- Use `telemetry.append(name, value, lossless=True)` for [series](../positronic/policy/DESIGN.md#recording-and-logging) that must be recorded in full. Lossless writes can delay the next step. Custom recorders must accept the `lossless` keyword to handle these series. Other series remain best effort.

### Teleop
- A teleop session can name its input with the session parameter `teleop_input`: `HEADSET` or `LEADERS`. A session that names none uses the input of the service, as before. The service refuses a session that names an input that it does not take
- `positronic teleop --input_per_session=True` takes the headset and the leader arms in one service. Each session picks its input with `teleop_input`, and a session that names none uses the headset. The leaders take the controls from the pedal or the keys of the window ([teleop](../positronic/teleop/README.md#the-headset-and-leader-arms-in-one-service))
- A teleop service with the headset and the leader arms opens the leaders for the first leader session, not at its start. A headset session never waits for them. The service drives each leader to rest and closes it when a headset session starts, after 5 minutes with no leader session, and when it stops. A leader that does not come to rest keeps the leaders open. A service with leaders and no headset opens them at its start, as before. `LeaderArm` has a new method `rest`

### Drivers
- A Trossen leader arm (`TrossenLeader`) travels by its motors to rest at the end of its context, before it goes idle. Before, it went idle where it was, and an arm that did not rest fell. A leader that is not at rest after the time of the travel and 2 s goes idle, and the log says that it can fall. `TrossenLeader.rest` drives the arm to rest and returns a `RestOutcome`. The `rest_check` setting (`RestCheck`) sets how near to rest each joint must be, the margin of the wait, and how many travels to rest it waits for when a reconnect starts the travel again; `travel_to_rest` runs that check for any leader arm

### Runtime
- `pimm.Sleep(0)` gives other due loops a turn and schedules the earliest possible wake. `pimm.Yield()` waits for another loop to schedule a wake
- A background process of a `pimm.World` runs its shutdown also where a SIGKILL ends the main process inside a read or an emit of a shared-memory payload. Before, the lock of that pipe stayed held, so the next emit or read of the background process waited for ever, and an arm driver did not park its arm. The background process now takes the lock over. A payload that an emit copied only in part is not delivered
- An episode can record a camera that the policy does not observe, wired through `Eval.privileged`. A `CameraFrame` gives each of its outputs as a signal, such as the color image and its 16-bit depth. Before, such a camera ended the episode with an error. A camera that is only recorded and does not get ready no longer fails the ask: the harness logs the error, runs the episode without the camera and asks it to repair between episodes. The policy gets the meta of the cameras that it observes only, and `positronic.offboard.replay_episode` leaves recording-only inputs out of what it sends
- `positronic-inference web_eval` runs the trials of an eval from the browser console and records the signals of `Eval.privileged`, such as a camera that the policy does not observe. `positronic.inference.web` takes the same signals as `privileged`. Before, an attended run from the console did not record them
- Each episode has the static item `privileged_samples.<name>`: the number of samples that it holds of the recording-only input `<name>`. A camera that sent no image since the run started has 0 there, and one that stopped before the episode with no error has 1, its last image. Before, the statics of a silent camera were the same as those of a healthy camera

### Hardware
- `Grasp`, `GraspTuning` and `capped_target` move from `positronic.drivers.roboarm.yam.grasp` to `positronic.drivers.gripper.grasp`, so another gripper driver can use them. `GraspTuning` has no default values, and `Grasp` takes `max_step_s`, the longest step of its target. The YAM values stay in `positronic.drivers.roboarm.yam.grasp` as `DEFAULT_GRASP` and `MAX_GRASP_STEP_S`. A YAM gripper closes as before
- After a touch, the force cap of a YAM gripper follows the damping torque of the motor through a low pass of `GraspTuning.damping_lag_s` (0.02 s). Before, it followed each speed reading. The motor acts on a target about 8 ms late, so that cap could feed a shake of the grip at about 30 Hz, for seconds, when i2rt's control loop ran at about 140 Hz. The hold force does not change. In a simulation of a grip that does not shake, the fingers follow an object that slips out by 8 % of the stroke in 0.36 s, against 0.32 s before
- A YAM gripper reads a touch also from a launch of the target after it rested at the request, when the mean closing effort of the launch is above `GraspTuning.pressing_share` (2/3) of the launch cap and the motor moved in that close. Before, a request that closed in small steps on an object could ask for several times the force cap after a step, so the gripper hit the object again and again
- The Trossen driver and the `trossen` embodiment take `gripper_force_cap_n`, as the YAM driver does, and the driver takes a new cap on its `gripper_force_cap_n` input. With a cap, the finger setpoint stops closing where the gripper effort that the controller reports reaches the cap, and it holds there. An open is never held. The arm meta states the cap in force. With the default, None, the fingers move as before: the controller pushes up to its own effort limit. Each episode of a Trossen arm records the gripper effort as `robot_state.gripper_effort`, in N along the finger joint. No rig has measured which cap holds which object yet
- Each frame of a V4L2 camera, such as a RealSense D405, carries its frame number, its capture time and its hand-off time, so an episode records them in the time index of the image. The timelines are `camera.frame_number`, `camera.capture` and `camera.handoff`. A gap in the frame numbers of an episode is frames that the V4L2 driver counted and the episode does not hold: the camera system did not send them, or the recorder did not read them. The numbers go on after a reopen, and they do not count the frames lost while the camera was away. The capture time is the time that the kernel gives the frame, which can be later than its exposure. A ZED camera over UVC gets the frame number too. A frame that the kernel stamps on no monotonic clock carries its number only. A compressed V4L2 camera, such as an Arducam with MJPEG, now sends each image when its own frame arrives. Before, it sent the image when the next frame arrived. It logs and drops a compressed frame that does not decode, and an image of another size than the device set. Before, such an image ended the run or filled the frame with a wrong image
- The guard of a Franka holds the fingers of the Robotiq gripper at the sides of the box at their measured opening, down to the opening that the gripper moves to. Before, it held them at every opening at once, so also an open hand kept the lowest shape, that of the closed fingers. This changes a move only with `Guard.gripper_hulls`: an open hand can then go up to 13 mm lower at a desk, and a closed hand up to 15 mm nearer to a wall beside its fingers. A close command counts as closed at once. Turn the hulls on only for a box that was measured with them. `Robotiq2F.move` sends each reading as a `GripperMove`, and `gripper_move` of the arm takes it. No embodiment links the two: connect them with `world.connect(gripper.move, robot_arm.gripper_move)`. Without the link, or 0.25 s after the last reading, as while the gripper activates or holds an error, the guard holds the fingers at every opening, as before. The `franka` extra needs `positronic-franka` 0.12.23
- When a pad of a Franka reaches the press cap of a side of its workspace box in the torque loop, the arm now slides along the side with the press at the cap. Before, the arm stopped there. The cap does not change. Also, a target that the box moves along a side keeps each joint 0.05 rad inside its soft limits, the same margin that the driver keeps for each target. Before, such a target could take a joint up to its soft limit. The `franka` extra needs `positronic-franka` 0.12.23
- The YAM arm config, `yam_bimanual` and the YAM driver take `clip_self_collision`, as the `Guard` of a Franka or a Trossen arm does. False turns off the checks that keep two links of the arm, its gripper or its attachments clear of each other. The guard then holds the arm at the sides of its workspace box only. The default, True, changes nothing. The arm meta of a YAM arm states `clip_self_collision`, so each episode records it. It is False for an arm that runs no guard
- The YAM arm config, `yam_bimanual` and the YAM driver take `slide_along_sides`, False by default. With True, a side of the workspace box takes only the part of a move toward it, so a gripper that a target presses on the desk goes on along the desk. With False, a side stops or slows the whole move, and a target far under the desk can hold the arm in place. An arm that slides also nears a side at up to `slide_approach_per_s` times its distance, 4/s by default against 2/s, so the fingers get to the desk sooner. A slide keeps the joint limits of a stream and keeps the arm clear of its obstacles. The arm meta states `slide_along_sides`, so each episode records it ([YAM](../positronic/drivers/roboarm/yam/README.md#the-sides-of-the-workspace-box)). The `yam` and `trossen` extras need `shared-kinematics` 0.1.14
- The YAM arm config, `yam_bimanual` and the YAM driver take `slide_along_own_links`, False by default. With True, two parts of the arm at the limit of their clearance, such as the gripper and the base, take only the part of a move toward each other, so the arm goes on along its own link or away from it. With False, they stop the whole move. It needs `slide_along_sides`. The arm meta states `slide_along_own_links`, so each episode records it ([YAM](../positronic/drivers/roboarm/yam/README.md#the-sides-of-the-workspace-box)). The `yam` and `trossen` extras need `shared-kinematics` 0.1.16. Its shapes of the YAM links and gripper are closer to the parts, so the guard of a YAM arm stops two parts nearer to each other than before, also with the setting off
- Both ZED drivers, `SLCamera` and `ZedUvcCamera`, drop a frame whose rows are shifted from some row down to its end, as they drop a frame that starts with zero fill. A ZED can lose a part of a frame with no error. The rows above the loss are then right, and the rows below it are shifted. Before, such a frame reached the policy and the recording. The driver compares the last rows of the left eye with those of the frame before, which takes about 0.1 ms. A shift that starts in the last 8 % of the rows still passes, and so can one in a dark image. When the light goes off at once, the driver can drop one good frame
- The YAM driver logs the rate of its commands to the motor chain every 10 s, and the longest time between two of them. The driver aims at 100 commands/s, so the line shows a host that is too slow for it
- On a Franka arm, `robot_state.guard.bindings` and `robot_state.guard.self_bindings` count a command once at each side of the box that holds it, and once for the arm links, as on a YAM and a Trossen arm. A command counts whether the pose solver, the cut of the target or a brake held it. Before, a pose that the solver held about 1 cm above a side did not count, so the count stayed 0 there. A synchronous Franka move to such a pose now ends `BOUNDED`. [Connect your model](connect-your-model.md) tells how to read the count of an old recording
- The guard of a YAM arm takes the reading of the motor chain that the tick took, and adds no read of its own. Before, a tick with the guard read the chain up to five times, and each read can wait for the control thread of i2rt, which slows the loop
- With `slide_along_sides`, the YAM servo keeps the hand on its path along the desk when the arm sags below its command. Before, the servo aimed at joints that the guard let the arm never reach, so the hand could leave the path by several centimeters and turn ([YAM: the guard](../positronic/drivers/roboarm/yam/README.md))
- The servo of a YAM arm moves with less jerk. The joints that it sends follow the IK state as a critically damped system, in place of a time-optimal plan. That plan turned each late tick and each step of the target into a burst of speed. In a simulation of recorded headset streams with `servo_speed_share` 1, the jerk of the hand falls by about 45 %, and the hand trails the target by about 10 ms more. No real arm has run it. `ServoTuning.follow_rad_s` sets the natural frequency, 30 rad/s by default. The speed, acceleration and jerk limit of `yam_motion` hold as before. The servo starts again from rest after a tick later than 80 ms. Before, it did so after 40 ms ([YAM: the stream settings](../positronic/drivers/roboarm/yam/README.md#stream-settings))
- With `slide_along_sides` and an acceleration limit, the hand of the YAM servo goes on along a side of the workspace box beside its target. Before, a target that dropped quickly under the desk and then moved along it could leave the hand about 15 cm behind, turned by about 30°, until the target rose again and the hand jumped to it ([YAM: the sides of the workspace box](../positronic/drivers/roboarm/yam/README.md#the-sides-of-the-workspace-box))
- The servo of a YAM arm does not leave a target that passes the reach of the arm. Before, a target a few millimeters past the reach made the arm turn the gripper back to its asked angle at the cost of the point. With a joint at its limit, the hand could move more than 10 cm away from the target in half a second. Past the reach, the arm now gives up the angle of the gripper before the point, as it does within the reach. `ServoTuning.past_reach_rotation_scale` is removed
- The servo of a YAM arm moves in real time also when its loop runs slower than 100 Hz. A step covers the time since the last joints sent, up to the usual tick: the median of the last 15 ticks, 10 ms or longer. Before, a step covered 10 ms at most, so in a loop of 16 ms ticks the servo moved at about 60 % of its planned speed and came later behind each target. One slow tick still does not make a step longer, and a loop that slows down while the arm moves makes it longer within the joint acceleration limits. `ServoModel` of `positronic.drivers.roboarm.servo` takes `tick_s`, the shortest tick of the loop, in place of `max_step_s`
- The YAM driver takes `servo_speed_share` as an input, from 0 to 1 and 0 by default. It sets how much of the joint speed of the servo each motor gets with its target. With the default, each motor gets the speed 0, as before, so its damping brakes each move and the arm trails its target. In a simulation of the motors, a share of 1 takes more than half of that trail off. No real arm has run it. The port `sent_speed_share` gives the share that the motors got when it changes, and each episode records the share at its start and each change as `robot_setpoint.speed_share` ([YAM](../positronic/drivers/roboarm/yam/README.md#stream-settings))
- The guard of the Trossen arm keeps the press of each finger pad under the press cap of the workspace box, where the box lets a pad past a side. The limit uses the gains and the effort corrections that the controller reports, and takes the sag of the arm under its own weight out of the press. The pads stop at each side in a move that the controller plans. When the arm rests after such a move and a pad presses over the cap, the driver raises the target until the press is at the cap. The first touch of that move is not limited. With gains that give no joint stiffness, the pads stop at each side in every move. Before, nothing limited the press
- The guard of a YAM arm keeps the press of each finger pad under the press cap of the workspace box, where the box lets a pad past a side. The pad still slides along the side. The limit uses the joint gains that the chain reports and the sag of the joints under gravity. For the sag, `Compensation` takes `balance_factor`: per joint, the gravity factor at which the joint rests at its target. An arm with no `balance_factor` stops its pads at each side, and the log says so. No YAM box lets a pad past a side today, so nothing changes with those boxes
- A YAM arm with a `shared_space` keeps each of its parts 25 mm from each part of the other arm, at the joints sent and at the joints read. The parts are the links, the gripper body, the fingers and the attachments. A finger may touch a finger, and a step that takes the arms apart is always free. Where each arm holds the other for 0.3 s, one arm goes back along its own path, up to 0.5 rad, and waits up to 1 s. An arm that hears nothing from the other arm for 60 ms holds still. Before, an arm moved only in a space that the other arm granted, and it stopped far from the other arm. `SharedSpace` moves to `positronic.drivers.roboarm.arm_to_arm`, and `goes_back` takes the place of `wins_ties`. The ports `pose` and `other_pose` take the place of `claim` and `other_claim`. The guard needs no box. An arm with no `shared_space` sends the same joints as before ([YAM](../positronic/drivers/roboarm/yam/README.md#two-arms-in-one-work-space))
- A YAM arm with a `shared_space` sends on its port `other_arm_bindings` how many commands the other arm held it short of, by the rule of `robot_state.guard.bindings`. `cfg.embodiment.bimanual` gives the count as the observation `robot_state.{side}.guard.other_arm_bindings`, and a recording keeps it. The arm needs no workspace box for it. The arm meta carries `arm_gap`: the gap in m that the arm keeps to the other arm, or None ([Connect your model](connect-your-model.md))
- `cfg.embodiment.yam_bimanual` takes `keep_arms_apart`, False by default. With True, each arm gets a `SharedSpace` and stops 25 mm from the other arm, and the right arm makes way where each arm holds the other. The wiring of an embodiment connects the two arms that have a `SharedSpace` (`connect_shared_space`), and refuses another number of such arms ([YAM](../positronic/drivers/roboarm/yam/README.md#two-arms-in-one-work-space))
- Two YAM arms with a `shared_space` can hand over a small object. A part of a hand keeps 5 mm from each part of the other arm, and a finger may touch each part of the other hand. The parts of a hand are the gripper body, the fingers and the attachments on the link that carries the gripper. Two links still keep 25 mm. Before, each pair but two fingers kept 25 mm, and that gap held the arms apart in a handover. `SharedSpace` takes `hand_gap_m`, 0.005 by default, and the arm meta carries it as `hand_gap` ([YAM](../positronic/drivers/roboarm/yam/README.md#two-arms-in-one-work-space))
- A YAM arm with a `shared_space` checks the parts of the other arm as arrays, with one row per capsule. On a server CPU, the check of a step takes 0.23 ms in place of 0.55 ms at the median. No arm motion changes. The `yam` extra needs `shared-kinematics` 0.1.17
- On the servo, a YAM arm with a `shared_space` rests where a slide along the other arm comes no nearer to a target that stands still. Before, the arm could slide on along the other arm for as long as the target stood, and its hand could move away from the target by several centimeters. A new target or a move of the other arm ends the rest. Each rest counts once in `robot_state.{side}.guard.other_arm_bindings`. `SharedSpace` takes the limits of a rest, `slide_rad`, `nearer_m` and `apart_m_per_rad` ([YAM](../positronic/drivers/roboarm/yam/README.md#two-arms-in-one-work-space))
- The YAM arm config, `yam_bimanual` and the YAM driver take `joint1_range`, the lowest and the highest angle of the base joint, None by default. Each target stops there, so an arm of a bimanual rig does not turn back past its own base. `yam_bimanual` takes one range for each arm. An arm that starts past the range comes back at the speed of its move. None changes nothing. The arm meta states a range that is set, so each episode records it ([YAM](../positronic/drivers/roboarm/yam/README.md#the-range-of-joint-1))

### Evals
- `positronic eval run` runs RoboDojo's tasks: `--eval=.sim.robodojo.benchmark` for every task, one dimension of the benchmark such as `.sim.robodojo.precision`, or one task such as `.sim.robodojo.stack_bowls`. Each trial is one layout of a layout set (`--eval.layout_set`, 0 by default). A list of sets, such as `--eval.layout_set=[0,1,2]`, runs every task on each set. The seed of an episode is `--eval.seed` plus the number of its layout. It changes only RoboDojo's random choices in the episode, and `--eval.seed=0` gives the seeds of RoboDojo's own eval. Without it, each run draws a seed. Each trial records its seed as `eval.seed`. Each task runs the episodes of RoboDojo's own eval, or `--eval.trial_count` layouts. A layout that RoboDojo finds unstable every time is left out, and the next one takes its place. The env resets another unstable layout again. When the task marks a layout unstable during the episode, the episode ends with the fault `unstable_layout`, and the eval runs the same layout and seed again. A trial has 3 attempts in all, and each of its episodes records the attempts so far as `eval.layout_attempts`. A score leaves out each episode with the fault. A trial whose last episode has the fault and 3 attempts has no score. The robot is two ARX X5 arms. The reset of each trial gives the text of its layout as the instruction. A RoboDojo task record states the seconds of one action, and the default deadline is 10 s after the step limit of the task. The first start fetches RoboDojo's assets from Hugging Face. A start with each asset in the checkout does not connect to Hugging Face
- A RoboDojo arm takes Cartesian and Cartesian-delta commands, as well as joint commands, and reports `ee_pose` at `gripper` of the bundled ARX X5 model (`models.bundled_arx_x5_model()`). RoboDojo's own IK solves each pose at `link6`. An arm whose pose has no IK solution holds, and the env logs the pose. A step with joint and hold commands only does not change
- A RoboDojo eval records three privileged signals at each step, and the policy never gets them. `object_pose.<object>` is the pose of each object of the layout, as RoboDojo's checks read it. `checks.<counter>` holds RoboDojo's counters of the task's checks, from which RoboDojo derives its reward. `process_score` is RoboDojo's process score, from 0 to 100
- A policy in a RoboDojo eval gets `commanded_grip.<arm>`, the gripper command that RoboDojo last applied, with 1 for open. RoboDojo's own eval gives a policy this value as the state of the gripper. `grip.<arm>` stays the measured closure
- A RoboDojo env server steps several episodes of one task and one layout set in one process, each with its own layout and seed: `serve_robodojo(max_envs=N)`, or `--max-envs N` for `serve.py`. An episode that ends, or that RoboDojo finds unstable, does not stop the others. RoboDojo limits the episodes at a time of a `_random` task, and the server refuses a larger batch
- A RoboDojo eval takes `env_server` and `batch_size`, as a RoboLab eval does, so several `positronic eval run` clients can share one RoboDojo server. `python -m positronic.simulator.robodojo.launcher --max-envs N --port P` starts the server, `--eval.env_server=host:port` dials it, and `--eval.batch_size` is how many evals start each batch on it. An eval that runs an episode of a task again goes first, and the evals that are done with the task wait
- RoboDojo runs on Isaac Sim 6.0.1. Before, it ran on Isaac Sim 5.1. The first start installs a second environment beside the old one, in `.venv-isaac60` of the RoboDojo checkout, and you can delete the old `.venv` there. Isaac Sim 6.0 has no particle cloth, so the garment of `fold_clothes` and `fold_clothes_random` is a PhysX surface deformable. A score of these two tasks does not compare with a score from Isaac Sim 5.1. `robodojo/garment_validate.py` checks the garment on a GPU host. An env server steps at most 5 episodes of `make_toast` at a time, because more of them crash the physics of Isaac Sim 6.0.1. The eval skips the four layouts of `fill_egg_holder` that RoboDojo's stability check refuses every time on 6.0.1
- The first episodes of a RoboDojo env server render with the same light as the later ones. Before, a renderer that started late, for example on a machine with a cold disk cache, wrote its defaults over the render settings, and the first batch of episodes had darker walls in each camera. The server now waits for the renderer, and stops with an error when the renderer does not start within 10 minutes
- `positronic_evals.robodojo.first_layouts` gives the layouts that a RoboDojo eval runs, without the layouts that RoboDojo finds unstable every time. `eval_vocabulary.episode` names the layout set, the layout and the attempts that a RoboDojo episode records, and the most attempts of a layout. A program with no robot stack can import both. The task record of a RoboDojo task whose text comes with the layout now states a general text. The policy still gets the text of its layout at the reset
- `.real.yam.bimanual_yambox_d405_4cam` runs the yambox station with its three D405 cameras and records a fourth D405 as `image.exterior_2`. The policy does not see the fourth camera. Set `YAM_FOURTH_D405_SERIAL` to the USB serial of the camera. `.real.yam.bimanual` takes `recorded_cameras`, the cameras that an episode records and the policy does not see
- `serve_molmo_spaces` takes `hook_env`, and the launcher command takes `--hook-env DIR NAME=VALUE`: environment variables for the env server of each hook file under a directory of the hook root. The env server of a hook file gets the variables of each such directory that holds the file, and the variables of the innermost directory win. A directory outside the hook root is refused, and so is `PYTHONPATH`, which holds the env server modules

### Platform client
- A plan that names a RoboDojo eval can state `layout_set`, one of RoboDojo's three layout sets: 0, 1 or 2. A plan that states none runs set 0. A dump leaves the field out while it is None ([Eval plans](../client/README.md#eval-plans)). `positronic-platform-client` goes to 0.47.83

### Simulation
- An env-server reset has a `draw` beside its `token`. The token is a function of the scene only. The draw is what one trial alone draws in that scene: the seed of an ABC or LIBERO trial, and the episode index and the seed of a MolmoSpaces trial. All slots of a batch still send one token, and each slot sends its own draw, so an env server with several slots can run trials with different seeds in one batch. RoboLab has no draw, and its messages do not change ([the reset](../positronic/simulator/README.md#the-token-and-the-draw-of-a-reset))
- An env server or an adapter of your own must change. `EnvProtocol.reset` takes `(token, draws, slots)`, and `reset_slot` takes `(token, draw, slot)`. `EnvAdapter` has a new abstract method, `reset_draw`. `EnvConnection.reset` takes the draw as its second argument and `batch_size` by keyword only
- Update a MolmoSpaces eval and the env server that it dials together. A server of the other version refuses the reset with an error

### Teleop
- The session parameter `tool_rotation` and `positronic teleop --tool_rotation=True` turn on tool rotation. While the headset shows the wrist camera of an arm, a turn of the hand turns that arm's gripper about its own axes. A shift of the hand stays in the world mapping. When the view changes while control is on, the new turn mapping starts from the last target, and the shift axes stay. `cfg.policy.teleop_trossen_tool` is `teleop_trossen` with tool rotation. The default is off ([Tool rotation](../positronic/teleop/README.md#tool-rotation))

## [0.4.21] - 2026-12-23

Client 0.47.80 and its CLI read more of a run. They list the episodes of a run, read its delivered reports and the interim report of a rig plan, and give its address on the console. They read the credit history, the expiry of credits and the price list, and turn the emails about runs off and on. `positronic eval list` takes a search, filters and an order. `positronic eval catalog` lists the real robots that a plan can name. A task of a plan can set the instruction of the policy with `prompt`.

The client also has the calls for three functions that the platform does not serve yet:

- The platform refuses a plan that states `station`, and `positronic eval station` prints that the function is not available.
- Share links are not enabled on the platform, so each `positronic eval share` command fails.
- Private replays are not enabled on the platform, so `get_replay_grant()` fails.

Check these changes before you update:

- The client no longer speaks session protocol v1. It refuses a policy server that announces no `protocol_version`, and the error tells you to rebuild the server. Each server built with positronic 0.2.1 or older is such a server. Rebuild it with 0.3.0 or later.
- `RigShape` is a `str`, not an enum. It has no stored number, no iteration, no `is_real_robot` and no `arms`. Read `arms` from `catalog_embodiments()`.
- The `trossen` embodiment swaps its two default controller addresses. The left arm is now 192.168.1.5, and the right arm is 192.168.1.4. A rig with the other order states `left_ip` and `right_ip`.
- A YAM arm refuses a workspace box that the arm at its park pose is past. Its fingertips now stop at a side of the box, not 5 mm before it.
- A program that serves an env server outside a `World` must handle SIGTERM itself. If it does not, the server stays alive.

The release also adds the start pose `trossen_staged`, and a takeover from a model with leader arms ([teleop](../positronic/teleop/README.md#take-over-with-leader-arms)).

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.80 |
| `positronic-evals` | 0.2.30 |
| `positronic-eval-vocabulary` | 0.7.8 |
| `positronic-model-server` | 0.4.0 |
| `positronic-wire` | 0.12.13 |

### Teleop
- [Phone touch controls](../positronic/teleop/README.md#touch-controls-on-a-phone) let an operator watch a camera, steer one arm and change the grip together. Drag or tilt the phone to steer. If the video stops or the connection drops, tap Control again after recovery. Touch requires single-arm clutch control. Use the headset for DAgger takeover.
- `positronic teleop --control_mode=@positronic.cfg.hardware.roboarm.DROID_IMPEDANCE` sets the control mode of each arm command that the teleoperator sends, also in a takeover from a model. With the DROID impedance, the fingers of a Franka can press below the bottom side of its workspace box, as far as the box allows. Before, each command ran under the stiff native law of the arm, which keeps the fingers above that side. The default is the native law, as before ([teleop](../positronic/teleop/README.md#control-mode))
- The headset page moves the left eye image and the right eye image of a stereo camera from the centre of the panel as each eye is moved from the middle of the eyes. A point far from the camera shows far away, not on the panel 2 m from the head. The page reads the eye positions from the headset each time it places the panel ([teleop](../positronic/teleop/README.md))
- The log line of the controller messages, each 5 s, also gives the late frames of the headset page and its frames with no head pose. The page draws nothing on a frame with no head pose, and in a session over the room the headset can then show the room. Before, the two causes looked the same in the log: a long interval of the page

### Platform client
- A task of an eval plan can state `prompt`: the instruction that the policy gets in each episode of that task, in place of the instruction of the catalogue task. The operator sets the table up as the catalogue task states. `ResolvedTask.instruction` states the instruction that the policy gets in each task. A dump leaves the field out while it is None ([Eval plans](../client/README.md#eval-plans)). `positronic-platform-client` goes to 0.47.73
- `PlatformClient.catalog_embodiments()` answers the real robots that a new eval plan can name now, for the organizations of the key. Each entry has the `rig_shape` that a plan states as `id`, the `arms` that the `embodiments` of a task list, a `title` and a `description` of the robot. The platform refuses a plan for another real robot with `bad_request`, and `PlatformError.embodiments` holds the names that the plan can state. `positronic eval catalog` prints the list too, and `--json` prints it as `embodiments`, null where the platform does not list them ([Eval plans](../client/README.md#eval-plans)). The example `yam_plan.yaml` states `rig_shape: yam_d405`. `positronic-platform-client` goes to 0.47.74
- `RigShape` is a `str` that takes each name, not a closed enum, so a new robot needs no new client. `RigShape.franka` and the other constants stay, a comparison with a constant and `name` work as before, and a YAML or JSON plan does not change. The client no longer refuses an unknown name, or `dagger: true` on a simulator: the platform does. `RigShape` has no stored number, no iteration, no `is_real_robot` and no `arms`. Read `arms` from `catalog_embodiments()` ([Eval plans](../client/README.md#eval-plans))
- `PlatformClient.get_report()` answers the HTML document of one delivered report. `console_url` is the address of a run or of a report on the console, in the answer to `submissions.create`, in each row of `submissions.list` and in each entry of `report_versions`. An entry also carries its `id`, `link` and `what_changed`. `positronic eval report` lists the reports of a run and writes one to a file, and `positronic eval open` opens a run or a report on the console ([usage](../positronic/cli/eval/pages.md)). `eval run`, `eval status` and `eval list` print the address of the run. `positronic-platform-client` goes to 0.47.75
- `PlatformClient.list_episodes()` answers every episode of a run, with its outcome, its duration, its public replay and its address on the console. `get_interim_report()` answers the report of a rig plan from the results that it has now. `get_replay_grant()` answers the address of a private replay and a `ReplayGrant`, and `read_replay()` reads a file of that replay with the grant. `positronic eval episodes` lists the episodes, `positronic eval open --episode=<number>` opens one, and `positronic eval report --interim` writes the interim report ([usage](../positronic/cli/eval/pages.md)). `positronic-platform-client` goes to 0.47.76
- `PlatformClient.list_ledger()` answers what changed the credits of an organization, one page at a time, and `credit_expiry()` the time at which its available credits expire. `user_settings()` and `set_user_settings()` read and change `run_emails`, the switch of the emails about the runs that a user files. `positronic account credits ledger`, `positronic account credits expiry` and `positronic account settings` do the same ([usage](../positronic/cli/account/history.md)). `positronic-platform-client` goes to 0.47.77
- `PlatformClient.create_share()`, `list_shares()` and `revoke_share()` make, list and close the links that open a report, a replay or an episode for a person with no account. `positronic eval share create`, `list` and `revoke` do the same ([usage](../positronic/cli/eval/share.md)). `positronic-platform-client` goes to 0.47.78
- `PlatformClient.list_submissions()` takes `search`, `status`, `kind` and `order`, and `list_purchases()` takes `order`. `positronic eval list` takes `--search`, `--status`, `--kind` and `--newest-first`, and `positronic account credits list-purchases` takes `--newest-first`. A row of `submissions.list` carries `phase`, what the run does now, `filed_by` and `charge`, and `positronic eval status` prints them. `PlatformClient.pricing()` and `positronic account credits pricing` read the public price list. `positronic-platform-client` goes to 0.47.79
- A plan that states its tasks can name `station`, the one station of its `rig_shape` that runs it. Each entry of `catalog_embodiments()` lists the `stations` that a plan of the key can name, `get_submission()` answers the `station` of the plan, and `set_station()` changes it. `PlatformError.stations` holds the names that the plan can state. `positronic eval station` changes the station, `eval status` prints it, and `eval catalog` lists the stations. A dump of the plan leaves the field out while it is None ([Choose the station](../client/README.md#choose-the-station)). `positronic-platform-client` goes to 0.47.80

### Datasets
- A Franka inference recording can now include the joint angles the driver requested for a streamed command. [Match the request](../positronic/drivers/recording/README.md#joint-requests-from-the-franka-driver) to the original command by its exact emission time. The guard can still change the target. The policy receives no new observation
- `GstH264Encoder` converts each RGB frame to the raw format of its `gst-launch-1.0` process with `cv2.cvtColor`, not with a numpy copy of each channel. The process reads the same bytes, and the conversion takes less CPU time
- A signal writer keeps the times of its unwritten rows in int64 arrays, not in lists of Python integers. A full pass of the garbage collector stops each thread of the process. It visited each of these times, so it took longer as an episode went on. Now it does not visit them, and the write of a chunk does not convert each time from a Python integer. The files that the writers write do not change

### Hardware
- On a YAM and a Trossen arm, `robot_state.guard.bindings` and `robot_state.guard.self_bindings` count a command once at each side of the box that holds it, and once for the arm links, with `HoldCount` of `shared-kinematics`. Before, a streamed `CartesianDelta` to a Trossen arm counted again on each tick that a side cut, and a pose that came to a second side later did not count there. No arm motion changes, and the count of a Franka arm stays as it was
- The Trossen idle park runs in the run loop of the driver, one step a tick, as the YAM idle park runs. A `ready` call during the park takes the arm home at once, and a `set_bounds` call during the park answers at once with the error of an arm that moves. A link that drops or a joint that runs too fast no longer ends the park: once the arm takes moves again, the park goes on to rest from where the arm reads. Before, a `ready` or a `set_bounds` call waited until the arm reached rest, and a dropped link or a fast joint left the arm away from rest until a `ready` call
- The guards of the YAM and Trossen arms take the opening of the fingers from `GripperReport` of `shared-kinematics`, as the guard of the Franka arm does. On a Trossen arm, one read of the controller that fails no longer adds a pass of the closed fingers to `robot_state.guard.deepest`: a reading holds for 0.25 s
- The guard of the Trossen arm holds the fingers at the sides of the box at the opening that the arm reports, up to the opening that the gripper moves to. Before, it held them at every opening at once. A planned move, such as a sync move or the travel to rest, still keeps every opening clear, because the controller plans it whole and a gripper command can come on the way. `guard.deepest` in the state reads the reported opening. The gripper table of `shared-kinematics` 0.1.12 has the same finger shape at each opening, so with that release no move changes. A gripper move alone does not move the arm: when the fingers open past a side, the next arm target goes no deeper
- A YAM arm with a workspace box keeps running where its gripper reads a little below 0 or above 1. The guard refused such an opening, so the driver did not open, and its shutdown could not hold or park the arm. A reading past either end now counts as that end
- A Trossen arm whose park stops short of rest holds where it stopped until its link drops, as a YAM arm holds until the control loop of its chain stops: a person must power it off. This holds for the park at the end of a run, after an overheat and for `power_off`. A move in flight answers `MoveAbandoned` as the hold starts. Before, the driver let the arm go at the end of a run, where it falls, and after a stop it held the arm until the run ended and then parked again. A travel to rest that the guard cuts ends at the guard, and the arm holds there. It no longer goes by the pose the run opened at and on to rest past the guard. One policy in `positronic.drivers.roboarm.heat` sets this for both arms
- The driver of a ZED camera over UVC drops a frame whose first raw row is all zero bytes, sends nothing for it and logs a warning, as for a frame with the error flag. After a frame that lost USB data, a ZED can send such a frame at full size with no error flag, with the rest of the picture shifted. Before, the driver sent it. A frame whose data breaks off lower in the picture still passes
- A V4L2 camera, such as a RealSense D405, runs each OpenCV call on the thread that calls it, as a ZED camera over UVC did. A pool of OpenCV threads took more CPU time for the colour conversion of each frame. The images do not change
- A YAM move to a joint target, and the move to the start pose, end at the settle timeout when each joint stayed within the tolerance of the target for `still_time_s` but the arm is not still. The driver logs a warning that names the joint that moved most, how far and how fast. Before, the move failed, and the arm read ERROR until a recover. A move that is out of the tolerance at the timeout still fails, and its error names that joint too. A park still ends only on a still arm, because the shutdown cuts the torque after it. `SettleTuning.arrive_on_goal_at_timeout` sets the rule for each tuning
- The ZED driver `SLCamera` with a `right_size` sends each frame as a `CameraFrame`: the left view, and the rectified right view of the same grab as the output `keys.RIGHT_VIEW`, in one message, with one capture time. A policy and the record get the right view under `image.<camera>.right`. The SDK resizes the right view to `right_size` on the GPU. A grab whose right view the SDK does not give sends no frame, and still sends its `stereo` pair where a consumer binds it and `stereo_on` is on. The SDK gives the right view on each grab and does not wait for a teleop session to ask for the `stereo` pair. A camera that sends no left view, or a mono camera, refuses `right_size`. With no `right_size`, a frame holds the left view alone, as before. The camera meta states `right_size`.
- A three-camera DROID rig gets the rectified right view of its two exterior cameras where `FRANKA_ZED_RIGHT_VIEW` is `1`. Each frame of an exterior camera then holds the right view of its grab at 640x360, so the policy and the record get it under `image.exterior.right` and `image.exterior_2.right` (`keys.camera_output(camera, keys.RIGHT_VIEW)`), with the left view of the same grab. A remote server gets a right view only where its needs name its key. With the setting unset or `0`, no camera sends a right view, as before.
- The plain USB video driver of a ZED, `ZedUvcCamera`, takes `right_size` too, so `FRANKA_ZED_RIGHT_VIEW=1` works with `FRANKA_ZED_DRIVER=uvc`. Each frame is then a `CameraFrame` with the left view and the rectified right view of the same grab, as the frame of `SLCamera`. The driver shrinks the raw right image and then rectifies it at `right_size`. Pixel (u, v) of the right view at 640x360 is pixel (2u, 2v) of the rectified right view at 1280x720, the grid of the ZED SDK. So its camera matrix is the camera matrix of the left view with fx, fy, cx and cy divided by 2. The left view and the `stereo` pairs do not change. The driver refuses a `right_size` larger than the image of one sensor. With no `right_size`, a frame holds the left view alone, as before. The camera meta states `right_size`, and `baseline`, the distance between the two lenses in metres, as the meta of `SLCamera` does. The driver still computes no depth
- `Guard.gripper_hulls` chooses the shape that a side of the workspace box meets on the gripper of a Franka or a Trossen arm. The default, False, is the capsules of `shared-kinematics` 0.1.12, so no arm changes. True is the hull of the mesh of each part, at each opening that the guard checks, and the fingers then reach up to 40 mm nearer to a side. Turn it on only for a box whose surface sides were measured with the hulls: at a side that was measured with the capsules, the fingers go past the surface. The meta of a Franka arm states `gripper_hulls`, so each episode records it. A YAM arm takes no `Guard`, and its shape does not change. The `franka` and `trossen` extras need `shared-kinematics` 0.1.13

### Replay
- An episode page of the dataset viewer that is opened with `?embed` fits a frame in another page. It shows the task, the publisher and the Static Data button in one row over the viewer. It hides the site menu, the dataset title, the episode number with its arrows, and the episode path and size. The page of a static export does the same. Without the parameter, the page shows each part as before

### Evals
- A simulator eval that is killed while it clones or checks out the source of its benchmark does not break the next eval. Before, the next eval failed on the half-made checkout until someone deleted it. A half-made clone of an earlier version must still be deleted by hand

### Vendors
- The OpenPI server accepts `--model.license` to declare the checkpoint terms in its handshake. It omits the license by default. Clients cannot set it.
- `positronic.vendors.lerobot_0_7` loads a checkpoint of LeRobot 0.7, with the extra `lerobot_0_7` (Python 3.12 or later). Each session runs its own LeRobot `PolicyRunner` over one copy of the weights, and a call returns the whole action chunk. `arms` splits each action among the arms. With `subtask_interval`, a policy that generates text, such as `fineart_vla`, names the next subtask of the task, and its actions follow that subtask. The vendors `lerobot` and `lerobot_0_3_3` do not change ([lerobot_0_7](../positronic/vendors/lerobot_0_7/README.md))
- `positronic.vendors.foveavla` encodes a FoveaVLA-Single request from a positronic observation, as FoveaVLA's DROID client builds it. `foveavla_obs` fits the left view of `image.exterior` into 224x224 with black bands, sends the left view and the right view (`image.exterior.right`) at 640x360, and takes fx and the stereo baseline from the camera meta, with the joints, the grip and the prompt. It refuses fx at or below 0 and a baseline outside 0.05-0.2 m. Its `meta` names the views, the camera meta, the joints, the grip and the task as needs, so a remote server gets the right view and the camera meta through them. `droid` decodes each step into absolute joint targets, and closes the gripper above 0.5.
- A script that gets SIGTERM ends its command first, and then ends with the status of the signal: `openpi/train.py`, `openpi/stats.py`, `gr00t/train.py` and `dreamzero/train.py`. Before, the command stayed alive with its GPU memory. The script waits for the command, so a command that ignores SIGTERM keeps the script alive
- `openpi/train.py` and `openpi/stats.py` print their command and only the variables that they set for it, not the whole environment

### Inference
- `positronic eval run` kills an env server that does not end within 10 s of SIGTERM also where the server runs below `uv`, as the LIBERO and RoboLab servers do. Before, it killed only `uv`, and the server stayed alive with its GPU memory
- The harness gives the recorder the copy of each updated observation array that the policy reads. Before, it gave the recorder a second copy. Each signal writer of a local dataset takes its own copy, so a policy that writes into its observation does not change the record. The harness still copies each output array of a policy, which the policy can write into after the step
- A server that gets SIGTERM closes its model before the process ends, as it does on Ctrl-C: `PolicyServer`, and `ModelServer` of `positronic-model-server` 0.3.24. A model that runs its backend in a child process stops that process there. Before, SIGTERM ended the server first, so the child kept its port and its GPU memory. SIGTERM during the load of the model ends the server when the load ends. The exit status stays the one of SIGTERM
- A server that takes depth names `encode_depth` in the client stack that it declares. The codec fits each uint16 depth image to the size that the server gives, by the depth nearest to the centre of each pixel and with 0 as padding, as `image_observation` fits an image of the same camera. It sends each image as a 16-bit PNG, which keeps each value. Its `meta` states the depth keys as needs: the client sends a depth image only to a server that names it, and a run with no depth stops with `UnmetNeeds` before the first call. `encode_png16` writes the PNG, and `positronic-model-server` goes to 0.3.25.
- `RemotePolicy` compares the frames that a server states in its metadata and in its client stack as parsed `EEFrame` values. A server can state one frame in both places with a rounded quaternion. Before, the client refused such a server as one that states two different `ee_frames`. Two different frames for one pose are still refused

### Simulation
- The RoboLab launcher as a command, and the `e2e.py` script of each simulator, end their env server when they get SIGTERM. Before, the server stayed alive. A program that serves an env server outside a `World` must handle SIGTERM itself, for example with `sigterm_calls(sys.exit)` of `positronic_model_server.termination` around its main function

### Runtime
- A `pimm.World` unlinks the shared-memory buffer of each of its pipes when it exits. Before, each buffer that a background process made stayed in `/dev/shm`, also after a normal close. Where a SIGKILL ends the main process, Python's resource tracker unlinks the buffers once the background processes end, and the manager process of the pipes ends too. The files of an earlier version stay until a reboot or a manual delete; their names start with `psm_`

## [0.4.20] - 2026-12-21

Client 0.47.71 adds the `yam_d405` rig shape: a bimanual YAM with Intel RealSense D405 cameras. A `yam_d405` plan runs each `yam` task. The meta of each camera names the model of the camera. A YAM arm parks and powers off when the rotor of a motor reads 85 C. The release also carries the `image.<camera>.<output>` keys of the outputs of a camera, the outputs of one camera grab in one message, and the meta of each camera for a policy. They also include the heat guard of a Trossen arm, the pace and the idle park of a Trossen rig in its config, and the `remote` session parameter of the teleop service. The depth of a DROID exterior camera moves from `depth.<camera>` to `image.<camera>.depth`. An episode recorded with `depth.<camera>` plays in `replay_episode` with no depth.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.71 |
| `positronic-evals` | 0.2.30 |
| `positronic-eval-vocabulary` | 0.7.8 |
| `positronic-model-server` | 0.3.23 |
| `positronic-wire` | 0.12.13 |

### Teleop
- The session parameter `remote` says that the teleoperator is away from the computer of the teleop service. A remote session shows no dialog and plays no sound on that computer, in the wait for Ready and in the heads-up of a warm-up. A service of an earlier release refuses the parameter.

### Platform client
- `yam_d405` is a bimanual YAM with Intel RealSense D405 cameras, with the stored number 8. `RigShape.arms` names the shape whose arms a rig has: `yam` for `yam_d405`. A plan runs a task whose `embodiments` lists the `arms` of its `rig_shape`, so a `yam_d405` plan runs each `yam` task and takes each `yam` start pose ([Eval plans](../client/README.md#eval-plans)). `positronic-platform-client` goes to 0.47.71

### Datasets
- The meta of each camera in the `cameras` static of an episode holds `model`, the model of the camera. The camera config names it, and a ZED model has the lower-case name of its model in the ZED SDK. Each RealSense D405 config names `realsense_d405`. The ZED cameras of the YAM stations name `zed_x` on top and `zed_xone_gs` on each wrist, and the DROID wrist camera names `zed_m`. A DROID sideview config names no model, so its `model` is null. `LinuxVideo`, `SLCamera` and `ZedUvcCamera` take `model` ([cameras](../positronic/drivers/camera/README.md#model))

### Inference
- The key of an output of a camera is the key of the camera and the name of the output: `image.<camera>.<output>`, for example `image.exterior.depth` and `image.exterior.right`. The primary output keeps the key of the camera. `keys.camera_output` makes such a key and refuses an empty name, a name with a dot and the output name `frames`. `keys.is_camera` tells a camera key from an output key, and the harness, `replay_episode` and the web console pick the cameras with it ([Signals of a camera](../positronic/CAMERA_OUTPUTS.md)). The harness refuses an observation under `image.` that is not a camera or an output of a camera that the embodiment observes. It fails the first step when two observations give one key
- `RemotePolicy` sends an output of a camera only to a server whose needs name the key of that output, in its metadata or in its declared client stack ([needs](../positronic/offboard/README.md#observation-requirements)). The key of a camera does not ask for its outputs. Every other server gets the observation without the output, so a depth image and a right stereo view travel only on ask
- `RemotePolicy` sends a server only the cameras that its needs name, where those needs name a camera. A server whose needs name no camera gets every camera, also when its needs name an output of a camera. `image_observation`, `DreamStream` and the observation codecs of ABC, Dream, DreamZero, Galaxea, LIBERO and MolmoAct2 state the cameras that they read as needs, with the new `observations_entry`. So a `PolicyServer` of this release gets only the images that its codec reads. A test checks that each codec preset states each camera that its encoding reads. Codecs composed with `|` or `&` join their needs, as a `Sequential` does ([needs](../positronic/offboard/README.md#observation-requirements))
- A camera can send the outputs of one grab in one message, a `CameraFrame` of `positronic.drivers.camera`: the primary output in `array`, and each other output under its name in `outputs`. `Serializers.camera_images` gives the primary output under the key of the camera, and each other output under its own key (`keys.output_suffix`). So a policy and the record get the outputs of one grab, with one time. The names, the shapes and the dtypes of the outputs stay the same for the life of a channel, and `CameraFrame.lazy_init_outputs` refuses a grab with another layout ([Signals of a camera](../positronic/CAMERA_OUTPUTS.md))
- A policy gets the meta of each camera from the episode statics under `camera_meta.<camera>` (`keys.camera_meta_of`). It is not a recorded signal. The meta of a camera travels on ask, as an output of a camera does (`keys.travels_on_ask`), so a remote server gets it only where its needs name its key. The meta of a ZED camera holds the stereo `baseline` in metres beside its camera matrix. `python -m positronic.offboard.replay_episode` gives the policy the meta of each camera of the statics of the episode under the same keys

### Hardware
- A YAM arm parks and powers off when the rotor of a motor reads 85 C. Before, the level was 90 C. The park can heat a rotor by 11 C, and from 90 C a rotor went past its cutoff: the motor stopped, and the arm fell. The MOS stop level (110 C) and the resume level (60 C) do not change. A rig sets the rotor stop level in its config with `heat_limits.rotor_stop_c`, and `positronic.cfg.hardware.roboarm.yam_heat_limits` sets the other levels. The arm meta of a YAM arm holds `heat_limits`, the levels that the arm runs with, so the `heat_limits` static of each episode records them for the joint signal of each arm
- A Trossen arm parks at rest and closes its session, which leaves it idle to cool, when the rotor or the driver of a motor reads 80 C, and puts an `overheat` fault on its state. It runs the shared heat guard of the YAM driver, `positronic.drivers.roboarm.heat.open_between_holds`. A ready or a recover call takes it home again 60 s after the stop, once each motor reads below 60 C. An arm that opens at 60 C or more cools at rest first. Trossen does not publish the limit at which its controller sets an arm idle, so these levels need a check on the arm. `positronic.cfg.hardware.roboarm.trossen_heat_limits` sets them, and `cfg.embodiment.trossen` takes it as `heat_limits`. The `power_off` input of `trossen.driver.Robot` parks the arm and closes its session with no fault, and the `recover` call answers as a ready call
- `cfg.embodiment.trossen` takes `park_after_idle_s` (60 s by default) and `pace`, the speed limits of each arm: `positronic.cfg.hardware.roboarm.trossen_pace`, a `trossen.pace.PaceLimits`. `pace` sets the share of a joint's velocity limit that a streamed setpoint may ask for, the speed of a planned move, and the brake of the fingers short of open, for example `--pace.move_speed=0.3`. A slower move speed waits longer before a move gives up. The Trossen heat limits and pace configs are the dataclasses themselves, so the `rig.config` static of each episode records each level and each limit, also with no override
- A three-camera DROID rig observes the depth of its two exterior cameras where `FRANKA_ZED_DEPTH_MODE` names a depth mode of the ZED SDK, such as `ultra`. Each exterior camera then sends depth in uint16 millimetres at 416x234, on every second frame, in 2 mm steps, under `image.exterior.depth` and `image.exterior_2.depth` (`keys.camera_output(camera, keys.DEPTH)`). With the setting unset, no camera computes depth, as before. A recorded episode that holds depth under `depth.<camera>` plays in `replay_episode` with no depth. The plain USB video driver refuses a depth mode.

## [0.4.19] - 2026-12-20

Client 0.47.70 reads the success of each run, and its change against the plan that its report compares with, in `submissions.list` and `submissions.get`. `positronic eval list` and `positronic eval status` print them. `positronic eval run --policy-image` needs `--org` and `--eval`, and the `competition-enter` command is removed. The release also carries the shared heat guard, stop rule and park of the YAM and Trossen arms, the joint range brake and the fault counts of a Franka arm, and the MolmoSpaces evals on episode sets (`positronic-evals` 0.2.30). On aarch64, `positronic[hardware]` installs `pyzed` 5.6, so a Jetson host needs ZED SDK 5.6 before it syncs this release.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.70 |
| `positronic-evals` | 0.2.30 |
| `positronic-eval-vocabulary` | 0.7.8 |
| `positronic-model-server` | 0.3.23 |
| `positronic-wire` | 0.12.13 |

### Teleop
- Use `--handoffs` and `--model_sec` on the [scripted headset](../positronic/teleop/README.md) to test repeated takeovers and handbacks in a single-arm DAgger trial without a Quest.
- The WebXR banner prints the pairing key only to a terminal. When the output is a pipe or a log, the URL ends in `#key=<key>`, and the banner names the key file or `pairing_key`.
- `--response_sec` of the scripted headset is the longest time that the page takes to show a press, 1 s by default. It replaces `--stale_limit`. Raise it on a loaded machine.
- While controller messages of the headset come, the WebXR service logs at INFO each 5 s how they came: the count on the data channel and on `/ws`, the count that it applied, the gap between the applied messages on the service clock, and their interval on the page clock. It also logs when the controller channel of each video connection opens and closes.

### Platform client
- `positronic eval run --policy-image` needs `--org` and `--eval`: a run of a policy image is a private run of an organization. Without either, the command stops before it sends a request. Until now, with no `--org` it filed a `nebius_competition` run, and with no `--eval` it ran the eval that the competition leaderboards rank. The platform refuses a `nebius_competition` run
- `trossen` is a bimanual Trossen WidowX AI. `RigShape.is_real_robot` tells a real robot from a simulator. A private plan with `dagger: true` takes every real robot, `trossen` too, and refuses a simulator ([Eval plans](../client/README.md#eval-plans)). `positronic-platform-client` goes to 0.47.67
- The example `walkthrough.py` files a private run. It needs `--eval`, `--policy-image` and `--org`, and it prints no leaderboard. With no `--eval` it no longer lists the leaderboards. The example `nebius_competition/submit_sample.py` is removed: the platform refuses the `nebius_competition` run that it filed. `standings.py` still prints the final leaderboards
- The `competition-enter` command is removed with `positronic/cli/examples/nebius_competition/enter.py`. The Physical AI Competition has ended, and the platform refuses an entry and an acceptance of the competition terms
- Each row of `submissions.list` carries `kind`, `success`, `change`, `reason`, `report`, `replay` and `report_versions`, and each view of `submissions.get` carries its row in `summary` ([Check a request](../client/README.md#check-a-request)). `positronic eval list` and `positronic eval status` print the success and the change. Each field is absent in an answer from a platform that does not send it. `positronic-platform-client` goes to 0.47.70

### Datasets
- The `mounts` static of an episode holds the full pose of each arm base: `[tx, ty, tz, qw, qx, qy, qz]`. `positronic.eval.mount_pose` reads a mount, and reads a mount of three values as a position with no rotation. The dataset viewer turns each robot model by the rotation of its base. A viewer of an earlier release draws the robot model of an episode with a seven-value mount at the origin.
- The dataset viewer draws each chunk that the policy played, `policy.log.plan.chunk.*`, as points over the plot of its command, at the time that each step was due on the world clocks.
- `positronic.cfg.video_encoder.nvenc_h264` writes at the quality of libx264 at its defaults: cq 31.5 with no adaptive quantization. On live 720p camera streams its files are about 1.14 to 1.24 times the libx264 size. This size is a projection from recorded streams, not a measurement. The earlier setting wrote files of about the libx264 size, with a PSNR up to 3.5 dB lower.
- `nvenc_h264` takes `cq`, so a caller sets the quality with no change to the code: for example `--dataset_factory.video_encoder.cq=30` with `@positronic.cfg.dataset_writer.nvenc`. A lower cq writes larger files at a higher quality. The writer metadata of each episode names the cq.
- `positronic.cfg.dataset_writer.qsv` writes each video stream with the Quick Sync H.264 encoder of an Intel GPU (`positronic.cfg.video_encoder.qsv_h264`, intelligent constant quality 27). On 720p camera streams its files are about the size of the libx264 `veryfast` files, at a higher PSNR and SSIM. Quick Sync needs a media driver that knows the GPU, the oneVPL GPU runtime (`libmfx-gen1.2`) and access to the render node of the GPU. Where the encoder cannot open a session, the writer logs an error and writes with `libx264_veryfast`. The writer metadata of the episode names the encoder that writes. The `video_encoder` text of the writer metadata now names `pix_fmt` too.

### Evals
- A MolmoSpaces server runs the episodes of each hook file in an env server process of its own, and the episodes without a hook in one more. A hook file can change the state of its process: the import path, the cached modules and what it registers. So two versions of one hook can now run on one server, and an episode without a hook never runs after an episode with one. `serve_molmo_spaces` and `python -m positronic.simulator.molmo_spaces.launcher` run a router (`hook_router.HookRouter`) on the address that the eval dials. The router starts the env server of a hook file at the first request that names it, and keeps it until the router stops. A request that names a hook file outside the hook root gets an error and starts no process

### Inference
- `RoboarenaPolicy` closes the gripper above a grip of 0.5 and opens it at or below, as the reference DROID clients of DreamZero, Cosmos3 and FLUX 3 Action do. Until now it played the grip that the server answered, so the gripper closed in part at a middle value. `binarize_grip=False` plays the grip as the server answers it. The DROID pipelines of the DreamZero and FLUX 3 Action servers declare the same step in their client stacks
- `BinarizeGripInference` takes `close_only`. With it, a grip above the threshold closes the gripper fully, and a grip at or below the threshold stays as it is. `close_only` publishes version 2 of `binarize_grip_inference`. Without it the codec publishes version 1, as before. The Galaxea DROID codec closes the gripper fully above a grip of 0.8 and plays a partial grip at or below it, as Galaxea's DROID client does. Until now it played each grip as the model answered it
- `RemotePolicy` sends an observation whose key starts with a prefix of `keys.ON_ASK_PREFIXES` only to a server whose needs name that key, in its metadata or in its declared client stack ([needs](../positronic/offboard/README.md#observation-requirements)). Every other server gets the observation without it. The list holds `keys.DEPTH_PREFIX`, so a depth image travels only on ask
- `RemotePolicy` sends a server only the images that its needs name, where those needs name an image. A server whose needs name no image gets every image. `image_observation`, `DreamStream` and the observation codecs of ABC, Dream, DreamZero, Galaxea, LIBERO and MolmoAct2 state the cameras that they read as needs, with the new `observations_entry`. So a `PolicyServer` of this release gets only the images that its codec reads. A test checks that each codec preset states each camera that its encoding reads. Codecs composed with `|` or `&` join their needs, as a `Sequential` does ([needs](../positronic/offboard/README.md#observation-requirements))

### Hardware
- The state of a Franka arm carries the report of its joint range brake (`State.joint_brake`, a `JointBrakeReport`): per joint, the control ticks in which the brake slowed the reference, the targets that it clamped, and the distance to the nearer limit of the joint range. `Serializers.robot_state` writes them as `robot_state.joint_brake.braked_ticks`, `.joint_brake.clamps` and `.joint_brake.margin`, so each episode and each observation shows when the brake acted, on which joint, for how long and how near the limit. Every other arm has no report and records no such signal
- The state of a Franka arm counts its faults (`State.fault_counts`): per `FrankaFault`, how many readings raised that fault since the connection to the arm. `FrankaFault` names the reflexes and the libfranka error flags of joint limits, self-collision, power, torque range and communication, and a reflex with no flag. A fault that names no such flag counts as `INVALID`. `Serializers.robot_state` writes the counts as `robot_state.fault_counts`, so an episode shows which fault stopped the arm and when, beside `robot_state.status` 3. Every other arm records no such signal
- A Trossen gripper opens to 1 mm short of the upper limit of its joint, and grip is normalized against that travel. The finger setpoint brakes toward that limit with the range brake of the shared rate limiter, so an open lands at about 0.03 m/s. Before, an open sent the fingers to the upper limit at 0.2 m/s. The fingers then read past that limit by more than the position tolerance of the controller, and the controller set the arm idle. The driver now warns about a joint reading at connect only outside the range where the controller faults: the joint range padded by the position tolerance. A closed gripper that reads a shade below zero gets no warning. At connect, the finger setpoint starts where the fingers read, and the brake paces it to where an open lands
- A step of the YAM servo covers one control tick (10 ms) at most, as a streamed step does. A tick later than 40 ms is a stall, and the step after it starts from rest. Until now a servo step caught up a late tick of up to 40 ms. A tick sends its joints at the end of its work, so after a slow tick that step went out just after the last send, and a joint passed its speed and acceleration limit. `ServoModel` of `positronic.drivers.roboarm.servo` takes `max_step_s` and `stall_after_s` in place of `max_catch_up_s`, and `ServoOutput.stalled` says whether a step follows a stall ([YAM: the stream and the obstacles](../positronic/drivers/roboarm/yam/README.md))
- The heat guard of an arm driver is shared: `positronic.drivers.roboarm.heat.HeatLimits` holds the stop levels and the resume level, and each embodiment names its motors and its levels in a subclass. `positronic.cfg.hardware.roboarm.yam_heat_limits` sets the levels of a YAM arm, and `cfg.embodiment.yam_bimanual` and `cfg.hardware.roboarm.yam` take it as `heat_limits`, for example `--heat_limits.rotor_stop_c=85`. The YAM levels are as before: rotor 90 C, MOS 110 C, resume 60 C
- The stop rule of an arm driver is shared: `positronic.drivers.roboarm.heat.StopRule` checks each step of a move for a motor at a stop level and for `power_off`, and builds the overheat fault in the words of the embodiment. The YAM driver runs on it. `power_off` now stops a free YAM arm on its travel to the start pose, and the arm parks. Before, the arm went on to the start pose and parked only after it arrived. The text of each YAM fault and log line stays the same
- A Trossen arm records the temperature of each motor, as a YAM arm does. The recording gives the rotor temperature of each motor in `<state>.motor_temp.rotor`, and the temperature of its driver, the MOSFET stage, in `<state>.motor_temp.mos`: six joint motors, then the gripper motor. Before, a Trossen state gave no temperatures
- A Trossen arm parks at rest after 60 s with no arm or gripper command, as a YAM arm does. `park_after_idle_s` of `trossen.driver.Robot` sets the time, and None turns the idle park off. The `idle_park_on` input turns it off and on, and `cfg.embodiment.trossen` turns it off during an episode. The arm stays in position mode at rest, and parks once until the next command. After a park, a `ready` call takes the arm home again. An arm at rest stays up when the controller sets it idle, so a run that ends with no park leaves it safe
- A Trossen arm parks at rest before it goes idle when the run stops on SIGINT or SIGTERM, and when the driver fails. The World waits for the park, as it does for a YAM arm (`ShutdownPolicy.WAIT_FOR_COMPLETION`). The process of the driver ignores SIGINT and SIGTERM and stops on the stop of the World. Before, a Ctrl-C, a SIGTERM to the process group or an error in the driver set the arm idle where it stood, and an idle arm away from rest falls. SIGKILL of the driver process and a lost link still leave the arm idle where it stands
- A fault of the chain of a YAM arm, or `power_off`, turns its workspace box on again. After a `set_bounds` call with no box, the open after the fault or the power-off guards the arm with the last box that the driver took, at the start or from a `set_bounds` call. Before, the open moved the arm to its start pose with no box, because the driver refuses each `set_bounds` call while the chain is closed. With the chain open, a call with no box keeps the box off, as before
- A three-camera DROID rig observes the depth of its two exterior cameras where `FRANKA_ZED_DEPTH_MODE` names a depth mode of the ZED SDK, such as `ultra`. Each exterior camera then sends depth in uint16 millimetres at 416x234, on every second frame, in 2 mm steps, under `depth.exterior` and `depth.exterior_2` (`keys.depth_of`). With the setting unset, no camera computes depth, as before. The plain USB video driver refuses a depth mode.
- `TROSSEN_NOMINAL_JOINTS` is `[0, 0.6, 0.6, -0.6, 0, 0]`: the gripper 0.25 m ahead of the arm base and 0.17 m above it, pointing 34 deg down. Each run opens and each trial starts at this pose. At the earlier pose the gripper was 0.50 m ahead, so two arms that face each other 0.88 m apart met in the middle of the table
- `cfg.embodiment.trossen` places each arm as it stands on the Trossen station. Each `mounts` entry is a full mount, `[tx, ty, tz, qw, qx, qy, qz]`, as `positronic.eval.mount_pose` reads it. The two arm bases are 0.88 m apart and face each other across the table. The `ee_pose` of each arm and each Cartesian command are in that world frame
- `cfg.embodiment.trossen` gives each arm a `Guard` with no box and with the self-collision clip on. A `set_bounds` call with a box at rest gives the arm that box. The earlier default, no guard, answered such a call with a `ValueError`. An arm whose `guard` entry is None runs with no guard
- The Trossen driver takes `base_pose`, the pose of the arm base in the world frame, as the YAM driver does. The `ee_pose` of its state and each Cartesian command are then in the world frame. The default, None, keeps the arm base frame. A workspace box keeps its own `base_pose`
- The Trossen driver has a `setpoint` port, as the YAM driver has: the joints and the grip that the controller took last, with each state. It also has a `ready` call. The call answers once the arm is home and takes moves, and with an error while the link is down or a joint runs too fast
- An open of the chain of a YAM arm moves the arm to its start pose only where each joint is within `parked_within_rad` (0.1 rad by default) of the parking pose. An arm that lies away from it, as after a fall, holds where it lies and reads `ERROR`. After the driver let the arm go with no park, as when its chain stops, the next open holds it this way whatever its pose. A call that opens the chain over such an arm gets the reason as its error. While an arm holds, only a `ready` or a `recover` call moves it, to the start pose: the driver drops each streamed command, answers each `sync_move` call with a fault, and starts no idle park and no park for `power_off`. A lift that stops short of the start pose leaves the arm held. At shutdown, the driver releases a held arm, or an arm that a lift moves, with its torque off, and does not park it. An arm whose start or park did not arrive gets no idle park until a `ready` or a `recover` call moves it.
- `cfg.embodiment.trossen` runs two Trossen WidowX AI arms, as `yam_bimanual` runs two YAM arms, and the one-arm Trossen embodiment goes. `cfg.embodiment.bimanual` wires both embodiments. The arms face each other across the table, and four RealSense D405 cameras record `image.exterior`, `image.exterior_2`, `image.wrist_left` and `image.wrist_right`. `cfg.eval.real.trossen.bimanual` replaces `cfg.eval.real.trossen.single`, and `cfg.policy.teleop_trossen` now drives both arms as `teleop_yam` does ([Trossen](../positronic/teleop/README.md#collect-demonstrations-on-the-trossen-widowx-ai)). No station has run it yet
- The `franka`, `yam` and `trossen` extras require `shared-kinematics` 0.1.9 or newer on every platform, as it now ships macOS wheels. On macOS, the YAM obstacle check and the arm models of the guards install with their extra.
- A YAM stream keeps clear of its obstacles with the `GuardedStream` of `shared-kinematics`, and the servo with its obstacle rule. A step that an obstacle cuts slides along the obstacle with each joint within its own speed cap over the time that the step counts. On a late tick of a joint target, a point moves toward an obstacle for one control tick (10 ms) at most. So near an obstacle, other joints can slide wider, and the arm comes to a box slower on late ticks. In replays of recorded streams, the arm stays as far from the table as before, or farther. A YAM arm with no obstacles moves as before ([YAM: the stream and the obstacles](../positronic/drivers/roboarm/yam/README.md))
- A YAM arm takes the speed, acceleration and jerk limit of each joint as `motion`, a `Motion` of `positronic.drivers.roboarm.motion`. The `yam_motion` config holds its defaults: π rad/s and 1000 rad/s³ on each joint, and no acceleration limit. A limit set per joint holds on each streamed target: a joint target, a followed pose, a posture turn and the servo. `yam_motion` `accel` and `jerk` take the place of `StreamTuning.max_joint_accel_rad_s2` and `StreamTuning.max_joint_jerk_rad_s3` ([YAM: the joint motion limits, the stream and the obstacles](../positronic/drivers/roboarm/yam/README.md))
- Each arm driver and the MuJoCo sim refuse a joint delta that does not name every joint, and a joint target or a pose that is not finite. Before, a YAM or a Franka arm moved every joint by a delta of one number, the Kinova driver took a joint target that was not finite, and the SO101 driver put a joint target that was not finite, or the IK answer for a pose that was not finite, on its bus
- A YAM arm steps each streamed target under one law: each step keeps the speed and the acceleration limit of each joint over the time since the last step, one control tick (10 ms) at most. By default a YAM arm has no acceleration limit. Until now it capped the joint acceleration at 12 rad/s² on a followed pose, a posture turn and the servo, and on a joint target after a refused or cut target or a held step. So with no limit set, a joint target moves as before, a followed pose and a posture turn change speed with the speed limit alone, and the servo with its jerk limit. Set a limit per joint with `yam_motion.override(accel=[...])`: it holds on each streamed step. With a limit, a step after a late tick counts one control tick, as a joint target did. Until now a capped step caught up a late tick of up to 40 ms ([YAM: the joint motion limits, the stream and the obstacles](../positronic/drivers/roboarm/yam/README.md))
- On aarch64, `positronic[hardware]` installs `pyzed` 5.6, for ZED SDK 5.6. The `pyzed` version must match the SDK on the host, so a Jetson host on SDK 5.4 must install SDK 5.6 before it syncs this release. The ZED driver sets `ZED_SDK_CALIB_PREFER_DOWNLOAD=1` where the environment does not set it. So for a camera with no calibration file on the host, SDK 5.6 downloads the factory calibration first, as SDK 5.4 does, and does not first read the calibration that the camera stores. A calibration file on the host stays first with each SDK. x86_64 keeps `pyzed` 5.0

## [0.4.18] - 2026-12-16

The platform can refuse a submission before it runs. Client 0.47.66 reads the reason: `not_runnable` or `not_served`. A client older than 0.47.66 cannot read the status of a submission that ends with either reason. The release also adds the `trossen` rig shape, the resume of a failed plan that states its tasks, the camera meta of YAM and Trossen rigs, and a faster image encode in the teleop client. See [#1790](https://github.com/Positronic-Robotics/positronic/pull/1790).

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.66 |
| `positronic-evals` | 0.2.29 |
| `positronic-eval-vocabulary` | 0.7.8 |
| `positronic-model-server` | 0.3.23 |
| `positronic-wire` | 0.12.13 |

### Inference
- The teleop client resizes the camera images with OpenCV bilinear interpolation, `Resample.LINEAR`, and JPEG-encodes them with OpenCV, `JpegEncoder.OPENCV`, one thread for each camera, on threads that the image codecs share. On a busy Jetson AGX Orin, three cameras of 960x600 take about 7 ms in place of 13 ms. `image_observation` resizes the cameras of one size with one `TransformImages`, on parallel threads. Each other codec keeps its pixels and its JPEG bytes. A `TransformImages` with `Resample.LINEAR` and an `EncodeImages` with `JpegEncoder.OPENCV` publish version 2, so a client that predates them refuses the stack with the versions it supports. `encode_jpeg` takes the function that writes each frame, and `positronic-model-server` goes to 0.3.23

### Hardware
- Each episode of a YAM rig, a bimanual YAM rig and a Trossen rig records the `meta` of each camera in its statics, under `cameras` and the image signal of the camera, as a DROID rig does. The meta of a `LinuxVideo` camera, such as a RealSense D405 or an Arducam, holds its device node, its width, height, frame rate and pixel format, and the V4L2 controls that each open sets

### Platform client
- `ReasonCode` has two reasons for a submission that the platform refuses before it runs. `not_runnable` (13) is a caller fault: no machine runs the submission as it is written, so change it. `not_served` (14) is a platform fault: no machine serves it now, and the same submission can run later. A client older than this version cannot read the status of a submission that ends with either reason ([Failure reasons](submit-a-policy-image.md#failure-reasons)). `positronic-platform-client` goes to 0.47.66
- `RigShape` has `trossen`, a single-arm Trossen WidowX AI, with the stored number 7. A plan that states its tasks can name `rig_shape: trossen`. A plan with `dagger: true` refuses it ([Eval plans](../client/README.md#eval-plans)). `positronic-platform-client` goes to 0.47.65
- A `private_eval` plan that states its tasks can state `resumes`: the id of a failed plan of the same org that stated its tasks, on a rig or on a simulator. It states the tasks, the endpoint names and the episode counts of the first run again, and the run takes the episodes that the failed plan did not record ([Eval plans](../client/README.md#eval-plans)). `positronic-platform-client` goes to 0.47.64

### Datasets
- The dataset viewer shows a signal of bytes, such as `policy.log.call.answer`, in its text log. Bytes that hold a msgpack value show as JSON data, with each large array as its type and shape. Other bytes show their size.

## [0.4.17] - 2026-12-15

A remote headset wearer can correct a model and return control within one private DAgger episode. The organization needs `rig_teleop` approval and a compatible platform. An operator stays at the rig. The plan does not connect the headset or enable orders. See [#1777](https://github.com/Positronic-Robotics/positronic/pull/1777).

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.63 |
| `positronic-evals` | 0.2.29 |
| `positronic-eval-vocabulary` | 0.7.8 |
| `positronic-model-server` | 0.3.22 |
| `positronic-wire` | 0.12.13 |

### Platform client
- With `dagger: true`, set `dagger_operator: remote` for a remote headset wearer on a platform that supports it. The default keeps the operator at the rig. Keep the model endpoint and leave its `teleop` field unset. See [human corrections](../client/README.md#ask-for-a-human-correction). The client version is 0.47.63.

## [0.4.16] - 2026-12-15

This release requires `positronic-platform-client` 0.47.62 and `positronic-evals` 0.2.29. A private Franka or YAM plan can request human corrections. The platform must enable attended orders for the rig type. The operator at the rig uses a paired headset to take control and return it to the model. The release also adds a USB driver for ZED cameras and a way to record values during a policy run.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.62 |
| `positronic-evals` | 0.2.29 |
| `positronic-eval-vocabulary` | 0.7.8 |
| `positronic-model-server` | 0.3.22 |
| `positronic-wire` | 0.12.13 |

### Inference
- `keepalive` and `probe` of the `websocket` and `websocket_tls` wires, and the `roboarena` probe, go through a proxy that the environment names, as `dial` does. The proxy resolves the server's name, so a client that only its proxy connects to a server reaches it on every call. Before, both calls looked the name up locally, and a name that only the proxy resolves read as `FINAL`. A tunnel that the proxy refuses reads as `SILENT`. `positronic-wire` goes to 0.12.13 and needs `websockets>=16.0`, and `positronic-model-server` goes to 0.3.22.
- The gRPC client reads a server refusal even when the connection ends during the argument send. ([#1762](https://github.com/Positronic-Robotics/positronic/pull/1762))
- The episode log records timing, reply bytes and a request digest for successful remote calls. A failed call records its start time and the error. The inference schedule records which answers it used and the commands in each chunk. ([#1731](https://github.com/Positronic-Robotics/positronic/pull/1731), [#1732](https://github.com/Positronic-Robotics/positronic/pull/1732))
- The LLM policy receives the remaining turn angle and signed twist about each hand's z axis. ([#1725](https://github.com/Positronic-Robotics/positronic/pull/1725))

WebSocket proxy support ([#1717](https://github.com/Positronic-Robotics/positronic/pull/1717)).

### Hardware
- The Trossen driver has a `set_bounds` call port, as the Franka driver has. A call gives the guard a `WorkspaceBox`, or no box for None, and answers the hash of the box that `arm_meta` carries, or None. The arm takes a change only after its setpoint rests for 0.2 s, and the setpoint of a blocking move rests from the end of the move that the controller plans. A call while the arm moves, during the travel home, or while the link is down answers with an error, and the guard keeps its box. A box that the arm at rest breaks answers with a `ValueError`. Each applied call starts a new guard report and sends the box on `arm_meta`. None turns the box off and keeps the self-collision clip. An arm with no guard in its config answers a call with a box with a `ValueError`
- `BOUNDS_AT_REST_S` and `SetpointRest` of `positronic.drivers.roboarm.guard` hold the rest time that a `set_bounds` call needs and the rest of the joints that a driver sends. `yam.Robot.BOUNDS_AT_REST_S` moves there. The YAM driver keeps its behaviour
- The Trossen driver has an `arm_meta` port. A run sends on it the workspace box of the guard, or an empty dict for no box: the hash, the pose of the arm base and each side with its name, kind, plane and allowances. The `trossen` embodiment connects the port under `robot_state.q`, so the static meta of each episode holds the box. An arm with no box records the static meta of before
- `python -m positronic.drivers.roboarm.cron.dump_model --ip <controller> --out <file>` writes the model of a CRON controller to an `.npz` file. It takes no control and moves nothing. The file holds the DH table, the gravity, the names of the vendor client and each `model_get_*` value that needs no argument. At 2,000 random joint sets it also holds the flange pose, the flange Jacobian and the collision check of the model, with its minimum distance. The tool stops when the controller has a tool set, because the controller then gives the tool pose and not the flange pose
- `DROID_WRIST_CAMERA` puts the wrist camera 0.05 m on the -x side of the FR3 link7, where the camera of a DROID wrist mount is. Before, the guard put it on the +x side, as the MolmoSpaces DROID robot model does. So a folded wrist that turns link7 +x toward the forearm brought the model camera within 5 mm of link5, and the guard held each joint move from that pose, the home move too. At that pose the camera is now 90 mm from link5. At the nominal pose it is 25 mm from the nearest arm link.
- Each episode of a Franka rig records in its statics the settings that the arm runs with, under the joint signal of the arm. The settings are `relative_dynamics_factor`, the payload `load`, the `collision_thresholds`, `max_reference_speed`, `max_gripper_point_speed`, and the `clip_self_collision` and `attachments` of the guard. The Franka driver sends them on `arm_meta` with the workspace box. An arm with no box sends them in place of an empty `arm_meta`
- `ZedUvcCamera` (`positronic.drivers.camera.zed_uvc`) runs a ZED stereo camera in plain USB video mode, with no ZED SDK and no GPU. It finds the camera by its serial, and sends the left image, rectified on the CPU from the factory calibration file `SN<serial>.conf` in `/usr/local/zed/settings`. Each open sets the image settings and the gamma curve that the ZED SDK sets, with the sharpening of the camera off. The driver sharpens the RGB image on the CPU with the kernel of the ZED SDK, so its images are as sharp as those of the SDK. `sharpening=0` turns it off. Each image carries the start of its exposure. `Rectification` and `YuvToRgb` (`positronic.drivers.camera.zed_calibration`) set how the driver reads the calibration and converts the colour. A `CameraMatrix` in `Rectification` sets the camera of the rectified image, for example the one that the ZED SDK reports
- `FRANKA_ZED_DRIVER=uvc` in a Franka rig's environment runs its ZED cameras with `ZedUvcCamera` in place of the ZED SDK, for a host with no NVIDIA GPU. Every DROID camera set keeps its keys, its serial settings and its stream: the left view, hd720, 30 fps. Unset keeps the ZED SDK
- With `FRANKA_ZED_DRIVER=uvc`, the settings `FRANKA_WRIST_ZED_CAMERA_MATRIX`, `FRANKA_LEFT_ZED_CAMERA_MATRIX` and `FRANKA_RIGHT_ZED_CAMERA_MATRIX` in a Franka rig's environment set the camera matrix of the image of each camera. The value is `resolution,fx,fy,cx,cy` in pixels, for example `hd720,700,700,640,360`. So a rig can give a ZED Mini the camera that the ZED SDK reports, which the default rectification does not give. Unset keeps the default rectification. The camera build stops, and the error names the setting, for a value that is not a camera matrix, for a matrix of another resolution than the stream, and for a set value with the ZED SDK
- `python -m positronic.drivers.camera.zed_uvc_fit` fits the CPU rectification of a ZED to images that the ZED SDK made of the same view. It matches SIFT features between raw side-by-side frames and the SDK images, and reports the residual in pixels for each distortion model and each reading of the stereo extrinsics, with and without a turn of the camera and a free output camera. It also compares the colour of the warped raw image with the SDK image
- Each episode of a DROID rig records the `meta` of each camera in its statics, under `cameras` and the image signal of the camera. The meta of a `ZedUvcCamera` holds the serial, the stream, the image settings and the gamma preset, the factory calibration, the rectification, the camera matrix of the image, the colour conversion and the host sharpening. The meta of an `SLCamera` holds the settings that it opens the camera with. Each meta names its driver, `uvc` or `sdk`
- `V4l2Camera` provides the capture loop for `LinuxVideo` and `ZedUvcCamera`. The ZED driver uses full-range BT.601 color conversion by default. ([#1719](https://github.com/Positronic-Robotics/positronic/pull/1719), [#1737](https://github.com/Positronic-Robotics/positronic/pull/1737))
- A ZED driver can find its video device when the USB video and HID devices use different host controllers. The calibration tool uses the same full-range BT.601 conversion as the driver. ([#1736](https://github.com/Positronic-Robotics/positronic/pull/1736), [#1745](https://github.com/Positronic-Robotics/positronic/pull/1745))
- The `franka` extra requires `positronic-franka` 0.12.13 or later. The driver reports an error after 100 ms without a robot state. The torque loop limits sudden changes in spring torque. ([#1765](https://github.com/Positronic-Robotics/positronic/pull/1765), [#1771](https://github.com/Positronic-Robotics/positronic/pull/1771))
- A shared servo computes joint targets for a stream of tool poses. After the input timeout, the arm comes to rest at the joint positions computed so far. ([#1710](https://github.com/Positronic-Robotics/positronic/pull/1710))

Wrist camera mount ([#1693](https://github.com/Positronic-Robotics/positronic/pull/1693)). USB camera driver ([#1720](https://github.com/Positronic-Robotics/positronic/pull/1720), [#1721](https://github.com/Positronic-Robotics/positronic/pull/1721)). Rectification and calibration ([#1735](https://github.com/Positronic-Robotics/positronic/pull/1735), [#1739](https://github.com/Positronic-Robotics/positronic/pull/1739), [#1722](https://github.com/Positronic-Robotics/positronic/pull/1722)). Sharpening ([#1738](https://github.com/Positronic-Robotics/positronic/pull/1738)).
Camera and arm settings ([#1741](https://github.com/Positronic-Robotics/positronic/pull/1741), [#1742](https://github.com/Positronic-Robotics/positronic/pull/1742), [#1747](https://github.com/Positronic-Robotics/positronic/pull/1747)). CRON controller model ([#1746](https://github.com/Positronic-Robotics/positronic/pull/1746)). YAM joint rest time ([#1757](https://github.com/Positronic-Robotics/positronic/pull/1757)). Trossen workspace updates ([#1749](https://github.com/Positronic-Robotics/positronic/pull/1749)).

### Platform client
- A `remote` endpoint of a plan can state `teleop`: the server at its address is a teleop server, and a person drives the arm through it in place of a policy. The value tells who wears the headset: `rig_operator` is the operator at the rig, with the rig's headset, and `remote` is a person away from the rig, with a headset of their own. The platform decides which organizations may run a teleop endpoint. With no value, the dump of the plan leaves the field out. A `served` endpoint, an `image` endpoint and a label on a task refuse it ([Eval plans](../client/README.md#eval-plans)). `positronic-platform-client` goes to 0.47.62
- Private YAM plans can request human corrections with `dagger: true` on an equipped platform. The client version is 0.47.59.
- Private Franka plans can request human corrections with `dagger: true` on a platform that supports them. The client version is 0.47.57.
- A plan or a task can name `clutter_objects`: objects of the object kit, by their kit names, that go on the table of each run beside the task's own objects. The `clutter` draw adds its count on top of them, in the room that the named objects leave under the caps. A list names at least one object, and each object one time. `positronic-platform-client` goes to 0.47.56
- An endpoint of a `private_eval` plan that names an eval can state `retries_per_episode`, from 0 to 10: the new tries of an episode that failed on the policy side. With no value, the platform tries such an episode 3 more times. A `nebius_competition` plan, a plan that states its tasks and a label on a task refuse it ([Eval plans](../client/README.md#eval-plans)). `positronic-platform-client` goes to 0.47.58
- A `private_eval` plan that names an eval can state `resumes`: the id of a failed run of the same eval. The run takes the trials that the failed run did not score. A `nebius_competition` plan, a plan that states its tasks and a plan with a `sample` refuse it. `submissions.get` shows `resumes` on the view and `combined_scores` on its eval: the score over the resumed runs and this run, as one run of the whole eval ([Eval plans](../client/README.md#eval-plans)). `positronic-platform-client` goes to 0.47.61

For [human corrections](../client/README.md#ask-for-a-human-correction), use a private plan with explicit tasks. Keep the model endpoint and leave `teleop` unset. The rig supplies the headset. Each episode counts once, even with several corrections. Replace the placeholder model address in the [Franka example](../positronic/cli/examples/dagger_plan.yaml).

For full-episode teleoperation, set `teleop: remote` or `teleop: rig_operator` on a remote endpoint. Client 0.47.62 replaces the `teleop: true` flag introduced in 0.47.60. The platform must support the selected mode. A DAgger plan cannot use a teleop endpoint.

Remote teleoperation ([#1769](https://github.com/Positronic-Robotics/positronic/pull/1769), [#1773](https://github.com/Positronic-Robotics/positronic/pull/1773)). Human corrections ([#1752](https://github.com/Positronic-Robotics/positronic/pull/1752), [#1766](https://github.com/Positronic-Robotics/positronic/pull/1766)). Object selection ([#1743](https://github.com/Positronic-Robotics/positronic/pull/1743)). Retries ([#1726](https://github.com/Positronic-Robotics/positronic/pull/1726)). Resuming an eval ([#1758](https://github.com/Positronic-Robotics/positronic/pull/1758)).

### Teleoperation
- On a [headset takeover](../positronic/teleop/README.md), press A to take control. Press A again to return control to the model. Loss of tracking on a required controller ends the attempt. ([#1753](https://github.com/Positronic-Robotics/positronic/pull/1753))
- At a change of control, `SwitchHold` checks the new targets against the limits for each arm. It withholds commands until the targets pass the checks. The grip follows the trigger when the trigger comes within the configured tolerance or passes the held grip value. ([#1614](https://github.com/Positronic-Robotics/positronic/pull/1614), [#1637](https://github.com/Positronic-Robotics/positronic/pull/1637), [#1751](https://github.com/Positronic-Robotics/positronic/pull/1751))
- `positronic teleop` buzzes the Quest controller of an arm under control when a contact of the arm starts. `--contact_force=<newtons>` turns on the force rule, and `--contact_lag=<metres>` turns on the lag rule. By the force rule, a contact starts when the force on the gripper changes by more than `contact_force` within `--contact_window_sec` (0.3 s by default), and the change is still at least `contact_force` `--contact_hold_sec` later (0.1 s by default) and does not fall below half of `contact_force` in the time between. So a slow drift and a short spike of the force estimate give no buzz. A release gives no buzz. By the lag rule, a contact starts when the target stays `contact_lag` or more below the arm for `--contact_lag_hold_sec` (0.3 s by default), within an angle of straight down set by `--contact_lag_down` (a cosine, 0.9 by default), while the arm moves toward the target slower than `--contact_approach` (0.025 m/s by default). So a press on a surface buzzes, though it makes almost no change of the force. An arm buzzes again only `--contact_gap_sec` after its last buzz (1.5 s by default), and not for `--contact_after_error_sec` after an arm error (1.5 s by default): an ERROR status, or, with the force rule on, a wrench that reads the same for `--contact_frozen_sec` (0.1 s by default). With a rule on, each session asks for the status of each arm, and with the force rule on, also for its wrench. So the force rule needs a driver that estimates the wrench, such as the Franka driver. The lag rule works on every arm, such as the YAM

For [contact feedback](../positronic/teleop/README.md#contact-buzz), Franka supports both force and lag. On YAM, use only `--contact_lag`. ([#1521](https://github.com/Positronic-Robotics/positronic/pull/1521))

### Datasets
- `positronic.cfg.dataset_writer.libx264_veryfast` writes each video stream with libx264 at the `veryfast` preset on one thread (`positronic.cfg.video_encoder.libx264_veryfast`), for a host with no hardware encoder. On 720p camera streams it takes about a third of the CPU time of the libx264 defaults
- [`DaggerDataset`](../positronic/dagger/README.md) selects operator corrections in a recording. Verify the outcome and recording ID before export. The reader checks the licenses of the sources that drove the robot against the licenses you accept. ([#1754](https://github.com/Positronic-Robotics/positronic/pull/1754), [#1767](https://github.com/Positronic-Robotics/positronic/pull/1767))

CPU video encoding ([#1723](https://github.com/Positronic-Robotics/positronic/pull/1723)).

### Evals
- The MolmoSpaces evals use a recorder that accepts alternating float32 and float64 values in one series. ([#1655](https://github.com/Positronic-Robotics/positronic/pull/1655))

### Runtime
- A policy can call `Runtime.record(name, value)` to add values to a named series in the episode. The recording counts dropped and rejected values. ([#1730](https://github.com/Positronic-Robotics/positronic/pull/1730))
- The workspace locks `anyio` at 4.14.2 for international host name checks with IDNA 2008. ([#1768](https://github.com/Positronic-Robotics/positronic/pull/1768))
- The episode log copies arrays in native byte order so a recording can store values from a different byte order. ([#1764](https://github.com/Positronic-Robotics/positronic/pull/1764))

### Development
- The core test report identifies slow and stalled tests. Contact feedback tests use a clock that advances one frame at a time. ([#1496](https://github.com/Positronic-Robotics/positronic/pull/1496), [#1763](https://github.com/Positronic-Robotics/positronic/pull/1763), [#1775](https://github.com/Positronic-Robotics/positronic/pull/1775))
- The Docker image digest check retries when Docker Hub returns 429 or a server error. ([#1671](https://github.com/Positronic-Robotics/positronic/pull/1671))

## [0.4.15] - 2026-12-14

This release publishes `positronic-model-server` 0.3.20, and `positronic` requires that version. `RemotePolicy` runs a client stack that holds `EncodeVideo` or `ChangesOnly` one call at a time, whatever `max_in_flight` the server declares. A YAM arm follows a streamed Cartesian target, also one out of reach, under a joint acceleration cap, and keeps clear of the fixed obstacles of its station. The YAM driver has a `set_bounds` call port and a `power_off` input, and the YAM gripper closes at full speed and holds with a steady force. The Franka driver loop runs at 1 kHz, and the `franka` extra requires `positronic-franka` 0.12.10. A ZED camera that opens dark and noisy holds a camera error. Spirit v1.8 Franka DROID has a serving image. The headset video panel stays in its place in the room. A RoboLab check script exits with status 1 when a check raises.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.54 |
| `positronic-evals` | 0.2.28 |
| `positronic-eval-vocabulary` | 0.7.8 |
| `positronic-model-server` | 0.3.20 |
| `positronic-wire` | 0.12.12 |

### Inference
- `RemotePolicy` runs a client stack that holds `EncodeVideo` or `ChangesOnly` one call at a time, whatever `max_in_flight` the server declares. Each encode of these codecs depends on the encode before it. Before, a server that declared more than one call let the client run several encodes at once on one codec state: an H.264 encoder could hang, and the requests could reach the server out of encode order. A codec states this need with `_encode_depends_on_previous`, and `|`, `&` and `Sequential` pass it on. `positronic-model-server` goes to 0.3.20 ([#1696](https://github.com/Positronic-Robotics/positronic/pull/1696))

### Evals
- `positronic.simulator.env_server.arm_fault` holds the arm fault check, so each env server can end an episode when an arm state is not finite or is out of its range. `FRAME_FAULT`, `FAULT_NONFINITE_ARM` and `FAULT_ARM_OUT_OF_RANGE` move from `robolab/keys.py` to `env_server/protocol.py`. Their values do not change ([#1651](https://github.com/Positronic-Robotics/positronic/pull/1651))
- The RoboLab YAM plate is 3 mm thick, 270 mm deep and 760 mm wide, as on the yambox rig. The arm mounts of `yam_bimanual_yambox` go down from z 0.3125 to 0.2935, and the sim root is on the table top. An episode recorded on the earlier plate has the table about 20 mm lower against the arms, so its replay needs a new layout ([#1688](https://github.com/Positronic-Robotics/positronic/pull/1688))
- A RoboLab check script (`droid_validate.py`, `yam_validate.py`) exits with status 1 when a check or the env build raises. Before, the Isaac app turned the exception into status 0. `validate.run(main)` runs the `main` of a check script, also of a robot from another package ([#1319](https://github.com/Positronic-Robotics/positronic/pull/1319))

### Hardware
- The YAM driver has a `set_bounds` call port. A call gives the guard an `sk.Box` in the world frame, or no box for None, and answers the hash of the box that `arm_meta` carries, or None. The arm takes a change only after the joints sent rest for 0.2 s, and not in an idle park. A call while the arm moves answers with an error, and the guard keeps its box. Each applied call starts a new guard report and sends the box on `arm_meta`. A later open of the chain keeps that box. None turns the guard off, but an arm that shares its space with another arm keeps its self pairs and its arm-to-arm guard ([#1718](https://github.com/Positronic-Robotics/positronic/pull/1718))
- A YAM arm follows a streamed Cartesian target with damped least squares from the joints sent, and moves as near as it can to a target out of reach. Before, a streamed target out of reach did not move the arm. When the arm misses the target by more than 10 mm or 5° for `turn_after_s`, it searches the other postures over several ticks and turns to a posture that costs less. The cost is the miss plus `travel_cost_m_per_rad` for each radian of the joint that travels farthest. A turn takes the result of each search that ends, also while the target moves. A turn, and a followed target out of reach, hold `turn_after_s` after the last command ([#1420](https://github.com/Positronic-Robotics/positronic/pull/1420), [#1706](https://github.com/Positronic-Robotics/positronic/pull/1706), [#1707](https://github.com/Positronic-Robotics/positronic/pull/1707))
- `StreamTuning` of `positronic.drivers.roboarm.yam.stream` holds the settings of a streamed YAM target, and the `yam_stream` config holds its defaults: the joint acceleration cap `max_joint_accel_rad_s2` (12), the turn speed `turn_speed_rad_s` (1.5), `turn_after_s` (0.3), `travel_cost_m_per_rad` (0.02) and the work of a tick. Under the cap, each joint slows in time to stop at its target and at its joint limit, and a capped stream brakes to rest before a blocking move. A ramped step catches up a late control tick of up to 40 ms and keeps its speed. Before, a tick longer than 20 ms started the ramp again from rest ([YAM: the stream and the obstacles](../positronic/drivers/roboarm/yam/README.md)) ([#1421](https://github.com/Positronic-Robotics/positronic/pull/1421), [#1698](https://github.com/Positronic-Robotics/positronic/pull/1698))
- `Obstacles` of `positronic.drivers.roboarm.obstacles` holds fixed boxes in the world frame of the embodiment, and the YAM driver keeps each command clear of them: streamed Cartesian and joint targets, the park, the start move and blocking moves. A point of the arm moves toward a box no faster than `approach_rate_per_s` (2.0) times its gap, and keeps `link_clearance_m` (10 mm) from it, or `fingertip_clearance_m` (0 mm) for a fingertip. A blocking move to a target in a box raises a `ValueError` that names the box. The arm chooses a posture that is clear of the boxes. `yambox_obstacles` holds the measured plate, table, walls, camera stand and floor of `yam_bimanual_yambox`. The other YAM embodiments use `yam_obstacles`, which holds no box ([YAM: the stream and the obstacles](../positronic/drivers/roboarm/yam/README.md)) ([#1423](https://github.com/Positronic-Robotics/positronic/pull/1423))
- The YAM driver runs the obstacle check with the compiled `ObstacleCheck` of shared-kinematics. The commands stay the same to 1e-13 rad, and the check of a tick takes about 0.04 ms median in place of about 0.46 ms. The `franka`, `yam` and `trossen` extras require `shared-kinematics` 0.1.7 or newer on Linux ([#1683](https://github.com/Positronic-Robotics/positronic/pull/1683), [#1699](https://github.com/Positronic-Robotics/positronic/pull/1699), [#1705](https://github.com/Positronic-Robotics/positronic/pull/1705))
- The YAM driver has a `power_off` input. While the input is on, the driver parks the arm, closes the chain and turns off the motors, as it does for an overheat. A move then raises `RuntimeError`, and a ready or a recover call waits. When the input goes off, the driver opens the chain and moves the arm to the start pose ([#1724](https://github.com/Positronic-Robotics/positronic/pull/1724))
- A YAM gripper reads a touch only from two readings in a row past the touch effort, less the torque of the last target steps. It reads a release from the commanded grip, not from the target of the i2rt limiter, and holds with the lower of the force cap and the force limit of that limiter. So the gripper closes on an object at full speed and holds it with a steady force. Before, on a control loop of 6 to 8 ms, it read a touch with the fingers open, closed over seconds and moved back and forth in the hold ([#1701](https://github.com/Positronic-Robotics/positronic/pull/1701))
- A ZED camera holds a camera error when the mean level of its images stays under 32 of 255 for 5 s, in place of 16. So a ZED camera that opens dark and sends noisy images near 20 of 255 holds the error ([#1694](https://github.com/Positronic-Robotics/positronic/pull/1694))
- The Franka driver loop ticks at 1 kHz, the rate of the arm control thread, in place of 2 kHz. It reads the `ready`, `set_bounds` and `recover` calls once in 10 ms, so a call can wait up to 11 ms before the loop reads it. It reads the moves and the streamed commands at each tick. This lowers the CPU load next to the arm control thread ([#1687](https://github.com/Positronic-Robotics/positronic/pull/1687), [#1703](https://github.com/Positronic-Robotics/positronic/pull/1703))
- The `franka` extra requires `positronic-franka` 0.12.10 or newer. Its plan check is faster and makes no heap allocation in a control tick, and the arm gets the same commands. When ticks go over 0.5 ms, `Robot.state()` writes one line to stderr at most once a second, with the count of slow ticks and the slowest tick ([#1686](https://github.com/Positronic-Robotics/positronic/pull/1686), [#1697](https://github.com/Positronic-Robotics/positronic/pull/1697), [#1712](https://github.com/Positronic-Robotics/positronic/pull/1712))

### Teleoperation
- The headset page places the video panel once and keeps it in its place in the room, 2 m along the line of view of the head and facing the head. Before, the panel turned with the head. The panel is 50° wide. A press of the left stick places the panel in the centre of the view again, and so does a recenter of the headset ([#1494](https://github.com/Positronic-Robotics/positronic/pull/1494))

### Vendors
- `positronic.vendors.spirit.serving` serves Spirit v1.8 Franka, the DROID fine-tune of the Spirit AI Team, through the thin model server, in Spirit's own Python environment. The client stack sends three views, the DROID flange pose and the grip, and plays the 16 flange pose targets of each chunk at 15 Hz. The `image_mappings` session parameter maps the views to the cameras of the checkpoint, and `horizon_sec` limits playback before a replan. `docker/Dockerfile.serve-spirit-v18-droid` builds the image with the weights inside. CI does not publish it ([Spirit v1.8](submit-a-policy-image.md#spirit-v18)) ([#1679](https://github.com/Positronic-Robotics/positronic/pull/1679))

### Core
- `Rotation.__call__` of `positronic.geom` rotates a 3-vector with float arithmetic in place of two `np.cross` calls. The result is the same to the bit, and a call takes about 1 µs in place of about 28 µs. So `Transform3D` calls get faster too ([#1702](https://github.com/Positronic-Robotics/positronic/pull/1702))

## [0.4.14] - 2026-12-10

This release publishes `positronic-platform-client` 0.47.54, and `positronic` requires that version. A `TaskRef` accepts the task id of a simulator catalogue. `eval_vocabulary.verdict.verdict_of` returns the verdict that counts for an episode. A remote run stops before the first command when the rollout lacks an observation that its server needs, and the policy gets the workspace box of each arm in each observation. A websocket session stays open when its server does not answer a ping. A MolmoSpaces eval runs sets of episodes with settings of their own, and a RoboLab eval takes a robot from another package. A guard keeps the Franka, Trossen and YAM arms in a workspace box, and the Trossen WidowX AI arm has a driver. The yambox station can run with RealSense D405 cameras. The WebXR server takes data only from a paired client. The LeRobot and Lance exports keep the last step of each episode.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.54 |
| `positronic-evals` | 0.2.28 |
| `positronic-eval-vocabulary` | 0.7.8 |
| `positronic-model-server` | 0.3.19 |
| `positronic-wire` | 0.12.12 |

### Platform client
- A `TaskRef` accepts the task id of a simulator catalogue in the form that the simulator gives it, for example `ToyInBinTask` or `ball_tray_balancing`. An id is one or more segments, joined by single slashes. A segment starts with an ASCII letter or digit, and holds only ASCII letters, digits, `.`, `-` and `_`. The client refuses a space, an empty, `.` or `..` segment, a character such as `?`, `#`, `:` or `\`, and a non-ASCII character. A rig task id stays valid. `positronic-platform-client` goes to 0.47.54 ([#1678](https://github.com/Positronic-Robotics/positronic/pull/1678))

### Data
- `eval_vocabulary.verdict.verdict_of` returns the verdict that counts for an episode: its outcome and its item count. It reads the final label `eval.final_label`, else the provisional verdict `eval.provisional_verdict`, else the operator's `eval.outcome`. `python -m positronic.cfg.verdict` prints the verdict of each episode of a dataset, and its `dataset` config adds the verdict to each episode ([The verdict that counts](../vocabulary/README.md#the-verdict-that-counts)). `positronic-eval-vocabulary` goes to 0.7.8
- A scalar or vector signal casts a later value to the type of its first value when both are floats, or both are integers of the same signedness. A policy whose joint targets change between float32 and float64, or whose grip changes between a numpy float and a Python float, records one type and does not stop the episode. A value of another kind, or an integer outside the first type, still raises `ValueError`

### Inference
- A session of the `websocket`, `websocket_tls` and `websocket_unix` wires stays open when its server does not answer a ping. The client still pings every 20 s, from a thread of the connection, so a late pong does not change the interval. Before, the library closed a session with `1011 keepalive ping timeout` when a pong came 20 s late. So a server that answers a ping only on its next message lost a session in which the client sent no call for 20 s. Now the next call finds a server that went silent while no call waited. A `recv` given a `timeout` raises `TimeoutError` at that bound, and a `recv` with no `timeout` waits until the connection closes. `InferenceSession` reconnects before its first answer only on `PeerDisconnected`. So a server that went silent before the first call fails that call at the infer timeout. `modal_websocket_tls` parks a session only after `PeerDisconnected`, so a silent drop now ends the Modal session. `positronic-wire` goes to 0.12.12, and `positronic-model-server` goes to 0.3.19
- A remote run stops before the first command with `UnmetNeeds` when the rollout lacks an observation that the server needs. The run writes the needs that its server and the declared client stack state to the episode metadata as `needs`. The harness and a selector check them on the first observation, as they check the needs of `meta()`. A `Sequential`, a server and a run join statements of needs: each observation and helper once, and the pause when any states it. A `Sequential` no longer refuses a second `needs` entry. Codecs composed with `|` or `&` still refuse it. A server `needs` entry that the client cannot read fails the run with `PolicyCommandError`. A selector raises `ValueError` when a run writes the pause and the `meta()` of its source does not state it ([observation requirements](../positronic/offboard/README.md#observation-requirements))
- The policy gets `workspace_bounds` in each observation on a rig whose arm holds a workspace box: the box of each arm, keyed by its joint signal, as the static meta of the episode holds it. The key is not a recorded signal. A rig with no box sends no such key. `python -m positronic.offboard.replay_episode` sends the box of the static meta of the episode in the same key ([Connect your model](connect-your-model.md#observation-client--server)).
- `RoboarenaClient` and `RoboarenaPolicy` take `infer_timeout`, the seconds that the send and the answer of one inference call wait together. The default stays `INFER_TIMEOUT_S` (120 s). A caller can now bound a call to a roboarena server as it bounds a call of `RemotePolicy`, so a server that stops answering fails the call by that bound.

### Evals
- The RoboLab env server keeps each robot in a module of its own, `droid_env.py` and `yam_env.py`, and `serve.py` runs the server. The on-box checks run as `droid_validate.py` and `yam_validate.py`, in place of `validate.py` and `validate.py --robot yam`
- A RoboLab eval takes a robot from another package: `--eval.robot=@package.module.config` names its `RobolabRobot` config. The config names the robot's `RobolabEnv` subclass as `module:Class` and the directory of that module, which the launcher puts on the env server's `PYTHONPATH`. The robot needs no edit in positronic. `robot='droid'` and `robot='yam'` work as before, and so do `serve_robolab(robot=...)` and the launcher's `--robot droid|yam`. A shared server of a robot from another package takes `--robot-env module:Class --robot-dir <dir>`
- A RoboLab episode that the env ended for a fault records the fault as `eval.fault` in place of `robolab.fault`. Each name of a `done` payload is under `eval` (`eval_keys.NAMESPACE`). The harness fails an episode whose `done` payload names an item outside it

### Hardware
- `cfg.embodiment.yam_bimanual_yambox_d405` runs the yambox station with a RealSense D405 in place of each ZED camera: one on top and one on each wrist, as on the most common D405 setup of the ABC-130k dataset. Each D405 sends its colour stream at 640x480 and 30 fps through `LinuxVideo`, with no RealSense SDK (`cfg.hardware.camera.d405_from_env`). `YAM_TOP_D405_SERIAL`, `YAM_WRIST_LEFT_D405_SERIAL` and `YAM_WRIST_RIGHT_D405_SERIAL` give the USB serial of each camera
- `LinuxVideo` sends each frame as an RGB image in shared memory, as the other camera drivers do, so a recording of a V4L2 camera holds its frames. It answers a ready call. It holds a camera fault while the device is lost or sends no frame, until a ready call opens it again
- The `franka` config takes `guard`, a `Guard` of `positronic.drivers.roboarm.guard`: the workspace box at the start, a `WorkspaceBox` or None, and the self-collision clip. A `WorkspaceBox` holds the sides of the box by `BoxSide`, the finger-bend travel, the margin, and the pose of the arm base in the rig frame. With a guard, the driver gives `pf.Robot` the box and the FR3 model with the 2F-85 gripper, and the guard keeps the arm in the box and its links apart. The default, `guard=None`, gives `pf.Robot` the same arguments as before, so a rig with no guard moves as before. The `franka` extra requires `shared-kinematics` 0.1.3 or newer on Linux, which builds the arm model
- The Franka driver sends a `MoveHold` on its `move_holds` port for each blocking move that the guard cuts short, before the move answers `BOUNDED`. It names what held the move: each side of the box (`BoxSide`), or the two parts of the arm nearest to their least distance at the reached joints, with the distance between them (`SelfPairDistance`), or else a joint limit. The hold also gives the joint target and the reached joints. The driver logs one line for each such move with the same facts. It sends the hold with no box too, because the self-collision clip holds moves with no box.
- The Franka driver has a `set_bounds` call port. A call gives the arm a `WorkspaceBox`, or no box for None, and answers the hash of the box that the arm holds, or None. The arm takes a change at rest only: a call while a move is in flight or the arm moves answers with the error of `positronic-franka`, and the arm keeps its box. Each applied call sends the box on `arm_meta`, and a later connection gives the arm that box. An arm with no `guard` answers a call with a box with an error, so a rig with no guard moves as before.
- `positronic.drivers.roboarm.trossen` drives the Trossen WidowX AI arm and its gripper over Ethernet (`--extra trossen`, `cfg.hardware.roboarm.trossen`). The driver reports `ee_pose` at `gripper`, where the closed fingertip pads meet, and solves IK there on the vendored model. No arm has checked this point yet.
- The `trossen` config takes `guard`, a `Guard` of `positronic.drivers.roboarm.guard`, as the `franka` config does. With a guard, the driver cuts each joint target and the travel home where the move to it from the setpoint leaves the workspace box or brings two parts of the arm too close, and slows each streamed step near a side. A blocking move that the guard cuts answers `BOUNDED`. A travel to rest that the guard cuts goes by the pose the run opened at, and then on to rest past the guard, because the arm idle short of rest falls. The driver refuses a box that the arm at rest breaks, since the arm is idle at rest when a run ends. The default, `guard=None`, moves the arm as before. The `trossen` extra requires `shared-kinematics` 0.1.3 or newer on Linux, which carries the WidowX AI tables
- While the Franka arm holds a workspace box, its state carries the report of the guard (`State.guard`, a `GuardReport`): per side of the box (`BoxSide`), the moves that the guard shortened and the deepest pass of a bounded part past its floor, the moves that the self-collision check shortened, and the committed joint target. `Serializers.robot_state` writes them as `robot_state.guard.bindings`, `.guard.deepest` (in the order of `BoxSide`), `.guard.self_bindings` and `.guard.committed_target`. An arm with no box, and every other arm, has no report and records no such signal.
- When the Franka arm holds a workspace box at a connection, the driver sends it on its `arm_meta` port as `workspace_bounds`: the hash, the pose of the arm base, and each side with its name, kind, plane and allowances. The `droid` embodiment wires the port under `robot_state.q`, so the static meta of each episode that starts after it holds the box as `workspace_bounds: {robot_state.q: box}`, as the YAM arms hold their arm meta. An arm with no box sends an empty `arm_meta`, and a recording gets no new key. It needs `positronic-franka` 0.12.5 or newer.
- A YAM arm with a `box` or a `shared_space` starts in a background process of a `pimm.World`, as a real eval run starts it.
- A `Guard` takes `attachments`: the rigid parts fixed to the arm, such as a wrist camera, each an `Attachment` of `positronic.drivers.roboarm.guard` with its link, its capsule and its own `self_clearance`. The Franka and the Trossen guard check each attachment against the box and against the arm links, at its own clearance. `cfg.hardware.roboarm.droid_guard` is a Franka guard with `DROID_WRIST_CAMERA`, the ZED Mini of the DROID wrist mount, at 5 mm from the arm links. The guard keeps that clearance from the capsules that hold each link mesh. The default, no attachment, gives the arm model of before. The `franka`, `trossen` and `yam` extras require `shared-kinematics` 0.1.3 or newer on Linux
- While a YAM arm or a Trossen arm holds a workspace box, its state carries the report of the guard (`State.guard`), as the Franka state does: per side, the joint targets that the guard cut and the deepest pass of a bounded part past its floor, the targets that the self-collision clip cut, and the committed joint target. The counts and depths run from the start of the run. The driver measures the depth at the joints that it reads on each control tick. An arm with no box has no report, and so does a YAM arm with a `shared_space` and no `box`. A YAM `box` with a side whose name is not a `BoxSide` raises `ValueError` when the driver is built. `YamState` is in `positronic.drivers.roboarm.yam.state`.
- The `yam` config takes `box`, and the `yam_bimanual` config takes `box` for each arm: the workspace box of the arm in the world frame, as `yam.Robot` takes it. `cfg.hardware.roboarm.yam_box` makes a box from its sides by `BoxSide` name, each a `Side` of `positronic.drivers.roboarm.guard`, with the YAM clearances or the clearances that it names. A side name that is not a `BoxSide` raises `ValueError`. The default, no box, moves each arm as before
- A YAM arm with a `box` sends it on its `arm_meta` port as `workspace_bounds`, in the shape of the Franka arm: the hash, the pose of the arm base in the world frame, and each side with its name, kind, plane and allowances. The hash is the hash that `positronic-franka` gives the same box. The static meta of each episode holds the box of each arm under the joint signal of the arm, for example `workspace_bounds: {robot_state.left.q: box, robot_state.right.q: box}` on `yam_bimanual`, and the policy gets it in each observation. An arm with no box, or with a `shared_space` and no `box`, sends the arm meta of before

### Teleoperation
- `cfg.policy.teleop_trossen` and `cfg.eval.real.trossen.single` collect demonstrations on a Trossen WidowX AI arm with no camera: the person stands behind the arm, and the service filters the hand pose at 5 Hz ([Trossen](../positronic/teleop/README.md#collect-demonstrations-on-the-trossen-widowx-ai))
- The session parameter `hand_cutoff_hz` filters the pose of each controller that drives an arm with a first-order low-pass filter at that cutoff. A cutoff `f` lags the hand by `1 / (2 pi f)` s. The default, `None`, does not filter
- The WebXR server takes controller data on `/ws` and input on `/input` only from a client that sends the pairing key. The banner prints the page URL with the key in its fragment, `#key=<key>`: open that URL on the headset or the phone. `--webxr.pairing_key` sets the key; with none, the server keeps one key for each port in a file in the temporary directory. `positronic.teleop.scripted_headset --page` takes the URL with the key
- The WebXR server refuses a TLS file that a user other than this user and root can change, through the file itself or a directory or a link on the way to it. It also refuses a TLS key that all users can read. `--webxr.ssl_keyfile` and `--webxr.ssl_certfile` give a key and a certificate, both or neither, and the server refuses a given path with no file. With neither, the server uses `key.pem` and `cert.pem` in the working directory when both exist, else the automatic pair of its port in the temporary directory

### Runtime
- A run that SIGINT stops ends on `KeyboardInterrupt`. Before, a control system with a call handler could end the run on an `AttributeError` when the interrupt landed inside a call to the manager process

### Vendors
- The LeRobot exports and the Lance export keep the last step of each episode. They sample at the times of `positronic.dataset.time.covering_grid`: `start + i * round(1e9 / fps)`, the period that `Harness` records at, up to the first time at or after the end of the episode. Before, the last step made no frame, and the LeRobot 0.4 export gave no frame for an episode of one step. The Lance export made a frame for the last step only when it was on a frame, and its `trajectory_length` could differ from the number of frames by one

## [0.4.13] - 2026-12-01

This release publishes `positronic-platform-client` 0.47.51, and `positronic` requires that version. `positronic eval download` downloads the files that a finished run stored. `positronic eval status` prints, for each endpoint of a rig plan, the items that it succeeded on of all the items, and the report and the replay as plain lines. `python -m positronic.offboard.replay_episode` plays a recorded episode to a policy server. The `PUBLIC` profile reads the public bucket with no key. Each telemetry span has a level, and a recording run records the `call` level unless you set another.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.51 |
| `positronic-evals` | 0.2.26 |
| `positronic-eval-vocabulary` | 0.7.7 |
| `positronic-model-server` | 0.3.16 |
| `positronic-wire` | 0.12.10 |

### Data
- The `PUBLIC` profile (`s3://PUBLIC@positronic-public/...`) reads the public bucket from `https://s3.phail.ai`, which serves the read-only S3 API with no key. The object keys and the local cache paths do not change. `utilities/release_phail.py` writes to the store's own S3 endpoint, which its `write_endpoint` setting names.

### Telemetry
- Each span has a level, `call` or `step`, and `POSITRONIC_TELEMETRY_LEVEL` sets the level that a process records. The sidecar that a recording run writes without being asked records at `call`: the pass, each episode, reset and policy call. It no longer records the spans of each control step. Set `POSITRONIC_TELEMETRY_LEVEL=step` to record them. `--timing` records at `step`. `telemetry.span`, `traced`, `record_span` and `start_span` take `level`, and a span above the active level builds no attributes and queues nothing for export

### Inference
- `python -m positronic.offboard.replay_episode` plays the observations of a recorded episode to a policy server, and prints each command beside the command that the episode recorded. [Replay an episode](../positronic/offboard/README.md#replay-an-episode) tells how to run it on a public DROID episode with three cameras. [Connect your model](connect-your-model.md#test-your-server) tells how to test a server in a simulator and on a recorded episode, and how to expose a server on a public address, with a bearer token and a TLS wire as options

### Evals
- The RoboLab YAM env server solves a pose command and a Cartesian delta of each arm to the joints of the arm, at its `gripper` link, with the damped-least-squares IK of `simulator/env_server/dls_ik.py`. A pose with no IK solution holds its arm, with a warning. Before, an arm held on each pose command
- The `run_metadata_*.yaml` of `positronic eval run` records the version and the git revision of the distribution that defines the `--eval` config, beside those of positronic. For `--eval=@toy_reach.evals.reach` it writes `toy-reach_version` and `git.toy-reach`
- The public evals `molmo.franka_pick_mini_strict` and `molmo.franka_pick_mini_strict_smoke` run the episodes of `molmo.franka_pick_mini` and `molmo.franka_pick_mini_smoke` under the `strict_v1` success profile. They are for practice on your machine: `positronic eval run --eval=molmo.franka_pick_mini_strict`. `positronic-evals` goes to 0.2.20, and `positronic-platform-client` goes to 0.47.38 and pins it ([#1346](https://github.com/Positronic-Robotics/positronic/pull/1346))
- A MolmoSpaces eval can set `success_profile='molmo_native_tail_v1'`. The profile takes the verdict of `molmo_native`, and the episode runs 1 s more after a success, so that its video shows the result. The scores equal the `molmo_native` scores ([#1353](https://github.com/Positronic-Robotics/positronic/pull/1353))
- A MolmoSpaces eval can set `success_profile='strict_v2'`. It is `strict_v1`, except that the opening of a joint counts only the travel toward its open end. A drawer or a door that a push takes past its closed position then reads as closed. Under `strict_v1` it reads as open by the distance of the push ([#1356](https://github.com/Positronic-Robotics/positronic/pull/1356))
- A RoboLab eval on a shared env server can set `refill=True`. Its clone then resets alone into the batch that runs, while the other clones run, in place of a wait for the whole batch to end. Only a clone that is frozen at the end of its episode, or whose eval left, takes it, and only with the task and the episode length of the batch. The env-server reset takes `refill`, and an env serves it through `EnvProtocol.reset_slot`
- A RoboLab episode runs 1 s more after a success, so that its video shows the result. The success stays, and the episode does not run past the time limit of its task ([#1352](https://github.com/Positronic-Robotics/positronic/pull/1352))
- Each RoboLab reset token names the camera set of its eval, so one RoboLab env server serves every camera set of its robot. Evals that render two camera sets can share one server. `serve_robolab` and the server take no camera set, and `serve_robolab` takes only keyword arguments ([#1373](https://github.com/Positronic-Robotics/positronic/pull/1373))
- A sim rollout can cap the simulated seconds that its clock advances per wall second with `Rollout.max_real_time_factor`. A local run sets one cap for all of its rollouts with `--max_real_time_factor`. The episode runtime then waits in wall time when the clock gets ahead of that rate. The charged time of each model call counts toward the rate. After a slower stretch the clock can run ahead of the rate by 1 s of its own time, and no more. A real rig ignores the cap. An episode records the cap as `eval.max_real_time_factor`
- A sim trial states what each model call costs on its clock with `inference_charge` (`--inference_charge`): `wall`, the default, `server` or `none`. `server` charges the time that the server reports it computed for the call, without its wait for an inference slot. A call that reports no time costs its wall time. The flag replaces `--charge_inference_time`, and an episode records the choice as `eval.inference_charge` in place of `eval.charge_inference_time`. Under `server`, each `policy.submit` span holds the charged time as `charged_ms`. `RoboarenaPolicy` reads the `server_timing` of an openpi-style answer.

### Vendors
- The LeRobot 0.3.3 export gives one frame for an episode of one step. Before, it gave no frame
- `docker/Dockerfile.training` takes `EXTRAS`, more arguments of `uv sync`. `--build-arg EXTRAS='--extra lerobot_0_3_3 --no-dev'` builds an image with the ACT trainer
- The OpenPI vendor and `docker/Dockerfile.serve-pi05-droid` fetch the PaliGemma tokenizer from `https://data.phail.ai/assets/paligemma_tokenizer.model`. The file is the same.
- The OpenPI and Galaxea servers wait `WARMUP_DEADLINE_S` (1800 s) for their model subprocess to start. The OpenPI server waited 300 s, so a start on a slow disk ended the server before the published deadline.

### Platform client
- `positronic eval download --id=<hex id> --output_dir=<dir>` downloads each file that a finished run stored, for a simulator run and for a lab rig plan. A submission of several evals puts the files of each eval in a directory of its own, and `--eval` downloads one eval. A second run downloads only the files that are not complete. When the platform gives the run a replay page or a report page, the command links them in `<dir>/links.md` ([usage](../positronic/cli/eval/download.md)). `positronic-platform-client` goes to 0.47.49, and `positronic` goes to 0.4.13
- An `EndpointOutcome` of a rig plan carries `items_succeeded` and `items_total`, the items that the kept episodes succeeded on, of all the items that their tasks give. Both are absent where no kept episode has an item count, and an answer without them parses as before. `positronic eval status` prints the outcome of each endpoint, the report and the replay as plain lines: `Report: <url>` in place of a dict. `positronic-platform-client` goes to 0.47.50

## [0.4.6] - 2026-11-12

This release publishes `positronic-platform-client` 0.47.24, and `positronic` requires that version. A submission view lists what it shows for each of its evals, and `positronic eval status` prints that list for a submission of several evals. An `image` endpoint can state the params of its session URL. A session opening of `InferenceClient` and `RoboarenaClient` ends by the connect deadline. The Progress chart of the replay plots the stage and count marks of every channel. The Dream-1 vendor caps the hand speed at 0.3 m/s.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.24 |
| `positronic-evals` | 0.2.10 |
| `positronic-eval-vocabulary` | 0.7.5 |
| `positronic-model-server` | 0.3.7 |
| `positronic-wire` | 0.12.3 |

### Platform client
- A submission view carries `evals`: one `EvalView` for each eval of the submission, with its eval, status, scores, artifacts, episode counts and runs. `scores`, `artifacts`, `episodes` and `runs` on the view read the first entry. `list_artifacts` takes `eval`, which picks the eval whose records it lists. `positronic eval status` prints the `evals` list for a submission of several evals ([#1228](https://github.com/Positronic-Robotics/positronic/pull/1228))
- An `image` endpoint states `query`, the params that the platform puts on each session URL of the image, for example `horizon_sec=0.5`. `positronic eval run --policy-query=horizon_sec=0.5` states it beside `--policy-image`, and `ResolvedEndpoint.query` carries it in a resolved plan ([#1229](https://github.com/Positronic-Robotics/positronic/pull/1229))

### Inference
- A caller that passes `connect_deadline` to `InferenceClient` gets one session opening that ends by that deadline: the first dial, each status wait and each retry. `RoboarenaClient` and `RoboarenaPolicy` take `connect_deadline`, with the default `DEFAULT_CONNECT_DEADLINE_S`. `ClientConnection.close` in the wire package takes an optional `timeout` ([#1218](https://github.com/Positronic-Robotics/positronic/pull/1218))
- The FLUX 3 Action pipeline takes `horizon_sec`. A session with the query `horizon_sec=0.5` plays the first 8 commands of each 15 Hz chunk, and a session with no query plays each chunk whole ([#1229](https://github.com/Positronic-Robotics/positronic/pull/1229))
- An ABC-DiT session with real prompts accepts seven more task instructions of ABC's real teleoperation data. A session with sim prompts still refuses them ([#1227](https://github.com/Positronic-Robotics/positronic/pull/1227))
- The Dream-1 chunk limiter moves each hand at most 0.3 m/s (`ChunkLimits.max_ee_speed_m_s`), in place of the 0.6 m/s of the Dream SDK station's defaults ([#1226](https://github.com/Positronic-Robotics/positronic/pull/1226))

### Replay
- The Progress chart of the default replay plots each `<channel>.state` and `<channel>.delivered` signal of any channel, nested names included. A state mark whose values are all stages plots each stage at its place on the stage ladder, so the lines of several channels line up ([#1220](https://github.com/Positronic-Robotics/positronic/pull/1220)) ([#1223](https://github.com/Positronic-Robotics/positronic/pull/1223))

### Development
- A video test compares the frames index, the stream settings, the packet timing and the decoded frames of an early-opened encoder, not the mp4 bytes, which libx264 does not repeat exactly ([#1224](https://github.com/Positronic-Robotics/positronic/pull/1224))

## [0.4.5] - 2026-11-11

This release publishes `positronic-platform-client` 0.47.20, and `positronic` requires that version. `positronic account` gains `redeem`, `terms` and `accept-terms`. An endpoint of a plan can state its own episode cap, policy preset and session limit, and a plan can name the `abc` simulator. The `positronic-server` command is now `positronic-dataset-viewer`. The Franka, ZED and Robotiq drivers report device faults that a console can act on, and the YAM driver can fade its Coulomb friction at rest. The MolmoAct2 pipelines send JPEG frames, and the viewer header counts the outcomes of the episodes.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.20 |
| `positronic-evals` | 0.2.8 |
| `positronic-eval-vocabulary` | 0.7.3 |
| `positronic-model-server` | 0.3.6 |
| `positronic-wire` | 0.12.2 |

### Platform client
- A plan can name `abc`, the ABC simulator, as its rig shape. A plan with an unknown shape is refused, and the refusal lists the five shapes ([#1219](https://github.com/Positronic-Robotics/positronic/pull/1219))
- `positronic account redeem --code=<code>` and `PlatformClient.redeem_coupon` add the credits of a coupon to the caller's organization. `--json` prints the answer as JSON. A one-use coupon code may be a command argument, because the same command spends it ([#1207](https://github.com/Positronic-Robotics/positronic/pull/1207))
- `positronic account terms` prints the current platform terms and the acceptance on record. `positronic account accept-terms --version=<v>` accepts a version, and `positronic account register --accept_terms=<v>` accepts it with the key that it mints. `platform_client.terms` holds the models ([#1200](https://github.com/Positronic-Robotics/positronic/pull/1200))
- An endpoint of a plan can state `cap_per_episode_sec` and `policy_preset`, as it states `episodes_per_endpoint`. So one task node runs several policies, each with its own episode window, in one random episode order. `max_cap_per_episode_sec` bounds the cap of each endpoint ([#1199](https://github.com/Positronic-Robotics/positronic/pull/1199))
- An `image` and a `served` endpoint can state `max_concurrent_sessions`, as a `remote` endpoint can. A `nebius_competition` plan refuses the field on every endpoint ([#1167](https://github.com/Positronic-Robotics/positronic/pull/1167)) ([#1182](https://github.com/Positronic-Robotics/positronic/pull/1182))
- A blank eval, board or labeler name is refused with a text that names its kind again, for example "not an eval name: ''" ([#1196](https://github.com/Positronic-Robotics/positronic/pull/1196))
- The client README says that a personal organization buys N credits with the package id `credits-N` ([#1194](https://github.com/Positronic-Robotics/positronic/pull/1194))

### Competition
- The competition guide says why a policy server asks for JPEG frames, and how a server that writes its own handshake or speaks protocol v3 asks for them ([#1212](https://github.com/Positronic-Robotics/positronic/pull/1212))

### Inference
- `--policy.cache_ttl` sets the TTL of the LLM policy's cache points to `5m` (the default) or `1h`, and the policy refuses a provider cache setting ([#1214](https://github.com/Positronic-Robotics/positronic/pull/1214))
- An ABC-DiT session with the query `prompts=real` sends the prompt of the task in ABC's real teleoperation data, in place of the sim prompt. The real data has four of the five tasks, so such a session refuses `hang mug on mug rack` ([#1213](https://github.com/Positronic-Robotics/positronic/pull/1213))
- Every MolmoAct2 DROID pipeline asks the client for JPEG frames at quality 90. A call with three 640x360 cameras sent about 2 MB of raw frames before ([#1212](https://github.com/Positronic-Robotics/positronic/pull/1212))
- `docker/Dockerfile.serve-abc-dit` builds a serving image of ABC-DiT for the yambox rig, with its checkpoint and text encoder inside, so it starts with no network ([#1206](https://github.com/Positronic-Robotics/positronic/pull/1206))
- The Dream-1 vendor paces its chunks as `dreamlabs-client` paces them, and bounds each view to 320 pixels wide before upload. `upload_probe.py` times the frame path of one call ([#1188](https://github.com/Positronic-Robotics/positronic/pull/1188))

### Robots
- The Franka driver holds an ARM `DeviceFault` when the safety controller stops the arm for a brake self-test deadline, a lost safety bus or a joint fault. A console fails the attempt, so the episode runs again ([#1190](https://github.com/Positronic-Robotics/positronic/pull/1190))
- The Franka ready call runs the TD2 self-test when it is due within `SELF_TEST_LEAD_SEC` ([#1189](https://github.com/Positronic-Robotics/positronic/pull/1189))
- A Franka recovery runs the Desk step when Desk holds a recoverable error after libfranka returns `CLEARED`. Only a recover call reboots the control box. A ready call answers with the reason ([#1169](https://github.com/Positronic-Robotics/positronic/pull/1169)) ([#1195](https://github.com/Positronic-Robotics/positronic/pull/1195))
- The lock holds `positronic-franka` 0.12.1, which keeps the playing plan when a new joint target equals its target ([#1179](https://github.com/Positronic-Robotics/positronic/pull/1179))
- A recover call reboots a ZED 2 or ZED 2i camera through the SDK and opens it again ([#1193](https://github.com/Positronic-Robotics/positronic/pull/1193))
- The ZED driver holds a camera error when its images stay near-black for 5 s ([#1192](https://github.com/Positronic-Robotics/positronic/pull/1192))
- A Robotiq move that finds the fingers bound shut holds a GRIPPER `DeviceFault`. A ready or recover call activates the gripper again ([#1197](https://github.com/Positronic-Robotics/positronic/pull/1197))
- `Compensation.coulomb_friction_fade_rad_s` fades the YAM Coulomb friction at low joint speed, and the yambox station uses it, so the arms do not rattle at rest ([#1165](https://github.com/Positronic-Robotics/positronic/pull/1165)) ([#1170](https://github.com/Positronic-Robotics/positronic/pull/1170))
- The default instruction of `.real.yam.bimanual` is the bottles task, 'put the plastic bottles in the bin' ([#1191](https://github.com/Positronic-Robotics/positronic/pull/1191))

### Evals
- `eval_vocabulary.episode.EndedBy` holds the values of `eval.ended_by`: `operator`, `policy` and the new `station`. The sim labelers give no label to a trial that the station ended ([#1177](https://github.com/Positronic-Robotics/positronic/pull/1177))
- The MolmoSpaces eval records the task's reward and its numeric metrics at each step, under `task_metrics` ([#1184](https://github.com/Positronic-Robotics/positronic/pull/1184))
- RoboLab solves pose commands with a port of the FR3 driver's bounded IK ([#1175](https://github.com/Positronic-Robotics/positronic/pull/1175))
- A RoboLab clone whose arm state is not finite ends its own episode as a failure, with `robolab.fault`. The other clones run on ([#1172](https://github.com/Positronic-Robotics/positronic/pull/1172))

### Teleoperation
- The tracker counts the moves of the hand in the axes of the controller, so the way the teleoperator faces does not count. A station sets its own axes with `controller_axes`, and `--controller_axes=None` keeps the axes of the headset ([#1204](https://github.com/Positronic-Robotics/positronic/pull/1204))
- `positronic teleop --cameras` names the cameras of the station. The headset page lists them before Enter AR, a tap shows one in the headset, and Y on the left controller cycles the video panel ([#1198](https://github.com/Positronic-Robotics/positronic/pull/1198))
- The headset page opens its video socket again when no frame arrives for 3 s ([#1174](https://github.com/Positronic-Robotics/positronic/pull/1174))
- The scripted headset holds each press until the page shows it ([#1181](https://github.com/Positronic-Robotics/positronic/pull/1181))

### Datasets
- The dataset viewer package is `positronic.dataset_viewer`, and its command is `positronic-dataset-viewer` in place of `positronic-server`. The viewer cache directory stays at its old default ([#1208](https://github.com/Positronic-Robotics/positronic/pull/1208))
- A `LocalDatasetWriter` opens the video encoders of a new episode before its first frame, at the frame sizes of the last episode ([#1186](https://github.com/Positronic-Robotics/positronic/pull/1186))
- Episode bounds, the static export, the replay recording and the viewer clock skip a signal with no rows ([#1180](https://github.com/Positronic-Robotics/positronic/pull/1180))

### Replay
- The viewer takes an optional `summary_column`, and its page header counts each value of that column with its share of the episodes ([#1201](https://github.com/Positronic-Robotics/positronic/pull/1201))
- `<positronic-replay>` keeps one rerun viewer across episodes ([#1178](https://github.com/Positronic-Robotics/positronic/pull/1178))
- The closed replay screen is inert, so Tab and a screen reader skip its controls ([#1168](https://github.com/Positronic-Robotics/positronic/pull/1168))

### Development
- CI enforces the duplicate-code checks of `utilities/code_smells.toml`, and the code holds no current findings ([#1187](https://github.com/Positronic-Robotics/positronic/pull/1187))
- Each `check-rules` checker prompt starts with a fixed marker line ([#1202](https://github.com/Positronic-Robotics/positronic/pull/1202))
- The next-session teleop test drives the second session until it makes two moves, so a slow runner does not fail it ([#1166](https://github.com/Positronic-Robotics/positronic/pull/1166))

## [0.4.4] - 2026-11-05

This release publishes `positronic-platform-client` 0.47.10, and `positronic` requires that version. `positronic eval run` with no `--eval` runs the eval that the leaderboards tagged `competition.phail.ai` rank, and the competition examples read the `leaderboards` routes. A plan names the simulator it runs in as its rig shape, and a remote endpoint can take a bearer token from a file. A World stops and raises when one of its background processes fails. The serving images no longer trust the leaked eMudhra intermediate CAs. The YAM driver takes the end-effector mass and the Coulomb friction, and `Task.instruction` is plain text that each simulator lists before the reset.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.10 |
| `positronic-evals` | 0.2.4 |
| `positronic-eval-vocabulary` | 0.7.1 |
| `positronic-model-server` | 0.3.5 |
| `positronic-wire` | 0.12.2 |

### Platform client
- `PlatformClient.list_leaderboard_evals` reads the slug and the eval of each leaderboard of a tag. It also reads a leaderboard whose other fields this client version refuses. `str()` of a `RankRange` gives `3`, or `1-2` for a range of places ([#1161](https://github.com/Positronic-Robotics/positronic/pull/1161))
- `RigShape` gains `molmospaces` and `robolab`, so a plan names the simulator it runs in. `sim` is removed, and the plan refuses it or any other unknown shape ([#1137](https://github.com/Positronic-Robotics/positronic/pull/1137))
- A `remote` endpoint in a plan file can state `auth_token_file`. `positronic eval run --from-file` reads the bearer token from that file, and the platform presents it to that endpoint only ([#1131](https://github.com/Positronic-Robotics/positronic/pull/1131))
- The plan refuses a bearer token on the `modal_websocket_tls` wire. The READMEs state that the `websocket`, `grpc` and `roboarena` wires have no TLS ([#1136](https://github.com/Positronic-Robotics/positronic/pull/1136))
- The client version moves to 0.47.9 after two changes took the same version ([#1145](https://github.com/Positronic-Robotics/positronic/pull/1145))

### Competition
- `positronic eval run` with no `--eval` runs the eval that the leaderboards tagged `competition.phail.ai` rank. A leaderboard that ranks no eval does not count. `LEADERBOARD_TAG` in `positronic.cli.examples.nebius_competition.leaderboards` names the tag. `standings.py` and `walkthrough.py` read `leaderboards.list` and `leaderboards.get` ([#1161](https://github.com/Positronic-Robotics/positronic/pull/1161))
- CI publishes `positro/gr00t-n17-droid-rtc`, the GR00T N1.7 DROID serving image that starts with the `droid_rtc` preset ([#1142](https://github.com/Positronic-Robotics/positronic/pull/1142))
- The competition guide says that a submission to an eval that the leaderboard does not rank counts for the day ([#1132](https://github.com/Positronic-Robotics/positronic/pull/1132))
- The competition guide names the entry page, where a team can enter and see its submissions ([#936](https://github.com/Positronic-Robotics/positronic/pull/936))

### Inference
- A video policy can take observations at a regular rate while the robot plays its commands. Chunked and RTC policies use one scheduler ([#1139](https://github.com/Positronic-Robotics/positronic/pull/1139))
- A two-arm protocol v3 server can declare `bimanual_joints_action` in its client stack, with an RTC prefix ([#1154](https://github.com/Positronic-Robotics/positronic/pull/1154))
- The LeRobot server serves overlapping sessions, each from its own state, over one copy of the weights ([#1140](https://github.com/Positronic-Robotics/positronic/pull/1140))
- The `dream` vendor serves Dream-1 through DreamAPI to the bimanual YAM over the model-server protocol, with the `dreamlabs-client` package of the `dream` extra ([#1149](https://github.com/Positronic-Robotics/positronic/pull/1149))
- The run command of the Dream-1 server README binds the server to `127.0.0.1`. The README says that the default address is open, and that a server for a robot on another machine needs `AUTH_TOKEN` and a private network ([#1163](https://github.com/Positronic-Robotics/positronic/pull/1163))
- `TransformImages` resizes the selected images of all cameras and frame histories in one bounded thread pool ([#1160](https://github.com/Positronic-Robotics/positronic/pull/1160))
- The serving and training images no longer trust the leaked eMudhra (emSign) intermediate CAs. The main lock holds certifi 2026.10.23 ([#1141](https://github.com/Positronic-Robotics/positronic/pull/1141)) ([#1148](https://github.com/Positronic-Robotics/positronic/pull/1148)) ([#1138](https://github.com/Positronic-Robotics/positronic/pull/1138))

### Runtime
- A World stops when a background process ends, however it ends. A process that fails raises `pimm.BackgroundProcessError` in the parent, and a stop by SIGINT or SIGTERM stays a clean stop ([#1157](https://github.com/Positronic-Robotics/positronic/pull/1157))
- The World keeps its stop flag free of a lock, so a killed process cannot block the others ([#1120](https://github.com/Positronic-Robotics/positronic/pull/1120))

### Robots
- `yam.Robot` takes a `Compensation` in place of `gravity_comp_factor`: the gravity factors, the end-effector mass and the Coulomb friction. Each episode records them per arm ([#1135](https://github.com/Positronic-Robotics/positronic/pull/1135))
- Both yambox YAM arms run the full compensation: the gravity factors, the end-effector mass and the Coulomb friction ([#1162](https://github.com/Positronic-Robotics/positronic/pull/1162))
- The hardware image builds libfranka 0.15.3 or 0.21.3, from the `LIBFRANKA_VERSION` build argument ([#1158](https://github.com/Positronic-Robotics/positronic/pull/1158))
- The Franka DROID camera configs read each camera serial number from the environment ([#1151](https://github.com/Positronic-Robotics/positronic/pull/1151))
- The ZED driver drops a torn frame whose raw buffer starts with zero fill ([#1159](https://github.com/Positronic-Robotics/positronic/pull/1159))

### Evals
- `Task.instruction` is plain text. Each simulator lists the instruction of each task before the reset, and an embodiment whose goal moves during an episode publishes the new goal on its own signal ([#1152](https://github.com/Positronic-Robotics/positronic/pull/1152))
- A recording sync deletes no key under its S3 prefix, so it keeps the episodes that another run uploads there ([#982](https://github.com/Positronic-Robotics/positronic/pull/982))

### LLM policy
- `LLMPolicy` no longer offers the `give_up` tool. `done` is the one tool that ends an episode ([#1156](https://github.com/Positronic-Robotics/positronic/pull/1156))

### Teleoperation
- The `psvr2` preset serves the headset page for PlayStation VR2, with an `immersive-vr` session ([#1129](https://github.com/Positronic-Robotics/positronic/pull/1129))
- The headset page opens its controller socket again after it closes ([#1144](https://github.com/Positronic-Robotics/positronic/pull/1144))
- The WebXR server writes its log to the process log, not to `/tmp/webxr.log` ([#1143](https://github.com/Positronic-Robotics/positronic/pull/1143))
- `positronic.teleop.scripted_headset` does the trials of `positronic teleop` with no person and no headset, for a timing run ([#1125](https://github.com/Positronic-Robotics/positronic/pull/1125))

### Datasets
- `positronic.cfg.video_encoder.nvenc_h264` writes H.264 with the NVENC encoder of an NVIDIA GPU, and `positronic.cfg.dataset_writer.nvenc` selects it. A dataset writer checks its encoder when it is made, so a host that cannot encode fails at start ([#1164](https://github.com/Positronic-Robotics/positronic/pull/1164))

### Replay
- `<positronic-replay>` is a web component in the server's static files. It shows a list of episodes and plays the episode that a visitor opens ([#1134](https://github.com/Positronic-Robotics/positronic/pull/1134))
- `<positronic-replay>` fixes four defects on a host page: the badge and icon styles no longer reach a cell, each copied column name sits over its column, a list keeps the link of another list, and a host page can style the filters and the pressed Details button ([#1155](https://github.com/Positronic-Robotics/positronic/pull/1155))

### Tests
- A remote LLM test bounds the episode length only when inference time is not charged ([#1146](https://github.com/Positronic-Robotics/positronic/pull/1146))

## [0.4.3] - 2026-11-02

This release publishes `positronic-platform-client` 0.47.6, and `positronic` requires that version. The client reads the public leaderboards. `positronic eval status` shows the score of a failed run over the episodes that closed before it failed. A listed submission shows when its run started and ended, and a finished submission can carry a report link. The client refuses a team name over 64 characters or with a control character. A policy can request its next action chunk while the robot executes the current one (real-time chunking), and GR00T is the first model that uses it. A plan can name a Modal Server with sticky sessions as its wire. A person who teleoperates is now an ordinary remote model server. A launcher selects a dataset writer for the video encoding, so code that builds a `Rollout` or a `Harness` passes a writer.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.47.6 |
| `positronic-evals` | 0.2.3 |
| `positronic-eval-vocabulary` | 0.7.1 |
| `positronic-model-server` | 0.3.4 |
| `positronic-wire` | 0.12.2 |

### Platform client
- `PlatformClient` reads the public leaderboards through six keyless routes: the leaderboards of a tag, one leaderboard and its rows, and the charts, episodes, progress and model families of one version. `platform_client.leaderboards` holds their models ([#1108](https://github.com/Positronic-Robotics/positronic/pull/1108))
- A failed run's view has `scores`, the score over the episodes that closed before the run failed, and `positronic eval status` shows it. A failed view without `scores` parses as before ([#1060](https://github.com/Positronic-Robotics/positronic/pull/1060))
- A listed submission has `started_at`, `ended_at` and `estimated_end_at`. Each is `None` until the platform knows it ([#1070](https://github.com/Positronic-Robotics/positronic/pull/1070))
- A finished submission has a `report` link beside `replay`. It is `None` until the platform builds the report ([#1076](https://github.com/Positronic-Robotics/positronic/pull/1076))
- The client README states how the platform replays a scene that a plan pins with `scene_seed`, and how it keys a recorded table by the `clutter` block that the plan states ([#1064](https://github.com/Positronic-Robotics/positronic/pull/1064)) ([#1072](https://github.com/Positronic-Robotics/positronic/pull/1072))

### Competition
- The client removes the spaces at the ends of a team name (`--alias`). It refuses a name with fewer than 1 or more than 64 characters, or with a control character or a text-direction character ([#1112](https://github.com/Positronic-Robotics/positronic/pull/1112))
- The competition guide shows how to fine-tune GR00T N1.7 DROID on MolmoSpaces demonstrations, with a small public dataset ([#1066](https://github.com/Positronic-Robotics/positronic/pull/1066))

### Inference
- Real-time chunking: the client requests the next action chunk while it executes the current plan, and sends the planned commands and the inference latency with the request. GR00T conditions its prediction on them, and the `droid_rtc` preset serves it. An RTC stack needs protocol v2 or later ([#1036](https://github.com/Positronic-Robotics/positronic/pull/1036))
- The `modal_websocket_tls` wire serves a Modal Server with sticky sessions (`@modal.sessioned`, a `.modal.direct` URL). It holds one session per host and per credentials, and a reconnect after a drop reaches the same container. The plan enum gains `Wire.modal_websocket_tls` ([#1106](https://github.com/Positronic-Robotics/positronic/pull/1106))
- A Modal session start pauses 1 s after a failure, then twice the last pause, up to 30 s. `InferenceClient` dial retries use the same schedule, `wire.retry_pauses()` ([#1126](https://github.com/Positronic-Robotics/positronic/pull/1126))
- A parallel codec decodes an RTC reply that comes as a list on the wire ([#1079](https://github.com/Positronic-Robotics/positronic/pull/1079))
- GR00T normalization keeps the planned RTC targets, so a frozen target does not change ([#1082](https://github.com/Positronic-Robotics/positronic/pull/1082))
- With a lead of the whole chunk, `ChunkedSchedule` sends the next call in the round that reads the answer ([#1069](https://github.com/Positronic-Robotics/positronic/pull/1069))
- A policy stack or an answer that the client cannot use raises `positronic.policy.PolicyCommandError`, with the original error as its cause ([#1091](https://github.com/Positronic-Robotics/positronic/pull/1091))
- A WebSocket session that the model server refuses delivers its error to the client before the close, so `RemotePolicy` does not open a new session ([#1061](https://github.com/Positronic-Robotics/positronic/pull/1061))
- An answer reports `elapsed_sec`, the time from submission to completion, and `execution_sec`, the time the call ran. `runtime.has_ready_answers()` tells whether a finished answer is not read yet ([#1115](https://github.com/Positronic-Robotics/positronic/pull/1115))
- `Step.outputs` carries the auxiliary results of a policy step to the processors around it. A codec keeps them, and the wake-up time, when it decodes the commands ([#1116](https://github.com/Positronic-Robotics/positronic/pull/1116))
- The `abc_dit` vendor serves ABC-DiT, the bimanual YAM policy of the ABC project, from its multi-task sim checkpoint ([#1017](https://github.com/Positronic-Robotics/positronic/pull/1017))
- The ABC sim renders from cameras at the ZED-X stations of the ABC-130k dataset by default. `camera_view=d405` keeps ABC's own cameras ([#1104](https://github.com/Positronic-Robotics/positronic/pull/1104))
- The LM IK search returns the iterate with the lowest error, and that error ([#1103](https://github.com/Positronic-Robotics/positronic/pull/1103))
- The bundled YAM model is the model of i2rt at the commit that the `yam` extra pins, with the linear gripper. Every YAM mount is 9.5 mm lower, so the same joints report the same `ee_pose` ([#1124](https://github.com/Positronic-Robotics/positronic/pull/1124))
- The YAM driver takes the joint range from the limits that the chain reports, less a margin ([#1099](https://github.com/Positronic-Robotics/positronic/pull/1099))
- The YAM IK accepts an answer that passes its FK check, whatever the solver reports ([#1095](https://github.com/Positronic-Robotics/positronic/pull/1095))

### LLM policy
- `positronic.vendors.llm.server` serves the LLM policy over the offboard protocol, so it can be a `remote` endpoint. One process serves one model ([#1086](https://github.com/Positronic-Robotics/positronic/pull/1086))
- The tool `move_path` replaces `move_to`. One call carries up to `motion.max_waypoints` (5) waypoints ([#1107](https://github.com/Positronic-Robotics/positronic/pull/1107))
- The default motion bounds are 0.4 m and 90° per move, at 0.15 m/s ([#1097](https://github.com/Positronic-Robotics/positronic/pull/1097))
- The message history is append-only, so the provider prompt cache can match each request ([#1057](https://github.com/Positronic-Robotics/positronic/pull/1057))
- Each episode of an Anthropic eval can take its API key at random from a pool of keys ([#1090](https://github.com/Positronic-Robotics/positronic/pull/1090))
- The results tables name each LLM model by its family and version ([#1085](https://github.com/Positronic-Robotics/positronic/pull/1085))

### Evals
- `--eval.horizon_sec` sets the episode length of every task of a RoboLab run ([#1077](https://github.com/Positronic-Robotics/positronic/pull/1077))
- A RoboLab episode records the scene state that a labeler needs for the stage labels: object poses, gripper contacts and progress per condition ([#1087](https://github.com/Positronic-Robotics/positronic/pull/1087))
- `recorded_try_window` gives the world times of the first and the last sample of the try that an episode directory records. It reads the signal files with pyarrow only ([#1109](https://github.com/Positronic-Robotics/positronic/pull/1109))
- Each ABC eval definition pins `camera_view=zed_x`, so the camera view does not follow the `all_tasks` default ([#1111](https://github.com/Positronic-Robotics/positronic/pull/1111))

### Teleoperation
- `positronic teleop` is a model server, and an eval run connects to it through an ordinary `RemotePolicy` with `cfg.policy.teleop` ([#969](https://github.com/Positronic-Robotics/positronic/pull/969))
- With `AUTH_TOKEN` unset, the teleop service starts on a host and a port and serves with no token ([#1084](https://github.com/Positronic-Robotics/positronic/pull/1084))
- `positronic teleop` shows a desktop notice with a sound while a trial waits for Ready ([#1062](https://github.com/Positronic-Robotics/positronic/pull/1062))
- A MolmoSpaces demonstration collection drops the object image points sensor, so each teleop step runs faster ([#1065](https://github.com/Positronic-Robotics/positronic/pull/1065))

### Datasets
- A launcher selects a dataset writer, and the writer holds the video encoding. `Rollout` carries an unopened writer, and `Harness` opens and closes it in the recording process ([#1080](https://github.com/Positronic-Robotics/positronic/pull/1080))
- `LocalDatasetWriter` locks the dataset directory itself, so no lock file goes to a mirror of the directory ([#1083](https://github.com/Positronic-Robotics/positronic/pull/1083))
- Signal and frames-index parquet files use zstd level 3 and delta and byte-split encodings ([#1088](https://github.com/Positronic-Robotics/positronic/pull/1088))
- `read_spans` and the timing report read zstd-compressed span files (`*.spans.jsonl.zst`) ([#1089](https://github.com/Positronic-Robotics/positronic/pull/1089))
- A Franka episode records `robot_state.ee_wrench`, the external wrench at the end effector. An arm that does not measure it records no new key ([#1071](https://github.com/Positronic-Robotics/positronic/pull/1071))
- A YAM episode records the gravity compensation of each arm's chain in its statics ([#1096](https://github.com/Positronic-Robotics/positronic/pull/1096))
- GR00T arm action labels use the state ahead, and the gripper label uses its command ([#1055](https://github.com/Positronic-Robotics/positronic/pull/1055))
- GR00T fine-tuning keeps the normalization statistics of the base checkpoint ([#1056](https://github.com/Positronic-Robotics/positronic/pull/1056))
- The 3D view of an episode replay opens on a raised side view across the reach ([#1105](https://github.com/Positronic-Robotics/positronic/pull/1105))
- The replay charts of joint commands and joint deltas name each joint ([#1114](https://github.com/Positronic-Robotics/positronic/pull/1114))
- The stats sampler keeps running when a child process exits before its first CPU read ([#1118](https://github.com/Positronic-Robotics/positronic/pull/1118))

### Tests
- The probe child writes its pid file atomically ([#1093](https://github.com/Positronic-Robotics/positronic/pull/1093))
- The teleop camera tests drive the run until the image shows ([#1074](https://github.com/Positronic-Robotics/positronic/pull/1074)) ([#1094](https://github.com/Positronic-Robotics/positronic/pull/1094))

## [0.4.2] - 2026-10-27

This release shows the competition terms when a team enters, and `positronic eval run` with no `--eval` runs the eval that the public leaderboard ranks. It publishes `positronic-platform-client` 0.43.0, and `positronic` requires that version. `robosuite` moves to the new `scenes` extra, so the default install needs no C compiler. Code that imports the MuJoCo scene builder installs `positronic[scenes]`.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.43.0 |
| `positronic-evals` | 0.2.0 |
| `positronic-eval-vocabulary` | 0.6.0 |
| `positronic-model-server` | 0.3.1 |
| `positronic-wire` | 0.12.0 |

### Competition
- `competition-enter` prints the current version of the competition terms, their page, and the command that accepts that version. It reads the public route `GET /v1/competition.terms`, so the preview needs no API key ([#1051](https://github.com/Positronic-Robotics/positronic/pull/1051))
- `positronic eval run` with no `--eval` reads `rankings.list` and runs the eval of the public board, and prints its name. No public board, or public boards over more than one eval, refuse the run and ask for `--eval`. A private run (`--org`) still names its eval ([#1054](https://github.com/Positronic-Robotics/positronic/pull/1054))
- `serverless_eval.py` in the competition examples scores a policy image on a public MolmoSpaces eval with Nebius Serverless, with no local GPU. It deletes the endpoint, the job and the token secret when it ends ([#1031](https://github.com/Positronic-Robotics/positronic/pull/1031))

### Platform client
- An `image` endpoint can state `min_vram_gb`, the least GPU memory that the image needs. The platform gives the run the smallest GPU slice that holds it ([#1044](https://github.com/Positronic-Robotics/positronic/pull/1044))
- A plan or a task can state `scene_seed`. The platform then draws every random part of that task's scene from the seed alone ([#1048](https://github.com/Positronic-Robotics/positronic/pull/1048))

### Inference
- YAM reports and solves its poses at `gripper`, as every Franka arm does since 0.4.1. A policy that states no frame keeps the old YAM point ([#1032](https://github.com/Positronic-Robotics/positronic/pull/1032))
- The openpi subprocess client sends keepalive pings again, and a separate deadline bounds each inference ([#1047](https://github.com/Positronic-Robotics/positronic/pull/1047))
- The first `grip` sample of an episode on a real robot no longer carries the reading from the end of the previous episode ([#1035](https://github.com/Positronic-Robotics/positronic/pull/1035))
- `positro/openpi` builds on a `positro/openpi-base` that CI builds from a pinned commit of the openpi fork ([#1049](https://github.com/Positronic-Robotics/positronic/pull/1049))

### Datasets
- The rows of a LeRobot conversion are picklable, so a conversion with video or with a GR00T recipe runs with DataLoader workers ([#998](https://github.com/Positronic-Robotics/positronic/pull/998))
- Recording starts and orphan sweeps of rerun run one at a time across threads, so a build of recordings in many threads does not deadlock ([#1043](https://github.com/Positronic-Robotics/positronic/pull/1043))
- The episode viewer keeps one material per URDF visual when it tints the robot ([#1042](https://github.com/Positronic-Robotics/positronic/pull/1042))

### Install
- `robosuite` moves from the core dependencies to the `scenes` extra, and the MolmoSpaces install keeps `evdev` out. The install in the competition guide and the local MolmoSpaces eval guide needs no C compiler ([#1045](https://github.com/Positronic-Robotics/positronic/pull/1045))

### Docs
- The competition guide has a Quickstart with the commands of the six steps, and a table that says what goes in each placeholder ([#1053](https://github.com/Positronic-Robotics/positronic/pull/1053))
- The competition guide names only the example images that fit a submission, and lists the five example images where a reader looks for them ([#1041](https://github.com/Positronic-Robotics/positronic/pull/1041)) ([#1052](https://github.com/Positronic-Robotics/positronic/pull/1052))

## [0.4.1] - 2026-10-25

This release moves every Franka arm to the grip point `gripper`. A server that states its frame with `cfg.codecs.franka_hand_frame` must build that entry with 0.4.1 or later: in 0.4.0 the preset names the site `default`, and a 0.4.1 client refuses it. No workspace distribution changes, so the release publishes `positronic` only.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.41.2 |
| `positronic-evals` | 0.2.0 |
| `positronic-eval-vocabulary` | 0.6.0 |
| `positronic-model-server` | 0.3.1 |
| `positronic-wire` | 0.12.0 |

### Inference
- Every Franka arm reports `robot_state.ee_pose` at `gripper` and solves Cartesian commands there: the FR3, the MuJoCo sim, LIBERO, MolmoSpaces and RoboLab. The `default` site is gone ([#1021](https://github.com/Positronic-Robotics/positronic/pull/1021))
- `cfg.codecs.franka_hand_frame` is the Franka Hand point `F_T_EE` measured from `gripper`, and `cfg.codecs.panda_hand_frame` is the hand point of the sim panda. A server trained on poses at one of these points puts it in its stack ([#1021](https://github.com/Positronic-Robotics/positronic/pull/1021))
- A policy that states no `ee_frames` gets each pose at the legacy point of the rig, read from the rig's model, and the harness logs a warning. This fallback is temporary ([#1021](https://github.com/Positronic-Robotics/positronic/pull/1021))
- A version 1 `change_ee_frame` spec is refused as an unsupported version ([#1021](https://github.com/Positronic-Robotics/positronic/pull/1021))
- `FlipGrip(arms=...)` flips the grip of each named arm and publishes `flip_grip` version 2. `FlipGrip()` still publishes version 1 for one arm, and an older client refuses version 2 ([#1034](https://github.com/Positronic-Robotics/positronic/pull/1034))
- The published MolmoAct2 DROID image serves `droid_3cam`, which gives the model both exterior views. The `PIPELINE` build argument or `MOLMOACT2_PIPELINE` at run time selects `droid` for one exterior view ([#1037](https://github.com/Positronic-Robotics/positronic/pull/1037))

### Datasets
- `REAL_ROBOT_TRANSFORM` and `SIM_ROBOT_TRANSFORM` read a recording made before `gripper` and give each pose signal at `gripper`, from the model that the recording carries ([#1021](https://github.com/Positronic-Robotics/positronic/pull/1021))

### Simulation
- `env_server/protocol.py` defines the raw arm observation names `OBS_JOINT_POS`, `OBS_JOINT_VEL`, `OBS_EEF_POS`, `OBS_EEF_QUAT` and `OBS_GRIP`. ABC, LIBERO, MolmoSpaces and RoboLab read them from there ([#1034](https://github.com/Positronic-Robotics/positronic/pull/1034))

### Hardware
- The Franka driver reboots the control box once when Desk is in Programming mode, as for the other faults that only a reboot clears. The `franka` extra requires `positronic-franka` 0.12.0 or later ([#1023](https://github.com/Positronic-Robotics/positronic/pull/1023))

### Docs
- The competition guide says that a Mac or another ARM computer can build and submit a policy image. Only the local image test needs an amd64 Linux computer ([#1038](https://github.com/Positronic-Robotics/positronic/pull/1038))

## [0.4.0] - 2026-10-25

This release changes the platform API contract, and every `positronic` install older than 0.4.0 must upgrade to use the platform. A client from this release and the platform each refuse a version of the other that is too old. This release publishes `positronic-platform-client` 0.41.2, `positronic-evals` 0.2.0, `positronic-eval-vocabulary` 0.6.0 and `positronic-model-server` 0.3.1. `positronic-wire` 0.12.0 does not change, so the release skips it.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.41.2 |
| `positronic-evals` | 0.2.0 |
| `positronic-eval-vocabulary` | 0.6.0 |
| `positronic-model-server` | 0.3.1 |
| `positronic-wire` | 0.12.0 |

### Platform client
- Every request names the client version in the `X-Positronic-Client-Version` header. The platform refuses a client older than 0.40.0, and the refusal names the version to install ([#1024](https://github.com/Positronic-Robotics/positronic/pull/1024))
- The client refuses an answer from a platform that serves a contract older than 0.40.0, or that names no contract version in `X-Positronic-Platform-Version`. Before its first write, the client reads `auth.config` once and checks the version, so it sends no write to such a platform ([#1024](https://github.com/Positronic-Robotics/positronic/pull/1024))
- Each `catalog.tasks` entry lists the rig shapes the task runs on in `embodiments`, in place of the single `embodiment` string. `positronic eval catalog` prints the list. The platform refuses a plan that states its tasks when its `rig_shape` is not one of the `embodiments` of a task ([#1024](https://github.com/Positronic-Robotics/positronic/pull/1024))
- A submitted policy image has two deadlines in place of one shared 1800 s deadline. `IMAGE_FETCH_DEADLINE_S` (1800 s) bounds the VM boot and the image pull, from the start of the VM, and a miss is the platform's fault. `WARMUP_DEADLINE_S` (1800 s) bounds the server's start, from the end of the image pull to the first readiness answer. They replace `PROVISIONING_DEADLINE_S` in `platform_client.policy_container`. A large image no longer shortens the time its server gets to start ([#1028](https://github.com/Positronic-Robotics/positronic/pull/1028))
- `positronic account register` tells an account that already has a key to set `POSITRONIC_PLATFORM_API_KEY` to it, and says that `--rotate` stops the old key ([#989](https://github.com/Positronic-Robotics/positronic/pull/989))
- `platform-register` tells an account that already has a key to set `POSITRONIC_PLATFORM_API_KEY` to it, and says that `platform-register --rotate` stops the old key
- `competition-enter` shows what becomes public about the team and ends with `To join, run: competition-enter --yes`. It does not show the terms. The platform refuses the first submission until the team accepts the terms, and the refusal names `competition-enter --accept-terms=<version>` ([#989](https://github.com/Positronic-Robotics/positronic/pull/989))
- `positronic account register` and `platform-register` print one sign-in line. When the identity provider sends a link that carries the code, the line gives that link, so you type no code. The line also gives the time until the code expires ([#991](https://github.com/Positronic-Robotics/positronic/pull/991))
- When WorkOS signs the user in, the sign-in line of `positronic account register` and `platform-register` tells the user to look in the spam folder for the code mail. The competition guide names the sender, Physical AI Competition (`competition@phail.ai`) ([#1027](https://github.com/Positronic-Robotics/positronic/pull/1027))
- A submitted policy image gets one `1g.24gb` MIG slice of an RTX PRO 6000: 24192 MiB of memory and a quarter of the card's compute ([#996](https://github.com/Positronic-Robotics/positronic/pull/996))
- A plan can state `start_pose: abc_init`, the start pose of each YAM arm in the ABC sim. `abc_init` is a `yam` pose, and `droid_reset` is a `franka` pose ([#1033](https://github.com/Positronic-Robotics/positronic/pull/1033))

### Inference
- A remote model can end its run. The server composes the `end_command` codec with its action codec, and the client stack declares `end_on_field`. When a played element carries `end` (`complete` or `give_up`), the run ends at the next observation ([#1006](https://github.com/Positronic-Robotics/positronic/pull/1006))
- On Linux x86_64, the `molmoact2`, `lerobot` and `lerobot_0_3_3` extras install the CUDA 12.8 build of `torch` 2.7.1, which runs on Blackwell GPUs. This build needs NVIDIA driver 570 or newer. macOS, aarch64 and Windows keep the PyPI build ([#978](https://github.com/Positronic-Robotics/positronic/pull/978))
- The MolmoAct2 server does not start when it finds no CUDA GPU. Before, it served from the CPU, too slowly to act, and an eval scored 0 with no error. `--model.device_map=cpu` still runs it on the CPU ([#1014](https://github.com/Positronic-Robotics/positronic/pull/1014))
- The openpi server sends no keepalive pings to its subprocess. Before, a first inference that compiled for more than about 40 s closed the connection with `1011 keepalive ping timeout`, and the server exited during its warmup ([#1010](https://github.com/Positronic-Robotics/positronic/pull/1010))
- The Galaxea image uses FlashAttention 4 only on compute capability 9 and 10. On other cards, such as the RTX PRO 6000, its vision tower uses its own SDPA path. Before, every call failed there with `Operation creation failed` ([#1011](https://github.com/Positronic-Robotics/positronic/pull/1011))
- A model server stops a session preparation when its client leaves. A preparation that waits for an outside event, such as a person who presses Ready, watches `Model.preparation_cancelled` and raises `PreparationCancelled`. A model that waits for no outside event needs no change ([#1008](https://github.com/Positronic-Robotics/positronic/pull/1008))
- A rig, a recording and a pose policy state the frame of each pose signal in `ee_frames`: `{signal: {site, offset}}`, a site of the robot model and a transform from it. `ee_frames` replaces `control_frame` and `ee_frame`. No pose moves: every rig states site `default` with no offset. `REAL_ROBOT_TRANSFORM` and `SIM_ROBOT_TRANSFORM` read older recordings ([#1020](https://github.com/Positronic-Robotics/positronic/pull/1020))
- At the start of an episode, the harness compares the `ee_frames` of the policy with those of the rig. A policy observes only the pose signals that it states at the site the rig reports. The harness refuses a policy that names another site, and a policy that states frames on a rig that states none, such as Kinova. A GR00T checkpoint that records the old `ee_frame` key is refused ([#1020](https://github.com/Positronic-Robotics/positronic/pull/1020))
- `ChangeEEFrame` takes a site and a transform, and states the frame per key. Wire version 2 carries the site, and version 1 still decodes at `default` ([#1020](https://github.com/Positronic-Robotics/positronic/pull/1020))
- `TransformImages` replaces `RestrictImageSize`. It takes explicit dimensions and a `ResizeMode`: `BOUND` shrinks within the bounds, `PAD` fits and pads to the exact size, and `STRETCH` resizes to the exact size. `StateObservationCodec` and `SelectObservationFields` replace `ObservationCodec`, `PackFields` replaces `PackObservationFields`, and `SplitActionChunk` replaces `UnpackActionChunk`. A remote codec of an older version still decodes. Server metadata does not carry `image_sizes` ([#975](https://github.com/Positronic-Robotics/positronic/pull/975))
- `RemotePolicy.meta()` opens no session and returns only `type: remote`. Each run records the server metadata in the episode, under the same keys. `positronic eval run` calls `wait_for_server()` before the sweep, so a wrong stack or a refused session parameter fails at the first episode ([#1008](https://github.com/Positronic-Robotics/positronic/pull/1008))

### Evaluation
- `positronic eval run --eval=<public eval> --output_dir=<dir>` labels the episodes that the run records and prints their score. It uses the same `positronic_evals` labelers and metric as the platform. Episodes from an earlier run in the same directory do not count ([#999](https://github.com/Positronic-Robotics/positronic/pull/999))
- A run with `--output_dir` on an install without the telemetry extra logs one warning line with the reason, and no traceback ([#999](https://github.com/Positronic-Robotics/positronic/pull/999))
- The static data of an eval episode names only the joint and pose signals that the episode records. Before, an episode with joint commands named `robot_command.pose`, which it does not record ([#1004](https://github.com/Positronic-Robotics/positronic/pull/1004))
- `abc.yam_bimanual` runs the 29 ABC tasks that have a success evaluator, and `abc.yam_bimanual_multitask` the five tasks of the ABC multi-task sim policy. Each task runs 20 trials on the seeds of the ABC sim eval, and a run ranks on the mean of its task success rates. The `abc_label` labeler ends a trial on its recorded verdict ([#1019](https://github.com/Positronic-Robotics/positronic/pull/1019))
- The harness records each instruction that the policy gets as the signal `eval.instruction`, at the first observation and at each change ([#786](https://github.com/Positronic-Robotics/positronic/pull/786))

### Simulation
- `positronic eval run --eval=.sim.amazon_abc.all_tasks` runs a policy against ABC, the MuJoCo sim of the bimanual i2rt YAM: 33 tasks, 29 of them scored. `--eval.task` takes a task name, an alias, a prompt or a list. The ABC server runs in its own interpreter, at a pinned ABC commit ([#786](https://github.com/Positronic-Robotics/positronic/pull/786))
- The MolmoSpaces server reports the end-effector pose relative to the arm base `fr3_link0`, as the real FR3 does. Before, `robot_state.ee_pose` was 0.58 m too high, and a `CartesianPosition` command moved the hand 0.58 m too low ([#972](https://github.com/Positronic-Robotics/positronic/pull/972))
- The MolmoSpaces `benchmarks` eval takes `episode_paths`: episodes from several benchmarks, each as `<suite>/<scene_dataset>/<task_config>/<benchmark>/<episode index>`, run in list order ([#992](https://github.com/Positronic-Robotics/positronic/pull/992))
- The MolmoSpaces eval reports the hand pose at the FR3 tool point, 103.4 mm from the flange, as the real FR3 does. Before, the pose was 51.6 mm further out and turned 45 deg about the approach axis. A Cartesian delta command at `default` works in the MolmoSpaces and RoboLab evals. Before, it failed on the first step ([#994](https://github.com/Positronic-Robotics/positronic/pull/994))
- Two env server launchers on one computer do not get the same port. `serve_subprocess` holds a lock on its port until the launcher exits. Before, two evals could connect to one server, and one of them failed ([#1000](https://github.com/Positronic-Robotics/positronic/pull/1000))
- `DROID_EE_FRAME` is at the flange, where DROID records `cartesian_position`. Before, it was at RoboLab's `eef_frame`, 18.17 mm along the flange axis and turned 90 deg about it. RoboLab's own frame is `ROBOLAB_EE_FRAME` ([#1007](https://github.com/Positronic-Robotics/positronic/pull/1007))
- The bundled sim panda names its flange: a `link8` in `panda.urdf` and a `flange` site in the MuJoCo models. No reported or solved pose changes ([#995](https://github.com/Positronic-Robotics/positronic/pull/995))
- Every bundled Franka model names its grip point `gripper`. The FR3 + 2F-85 site `gripper_grasp_site` is now `gripper` ([#1013](https://github.com/Positronic-Robotics/positronic/pull/1013))

### Hardware
- The Franka driver with `manage_desk=True` starts when Desk or libfranka refuses the start, and streams the reason as an error in place of the arm state. A recover call connects again. It reboots the control box one time when only a reboot clears the failure. `reboot_on_safety_error` is removed from `franka.Robot` and `cfg.hardware.roboarm.franka` ([#976](https://github.com/Positronic-Robotics/positronic/pull/976))
- `DLSIKSolverWithLimits` solves one bounded, damped problem per command, as `positronic-franka` 0.9.0 does. Each joint stays within the model limits and within 0.5 rad of the current joints, and a move near a singular pose is damped. The `franka` extra requires `positronic-franka` 0.9.0 ([#980](https://github.com/Positronic-Robotics/positronic/pull/980))
- The SO-101 and YAM data collection configs `so101cfg` and `yamcfg` are overrides of one `arm_as_gripper` config, which uses the arm driver as the gripper too ([#987](https://github.com/Positronic-Robotics/positronic/pull/987))
- A fault of the Robotiq gripper, the Franka arm or the YAM arm does not end the run. The driver puts a `pimm.SignalError` on the device signal, refuses each move, and keeps the error until a ready or recover call repairs the device ([#993](https://github.com/Positronic-Robotics/positronic/pull/993))
- `Impedance` has a `frame`: the point where the Cartesian stiffness acts, from the receiver's control frame. It defaults to identity, so no behaviour changes. The Franka driver refuses a frame that is not identity ([#1016](https://github.com/Positronic-Robotics/positronic/pull/1016))
- `bundled_yam_model()` carries the i2rt YAM URDF and its visual meshes, with the `default` frame, as the bundled Franka and panda models do. The YAM driver publishes it as its robot metadata, so the 3D viewer and offline IK show and solve the YAM arm ([#1018](https://github.com/Positronic-Robotics/positronic/pull/1018))
- The YAM driver keeps each joint target inside the limits that the i2rt chain reports, less 0.15 rad. Before, a joint 3 target above 3.29 rad moved the arm to the chain limit, 0.1 rad from the point where the chain stops and the motors release the arm ([#1026](https://github.com/Positronic-Robotics/positronic/pull/1026))

### Datasets
- With no layout, a `positronic-server` replay shows the cameras and the 3D view in one grid, with the charts of each arm in a column on its right. A robot with more than one arm shows the charts of each arm as a tab. The Other group holds each signal that no chart plots ([#877](https://github.com/Positronic-Robotics/positronic/pull/877))

### Docs
- The policy image guides state the 24 GB slice. A memory setting that is a fraction of the GPU, such as `XLA_PYTHON_CLIENT_MEM_FRACTION`, is a fraction of the 24 GB ([#996](https://github.com/Positronic-Robotics/positronic/pull/996))
- `docs/local-molmospaces-eval.md` takes you from a clean machine to a local score on `molmo.franka_pick_mini_smoke` and `molmo.franka_pick_mini`: the install, the asset variables, a policy server, the eval command and the dataset viewer ([#999](https://github.com/Positronic-Robotics/positronic/pull/999))
- `docs/local-molmospaces-eval.md` asks for about 80 GB of free disk and lists each part. Before, it asked for 40 GB, which does not hold one run ([#1025](https://github.com/Positronic-Robotics/positronic/pull/1025))
- The GPU descriptions state compute capability 12.0 (sm_120) of the RTX PRO 6000, the PyTorch build to install (CUDA 12.8 or newer), and a command that lists the architectures of the torch in an image ([#1012](https://github.com/Positronic-Robotics/positronic/pull/1012))
- The competition guide lists a C compiler in the requirements. The install builds `evdev` from source ([#999](https://github.com/Positronic-Robotics/positronic/pull/999))
- The competition guide installs `positronic` from the `main` branch, says that the sign-in link expires in 5 minutes, and tells a coding agent to run the register command in the background ([#991](https://github.com/Positronic-Robotics/positronic/pull/991))
- The competition guide registers with `positronic account register`, which saves the key on the computer ([#988](https://github.com/Positronic-Robotics/positronic/pull/988))
- The competition guide links point at `https://competition.phail.ai` ([#986](https://github.com/Positronic-Robotics/positronic/pull/986))

Full list: [v0.3.1...v0.4.0](https://github.com/Positronic-Robotics/positronic/compare/v0.3.1...v0.4.0)

## [0.3.1] - 2026-10-20

This release publishes `positronic-model-server` 0.2.3. The other distributions keep their 0.3.0 versions.

| Distribution | Version |
|---|---|
| `positronic-platform-client` | 0.37.1 |
| `positronic-evals` | 0.1.0 |
| `positronic-eval-vocabulary` | 0.4.0 |
| `positronic-wire` | 0.12.0 |
| `positronic-model-server` | 0.2.3 |

### Platform client
- `competition-enter` reads the key and the platform that `positronic account register` saves, after the environment, as every `positronic` command does. The checkout examples `submit_sample.py`, `walkthrough.py` and `standings.py` read them in the same order ([#979](https://github.com/Positronic-Robotics/positronic/pull/979))
- `competition-enter --accept-terms <version>` accepts the version of the competition terms that the team approved, before the first submission ([#968](https://github.com/Positronic-Robotics/positronic/pull/968))
- `docker/test_policy_image.sh` tests a policy image with one script, and the competition guide puts the image build in its main steps ([#956](https://github.com/Positronic-Robotics/positronic/pull/956))

### Inference
- Chunked inference replans after a robot error by default. A component description with no version asks for the latest version that the client supports, and `positronic-model-server` 0.2.3 writes that by default ([#963](https://github.com/Positronic-Robotics/positronic/pull/963))
- `RestrictImageSize(resample=Resample.AREA)` scales frames with OpenCV `INTER_AREA` ([#948](https://github.com/Positronic-Robotics/positronic/pull/948))
- FLUX 3 Action keeps its text encoder on the CPU until the DiT is packed, so it loads on a 32 GB GPU ([#967](https://github.com/Positronic-Robotics/positronic/pull/967))
- The OpenPI server converts LIBERO units, apart from the command decoding ([#906](https://github.com/Positronic-Robotics/positronic/pull/906))

### Hardware
- `positronic-franka` moves from the `hardware` extra to a new `franka` extra, which requires 0.8.1 or later. A Franka station installs `positronic[hardware,franka]` ([#771](https://github.com/Positronic-Robotics/positronic/pull/771), [#973](https://github.com/Positronic-Robotics/positronic/pull/973))
- `positronic[hardware]` installs on aarch64 Jetson stations, with the ZED SDK 5.4 `pyzed` wheels ([#771](https://github.com/Positronic-Robotics/positronic/pull/771))
- The Franka arm reads AVAILABLE after a fault clear that a caller asked for ([#974](https://github.com/Positronic-Robotics/positronic/pull/974))
- The Desk step of a recover call takes Desk control again when Desk dropped the run's token, and names the login that holds control ([#973](https://github.com/Positronic-Robotics/positronic/pull/973))

### Datasets
- An episode recording keeps every frame of a stored video. `positronic-server` moves its recording cache key to `v3`, so it does not serve a recording from an earlier build ([#977](https://github.com/Positronic-Robotics/positronic/pull/977))

Full list: [v0.3.0...v0.3.1](https://github.com/Positronic-Robotics/positronic/compare/v0.3.0...v0.3.1)

## [0.3.0] - 2026-10-17

This release publishes five more distributions to PyPI beside `positronic`. A `positronic` install pulls each one at the exact version it pins.

| Distribution | Version | Contents |
|---|---|---|
| `positronic-platform-client` | 0.37.1 | The platform wire contract and `platform-register` |
| `positronic-evals` | 0.1.0 | The public eval definitions, labelers and scoring |
| `positronic-eval-vocabulary` | 0.4.0 | The words an attended rollout records |
| `positronic-wire` | 0.12.0 | The client side of the websocket and gRPC inference wires |
| `positronic-model-server` | 0.2.2 | The lightweight model-serving primitives |

### Evaluation
- `positronic eval run` with first-class `Task` and `Eval`, a full suite sweep in one run, and seeded sim trials ([#420](https://github.com/Positronic-Robotics/positronic/pull/420), [#462](https://github.com/Positronic-Robotics/positronic/pull/462), [#428](https://github.com/Positronic-Robotics/positronic/pull/428))
- Remote env-server boundary, with LIBERO, RoboLab and MolmoSpaces behind it ([#450](https://github.com/Positronic-Robotics/positronic/pull/450), [#452](https://github.com/Positronic-Robotics/positronic/pull/452), [#469](https://github.com/Positronic-Robotics/positronic/pull/469), [#504](https://github.com/Positronic-Robotics/positronic/pull/504))
- The edit layer: post-hoc review writes `edits.jsonl` as a view over immutable recordings ([#430](https://github.com/Positronic-Robotics/positronic/pull/430), [#431](https://github.com/Positronic-Robotics/positronic/pull/431), [#899](https://github.com/Positronic-Robotics/positronic/pull/899))
- A browser station console, `positronic-inference web`, with between-episode jog teleop ([#460](https://github.com/Positronic-Robotics/positronic/pull/460), [#463](https://github.com/Positronic-Robotics/positronic/pull/463), [#847](https://github.com/Positronic-Robotics/positronic/pull/847))
- A policy can end its episode, and a plan can state the start pose and sample its trials ([#926](https://github.com/Positronic-Robotics/positronic/pull/926), [#856](https://github.com/Positronic-Robotics/positronic/pull/856), [#868](https://github.com/Positronic-Robotics/positronic/pull/868))

### Inference
- Policies emit timestamped action chunks, and every command channel carries a trajectory ([#393](https://github.com/Positronic-Robotics/positronic/pull/393), [#523](https://github.com/Positronic-Robotics/positronic/pull/523))
- Policies are composable runs of processors ([#652](https://github.com/Positronic-Robotics/positronic/pull/652), [#830](https://github.com/Positronic-Robotics/positronic/pull/830))
- A gRPC wire beside the websocket, a Unix-socket wire, and a `roboarena` wire ([#728](https://github.com/Positronic-Robotics/positronic/pull/728), [#735](https://github.com/Positronic-Robotics/positronic/pull/735), [#787](https://github.com/Positronic-Robotics/positronic/pull/787))
- `RTCSchedule` asks for the next chunk while the current chunk runs, and chunk timing is configurable ([#825](https://github.com/Positronic-Robotics/positronic/pull/825), [#947](https://github.com/Positronic-Robotics/positronic/pull/947))
- Each server serves one checkpoint in the EE frame it declares, and warms at load ([#485](https://github.com/Positronic-Robotics/positronic/pull/485), [#816](https://github.com/Positronic-Robotics/positronic/pull/816), [#754](https://github.com/Positronic-Robotics/positronic/pull/754))
- A direct-API VLM/LLM robot policy ([#781](https://github.com/Positronic-Robotics/positronic/pull/781))

### Vendors and serving images
- MolmoAct2 DROID and MolmoAct2-BimanualYAM ([#453](https://github.com/Positronic-Robotics/positronic/pull/453), [#806](https://github.com/Positronic-Robotics/positronic/pull/806))
- GR00T N1.7 DROID, served in its native environment ([#733](https://github.com/Positronic-Robotics/positronic/pull/733), [#902](https://github.com/Positronic-Robotics/positronic/pull/902))
- Public reference serving images for pi0.5 DROID, GR00T N1.7 DROID, MolmoAct2 DROID, FLUX 3 Action DROID and Cosmos3-Nano DROID, published from CI with the weights inside ([#852](https://github.com/Positronic-Robotics/positronic/pull/852), [#832](https://github.com/Positronic-Robotics/positronic/pull/832), [#835](https://github.com/Positronic-Robotics/positronic/pull/835), [#864](https://github.com/Positronic-Robotics/positronic/pull/864))
- A recipe per model family to build and submit a policy image ([#777](https://github.com/Positronic-Robotics/positronic/pull/777), [#844](https://github.com/Positronic-Robotics/positronic/pull/844))

### Hardware
- i2rt YAM embodiment, with joint-target caps and a park at shutdown ([#501](https://github.com/Positronic-Robotics/positronic/pull/501), [#821](https://github.com/Positronic-Robotics/positronic/pull/821), [#783](https://github.com/Positronic-Robotics/positronic/pull/783))
- Driver-managed Franka Desk: brakes, FCI, `SafetyError` reboot recovery and the Desk self-test ([#471](https://github.com/Positronic-Robotics/positronic/pull/471), [#522](https://github.com/Positronic-Robotics/positronic/pull/522), [#888](https://github.com/Positronic-Robotics/positronic/pull/888))
- Franka joint commands are clamped to the arm's soft limits ([#884](https://github.com/Positronic-Robotics/positronic/pull/884))
- A lost ZED camera reopens, and the SDK reboots a camera it cannot find ([#829](https://github.com/Positronic-Robotics/positronic/pull/829), [#812](https://github.com/Positronic-Robotics/positronic/pull/812))
- The gripper convention is 0 = open, 1 = closed ([#466](https://github.com/Positronic-Robotics/positronic/pull/466))

### Platform client
- `positronic eval run --policy-image` submits a policy image to the platform, and `positronic eval status`, `list`, `cancel` and `catalog` read back what it did ([#601](https://github.com/Positronic-Robotics/positronic/pull/601), [#712](https://github.com/Positronic-Robotics/positronic/pull/712))
- `platform-register` signs in through the device flow that the platform's `auth.config` names, and waits 90 s on a register with no timeout ([#706](https://github.com/Positronic-Robotics/positronic/pull/706), [#959](https://github.com/Positronic-Robotics/positronic/pull/959), [#964](https://github.com/Positronic-Robotics/positronic/pull/964))
- The competition-enter command, and a guide for participants of the Physical AI Competition ([#919](https://github.com/Positronic-Robotics/positronic/pull/919), [#890](https://github.com/Positronic-Robotics/positronic/pull/890))
- `positronic account register` and `positronic account credits`, with billing organization discovery, prepaid credits and rig contracts ([#870](https://github.com/Positronic-Robotics/positronic/pull/870), [#871](https://github.com/Positronic-Robotics/positronic/pull/871), [#886](https://github.com/Positronic-Robotics/positronic/pull/886))

### Core
- `World` owns time through a virtual clock, and pimm has request/reply between control systems ([#413](https://github.com/Positronic-Robotics/positronic/pull/413), [#636](https://github.com/Positronic-Robotics/positronic/pull/636))
- Telemetry sidecars record wall-clock spans and machine stats beside the dataset ([#531](https://github.com/Positronic-Robotics/positronic/pull/531), [#811](https://github.com/Positronic-Robotics/positronic/pull/811))
- Immutable `Time` with named coordinate operations, and symmetric named timelines in datasets ([#838](https://github.com/Positronic-Robotics/positronic/pull/838), [#841](https://github.com/Positronic-Robotics/positronic/pull/841))
- The viewer renders under a prefix and exports static files one episode at a time ([#704](https://github.com/Positronic-Robotics/positronic/pull/704), [#932](https://github.com/Positronic-Robotics/positronic/pull/932))

Full list: [v0.2.1...v0.3.0](https://github.com/Positronic-Robotics/positronic/compare/v0.2.1...v0.3.0)

## [0.2.1] - 2026-04-01

### Fixes
- Fix PyPI installability: `openpi-client` moved from core dependency to optional `[openpi]` extra — resolves numpy version conflict with `rerun-sdk==0.30.0` that made `pip install positronic` fall back to 0.1.1
- DreamZero vendor now uses `positronic.utils.serialization` instead of `openpi_client.msgpack_numpy` (wire-compatible, same format)
- Default server port changed from 5000 to 8400

## [0.2.0] - 2026-03-31

Full pipeline and infrastructure for the [PhAIL](https://phail.ai) launch: real-robot evaluation of VLA models on commercial picking tasks with production metrics (UPH, completion rate, availability).

### PhAIL
- Evaluation harness with RUN/STOP/HOME directives and balanced multi-policy sampling ([#366](https://github.com/Positronic-Robotics/positronic/pull/366), [#370](https://github.com/Positronic-Robotics/positronic/pull/370), [#373](https://github.com/Positronic-Robotics/positronic/pull/373))
- Production visualization server with leaderboard, baselines, and per-object metric aggregation ([#338](https://github.com/Positronic-Robotics/positronic/pull/338), [#340](https://github.com/Positronic-Robotics/positronic/pull/340), [#376](https://github.com/Positronic-Robotics/positronic/pull/376))
- Dataset release pipeline with versioned public S3 layout and verification ([#376](https://github.com/Positronic-Robotics/positronic/pull/376))
- Unified eval configs with UPH and MTBF metrics ([#286](https://github.com/Positronic-Robotics/positronic/pull/286))
- Per-machine Docker Compose configs for multi-robot deployment ([#344](https://github.com/Positronic-Robotics/positronic/pull/344), [#356](https://github.com/Positronic-Robotics/positronic/pull/356))

### Vendors
- **LeRobot 0.4.x** (SmolVLA, ACT, Diffusion) – full training and inference ([#328](https://github.com/Positronic-Robotics/positronic/pull/328))
- **DreamZero** (NVIDIA 14B World Action Model) – inference, LoRA fine-tuning, wan2.1/wan2.2 backbones ([#326](https://github.com/Positronic-Robotics/positronic/pull/326), [#333](https://github.com/Positronic-Robotics/positronic/pull/333), [#369](https://github.com/Positronic-Robotics/positronic/pull/369)). *Work in progress.*
- GR00T N1.6 update with 6D rotation representation ([#266](https://github.com/Positronic-Robotics/positronic/pull/266), [#268](https://github.com/Positronic-Robotics/positronic/pull/268))
- Refactored vendor-specific code into `positronic/vendors/` modules ([#278](https://github.com/Positronic-Robotics/positronic/pull/278), [#288](https://github.com/Positronic-Robotics/positronic/pull/288))
- Extracted `VendorServer` base class with startup warmup and dynamic checkpoint loading ([#259](https://github.com/Positronic-Robotics/positronic/pull/259), [#330](https://github.com/Positronic-Robotics/positronic/pull/330), [#352](https://github.com/Positronic-Robotics/positronic/pull/352))

### Codecs & Inference
- Composable `Codec` with `|` and `&` operators ([#307](https://github.com/Positronic-Robotics/positronic/pull/307), [#312](https://github.com/Positronic-Robotics/positronic/pull/312))
- Client-side codecs decoupled from inference servers ([#313](https://github.com/Positronic-Robotics/positronic/pull/313))
- Trajectory-based codec variants for data conversion ([#296](https://github.com/Positronic-Robotics/positronic/pull/296))
- Offboard inference server and remote policy ([#246](https://github.com/Positronic-Robotics/positronic/pull/246), [#265](https://github.com/Positronic-Robotics/positronic/pull/265))
- Status-based WebSocket protocol for model loading ([#283](https://github.com/Positronic-Robotics/positronic/pull/283))
- Policy refactored to return action chunks with delegated buffering ([#254](https://github.com/Positronic-Robotics/positronic/pull/254))
- Joint-space targets from recorded EE targets via IK ([#347](https://github.com/Positronic-Robotics/positronic/pull/347))

### Dataset
- Remote dataset server and client for HTTP-based access ([#269](https://github.com/Positronic-Robotics/positronic/pull/269))
- Public dataset access via `positronic-public` S3 bucket ([#270](https://github.com/Positronic-Robotics/positronic/pull/270))
- Dataset quality signals and episode filtering ([#322](https://github.com/Positronic-Robotics/positronic/pull/322))
- `diff`, `norm`, and scalar aggregators for signal transforms ([#323](https://github.com/Positronic-Robotics/positronic/pull/323))
- Generalized migration tool to work with any `Dataset` source ([#376](https://github.com/Positronic-Robotics/positronic/pull/376))
- Lazy evaluation for episode transforms ([#272](https://github.com/Positronic-Robotics/positronic/pull/272))
- Dataset configs refactored into `cfg/ds/` with public/internal separation ([#277](https://github.com/Positronic-Robotics/positronic/pull/277))
- Mark unfinished episodes and ignore them on reading ([#250](https://github.com/Positronic-Robotics/positronic/pull/250))

### Visualization
- 3D trajectory visualization with URDF robot model in Rerun viewer ([#318](https://github.com/Positronic-Robotics/positronic/pull/318), [#362](https://github.com/Positronic-Robotics/positronic/pull/362))
- Filtered episode navigation and URL-based time seek ([#325](https://github.com/Positronic-Robotics/positronic/pull/325), [#332](https://github.com/Positronic-Robotics/positronic/pull/332))
- Optimized RRD generation: AssetVideo, send_columns, fixed O(N²) trajectory trail ([#320](https://github.com/Positronic-Robotics/positronic/pull/320), [#321](https://github.com/Positronic-Robotics/positronic/pull/321))
- `RecordingCodec` for rerun-based inference introspection ([#310](https://github.com/Positronic-Robotics/positronic/pull/310))

### Hardware
- Make Franka `Robot` picklable by deferring connection ([#360](https://github.com/Positronic-Robotics/positronic/pull/360))
- Explicit `Recover` command for robot error recovery ([#308](https://github.com/Positronic-Robotics/positronic/pull/308))
- Franka driver upgrade with `ee_wrench` capabilities

### Infrastructure
- Extracted `pos3` S3 library to a separate package
- `lerobot` made an optional dependency ([#324](https://github.com/Positronic-Robotics/positronic/pull/324))
- Packaging CI check for missing data files ([#358](https://github.com/Positronic-Robotics/positronic/pull/358))
- Parameterized Docker image tags for parallel branch workflows ([#329](https://github.com/Positronic-Robotics/positronic/pull/329))

## [0.1.1] - 2025-10-07

This release is focused on addressing bugs and subtle inaccuracies of v0.1.0. With it, the end-to-end workflow as described in [README.md](README.md) is working.

### Added
- Observer system to MujocoSim for computing simulation metrics ([#158](https://github.com/Positronic-Robotics/positronic/pull/158))
- `DsPlayerAgent` to replay datasets with `replay_record.py` script ([#155](https://github.com/Positronic-Robotics/positronic/pull/155))
- Movement sensitivity parameter for controller input ([#152](https://github.com/Positronic-Robotics/positronic/pull/152))
- Discord webhook integration for merged PR announcements ([#153](https://github.com/Positronic-Robotics/positronic/pull/153))

### Changed
- `InferenceCommand` class to manage inference lifecycle ([#149](https://github.com/Positronic-Robotics/positronic/pull/149))
- Split `positronic.dataset.transforms` into several submodules for better organization ([#157](https://github.com/Positronic-Robotics/positronic/pull/157))
- Refactored `RelativeTargetPositionAction` to use `robot_state.ee_pose` for position and quaternion inputs, removing the `RelativeRobotPositionAction` class ([#166](https://github.com/Positronic-Robotics/positronic/pull/166))
- Updated dataset transforms and policy wiring to align with LeRobot updates ([#164](https://github.com/Positronic-Robotics/positronic/pull/164))
- Encode state in inference consistently to data collection for E2E workflow ([#166](https://github.com/Positronic-Robotics/positronic/pull/166))
- Enabled true streaming of episode RRD data over FastAPI ([#160](https://github.com/Positronic-Robotics/positronic/pull/160))
- Enhanced WebXR iPhone HUD button behavior with toggle states ([#151](https://github.com/Positronic-Robotics/positronic/pull/151))
- Bundled rerun viewer assets locally and updated episode template to self-host the iframe ([#150](https://github.com/Positronic-Robotics/positronic/pull/150))
- Improved GUI camera initialization and WebXR host discovery ([#148](https://github.com/Positronic-Robotics/positronic/pull/148))
- Formalized contribution guidelines and updated workflow checks ([#156](https://github.com/Positronic-Robotics/positronic/pull/156))
- Updated action configuration approach ([#164](https://github.com/Positronic-Robotics/positronic/pull/164))

### Fixed
- Fixed bug where simulator data reported the same values across episode ([#162](https://github.com/Positronic-Robotics/positronic/pull/162))
- Home directory resolution (~) support to LocalDataset and LocalDatasetWriter ([#154](https://github.com/Positronic-Robotics/positronic/pull/154))
- Fixed inference reset issues in MujocoSim ([#158](https://github.com/Positronic-Robotics/positronic/pull/158))
- Fixed wrong feature name in observation encoder ([#164](https://github.com/Positronic-Robotics/positronic/pull/164))
- Fixed wrong image resizing call ([#164](https://github.com/Positronic-Robotics/positronic/pull/164))
- Fixed bug in ActionDecoder implementations ([#164](https://github.com/Positronic-Robotics/positronic/pull/164))
- Fixed case where signals are empty in Episode duration property ([#165](https://github.com/Positronic-Robotics/positronic/pull/165))
- Fixed formatting and lint errors ([#159](https://github.com/Positronic-Robotics/positronic/pull/159))
- Fixed bug when mujoco state was written at the end of episode instead of at the beginning ([#155](https://github.com/Positronic-Robotics/positronic/pull/155))
- Reset method to PI0RemotePolicy class ([#149](https://github.com/Positronic-Robotics/positronic/pull/149))

### Improved
- Raised clear error when dataset path is wrong ([#163](https://github.com/Positronic-Robotics/positronic/pull/163))
- Removed excessive FPS logging in MujocoCamera ([#167](https://github.com/Positronic-Robotics/positronic/pull/167), [#165](https://github.com/Positronic-Robotics/positronic/pull/165))
- Inference script now reports meta information and success metrics for simulation tasks ([#161](https://github.com/Positronic-Robotics/positronic/pull/161))
- Added utility for exporting transformed datasets to disk ([#164](https://github.com/Positronic-Robotics/positronic/pull/164))
- Introduced `KeyFuncEpisodeTransform` to simplify creating EpisodeTransforms ([#164](https://github.com/Positronic-Robotics/positronic/pull/164))
- EpisodeWriter now aborts when context is exited with exception ([#164](https://github.com/Positronic-Robotics/positronic/pull/164))
- Increased queue size of Inference.command receiver to avoid drops of reset command ([#158](https://github.com/Positronic-Robotics/positronic/pull/158))
- Device detection function for inference ([#149](https://github.com/Positronic-Robotics/positronic/pull/149))

## [0.1.0] - 2025-09-25

Initial release.
