# DAgger rounds on a rig

The round driver, `run` in [`rounds.py`](rounds.py), runs DAgger (dataset aggregation) rounds. Its config gives a rig
with its teleoperator, a series of tasks and a model. In simulation, `mujoco_lift_cube` (on CPU) and
`robolab_banana_in_bowl` (on a GPU host) in [`cfg/dagger.py`](../cfg/dagger.py) give them. This document names each part
that a real rig gives in place of the simulation parts, and where each part plugs in.
[A rehearsal in simulation](#a-rehearsal-in-simulation) runs `mujoco_lift_cube` with a person as the teleoperator.

## What stays the same

On a real rig, these parts do not change:

- `run` and its four steps: Collect, Extract, Train and Run again. Its folders, and its checks of the tasks and of the
  licenses, stay.
- `RoundZeroPolicy`, the policy of round 0. At each step it commands the joints and the grip of each arm that the rig
  measured at the first step.
- `Takeover` ([`takeover.py`](takeover.py)), the policy that runs the policy and the teleoperator and gives the rig the
  commands of one of them. The harness ([`policy/harness.py`](../policy/harness.py)) records the outputs of each step,
  and the step number `harness.step`.
- The DAgger reader, `DaggerDataset` ([`reader.py`](reader.py)). It finds the samples of a step by
  `harness.step`. So a rig with a wall clock gives training episodes in the same form as a simulator.
- `write_training_data` ([`training_data.py`](training_data.py)), `ModelCommands`, and the LeRobot ACT commands of
  `lerobot_act` ([`vendors/lerobot_0_3_3`](../vendors/lerobot_0_3_3/README.md)).
- The remote policy, `RemotePolicy`, which drives the Collect step of each round after round 0.

## The parts of a rig

| Part | Where it plugs in | In positronic |
|---|---|---|
| [The arm drivers](#the-arm-drivers) | `Embodiment` ([`eval/__init__.py`](../eval/__init__.py)) | Yes |
| [The gripper drivers](#the-gripper-drivers) | `Embodiment` | Yes |
| [The camera drivers](#the-camera-drivers) | `Embodiment` | Yes |
| [The teleop device](#the-teleop-device) | `Teleoperator` ([`teleoperator.py`](teleoperator.py)), in `Rig.station` | Yes: the teleop service in a takeover session |
| [The rig operator](#the-rig-operator) | The `scene` prepare handler and the `done` signal of the harness | Yes: `RigOperatorKeys` |
| [The tasks](#the-tasks) | `tasks` of `run`, as `Task` ([`eval/__init__.py`](../eval/__init__.py)) | Yes: `bottles` of the yambox rig |
| [The host of the trainer and of the policy server](#the-host-of-the-trainer-and-of-the-policy-server) | `model` and `trainer` of `run`, as `ModelCommands` and `Trainer` ([`rounds.py`](rounds.py)) | Yes: the server on the host of the round driver, and the trainer there or on a Nebius GPU VM |
| [The `Rig`](#the-rig) | `rig` of `run`, as `Rig` ([`rounds.py`](rounds.py)) | Yes: `HardwareRig`, and `yambox_rig` of the yambox rig |
| [The identities and the licenses](#the-identities-and-the-licenses) | `meta()` of each source, and `inference.policy` in the record | In part |

### The arm drivers

- **Where it plugs in.** The harness drives the rig through an `Embodiment`. An arm driver is a `pimm.ControlSystem` in
  `Embodiment.control_systems`. It takes the commands on `robot_command.<arm>`, by the names of `keys.arm_channel`. A
  rig with one arm uses the bare names, such as `robot_command`.
- **The `Embodiment`.** The rig puts the signals of each driver in `Embodiment.observations` and
  `Embodiment.commands`, and the frames and the pose signals in `Embodiment.static_meta`.
  [`cfg/embodiment.py`](../cfg/embodiment.py) makes the `Embodiment` of each rig of positronic, for example
  `yam_bimanual`. `remote_embodiment` in [`simulator/env_server/proxy.py`](../simulator/env_server/proxy.py) makes the
  `Embodiment` of a simulated rig in the same form.
- **What it gives.** `RoundZeroPolicy` needs the joints, `robot_state.<arm>.q`. The codec `ee` of `lerobot_act`
  needs the pose, `robot_state.ee_pose`. `ee` is for one arm. The codec `ee_bimanual` is for the two-arm YAM. It needs
  the pose and the grip of each arm, `robot_state.<arm>.ee_pose` and `grip.<arm>`.
- **What it takes.** `RoundZeroPolicy` sends a `JointPosition`. `lerobot_act` learns the label `robot_command.pose`, or
  `robot_command.<arm>.pose` of each arm with `ee_bimanual`.
  So the teleop device sends a `CartesianPosition`, and ACT sends one too. Each arm takes both kinds of command.
- **Pose commands.** The harness refuses a pose command whose frame neither the policy nor the teleoperator states. The
  rig states its frames in `Embodiment.static_meta`, with `ee_frames_entry`
  ([`drivers/roboarm/models.py`](../drivers/roboarm/models.py)). `lerobot_act` states its frame at the site `gripper`.
  So the rig states its frames at `gripper`.
- **Errors.** An arm that can hold an error gives a handler in `Embodiment.ready_handlers`. The harness calls it
  before each episode.
- **In positronic.** The drivers [`roboarm/yam`](../drivers/roboarm/yam), [`roboarm/franka.py`](../drivers/roboarm/franka.py),
  [`roboarm/kinova`](../drivers/roboarm/kinova) and [`roboarm/so101`](../drivers/roboarm/so101).

### The gripper drivers

- **Where it plugs in.** A gripper driver gives the observation `grip.<arm>` and takes the command `target_grip.<arm>`.
  `RoundZeroPolicy` reads `grip.<arm>` at the first step.
- **In positronic.** The drivers in [`gripper`](../drivers/gripper), for example `dh.py` and `robotiq.py`.

### The camera drivers

- **Where it plugs in.** A camera driver gives the observation `image.<name>`. The codec `ee` of `lerobot_act` reads
  `image.wrist` and `image.exterior`. `ee_bimanual` reads `image.exterior`, `image.wrist_left` and `image.wrist_right`.
  So a rig gives its cameras these names, or the config gives a codec with the names of the rig.
- **In positronic.** The drivers in [`camera`](../drivers/camera), for example `zed.py`, `luxonis.py` and
  `linux_video.py`.

### The teleop device

In simulation, the scripted expert is the teleoperator, or a person in a rehearsal. The expert reads the ground truth
of the simulator on a receiver of its own. On a rig, a person is the teleoperator and gets no ground truth.

- **Where it plugs in.** `Teleoperator(console, license)` runs the console of the person, a policy. Each element of the
  console holds the commands and the press fields `take_over` and `hand_back`. A press field holds the time of the last
  press, so a new value is a new press. `license` is the license of the commands of the person
  ([The identities and the licenses](#the-identities-and-the-licenses)).
- **The console.** The teleop service ([`teleop`](../teleop/README.md)) is the console in a takeover session: a
  `RemotePolicy` that dials the service with `takeover=true` in the query. In such a session B is Take over and the
  stick is Hand back, and the episode ends at its time limit or at the `done` signal of the rig operator. The headset
  shows which source drives.
- **The presses.** Take over gives the rig to the teleoperator in the step of the press, and Hand back gives it back to
  the policy. The presses of the first element are not new, so the service sends a press in the second frame or later.
  While the teleoperator drives, a step with no new element gives the rig the commands of the newest element.
- **Pose commands.** The harness refuses a pose command whose frame no source states. The client stack of the service
  states the frame of each pose at `gripper` as the session opens, and `Takeover` puts the frames of both sources in
  one entry of the episode. The site is the site that the rig states, `gripper`.
- **The start of control.** At Take over, the rig gets the commands of the element of the press. While the policy
  drives, the service sends the pose of each arm that the frame request gives, and the grip that the rig got last.
  `Takeover` gives the teleoperator that grip as `control.grip.<arm>` (`CONTROL_GRIP`). So the arms do not jump at Take
  over, and a Take over during a grasp keeps the grasp. The service ignores A and X until Take over. After Take over
  each arm holds until the person turns its control on. The grip then holds until the trigger comes to it. At Hand back
  control of each arm goes off.
- **The step limit.** `Rig.step_limits` gives a `StepLimit` for each arm: the largest distance of a command from the
  measured state of the arm, in joints, position, rotation and grip. After a switch, the rig keeps the commands that
  it got last while the commands of the new driver are over the step limit of an arm. During the hold,
  `control.source` stays the source whose commands the rig keeps, and the log names the cause. So at Hand back in
  round 0 the arms hold, because `RoundZeroPolicy` commands the pose of the start of the episode. The person can take
  over again. A simulated rig has no step limit.
- **Round 0.** `Rig.round_0_driver` names the driver of the first step of round 0. A simulated rig with a scripted
  expert names the teleoperator, so the expert drives from the start and does not hand back. `HardwareRig` names the
  policy, because the teleop service starts each session with the policy as the driver. So on a rig the person presses
  Take over at the start of each episode of round 0, after the episode starts.
- **Sessions.** Each run of the console opens a session, so each episode opens one. The session waits for Ready on
  the headset before the episode starts, as in an eval. The service serves one session at a time.
- **In simulation.** `LiftCubeRig` takes a `Teleoperator` in place of a scripted expert, as `HardwareRig` takes it.
  Its world then runs on virtual time no faster than the wall clock: the `wall_paced` world of pimm
  ([`pimm/time.py`](../../pimm/time.py), `WallPacedClock`). Its `round_0_driver` is then the policy, so in round 0 the
  person takes over after the episode starts, as on a rig.

### The rig operator

The rig operator is a person at the rig. In simulation, the simulator does the work of this person.

- **The scene reset.** The rig operator resets the scene between episodes. The harness asks each handler that
  `Task.prepare_args` names before an episode, and starts the episode when each one answers. So the `scene` handler of
  the rig answers when the rig operator says that the scene is ready.
- **The start pose.** An `arm` prepare handler moves the arm to the start pose of an episode.
- **The end of an episode.** The rig operator can end an episode through the `done` signal of `wire_embodiment`
  ([`wire.py`](../wire.py)). A truthy `done` ends the episode, and its payload goes into the answer. So a payload with
  `eval_keys.SUCCESS` gives the success of the episode.
- **In positronic.** `RigOperatorKeys` in [`drivers/rig_operator.py`](../drivers/rig_operator.py) reads the keys of the
  rig operator in the terminal of the run. Its `scene` handler answers at `r`. Its `done` signal ends the episode at `s`
  with success, and at `f` with no success. The run needs a terminal: with no terminal, `RigOperatorKeys` stops the
  world.

### The tasks

- **Where it plugs in.** `run` takes a series of `Task`. Each episode takes the next task. A run stops with an error
  before the Collect step of a round that gets too few tasks.
- **A rig.** A task of a rig gives the instruction, the time limit, and the prepare arguments of the `scene` and of each
  arm.
- **The end of an episode.** An episode ends at the time limit of its task, at the `done` signal of the rig operator,
  or when the run of the policy ends. `RoundZeroPolicy` does not end its run. So each task of a rig sets
  `timeout_sec`, or the rig gives a `done` signal.
- **An error.** An error in an episode, such as a failed prepare handler, stops `run`. The round gets no Extract step.
  `run` refuses an output folder that has files, so a new run starts at round 0 in a new folder.
- **Success.** `run` counts the records with `eval.success`, which the harness writes from the payload of the `done`
  signal. This does not change the training data.

### The host of the trainer and of the policy server

- **Where it plugs in.** `ModelCommands` gives the commands of the converter, the trainer and the policy server as lists
  of arguments. `run` runs the policy server as a subprocess on its own host. The `trainer` of `run` runs the convert
  and the train commands.
- **The policy server.** `run` binds the server on `ModelCommands.host`, `localhost` by default (`host` of
  `lerobot_act`). So the policy server runs on the host of the round driver, and the harness of the rig reaches it
  there. The `server_python` of `lerobot_act` is the interpreter of the server. On the yambox rig, it is
  `.venv-lerobot/bin/python`, because the `yam` extra conflicts with `lerobot_0_3_3`.
- **The trainer on the host of the round driver.** `LocalTrainer`, the default, runs the convert and the train commands
  in the environment of the round driver with the `lerobot_0_3_3` extra
  ([LeRobot ACT](../vendors/lerobot_0_3_3/README.md)). That README names what the host needs.
- **The trainer on a GPU VM.** `PresignedTrainer` ([`presigned.py`](presigned.py)) trains each round on a Nebius GPU
  VM, through S3. The round driver and the job on the VM get presigned URLs for the objects of their rounds, and no key.
  [Train on a Nebius GPU VM](#train-on-a-nebius-gpu-vm) gives the steps.

#### Train on a Nebius GPU VM

Three hosts take part. The rig host runs the round driver. The key host holds the S3 key of the bucket, a Nebius CLI
profile and an ssh key. A GPU VM trains one round.

- **Each round.** The round driver puts the records of the round under `runs/<run>/round-<n>/episodes/`, and the
  training data and the convert and the train commands under `dataset/`. The key host sees the dataset and creates a
  preemptible VM. The job on the VM gets the training data, runs the commands, and puts the checkpoint under
  `checkpoints/`. The key host keeps the log of the job and deletes the VM. The round driver gets the checkpoint into the `checkpoint` folder
  of the round, and serves it in the next round.
- **A failure.** The key host gives each round up to `attempts` VMs. It deletes a VM after `hours` hours at the most,
  also when the job did not end. When no VM puts a checkpoint, it puts `checkpoints/failure.json`, and the round
  driver stops with its text.
- **The labels.** Each VM has the labels `run`, `kind=train`, `deadline` (the create time and `hours`),
  `max_restarts=0` and `token`, and the labels of `--vm.labels`. In the lab project, the watcher of the project deletes
  a VM with no deadline, and it sends its notices to the `lane` label. `token` is new for each VM. The key host deletes
  only a VM with its own `token`, because another key host can have a VM of the same name.
- **The image.** The job runs the image of `docker/Dockerfile.training` with
  `--build-arg EXTRAS='--extra lerobot_0_3_3 --no-dev'`. Its PyTorch is the CUDA 12.8 build, which has kernels for
  Blackwell GPUs. The VM pulls the image with the registry login of the key host.
- **The URLs.** The URLs of the round driver are valid for 7 days from the start of the key host. A file of URLs gives
  access to its objects until the URLs expire, so keep it from other users.

The steps:

1. On the key host, start the VMs of a run with a new name. Give the S3 key, the region and the endpoint in the AWS
   environment:

   ```bash
   uv run --locked python -m positronic.dagger.nebius --run=yambox-1 --rounds=3 --rig_urls=~/dagger/yambox-1.json \
     --vm.image=cr.uk-south1.nebius.cloud/<registry>/dagger-act:<tag> --vm.labels='{"lane": "sasha"}'
   ```

2. Copy the file of URLs, `~/dagger/yambox-1.json`, to the rig host.
3. On the rig host, run the round driver with the same number of rounds and `PresignedTrainer`. `yambox_bottles` has
   `PresignedTrainer`, and [`cfg/dagger.py`](../cfg/dagger.py) gives its command. For another config, add the trainer:

   ```bash
   uv run --locked --extra lerobot_0_3_3 python -m positronic.dagger <config> --rounds=3 \
     --trainer=@positronic.cfg.dagger.presigned_trainer --trainer.urls=~/dagger/yambox-1.json
   ```

### The `Rig`

`Rig` in [`rounds.py`](rounds.py) is the rig of the Collect step. `LiftCubeRig` in [`mujoco.py`](mujoco.py) runs
`MujocoSim` in the process, and `EnvServerRig` in [`env_server.py`](env_server.py) runs an env server.
`HardwareRig` in [`hardware.py`](hardware.py) is a real rig. It implements these members:

- **`station()`.** A context manager. It opens a `pimm.World`, on the system clock for a real rig, and gives a
  `Station`: the `Embodiment`, the `Teleoperator` ([The teleop device](#the-teleop-device)), the `done` signal of the
  rig operator, the `privileged` signals that the record keeps, and the control systems beside the embodiment, such as
  the rig operator. A real rig makes the `Embodiment` from the drivers, with `simulated=False`, and gives no
  `privileged` signals. `collect` in [`rounds.py`](rounds.py) runs `TaskDriver`
  ([`cli/eval/run.py`](../cli/eval/run.py)) on a `Harness` of the station, with `world.run`: the drivers each in a
  process of its own, and the rest in the process of the world. The DAgger reader keeps the observation keys of the
  `Embodiment` as the observation of a step. `RoundZeroPolicy` holds each arm channel of `Embodiment.commands` at its
  joints, and each grip channel at its `grip.<arm>` observation.
- **`step_limits`.** The step limit of each arm ([The teleop device](#the-teleop-device)).
- **`round_0_driver`.** The driver of the first step of round 0. A real rig names the policy.
- **The config.** A config of the rig goes beside `lift_cube_rig` in [`cfg/dagger.py`](../cfg/dagger.py). It gives
  the cameras, the factories of the drivers, the address of the teleop service, and the license of the teleoperator. A
  config makes each value once, and a pimm receiver connects to one emitter only. So `Rig.station` calls the
  factories of the drivers for each world, before the world starts: the world connects the signals when it starts. A
  `run.override` beside `mujoco_lift_cube` gives the rig, the tasks and the model. [`__main__.py`](__main__.py) names
  it.

`yambox_rig` in [`cfg/dagger.py`](../cfg/dagger.py) is the `HardwareRig` of the yambox rig: the two YAM arms and the
three ZED cameras of `yam_bimanual_yambox`, `RigOperatorKeys`, and the teleop service on the same machine, behind the
arms. Each arm has the step limit of the yambox rig of positronic-next: 0.05 rad of each joint, 0.02 m, 0.1 rad of
rotation and 0.2 of the grip. `yambox_bottles` gives the rig, the task `bottles` and two-arm ACT, which trains on a GPU
VM and serves in `.venv-lerobot`. `test_hardware.py` runs round 0 of a `HardwareRig` with fake arms, the teleop service
and a scripted headset.

### The identities and the licenses

Each source states its identity and its license in its `meta()`, or a remote source in its server metadata. The harness
writes the `meta()` of the `Takeover` under `inference.policy`. That is the `meta()` of the policy, with the `meta()` of
the teleoperator under `inference.policy.teleoperator`. The metadata of a remote server goes under
`inference.policy.server`.

| Source | Identity | License | On a rig |
|---|---|---|---|
| `policy` in round 0 | `RoundZeroPolicy.meta()`: `type` is `dagger_round_0` | `round_0_license` of the config of `run` | The same |
| `policy` after round 0 | The metadata of the ACT server: `type` is `act` | `--model.license`, from the `license` of `lerobot_act` | The same. The license depends on the training data and the backbone weights, so the owner of the records of the rig sets it |
| `teleoperator` | `Teleoperator.meta()`: `type` is `teleoperator`. The metadata of the teleop service goes under `inference.policy.teleoperator.server`: `type` is `teleop` | The `license` of `Teleoperator`, from the config of the rig | `Teleoperator` states no identity of the person |

In simulation, the scripted expert states the license that the config of the rig gives it: `license` of
`lift_cube_expert`, or `license` of `banana_in_bowl_expert`.

`run` takes `training_licenses`, the licenses that allow training. The DAgger reader drops each record in which a
source that drove or that a step used has a license that is not in that set, a missing license, or no metadata entry
([`license.py`](license.py)). `run` stops with an error before the first episode when `training_licenses` does not have
the license of the round 0 policy, of the model or of the teleoperator.

## A rehearsal in simulation

`mujoco_lift_cube_headset` in [`cfg/dagger.py`](../cfg/dagger.py) runs the rounds of `mujoco_lift_cube` with a person at
the teleop service as the teleoperator, in place of the scripted expert. A person rehearses Take over and Hand back with
it before a run on a rig.

1. In terminal 1, start the teleop service ([the teleop README](../teleop/README.md)). For a Meta Quest:

   ```bash
   uv run --locked positronic teleop
   ```

2. In terminal 2, from the root of the repository, start one episode of up to 120 s of world time:

   ```bash
   uv run --locked --extra lerobot_0_3_3 python -m positronic.dagger mujoco_lift_cube_headset \
     --output_dir=~/dagger/headset-1 --round_0_license=internal --rig.teleoperator.license=internal \
     --model.license=internal --training_licenses='["internal"]' --rounds=1 --episodes=1 --tasks.timeout_sec=120
   ```

3. Open the page that the banner of the service prints, in the browser of the headset.
4. Press B for Ready. The episode starts, and `RoundZeroPolicy` drives. Then take over, drive and hand back with the
   buttons of [DAgger takeovers](../teleop/README.md#dagger-takeovers).

- **The output folder.** `run` refuses a folder that has files. Give a new `--output_dir` for each run.
- **The view.** The headset shows the exterior camera, `image.exterior`. The person stands behind the arm
  (`OperatorPosition.BACK`).
- **The end.** The episode ends when the cube is up, or at `--tasks.timeout_sec` of world time.
- **The pace.** The world runs no faster than the wall clock. It runs slower when the host cannot render the two
  cameras of `lift_cube_rig` at that pace. On a host with 48 CPU cores, no GPU and a load of about 130, 3 s of world
  time took 29 s of wall time. EGL rendered on the CPU there (`MUJOCO_GL=egl`). With no camera, 2 s of world time took
  2.7 s.
- **Round 0.** `RoundZeroPolicy` commands the joints of the first step. A simulated rig has no step limit, so at Hand
  back the arm goes back to these joints.
- **After the episode.** The records are in `round_0/records` of the output folder. The run then goes on to the
  Extract and the Train steps of round 0, and the Train step runs LeRobot ACT. Stop the run after the episode when you
  need no checkpoint.
