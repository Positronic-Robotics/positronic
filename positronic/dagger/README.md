# DAgger rounds

The round driver, `run` in [`rounds.py`](rounds.py), runs DAgger (dataset aggregation) rounds. Its config gives a rig
with its teleoperator, a series of tasks and a model. The docstring of [`rounds.py`](rounds.py) shows a call of `run`.
This document states the contract of a rig: the `Rig` and the `Station`, the record of a round and the licenses.

## Run the rounds in MuJoCo

`mujoco_lift_cube` in [`cfg/dagger.py`](../cfg/dagger.py) runs the rounds on CPU: `LiftCubeRig`
([`mujoco.py`](mujoco.py)) with the `lift_cube` task, its scripted expert ([`lift_cube.py`](lift_cube.py)) as the
teleoperator, and LeRobot ACT as the model. Run it from the root of the repository, with the `lerobot_0_3_3` extra. Give
the license of each source, and list the licenses in `training_licenses`:

```bash
uv run --locked --extra lerobot_0_3_3 python -m positronic.dagger mujoco_lift_cube --output_dir=~/dagger/1 \
  --round_0.license=internal --rig.teleoperator.license=internal --model.license=internal \
  --training_licenses='["internal"]'
```

- The world runs on virtual time. The sim and the expert run in the process of the world.
- The expert reads the ground truth of the sim: the pose of the cube, and whether a finger touches it. The record keeps
  it as the privileged signal `gt_state`. The policy does not observe it.
- The expert takes over when the policy leaves its path or stops on it. It hands back after the grip holds the cube.
  After a takeover from `Idle`, it does not hand back.
- An episode ends with success when the cube is up, or at `--tasks.timeout_sec` of world time.
- `python -m positronic.dagger run` takes the rig, the tasks and the model as arguments.

## A round

Each round has four steps:

1. **Collect.** The rig runs one episode for each task. The policy of the round drives, and the teleoperator can take
   over at each step.
2. **Extract.** The DAgger reader, `DaggerDataset` ([`reader.py`](reader.py)), makes a training episode of each run of
   steps that the teleoperator drove. `write_training_data` ([`training_data.py`](training_data.py)) writes the
   training episodes of this round and of each round before it.
3. **Train.** The `trainer` of `run` runs the convert and the train commands of `ModelCommands`. `LocalTrainer`, the
   default, runs them on the host of the round driver.
4. **Run again.** The next round serves the checkpoint of this round with the serve command of `ModelCommands`, and a
   `RemotePolicy` drives its Collect step. The server runs on the host of the round driver, at `ModelCommands.host`.

Round `k` writes to the folder `output_dir/round_k`: `records`, `training_data`, `converted` and `checkpoint`.

- **Round 0.** `Idle`, the `round_0` of `run`, drives round 0. It sends no command, so the arms stay where they are
  until the teleoperator takes over, and after each hand back. It does not end its run, so an episode ends at
  the time limit of its task or at the `done` signal of the rig.
- **The policy of a Collect step.** `SwitchHold(Dagger(policy, teleoperator), embodiment.commands, step_limits)`.
  `Dagger` ([`policy/dagger.py`](../policy/dagger.py)) runs the policy of the round as its base and the teleoperator as
  its manager. It gives the rig to the manager at each step in which the manager sends commands. `SwitchHold`
  ([`hold.py`](hold.py)) holds the arms at each change of owner.
- **The checks of `run`.** `run` refuses an output folder that has files, so a new run starts at round 0 in a new
  folder. It stops with an error before the Collect step of a round that gets too few tasks. It stops before the first
  episode when the licenses that allow training do not have the license of the round 0 policy, of the model or of the
  teleoperator.
- **An error.** An error in an episode stops `run`, and the round gets no Extract step. A world that stops before the
  last episode ends also stops `run`.

## The `Rig`

`Rig` in [`rounds.py`](rounds.py) is the rig of the Collect step. A rig implements these members:

- **`station()`.** It gives a new `Station` for each Collect step, because a world connects each receiver to one
  emitter. `_round` runs the station with `run_world` ([`cli/eval/run.py`](../cli/eval/run.py)). The fields of a
  `Station`:

  | Field | Where `run_world` puts it |
  |---|---|
  | `embodiment` | `wire_embodiment` connects it to the harness. A simulated embodiment runs in the process of the world, and each device of a real embodiment in a process of its own |
  | `teleoperator` | The manager of the `Dagger` |
  | `done` | The `done` signal of the harness. A truthy value ends the episode. Optional |
  | `privileged` | Signals that the record keeps and that the policy does not observe, such as the ground truth of a simulator |
  | `control_systems` | They run in the process of the world, beside the driver and the harness. A control system that reads the terminal goes here, because a background process has no terminal |
  | `connections` | The world connects each emitter to its receiver before it runs, such as the ground truth that a scripted teleoperator reads |

  A receiver that the rig makes before the world, with the owner of the emitter, is the receiver that `World.pair`
  makes. So a scripted teleoperator can take its receiver when the rig makes it.
- **`step_limits`.** The `StepLimit` of each arm, by the arm name of its channels. After a switch, the rig gets no
  command while the commands of the new owner are over the step limit of an arm. A rig has no step limit by default.
- **`dagger()`.** The policy of a Collect step. A rig does not change it.

The DAgger reader keeps the observation keys of the `Embodiment` as the observation of a step. `SwitchHold` gives
`control.grip.<arm>` for each grip channel of `Embodiment.commands`.

### `HardwareRig`

`HardwareRig` in [`hardware.py`](hardware.py) is a real rig with no platform. For each Collect step, it calls its
factories: `embodiment` makes the drivers, and `rig_operator` the inputs of the rig operator. Its `Station` has the
`Embodiment`, the teleoperator, the `done` signal of the rig operator, and the rig operator as a control system.

- **The rig operator.** The person at the rig who resets the scene. The harness asks the `scene` handler of the rig
  operator before each episode, and starts the episode when it answers. A truthy `done` ends the episode, and a payload
  with `eval_keys.SUCCESS` gives its success. `RigOperatorKeys` in
  [`drivers/rig_operator.py`](../drivers/rig_operator.py) reads the keys of the terminal of the run: `r` answers the
  scene, `s` ends the episode with success, and `f` with no success. The rig operator runs in the process of the
  world, because a background process has no terminal.
- **The teleoperator.** A person at the teleop service in a takeover session
  ([DAgger takeovers](../teleop/README.md#dagger-takeovers)). `teleoperator` of [`cfg/dagger.py`](../cfg/dagger.py)
  is `Sequential(Metadata({'license': license}), console)`, so the `meta()` of the manager states the license of the
  person. In a takeover session a lost headset holds each arm, and only Hand back gives the arms to the policy.
- **The clock.** `run_world` runs a real embodiment on the system clock, so `HardwareRig` refuses a simulated
  embodiment.
- **The step limits.** `HardwareRig` takes the `StepLimit` of each arm.

`yambox_rig` in [`cfg/dagger.py`](../cfg/dagger.py) is the `HardwareRig` of the yambox rig: the two YAM arms and the
three ZED cameras of `yam_bimanual_yambox`, `RigOperatorKeys`, and the teleop service on the same machine, behind the
arms. Each arm has the step limit of the yambox rig of positronic-next: 0.05 rad of each joint, 0.02 m, 0.1 rad of
rotation and 0.2 of the grip. `bottles` is its task. `test_hardware.py` runs round 0 of a `HardwareRig` with fake arms,
the teleop service and a scripted headset.

A run on the yambox rig needs a model that learns two arms. `lerobot_act` learns one arm, so no config of `run` uses
`yambox_rig` yet.

## The identities and the licenses

Each source states its identity and its license in its `meta()`, or a remote source in its server metadata. The harness
writes the `meta()` of the `Dagger` under `inference.policy`: `type` is `dagger`, with the `meta()` of the policy under
`inference.policy.base` and the `meta()` of the teleoperator under `inference.policy.manager`. The metadata of a remote
server goes under `server` of its source, such as `inference.policy.base.server`.

| Source | Identity | License |
|---|---|---|
| `base` in round 0 | `Idle.meta()`: `type` is `idle` | The `license` of `round_0` |
| `base` after round 0 | The metadata of the model server | `license` of `ModelCommands`, which the serve command gets |
| `manager` | The `meta()` of the teleoperator. The expert of `mujoco_lift_cube` states `type` `mujoco_lift_cube_expert` | The `license` in the `meta()` of the teleoperator: `--rig.teleoperator.license` for the expert |
| `manager` on a `HardwareRig` | The `meta()` of `teleoperator`: `type` is `remote`. The metadata of the teleop service goes under `inference.policy.manager.server`: `type` is `teleop` | `--rig.teleoperator.license`, the `license` of `teleoperator`. It states no identity of the person |

`run` takes `training_licenses`, the licenses that allow training. The license rule ([`license.py`](license.py)) drops
each record in which a source that drove, as `policy.control.source` names it, has a license that is not in that set, a
missing license, or no metadata entry. The source `none` of a hold is not a source. `run` checks the license of each
source before the first episode, so a teleoperator states its license in its `meta()`, also when it runs a remote
console, such as the teleop service.

## The record of a round

Each step of a record has these outputs of the `Dagger` and of `SwitchHold`, under `policy.`:

- `control.source`: the source that the `Dagger` picked at the step, `base` or `manager`. The command samples of the
  step are the commands of that source. While `SwitchHold` holds, the source is `none`, and the rig gets no command.
- `control.event`: a JSON list with one `hold` event, on a step where a hold starts or where the owner changes during
  a hold. The event names the source whose commands the rig does not get, and the cause. Other steps have no sample.
- `shadow.<source>.<channel><suffix>`: the commands of a source that gave commands at the step and did not drive.
  During a hold, the owner has a shadow too.
- `base.<name>` and `manager.<name>`: the outputs of each source.

The static item `inference.policy.control.end.<source>` holds the `PolicyEnd` of the source that ended the episode.

`step_sources` and `step_events` ([`policy/control.py`](../policy/control.py)) read the source and the events of each
step by its `harness.step`. The DAgger reader puts each run of `manager` steps in a training episode. For a `record` of
a round:

```python
from positronic.policy.control import step_events, step_sources

manager_steps = [k for k, source in enumerate(step_sources(record)) if source == 'manager']
holds = [(k, event.source, event.cause) for k, events in enumerate(step_events(record)) for event in events]
```
