# Codec Guide

A **codec** converts recorded robot data or live observations into model inputs, and decodes model outputs into robot commands. Choose codecs to match the checkpoint's state and action representations, image preparation, gripper convention and end-effector frame.

The same recordings can supply different model formats when they contain the required signals. See the [Dataset Library](../../dataset/README.md) for how raw data is stored and transformed lazily.

Import reusable codecs from `positronic.policy.codecs` or their modules below.
The package root exposes public names; implementations and their tests are grouped by responsibility:

| Module | Responsibility |
|--------|----------------|
| [`base`](base.py) | `Codec` and sequential/parallel composition |
| [`observation`](observation.py) | Field names, state vectors and model input/output layouts |
| [`action`](action.py) | Prediction decoding, training labels and command control modes |
| [`geometry`](geometry.py) | Pose representations and end-effector frames |
| [`gripper`](gripper.py) | Grip thresholds and conventions |
| [`image`](image.py) | Image selection, resizing, padding, and JPEG or H.264 encoding |
| [`metadata`](metadata.py) | Metadata attachment and dataset feature descriptors |

Codec tests live in [`tests/`](tests/). Model-specific recipes compose these operations under
[`positronic/vendors/`](../../vendors/); configuration presets live in
[`positronic/cfg/codecs.py`](../../cfg/codecs.py).

Use the [codec catalog](#reusable-codec-catalog) to assemble a recipe, or start with a
[vendor recipe](#codec-catalog-by-vendor). If you need a new conversion, see
[Writing custom codecs](#writing-custom-codecs).

## Training and inference recipes

GR00T has independent training and inference recipes. Both use
[shared Python settings](../../vendors/gr00t/serving/settings.py):

```python
from positronic.vendors.gr00t import recipes
from positronic.vendors.gr00t.serving import recipe
from positronic.vendors.gr00t.serving.settings import droid

settings = droid()
training = recipes.droid(settings=settings)  # EpisodeTransform
description = recipe.inference(settings)     # JSON-compatible component description
```

The inference builder imports only the lightweight wrapper and the Python standard library.
The client constructs its codecs from the description with `positronic.policy.spec.from_spec`.
The training builder uses Positronic episode transforms. It does not construct inference codecs.
Both recipes use the shared camera, frame, rotation-offset, and cadence settings.
Training chooses recorded action labels, aligns signal timestamps, and supplies feature and modality metadata.
Inference packs model inputs and decodes predictions into robot commands.
Recipes can differ deliberately: GR00T keeps continuous grip labels in training and thresholds grip during inference.
Construct either pipeline alone. Dataset conversion uses `positronic.cfg.ds.transform`; see the
[GR00T training guide](../../vendors/gr00t/README.md#convert-and-fine-tune).

TODO: Migrate the remaining vendor presets to independent builders, then remove `Codec.training_encoder` and `apply_codec`.
Their current interface is described below.

## One codec, both directions

A codec can define transformations for training and inference in one place:

- **Training** — `training_encoder` derives the model's columns from a recorded episode, lazily, across the whole dataset: the observation features the model will see and the action labels it should learn.
- **Inference** — `encode()` turns a live raw observation into the model's input, and `decode()` turns the model's output back into a robot command.

Shared conversion settings keep training and inference consistent. Some codecs apply only to one path; the catalog below identifies them. Keep model input and action conventions aligned when selecting recipes — see [Matching training and inference](#matching-training-and-inference).

Combine codecs with two operators:

- `observations & action` runs both codecs on the same input and merges their results.
  Dictionaries merge by key and equal-length lists by timestep. Shared values must agree,
  including array shape and dtype. Two `None` results merge to `None`; one `None` and a
  concrete result conflict.
- `first | second` encodes from left to right and decodes in reverse. For example,
  `BinarizeGripInference() | action` decodes the prediction with `action` first, then
  thresholds the grip command.

### Stateful inference codecs

A codec may keep state between calls in a policy run. Its wire spec contains only the configuration needed to
construct a fresh instance. Each `RemotePolicy` run builds its own declared stack, and each server session owns
the corresponding receive state. For example, `EncodeVideo` starts each camera stream with a key frame that a
fresh H.264 decoder can read.

The server declares the client stack and owns the order in which it applies incoming requests to session state.
`RemotePolicy` runs a stack that holds a codec whose encode reads the state of the previous encode, such as
`EncodeVideo` or `ChangesOnly`, one call at a time, whatever `max_in_flight` the server declares. Encoding, sending,
and decoding then follow submission order. A server that pipelines requests must preserve the order its codec requires.
A scheduler's `call_id` identifies submission order and can be used to reorder independently encoded observations.
For H.264, the decoder needs frames in the order the encoder produced them.
Place the codec inside the inference schedule so its state advances only for observations the schedule sends.

If the connection drops before the first answer, the client can replay the first encoded observation on a fresh
session with matching settings. That observation must be sufficient to initialize the receiver. After an answer,
a disconnect reaches the caller. Starting another run starts a fresh stream.

Use `ChangesOnly` to encode the initial values of selected fields and each subsequent change.
Create one `RetainedFields` per server session and use its declaration as the innermost codec, after the schedule
and model input mapping:

```python
from positronic_model_server.changes_only import RetainedFields

# In the server session constructor, with the existing inference schedule.
self.fields = RetainedFields(['prompt', 'goal_image', 'demo'])
codec_spec = self.fields.client_spec(comparators={'goal_image': 'array_equal'})
super().__init__(spec.sequence(schedule_spec, codec_spec))

# In Session.infer, before calling the model.
observation = self.fields.restore(observation)
```

Each client input supplies every selected field. The first request contains them all. Subsequent requests carry
the changes, including an explicit `None` to clear a value. All other observation fields travel on every call.
The server can inspect which fields arrived before restoring them, for example to prepare a changed demo once.
`ChangesOnly` uses `==` for each field unless its name appears in `comparators`. Here the prompt and demo bytes
use `==`. The client resolves `'array_equal'` to `np.array_equal` for goal images. The codec keeps references
to the last included values. Producers must publish a new value when the content changes, for example a fresh
image array for a new goal.
Locally constructed codecs can take any equality callable for a field via `ChangesOnly(fields, comparators=...)`.

## Reusable codec catalog

These are the public codec classes exported by this package. Each name links to its implementation.

### Composition and metadata

| Codec | What it does | When to use it |
|-------|--------------|----------------|
| [`Codec`](base.py) | Base class for observation encoding, action decoding, training transforms and composition. | Subclass it when a conversion is not covered by the existing codecs. |
| [`Metadata`](metadata.py) | Attaches metadata to the codec and its training transform; passes data through unchanged. | Add shared metadata to a composed recipe without another data conversion. |

### Observations

| Codec | What it does | When to use it |
|-------|--------------|----------------|
| [`StateObservationCodec`](observation.py) | Concatenates fields into float32 vectors and carries the task prompt. | Build model state vectors from robot observations. |
| [`SelectObservationFields`](observation.py) | Selects and renames literal input fields. Contributes no decoded commands. A field named in `optional` is left out when its source is absent. Every other field is required. `optional` publishes version 2. | Build an observation branch that runs beside an action decoder. |
| [`ChangesOnly`](observation.py) | Encodes selected fields in full once, then includes each field when its value changes. | Reuse per-session values as described in [Stateful inference codecs](#stateful-inference-codecs). |
| [`RenameObservationFields`](observation.py) | Renames literal top-level inference fields. Training columns and decoded actions pass through. | The model's inference input names differ from the training column names. |
| [`PackFields`](observation.py) | Arranges model inputs and outputs and adds or removes batch dimensions. | Match the model’s field layout in either direction. |

Each `PackFields` layout describes the result; its leaves are paths into the source:

```python
packing = PackFields(
    encode_layout={'state': {'joints': ['q']}},
    decode_layout={'joints': [0, 'q']},
    unsqueeze_dims=2,
    squeeze_dims=1,
)
codec = (observations & action) | SplitActionChunk() | packing
```

Decoding runs right-to-left: unpack fields, split timesteps, then construct commands.

### Actions

The absolute and delta action codecs take an optional `channel_suffix` for the default action, command and grip fields. For example,
`AbsolutePositionAction(channel_suffix='left') & AbsolutePositionAction(channel_suffix='right')` reads `action.left` and
`action.right`. Each named codec emits commands only when its model fields are present.
`CartesianDeltaAction(action_key=...)` and `JointPositionAction(joints_key=..., grip_key=...)` use the supplied
model field names verbatim. The suffix selects their robot command and grip channels.

Each action codec that builds commands from model values also takes `commands_path`. It then encodes the commands at
that path back into model values, such as an RTC prefix.

| Codec | What it does | When to use it |
|-------|--------------|----------------|
| [`SplitActionChunk`](action.py) | Splits prediction arrays into one record per timestep. | Feed a chunk of predictions to action decoders. |
| [`AbsolutePositionAction`](action.py) | Builds pose/grip training labels and decodes predictions into `CartesianPosition` commands plus grip. | The model predicts absolute end-effector poses in a chosen rotation representation. |
| [`AbsoluteJointsAction`](action.py) | Builds joint/grip training labels and decodes predictions into `JointPosition` commands plus grip. | The model predicts absolute joint positions. |
| [`JointPositionAction`](action.py) | Decodes named joint and grip predictions into `JointPosition` commands plus grip. | Convert between model values and absolute robot commands, including planned actions sent with a request. |
| [`CartesianDeltaAction`](action.py) | Inference: decodes translation in metres, rotation in the selected `rotation_rep` format (default `rotvec`) and grip closure into a `CartesianDelta` command plus absolute grip. | Predictions describe per-step Cartesian deltas in physical units. |
| [`IKJointsAction`](action.py) | Training: replaces pose targets with joint targets through inverse kinematics. Inference: passes through. | Train a joint-position model from recorded pose targets; compose before `AbsoluteJointsAction`. |
| [`JointDeltaAction`](action.py) | Inference: clips and scales normalized DROID joint velocities into `JointDelta` commands, and thresholds grip. | Serve a checkpoint using the DROID joint-delta action convention. |
| [`SetControlMode`](action.py) | Inference: stamps a supplied control mode on each decoded arm command. | Require explicit impedance or position control; compose to the left of the action decoder. |
| [`EndCommand`](end.py) | Inference: decodes the model's per-element end decision into the reserved `end` command. Training passes through. | The model ends its own run; compose it in parallel with the action codec, with `end_on_field` outermost in the client stack. |

### Geometry

| Codec | What it does | When to use it |
|-------|--------------|----------------|
| [`ChangeEEFrame`](geometry.py) | Moves observation and recorded poses off a site of the rig model, states the frame as `ee_frames`, and converts decoded commands back. `commands_path` also converts each command sent back to the model, such as an RTC prefix, into the policy's frame. | The checkpoint reads poses. An identity offset states a checkpoint trained at the rig site. |
| [`ConvertPose`](geometry.py) | Converts selected observation/episode pose vectors to float32, a chosen rotation representation and a fixed rotation offset. Preserves translation and frame metadata; decoded actions pass through. | Match quaternion, Euler or 6D rotation conventions expected by a model. |

### Gripper

| Codec | What it does | When to use it |
|-------|--------------|----------------|
| [`BinarizeGripTraining`](gripper.py) | Training: thresholds selected signals to 0 or 1. Inference: passes through. | Recordings contain continuous grip values but the model should learn binary grip labels or inputs. |
| [`BinarizeGripInference`](gripper.py) | Inference: thresholds the decoded grip command. Training: passes through. | The model predicts continuous grip values but execution needs open/closed commands. |
| [`FlipGrip`](gripper.py) | Inference: maps the observed grip and the decoded target grip to `1 - value`. `FlipGrip(arms=…)` maps those of each named arm. `commands_path` also maps the target grip of each command sent back to the model, such as an RTC prefix. Either argument publishes version 2. Training: passes through. | Serve a model that speaks an aperture (`1 = open`) on Positronic's `1 = closed` convention. |

### Images

| Codec | What it does | When to use it |
|-------|--------------|----------------|
| [`TransformImages`](image.py) | Resizes RGB images and frame stacks with explicit dimensions and mode. `crop` cuts each frame to a `CropBox` first. | Limit upload size or match the model’s image preparation. |
| [`EncodeImages`](image.py) | Inference: JPEG-encodes images recursively, selecting uint8 RGB arrays automatically. Supports explicit paths, JPEG quality and the encoder library. `JpegEncoder.OPENCV` encodes the images on parallel threads and publishes version 2. | Reduce network payload size with lossy image compression after preparing the model inputs. |
| [`EncodeVideo`](image.py) | Encodes the image at each path as one H.264 access unit. The receiver decodes each stream in encoding order with `AnnexBDecoder`. | Send the camera images of a run to a server that keeps a decoder for each stream, such as the teleop service. |
| [`EncodeDepth`](image.py) | Inference: sends uint16 depth images as 16-bit PNG, each fitted to its size as `image_observation` fits an image. Its `meta()` publishes the required depth keys. | Send the depth of a camera to a model that takes depth. |

Choose `ResizeMode.BOUND` to shrink within bounds, `PAD` to fit and pad to the exact size, or
`STRETCH` to resize exactly, allowing distortion. Bilinear is the default interpolation;
`Resample.AREA` and `Resample.LINEAR` produce different pixels, so choose the filter to match the model.
`Resample.LINEAR` is OpenCV bilinear with no antialiasing, the fastest filter, and publishes version 2.
A `CropBox` gives the left, top, right and bottom edges in fractions of the frame width and height. `crop` publishes
version 3.
Each filter keeps the pixel centres: a point at `(u, v)` of a `w x h` image goes to
`(w' / w * (u + 0.5) - 0.5, h' / h * (v + 0.5) - 0.5)` of the `w' x h'` image, before any `PAD` padding.
[The `cameras` static](../../drivers/camera/README.md) applies this to a camera matrix.

Declare `TransformImages` and `restrict_image_size` inside the inference schedule: after `inference_schedule` in
`seq`. There the codec transforms the frames once for each call that the schedule submits, in that call and off the
control loop. Outside the schedule, the codec checks its image selections at each step of the control loop. It
transforms the images at the first read of a field that holds an image, once for each input. Above
`inference_schedule` with no `periodic` between them, that read comes in the submitted call. Above `periodic`, it
comes on the control loop at each sample, also at a sample that goes to no call. The model gets the same image values
in each place.

`IKJointsAction` requires Python construction; it does not provide a JSON component description.

The [metadata module](metadata.py) also provides `lerobot_vector`, `lerobot_image` and
`lerobot_action` to describe dataset features. These helpers return metadata dictionaries, not codecs.

## Observation and action encoding

The two codecs that do the real work are the **observation encoder** and the **action decoder**.

**Observation encoding** combines state packing and image preparation with `&`, so both read the same raw observation:

```python
StateObservationCodec(state={'state': {'robot_state.q': 7, 'grip': 1}}) & (
    SelectObservationFields({'image': 'wrist_image'})
    | TransformImages(224, 224, mode=ResizeMode.PAD, paths=[['image']])
)
```

For dataset preparation, use the image training recipe in [`policy.training`](../training.py).
New clients support published server descriptions; servers using new components require updated clients.
See [compatibility](../../offboard/README.md#compatibility-and-deprecation).

**Action encoding** chooses what the model predicts and how that maps back to a robot command. This is where the action-space decisions live. Some real examples from [`positronic/policy/codecs/action.py`](action.py):

- **Absolute end-effector** (`AbsolutePositionAction`): the model predicts a target pose `[translation, rotation, grip]`. In training the label is the commanded EE pose in the chosen rotation representation; at inference `decode` turns the predicted vector into a `CartesianPosition` command. The model reasons in EE space, the robot is driven in EE space.
- **Absolute joints** (`AbsoluteJointsAction`): the model predicts joint angles `[q…, grip]` directly, and `decode` produces a `JointPosition` command — no inverse kinematics at runtime.
- **End-effector → joint targets via IK** (`IKJointsAction`): you recorded the robot in *end-effector* space (`robot_commands.pose`) but want a *joint-space* model. `IKJointsAction` runs inverse kinematics over each episode — seeded by the recorded `robot_state.q` — to compute the joint targets that reach those poses, and swaps them in as the action labels. You compose it with `|` ahead of `AbsoluteJointsAction`, which decodes the model's joint output at inference; `IKJointsAction` itself is then a pass-through, since the conversion only had to happen once, when building the training set. This is the sharpest illustration of the whole idea: the *same* end-effector recordings train either an EE-space or a joint-space model, just by changing the codec.

### Commanded vs observed targets

By default, action codecs label actions with the **commanded** targets (`robot_commands.pose`, `target_grip`) — "what the controller was told to do." The `_traj` variants instead use the **actual** robot trajectory (`robot_state.ee_pose`, `grip`) — "what the robot actually did" — and binarize the observed grip (continuous → open/close), since the model should learn a discrete grip. Same raw data, two different notions of the action label.

## Timing

Codecs return full action chunks without timestamps. `ChunkedSchedule(fps, horizon_sec)`
assigns their timing and horizon; `TrajectoryPlayer` emits the commands when due.
`training_fps` supplies training cadence metadata, independently of the deployment's playback `fps`.

## End-effector frames

"EE pose" has no universal meaning: our rigs report the grip point their model calls `gripper`, DROID reports the flange (`panda_link8`), and RoboLab reports its own `eef_frame` at the gripper coupler (`robolab_eef`). A checkpoint speaks whichever frame its training data was in, so serving it in another frame misreads every pose and every command by one constant transform — silently. See [the frame contract](../../drivers/roboarm/README.md) for what `gripper` is and what each embodiment owes it.

`ChangeEEFrame(EEFrame(site=site, offset=T))` converts at that boundary: observations compose forward into the policy's frame (`pose * T`), commands compose back (`pose * T⁻¹`). `T` places the checkpoint's frame relative to `site`, a site of the rig's model, so it belongs to the checkpoint and travels with it. Nothing about the rig's model crosses the wire.

`ChangeEEFrame` declares each converted pose in the [run signature](../../drivers/roboarm/README.md#declaring-pose-frames-in-a-policy). Only one component in a sequence may convert a given pose.

A codec wrapped around an ordinary inference function has no preparation step. In a local stack, place `ChangeEEFrame` around a processor or declare the frame in the enclosing run's signature. For deployment, the codec publishes `ee_frames` as `{signal: {site, offset}}`, so `RemotePolicy` can read those declarations when it opens a session.

A pose-reading checkpoint states its frame, also when the offset is the identity (`cfg.codecs.gripper_frame`).

It is declared in two places, for the two things it does:

- **Training** — `compose(ee_frame=...)` takes an `EEFrame` and re-expresses the dataset in it, so the resulting checkpoint speaks that frame. The training transform refuses a pose that the recording does not state at that site with no offset. It defaults to unset, which trains on the poses as recorded.
- **Serving** — the LeRobot and OpenPI pipelines take `ee_frame=`, which puts `ChangeEEFrame` in the deployment. It has no default: every pose deployment states its frame, and a pose pipeline built without one fails when the server starts. A pipeline that speaks joints only states `None` itself. Pass `@positronic.cfg.codecs.gripper_frame` for a checkpoint trained on poses at `gripper`, `@positronic.cfg.codecs.franka_hand_frame` or `@positronic.cfg.codecs.panda_hand_frame` for one trained on real FR3 or MuJoCo sim recordings made before the rigs reported at `gripper`, `@positronic.cfg.codecs.droid_frame` for the DROID flange, and `None` for one that speaks joints only. Nothing checks a stated frame against how the checkpoint was trained, so it is set beside the checkpoint path it belongs to.

Both take an `EEFrame`: a site and an offset from it. A DROID checkpoint takes `cfg.codecs.droid_frame`, `models.DROID_EE_FRAME` from `gripper`, so it declares its own frame and no robot model is consulted to serve it. GR00T records its frame in the shared JSON settings as an `ee_frames` entry, with the offset as a translation and a wxyz quaternion.

A server built on positronic states its frame with the same configs: a server built for poses at the Franka Hand point, the FR3's `F_T_EE`, puts `ChangeEEFrame(cfg.codecs.franka_hand_frame.instantiate())` in its pipeline. A version 1 `change_ee_frame` spec is refused as an unsupported version.

A `CartesianDelta` is the one command this cannot convert on its own: a delta has no anchor pose, so it carries `frame` and the driver composes it at its own control frame.

## Control mode

`SetControlMode(mode)` stamps a control mode on every robot command of a decoded chunk, so a checkpoint executes under the law its training data ran under. It composes left of the action decoder: `SetControlMode(mode) | action`. `mode` is `Impedance(kq, kqd, kx, kxd, frame)` or `PositionControl(stiffness=None)` from [`positronic.drivers.roboarm.command`](../../drivers/roboarm/command.py); a command without one runs under the arm's native law (see [the wire format](../../../docs/connect-your-model.md#actions-server--client)). `ChangeEEFrame` leaves the mode alone: an impedance `frame` is always measured from the rig site, so one `DROID_IMPEDANCE` puts the stiffness at the flange in every stack. Implementation in [`positronic/policy/codecs/action.py`](action.py).

Two wrappers in [`positronic/cfg/codecs.py`](../../cfg/codecs.py) apply it to an action codec:

| Wrapper | Expands to | Used by |
|---------|-----------|---------|
| `droid_execution(action)` | `SetControlMode(DROID_IMPEDANCE) \| action` ([the DROID gains](../../cfg/hardware/roboarm/__init__.py)) | the `droid` pipelines of OpenPI, DreamZero and MolmoAct2, and OpenPI's `droid_jointpos` |
| `phail_v1_execution(action)` | `SetControlMode(PositionControl()) \| action` | the `phail_v1` pipelines of LeRobot, OpenPI and DreamZero |

GR00T's inference recipe composes `SetControlMode` with `JointPositionAction` to apply the DROID impedance gains.

## Writing custom codecs

Subclass [`Codec`](base.py) and implement the directions you need. The default `encode` and
`_decode_single` each return `{}`, so an observation encoder and an action decoder can run
side by side with `&`. To pass a value through unchanged in a `|` chain, return it explicitly.

### Encoding observations

Suppose a model calls the robot's joint positions `position`. [SelectObservationFields](observation.py)
handles this conversion:

```python
from positronic import keys
from positronic.policy.codecs import SelectObservationFields

codec = SelectObservationFields({'position': keys.JOINTS})
```

When writing your own encoder, answer the same three questions:

| Method | Question | In this example |
|---|---|---|
| `capabilities(parent)` | What can the child receive? | `position` if the parent offers `keys.JOINTS`. |
| `signature(parent, child)` | What must the parent supply? | `keys.JOINTS`, even if the child leaves its inputs unspecified. |
| `encode(obs)` | What does the child actually get? | `{'position': obs[keys.JOINTS]}`. |

Use the same mapping for all three. During [preparation](../DESIGN.md#preparing-a-child-from-its-signature),
`Codec.run` checks that the child can get its required fields. Your `signature` method only needs to
say which inputs the encoder reads. With `left & right`, each branch sees the part of the child's
signature it can supply.
For a conversion that only changes units, return `parent` from `capabilities` and `child` from `signature`.
Return `Signature()` if the codec reads no observations. The default `None` leaves input selection to the parent.

`wrap` applies the conversion to an ordinary function without preparing a child.

### Decoding predictions

Implement `_decode_single` for one action. `decode` applies it to each action in a list.
Both `run` and `wrap` call `decode(None)` when there is no prediction. By default that returns
`None`, while an empty chunk stays `[]`. Override `decode` if your model needs different behavior.

## Codec catalog by vendor

The recipes below show how vendors configure and combine codecs. `compose` combines observation and action conversion, optional grip/frame conversion, and training cadence metadata. `ChunkedSchedule` owns inference cadence and the execution horizon; codecs return full chunks without timestamps.

GR00T selects an independent training recipe through `--dataset.transforms`; see the [GR00T workflow](../../vendors/gr00t/README.md).
Other vendors select a codec through `--dataset.codec=@positronic.vendors.<vendor>.codecs.<name>`.
At serving time, each vendor exposes named pipelines as server subcommands.

### LeRobot (ACT — 0.3.3)

See [`positronic/vendors/lerobot_0_3_3/codecs.py`](../../vendors/lerobot_0_3_3/codecs.py).

| Codec | Observation | Action |
|-------|-------------|--------|
| `ee` | EE pose (7D quat) + grip + images (224x224) | Absolute EE position (7D quat) + grip |
| `joints` | Joint positions (7D) + grip + images | Absolute EE position (7D quat) + grip |
| `ee_traj` | EE pose (7D quat) + grip + images (224x224) | Absolute EE trajectory (7D quat) + grip (binarized) |
| `joints_traj` | Joint positions (7D) + grip + images | Absolute joint trajectory (7D) + grip (binarized) |

```bash
cd docker && docker compose run --rm lerobot-0_3_3-convert convert \
  --dataset.codec=@positronic.vendors.lerobot_0_3_3.codecs.ee \
  --output_dir=~/datasets/lerobot/my_task
```

### LeRobot (SmolVLA — 0.4.x)

See [`positronic/vendors/lerobot/codecs.py`](../../vendors/lerobot/codecs.py).

| Codec | Observation | Action |
|-------|-------------|--------|
| `ee` | EE pose (7D quat) + grip + images (512x512) | Absolute EE position (7D quat) + grip |
| `joints` | Joint positions (7D) + grip + images (512x512) | Absolute EE position (7D quat) + grip |

```bash
cd docker && docker compose run --rm lerobot-convert convert \
  --dataset.codec=@positronic.vendors.lerobot.codecs.ee \
  --output_dir=~/datasets/lerobot/my_task
```

### GR00T

See [`positronic/vendors/gr00t/recipes.py`](../../vendors/gr00t/recipes.py).

| Preset | Cameras | State and training actions | Inference actions |
|-------|---------|----------------------------|-------------------|
| `droid` | Exterior + wrist | Absolute EEF pose (XYZ + row-based rot6d), gripper, 7 joints | Absolute joint targets + binary gripper |
| `droid_three_cameras` | Two exteriors + wrist | Same as `droid` | Same as `droid` |
| `droid_molmo` | Exterior + wrist | `droid` with the MolmoSpaces lead (0.14 s) and a binary gripper label | Same as `droid` |
| `droid_molmo_three_cameras` | Two exteriors + wrist | Same as `droid_molmo` | Same as `droid` |

Images use the upstream DROID client's 320×180 padded resize, then the checkpoint's native
preprocessing. GR00T owns pose-relative and joint-relative conversion. The arm training labels are
the recorded state `action_lead_sec` later, and the gripper label is `target_grip`. `droid` labels each
frame with its own state and the raw `target_grip`; the `_molmo` presets carry the values of MolmoSpaces.
Use the same camera layout for conversion and inference;
the published DROID checkpoint uses two cameras. See the [Docker workflow](../../vendors/gr00t/README.md).

### OpenPI

See [`positronic/vendors/openpi/codecs.py`](../../vendors/openpi/codecs.py).

| Codec | Observation | Action |
|-------|-------------|--------|
| `ee` | EE pose (7D quat) + grip + images (224x224) | Absolute EE position (7D) |
| `ee_joints` | EE pose + joints (7D) + grip + images | Absolute EE position (7D) |
| `ee_traj` | EE pose (7D quat) + grip + images (224x224) | Absolute EE trajectory (7D) + grip (binarized) |
| `ee_joints_traj` | EE pose + joints (7D) + grip + images | Absolute EE trajectory (7D) + grip (binarized) |
| `joints_traj` | Joints (7D) + grip + images | Absolute joint trajectory (7D) + grip (binarized) |
| `droid` | Joint positions (7D) + grip + images | Joint delta (velocity) |

`droid` is inference-only, for pretrained DROID models (not for training).

```bash
cd docker && docker compose run --rm lerobot-0_3_3-convert convert \
  --dataset.codec=@positronic.vendors.openpi.codecs.ee \
  --output_dir=~/datasets/openpi/my_task
```

### Choosing a codec

The main decision is the observation space: **end-effector pose only** vs **end-effector + joint positions**. Joint feedback can help learning but isn't always needed. Action spaces (absolute position, joint targets, deltas) are supported but vary by vendor — check the tables above.

### Matching training and inference

Training and inference recipes must agree on state ordering, pose representation, image preparation,
gripper convention and action space. Their stacks can include different pieces: field renaming,
transport compression and scheduling apply at inference. Share the model conversion settings and
check these conventions when diagnosing a "Shape mismatch" or "Feature mismatch".

For the vendor pipelines below, select the same named recipe for conversion and serving:

```bash
# Training (ACT — 0.3.3)
cd docker && docker compose run --rm lerobot-0_3_3-convert convert \
  --dataset.codec=@positronic.vendors.lerobot_0_3_3.codecs.ee

# Serve the matching recipe
cd docker && docker compose run --rm --service-ports lerobot-0_3_3-server ee \
  --pipeline.ee_frame=@positronic.cfg.codecs.gripper_frame
```

## See Also

- [Connect Your Model](../../../docs/connect-your-model.md) – the inference API and where codecs sit in it
- [Dataset Library README](../../dataset/README.md) – raw storage and transforms
- [Training Workflow](../../../docs/training-workflow.md) – using codecs in the pipeline
- Vendor docs: [LeRobot ACT](../../vendors/lerobot_0_3_3/README.md) | [SmolVLA](../../vendors/lerobot/README.md) | [GR00T](../../vendors/gr00t/README.md) | [OpenPI](../../vendors/openpi/README.md)
