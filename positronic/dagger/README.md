# Extract human corrections

[Download the run](../cli/eval/download.md) and check the platform report and replay.
Select only counted, successful episodes that you have permission to use for training.
Match each one to its recording UID in `meta.json`. A normal operator finish and an emergency stop
can both record `eval.ended_by=operator` without a success flag. The reader cannot verify the
platform verdict or your rights.

For a download with `attempts/*/episodes`, replace the example UID and license names below.
For a rig plan, use the episode roots under the prefix in `artifacts.result`.
Select the exact signal names that your training codec reads.

```python
from pathlib import Path

import pos3

from positronic import keys
from positronic.dagger import DaggerDataset
from positronic.dataset.dataset import ConcatDataset, FilterDataset
from positronic.dataset.episode import META_UID
from positronic.dataset.local_dataset import LocalDataset
from positronic.dataset.utilities.migrate_remote import migrate_dataset

verified = {'your-verified-recording-uid'}
roots = sorted(Path('run').glob('attempts/*/episodes'))
records = ConcatDataset(*(LocalDataset(root) for root in roots))
counted = FilterDataset(records, lambda record: record.meta[META_UID] in verified)
corrections = DaggerDataset(
    counted,
    observations=[keys.JOINTS, keys.EE_POSE, keys.GRIP, keys.WRIST_IMAGE],
    labels=[keys.TARGET_EE_POSE, keys.TARGET_GRIP],
    allowed_licenses={'model-terms', 'operator-terms'},
)
if not corrections:
    raise ValueError('No verified human corrections')
output = Path('corrections')
output.mkdir()
with pos3.mirror(show_progress=False):
    print(migrate_dataset(corrections, str(output)))
```

Use original station recordings. A custom Python task can change the recorded metadata.
The [model server](../../docs/connect-your-model.md#state-the-end-effector-frame) must set `license`
in its handshake metadata. The recording stores it as `inference.policy.base.server.license`.
The [station](../teleop/README.md#record-operator-terms) supplies the operator terms separately.

The reader requires a finished DAgger session with `manager.server.effective_params.takeover` set to true.
It excludes failures, faults, cancellations and give-ups. Each source that drove must state an allowed
server license. Any additional license on that source must also be allowed.
Use a single string for each license. The reader rejects structured terms.

Each continuous run of `manager` steps with one instruction becomes one episode.
A model step, a hold (`none`) or a paused manager ends the run. The latest `policy.log.manager.hold`
at or before the step tells whether the manager is paused, even when several steps reuse one teleop reply.
In older recordings `policy.manager.hold` marks only the individual steps to exclude.
Each correction keeps the original `record_uid` and uses the instruction for that run as its `task`.

Each label needs exactly one sample per step. Each observation uses its last sample at or before the step.
The reader raises an error for missing samples. It keeps the step number and aligns `harness.world`
to the latest selected sample at that step. Other timelines keep the original sample times.

`DaggerDataset` rejects `driver.requested_joints` and its arm-specific names as observations or labels.
A [joint request](../drivers/recording/README.md#joint-requests-from-the-franka-driver) for a model command
can arrive on an operator step. First match the report to its original command by exact emission time.
Use that command's step to check that the operator had control and the manager reported no hold.
Check the guard and fault records and verify the operator's handback in the replay.
A request alone cannot show which target the guard committed or where the arm stopped.
