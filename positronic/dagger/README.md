# Identify human corrections

Check the platform report and replay before selecting recordings.
A normal operator finish and an emergency stop can both record `eval.ended_by=operator`.
Only use successful, counted episodes that match the recording UID in `meta.json`.
The internal reader splits recordings for inspection. It cannot verify the platform verdict or authorize training.

The reader requires a finished DAgger session with `manager.server.effective_params.takeover` set to true.
It excludes failures, faults, cancellations and give-ups.

Each continuous run of `manager` steps with one instruction becomes one episode.
A model step or a hold (`none`) ends the run. Each correction keeps the original `record_uid`
and uses the instruction for that run as its `task`.

Each label needs exactly one sample per step. Each observation uses its last sample at or before the step.
The reader raises an error for missing samples. It keeps the step number and aligns `harness.world`
to the latest selected sample at that step. Other timelines keep the original sample times.
