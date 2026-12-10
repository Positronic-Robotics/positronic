# positronic-policy

The server side of a served policy, without the rest of Positronic.

A served policy runs in its own environment. It needs the policy base, the routines, the executor and the codecs of
its stack. It does not need the robot drivers, the simulators, the dataset tools or the GUI. This distribution holds
the parts it needs, so a served policy such as ASPIRE installs it alone.

```bash
uv pip install positronic-policy
```

To match a `positronic` release, pin the version that its `pyproject.toml` names: `positronic-policy==<version>`.
In a checkout, install the workspace packages together:
`uv pip install ./wire ./model_server ./vocabulary ./policy`.

## What it holds

- `base`: `Policy`, `Processor`, `Runtime`, `Step`, `PolicyRun` and the other base types.
- `routines` and `sequential`: policies made of calls, and the composition of processors and codecs.
- `executor`: threaded policy execution, `Executor`, `InferenceCharge` and the child runtime of a selector.
- `help` and `needs`: the help request of a base, and what a policy needs from a run.
- `serve`: `PolicyModel`, which serves a `Policy` on a model server.
- `codecs` and `processors`: the codecs and processors that `PolicyModel.client_stack` names.
- `control`, `keys`, `signal_keys` and `telemetry_keys`: the names the layer reads and writes.
- `telemetry`: wall-clock spans. The caller binds a tracer provider; without one, a span does nothing.
- `geom`, `command` and `frames`: poses, robot commands, and the frame of each pose signal.
- `utils`: checks of arguments and merges of nested metadata.

## What it depends on

NumPy, pydantic, attrs, `typing_extensions`, the OpenTelemetry API, `positronic-model-server` and
`positronic-eval-vocabulary`. It imports nothing from `positronic` or `pimm`. It does not import MuJoCo, OpenCV, PyAV,
PyArrow, Rerun, aiortc, SciPy, Torch, FastAPI, PyYAML or the OpenTelemetry SDK.
`tests/test_import_closure.py` imports every module with those packages blocked.

## Positronic re-exports it

`positronic` depends on this distribution and re-exports its names at their old paths, such as
`positronic.policy.base.Policy` and `positronic.geom.Transform3D`. Each old path holds the same object, so an
`isinstance` check, a component in `positronic.policy.spec.COMPONENTS` and an entry point work as before. New code
outside `positronic` imports from `positronic_policy`.

`positronic` also declares two entry points in the group `positronic.policy.extensions`, which `extensions.py` loads
by name: `training_encoder`, the default training encoder of a codec, and `model_frame_check`, the check of the
frames against the robot model. Without `positronic`, `Codec.training_encoder` raises, and the frames are not checked
against the model.

A release publishes this distribution before `positronic`, because `positronic` pins it exactly.
