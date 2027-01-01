# toy-reach: an embodiment outside positronic

A point arm moves its tip on a table towards the last target. One marker sits on the table. A trial succeeds when the tip
touches the marker. Positronic runs the arm from this package, with no change in `positronic/`.

## Run it

Run the commands from the root of positronic. `PYTHONPATH` puts the package on the path.

```bash
PYTHONPATH=examples/toy_reach uv run positronic eval run --eval=@toy_reach.evals.reach \
    --policy=@toy_reach.policies.go_to_marker --output_dir=~/datasets/toy_reach
```

`@` starts an absolute configuronic path, so `--eval` and `--policy` resolve in this package. The run records one
positronic dataset episode per trial. Each episode holds `eval.success`, the scene of the trial and the signals.

## Test it

```bash
uv run pytest examples/toy_reach
```

The test puts this directory on the path itself. CI runs it with the other tests of positronic.

## What each file does

- `keys.py`: the signal names that the embodiment, the eval and the policy share.
- `sim.py`: `PointArm`, the device. It emits observations, takes a command and sets up each scene.
- `evals.py`: `point_arm` makes the `Embodiment`. `reach` makes the `Eval`: the embodiment and one task per scene.
- `policies.py`: `GoToMarker`, a scripted policy that sends the marker position as the target.

## Where each value lives

- The device knows how it moves: its speed, its tolerance, its step.
- The task knows the scene: where the tip starts and where the marker is. A new scene is a new task, not a new
  embodiment.
- The world knows the time. `simulated=True` puts the world on a virtual clock. The device only reads `clock.now()`.

## Take it to a repository of your own

Copy this directory, and add this `pyproject.toml` to it. Set `rev` to the positronic commit that you build on.

```toml
[project]
name = "toy-reach"
version = "0.1.0"
requires-python = ">=3.11, <3.14"
dependencies = ["positronic"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.uv.sources]
positronic = { git = "https://github.com/Positronic-Robotics/positronic", rev = "<commit>" }

[dependency-groups]
dev = ["pytest", "pytest-timeout"]
```

Then run `uv lock` in the copy, and run the tests with `uv run --locked pytest`.
