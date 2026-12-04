# toy-reach: an embodiment outside positronic

A point arm moves its tip on a table towards the last target. One marker sits on the table. A trial ends when the tip
touches the marker. This package adds the arm to positronic and changes no file of positronic.

## Run it

```bash
uv run --package toy-reach positronic eval run --eval=@toy_reach.evals.reach --policy=@toy_reach.policies.go_to_marker \
    --output_dir=~/datasets/toy_reach
```

`@` starts an absolute configuronic path, so `--eval` and `--policy` resolve in this package. The run records one
positronic dataset episode per trial. Each episode holds `eval.success`, the scene of the trial and the signals.

## Test it

```bash
uv run --locked --package toy-reach pytest examples/toy_reach
```

Run the command from the root of positronic: the package is a member of the positronic workspace, and the lock of
positronic holds its dependencies. CI runs the same command on each pull request.

## What each file does

- `keys.py`: the signal names that the embodiment, the eval and the policy share.
- `sim.py`: `PointArm`, the device. It emits observations, takes a command and answers the scene prepare. It reads
  the world clock and never sets it.
- `evals.py`: `point_arm` makes the `Embodiment`. `reach` makes the `Eval`: the embodiment and one task per scene.
- `policies.py`: `GoToMarker`, a scripted policy that sends the marker position as the target.

## Where each value lives

- The device knows how it moves: its speed, its tolerance, its step.
- The task knows the scene: where the tip starts and where the marker is. A new scene is a new task, not a new
  embodiment.
- The world knows the time. `simulated=True` puts the world on a virtual clock. The device only reads `clock.now()`.

## Take it to a repository of your own

Copy this directory. In `pyproject.toml`, replace the `positronic` workspace source with the git source in the comment
above it. Then run `uv lock` in the copy, and run the tests with `uv run --locked pytest`.
