# positronic-aspire

An example policy made of calls, `PickCube`, and the entry that serves it. `PickCube` finds a cube, moves above it,
grasps it, checks that the gripper holds it, and lifts it, with the [routines](../positronic/policy/docs/routines.md).
Positronic does not depend on this package.

The package imports only the policy layer, [`positronic-policy`](../policy/README.md), and not `positronic`. The
server needs no robot drivers, simulators or dataset tools. To install the server alone, run
`uv sync --locked --package positronic-policy` and then `uv pip install ./aspire`, as the Dockerfile does. The rig
side of a run, `positronic eval run`, needs all of `positronic`.

## Your code

`positronic_aspire/example.py` gives `locate`, `move_to`, `grasp` and `codec`; `check` asks the operator. Its calls move
nothing; with no operator, a run gives up at the check. Copy the package in this checkout and replace them, then fix the
Dockerfile's paths and `ENTRYPOINT`. `move_to` and `grasp` are policies that run as calls, `check` answers a question,
and `locate` is a function that runs on a worker. `WithTimeout` gives the example's `grasp` at most 20 s. A submitted
function leaves no record on the rig. `codec` encodes the observation the policy reads, and decodes the answer fields
that the calls send into rig commands. The server shares one `PickCube` among its sessions, up to 12 at once ([Submit a
policy image](../docs/submit-a-policy-image.md#life-of-a-submission)), so a call keeps its state in its run.

## How a run works

This is a run on a rig with an operator, as in [On a rig, with an operator](#on-a-rig-with-an-operator).

```mermaid
flowchart LR
    subgraph server["Your server: your machine, or the platform"]
        model["Model server<br/>PolicyModel"] --> session["PolicySession<br/>one per rig session"]
        session --> run["PickCube run"]
        run -- "submit" --> locate["locate<br/>on a worker"]
        run -- "run_policy" --> calls["move_to, grasp<br/>policies in the run"]
        run -- "ask" --> check["check: OperatorAnswer<br/>a question"]
        run -- "run_policy" --> finish["finish: OperatorControl<br/>a takeover, then a question"]
    end
    subgraph rig["The rig, next to the robot"]
        evalrun["positronic eval run<br/>--policy=.dagger"] --> selector["Dagger<br/>the selector"]
        selector --> base["base: RemotePolicy<br/>client stack with codec"]
        selector --> manager["manager: RemotePolicy<br/>to the teleop service"]
        manager -- "observation, control.waiting_help" --> teleop["Teleop service"]
        teleop -- "answer press" --> manager
        teleop -- "targets: takeover" --> manager
        teleop -- "empty frame: hand back" --> manager
        robot["Robot"] -- "observations" --> evalrun
        evalrun -- "commands" --> robot
        evalrun -- "observations, commands,<br/>outputs: call tag, help" --> recording["Recording"]
    end
    headset["Operator<br/>in the headset"]
    model -- "handshake: metadata,<br/>client stack" --> base
    base -- "encoded observation, obs_time_ns,<br/>control observations" --> session
    session -- "absolute targets, call tag,<br/>help, withdraw, end" --> base
    teleop -- "view: camera, task, request" --> headset
    headset -- "controller pose, buttons" --> teleop
```

```mermaid
sequenceDiagram
    participant S as Your server
    participant R as Rig
    participant O as Operator
    participant B as Robot
    R->>S: handshake
    S-->>R: metadata, client stack
    Note over S,R: One observation per poll, one element back
    Note over S: locate runs on a worker
    S-->>R: no commands, no call tag
    S-->>R: targets, call tag move_to#1
    R->>B: targets above the cube
    S-->>R: targets, call tag grasp#1
    R->>B: grasp targets
    S-->>R: help: approve, call tag check#1
    Note over R,B: The robot holds
    R->>O: Is the cube in the gripper?
    O-->>R: press the stick: No
    R->>S: control.last_help_answer: no
    S-->>R: help: takeover, call tag finish#1
    R->>O: Finish the grasp
    O->>R: press A: control on
    loop The operator drives, and the server waits in finish
        O->>R: controller pose
        R->>B: operator targets
        R->>S: observation
        S-->>R: the same takeover request
    end
    O->>R: press A: hand back
    R->>S: control.last_help_answer: handed_back
    S-->>R: help: approve, call tag finish#1
    Note over R,B: The robot holds
    R->>O: Done? Finish the grasp
    O-->>R: press B: Yes
    R->>S: control.last_help_answer: yes
    S-->>R: targets, call tag move_to#2
    R->>B: lift
    S-->>R: end: complete
```

The served run moves only when an observation from the rig reaches it, so the rig keeps polling the server at `fps`
while the robot holds and while the operator drives. The recording keeps the call tag as `policy.base.call`.

## On the simulator

```bash
# from the repository root
uv sync --locked
uv pip install -e ./aspire
uv run --locked python -m positronic_aspire.example
# in another terminal
uv run --locked positronic eval run --eval=.sim.positronic.stack_cubes \
  --policy=.remote --policy.address.host=localhost --policy.address.port=8000
```

## On a rig, with an operator

Start the teleop service ([guide](../positronic/teleop/README.md)) and run the served policy as the base of a `Dagger`:

```bash
uv run --locked positronic eval run --eval=<rig eval> --policy=.dagger --policy.base.address.host=<server host>
```

[Help](../positronic/policy/docs/help.md) says how a request reaches the operator and how the answer comes back. A
served policy needs a rig client of this release or later, since its client stack uses `call_tag`, `base_help_fields`
and version 2 of `hold_latest_commands`. An older client refuses the session.
[Connect your model](../docs/connect-your-model.md#serve-a-policy) gives the other limits.

## On the lab rig

With no operator, `check` must answer, and a false check ends the run. Fill in `rig_plan.yaml` and file it with
`uv run --locked positronic eval run --from-file=aspire/rig_plan.yaml --org=<org>`. For a public host, the token and
TLS, see [Expose your server](../docs/connect-your-model.md#expose-your-server).

## As an image, for a platform eval

[Submit a policy image](../docs/submit-a-policy-image.md) has the rules and the platform key. From the repository root:

```bash
docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
  -f aspire/Dockerfile -t docker.io/<you>/aspire:v1 --push .
bash docker/test_policy_image.sh docker.io/<you>/aspire:v1
docker/read_image_digest.sh <you>/aspire:v1
uv run --locked positronic eval catalog
uv run --locked positronic eval run --eval=<eval> \
  --policy-image=docker.io/<you>/aspire@<digest> --transaction-key=<a name>
```
