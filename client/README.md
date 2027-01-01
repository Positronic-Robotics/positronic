# positronic-platform-client

The wire contract for the Positronic evaluation platform, and a thin HTTP client over it: request
and response models, id and enum types, the error envelope, and one `PlatformClient` method per API
endpoint.

> **Alpha, under rapid development.** Names, fields, endpoints and behaviour change without notice,
> and nothing here is covered by a backwards-compatibility guarantee. Pin the exact version you
> tested against, and expect to edit your code when you move off it.

The library depends on `pydantic`, `httpx`, `typing-extensions` and `positronic-evals`, which holds
the eval names and definitions (`evals/`). So a service that only speaks to the platform installs it on
its own, at the exact version it was written against:

```bash
uv add "positronic-platform-client==<version>"
uv add "positronic-platform-client @ git+https://github.com/Positronic-Robotics/positronic@<tag or commit>#subdirectory=client"
```

The package is on PyPI, and the first line installs a released version: replace `<version>` with the
release you tested against. The second line installs from
git, pinned to a tag or a commit. The client pins `positronic-evals` exactly, and the index supplies it.
So a git install of an unreleased client needs that `positronic-evals` version released first. The
platform serves the same contract as an OpenAPI schema at `<platform>/openapi.json`, and `/docs`
browses it.

`platform_client` never imports `positronic`. One command ships here, `platform-register`, which
mints a key through a sign-in. The commands that drive an eval, `positronic eval run`, `eval status`,
`eval list`, `eval catalog` and `positronic account`, ship with `positronic`, which depends on this
package.

## Registering

`platform-register` mints the API key that every other call needs. It runs a device flow: it prints
a sign-in link, a short code and the time that the code stays valid, waits while you sign in and
approve the code in a browser, and registers the account that signed in. When the identity provider
sends a link that carries the code, the command prints that link, and you type no code. The package
install above puts the command on your path.

```bash
platform-register --alias=<display name>
export POSITRONIC_PLATFORM_API_KEY=<the key the command printed>
```

The platform names its identity provider at `GET /v1/auth.config`, and the command runs the device
flow of that provider:

- WorkOS, when the platform names a WorkOS client. You sign in with the methods that the platform's
  WorkOS environment offers, such as Google, GitHub or an email code. A mail provider can put the
  code mail in spam, so the sign-in line also tells you to look in your spam folder.
  `--workos-client-id` and `POSITRONIC_PLATFORM_WORKOS_CLIENT_ID` name another client instead.
- GitHub, when the platform takes GitHub tokens and names no WorkOS client. The command uses the
  platform's own OAuth app, whose client id it carries as its default. `--client-id` and
  `POSITRONIC_PLATFORM_GITHUB_CLIENT_ID` name another app instead. The GitHub token carries the scopes
  `read:user` and `user:email`.

The command keeps the access token in memory, sends it once to `users.register`, and keeps no other
token. WorkOS also sends a refresh token, which the command drops. The platform reads the account
once, mints a key, and stores no token of the provider.

A second run returns the same account and no key: the platform cannot read back a key it issued.
Run `platform-register --rotate` to mint a new key on a machine that lost it.

`--platform-url` and `POSITRONIC_PLATFORM_URL` name a platform other than the default. The command
refuses a plain `http` platform that is not loopback. Staging has no TLS and is reached over the
tailnet: pass `--plaintext-http` to reach it. A client that `PlatformClient` builds itself uses a proxy
from the environment only for an `https` platform, so such a proxy never carries a key or a token over
plain `http`. A client you pass in keeps its own proxy setting.

`users.register` checks the token with the provider before it answers, and a caller that gives up
first loses the key the platform minted. Pass `timeout=client.register_timeout()` to
`PlatformClient.register`: `register_timeout()` reads `auth.config`, where the platform states its
deadline for the WorkOS check, and covers the longest check the platform runs. Without `timeout`,
`register` sends one request and waits 90 s.

## Platform terms

The platform can refuse a call from an account that has not accepted its terms. The refusal is
`403 forbidden`, and its message names the version, the page of the terms, and the command that
accepts them. A person reads the terms and accepts them once. A new version of the terms can need a
new acceptance.

`PlatformClient.program_terms(Program.platform)` reads the current version and the page, with no key.
`program_entry(Program.platform)` reads the version that the account accepted last. `accept_platform_terms(version)`
records the acceptance. The version is a check, and the platform refuses one that is not current. The
models live in `platform_client.terms`.

From the command line, `positronic account terms` prints the terms and the acceptance on record, and
`positronic account accept-terms` accepts the version that you read. `positronic account register`
prints the terms after it registers, and `--accept_terms` accepts them with the key that it mints.
A version such as `1.3` reads as a number on the command line, so quote it with inner quotes.

```bash
uv run positronic account terms
uv run positronic account accept-terms --version='"<version>"'
uv run positronic account register --alias=<display name> --accept_terms='"<version>"'
```

## Coupons

`PlatformClient.redeem_coupon(code)` redeems a code and answers the organization and the credit units it got. From the
command line, `positronic account redeem` prints the credits that it added. `--json` prints the answer as JSON. Quote a
code of digits with inner quotes.

```bash
uv run positronic account redeem --code=<code>
```

## Credit accounts

[Credits and billing](../docs/credits-and-billing.md) gives the cost of a run, the hold and the charge.

`PlatformClient.billing_account(org)` reads the member's billing role, credit balance, tariff, and configured purchase packages.
One credit is `60_000_000_000` integer units.
The account response carries the operator-configured tariff for recorded episodes and duration.
The gateway freezes the accepted request's quote and reserves its full maximum before execution.
The tariff's `duration_rounding_sec` sets the interval that the gateway rounds each episode duration up to.
`Tariff.for_rates` requires an explicit interval. Use zero for exact nanosecond pricing.
The quote reserves the charge for the rounded cap. Zero duration adds no duration charge.
Tariffs without that field use exact nanosecond pricing and the v1 version hash.

The credit balance belongs to the organization. `QuotaLimit` values from `users.me` describe independent limits and use each limit's own `scale`.
The period credits meter uses six units per credit. Its remaining quota does not describe or fund the credit balance.
The `packaged` mode uses the organization's configured invoice terms. The `pay_as_you_go` mode spends the frozen request quote against its credit balance.

`PlatformClient.create_purchase` takes a `BillingPurchaseCreateRequest` with an organization, package id, and transaction key.
Reuse the same key to read the same owned purchase after a lost response. A new purchase requires the billing spender role.
The configured package fixes its credit units, currency, and amount in currency minor units.
A personal organization can buy any whole number of credits N between the smallest and the largest purchase: the package id is `credits-N`.
The account response of such an organization lists one example package, `credits-20`.
`currency` is the lowercase ISO 4217 code used to verify the Stripe price and payment.
For example, `amount_minor=17` means 17 yen for `jpy`, or 0.17 dollars for `usd`.
The currency does not change the package's credit units.
The response carries a Checkout URL only when the initiating member can still pay the purchase.
Credits appear after the gateway verifies the payment. A browser redirect does not grant credits.

`PlatformClient.get_purchase(id)` and `list_purchases(org)` read purchases without creating another Checkout session.
`list_purchases` returns one page with up to 50 purchases by default. The gateway clamps larger limits to 200.
Pass `response.next` as `after` to read the next page. Continue until `response.next` is `None`.
The gateway requires a list limit. Older clients that omit it receive HTTP 422 instead of an incomplete history.
An organization member can read purchase history. A reviewed or credited purchase carries no payable URL.

```bash
positronic account credits account --org=acme
positronic account credits buy --org=acme --package-id=<configured-package> --transaction-key=<stable-key>
positronic account credits buy --org=acme --package-id=credits-50 --transaction-key=<stable-key>
positronic account credits get-purchase --id=<purchase-id>
positronic account credits list-purchases --org=acme
positronic account credits list-purchases --org=acme --limit=50 --after='"last-purchase-id"'
```

`users.me` lists every organization the caller belongs to in `organizations`.
Older platforms that omit `organizations` produce an empty list.
`account`, `buy` and `list-purchases` use the sole membership when the caller gives no `--org`.
With zero or multiple memberships, they require `--org`, including when the server omits `organizations`.
An explicit `--org` selects that organization without fetching memberships.
Each command prints the organization it uses on stderr, for example `org: acme (sole organization)`.

These commands print typed JSON with exact integer units and configured currency amounts.
Quote a numeric-looking text argument with inner quotes, for example `--transaction-key='"20261005"'`.

`credits ledger` lists what changed the credits, `credits expiry` prints the time at which they expire, and
`account settings` turns the emails about runs off and on ([usage](../positronic/cli/account/history.md)).
`PlatformClient.list_ledger(org)`, `credit_expiry(org)`, `user_settings()` and `set_user_settings(settings)` do the same.

`credits pricing` prints the public price list, which `PlatformClient.pricing()` reads with no key.

## Eval plans

An eval is a list of tasks. The platform offers named evals, and a customer composes one: an
`EvalPlan` names the catalogue tasks to run, the policies (endpoints) to run them on, and the
episodes each endpoint takes on each task. A plan either states its own `tasks` or names an `eval`
the catalogue expands into them; both arrive at the same set. The plan states the count once. A task may override it for that task, and an endpoint may
override it for that endpoint, so a 10 + 10 + 2 round is one plan. The scene fields sit on the
plan and on a task: `tote_placement`, `camera_vantage`, `external_cameras`, `clutter`, `scene_seed`
and `start_pose`. An endpoint states its count, its `cap_per_episode_sec` and its `policy_preset`, and
no other field of the cascade. `episodes_total` is a checksum a caller may state.
`max_cap_per_episode_sec` is the upper bound on every cap a plan states, an endpoint's cap included.

`clutter_objects` and `clutter` set the other objects on the table of a task. `clutter_objects` names objects of
the object kit by their kit names, and each run lays them out beside the task's own objects. The platform then
draws more kit objects onto the table, as many as the `clutter` block states. The named objects take the room
under `large_cap` and `medium_cap` first, and the draw fills the room that is left. A task with no `clutter`
block at a level and none in its catalogue entry gets the named objects and no draw. The nearest level that
names objects replaces the list of each level above it. A list names at least one object, and each object one
time. `submissions.create` refuses a plan `bad_request` when a name is not in the kit, or names an object that
the task cannot have as clutter: an object of the task, an object that a noun of the task's instruction names,
or an object that the operator cannot put back on the table fast. The refusal names the task and the object.
`resolved` lists the named objects first in `clutter_objects`, then the drawn objects.

`prompt` on a task sets the instruction that the policy gets in each episode of that task, in place of the
instruction of the catalogue task. Only a task states it, not the plan and not an endpoint. The operator sets the
table up as the catalogue task states, and the task keeps its catalogue id, its item count and its scoring. The
platform removes outer spaces, and a prompt has 1 to 500 characters. Each episode records the prompt as its
`task`. Write a prompt that names the objects of the task: the clutter draw leaves out each kit object that a noun
of the prompt names, and `submissions.create` refuses a plan `bad_request` when `clutter_objects` names such an
object. `resolved` states the `instruction` that the policy gets in each task. A plan on a simulator states no prompt, because
the simulator gives the policy the instruction of its own task. A leaderboard does not admit a run of a plan that
states a prompt, so one task keeps one instruction on a board.

An endpoint's cap and preset take the same order as its count: the entry on the task, then the plan
endpoint that a bare label names, then the task, then the plan. So one task can run several policies,
each with its own episode window, in one random episode order. A task or the plan still states a cap and
a preset.

On a real robot, `cap_per_episode_sec` is wall-clock time from the start of the episode, and it includes the
time of each policy call. The episode ends at the cap, also while a call waits for its answer.

On a Franka DROID task, if you set `external_cameras: {side: left}`, `image.exterior` is the left camera and
`image.exterior_2` the right one. With `right`, it is the other way round. With no side, or with `random`, the
platform picks the side for each task.

`request_type` is required and states the rules a plan runs under. `private_eval` runs for the org
it names, and the caller must be a member of that org. The org's approvals decide the evals, the
tasks and the endpoint kinds it may use. The platform refuses a `nebius_competition` plan. `--org`
states a `private_eval` on the command line.

`rig_shape` names the embodiment that a plan with its own tasks runs on: a real robot or a simulator. The platform
owns the list of real robots, and the list changes. Read it before you file a plan:

```python
for robot in client.catalog_embodiments().embodiments:
    print(robot.id, robot.arms, robot.title, robot.description)
```

The list holds the real robots that a new plan can name now, for the organizations of the key. It holds no simulator.
Each entry states:

- `id`: the `rig_shape` that the plan states
- `arms`: the name to look for in the `embodiments` of a task in `catalog.tasks`
- `title`: a short name
- `description`: the arms and their joints, the gripper, and the cameras with their observation keys

A new robot needs no new client. `RigShape` is a `str` that takes each name, and it has constants for the names that
this release knows, such as `RigShape.franka`. The platform refuses a plan for a real robot that is not on the list
with `bad_request`, and `PlatformError.embodiments` holds the names that the plan can state. A platform that does not
have the list answers 404, which raises `PlatformError` with `http_status` 404.

The simulators are `molmospaces`, the MolmoSpaces simulator, `robolab`, the RoboLab simulator, `abc`, the ABC
simulator, and `robodojo`, the RoboDojo simulator.

A plan that names no `rig_shape` runs on a `franka`, a single-arm Franka. A station is one rig. Each station of that
shape can take episodes of the plan, so one plan can run on more than one station. To name one station, see
[Choose the station](#choose-the-station). A plan that names an eval runs on the embodiment the eval pins, and it is
refused when it names a `rig_shape` other than `franka`. A plan that states its tasks is refused when the `arms` of its robot
is not one of a task's `embodiments`, and the error names the task and the names it accepts. For example, the `arms`
of `yam_d405`, a bimanual YAM with Intel RealSense D405 cameras, is `yam`, so it runs the tasks that list `yam`.

```yaml
request_type: {type: private_eval, org: acme}
rig_shape: franka                        # an `id` of `catalog.embodiments`, or a simulator
tasks:
  - eight-spoons-into-grey-tote          # a bare id takes the plan's endpoints and counts
  - task_id: marker-in-mug               # a mapping overrides for that task alone
    episodes_per_endpoint: 2
    cap_per_episode_sec: 120
    endpoints: [candidate]                    # a list replaces the plan's list for this task
endpoints:
  - name: baseline                        # remote: the caller's own server
    wire: websocket_tls                   # names the wire, then that wire's address
    address: {host: baseline.example, port: 443, path: /api/v1/session, query: mode=native}
  - name: candidate                       # served: the platform brings it up and records the address
    kind: served
    spec: dreamzero
    wire: grpc
    cap_per_episode_sec: 240              # an endpoint may state its own window and preset
episodes_per_endpoint: 10
episodes_total: 22
cap_per_episode_sec: 180
max_cap_per_episode_sec: 300
policy_preset: production
tote_placement: random                   # left | right | random | none
external_cameras: {side: random}         # per mount, by the task's name for it
scene_seed: spoons-scene-a               # the organization's later plans with this seed replay the recorded parts
start_pose: droid_reset                  # nominal | droid_reset | abc_init | yam_<reach>_<height> | trossen_staged
```

`start_pose` names where the arm starts each episode: `nominal`, the rig's own pose;
`droid_reset`, the reset pose of the DROID data collection; `abc_init`, the start pose of the
ABC sim; a `yam_<reach>_<height>` pose; or `trossen_staged`, the staged pose of the Trossen
WidowX AI follower. The reach (`near`, `mid`, `far`) says how far forward
the grippers sit, and the height (`low`, `raised`, `high`) says how high they sit:
`yam_near_high`, `yam_near_raised`, `yam_mid_low`, `yam_far_low` and `yam_far_raised`.
`droid_reset` is a `franka` pose. `abc_init` and each `yam_<reach>_<height>` pose are `yam`
poses, one per arm, and a `yam_d405` plan takes them too. `trossen_staged` is a `trossen` pose,
the same for both arms. A plan that names none takes the pose of each task's catalogue entry.

An endpoint states where its policy comes from (`kind`) and the wire a session runs over (`wire`).
Every kind names its wire. There is no default.

`wire` is a name from `positronic_wire.registry`. Each wire dials its own address fields:

| `wire` | Address fields |
|---|---|
| `websocket` | `host`, `port`, `path`, `query` |
| `websocket_tls` | `host`, `port`, `path`, `query` |
| `websocket_unix` | `uds`, `path`, `query` |
| `grpc` | `host`, `port`, `path`, `query` |
| `grpc_tls` | `host`, `port`, `path`, `query` |
| `roboarena` | `host`, `port` |

`path` is the session route: `/api/v1/session`. `query` defaults to empty.

Each kind carries its own locator:

| `kind` | Carries |
|---|---|
| `remote` | `address`, the fields its `wire` dials |
| `served` | `spec`; the platform brings it up and records the address |
| `image` | `image`, the container; takes only the `websocket` wire, which the platform opens every image session over |

- A record carries no URL. A `url` field is refused. A scheme in `host` is refused.
- The kinds refuse each other's fields. An entry carries one answer to each question.

An endpoint may state `max_concurrent_sessions`, an integer of 1 or more. The platform then holds at
most that many sessions open to the policy at once. A server that serves one session at a time states
1. With no value, the platform picks the count. Only an entry that names its `address`, its `spec` or
its `image` states it: a label on a task takes the value of the plan endpoint it names.

An endpoint of a `private_eval` plan that names an eval may state `retries_per_episode`, an integer
from 0 to 10. It is the count of new tries of an episode after the episode fails on the policy side,
for example on a lost session or a missed deadline. With no value, the platform tries such an episode
3 more times. A failed try costs no credits. Only an entry that names its `address`, its `spec` or its
`image` states it. A plan that states its tasks refuses it.

An `image` endpoint may state `min_vram_gb`, the least GPU memory the image needs, in GB of 10^9
bytes. The platform gives the run the smallest GPU slice that holds it. With no value, the image gets
the published slice of 24192 MiB. A need that no slice of the run's GPU holds is refused at submit.
Only an entry that names its `image` states it. `positronic eval run --min-vram-gb` states it beside
`--policy-image`.

An `image` endpoint may state `query`, the session params the platform puts on each session URL of
the image, for example `horizon_sec=0.5`. It holds the grammar of an address `query` (the table
below), and it may not be empty. A `remote` endpoint writes its params in `address.query`, and a
`served` endpoint states none. Only an entry that names its `image` states it.

A `remote` endpoint may state `policy_spec`: the policy its server serves, by the `spec` a `served`
endpoint would name, for example `pi05`. It names the policy that the episodes of that endpoint run.
The platform refuses a value that names no policy it serves. With no value, the platform does not
know which policy the server runs. Only an entry that names its `address` states it: a label on a
task takes the value of the plan endpoint it names. A `served` endpoint names its policy in `spec`,
and an `image` endpoint states no `policy_spec`.

```yaml
endpoints:
  - name: baseline
    wire: roboarena
    address: {host: baseline.example, port: 8000}
    policy_spec: pi05
```

A `remote` endpoint may state `teleop`: the server at its address is a teleop server, and a person
drives the arm through it in place of a policy. The value tells who wears the headset:

- `rig_operator`: the operator at the rig drives, with the rig's headset.
- `remote`: a person away from the rig drives, with a headset of their own.

The platform waits for the operator to be ready before each episode. The platform decides which
organizations may run a teleop endpoint, and refuses a plan that it does not allow. With no value,
the endpoint serves a policy, and a dump of the plan leaves the field out. Only an entry that names
its `address` states it: a label on a task takes the value of the plan endpoint it names. A `served`
or an `image` endpoint states no `teleop`.

```yaml
endpoints:
  - name: operator
    wire: websocket
    address: {host: teleop.example, port: 5005, path: /api/v1/session}
    teleop: remote
```

Each address field holds one grammar. The wire writes each value into what it dials with no change,
so the grammar admits only a value the wire can write as it is:

| Field | Holds | Refused |
|---|---|---|
| `host` | A hostname: labels of letters, digits, `-` and `_`, joined by `.`, with an optional last `.`. Or an IPv4 address, or an IPv6 address with no brackets | A scheme, a port, a path, userinfo, brackets, an IPv6 zone index, any other character. The wire adds the brackets that an IPv6 address needs |
| `port` | An integer from 1 to 65535 | Any other value |
| `path` | The session route, `/api/v1/session` | Any other route, a checkpoint appended to it included |
| `query` | The session params with no leading `?`, in visible ASCII characters. Empty by default | A leading `?`, a `#`, a space, any other character |
| `uds` | An absolute socket path | A relative path, a NUL byte |

Percent-encode a character that `query` refuses: a space is `%20`, and `#` is `%23`.

`positronic eval run --from-file` files that plan with `submissions.create`. The file is YAML or
JSON, and an `--eval` value is a name. Two or more endpoints make one blind sample: the operator is
told no policy, and each episode records which one served it. `eval status` and `eval list` read it back by
the submission id every run carries. The platform records the plan, the rollouts coordinator runs
it on a rig of the shape it names, and a `blocked` run waits on what its `reason` names. A rig plan
queues for an operator, so it answers `pending` with a `queue_position`, and it does not count against
the `submissions.day` quota: that quota counts the image runs the platform executes itself.

Each account has a personal organization. Name it with `--org`, and a plan can state its own tasks
with no grant. Its credits pay for the run ([Credit accounts](#credit-accounts)). The plan can use
`image` and `remote` endpoints, and the tasks that `positronic eval catalog` lists for every
registered user. A `served` endpoint, or a task that a grant adds, needs a grant: write to
hi@phail.ai.

### Choose the station

Two stations of one `rig_shape` can differ, for example in the images that their cameras send. A plan that states its
own tasks can name one station. Then only that station runs the plan:

```yaml
rig_shape: franka
station: bench-b                         # an `id` in the `stations` of the robot in `catalog.embodiments`
```

Each entry of `catalog.embodiments` lists the `stations` of that robot that a plan of the key can name:

- `id`: the `station` that the plan states
- `title` and `description`: text for a person
- `paused`: whether the station takes no episode now
- `images` and `images_at`: the camera images in the newest recording of the station, and the time of that recording.
  The next episode can have other images

`stations` is empty where the key can choose no station. `stations` is null or absent where the platform does not list
them. `paused`, `images` and `images_at` are null or absent where the platform does not give them. A new station needs
no new client: `StationName` is a `str` that takes each name.

The platform decides which organizations can choose a station, and refuses the others with `forbidden`. It refuses a
station that the plan cannot name with `bad_request`, and `PlatformError.stations` holds the names that the plan can
state. A platform that does not know the field `station` refuses the plan.

`submissions.get` answers `station`, the station that the plan is set to. It is null where the plan is set to no one
station. The account that filed a plan can change its station until the plan ends:

```python
client.set_station(created.submission_id, StationName('bench-a'))
```

`positronic eval station --id=<hex id> --station=<name>` does the same. It prints
`station: not available` on a platform that cannot change the station. Before you name a station, know that:

- A named station gives the plan no priority. The plan can wait longer, because the other stations do not take it.
- While the station is paused, the plan waits.
- The place in the queue counts the plans for each station of the `rig_shape`.
- After a change, the recorded episodes stay, and an episode that started ends on its station. So one plan can have
  episodes from two stations.
- A station sends an additional camera image, for example a right stereo view, only to a policy server that names the
  key of that image in its [needs](../positronic/offboard/README.md#observation-requirements).
- A retry under the same transaction key states the same `station` as the first request, also after a change.
- A DAgger plan that names a station stays on that station.
- A plan that `resumes` another one does not take its station. State `station` again.

### Ask for a human correction

Add `dagger: true` at the top of a private plan with explicit tasks. Set `rig_shape` to a real robot.
The platform refuses `dagger: true` on a simulator.
Confirm that the platform accepts attended orders on that rig. A bimanual rig needs a model for both arms.
The rig operator normally wears the headset. For a remote wearer, add one line to the plan.

```yaml
dagger: true
dagger_operator: remote
```

Keep the model as the endpoint. Leave its `teleop` field unset.
An endpoint with `teleop: remote` lets a person drive the entire episode.
For corrections, the remote operator pairs a headset with the rig's service over an approved connection.
The operator at the rig still checks the scene, starts the episode and stays beside the stop control.
Use `dagger_operator: rig_operator` or omit the field for local corrections.
Confirm support and permission for remote operation before filing. Check the returned `resolved.dagger_operator`.
The rig supplies the switch limits.
Each episode counts once, even if the operator intervenes several times.

Use a model that shares the gripper frame with the headset. Confirm operator availability
and recording rights before filing. The [example](../positronic/cli/examples/dagger_plan.yaml)
uses a placeholder model address. Replace it and choose a task your organization can run.
The command below submits a real request on a platform that supports DAgger.

```sh
positronic eval run --from-file=dagger_plan.yaml --org=YOUR_ORG
```

Use `positronic eval status` to check that the resolved plan carries `dagger: true`.
The recording distinguishes the model, the operator and held steps in `policy.control.source`.
A run with no takeover has no human corrections.

### Check a request

Each run of a rig plan carries `episodes`: what the run took on, and what it recorded. `done` moves
as the rig records each episode. A finished rig plan also carries `replay`, a page that plays back its
episodes, `report`, a page that shows their results, and `outcome`, the kept, judged and successful
episodes per endpoint. `replay` and `report` are absent until the platform has built each page.
An endpoint of `outcome` also carries `items_succeeded` and `items_total`: the items that its kept episodes
succeeded on, and all the items that their tasks give. The two are absent where no kept episode has an item count, and in
an answer from a platform that does not send them. `positronic eval status` prints the outcome of each endpoint,
the report and the replay as plain lines.
`artifacts.result` names the prefix of the episodes. To download them, call `submissions.artifacts`
as the account that filed the plan, or as a member of the organization it was filed for: it gives a
signed URL for each file. While the plan runs or waits for its labels, `partial=true` gives the recordings
so far. An episode is every file
under its prefix. An organization with a customer grant also finds the episodes in its client's bucket.

Each row of `submissions.list` carries `kind`, `sim` or `rig`, and `success`: the judged episodes and the
successful ones. `provisional` is true while the run is not done. A rig plan with a report also carries `change`,
its success rate minus the rate of the earlier plan that the report compares with, in percentage points. The row
also carries `reason`, `report`, `replay` and `report_versions`, the delivered reports of a rig plan, oldest first. Each view of
`submissions.get` carries the same row in `summary`. A platform that does not send these fields leaves them absent.
`positronic eval list` and `positronic eval status` print the success and the change.

A row also carries `phase`, what the run does now or waits for, `filed_by`, the name of the person who filed the run, and
`charge`, its credit units on hold and charged. `list_submissions` takes the filters `search`, `status` and `kind`, and
`order=ListOrder.newest_first`. A platform older than one of them ignores it, so check the rows of the answer.

`console_url` is the address of a page on the console, which asks for a sign-in. The answer to `submissions.create`, each
row of `submissions.list` and each entry of `report_versions` carry it. An entry of `report_versions` also carries its
`id`, `what_changed`, the changes of a correction in plain sentences, and `link`, the page of that one report.
`PlatformClient.get_report(id, version)` answers the HTML document of one report. `version` is the `id` of an entry, and
the last entry is the latest report. A script reads a report with this method, and not from the address in `report.url`.
`PlatformClient.get_interim_report(id)` answers the report of a rig plan from the results that it has now.

`PlatformClient.list_episodes(id)` answers every episode of a run in the order of the plan: its `number`, `task`,
`endpoint`, `outcome`, `duration_s`, `replay` and `console_url`. `outcome` is null for an episode that did not run, or
whose attempt does not count. `get_replay_grant(id, eval, episode)` answers the address of a private replay and a
credential for it, and `read_replay` reads a file of that replay
([usage](../positronic/cli/eval/pages.md#in-python)).

The answer to `submissions.create` carries `resolved`, the plan as the rig runs it:
`episodes_total`, and for each task the count per endpoint, the cap, the preset, each side, the
vantage, the clutter objects and the episode order. An endpoint that states its own cap or preset
carries it, and an episode on an endpoint that states none runs with the task's
(`ResolvedTask.cap_of`, `ResolvedTask.preset_of`). A level states a value, else the task's
catalogue entry gives it, else the platform draws it. The platform makes each draw once per plan, so every run of
the plan lays out that scene and that table, and runs the episodes in that order.
`submissions.get` carries the same `resolved`. A rig plan whose task resolves no
`cap_per_episode_sec` or no `policy_preset` at any level is refused `bad_request`, and the refusal
names each task and what it lacks. Name a preset the rig carries: `production` serves each
episode from one of the plan's endpoints.

Each plan draws its scene again, so two plans of one task can lay out different scenes. A plan or a task that
states `scene_seed` draws every random part of the task's scene from that seed alone. These parts are the
table, the tote side and each camera side, where no level states the side or a level states `random`. The
platform records each part the first time a plan of the organization draws it for that task under that seed.
Every later plan of the organization with that seed and task lays out the recorded part, at any place in the
task list and under any `transaction_key`. A change to the object kit or the task catalogue does not change a
recorded part. A level that states a side lays out that side. The platform records one table for each
`clutter` block that a plan states for the task, and one table for a plan that states none, drawn within the
task's own block. A later plan with the same seed that states the same block, or states none, lays out the
recorded table, whatever block the task catalogue gives the task now. A plan that states another block draws
its own table and records it. A recorded table holds the drawn objects alone, so a later plan lays out the
objects that it names and the recorded objects beside them. An object that the plan names and the recorded table
holds goes on the table one time. `submissions.create` refuses a plan `bad_request` when the task no longer offers
a recorded side or no longer defines a recorded camera mount, or when an object of the recorded table has left
the kit or the task now names it. The refusal names the task and the side, the mount or the object. To file
the plan, state the side, state another `clutter` block, or state another `scene_seed`. Another organization
draws its own scene from the same seed. `submissions.resolve` shows the recorded scene, refuses the same
plans, and records nothing. The episode order does not come from the seed: each plan draws its own.

`submissions.resolve` takes the same plan and answers with `resolved` alone. For a pay_as_you_go
organization, that `ResolvedPlan` carries a `credit_quote`. It files nothing, spends no quota and
returns no submission id. A plan with a `transaction_key` draws from that key,
so a dry run shows the draws a submission under the same key then makes. Without a key, the draws
are an example. From Python, `PlatformClient.resolve_plan` makes the call.

`EvalPlan` refuses unknown fields. `EvalPlan.model_validate(plan)` raises on one before anything
reaches the platform.

A plan states its own tasks and endpoints. A policy image run names a catalog eval:
[Submit a policy image](../docs/submit-a-policy-image.md) says what the platform requires of the
image, and how to build, test and submit it.

A policy image is one endpoint of a plan: `--policy-image` states an `image` endpoint on the
`websocket` wire, and `--eval` names the eval whose tasks it runs. `plan_of_image` builds that shape.

A plan that names an eval may run a random sample of the eval's trials. `sample` states the size as
`count`, a number of trials, or as `percent`, a share of the eval's trials rounded up, and a `seed`
(0 when none is given). The same seed draws the same trials, and the run takes them in the eval's
own order. A count larger than the eval's trials is refused `bad_request`. A sampled run ranks on no
leaderboard. A plan that states its own tasks takes no sample. On the command line, `--sample-count` or
`--sample-percent` states the size and `--sample-seed` the seed.

```yaml
eval: molmo.franka_pick_mini_full
sample: {percent: 10, seed: 7}           # or {count: 50, seed: 7}
```

A plan that names a RoboDojo eval may state `layout_set`. RoboDojo publishes three layout sets, 0, 1 and
2: each one is another arrangement of the objects for the same tasks. A plan that states none runs set 0,
the set of RoboDojo's own benchmark. The platform refuses a set that it does not offer and a layout set on
another eval, each with `bad_request`. A leaderboard ranks runs of the eval's own set alone. A plan that
states its own tasks takes no layout set.

```yaml
eval: robodojo.example                   # a RoboDojo eval of `catalog.evals`
layout_set: 1
```

A `private_eval` plan that names an eval may state `resumes`: the id of a failed run of the same eval
and org. The run takes only the trials that the failed run did not score, in the eval's own order. The
platform refuses a run that did not fail, a run that scored no episode, a run that failed on a fault of
the platform, and a run of a sample. A run that failed on a fault of the platform costs no credits, so
run the whole eval again. A resume may resume a resumed run: it takes the trials that no run of the
chain scored. A plan with a `sample` refuses `resumes`.
`submissions.get` of the run shows `resumes`, and its eval shows `combined_scores`: the score over the
resumed runs and this run, as one run of the whole eval.

```yaml
request_type: {type: private_eval, org: acme}
eval: molmo.franka_pick_mini_full
resumes: 4f2a9c01d3e5b678                 # the id of the failed run
```

A plan that states its tasks may state `resumes` too: the id of a failed plan of the same org that
stated its tasks, on a rig or on a simulator. It states the plan of the first run again: the same tasks in the same order, and on each task the same
endpoint names and episode counts. An endpoint may change its address, its image or its token. The
run takes each episode that the failed plan did not record, in the scene that the first run set up for
its task. The platform refuses a plan that did not fail, a plan that recorded no episode, and a plan
whose tasks, endpoint names or counts differ from those of the first run. A resume of a resumed plan
takes the episodes that no plan of the chain recorded.

An `image` endpoint whose registry serves no anonymous caller states `image_credential`. A plan
file names the registry user and the FILE the password is in. `positronic eval run --from-file`
reads it as `EvalPlan[EndpointFile]`, then `plan_with_secrets_read` gives the `EvalPlan`
a request carries, whose `RegistryCredential` holds the password. From Python, `credential_from_file`
builds that credential. The platform copies the image when you file the plan, and the run pulls that
copy. The plan is `pending` while the copy runs. The password must stay valid until the copy ends
([A private image](../docs/submit-a-policy-image.md#a-private-image)).

```yaml
endpoints:
  - name: policy
    kind: image
    wire: websocket
    image: registry.example.com/you/policy@sha256:...
    image_credential:
      username: a-reader
      password_file: ~/.config/positronic/registry-password
```

A `remote` endpoint whose server checks a bearer token states `auth_token_file`, the FILE the token
is in. The platform presents `Authorization: Bearer <token>` to that endpoint only, and deletes the
token when the run ends. The token is 1 to 4096 characters of visible ASCII, and the last line
ending of the file comes off. A plan file never states the token itself. `plan_with_secrets_read`
reads the file, and the request carries the token as `auth_token`. A `served` or an `image`
endpoint takes no token, and neither do the `websocket_unix` and `modal_websocket_tls` wires: no session
on them carries the endpoint's headers. On the `websocket`, `grpc` and `roboarena` wires, which have no TLS, the
token travels in clear.

```yaml
endpoints:
  - name: policy
    wire: websocket_tls
    address: {host: policy.example.com, port: 443, path: /api/v1/session}
    auth_token_file: ~/.config/positronic/policy-token
```

`positronic eval catalog` prints what the key may name: `catalog.evals` lists the evals a plan
names, and `catalog.tasks` the tasks a plan may compose, each with the `embodiments` it runs on, for
example `["franka", "yam"]` or `["yam"]`. `catalog.embodiments` lists the real robots that a new plan can name now, each
with its `title` and `description` ([Eval plans](#eval-plans)). Where the platform does not list them, the command prints the evals and the tasks,
and one line on stderr. Every registered user sees the evals a submission can name,
and the tasks that its personal organization can run. A customer grant adds the rig's evals and
tasks, filtered to the entries offered to the grant's client.

From Python, `PlatformClient` takes and answers the models in `platform_client.eval_plan` and
`platform_client.catalog`. The rollouts coordinator's request record is a subclass of `EvalPlan`, so the ask has one
definition.

`ResolvedPlan.rig_shape` names the plan's rig shape. A missing shape fails response validation.

## Public evals, labels and scores

`positronic-evals` holds the definitions of the public evals, the labelers and the scoring rules.
Its README describes them. An eval name, `EvalRef`, is `positronic_evals.evals.EvalRef`.

## From the command line

`positronic` carries the other commands, and a checkout needs no installation step. `eval run`
runs an eval here when given a policy, on the platform when given a policy image, and on the lab rig
when given a plan file. To get a key, run `platform-register`, which prints the `export` line, or
`account register`, which saves the key in the record the other commands read. Both run the device
flow of the provider that the platform names. In a checkout, run them through `uv run`. With a token
in `POSITRONIC_PLATFORM_CREDENTIAL`, `account register` registers with that token and runs no sign-in.
Its sign-in refuses a plain `http` platform that is not loopback unless you pass `--plaintext_http`. A
token from `POSITRONIC_PLATFORM_CREDENTIAL` goes to the platform as given, like the key of every other
command.

```bash
platform-register --alias=<display name>            # in a checkout: uv run platform-register
export POSITRONIC_PLATFORM_API_KEY=<the key it printed>

uv run positronic eval run --eval=<name> --policy-image=org/policy@sha256:… --org=<org>
uv run positronic eval run --from-file=positronic/cli/examples/rig_plan.yaml --org=<org>
uv run positronic eval run --from-file=positronic/cli/examples/yam_plan.yaml --org=<org>
uv run positronic eval status --id=<hex id>
uv run positronic eval list
uv run positronic eval cancel --id=<hex id>
uv run positronic eval station --id=<hex id> --station=<name>
uv run positronic eval catalog
uv run positronic eval download --id=<hex id> --output_dir=<dir>
```

`positronic/cli/examples/` runs the whole flow end to end.
`eval station` changes the station that runs the rest of a rig plan ([Choose the station](#choose-the-station)).
`eval list` takes filters and an order ([usage](../positronic/cli/eval/list.md)).
`eval download` downloads each file of a finished run ([usage](../positronic/cli/eval/download.md)).
`eval report`, `eval episodes` and `eval open` read the reports and the episodes of a run and open its pages ([usage](../positronic/cli/eval/pages.md)).
`eval share` makes, lists and closes the links that open a page of a run for a person with no account ([usage](../positronic/cli/eval/share.md)).

A command that fails exits with a status that tells whose fault the failure is:

| Status | Fault | Cases |
|---|---|---|
| 1 | the caller | the platform refused the request with a 4xx, no API key or a bad key, a quota used up, a run rejected at the door, a sign-in the provider refused (an unknown client id, a refused or expired code) |
| 2 | usage | the arguments are wrong before any call: an id that is not hexadecimal, a plan file that does not parse |
| 3 | the platform | a 5xx, an `internal_error` or `upstream_unavailable` code, no answer, a timeout, an answer the client cannot read, a replayed run that ended for a platform reason, an identity provider that is unreachable or unavailable, a platform that takes no sign-in this client can run |

Give each `eval run` that files on the platform a `--transaction-key`, or state `transaction_key` in the plan file.
The command can exit with status 3 after the platform filed the run, for example when the answer comes after
the client's timeout. Run the command again with the same key: the platform returns the run that it filed. A run
again without a key files a second run. The same key with a different request is refused as a conflict.

The read commands take `--json`: `eval status`, `eval list`, `eval catalog`, `eval report`, `eval episodes`, each
`eval share` command, and `account credits account`, `get-purchase`, `list-purchases`, `ledger`, `expiry` and `pricing`.
`account settings` and `eval station` take it too. They print the data as JSON on stdout. `eval list --json` prints
every page as one page, with `next` null. `eval catalog --json` prints the evals, the tasks and the embodiments as one object. `tasks` and
`embodiments` are null where the key may compose no plan, and `embodiments` is also null where
the platform does not list them. A refusal by the platform prints its error envelope as JSON on
stdout. Any other failure prints its message on stderr. The exit status is the same with and without `--json`.

An argument that a command does not declare, or a required argument that is missing, stops with a traceback
and status 1. `--help` lists the arguments of a command.

## Configuration

Calls go to `https://platform.positronic.ro` with nothing set. The environment carries the rest:

| Variable | Holds |
|---|---|
| `POSITRONIC_PLATFORM_URL` | a platform other than the default one, overridden per call by `--platform-url` |
| `POSITRONIC_PLATFORM_API_KEY` | the key `register` mints — read from the environment or the saved record, never an argument, so it reaches no process listing |
| `POSITRONIC_PLATFORM_CONFIG_DIR` | where `positronic account register` saves that record, else `~/.config/positronic-platform` |
| `POSITRONIC_PLATFORM_CREDENTIAL` | a token of the platform's identity provider, for `account register` in a script — read the same way, for the same reason. Without it, `account register` signs in itself |
| `POSITRONIC_PLATFORM_WORKOS_CLIENT_ID` | a WorkOS client other than the one the platform names, for both register commands |
| `POSITRONIC_PLATFORM_GITHUB_CLIENT_ID` | a GitHub OAuth app other than the platform's own, for both register commands |

The record's key and its platform are read one at a time. A command that names another platform, and
no key, sends the record's key to the platform it names. The client speaks one wire contract and runs
against any platform that serves it, but it is built for ours. You take the risk of another one.

Each side refuses a version of the other that is too old:

- Every request names the client's version in `X-Positronic-Client-Version`. The platform refuses a
  call with an API key from a client older than the oldest it accepts, with `bad_request` and the
  version to install. Upgrade `positronic`, or `positronic-platform-client` alone. Your own HTTP code that
  calls with an API key sends the header too.
- Every answer names the contract version the platform serves in `X-Positronic-Platform-Version`. The
  client refuses a successful answer that names none, or one older than
  `platform_client.client.MIN_PLATFORM_VERSION`.
  Before its first write, a client reads `auth.config` and checks the version there, so it sends no
  write to a platform it cannot read.

`leaderboards.list?tag=<tag>` names the leaderboards of one tag, and `leaderboards.get?leaderboard=<slug>`
reads one. From the command line, `positronic/cli/examples/nebius_competition/standings.py` prints the
leaderboards that rank `nebius_competition` runs, or the rows of one:

```bash
uv run positronic/cli/examples/nebius_competition/standings.py
uv run positronic/cli/examples/nebius_competition/standings.py --board=<slug>
```

From Python, `PlatformClient.list_leaderboards` and `.get_leaderboard` read them, the latter taking a
`LeaderboardRef`. Neither sends a key: a published leaderboard is readable by anyone.

A team row reads `<display name>#<user tag>`. Two rows can show the same name, so the user tag tells two
rows apart. It is the same on every leaderboard you appear on, so you find your own row by it. The name
has 1 to 64 characters after the spaces at its ends are removed, and no control or text-direction
character (Unicode Cc, or Bidi_Control). `--alias` refuses any other name before the sign-in, and the
platform refuses it too.

A row with `baseline` set is a reference model, and `baseline.publisher` names the organization that
released it. A baseline row has no `rank`. The `rank` of each other row gives the best and the worst
place it can take, and the leaderboard lists every row in score order.

The `submission` of a team row carries `replay`, a page that plays back the camera video of the
submission, with the task and outcome of each episode. The page opens without a key, and `replay` is
absent until the platform has built it. A submission that runs in more than one simulator also carries
`score_replays`: by the metric key of each score, one such page for each part of that score, with the eval
that the part ran, in part order. `part_replays` holds the page of the first part of each score, by the same
key. `replay` is then the page of the first part.

`replay.data_url` names the JSON object the page renders from. `about` identifies the submission,
and each episode carries its values and one absolute URL per camera video. A page on another origin
can read the object, the videos and the `leaderboards` routes with no key:

```json
{
  "title": "<board title> — 0ddba7",
  "url": "https://app.positronic.ro/v/<token>/",
  "about": [
    {"key": "board", "label": "Board", "value": "<slug>"},
    {"key": "eval", "label": "Eval", "value": "<eval>"},
    {"key": "tag", "label": "Tag", "value": "0ddba7"},
    {"key": "submission_id", "label": "Submission", "value": "<hex id>"},
    {"key": "primary_score", "label": "success_rate", "value": 0.35}
  ],
  "columns": [{"key": "task", "label": "Task"}, {"key": "outcome", "label": "Outcome"}],
  "episodes": [
    {
      "index": 0,
      "values": {"task": "<task>", "outcome": "Success"},
      "duration_s": 24.1,
      "videos": [
        {
          "camera": "image.exterior",
          "url": "https://app.positronic.ro/v/<token>/episodes/0/image.exterior.mp4",
          "src": "episodes/0/image.exterior.mp4",
          "width": 640,
          "height": 360,
          "duration_s": 24.1
        }
      ]
    }
  ]
}
```

`columns` labels the keys of each episode's `values`. `src` is the video's path relative to the
object. Every video of an episode starts at the episode's first camera frame, so one clock plays them
together.

## From Python

```python
from platform_client.client import PlatformClient
from platform_client.eval_plan import plan_of_image
from platform_client.ids import OrgSlug
from platform_client.policy_images import PolicyImage
from positronic_evals.evals import EvalRef

with PlatformClient(api_key=key) as client:
    plan = plan_of_image(PolicyImage('org/policy:v1'), EvalRef('<eval>'), org=OrgSlug('<org>'))
    created = client.create_submission(plan)
    view = client.get_submission(created.submission_id)
```

The platform resolves the image reference to a digest at submission and records it as
`policy_image_digest`, so a tag is safe for the run: the run uses the bytes the tag named at that
moment. Pin by digest to know which image was scored.

An **eval** is the whole of what a submission chooses: it names a task suite and the embodiment that
runs it — one simulator, or one real robot — so there is no second axis to get wrong. The platform
owns the set of names, and `PUBLIC_EVALS` names only the public ones. Do not copy a name from a
document; read it from the platform:

- `leaderboards.list` needs no key. Each leaderboard of a simulator names the eval it ranks.
  `PlatformClient.list_leaderboard_evals` reads the slug and the eval of each leaderboard alone. It also
  reads a leaderboard whose other fields this client version refuses.
- `submissions.create` with a name the platform does not offer raises a `PlatformError` whose
  `evals` carries every eval on offer, with a leaderboard or without one.

Ids are 64-bit ints in Python and bare lowercase hex on the wire; closed sets are `IntEnum`s carried
as slugs. A non-2xx response raises `PlatformError`, which carries the parsed error envelope: `code`
for a program, `message` for a human, `reason_code` where a terminal caller fault has one, `quota`
where a 429 names the rule that refused the request, and `evals` where the eval asked for is not one
of them. A response with no envelope, such as a proxy's HTML page, still raises `PlatformError`: the
client builds an `internal_error` envelope around the raw body and sets `synthesized_envelope`.
`ReasonCode.is_platform_fault` says whether a reason is the platform's fault, which refunds the quota,
or the caller's, which charges it.

`submissions.get` answers one model per status. A finished run reads its score off `scores` and its
outputs off `artifacts`. A failed run reads `reason_code` and `reason`, and `artifacts` links the
records the run wrote: `result` is its outcome, and `diagnostics` says why its policy failed. A
failed run that published episodes before it failed also carries `scores` over those episodes, and
`episodes` counts them against the episodes that the run asked for. `policy_log` is the policy
container's own output, and a finished or failed run carries it. Each link is a signed URL, because
the submitter holds no credential for the bucket. `artifacts` is absent on a run that wrote nothing,
`diagnostics` on a run whose record was not written, and `policy_log` on a run whose log is empty
([What `policy_log` holds](../docs/submit-a-policy-image.md#what-policy_log-holds)).

A running run reads `running_since`. A finished, failed or cancelled run reads the same time as
`started_at`, and that field is absent where the platform recorded no start. A short run can start
and finish between two reads, so `started_at` tells a reader that never saw `running` that the run
did run.

`evals` lists what the view shows for each eval of the submission, as an `EvalView`: the `eval`, its
`status`, `scores`, `artifacts`, `episodes` and `runs`. A submission of one eval has one entry. A
submission of an eval made of several evals has one entry per part, in the order of its parts. The wire
carries these fields only in `evals`. `scores`, `artifacts`, `episodes` and `runs` on the view are Python
properties that read the first entry, and a dump of the view does not hold them. A platform that sends no
`evals` gives one entry, built from those fields.

`submissions.artifacts` lists what a finished run wrote, one page at a time. It also lists a failed
run that carries `scores`. Each entry names its `key` under the submission's own prefix, its `size`,
and a signed `url` that expires. Pass `prefix` to keep the page to one part of the tree. To find
the episodes, read `result.json`. Its `episode_locations` lists their addresses. Where it is absent,
`attempt_location` gives the address. Pass `after` with the `next` of the page before it to read the rest. Pass `eval`
to list the records of one eval of a submission of several; without it, the page lists the first. The route
refuses an `eval` that the submission does not run. A platform that sends no `evals` ignores `eval`. The route
refuses every other run: a run still going has a part-written prefix, and a run that failed with no
`scores` reads its records off `submissions.get`. It also lists a finished rig plan, for the account
that filed it (§Eval plans).

`partial=true` also lists a rig plan that runs, that waits for its labels, or that was cancelled or failed. The
page then holds the whole recording of each episode so far that counts or that waits for its label. `complete` is
false on each page, also on the last one, until the plan ends. For a cancelled or failed plan, it is also false
while a late label can bring back a recording. A list is whole only where each of its pages is complete. An episode
that the lab rejects leaves the list and runs again, and its new recording has another key.

`users.me` reports the plan's rules as a list of `QuotaLimit`, each with its own key, window and
subject; `MeResponse.quota_for(QUOTA_SUBMISSIONS_DAY)` reads one by key, from the keys the package
publishes beside `QuotaLimit`.
