# Credits and billing

You pay for an evaluation with credits. This page tells how credits work, what a run costs, and
what the platform charges. The [pricing page](https://console.positronic.ro/pricing) shows the
current rates and the price of one credit.

## How credits work

- Credits belong to an organization. Each account has a personal organization, and its credits pay
  for the plans that you file under it.
- Buy credits on your [account page](https://console.positronic.ro/account). The credits arrive
  when the payment is confirmed. A browser redirect alone adds no credits.
- A coupon is a code that adds a number of credits. Some mails call it a voucher. Enter the code on
  your account page, or run `positronic account redeem --code=<code>`. The credits go to your
  personal organization.
- To ask for welcome credits, write to hi@positronic.ro. Give your user id and what you plan to
  evaluate. We read each request.
- There is no separate free run. Credits pay for each run, the first run included.
- Credits expire 12 months after credits were last added to the organization. A purchase, a coupon
  and a grant add credits. A hold or a charge does not change the date.
- A purchase and a real-robot plan need the current platform terms. `positronic account terms`
  shows them.

`positronic account credits account --org=<org>` shows the balance, the credits on hold and the
tariff. [Credit accounts](../client/README.md#credit-accounts) tells the commands and the API.

## What a run on a real robot costs

Each episode costs a fee, plus its recorded time at a rate for each minute. The platform rounds the
recorded time of each episode up to a multiple of a step, for example 10 seconds. The pricing page
shows the fee, the rate and the step.

The recorded time is the time that the recording of the robot covers. The time to set up the scene,
to reset the robot and to wait in the queue costs nothing.

For example, take a fee of 2 credits for each episode and 1 credit for each minute. An episode of
61 seconds rounds up to 70 seconds. It costs 2 + 70/60 credits, about 3.17 credits.

## The hold when you file a plan

When you file a plan, the platform holds the most that the plan can cost. For each episode, that is
the fee plus the time limit of the episode (`cap_per_episode_sec`), rounded up to the step.

For example, a plan of 4 episodes with a 90-second limit holds 4 × (2 + 1.5) = 14 credits. The
final charge is 14 credits or less.

- The hold keeps the credits for this plan. Another plan cannot use them.
- If your available credits do not cover the hold, the platform refuses the plan with
  `insufficient_credits`. It files no plan and holds nothing.
- The tariff of a plan does not change after you file it.
- To see the hold before you file, read `credit_quote` from `PlatformClient.resolve_plan`
  ([Eval plans](../client/README.md#eval-plans)).

## When the platform charges

When the plan ends, the platform charges the recorded episodes. In the same step, it releases the
rest of the hold to your available credits. The platform charges only after the recordings of the
plan upload.

- If you cancel a plan before it starts, it costs nothing.
- If you cancel a plan while it runs, the platform charges the episodes that it recorded, and
  releases the rest of the hold.
- The charge is never more than the hold.

## What is charged and what is not

You pay only for an episode that leaves a usable recording.

| What happens | Charge |
| --- | --- |
| The policy runs and finishes the task | The fee and the recorded time |
| The policy runs and does not finish the task | The fee and the recorded time |
| A safety stop, for example when the arm hits an object. The episode counts as failed | The fee and the recorded time |
| The registry refuses the image when you file the plan. The platform files no plan | Nothing |
| The policy crashes before the first step, or its image does not pull on our machine. The episode records nothing | Nothing |
| The operator discards the episode, or presses the emergency stop | Nothing. The episode runs again |
| The recording of the robot is missing or incomplete | Nothing |

## Failed runs and retries

- The platform reads each image of the plan when you file it. If the registry refuses an image,
  the platform refuses the plan, and you get the reason.
- An episode that ends with an error records nothing. The platform offers it again after a short
  wait.
- If one episode fails with an error three times, the run stops. The platform charges only the
  recorded episodes.
- A policy that runs and does not finish the task makes a failed episode, not an error. The
  platform charges it.

## The time limit of an episode

On a real robot, `cap_per_episode_sec` is the window of each episode. The window runs on the wall
clock from the start of the episode. It includes the time of each call to your policy: the clock
does not stop while your policy computes.

When the window ends, the episode ends, also while a call waits for its answer. An episode that
ends this way without the task done counts as failed. A plan sets no limit on one call. Your policy
gets JPEG frames unless your server asks for raw frames, and raw frames make each call slower
([Implement your own server](connect-your-model.md#implement-your-own-server)).

## When a plan runs

An operator runs each real-robot plan and scores it. Your plan waits in the queue and starts when a
rig is free. Other plans share the rig, so the platform gives no start time. `positronic eval status`
shows the place of the plan in the queue.

You do not need to be online for an `image` endpoint: the platform runs your image. A `remote`
endpoint is your own server, and it must answer while the plan runs.

## Simulation

A hosted simulator run costs credits too. Each episode costs a fee, plus its simulated time at a
rate for each minute. The rates depend on the simulator, and on where your policy runs: on our GPU
or on your own server. The pricing page shows them. A simulator plan also holds credits when you
file it, and the platform charges it when it ends.
