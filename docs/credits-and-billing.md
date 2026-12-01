# Credits and billing

Credits pay for a private evaluation: a plan that you file with us for an organization (`--org`, or
`request_type: private_eval`). These runs cost no credits:

- An evaluation that you run on your own machine.
- A public competition run (`nebius_competition`). It counts against a daily quota.
- A plan of an organization on invoice terms (`packaged`).

The rest of this guide is about private evaluations that credits pay for. The
[pricing page](https://console.positronic.ro/pricing) shows the current rates and the price of one
credit.

## Credits

- Credits belong to an organization. Each account has a personal organization.
- Buy credits on your [account page](https://console.positronic.ro/account).
- A coupon (also a voucher) is a code that adds credits to your personal organization. Redeem it on
  your account page, or with `positronic account redeem` ([Coupons](../client/README.md#coupons)).
- To ask for welcome credits, write to hi@phail.ai. Give your user id and what you plan to
  evaluate.
- Credits expire 12 months after the organization last got credits from a purchase, a coupon or a
  grant.
- Accept the [platform terms](../client/README.md#platform-terms) before you buy credits or file a
  plan.

[Credit accounts](../client/README.md#credit-accounts) gives the commands that show the balance and
the holds.

## The cost of a real-robot episode

Each episode costs a setup fee, plus a rate for each minute of its recorded time. We round the
recorded time of each episode up to a multiple of 10 seconds. The pricing page shows the setup fee
and the rate.

The recorded time is the time that the robot recording covers. The setup fee includes scene setup
and robot reset. Time in the queue costs nothing.

For example, take a setup fee of 2 credits and a rate of 1 credit a minute. An episode of 61 seconds
rounds up to 70 seconds, and costs 2 + 70/60, about 3.17 credits.

## The hold

When you file a plan, we hold the most that the plan can cost. For each episode, that is the setup
fee plus the time limit of the episode (`cap_per_episode_sec`), rounded up to 10 seconds. With the
rates above, 4 episodes with a 90-second limit hold 4 × (2 + 1.5) = 14 credits.

- If your available credits do not cover the hold, we refuse the plan with
  `insufficient_credits`.
- The rates of a plan stay as they were when you filed it.
- `PlatformClient.resolve_plan` gives the hold before you file, in `credit_quote`
  ([Eval plans](../client/README.md#eval-plans)).

## The charge

When the plan ends and its recordings upload, we charge the recorded episodes and release the rest
of the hold. A plan that you cancel before it starts costs nothing. A plan that
you cancel while it runs costs the episodes that it recorded.

You pay only for an episode that leaves a usable recording:

| Episode | Charge |
| --- | --- |
| The policy runs, and finishes the task or fails it. If the arm hits an object, the episode fails | Setup fee and recorded time |
| The episode fails for a reason on our side | Nothing. The episode runs again |
| The policy crashes before the first step, or its image does not pull | Nothing. The episode runs again |
| The robot recording is missing or incomplete | Nothing |

An episode that ends with an error runs again after a short wait. After three errors on one
episode, the run stops. When you file a plan, we read each image. If your registry refuses an image,
we refuse the plan and give the reason.

## When a plan runs

We run and score each real-robot plan. The plan waits in the queue until a rig is free.
`positronic eval status` shows the place of the plan in the queue.

We run an `image` endpoint, so you do not need to be online. A `remote` endpoint is your
own server, and it must answer while the plan runs.

## Simulation

A simulator episode of a private evaluation costs a setup fee, plus a rate for each minute of its
simulated time, rounded up to a multiple of 10 seconds. The rates depend on the simulator, and on
where your policy runs: on our GPU or on your own server. A simulator plan also holds credits when
you file it, and we charge it when it ends.
