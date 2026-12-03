# Blended DAgger

This note designs blended DAgger, a second selector beside `Dagger` ([`dagger.py`](../dagger.py)), with the same
`base` and `manager` children. It mixes their commands by a weight, and does not switch. Blending is a separate block:
a run with no blend behaves as `Dagger` does, and `Dagger` stays as it is. Each claim names its source: a code path, a
paper in [References](#references), the record design (*design*), its *council review*, or *inference*, a proposal of
this note. The rig code (`positronic/dagger/`, `positronic/teleop/service.py`) is on `dagger/integration` and in #1512.

## What blended DAgger is

- `Dagger` gives the whole robot to the manager at each step in which the manager has commands (code: `Dagger.run`).
  So the person gates each intervention, as in HG-DAgger [2] (inference).
- DAgger [1] mixes the expert and the learner in round `i` by a weight: `π_i = β_i π* + (1 − β_i) π̂_i`. The paper
  says that `π_i` "queries the expert to choose controls a fraction of the time" (paper [1], Section 3). So `β_i` is a
  chance of a switch, not a mix of commands.
- Policy blending [3] mixes the user input `U` and the robot prediction `P` by an arbitration `α` from 0 to 1. The
  paper proposes that `α` rises with the confidence of the prediction (paper [3]).
- BlenDAgger [4] puts blending into DAgger. During an intervention that the person starts, the robot executes
  `(1 − α_t) a_human + α_t a_policy`. `α_t` comes from the similarity of the two actions and from the uncertainty of
  the policy. The executed action is the training label. With `α_t = 0` it is HG-DAgger (paper [4]).

Blended DAgger here follows [4]. On each step the selector sends `mix(manager, base, w)` to the rig (inference):

- `w` is the manager weight, from 0 to 1. At 0 the base drives alone, and at 1 the manager drives alone. [4] names
  the share of the policy `α_t`, so `w = 1 − α_t`.
- `w` is 0 while the manager has no commands. So the person starts each intervention, as in `Dagger`.
- With `w = 1` at each intervention, the selector sends the commands that `Dagger` sends.

The mix needs one action space (inference). A pose mixes by linear interpolation of the position and by slerp of the
rotation. A joint target and a grip mix linearly. A delta moves the arm once (code: `_Hold._merge`), so the selector
refuses a delta, and two command types on one channel. A child at weight 0 gives no command, so at `w = 1` the rig
gets the whole manager step, as in `Dagger`. At `0 < w < 1`, a channel that one child sends alone takes its command.
positronic-next has a mix plug-in, `Blend.mix` (code: positronic-next `positronic/policy/blend.py`).

## Who sets the weight

A weight source gives a goal for `w` on each step. The selector uses the goal only while the manager has commands
(inference). Three sources fit:

- **A schedule.** The round driver gives each round one `w`, and `w` falls from round to round, as `β_i` in [1]
  (inference). It needs no new model output and no new headset input.
- **The confidence of the model.** The base sends a confidence in its step outputs, and the goal is `1 − confidence`
  (inference). [3] and [4] tie the weight to confidence. positronic-next moves the weight toward `1 − confidence` while
  the clutch is on (code: positronic-next `positronic/policy/blended.py`, `_move_weight`).
- **The person.** A headset input, for example the trigger, sets the goal (inference). The teleop service has no such
  input (code: `positronic/teleop/service.py`).

## What each step records

The names below come from the record design for DAgger and its council review (owner pages, 2026-12-02). They are
not built, and the final names come from that design.

- `Dagger` records `policy.dagger.active_policy` on the first step and at each change of owner, and the outputs of the
  selected step only (code: `Dagger.run`). The harness records each output as `policy.<name>` (code: `harness.py`).
- The design records `policy.control.source` on each step: the role that the selector picked, or `none` when a layer
  such as the hold gave the rig other commands. The commands of the role that did not drive go under
  `policy.shadow.<role>.<channel><suffix>`, and the outputs of each child under `policy.<role>.<output>` (design).
- A blend adds `policy.control.weight`, the value of `w`, and `policy.control.uses` (design). A mixed step records the
  source `mix`, with `uses` and `weight` (owner choice, 2026-12-02). It is not `none`, because `none` means a hold. It
  is not `base`, because the rig did not get the commands of the base. So a reader handles one more source value.
- The emitted commands are the mix. The blend keeps its inputs as shadow values: the base commands on each step, and
  the manager commands at `0 < w < 1` (inference). The confidence of the base lands as `policy.base.<output>`.

## The step limit, the holds, the ends and help

- **The step limit.** `SwitchHold` holds the rig after each change of owner while the commands of the new owner are over
  the `StepLimit` (code: `positronic/dagger/hold.py`). A blend has no change of owner. So the selector moves `w` only as
  far as the mixed command stays within the step limit of the measured state (inference; positronic-next does so in
  `BlendedEpisode._reachable`). When the command at the current `w` is over the limit, the rig keeps its last commands,
  and the source is `none`, as for `SwitchHold` in the design (inference).
- **The manager hold.** A release of the clutch holds the arm. B takes over and holds each arm until the clutch. A lost
  headset holds each arm, also while the base drives (code: `positronic/teleop/service.py`, `dagger` README on #1512).
  A held target mixed with the base moves the arm, and the person expects no motion (inference).
- **The rule for a hold.** The manager names a hold in its step outputs, and a hold sets `w` to 1 until it ends
  (inference). The teleop client sends no such output (code: `positronic/dagger/teleoperator.py` on #1512). After a
  lost headset, `w` goes back to 0 only at Hand back, as the service gives the rig back only then (code: README).
- **The end of the person.** A `complete` or a `give_up` of the manager ends the rollout at once in `Dagger` (code:
  `Dagger.run`). The blended selector does the same at each `w` (inference).
- **The end of the base.** In `Dagger`, a base that ends during an intervention ends the rollout at Hand back (code:
  `Dagger.run`). In a blend at `w = 0`, the end returns at once. At `w > 0`, `w` goes to 1, and the end returns at
  Hand back (inference). positronic-next keeps the end of a policy with no weight (code: `BlendedEpisode._take_policy`).
- **A help request.** A planned hook of `Dagger` (task "Let Dagger's policies see who drives and ask for help") gives
  each child who drives, the help request of the base and the answer of the manager. The rig holds while a request
  waits. The request lands as `policy.base.help` (source: the task brief and the record design; not in the code).
- **Help in a blend.** Each child gets `w` in place of who drives. A help request takes the share of the base, and the
  rig holds while it waits. After the takeover, `w` is 1 and the weight source is off until Hand back (inference;
  positronic-next: `BlendedControl.policy_asks_help`). ThriftyDAgger [6] asks for help at novel or risky states
  (paper [6]). A low confidence raises `w` with no hold, so it is a softer request (inference).

## Training labels

The DAgger reader cuts training episodes on `policy.dagger.active_policy` and the instruction, and drops each held step.
The labels are the commands that the rig got (code: `positronic/dagger/reader.py`). For a blended record, the reader
cuts on `policy.control.weight` (inference). Three label rules fit:

1. **Blended commands.** Each run of steps with `w > 0` is an episode, and the label is the mixed command (inference).
   [4] trains on the executed blended action. Its ablation "Human action targets" gave lower success (paper [4]).
2. **Full takeovers only.** Only steps with `w = 1` are episodes, as in HG-DAgger [2] (inference). The positronic-next
   reader does this (code: positronic-next `extensions/dagger/src/dagger/reader.py`, `DESIGN.md`).
3. **The commands of the person.** The label is the manager shadow command, not the mix (inference). [4] tested a near
   variant and found it worse (paper [4]).

The license rule drops a record when a source that drove has a refused license (code: `positronic/dagger/license.py`).
In a blend, the base drove at each step with `w < 1`, and the manager at each step with `w > 0`, as
`policy.control.uses` says (inference). positronic-next has the same `control.uses` (code: positronic-next `DESIGN.md`).

## Play a record again with another selector

The record design proposes two blocks (design, Q3). Nobody builds them until the owner asks.

- `Recorded(episode, role)` is a policy that plays the recorded commands of one role: the rig commands at a step whose
  `policy.control.source` names the role, else its `policy.shadow.<role>.*` samples.
- `play(episode, policy, writer)` feeds the recorded observations to any policy, and records the same names. `play` in
  `positronic/offboard/replay_episode.py` feeds one policy and only prints its commands (code).
- So `play(ep, Blend(Recorded(ep, 'base'), Recorded(ep, 'manager')), writer)` replays a blend on the two recorded
  streams. A live model can take the place of the recorded base. The reader reads the replay record as a live record.
- `Recorded` answers by time with the commands of the last recorded step at or before the call. It wakes at the next
  step where the commands of the role change, a release included. It states the pose frames of the role, and gives
  back its outputs and the recorded end (council review, change 3).
- `play` cannot repeat an episode step for step. The harness polls at most every 5 ms (code: `MIN_POLL_PERIOD_SEC` in
  `harness.py`), and `play` merges the steps at one instant. So a test compares the source and the commands of each
  replay step with the source episode at that time (council review, change 4).
- `play` has no inference charge setting (code: `_LimitedExecutor` in `replay_episode.py` fixes it). So a live model
  answers with no delay on the episode clock, and the recorded remote base had a real delay (council review, change 8).
- The replay is open loop: the next observation does not follow the new choice. The record has the commands of the
  person only on the steps that the person drove, so a selector can differ from the record only there (council review,
  Question 4). For "what would have happened", run the other selector in the simulator.
- The design gives the replay about 190 lines of code (design, Q6). The rules above, the charge and the new test add to
  it (council review, Question 6). So it is about 300 lines of code and 300 of tests (inference, an estimate).

## ASPIRE as the base

- ASPIRE [5] is a system in which coding agents write and repair robot programs (paper [5]). positronic-next runs its
  CapApi programs as the base, with a scripted helper (code: positronic-next `extensions/aspire/README.md`). In
  positronic, the ASPIRE server is an open PR stack that starts at #1284.
- ASPIRE fits as the base, not as the manager: each chunk has commands, so as the manager it drives each step
  (inference, from `Dagger.run`). A program gives no confidence, so its weight comes from a schedule or the person.
- A program move ends when the arm arrives, stops or times out. The still time and the timeout count driving time
  only. A drop ends a move `interrupted` (code: positronic-next `extensions/aspire/README.md`, "How a call runs").
- In a blend the arm goes to the mix, not to the program target. So a move can end `stopped` or `timeout`, and the
  program can give up (inference). So the program gets `w` from the help hook, and counts driving time only at `w = 0`.
- The rounds train a model, not an ASPIRE program. So a blend on ASPIRE gives data for another policy (inference).

## Open choices for the owner

- "weight is the person's share" or "weight is the model's share"
- "schedule first", "confidence first" or "person sets the weight first"
- "train on blended commands", "train on full takeovers only" or "train on the person's commands"
- "a hold gives the person full weight"
- "help gives the person full weight until hand back"
- "base end waits for hand back"
- "replay from recorded base commands" or "replay with the model again"
- "mix in the selector" or "mix in a plug-in"
- "ASPIRE gets the weight"
- "call it `BlendedDagger`"

## References

1. S. Ross, G. J. Gordon, J. A. Bagnell. "A Reduction of Imitation Learning and Structured Prediction to No-Regret
   Online Learning". AISTATS 2011. [arXiv:1011.0686](https://arxiv.org/abs/1011.0686).
2. M. Kelly, C. Sidrane, K. Driggs-Campbell, M. J. Kochenderfer. "HG-DAgger: Interactive Imitation Learning with Human
   Experts". ICRA 2019. [arXiv:1810.02890](https://arxiv.org/abs/1810.02890).
3. A. D. Dragan, S. S. Srinivasa. "A policy-blending formalism for shared control". The International Journal of
   Robotics Research 32(7), 2013. [doi:10.1177/0278364913490324](https://doi.org/10.1177/0278364913490324).
4. C. Smith, G. Sun, H. Admoni, Z. Erickson. "BlenDAgger: Blended Shared Control for Interactive Imitation Learning".
   2026. [arXiv:2609.37599](https://arxiv.org/abs/2609.37599).
5. R. Lu et al. "ASPIRE: Agentic /Skills Discovery for Robotics". 2026.
   [arXiv:2607.00272](https://arxiv.org/abs/2607.00272). Code: [NVlabs/ASPIRE](https://github.com/NVlabs/ASPIRE).
6. R. Hoque, A. Balakrishna, E. Novoseller, A. Wilcox, D. S. Brown, K. Goldberg. "ThriftyDAgger: Budget-Aware Novelty
   and Risk Gating for Interactive Imitation Learning". CoRL 2021. [arXiv:2109.08273](https://arxiv.org/abs/2109.08273).
