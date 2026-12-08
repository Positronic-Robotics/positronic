# positronic-eval-vocabulary

The words an attended rollout writes into an episode, and what they mean.

An operator scores an episode and marks how far the arm got. Both reach the recording as strings —
`eval.outcome` and the `progress.state` signal — and several programs then read them back: the
console that wrote them, the viewer that colours them, a report that counts them, a coordinator that
has no robot installed at all.

An episode keeps its statics in one file and its id in another. A labeler reads from them how the
trial ended, who ended it, the task and the id. It reads how long the trial ran from the times in the
signal files. The RoboLab labeler also reads the subtasks that the trial completed from the `subtask`
signal, and the ABC progress reader reads ABC's progress from the `task_eval.reward` signal. `eval_vocabulary.episode` names the files, the keys and that signal. `eval_vocabulary.timeline`
names the timelines whose columns hold those times, and the order in which a reader picks one.

This distribution defines those words once. It depends on nothing, so any of those
programs installs it alone.

```python
from eval_vocabulary.outcome import ABSENT, OUTCOME, is_scored

outcome = episode.get(OUTCOME, ABSENT)
scored = is_scored(outcome)
```

A reader is tolerant and a writer is strict. A program that writes a verdict constructs `Outcome`,
so a word outside this vocabulary raises where it is written. A program that reads one takes the
string as it finds it, because a recording may predate a word this copy knows.

## The verdict that counts

An episode can hold three verdicts in its statics. `eval.outcome` and `eval.successful_items` hold the operator's
score. `eval.provisional_verdict` holds an automatic verdict that review can replace. `eval.final_label` holds the
verdict after review. An edit can add the last two after the recording.

`verdict_of` returns the verdict that counts: the outcome, the item count and the time of the decision. It reads
the final label, else the provisional verdict, else the operator's score. An episode with none of them gives
`UNSCORED`.

```python
from eval_vocabulary.verdict import verdict_of

verdict = verdict_of(episode)
```

In `positronic`, the `dataset` config of `positronic.cfg.verdict` adds the keys `verdict.<field>` to each episode,
one for each field of `Verdict`. Run the module to print one JSON line for each episode:

```bash
python -m positronic.cfg.verdict --dataset.base.path=s3://<profile>@<bucket>/<prefix>/
```
