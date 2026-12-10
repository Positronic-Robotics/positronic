"""The verdict that counts for an episode, read from its statics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple, TypedDict, cast

from eval_vocabulary.outcome import ABSENT, OUTCOME, SUCCESSFUL_ITEMS

# The static that holds the verdict after review, as a `VerdictRecord`. A null value holds none.
FINAL_LABEL = 'eval.final_label'
# The static that holds an automatic verdict that review can replace, as a `VerdictRecord`. A null value holds none.
PROVISIONAL_VERDICT = 'eval.provisional_verdict'


class VerdictRecord(TypedDict):
    """The value of `FINAL_LABEL` and of `PROVISIONAL_VERDICT`. A writer can add fields, and a reader skips them."""

    # An `Outcome` word.
    outcome: str
    items: int | None


class Verdict(NamedTuple):
    """The verdict that counts for an episode."""

    # An `Outcome` word, as the episode holds it. `ABSENT` where the episode holds no verdict.
    outcome: str
    items: int | None


NO_VERDICT = Verdict(outcome=ABSENT, items=None)


def verdict_of(statics: Mapping[str, Any]) -> Verdict:
    """The final label of the episode, else its provisional verdict, else the operator's score, else `NO_VERDICT`."""
    for key in (FINAL_LABEL, PROVISIONAL_VERDICT):
        value = statics.get(key)
        if value is not None:
            record = cast(VerdictRecord, value)
            return Verdict(outcome=record['outcome'], items=record.get('items'))
    outcome = statics.get(OUTCOME)
    if outcome is None:
        return NO_VERDICT
    return Verdict(outcome=outcome, items=statics.get(SUCCESSFUL_ITEMS))
