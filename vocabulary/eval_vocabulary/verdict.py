"""The verdict that counts for an episode, read from the records in its statics that can hold one.

An episode can hold three verdicts: the operator's, a provisional automatic one, and a final label that review
gives. `verdict_of` returns the verdict of the first record in an order that holds one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, NamedTuple, NotRequired, TypedDict, cast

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
    # A `VerdictSource` word.
    source: NotRequired[str]
    # The format version of the record.
    v: NotRequired[int]
    # An ISO 8601 time.
    decided_at: NotRequired[str]


class Record(StrEnum):
    """A place in an episode's statics that can hold a verdict."""

    # `FINAL_LABEL`.
    FINAL_LABEL = 'final_label'
    # `PROVISIONAL_VERDICT`.
    PROVISIONAL = 'provisional'
    # `OUTCOME` and `SUCCESSFUL_ITEMS`: the operator's score.
    OPERATOR = 'operator'


DEFAULT_ORDER: tuple[Record, ...] = (Record.FINAL_LABEL, Record.PROVISIONAL, Record.OPERATOR)


class VerdictSource(StrEnum):
    """Who gave a verdict."""

    # The operator scored the episode at the robot.
    OPERATOR = 'operator'
    # A person labeled the recording after the episode.
    LABELER = 'labeler'
    # An automatic labeler. A person's label can replace its verdict.
    AI = 'ai'


class Verdict(NamedTuple):
    """The verdict of one record. Each field but `outcome` and `provisional` is None where the record holds no value
    for it."""

    # An `Outcome` word, as the record holds it. `ABSENT` where no record in the order holds a verdict.
    outcome: str
    items: int | None
    # A `VerdictSource` word.
    source: str | None
    record: Record | None
    provisional: bool
    version: int | None
    decided_at: str | None


NO_VERDICT = Verdict(
    outcome=ABSENT, items=None, source=None, record=None, provisional=False, version=None, decided_at=None
)


def verdict_of(statics: Mapping[str, Any], order: Sequence[Record | str] = DEFAULT_ORDER) -> Verdict:
    """The verdict of the first record in `order` that holds one, else `NO_VERDICT`. A name in `order` that is not a
    `Record` raises `ValueError`."""
    for record in [Record(name) for name in order]:
        verdict = _read(statics, record)
        if verdict is not None:
            return verdict
    return NO_VERDICT


def _read(statics: Mapping[str, Any], record: Record) -> Verdict | None:
    match record:
        case Record.FINAL_LABEL:
            return _from_record(statics.get(FINAL_LABEL), record, default_source=None, provisional=False)
        case Record.PROVISIONAL:
            return _from_record(
                statics.get(PROVISIONAL_VERDICT), record, default_source=VerdictSource.AI, provisional=True
            )
        case Record.OPERATOR:
            outcome = statics.get(OUTCOME)
            if outcome is None:
                return None
            return Verdict(
                outcome=outcome,
                items=statics.get(SUCCESSFUL_ITEMS),
                source=VerdictSource.OPERATOR,
                record=record,
                provisional=False,
                version=None,
                decided_at=None,
            )


def _from_record(value: Any, record: Record, default_source: VerdictSource | None, provisional: bool) -> Verdict | None:
    if value is None:
        return None
    held = cast(VerdictRecord, value)
    return Verdict(
        outcome=held['outcome'],
        items=held.get('items'),
        source=held.get('source', default_source),
        record=record,
        provisional=provisional,
        version=held.get('v'),
        decided_at=held.get('decided_at'),
    )
