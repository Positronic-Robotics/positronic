"""Add the verdict that counts to each episode of a dataset, and list the verdicts.

Usage:
    # The final label, else the provisional verdict, else the operator's outcome:
    uv run --locked python -m positronic.cfg.verdict --dataset.base.path=s3://<profile>@<bucket>/<prefix>/
    # Only a reviewed or an operator verdict:
    uv run --locked python -m positronic.cfg.verdict --dataset.base.path=~/datasets/<name> \\
        --dataset.verdict=@positronic.cfg.verdict.human_only
    # Any order of the records:
    uv run --locked python -m positronic.cfg.verdict --dataset.base.path=~/datasets/<name> \\
        --dataset.verdict.order='["operator","final_label"]'
"""

import json
from collections.abc import Callable
from typing import Any

import configuronic as cfn
import pos3
from eval_vocabulary.verdict import DEFAULT_ORDER, Record, Verdict, verdict_of

from positronic.dataset import Dataset, Episode
from positronic.dataset.episode import META_UID
from positronic.dataset.transforms import TransformedDataset
from positronic.dataset.transforms.episode import Derive, EpisodeTransform, Group, Identity

from . import ds

# The transform adds the key `<VERDICT_PREFIX><field>` for each field of `Verdict`.
VERDICT_PREFIX = 'verdict.'


def verdict_key(field: str) -> str:
    """The episode key that holds the `Verdict` field `field`."""
    return f'{VERDICT_PREFIX}{field}'


@cfn.config(order=list(DEFAULT_ORDER))
def verdict(order: list[str]) -> EpisodeTransform:
    """Add the verdict of the first record in `order` that holds one, as `verdict_of` reads it."""
    records = tuple(Record(name) for name in order)
    return Derive(meta={}, **{verdict_key(field): _field_of_verdict(records, field) for field in Verdict._fields})


def _field_of_verdict(order: tuple[Record, ...], field: str) -> Callable[[Episode], Any]:
    return lambda episode: getattr(verdict_of(episode, order), field)


human_only = verdict.override(order=[Record.FINAL_LABEL, Record.OPERATOR])
operator_only = verdict.override(order=[Record.OPERATOR])


@cfn.config(base=ds.local_all, verdict=verdict)
def dataset(base: Dataset, verdict: EpisodeTransform) -> Dataset:
    """`base` with the keys of `verdict` added to each episode."""
    return TransformedDataset(base, Group(Identity(), verdict))


@cfn.config(dataset=dataset)
def list_verdicts(dataset: Dataset) -> None:
    """Print one JSON line for each episode: its uid and its verdict."""
    for episode in dataset:
        line = {META_UID: episode.meta[META_UID]}
        line.update({field: episode[verdict_key(field)] for field in Verdict._fields})
        print(json.dumps(line))


if __name__ == '__main__':
    with pos3.mirror():
        cfn.cli(list_verdicts)
