"""Add the verdict that counts to each episode of a dataset, and list the verdicts.

Usage:
    uv run --locked python -m positronic.cfg.verdict --dataset.base.path=s3://<profile>@<bucket>/<prefix>/
    uv run --locked python -m positronic.cfg.verdict --dataset.base.path=~/datasets/<name>
"""

import json
from collections.abc import Callable
from typing import Any

import configuronic as cfn
import pos3
from eval_vocabulary.verdict import Verdict, verdict_of

from positronic.dataset import Dataset, Episode
from positronic.dataset.episode import META_UID
from positronic.dataset.transforms import TransformedDataset
from positronic.dataset.transforms.episode import Derive, Group, Identity

from . import ds

# The transform adds the key `<VERDICT_PREFIX><field>` for each field of `Verdict`.
VERDICT_PREFIX = 'verdict.'


def verdict_key(field: str) -> str:
    """The episode key that holds the `Verdict` field `field`."""
    return f'{VERDICT_PREFIX}{field}'


def _field_of_verdict(field: str) -> Callable[[Episode], Any]:
    return lambda episode: getattr(verdict_of(episode), field)


VERDICT_TRANSFORM = Derive(meta={}, **{verdict_key(field): _field_of_verdict(field) for field in Verdict._fields})


@cfn.config(base=ds.local_all)
def dataset(base: Dataset) -> Dataset:
    """`base` with the verdict that counts added to each episode."""
    return TransformedDataset(base, Group(Identity(), VERDICT_TRANSFORM))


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
