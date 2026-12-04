import shutil
import uuid
from collections.abc import Sequence
from pathlib import Path

import pos3

from positronic.dagger.reader import DaggerDataset
from positronic.dataset.dataset import ConcatDataset
from positronic.dataset.transforms import TransformedDataset
from positronic.dataset.transforms.episode import Derive, FromValue, Group, Identity
from positronic.dataset.utilities.migrate_remote import migrate_dataset

# The DAgger round of the record that a training episode comes from, a static item of the episode.
DAGGER_ROUND = 'dagger_round'


def write_training_data(rounds: Sequence[DaggerDataset], output: Path) -> None:
    """Write to the new folder ``output`` the training episodes of ``rounds[k]``, the reader's output for DAgger round
    ``k``. The write opens a ``pos3`` mirror, so the caller holds none."""
    output = output.expanduser()
    if output.exists():
        raise ValueError(f'The training data goes to a new folder, but {output} exists')
    data = ConcatDataset(
        *(
            TransformedDataset(round_data, Group(Identity(), Derive(meta=None, **{DAGGER_ROUND: FromValue(index)})))
            for index, round_data in enumerate(rounds)
        )
    )
    # `output` gets the episodes only after the last one closes, so a write that stops writes nothing to it.
    partial = output.with_name(f'.{output.name}.{uuid.uuid4().hex}')
    try:
        with pos3.mirror(show_progress=False):
            migrate_dataset(data, str(partial))
        partial.replace(output)
    finally:
        shutil.rmtree(partial, ignore_errors=True)
