"""The GPUs that a server sees, as the NVIDIA driver names them."""

import dataclasses
import logging
import os
import re
import subprocess
from dataclasses import dataclass

logger = logging.getLogger(__name__)

NVIDIA_SMI_TIMEOUT_SEC = 10.0
CUDA_VISIBLE_DEVICES = 'CUDA_VISIBLE_DEVICES'

# `nvidia-smi -L` lists each card, then the UUID of each MIG slice on it, on an indented line.
_LISTED_CARD = re.compile(r'^GPU \d+: .* \(UUID: (GPU-[^)]+)\)$')
_LISTED_MIG = re.compile(r'^\s+MIG .*\(UUID: (MIG-[^)]+)\)$')


@dataclass(frozen=True)
class _Card:
    index: str
    uuid: str
    name: str
    mig_uuids: tuple[str, ...] = ()

    def is_named_by(self, entry: str) -> bool:
        """Whether a ``CUDA_VISIBLE_DEVICES`` entry names this card, or a MIG slice of it."""
        if entry.startswith('MIG-GPU-'):  # The legacy MIG form: MIG-<card UUID>/<GPU instance>/<compute instance>.
            return self.is_named_by(entry.removeprefix('MIG-').split('/', 1)[0])
        if entry.startswith('MIG-'):
            return any(mig.startswith(entry) for mig in self.mig_uuids)
        return entry == self.index or (entry.startswith('GPU-') and self.uuid.startswith(entry))


def _cuda_visible(cards: list[_Card], entries: list[str]) -> list[_Card]:
    """The cards that ``CUDA_VISIBLE_DEVICES`` exposes: CUDA reads the entries up to the first that names no card."""
    visible = []
    for entry in entries:
        card = next((card for card in cards if card.is_named_by(entry)), None)
        if card is None:
            break
        visible.append(card)
    return visible


def _nvidia_smi(*args: str) -> str | None:
    """The output of ``nvidia-smi`` with these arguments, or None where it is missing or fails."""
    try:
        run = subprocess.run(
            ['nvidia-smi', *args], capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_SEC, check=True
        )
    except FileNotFoundError:
        logger.info('nvidia-smi is not installed, so the server names no GPU')
        return None
    except (OSError, subprocess.SubprocessError) as error:
        # The GPU list is optional session metadata, so a server without it still serves.
        logger.error('nvidia-smi gives no GPU list: %s', error)
        return None
    return run.stdout


def _mig_uuids_by_card() -> dict[str, tuple[str, ...]] | None:
    """The MIG slice UUIDs on each card, by card UUID, or None where ``nvidia-smi -L`` gives no listing."""
    listing = _nvidia_smi('-L')
    if listing is None:
        return None
    slices: dict[str, list[str]] = {}
    card_uuid = None
    for line in listing.splitlines():
        if card := _LISTED_CARD.match(line):
            card_uuid = card.group(1)
            slices[card_uuid] = []
        elif (mig := _LISTED_MIG.match(line)) and card_uuid is not None:
            slices[card_uuid].append(mig.group(1))
    return {uuid: tuple(migs) for uuid, migs in slices.items()}


def visible_gpus() -> list[str] | None:
    """The name of each GPU that CUDA in this process can use, or None where ``nvidia-smi`` gives no list.

    ``CUDA_VISIBLE_DEVICES`` limits the cards to the indices, UUIDs or MIG slices that it names, up to its first
    entry that names no card. Each device that CUDA exposes is one entry, and a MIG slice gives the name of the
    card that holds it.
    """
    listing = _nvidia_smi('--query-gpu=index,uuid,name', '--format=csv,noheader')
    if listing is None:
        return None
    rows = [[field.strip() for field in line.split(',', 2)] for line in listing.splitlines() if line.strip()]
    if any(len(row) != 3 for row in rows):
        logger.error('nvidia-smi gives a GPU list that is not index, uuid, name: %r', listing)
        return None
    cards = [_Card(index, uuid, name) for index, uuid, name in rows]
    devices = os.environ.get(CUDA_VISIBLE_DEVICES)
    if devices is None:
        return [card.name for card in cards]
    entries = [entry.strip() for entry in devices.split(',')]
    if any(entry.startswith('MIG-') and not entry.startswith('MIG-GPU-') for entry in entries):
        mig_uuids = _mig_uuids_by_card()
        if mig_uuids is None:
            return None
        cards = [dataclasses.replace(card, mig_uuids=mig_uuids.get(card.uuid, ())) for card in cards]
    return [card.name for card in _cuda_visible(cards, entries)]
