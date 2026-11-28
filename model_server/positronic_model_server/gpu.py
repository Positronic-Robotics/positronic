"""The GPUs that a server sees, as the NVIDIA driver names them."""

import logging
import os
import subprocess
from dataclasses import dataclass

logger = logging.getLogger(__name__)

NVIDIA_SMI_TIMEOUT_SEC = 10.0
CUDA_VISIBLE_DEVICES = 'CUDA_VISIBLE_DEVICES'


@dataclass(frozen=True)
class _Card:
    index: str
    uuid: str
    name: str

    def is_named_by(self, entry: str) -> bool:
        return entry == self.index or (entry.startswith('GPU-') and self.uuid.startswith(entry))


def _cuda_visible(cards: list[_Card], devices: str) -> list[_Card]:
    """The cards that ``CUDA_VISIBLE_DEVICES`` exposes: CUDA reads the entries up to the first that names no card."""
    visible = []
    for entry in devices.split(','):
        card = next((card for card in cards if card.is_named_by(entry.strip())), None)
        if card is None:
            break
        visible.append(card)
    return visible


def visible_gpus() -> list[str] | None:
    """The name of each GPU that CUDA in this process can use, or None where ``nvidia-smi`` gives no list.

    ``CUDA_VISIBLE_DEVICES`` limits the cards to the indices or UUIDs that it names, up to its first entry
    that names no card.
    """
    command = ['nvidia-smi', '--query-gpu=index,uuid,name', '--format=csv,noheader']
    try:
        listing = subprocess.run(command, capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_SEC, check=True)
    except FileNotFoundError:
        logger.info('nvidia-smi is not installed, so the server names no GPU')
        return None
    except (OSError, subprocess.SubprocessError) as error:
        # The GPU list is optional session metadata, so a server without it still serves.
        logger.error('nvidia-smi gives no GPU list: %s', error)
        return None
    rows = [[field.strip() for field in line.split(',', 2)] for line in listing.stdout.splitlines() if line.strip()]
    if any(len(row) != 3 for row in rows):
        logger.error('nvidia-smi gives a GPU list that is not index, uuid, name: %r', listing.stdout)
        return None
    cards = [_Card(*row) for row in rows]
    devices = os.environ.get(CUDA_VISIBLE_DEVICES)
    if devices is not None:
        cards = _cuda_visible(cards, devices)
    return [card.name for card in cards]
