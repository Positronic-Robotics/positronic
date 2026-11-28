"""The GPUs that a server sees, as the NVIDIA driver names them."""

import logging
import os
import subprocess

logger = logging.getLogger(__name__)

NVIDIA_SMI_TIMEOUT_SEC = 10.0


def visible_gpus() -> list[str] | None:
    """The name of each GPU that CUDA in this process can use, or None where ``nvidia-smi`` gives no list.

    ``CUDA_VISIBLE_DEVICES`` limits the cards to the indices or UUIDs it names, and an empty value hides every card.
    """
    command = ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader']
    devices = os.environ.get('CUDA_VISIBLE_DEVICES')
    if devices is not None:
        if not devices.strip():
            return []
        command.append(f'--id={devices.strip()}')
    try:
        listing = subprocess.run(command, capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_SEC, check=True)
    except FileNotFoundError:
        logger.info('nvidia-smi is not installed, so the server names no GPU')
        return None
    except (OSError, subprocess.SubprocessError) as error:
        # The GPU list is optional session metadata, so a server without it still serves.
        logger.error('nvidia-smi gives no GPU list: %s', error)
        return None
    return [line.strip() for line in listing.stdout.splitlines() if line.strip()]
