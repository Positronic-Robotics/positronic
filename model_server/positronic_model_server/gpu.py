"""The GPUs that a server sees, as the NVIDIA driver names them."""

import logging
import subprocess

logger = logging.getLogger(__name__)

NVIDIA_SMI_TIMEOUT_SEC = 10.0


def visible_gpus() -> list[str] | None:
    """The name of each GPU that ``nvidia-smi`` lists for this process, or None where it gives no list."""
    try:
        listing = subprocess.run(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_SEC,
            check=True,
        )
    except FileNotFoundError:
        logger.info('nvidia-smi is not installed, so the server names no GPU')
        return None
    except (OSError, subprocess.SubprocessError) as error:
        # The GPU list is optional session metadata, so a server without it still serves.
        logger.error('nvidia-smi gives no GPU list: %s', error)
        return None
    return [line.strip() for line in listing.stdout.splitlines() if line.strip()]
