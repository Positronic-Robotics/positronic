"""Waits for the RTX renderer of the Isaac app.

Kit starts the renderer in the background, and the renderer writes its defaults over the ``/rtx`` settings when it
attaches to the stage. Isaac Lab writes the render settings of an env while it builds the env. So an env that is built
before the renderer attaches renders its first scene with the defaults, which have no ambient light. ``SimulationApp``
waits for the renderer for a fixed count of frames, and then goes on without an error.
"""

import time
from collections.abc import Callable
from typing import Any

# The name that Kit gives the RTX renderer.
_RTX = 'rtx'


def wait_for_renderer(
    app: Any, usd_context: Any, timeout: float = 600.0, clock: Callable[[], float] = time.monotonic
) -> None:
    """Update ``app`` until the RTX renderer is attached to the stage of ``usd_context``."""
    deadline = clock() + timeout
    while _RTX not in usd_context.get_attached_hydra_engine_names():
        if clock() >= deadline:
            raise TimeoutError(f'the RTX renderer of Isaac Sim did not start within {timeout:.0f} s')
        app.update()
