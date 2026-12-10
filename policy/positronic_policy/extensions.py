"""What ``positronic`` adds to this layer when it is installed.

The layer never imports ``positronic``. An installed package declares each extension as an entry point in the group
``EXTENSION_ENTRY_POINTS``, and ``positronic`` declares both in its ``pyproject.toml``.
"""

import functools
from importlib.metadata import entry_points
from typing import Any

EXTENSION_ENTRY_POINTS = 'positronic.policy.extensions'
# The factory of the ``EpisodeTransform`` that ``Codec.training_encoder`` returns by default.
TRAINING_ENCODER = 'training_encoder'
# ``check(urdf, frames)``: raise when the carried robot model has no site that a frame of ``frames`` names.
MODEL_FRAME_CHECK = 'model_frame_check'


@functools.cache
def extension(name: str) -> Any | None:
    """The object that an installed package declares as the extension ``name``, or ``None`` when none does."""
    found = entry_points(group=EXTENSION_ENTRY_POINTS, name=name)
    if len(found) > 1:
        raise ValueError(f'More than one package declares the {name!r} extension: {sorted(e.value for e in found)}')
    return next(iter(found)).load() if found else None
