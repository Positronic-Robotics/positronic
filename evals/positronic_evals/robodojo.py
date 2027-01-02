"""The layouts that a RoboDojo eval runs.

The unstable layouts are those that RoboDojo's stability check refuses in every attempt. Find them again when the pinned
RoboDojo or Isaac Sim version changes.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from types import MappingProxyType

# The layouts that RoboDojo finds unstable every time, by the task and the layout set.
UNSTABLE_LAYOUTS: Mapping[tuple[str, int], frozenset[int]] = MappingProxyType({
    ('fill_egg_holder', 0): frozenset({10, 14, 29, 48}),
    ('general_pickup', 0): frozenset({29}),
})


def first_layouts(task: str, layout_set: int, count: int) -> list[int]:
    """The first ``count`` layouts of ``task`` in ``layout_set``, without its ``UNSTABLE_LAYOUTS``."""
    unstable = UNSTABLE_LAYOUTS.get((task, layout_set), frozenset())
    return list(itertools.islice((layout for layout in itertools.count() if layout not in unstable), count))
