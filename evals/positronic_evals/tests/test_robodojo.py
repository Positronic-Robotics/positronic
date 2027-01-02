"""The layouts that a RoboDojo eval runs."""

from __future__ import annotations

import pytest
from positronic_evals.robodojo import first_layouts


@pytest.mark.parametrize(
    ('task', 'layout_set', 'layouts'),
    [
        ('stack_bowls', 0, [*range(30)]),
        ('general_pickup', 0, [*range(29), 30]),
        ('general_pickup', 1, [*range(30)]),
        ('fill_egg_holder', 0, [*range(10), 11, 12, 13, *range(15, 29), 30, 31, 32]),
    ],
)
def test_the_next_layout_takes_the_place_of_an_unstable_one(task: str, layout_set: int, layouts: list[int]):
    assert first_layouts(task, layout_set, 30) == layouts
