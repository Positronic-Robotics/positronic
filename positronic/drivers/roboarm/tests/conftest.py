import gc
from collections.abc import Callable, Iterator

import pytest

import pimm


@pytest.fixture
def world():
    with pimm.World() as w:
        yield w


@pytest.fixture
def added_yam_drivers() -> Iterator[Callable[[], int]]:
    """Counts the YAM drivers alive now, less those alive at the start, with the automatic garbage collector off."""
    from positronic.drivers.roboarm.yam import driver as yam  # noqa: PLC0415

    def alive() -> int:
        return sum(isinstance(obj, yam.Robot) for obj in gc.get_objects())

    gc.collect()
    at_start = alive()
    gc.disable()
    yield lambda: alive() - at_start
    gc.enable()
