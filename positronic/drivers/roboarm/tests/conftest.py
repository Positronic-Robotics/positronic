import gc
import weakref
from collections.abc import Iterator
from typing import TYPE_CHECKING

import pytest

import pimm

if TYPE_CHECKING:
    from positronic.drivers.roboarm.yam import driver as yam


@pytest.fixture
def world():
    with pimm.World() as w:
        yield w


@pytest.fixture
def driver_refs(monkeypatch) -> Iterator[list[weakref.ref['yam.Robot']]]:
    """A weak reference to the driver of each run of ``yam_harness`` that starts, with the automatic garbage collector
    off."""
    from positronic.drivers.roboarm.tests import yam_harness as harness  # noqa: PLC0415

    refs: list[weakref.ref[yam.Robot]] = []

    class RecordedRun(harness._Run):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            refs.append(weakref.ref(self.driver))

    monkeypatch.setattr(harness, '_Run', RecordedRun)
    gc.disable()
    yield refs
    gc.enable()
