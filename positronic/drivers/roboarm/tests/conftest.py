import pytest

import pimm


@pytest.fixture
def world():
    with pimm.World() as w:
        yield w
