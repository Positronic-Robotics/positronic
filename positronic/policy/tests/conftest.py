from collections.abc import Iterator
from typing import Any

import pytest

from positronic import telemetry
from positronic.policy.episode_log import EpisodeLog


@pytest.fixture
def statics() -> Iterator[dict[str, Any]]:
    log = EpisodeLog()
    with telemetry.records_to(log):
        yield log.statics
