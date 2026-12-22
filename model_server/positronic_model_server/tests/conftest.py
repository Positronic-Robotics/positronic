import os
from collections.abc import Callable
from pathlib import Path

import pytest


@pytest.fixture
def nvidia_smi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    """Put an ``nvidia-smi`` that runs the given shell body first on ``PATH``."""

    def install(body: str) -> None:
        script = tmp_path / 'nvidia-smi'
        script.write_text(f'#!/bin/sh\n{body}\n')
        script.chmod(0o755)
        monkeypatch.setenv('PATH', f'{tmp_path}{os.pathsep}{os.environ["PATH"]}')

    return install
