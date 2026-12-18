"""Load repository pytest plugins without putting ``utilities`` on ``sys.path``."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

# OpenBLAS starts one thread per core on import; capping it avoids inflated CPU readings and worker contention.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

_TIME_BUDGET_PATH = Path(__file__).parent / 'utilities' / 'time_budget.py'


def _load_time_budget() -> ModuleType | None:
    # Already loaded via `-p utilities.time_budget`; skip forwarding hooks to avoid duplicate options.
    if 'utilities.time_budget' in sys.modules:
        return None
    if not _TIME_BUDGET_PATH.is_file():
        return None
    spec = importlib.util.spec_from_file_location('utilities.time_budget', _TIME_BUDGET_PATH)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    # Registered before execution so dataclass resolves annotations via sys.modules.
    sys.modules['utilities.time_budget'] = module
    spec.loader.exec_module(module)
    return module


_TIME_BUDGET = _load_time_budget()


def pytest_addoption(parser: pytest.Parser) -> None:
    if _TIME_BUDGET is not None:
        _TIME_BUDGET.pytest_addoption(parser)


def pytest_configure(config: pytest.Config) -> None:
    if _TIME_BUDGET is not None:
        _TIME_BUDGET.pytest_configure(config)
