"""Load repository pytest plugins without putting ``utilities`` on ``sys.path``."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

# OpenBLAS starts one thread per core on import; capping it avoids inflated CPU readings and worker contention.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
# The threads of OpenCV spin after each parallel call, so a small resize on 4 threads takes 10 times the CPU time.
os.environ.setdefault('OPENCV_FOR_THREADS_NUM', '1')

_TIME_BUDGET_MODULE = '_positronic_time_budget'
_TIME_BUDGET_PATH = Path(__file__).parent / 'utilities' / 'time_budget.py'


def _load_time_budget() -> ModuleType | None:
    if _TIME_BUDGET_MODULE in sys.modules:
        return sys.modules[_TIME_BUDGET_MODULE]
    if not _TIME_BUDGET_PATH.is_file():
        return None
    spec = importlib.util.spec_from_file_location(_TIME_BUDGET_MODULE, _TIME_BUDGET_PATH)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    # Register before execution so dataclass resolves annotations via sys.modules.
    sys.modules[_TIME_BUDGET_MODULE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(_TIME_BUDGET_MODULE, None)
        raise
    return module


_TIME_BUDGET = _load_time_budget()


def pytest_addoption(parser: pytest.Parser, pluginmanager: pytest.PytestPluginManager) -> None:
    if _TIME_BUDGET is not None and not pluginmanager.has_plugin('utilities.time_budget'):
        _TIME_BUDGET.pytest_addoption(parser)


def pytest_configure(config: pytest.Config) -> None:
    if _TIME_BUDGET is not None and not config.pluginmanager.has_plugin('utilities.time_budget'):
        _TIME_BUDGET.pytest_configure(config)
