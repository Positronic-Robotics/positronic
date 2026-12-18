"""Enforce processor-time caps from ``pyproject.toml`` ``[tool.time_budget]``.

``max_file_cpu_seconds`` caps one test file's processor time (user + system, reaped children included), and
``max_total_cpu_seconds`` caps the whole run as the sum across files. ``file_allowance`` pins slow legacy files
above the default cap so regressions in other files fail immediately while pinned files ratchet down over time.
``runner_factor`` scales every cap for a runner named with ``--time-budget-runner``.

When ``--enforce-time-budget`` is passed, a file that exceeds its cap is re-measured once alone in a single
process (``-n 0``) to separate runner contention from a real slowdown; that solo reading decides the file's cap,
while the total keeps the first reading. With ``--time-budget-warn-only``, cap breaches in a passing run emit
GitHub Actions warnings instead of failing the run; measurement defects always fail.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import tomllib
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest

ENFORCE = '--enforce-time-budget'
RUNNER = '--time-budget-runner'
REPORT = '--time-budget-report'
WARN_ONLY = '--time-budget-warn-only'
FIRST_READING_ONLY = '--time-budget-first-reading-only'

MAX_FILE_CPU_SECONDS = 'max_file_cpu_seconds'
MAX_TOTAL_CPU_SECONDS = 'max_total_cpu_seconds'
ALLOWANCE = 'file_allowance'
RUNNER_FACTOR = 'runner_factor'
_REQUIRED_FIELDS = (MAX_FILE_CPU_SECONDS, MAX_TOTAL_CPU_SECONDS)

CPU_SECONDS = 'cpu_seconds'
WALL_SECONDS = 'wall_seconds'
NODEID = 'nodeid'
PHASE = 'phase'
OUTCOME = 'outcome'
FILES = 'files'
PHASES = 'phases'
DEFECTS = 'defects'
BREACHES = 'breaches'
EXIT_CODE = 'exit_code'
ALONE = 'alone_cpu_seconds'
OVER_CAP = 'these files spend more processor time than one file may'

TOLERATED = (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED)


def github_warning(problem: str) -> str:
    """Format ``problem`` as a GitHub Actions warning annotation."""
    escaped = problem.replace('%', '%25').replace('\r', '%0D').replace('\n', '%0A')
    return f'::warning title=Test time budget::{escaped}'


class BudgetError(Exception):
    """Raised when ``[tool.time_budget]`` or CLI options are malformed."""


class NoReadingAlone(Exception):
    """Raised when re-measuring a breaching file alone produces no valid reading."""


@dataclass(frozen=True)
class Budget:
    """Per-file and total processor-time limits."""

    max_file_cpu_seconds: float
    max_total_cpu_seconds: float
    file_allowance: Mapping[str, float] = field(default_factory=dict)
    runner_factor: Mapping[str, float] = field(default_factory=dict)

    def cap_for(self, path: str) -> float:
        return self.file_allowance.get(path, self.max_file_cpu_seconds)

    def scaled(self, factor: float) -> Budget:
        return replace(
            self,
            max_file_cpu_seconds=self.max_file_cpu_seconds * factor,
            max_total_cpu_seconds=self.max_total_cpu_seconds * factor,
            file_allowance={path: seconds * factor for path, seconds in self.file_allowance.items()},
        )

    def for_runner(self, runner: str | None) -> Budget:
        if runner is None:
            return self
        if runner not in self.runner_factor:
            raise BudgetError(f'[tool.time_budget] {RUNNER_FACTOR} has no factor for runner {runner!r}')
        return self.scaled(self.runner_factor[runner])


def _positive_number(name: str, value: Any, unit: str = ' of seconds') -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise BudgetError(f'[tool.time_budget] {name} must be a positive finite number{unit}, got {value!r}')
    return float(value)


def load(pyproject: Path) -> Budget | None:
    """Read ``[tool.time_budget]`` from ``pyproject``, or return ``None`` if absent."""
    if not pyproject.exists():
        return None
    table: Any = tomllib.loads(pyproject.read_text()).get('tool', {}).get('time_budget')
    if table is None:
        return None
    if not isinstance(table, dict):
        raise BudgetError('[tool.time_budget] must be a table')
    values: dict[str, Any] = {name: _positive_number(name, table.get(name)) for name in _REQUIRED_FIELDS}
    allowance = table.get(ALLOWANCE, {})
    if not isinstance(allowance, dict):
        raise BudgetError(f'[tool.time_budget] {ALLOWANCE} must be a table')
    values[ALLOWANCE] = {path: _positive_number(f'{ALLOWANCE}."{path}"', secs) for path, secs in allowance.items()}
    factors = table.get(RUNNER_FACTOR, {})
    if not isinstance(factors, dict):
        raise BudgetError(f'[tool.time_budget] {RUNNER_FACTOR} must be a table')
    values[RUNNER_FACTOR] = {
        runner: _positive_number(f'{RUNNER_FACTOR}.{runner}', factor, unit='') for runner, factor in factors.items()
    }
    return Budget(**values)


@dataclass(frozen=True)
class Breach:
    """One test file over its processor-time cap."""

    path: str
    seconds: float
    share: float
    allowed_seconds: float


def exceeds_limit(seconds: float, limit: float) -> bool:
    return seconds > limit and not math.isclose(seconds, limit, rel_tol=0, abs_tol=1e-9)


def over_cap(
    by_file: Mapping[str, float], max_file_cpu_seconds: float, allowance: Mapping[str, float] | None = None
) -> list[Breach]:
    """Return all files exceeding their processor-time cap, heaviest first."""
    total = sum(by_file.values())
    caps = allowance or {}
    breaches = [
        Breach(path, seconds, seconds / total if total > 0 else 0.0, caps.get(path, max_file_cpu_seconds))
        for path, seconds in by_file.items()
        if exceeds_limit(seconds, caps.get(path, max_file_cpu_seconds))
    ]
    return sorted(breaches, key=lambda b: b.seconds, reverse=True)


def _seconds(value: float) -> str:
    return f'{value:.1f}s'


def _percent(value: float) -> str:
    return f'{value * 100:.1f}%'


class CpuMeter:
    """Attach per-phase processor time onto each ``TestReport`` inside the process executing the test."""

    MARK = '_time_budget_cpu_mark'

    @staticmethod
    def cpu_seconds() -> float:
        spent = os.times()
        return spent.user + spent.system + spent.children_user + spent.children_system

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item: pytest.Item, nextitem: pytest.Item | None) -> Any:
        setattr(item, self.MARK, self.cpu_seconds())
        yield

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item: pytest.Item, call: pytest.CallInfo[None]) -> Any:
        outcome = yield
        mark = getattr(item, self.MARK, None)
        if mark is None:
            return
        now = self.cpu_seconds()
        setattr(outcome.get_result(), CPU_SECONDS, now - mark)
        setattr(item, self.MARK, now)


RULE = (
    f'Rule: no test file spends more processor time than [tool.time_budget] {MAX_FILE_CPU_SECONDS} '
    f'(or its pin in {ALLOWANCE}), and the run spends no more than {MAX_TOTAL_CPU_SECONDS}. '
    'A file over its cap runs again alone once, and that solo reading decides its cap.'
)
FIX = (
    'Fix: speed up or split each named file. Lower pins in [tool.time_budget] as files get faster; '
    'raising a cap requires review. Do not skip tests to pass the budget.'
)


class TimeBudget:
    """Aggregate per-file processor time on the controller and fail or warn on cap breaches."""

    HEAVIEST_REPORTED = 5

    def __init__(
        self,
        budget: Budget,
        report_path: Path | None = None,
        measure_alone: Callable[[str], float] | None = None,
        warn_only: bool = False,
    ) -> None:
        self._budget = budget
        self._report_path = report_path
        self._phases: list[dict[str, Any]] = []
        self._by_file: defaultdict[str, float] = defaultdict(float)
        self._alone: dict[str, float] = {}
        self._no_reading_alone: dict[str, str] = {}
        self._unmeasured: set[str] = set()
        self._measure_alone = measure_alone
        self._session: pytest.Session | None = None
        self._warn_only = warn_only

    @property
    def by_file(self) -> dict[str, float]:
        return dict(self._by_file)

    @property
    def alone(self) -> dict[str, float]:
        return dict(self._alone)

    def record(self, nodeid: str, cpu: float) -> None:
        self._by_file[nodeid.split('::')[0]] += cpu

    def record_alone(self, path: str, cpu: float) -> None:
        self._alone[path] = cpu

    def record_unmeasured(self, nodeid: str) -> None:
        self._unmeasured.add(nodeid.split('::')[0])

    def _breaches(self) -> list[Breach]:
        judged = self.by_file | self._alone
        return over_cap(judged, self._budget.max_file_cpu_seconds, self._budget.file_allowance)

    def remeasure_breaches(self) -> None:
        if self._measure_alone is None:
            return
        for breach in self._breaches():
            if breach.path in self._alone or breach.path in self._no_reading_alone:
                continue
            try:
                self.record_alone(breach.path, self._measure_alone(breach.path))
            except NoReadingAlone as reason:
                self._no_reading_alone[breach.path] = str(reason)

    def defects(self) -> list[str]:
        if not self._unmeasured:
            return []
        sample = ', '.join(sorted(self._unmeasured)[:3])
        return [
            f'{len(self._unmeasured)} file(s) reported no processor time, so the per-file cap judged nothing: {sample}.'
        ]

    def breach_problems(self) -> list[str]:
        found: list[str] = []
        total = sum(self._by_file.values())
        if exceeds_limit(total, self._budget.max_total_cpu_seconds):
            found.append(
                f'the run spent {_seconds(total)} of processor time, over '
                f'{_seconds(self._budget.max_total_cpu_seconds)} in pyproject.toml [tool.time_budget] '
                f'{MAX_TOTAL_CPU_SECONDS}.'
            )
        breaches = self._breaches()
        if breaches:
            cap = _seconds(self._budget.max_file_cpu_seconds)
            lines = '\n'.join(
                f'      {b.path}  {self._readings(b.path)}  {_percent(b.share)}  (cap {_seconds(b.allowed_seconds)})'
                for b in breaches
            )
            found.append(f'{OVER_CAP} ({cap} each, unless [tool.time_budget] {ALLOWANCE} pins them higher):\n{lines}')
        return found

    def problems(self) -> list[str]:
        return self.defects() + self.breach_problems()

    def _readings(self, path: str) -> str:
        first = _seconds(self._by_file[path])
        if path in self._no_reading_alone:
            return f'{first}, no reading alone ({self._no_reading_alone[path]})'
        return f'{first}, {_seconds(self._alone[path])} alone' if path in self._alone else first

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        cpu = getattr(report, CPU_SECONDS, None)
        if self._report_path is not None:
            self._phases.append({
                NODEID: report.nodeid,
                PHASE: report.when,
                CPU_SECONDS: cpu,
                WALL_SECONDS: report.duration,
                OUTCOME: report.outcome,
            })
        if cpu is None:
            self.record_unmeasured(report.nodeid)
            return
        self.record(report.nodeid, cpu)

    def _warns(self) -> bool:
        passed = self._session is not None and self._session.exitstatus in TOLERATED
        return self._warn_only and passed and not self.defects()

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        self._session = session
        if exitstatus in (*TOLERATED, pytest.ExitCode.TESTS_FAILED):
            self.remeasure_breaches()
        if exitstatus not in TOLERATED or not self.problems():
            return
        if self._warn_only and not self.defects():
            return
        session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter: Any) -> None:
        if self._report_path is not None:
            self._report_path.parent.mkdir(parents=True, exist_ok=True)
            self._report_path.write_text(
                json.dumps(
                    {
                        CPU_SECONDS: sum(self.by_file.values()),
                        FILES: self.by_file,
                        PHASES: self._phases,
                        DEFECTS: self.defects(),
                        BREACHES: self.breach_problems(),
                        EXIT_CODE: int(self._session.exitstatus) if self._session is not None else None,
                        ALONE: self.alone,
                    },
                    indent=2,
                )
                + '\n'
            )
        heaviest = sorted(self.by_file.items(), key=lambda item: item[1], reverse=True)
        terminalreporter.write_sep('=', 'processor time by file (top 15)')
        for path, seconds in heaviest[:15]:
            terminalreporter.write_line(f'{path} {seconds:.3f}s (cap {self._budget.cap_for(path):.1f}s)')
        terminalreporter.write_line(f'total {sum(self.by_file.values()):.3f}s across {len(self.by_file)} files')
        for path, cpu in sorted(self._alone.items()):
            terminalreporter.write_line(
                f'run again alone after breach: {path} {_seconds(self._by_file[path])}, '
                f'then {_seconds(cpu)} (cap {_seconds(self._budget.cap_for(path))})'
            )
        problems = self.problems()
        if not problems:
            total = sum(self._by_file.values())
            headroom = f'{_seconds(total)} of {_seconds(self._budget.max_total_cpu_seconds)}'
            worst = ', '.join(f'{path} {_seconds(cpu)}' for path, cpu in heaviest[: self.HEAVIEST_REPORTED])
            cap = _seconds(self._budget.max_file_cpu_seconds)
            terminalreporter.write_line(f'time budget: {headroom} processor time; heaviest files (cap {cap}): {worst}')
            return
        if self._warns():
            terminalreporter.write_sep('=', 'test time budget: warning (all tests passed)', yellow=True)
            for problem in problems:
                terminalreporter.write_line(github_warning(problem))
        else:
            terminalreporter.write_sep('=', 'test time budget', red=True)
            for problem in problems:
                terminalreporter.write_line(problem)
        terminalreporter.write_line(RULE)
        terminalreporter.write_line(FIX)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(ENFORCE, action='store_true', help='Enforce [tool.time_budget] CPU caps.')
    parser.addoption(RUNNER, help=f'Multiply every CPU cap by [tool.time_budget.{RUNNER_FACTOR}] for this runner.')
    parser.addoption(REPORT, type=Path, help='Write per-file CPU and phase measurements as JSON.')
    parser.addoption(FIRST_READING_ONLY, action='store_true', help='Judge breaches without re-measuring alone.')
    parser.addoption(WARN_ONLY, action='store_true', help='Emit warnings for cap breaches when all tests pass.')


def measure_alone(config: pytest.Config, path: str) -> float:
    """Measure ``path`` alone in a single worker process (``-n 0``)."""
    loaded_by_name = config.pluginmanager.is_registered(sys.modules[__name__])
    plugin = ['-p', __name__] if loaded_by_name else []
    with tempfile.TemporaryDirectory(prefix='time-budget-alone-') as scratch:
        report = Path(scratch) / 'alone.json'
        cmd = [
            sys.executable,
            '-m',
            'pytest',
            *plugin,
            '-p',
            'no:cacheprovider',
            '-n',
            '0',
            '-q',
            '--no-header',
            ENFORCE,
            FIRST_READING_ONLY,
            f'{REPORT}={report}',
            path,
        ]
        child = subprocess.run(cmd, cwd=config.rootpath, capture_output=True, text=True, check=False)
        try:
            measured = json.loads(report.read_text())
        except (OSError, ValueError) as error:
            tail = (child.stdout + child.stderr).strip().splitlines()[-1:]
            raise NoReadingAlone(f'exit {child.returncode}, {error}: {" ".join(tail)}') from error
    if any(phase[OUTCOME] not in ('passed', 'skipped') for phase in measured[PHASES]):
        raise NoReadingAlone('a test did not pass')
    if path not in measured[FILES]:
        raise NoReadingAlone('the run measured no test in it')
    return float(measured[FILES][path])


def pytest_configure(config: pytest.Config) -> None:
    try:
        _configure(config)
    except BudgetError as error:
        raise BudgetError(f'{error}\n{RULE}\n{FIX}') from None


def _configure(config: pytest.Config) -> None:
    budget = load(config.rootpath / 'pyproject.toml')
    if not config.getoption(ENFORCE):
        for flag in (REPORT, RUNNER, FIRST_READING_ONLY, WARN_ONLY):
            if config.getoption(flag):
                raise BudgetError(f'{flag} requires {ENFORCE}')
        return
    if budget is None:
        raise BudgetError(f'{ENFORCE} was passed but pyproject.toml declares no [tool.time_budget]')
    budget = budget.for_runner(cast(str | None, config.getoption(RUNNER)))
    config.pluginmanager.register(CpuMeter(), 'time-budget-cpu-meter')
    if hasattr(config, 'workerinput'):
        return
    alone = None if config.getoption(FIRST_READING_ONLY) else partial(measure_alone, config)
    plugin = TimeBudget(budget, config.getoption(REPORT), alone, bool(config.getoption(WARN_ONLY)))
    config.pluginmanager.register(plugin, 'time-budget')
