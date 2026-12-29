"""Enforce processor-time caps from ``pyproject.toml`` ``[tool.time_budget]``.

``max_file_cpu_seconds`` caps each test file's processor time (user, system, and reaped children).
``max_total_cpu_seconds`` caps the sum across all files in the run.
``file_allowance`` pins slow files above the default cap so other files fail on regressions.
``runner_factor`` scales every cap for the runner named by ``--time-budget-runner``.

With ``--enforce-time-budget``, a passing run re-measures each breaching file once alone.
That solo reading decides the file cap, while the total cap keeps the first reading.
With ``--time-budget-warn-only``, cap breaches emit GitHub Actions warnings; measurement defects still fail.
"""

from __future__ import annotations

import json
import math
import os
import resource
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

CPU_SECONDS = 'cpu_seconds'
WALL_SECONDS = 'wall_seconds'
VOLUNTARY_SWITCHES = 'voluntary_switches'
INVOLUNTARY_SWITCHES = 'involuntary_switches'
NODEID = 'nodeid'
PHASE = 'phase'
OUTCOME = 'outcome'
FILES = 'files'
PHASES = 'phases'
DEFECTS = 'defects'
BREACHES = 'breaches'
EXIT_CODE = 'exit_code'
ALONE = 'alone_cpu_seconds'

TOLERATED = (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED)


class BudgetError(Exception):
    """Malformed ``[tool.time_budget]`` table or CLI option."""


class NoReadingAlone(Exception):
    """Re-measuring a breaching file alone produced no valid reading."""


@dataclass(frozen=True)
class Budget:
    """Per-file and total processor-time caps."""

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
    tool: Any = tomllib.loads(pyproject.read_text(encoding='utf-8')).get('tool', {})
    if not isinstance(tool, dict):
        raise BudgetError('[tool] must be a table')
    table: Any = tool.get('time_budget')
    if table is None:
        return None
    if not isinstance(table, dict):
        raise BudgetError('[tool.time_budget] must be a table')
    allowed_fields = frozenset({MAX_FILE_CPU_SECONDS, MAX_TOTAL_CPU_SECONDS, ALLOWANCE, RUNNER_FACTOR})
    unknown = sorted(set(table) - allowed_fields)
    if unknown:
        raise BudgetError(f'[tool.time_budget] has unknown field(s): {", ".join(unknown)}')
    required_fields = (MAX_FILE_CPU_SECONDS, MAX_TOTAL_CPU_SECONDS)
    values: dict[str, Any] = {name: _positive_number(name, table.get(name)) for name in required_fields}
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
    by_file: Mapping[str, float],
    max_file_cpu_seconds: float,
    allowance: Mapping[str, float] | None = None,
    *,
    total: float | None = None,
) -> list[Breach]:
    """Return all files exceeding their processor-time cap, heaviest first."""
    denominator = sum(by_file.values()) if total is None else total
    caps = allowance or {}
    breaches = [
        Breach(path, seconds, seconds / denominator if denominator > 0 else 0.0, caps.get(path, max_file_cpu_seconds))
        for path, seconds in by_file.items()
        if exceeds_limit(seconds, caps.get(path, max_file_cpu_seconds))
    ]
    return sorted(breaches, key=lambda b: b.seconds, reverse=True)


@dataclass(frozen=True)
class Usage:
    """Processor seconds and context switches of this process and its reaped children."""

    cpu_seconds: float
    # The macOS kernel counts most waits as involuntary switches, so the split holds on Linux only.
    voluntary_switches: int
    involuntary_switches: int

    @classmethod
    def now(cls) -> Usage:
        spent = os.times()
        own = resource.getrusage(resource.RUSAGE_SELF)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        return cls(
            cpu_seconds=spent.user + spent.system + spent.children_user + spent.children_system,
            voluntary_switches=own.ru_nvcsw + children.ru_nvcsw,
            involuntary_switches=own.ru_nivcsw + children.ru_nivcsw,
        )

    def __sub__(self, earlier: Usage) -> Usage:
        return Usage(
            cpu_seconds=self.cpu_seconds - earlier.cpu_seconds,
            voluntary_switches=self.voluntary_switches - earlier.voluntary_switches,
            involuntary_switches=self.involuntary_switches - earlier.involuntary_switches,
        )


class UsageMeter:
    """Attach per-phase processor time and context switches onto each ``TestReport`` in the process of the test."""

    MARK = '_time_budget_usage_mark'

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item: pytest.Item, nextitem: pytest.Item | None) -> Any:
        setattr(item, self.MARK, Usage.now())
        yield

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item: pytest.Item, call: pytest.CallInfo[None]) -> Any:
        outcome = yield
        mark = getattr(item, self.MARK, None)
        if mark is None:
            return
        now = Usage.now()
        spent = now - mark
        report = outcome.get_result()
        setattr(report, CPU_SECONDS, spent.cpu_seconds)
        setattr(report, VOLUNTARY_SWITCHES, spent.voluntary_switches)
        setattr(report, INVOLUNTARY_SWITCHES, spent.involuntary_switches)
        setattr(item, self.MARK, now)


RULE = (
    f'Rule: no test file spends more processor time than [tool.time_budget] {MAX_FILE_CPU_SECONDS} '
    f'(or its pin in {ALLOWANCE}), and the run spends no more than {MAX_TOTAL_CPU_SECONDS}. '
    'A passing run re-measures each breaching file once alone; that solo reading decides the file cap.'
)
FIX = (
    'Fix: speed up or split each named file. Lower pins in [tool.time_budget] as files get faster; '
    'raising a cap requires review. Do not skip tests to pass the budget.'
)


class TimeBudget:
    """Aggregate per-file processor time on the controller and fail or warn on cap breaches."""

    TOP_REPORTED = 15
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

    @staticmethod
    def _seconds(value: float) -> str:
        return f'{value:.1f}s'

    @staticmethod
    def _percent(value: float) -> str:
        return f'{value * 100:.1f}%'

    @staticmethod
    def _github_warning(problem: str) -> str:
        escaped = problem.replace('%', '%25').replace('\r', '%0D').replace('\n', '%0A')
        return f'::warning title=Test time budget::{escaped}'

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
        return over_cap(
            judged, self._budget.max_file_cpu_seconds, self._budget.file_allowance, total=sum(self._by_file.values())
        )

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
        found: list[str] = []
        if self._unmeasured:
            sample = ', '.join(sorted(self._unmeasured)[:3])
            found.append(
                f'{len(self._unmeasured)} file(s) reported no processor time, '
                f'so the per-file cap judged nothing: {sample}.'
            )
        if self._no_reading_alone:
            sample = ', '.join(f'{path} ({reason})' for path, reason in sorted(self._no_reading_alone.items())[:3])
            found.append(f'{len(self._no_reading_alone)} breaching file(s) failed solo re-measurement: {sample}.')
        return found

    def breach_problems(self) -> list[str]:
        found: list[str] = []
        total = sum(self._by_file.values())
        if exceeds_limit(total, self._budget.max_total_cpu_seconds):
            found.append(
                f'the run spent {self._seconds(total)} of processor time, over '
                f'{self._seconds(self._budget.max_total_cpu_seconds)} in pyproject.toml [tool.time_budget] '
                f'{MAX_TOTAL_CPU_SECONDS}.'
            )
        breaches = self._breaches()
        if breaches:
            cap = self._seconds(self._budget.max_file_cpu_seconds)
            lines = '\n'.join(
                f'      {b.path}  {self._readings(b.path)}  {self._percent(b.share)}  '
                f'(cap {self._seconds(b.allowed_seconds)})'
                for b in breaches
            )
            found.append(
                f'these files spend more processor time than one file may '
                f'({cap} each, unless [tool.time_budget] {ALLOWANCE} pins them higher):\n{lines}'
            )
        return found

    def problems(self) -> list[str]:
        return self.defects() + self.breach_problems()

    def _readings(self, path: str) -> str:
        first = self._seconds(self._by_file[path])
        if path in self._no_reading_alone:
            return f'{first}, no reading alone ({self._no_reading_alone[path]})'
        return f'{first}, {self._seconds(self._alone[path])} alone' if path in self._alone else first

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        cpu = getattr(report, CPU_SECONDS, None)
        if self._report_path is not None:
            self._phases.append({
                NODEID: report.nodeid,
                PHASE: report.when,
                CPU_SECONDS: cpu,
                WALL_SECONDS: report.duration,
                VOLUNTARY_SWITCHES: getattr(report, VOLUNTARY_SWITCHES, None),
                INVOLUNTARY_SWITCHES: getattr(report, INVOLUNTARY_SWITCHES, None),
                OUTCOME: report.outcome,
            })
        if cpu is None:
            self.record_unmeasured(report.nodeid)
            return
        self.record(report.nodeid, cpu)

    def _should_warn(self) -> bool:
        passed = self._session is not None and self._session.exitstatus in TOLERATED
        return self._warn_only and passed and not self.defects()

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        self._session = session
        # Only re-measure when all tests passed; failing or timed-out files must not re-run.
        if session.exitstatus not in TOLERATED:
            return
        self.remeasure_breaches()
        if not self.problems():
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
        terminalreporter.write_sep('=', f'processor time by file (top {self.TOP_REPORTED})')
        for path, seconds in heaviest[: self.TOP_REPORTED]:
            terminalreporter.write_line(f'{path} {seconds:.3f}s (cap {self._budget.cap_for(path):.1f}s)')
        terminalreporter.write_line(f'total {sum(self.by_file.values()):.3f}s across {len(self.by_file)} files')
        for path, cpu in sorted(self._alone.items()):
            terminalreporter.write_line(
                f'run again alone after breach: {path} {self._seconds(self._by_file[path])}, '
                f'then {self._seconds(cpu)} (cap {self._seconds(self._budget.cap_for(path))})'
            )
        problems = self.problems()
        if not problems:
            total = sum(self._by_file.values())
            headroom = f'{self._seconds(total)} of {self._seconds(self._budget.max_total_cpu_seconds)}'
            worst = ', '.join(f'{path} {self._seconds(cpu)}' for path, cpu in heaviest[: self.HEAVIEST_REPORTED])
            cap = self._seconds(self._budget.max_file_cpu_seconds)
            terminalreporter.write_line(f'time budget: {headroom} processor time; heaviest files (cap {cap}): {worst}')
            return
        if self._should_warn():
            terminalreporter.write_sep('=', 'test time budget: warning (all tests passed)', yellow=True)
            for problem in problems:
                terminalreporter.write_line(self._github_warning(problem))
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


def _solo_forwarded_args(config: pytest.Config) -> tuple[list[str], float]:
    args: list[str] = []
    if config.pluginmanager.hasplugin('xdist'):
        args.extend(['-n', '0'])
    markexpr = getattr(config.option, 'markexpr', None)
    if isinstance(markexpr, str):
        args.extend(['-m', markexpr])
    keyword = getattr(config.option, 'keyword', None)
    if isinstance(keyword, str) and keyword:
        args.extend(['-k', keyword])
    per_test_timeout = getattr(config.option, 'timeout', None)
    hard_timeout = 600.0
    if isinstance(per_test_timeout, int | float) and per_test_timeout > 0:
        args.append(f'--timeout={per_test_timeout}')
        hard_timeout = max(hard_timeout, 2.0 * float(per_test_timeout))
    if config.pluginmanager.hasplugin('faulthandler'):
        faulthandler_timeout = config.getini('faulthandler_timeout')
        if faulthandler_timeout:
            args.extend(['-o', f'faulthandler_timeout={faulthandler_timeout}'])
    return args, hard_timeout


def measure_alone(config: pytest.Config, path: str) -> float:
    """Measure ``path`` alone in one process."""
    loaded_by_name = config.pluginmanager.is_registered(sys.modules[__name__])
    plugin = ['-p', __name__] if loaded_by_name else []
    forwarded, hard_timeout = _solo_forwarded_args(config)
    with tempfile.TemporaryDirectory(prefix='time-budget-alone-') as scratch:
        report = Path(scratch) / 'alone.json'
        cmd = [
            sys.executable,
            '-m',
            'pytest',
            *plugin,
            '-p',
            'no:cacheprovider',
            *forwarded,
            '-q',
            '--no-header',
            ENFORCE,
            FIRST_READING_ONLY,
            WARN_ONLY,
            f'{REPORT}={report}',
            path,
        ]
        try:
            child = subprocess.run(
                cmd, cwd=config.rootpath, capture_output=True, text=True, check=False, timeout=hard_timeout
            )
        except subprocess.TimeoutExpired as error:
            raise NoReadingAlone(f'timed out after {hard_timeout:.0f}s') from error
        try:
            measured = json.loads(report.read_text(encoding='utf-8'))
            phases = measured[PHASES]
            files = measured[FILES]
            defects = measured[DEFECTS]
        except (OSError, ValueError, KeyError, TypeError) as error:
            tail = (child.stdout + child.stderr).strip().splitlines()[-1:]
            raise NoReadingAlone(f'exit {child.returncode}, {error}: {" ".join(tail)}') from error
    if defects:
        raise NoReadingAlone('measurement defect in solo run')
    if any(phase[OUTCOME] not in ('passed', 'skipped') for phase in phases):
        raise NoReadingAlone('a test did not pass')
    if child.returncode != pytest.ExitCode.OK:
        tail = (child.stdout + child.stderr).strip().splitlines()[-1:]
        suffix = f': {" ".join(tail)}' if tail else ''
        raise NoReadingAlone(f'exit {child.returncode}{suffix}')
    if path not in files:
        raise NoReadingAlone('the run measured no test in it')
    return float(files[path])


def pytest_configure(config: pytest.Config) -> None:
    try:
        _configure(config)
    except BudgetError as error:
        raise BudgetError(f'{error}\n{RULE}\n{FIX}') from None


def _configure(config: pytest.Config) -> None:
    if not config.getoption(ENFORCE):
        for flag in (REPORT, RUNNER):
            if config.getoption(flag) is not None:
                raise BudgetError(f'{flag} requires {ENFORCE}')
        for flag in (FIRST_READING_ONLY, WARN_ONLY):
            if config.getoption(flag):
                raise BudgetError(f'{flag} requires {ENFORCE}')
        return
    budget = load(config.rootpath / 'pyproject.toml')
    if budget is None:
        raise BudgetError(f'{ENFORCE} was passed but pyproject.toml declares no [tool.time_budget]')
    budget = budget.for_runner(cast(str | None, config.getoption(RUNNER)))
    config.pluginmanager.register(UsageMeter(), 'time-budget-usage-meter')
    if hasattr(config, 'workerinput'):
        return
    alone = None if config.getoption(FIRST_READING_ONLY) else partial(measure_alone, config)
    plugin = TimeBudget(budget, config.getoption(REPORT), alone, bool(config.getoption(WARN_ONLY)))
    config.pluginmanager.register(plugin, 'time-budget')
