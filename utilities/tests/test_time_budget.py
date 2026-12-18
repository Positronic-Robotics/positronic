import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from utilities import time_budget


def test_load_parses_budget_and_runner_scaling(tmp_path: Path):
    pyproject = tmp_path / 'pyproject.toml'
    pyproject.write_text(
        '[tool.time_budget]\n'
        'max_file_cpu_seconds = 15\n'
        'max_total_cpu_seconds = 900\n'
        '[tool.time_budget.runner_factor]\n'
        'github-ubuntu = 2.0\n'
        '[tool.time_budget.file_allowance]\n'
        '"pkg/tests/test_heavy.py" = 40\n'
    )
    budget = time_budget.load(pyproject)
    assert budget is not None
    assert budget.cap_for('pkg/tests/test_fast.py') == 15.0
    assert budget.cap_for('pkg/tests/test_heavy.py') == 40.0

    scaled = budget.for_runner('github-ubuntu')
    assert scaled.max_file_cpu_seconds == 30.0
    assert scaled.max_total_cpu_seconds == 1800.0
    assert scaled.cap_for('pkg/tests/test_heavy.py') == 80.0

    with pytest.raises(time_budget.BudgetError, match='no factor for runner'):
        budget.for_runner('unknown')


@pytest.mark.parametrize(
    'toml_body',
    [
        '[tool.time_budget]\nmax_file_cpu_seconds = 0\nmax_total_cpu_seconds = 100\n',
        '[tool.time_budget]\nmax_file_cpu_seconds = nan\nmax_total_cpu_seconds = 100\n',
        '[tool.time_budget]\nmax_file_cpu_seconds = inf\nmax_total_cpu_seconds = 100\n',
        '[tool.time_budget]\nmax_file_cpu_seconds = true\nmax_total_cpu_seconds = 100\n',
        '[tool.time_budget]\nmax_file_cpu_seconds = 10\nmax_total_cpu_seconds = 100\nfile_allowance = 0\n',
    ],
)
def test_load_rejects_malformed_numbers_and_tables(tmp_path: Path, toml_body: str):
    pyproject = tmp_path / 'pyproject.toml'
    pyproject.write_text(toml_body)
    with pytest.raises(time_budget.BudgetError):
        time_budget.load(pyproject)


def test_time_budget_flags_breach_and_clears_when_solo_reading_passes():
    budget = time_budget.Budget(max_file_cpu_seconds=10.0, max_total_cpu_seconds=100.0)
    plugin = time_budget.TimeBudget(budget, measure_alone=lambda _path: 6.5)
    plugin.record('a/test_noisy.py::test_one', 12.0)
    assert len(plugin.breach_problems()) == 1

    session = SimpleNamespace(exitstatus=pytest.ExitCode.OK)
    plugin.pytest_sessionfinish(session, pytest.ExitCode.OK)  # type: ignore[arg-type]
    assert plugin.alone == {'a/test_noisy.py': 6.5}
    assert plugin.breach_problems() == []
    assert session.exitstatus == pytest.ExitCode.OK


def test_time_budget_fails_when_solo_reading_still_breaches():
    budget = time_budget.Budget(max_file_cpu_seconds=10.0, max_total_cpu_seconds=100.0)
    plugin = time_budget.TimeBudget(budget, measure_alone=lambda _path: 14.0)
    plugin.record('a/test_slow.py::test_one', 15.0)

    session = SimpleNamespace(exitstatus=pytest.ExitCode.OK)
    plugin.pytest_sessionfinish(session, pytest.ExitCode.OK)  # type: ignore[arg-type]
    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED
    assert any('a/test_slow.py' in p for p in plugin.breach_problems())


def test_time_budget_warn_only_keeps_ok_exit_for_breach_but_fails_on_defect():
    budget = time_budget.Budget(max_file_cpu_seconds=10.0, max_total_cpu_seconds=100.0)
    plugin = time_budget.TimeBudget(budget, warn_only=True)
    plugin.record('a/test_slow.py::test_one', 15.0)

    session = SimpleNamespace(exitstatus=pytest.ExitCode.OK)
    plugin.pytest_sessionfinish(session, pytest.ExitCode.OK)  # type: ignore[arg-type]
    assert session.exitstatus == pytest.ExitCode.OK

    plugin.record_unmeasured('a/test_broken.py::test_x')
    session2 = SimpleNamespace(exitstatus=pytest.ExitCode.OK)
    plugin.pytest_sessionfinish(session2, pytest.ExitCode.OK)  # type: ignore[arg-type]
    assert session2.exitstatus == pytest.ExitCode.TESTS_FAILED


def test_repo_pyproject_time_budget_loads_and_pins_existing_files():
    root = Path(__file__).resolve().parents[2]
    budget = time_budget.load(root / 'pyproject.toml')
    assert budget is not None
    assert budget.max_file_cpu_seconds > 0
    assert budget.max_total_cpu_seconds > budget.max_file_cpu_seconds
    for rel_path in budget.file_allowance:
        assert (root / rel_path).is_file(), f'pinned file does not exist: {rel_path}'


def _run_enforced_pytest(
    project: Path, report: Path, extra_args: list[str] | None = None
) -> subprocess.CompletedProcess[str]:
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env['PYTHONPATH'] = f'{repo_root}{os.pathsep}{env["PYTHONPATH"]}' if env.get('PYTHONPATH') else str(repo_root)
    cmd = [
        sys.executable,
        '-m',
        'pytest',
        '-p',
        'utilities.time_budget',
        '-p',
        'no:cacheprovider',
        '-n',
        '0',
        '--enforce-time-budget',
        f'--time-budget-report={report}',
        *(extra_args or []),
    ]
    return subprocess.run(cmd, cwd=project, env=env, capture_output=True, text=True, check=False)


def test_end_to_end_enforces_cap_and_remeasures_alone(tmp_path: Path):
    (tmp_path / 'pyproject.toml').write_text(
        '[tool.time_budget]\nmax_file_cpu_seconds = 0.05\nmax_total_cpu_seconds = 10\n'
    )
    (tmp_path / 'test_burn.py').write_text(
        'import os\ndef test_busy():\n    t0 = os.times().user\n    while os.times().user - t0 < 0.08:\n        pass\n'
    )
    report = tmp_path / 'report.json'
    result = _run_enforced_pytest(tmp_path, report)
    assert result.returncode == pytest.ExitCode.TESTS_FAILED, result.stdout + result.stderr
    data = json.loads(report.read_text())
    assert data['defects'] == []
    assert 'test_burn.py' in data['alone_cpu_seconds']
    assert data['breaches']

    warn_report = tmp_path / 'warn.json'
    warn_result = _run_enforced_pytest(
        tmp_path, warn_report, ['--time-budget-warn-only', '--time-budget-first-reading-only']
    )
    assert warn_result.returncode == pytest.ExitCode.OK, warn_result.stdout + warn_result.stderr
    assert '::warning title=Test time budget::' in warn_result.stdout
