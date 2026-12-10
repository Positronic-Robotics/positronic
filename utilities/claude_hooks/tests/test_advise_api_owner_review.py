import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import advise_api_owner_review as advise  # noqa: E402
import github_repository  # noqa: E402
import hook_payload  # noqa: E402

HOOK = Path(advise.__file__)
REPORT = '### API owner review\n\n- Changed guarded file: `pimm/world.py`'
ORIGIN = 'https://github.com/Owner/Repo.git'


def edit(path, session='session', tool='Edit'):
    return {
        hook_payload.SESSION_ID: session,
        hook_payload.TOOL_NAME: tool,
        hook_payload.TOOL_INPUT: {hook_payload.FILE_PATH: path},
    }


def bash(command, cwd=advise.REPO_ROOT):
    return {
        hook_payload.TOOL_NAME: 'Bash',
        hook_payload.CWD: str(cwd),
        hook_payload.TOOL_INPUT: {hook_payload.COMMAND: command},
    }


@pytest.fixture
def other_checkout(tmp_path):
    """A git checkout beside this one, with a check that reports one finding and with this config."""
    root = tmp_path / 'other'
    (root / advise.CHECK_FILE).parent.mkdir(parents=True)
    (root / advise.CHECK_FILE).write_text(f'print({REPORT!r})\nraise SystemExit(1)\n')
    (root / advise.CONFIG_FILE).write_text((advise.REPO_ROOT / advise.CONFIG_FILE).read_text())
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    return root


@pytest.fixture(autouse=True)
def session_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(advise.tempfile, 'gettempdir', lambda: str(tmp_path))


@pytest.fixture(autouse=True)
def no_gh_repo(monkeypatch):
    monkeypatch.delenv(advise.bash_command.GH_REPO_ENV, raising=False)


@pytest.fixture
def check_run(monkeypatch):
    """Replaces the run of the check script with a given result, and records the commands."""
    commands = []

    run_git = subprocess.run

    def use(result):
        def run(command, **kwargs):
            if command[0] == 'git':
                return run_git(command, **kwargs)
            commands.append(command)
            if isinstance(result, BaseException):
                raise result
            return result

        monkeypatch.setattr(advise.subprocess, 'run', run)
        return commands

    return use


@pytest.mark.parametrize('tool', ['Edit', 'MultiEdit', 'Write'])
@pytest.mark.parametrize(
    'path',
    [
        'pimm/world.py',
        'policy/positronic_policy/base.py',
        'policy/positronic_policy/codecs/base.py',
        'positronic/eval/__init__.py',
    ],
)
def test_an_edit_of_a_guarded_file_gets_the_advice(tool, path):
    text = advise.advice(edit(str(advise.REPO_ROOT / path), tool=tool))
    assert text is not None
    assert f'`{path}`' in text
    assert advise.GUIDE in text


def test_a_relative_path_resolves_against_the_session_directory():
    payload = edit('world.py')
    payload[hook_payload.CWD] = str(advise.REPO_ROOT / 'pimm')
    assert advise.advice(payload) is not None


def test_creating_a_policy_file_gets_the_advice(other_checkout):
    target = other_checkout / 'positronic/policy/new_module.py'
    assert advise.advice(edit(str(target), tool='Write')) is not None


@pytest.mark.parametrize(
    'path',
    ['positronic/policy/harness.py', 'pimm/tests/test_world.py', 'positronic/vendors/lerobot/codecs.py', 'README.md'],
)
def test_an_edit_of_a_file_that_is_not_guarded_or_is_exempt_gets_nothing(path):
    assert advise.advice(edit(str(advise.REPO_ROOT / path))) is None


def test_an_edit_outside_the_repository_gets_nothing(tmp_path):
    assert advise.advice(edit(str(tmp_path / 'pimm' / 'world.py'))) is None


def test_a_read_of_a_guarded_file_gets_nothing():
    assert advise.advice(edit(str(advise.REPO_ROOT / 'pimm/world.py'), tool='Read')) is None


def test_a_session_gets_the_edit_advice_once_per_file():
    world, time = str(advise.REPO_ROOT / 'pimm/world.py'), str(advise.REPO_ROOT / 'pimm/time.py')
    assert advise.advice(edit(world)) is not None
    assert advise.advice(edit(world)) is None
    assert advise.advice(edit(time)) is not None
    assert advise.advice(edit(world, session='other')) is not None


@pytest.mark.parametrize(
    'payload',
    [
        bash('gh pr create --fill'),
        bash('git push -u origin topic && gh pr create --title x --body-file body.md'),
        bash('gh  pr ready'),
        bash('cat > body.md <<EOF\nThe body.\nEOF\ngh pr create --title x --body-file body.md'),
        {hook_payload.TOOL_NAME: advise.MCP_CREATE_PULL_REQUEST, hook_payload.TOOL_INPUT: {}},
    ],
)
def test_opening_a_pull_request_puts_the_findings_of_the_check_in_front_of_the_model(payload, check_run):
    commands = check_run(subprocess.CompletedProcess([], 1, stdout=REPORT + '\n', stderr=''))
    text = advise.advice(payload)
    assert text is not None
    assert REPORT in text
    assert advise.GUIDE in text
    assert len(commands) == 1
    assert ' --base origin/main --head HEAD' in ' '.join(commands[0])


@pytest.mark.parametrize(
    'command',
    [
        'gh pr view 12',
        'gh pr list',
        'git push',
        'echo gh pr creates',
        'gh pr create --help',
        'gh pr ready -h',
        'gh -R other/repo pr create --help',
        'gh help pr create',
    ],
)
def test_other_commands_do_not_run_the_check(command, check_run):
    commands = check_run(subprocess.CompletedProcess([], 1, stdout=REPORT, stderr=''))
    assert advise.advice(bash(command)) is None
    assert commands == []


@pytest.mark.parametrize(
    'command',
    [
        'cat > notes.md <<EOF\ngh pr create\nEOF',
        'cat > notes.md <<EOF\nThen run gh pr create --fill.\nEOF',
        "cat > notes.md << EOF\nDon't run gh pr create yet.\nEOF",
        'cat > notes.md <<-EOF\n\tgh pr ready\n\tEOF',
        "git commit -F - <<'EOF'\nRun gh pr create next.\nEOF",
    ],
)
def test_a_pull_request_command_in_a_heredoc_body_does_not_run_the_check(command, check_run):
    commands = check_run(subprocess.CompletedProcess([], 1, stdout=REPORT, stderr=''))
    assert advise.advice(bash(command)) is None
    assert commands == []


@pytest.mark.parametrize('opening', ['<<EOF', '<<PR-BODY', "<<'PR-BODY'"])
def test_a_pull_request_after_a_heredoc_runs_the_check(opening, check_run):
    commands = check_run(subprocess.CompletedProcess([], 1, stdout=REPORT, stderr=''))
    delimiter = opening.removeprefix('<<').strip("'")
    text = advise.advice(bash(f'cat > body.md {opening}\nThe body.\n{delimiter}\ngh pr create --body-file body.md'))
    assert text is not None
    assert len(commands) == 1


def test_a_pull_request_from_another_checkout_runs_the_check_of_that_checkout(other_checkout):
    text = advise.advice(bash('gh pr create --fill', cwd=other_checkout))
    assert text is not None
    assert REPORT in text


@pytest.mark.parametrize('separator', [' && ', '\n'])
def test_a_pull_request_after_a_cd_runs_the_check_of_the_checkout_it_changes_to(separator, other_checkout):
    text = advise.advice(bash(f'cd {other_checkout}{separator}gh pr create --fill'))
    assert text is not None
    assert REPORT in text


def test_a_pull_request_from_a_directory_the_hook_cannot_resolve_says_so(check_run):
    commands = check_run(subprocess.CompletedProcess([], 1, stdout=REPORT, stderr=''))
    text = advise.advice(bash('cd "$WORKTREE" && gh pr create --fill'))
    assert text is not None
    assert 'cannot tell which checkout' in text
    assert commands == []


@pytest.mark.parametrize(
    'command', ['git commit -m change && gh pr create --fill', 'git -C . commit -am change; git push && gh pr ready 12']
)
def test_a_pull_request_after_a_commit_in_the_same_command_says_to_split_it(command, check_run):
    commands = check_run(subprocess.CompletedProcess([], 1, stdout=REPORT, stderr=''))
    text = advise.advice(bash(command))
    assert text is not None
    assert 'two tool calls' in text
    assert commands == []


@pytest.mark.parametrize(
    'payload',
    [
        bash('gh pr create --head feature --fill'),
        bash('gh pr create -H feature --fill'),
        bash('gh pr create -Hfeature --fill'),
        {
            hook_payload.TOOL_NAME: advise.MCP_CREATE_PULL_REQUEST,
            hook_payload.CWD: str(advise.REPO_ROOT),
            hook_payload.TOOL_INPUT: {advise.MCP_HEAD: 'feature'},
        },
    ],
)
def test_a_pull_request_from_a_named_branch_checks_that_branch(payload, check_run):
    commands = check_run(subprocess.CompletedProcess([], 1, stdout=REPORT, stderr=''))
    assert advise.advice(payload) is not None
    assert len(commands) == 1
    assert ' --head feature' in ' '.join(commands[0])


@pytest.mark.parametrize(
    'command',
    [
        'gh pr create -R other/repo --fill',
        'gh pr create --repo=other/repo --fill',
        'gh pr create -Rother/repo --fill',
        'gh -R other/repo pr create --fill',
        'gh pr --repo other/repo create --fill',
        'gh --repo=other/repo pr ready',
        'GH_REPO=other/repo gh pr create --fill',
        'export GH_REPO=other/repo; gh pr ready',
        'gh pr create --head fork-owner:feature --fill',
        'gh pr ready 12',
        'gh pr ready https://github.com/owner/repo/pull/12',
    ],
)
def test_a_pull_request_that_the_hook_cannot_map_to_a_local_revision_says_so(command, check_run):
    commands = check_run(subprocess.CompletedProcess([], 1, stdout=REPORT, stderr=''))
    text = advise.advice(bash(command))
    assert text is not None
    assert 'did not give a result' in text
    assert commands == []


def test_a_pull_request_with_gh_repo_in_the_environment_says_the_hook_did_not_check_it(check_run, monkeypatch):
    monkeypatch.setenv(advise.bash_command.GH_REPO_ENV, 'other/repo')
    commands = check_run(subprocess.CompletedProcess([], 1, stdout=REPORT, stderr=''))
    text = advise.advice(bash('gh pr create --fill'))
    assert text is not None
    assert 'names a repository' in text
    assert commands == []


@pytest.mark.parametrize(
    'command',
    [
        'gh -R owner/repo pr create --fill',
        'gh pr create --repo=https://github.com/Owner/Repo --fill',
        'gh --repo github.com/owner/repo.git pr ready',
        'GH_REPO=Owner/Repo gh pr create --fill',
    ],
)
def test_a_pull_request_that_names_the_origin_repository_runs_the_check(command, other_checkout):
    subprocess.run(['git', '-C', str(other_checkout), 'remote', 'add', 'origin', ORIGIN], check=True)
    text = advise.advice(bash(command, cwd=other_checkout))
    assert text is not None
    assert REPORT in text


def test_a_pull_request_with_the_origin_repository_in_gh_repo_of_the_environment_runs_the_check(
    other_checkout, monkeypatch
):
    subprocess.run(['git', '-C', str(other_checkout), 'remote', 'add', 'origin', ORIGIN], check=True)
    monkeypatch.setenv(advise.bash_command.GH_REPO_ENV, 'owner/repo')
    text = advise.advice(bash('gh pr create --fill', cwd=other_checkout))
    assert text is not None
    assert REPORT in text


def test_a_pull_request_that_names_a_repository_from_a_checkout_with_no_origin_says_so(other_checkout):
    text = advise.advice(bash('gh -R owner/repo pr create --fill', cwd=other_checkout))
    assert text is not None
    assert 'names a repository' in text


def test_a_github_call_that_names_another_repository_says_the_hook_did_not_check_it(check_run):
    commands = check_run(subprocess.CompletedProcess([], 1, stdout=REPORT, stderr=''))
    payload = {
        hook_payload.TOOL_NAME: advise.MCP_CREATE_PULL_REQUEST,
        hook_payload.CWD: str(advise.REPO_ROOT),
        hook_payload.TOOL_INPUT: {
            github_repository.MCP_OWNER: 'someone',
            github_repository.MCP_REPO: 'elsewhere',
            advise.MCP_HEAD: 'main',
        },
    }
    text = advise.advice(payload)
    assert text is not None
    assert 'names a repository' in text
    assert commands == []


def test_an_edit_in_another_checkout_gets_the_advice(other_checkout):
    text = advise.advice(edit(str(other_checkout / 'pimm' / 'world.py')))
    assert text is not None
    assert '`pimm/world.py`' in text


def test_a_pull_request_outside_a_checkout_with_the_check_gets_nothing(tmp_path, check_run):
    commands = check_run(subprocess.CompletedProcess([], 1, stdout=REPORT, stderr=''))
    assert advise.advice(bash('gh pr create --fill', cwd=tmp_path)) is None
    assert commands == []


def test_a_branch_with_no_finding_gets_nothing(check_run):
    check_run(subprocess.CompletedProcess([], 0, stdout='No change needs an approval from an API owner.', stderr=''))
    assert advise.advice(bash('gh pr create --fill')) is None


@pytest.mark.parametrize(
    'result, reason',
    [
        (subprocess.CompletedProcess([], 1, stdout='', stderr='fatal: bad revision'), 'fatal: bad revision'),
        (subprocess.TimeoutExpired('check', advise.CHECK_TIMEOUT_S), f'{advise.CHECK_TIMEOUT_S} s'),
    ],
)
def test_a_check_that_gives_no_result_says_why_and_how_to_run_it(result, reason, check_run):
    check_run(result)
    text = advise.advice(bash('gh pr create --fill'))
    assert text is not None
    assert reason in text
    assert 'check_api_owner_review.py --base origin/main --head HEAD' in text


@pytest.mark.parametrize('stdin', ['invalid json', 'null', '{}'])
def test_bad_input_does_not_block_the_tool(stdin):
    result = subprocess.run([sys.executable, str(HOOK)], input=stdin, text=True, capture_output=True)
    assert result.returncode == 0
    assert result.stdout == ''


def test_the_hook_answers_an_edit_with_the_advice_as_context(tmp_path):
    payload = edit(str(advise.REPO_ROOT / 'pimm/world.py'), session=str(tmp_path))
    result = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env={'TMPDIR': str(tmp_path)},
    )
    assert result.returncode == 0
    context = json.loads(result.stdout)[hook_payload.HOOK_SPECIFIC_OUTPUT]
    assert context[hook_payload.HOOK_EVENT_NAME] == hook_payload.PRE_TOOL_USE
    assert '`pimm/world.py`' in context[hook_payload.ADDITIONAL_CONTEXT]


def test_the_project_settings_wire_the_hook_for_edits_shell_commands_and_github_calls():
    settings = json.loads((advise.REPO_ROOT / '.claude/settings.json').read_text())
    matchers = [
        entry['matcher']
        for entry in settings['hooks'][hook_payload.PRE_TOOL_USE]
        if any(HOOK.name in handler[hook_payload.COMMAND] for handler in entry['hooks'])
    ]
    assert len(matchers) == 1
    for tool in ('Bash', 'Edit', 'Write', 'MultiEdit', advise.MCP_CREATE_PULL_REQUEST):
        assert re.fullmatch(matchers[0], tool), tool
