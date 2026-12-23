import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import pytest

from positronic import utils
from positronic.utils.git import get_git_state, get_package_checkout, get_package_git_state

WHEEL_COMMIT = '08b08698e11f081c5c8b3f82b44835be3f331a60'


class _Distribution:
    version = '0.0.0'

    def __init__(self, direct_url: dict | None):
        self._direct_url = direct_url

    def read_text(self, filename: str) -> str | None:
        assert filename == 'direct_url.json'
        return None if self._direct_url is None else json.dumps(self._direct_url)


def install_as(monkeypatch, direct_url: dict | None) -> None:
    monkeypatch.setattr(importlib.metadata, 'distribution', lambda name: _Distribution(direct_url))


def vcs_wheel() -> dict:
    return {
        'url': 'https://github.com/Positronic-Robotics/positronic.git',
        'vcs_info': {'vcs': 'git', 'commit_id': WHEEL_COMMIT, 'requested_revision': 'main'},
    }


def git_repo(path: Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    env = {'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t', 'GIT_COMMITTER_NAME': 't', 'GIT_COMMITTER_EMAIL': 't@t'}

    def run(*args: str) -> None:
        subprocess.run(['git', '-C', str(path), *args], check=True, capture_output=True, env=env)

    run('init', '-q')
    (path / 'f').write_text(str(path))
    run('add', 'f')
    run('commit', '-q', '-m', 'init')
    state = get_git_state(workdir=path)
    assert state is not None
    return str(state['commit'])


@pytest.fixture
def cwd_repo(tmp_path, monkeypatch) -> str:
    """The process runs inside a git checkout that is not the installed positronic."""
    head = git_repo(tmp_path / 'cwd')
    monkeypatch.chdir(tmp_path / 'cwd')
    return head


def test_a_wheel_built_from_a_vcs_url_names_the_commit_it_was_built_from(cwd_repo, monkeypatch):
    install_as(monkeypatch, vcs_wheel())

    state = get_package_git_state('positronic')

    assert state is not None
    assert state == {
        'commit': WHEEL_COMMIT,
        'dirty': False,
        'url': 'https://github.com/Positronic-Robotics/positronic.git',
        'requested_revision': 'main',
    }
    assert state['commit'] != cwd_repo
    assert get_package_checkout('positronic') is None


def test_an_editable_install_names_its_checkout_not_the_working_directory(cwd_repo, tmp_path, monkeypatch):
    checkout = tmp_path / 'checkout'
    head = git_repo(checkout)
    install_as(monkeypatch, {'url': checkout.as_uri(), 'dir_info': {'editable': True}})

    state = get_package_git_state('positronic')

    assert state is not None
    assert state == get_git_state(workdir=checkout)
    assert state['commit'] == head != cwd_repo
    assert get_package_checkout('positronic') == checkout


def test_an_install_with_no_origin_has_no_revision(cwd_repo, monkeypatch):
    install_as(monkeypatch, None)
    assert get_package_git_state('positronic') is None

    install_as(monkeypatch, {'url': 'file:///nowhere', 'archive_info': {}})
    assert get_package_git_state('positronic') is None

    mercurial = {'url': 'https://example.invalid/positronic', 'vcs_info': {'vcs': 'hg', 'commit_id': 'a' * 40}}
    install_as(monkeypatch, mercurial)
    assert get_package_git_state('positronic') is None


def test_run_metadata_records_the_installed_revision_and_no_diff_for_a_wheel(cwd_repo, monkeypatch):
    install_as(monkeypatch, vcs_wheel())
    Path('f').write_text('changed')

    metadata = utils.run_metadata(add_uv_lock=False)

    assert metadata['git.positronic']['commit'] == WHEEL_COMMIT
    assert 'git.positronic.diff' not in metadata
    assert metadata['git.current']['commit'] == cwd_repo
    assert metadata['git.current']['dirty'] is True


# It repeats its own start so a secret scanner reads it as a fixture.
SECRET = 'Zx9QvT7Zx9Qv'


def test_run_metadata_blanks_the_value_of_each_flag_that_names_a_secret(cwd_repo, monkeypatch):
    install_as(monkeypatch, vcs_wheel())
    argv = ['pos', f'--policy.headers={{"Modal-Key": "{SECRET}"}}', '--policy.headers.Modal-Secret=' + SECRET]
    argv += ['--policy.api_key', SECRET, f'--password={SECRET}', '--policy.max_tokens=512', '--output_dir', 'out']
    monkeypatch.setattr(sys, 'argv', argv)

    metadata = utils.run_metadata(add_uv_lock=False)

    assert metadata['command'] == [
        'pos',
        f'--policy.headers={utils.REDACTED}',
        f'--policy.headers.Modal-Secret={utils.REDACTED}',
        '--policy.api_key',
        utils.REDACTED,
        f'--password={utils.REDACTED}',
        '--policy.max_tokens=512',
        '--output_dir',
        'out',
    ]


def test_run_metadata_blanks_a_literal_that_a_diff_line_gives_to_a_secret_name(cwd_repo, tmp_path, monkeypatch):
    install_as(monkeypatch, vcs_wheel())
    monkeypatch.setattr(sys, 'argv', ['pos'])
    lines = {
        f'API_TOKEN = "{SECRET}"': f'API_TOKEN = "{utils.REDACTED}"',
        f"headers = {{'Modal-Key': '{SECRET}'}}": f"headers = {{'Modal-Key': '{utils.REDACTED}'}}",
        f'api_key = "it\'s {SECRET}"': f'api_key = "{utils.REDACTED}"',
        f'password = "a\\"{SECRET}"': f'password = "{utils.REDACTED}"',
        f'auth_token = """{SECRET}"""': f'auth_token = """{utils.REDACTED}"""',
        f'hf_token: str = "{SECRET}"': f'hf_token: str = "{utils.REDACTED}"',
        "max_tokens = '512'": "max_tokens = '512'",
    }
    Path('f').write_text(''.join(f'{line}\n' for line in lines))

    written = utils.save_run_metadata(tmp_path / 'out', patterns=['f'], add_uv_lock=False).read_text()

    assert SECRET not in written
    for redacted in lines.values():
        assert f'+{redacted}\n' in written
