import json
import subprocess
import sys
from pathlib import Path

import pytest

from utilities import check_channel_reads

SCRIPT = Path(__file__).resolve().parents[1] / 'check_channel_reads.py'

PROTO = "K = 'k'\nOTHER = f'{K}.other'\nlower = 'not a key'\n\n\ndef read(msg):\n    return msg[K], msg.get(OTHER)\n"
TEST = 'def test_round_trip():\n    pass\n'
CHANNEL = """[channels.wire]
keys = ["pkg.proto:*"]
codec = ["pkg/proto.py"]
test = "pkg/tests/test_proto.py::test_round_trip"
"""


def git(repo: Path, *argv: str) -> None:
    subprocess.run(['git', *argv], cwd=repo, check=True, capture_output=True)


def write(repo: Path, files: dict[str, str]) -> None:
    for path, text in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    git(repo, 'add', '-A')


def commit(repo: Path) -> None:
    git(repo, '-c', 'user.email=t@t', '-c', 'user.name=t', '-c', 'commit.gpgsign=false', 'commit', '-qm', 'c')


def run(repo: Path, *argv: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(SCRIPT), '--registry', 'channels.toml', '--list', 'reads.json', *argv]
    return subprocess.run(cmd, cwd=repo, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, 'init', '-q')
    files = {'pkg/__init__.py': '', 'pkg/proto.py': PROTO, 'pkg/tests/test_proto.py': TEST}
    write(tmp_path, {**files, 'channels.toml': CHANNEL, 'reads.json': '{}\n'})
    return tmp_path


def listed(repo: Path) -> dict[str, dict[str, int]]:
    assert run(repo, '--write').returncode == 0
    return json.loads((repo / 'reads.json').read_text())


def test_a_hand_read_outside_the_codec_fails_and_names_the_codec(repo: Path):
    write(repo, {'app.py': 'from pkg import proto\n\n\ndef f(msg):\n    return msg[proto.K]\n'})

    done = run(repo)

    assert done.returncode == 1
    assert 'app.py: 1 reads of pkg.proto:K outside the codec of channel wire' in done.stdout
    assert 'Read the channel through pkg/proto.py.' in done.stdout


def test_main_takes_its_arguments_as_a_list(repo: Path, monkeypatch: pytest.MonkeyPatch):
    write(repo, {'app.py': 'from pkg import proto\n\n\ndef f(msg):\n    return msg[proto.K]\n'})
    monkeypatch.chdir(repo)

    assert check_channel_reads.main(['--registry', 'channels.toml', '--list', 'reads.json']) == 1


def test_each_read_form_counts_and_a_write_does_not(repo: Path):
    write(
        repo,
        {
            'pkg/again.py': 'from pkg.proto import K as K\n',
            'pkg/forms.py': (
                'import pkg.proto\nimport pkg.proto as p\nfrom . import proto\nfrom .again import K\n'
                'from .proto import OTHER\n\n\n'
                'def f(msg):\n'
                '    msg[K] = 1\n'
                '    out = {OTHER: 2}\n'
                '    return (msg[p.K], msg.get(pkg.proto.K), msg.pop(OTHER), msg.setdefault(proto.OTHER, 0),\n'
                "            K in msg, msg[f'{p.K}.x'], out)\n"
            ),
            'pkg/tests/test_reads.py': 'from pkg.proto import K\n\n\ndef test_x():\n    assert {}.get(K) is None\n',
        },
    )

    assert listed(repo) == {'pkg/forms.py': {'pkg.proto:K': 4, 'pkg.proto:OTHER': 2}}


def test_a_name_resolves_in_the_scope_of_its_read(repo: Path):
    write(
        repo,
        {
            'pkg/other.py': "K = 'other'\n",
            'app.py': (
                'from pkg.proto import K\n\n\n'
                'def channel(msg):\n    return msg[K]\n\n\n'
                'def other(msg):\n    from pkg.other import K\n\n    return msg[K]\n\n\n'
                'class Local:\n    from pkg.other import K\n\n    def read(self, msg):\n        return msg[K]\n'
            ),
        },
    )

    assert listed(repo) == {'app.py': {'pkg.proto:K': 2}}


def test_a_local_name_hides_an_imported_key(repo: Path):
    write(
        repo,
        {
            'app.py': (
                'from pkg.proto import K\n\n\n'
                'def parameter(msg, K):\n    return msg[K]\n\n\n'
                "def assigned(msg):\n    K = 'other'\n    return msg[K]\n\n\n"
                'def comprehension(msg, keys):\n    return [msg[K] for K in keys]\n\n\n'
                'def installed(msg):\n    from external import K\n\n    return msg[K]\n\n\n'
                'def channel(msg):\n    return msg[K]\n'
            )
        },
    )

    assert listed(repo) == {'app.py': {'pkg.proto:K': 1}}


def test_a_local_name_hides_the_root_of_a_dotted_import(repo: Path):
    write(
        repo,
        {
            'app.py': (
                'import pkg.proto\n\n\n'
                'def parameter(msg, pkg):\n    return msg[pkg.proto.K]\n\n\n'
                'def channel(msg):\n    return msg[pkg.proto.K]\n'
            )
        },
    )

    assert listed(repo) == {'app.py': {'pkg.proto:K': 1}}


def test_a_name_in_a_comprehension_of_a_key_resolves_in_the_comprehension(repo: Path):
    write(
        repo,
        {
            'app.py': (
                'from pkg.proto import K\n\n\n'
                'def f(msg, keys):\n    return msg[tuple(K for K in keys)], msg[tuple(K for _ in keys)]\n'
            )
        },
    )

    assert listed(repo) == {'app.py': {'pkg.proto:K': 1}}


def test_an_augmented_assignment_to_a_key_counts_as_a_read(repo: Path):
    write(repo, {'app.py': 'from pkg.proto import K\n\n\ndef f(msg):\n    msg[K] += 1\n    del msg[K]\n'})

    assert listed(repo) == {'app.py': {'pkg.proto:K': 1}}


def test_each_membership_test_of_a_chained_comparison_counts(repo: Path):
    write(repo, {'app.py': 'from pkg.proto import K\n\n\ndef f(msg, key):\n    return key == K in msg\n'})

    assert listed(repo) == {'app.py': {'pkg.proto:K': 1}}


def test_a_listed_read_passes_and_an_entry_above_the_code_fails(repo: Path):
    write(repo, {'app.py': 'from pkg.proto import K\n\n\ndef f(msg):\n    return msg[K], msg[K]\n'})
    listed(repo)
    assert run(repo).returncode == 0

    write(repo, {'app.py': 'from pkg.proto import K\n\n\ndef f(msg):\n    return msg[K]\n'})
    done = run(repo)

    assert done.returncode == 1
    assert 'app.py: the list allows 2 reads of pkg.proto:K, the code has 1.' in done.stdout


def test_registry_faults_fail(repo: Path):
    write(
        repo,
        {
            'channels.toml': CHANNEL
            + """
[channels.broken]
keys = ["pkg.proto:K", "pkg.proto:MISSING", "pkg.nowhere:X"]
codec = ["pkg/gone.py"]
test = "pkg/tests/test_proto.py::test_absent"
"""
        },
    )

    done = run(repo)

    assert done.returncode == 1
    for fault in (
        'channel broken: codec pkg/gone.py is not a file of this tree',
        'channel broken: no test test_absent in pkg/tests/test_proto.py',
        'pkg.proto:K is in channels broken and wire',
        'channel broken: pkg.proto has no string constant MISSING',
        'channel broken: pkg.nowhere names no single module of this tree',
    ):
        assert fault in done.stdout


def test_with_base_an_entry_of_a_registered_channel_cannot_grow(repo: Path):
    write(repo, {'app.py': 'from pkg.proto import K\n\n\ndef f(msg):\n    return msg[K]\n'})
    listed(repo)
    git(repo, 'add', '-A')
    commit(repo)
    git(repo, 'mv', 'app.py', 'moved.py')
    listed(repo)
    assert run(repo, '--base', 'HEAD').returncode == 0

    write(repo, {'moved.py': 'from pkg.proto import K\n\n\ndef f(msg):\n    return msg[K], msg[K]\n'})
    listed(repo)
    done = run(repo, '--base', 'HEAD')

    assert done.returncode == 1
    assert 'moved.py: the list grows from 1 to 2 reads of pkg.proto:K. Call the codec.' in done.stdout


def test_with_base_a_key_named_by_a_re_export_cannot_grow_its_entry(repo: Path):
    write(
        repo,
        {
            'pkg/exports.py': 'from pkg.proto import K as K\n',
            'app.py': 'from pkg.proto import K\n\n\ndef f(msg):\n    return msg[K]\n',
        },
    )
    listed(repo)
    git(repo, 'add', '-A')
    commit(repo)

    channel = CHANNEL.replace('"pkg.proto:*"', '"pkg.exports:K"')
    two_reads = 'from pkg.proto import K\n\n\ndef f(msg):\n    return msg[K], msg[K]\n'
    write(repo, {'channels.toml': channel, 'app.py': two_reads})
    listed(repo)
    done = run(repo, '--base', 'HEAD')

    assert done.returncode == 1
    assert 'app.py: the list grows from 1 to 2 reads of pkg.exports:K. Call the codec.' in done.stdout


def test_with_base_a_key_whose_module_moves_cannot_grow_its_entry(repo: Path):
    write(repo, {'app.py': 'from pkg.proto import K\n\n\ndef f(msg):\n    return msg[K]\n'})
    listed(repo)
    git(repo, 'add', '-A')
    commit(repo)

    git(repo, 'mv', 'pkg/proto.py', 'pkg/wire.py')
    channel = CHANNEL.replace('pkg.proto:*', 'pkg.wire:*').replace('pkg/proto.py', 'pkg/wire.py')
    two_reads = 'from pkg.wire import K\n\n\ndef f(msg):\n    return msg[K], msg[K]\n'
    write(repo, {'channels.toml': channel, 'app.py': two_reads})
    listed(repo)
    done = run(repo, '--base', 'HEAD')

    assert done.returncode == 1
    assert 'app.py: the list grows from 1 to 2 reads of pkg.wire:K. Call the codec.' in done.stdout


def test_with_base_a_new_channel_lists_its_reads(repo: Path):
    write(repo, {'channels.toml': '', 'app.py': 'from pkg.proto import K\n\n\ndef f(msg):\n    return msg[K]\n'})
    commit(repo)
    write(repo, {'channels.toml': CHANNEL})
    listed(repo)

    assert run(repo, '--base', 'HEAD').returncode == 0
