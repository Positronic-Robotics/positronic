import os
import subprocess
import sys
import tempfile

from positronic.utils import (
    POS3_PROFILES_FILE_ENV,
    STORE_ACCESS_KEY_ID_ENV,
    STORE_ENDPOINT_ENV,
    STORE_PROFILES_FILE_ENV,
    STORE_SECRET_ACCESS_KEY_ENV,
    write_store_profile,
)


def test_registration_reaches_every_import_path():
    # The PUBLIC profile is registered as a side effect of importing positronic.utils. Both
    # entry points that resolve s3://PUBLIC@... must reach that registration on their own, in
    # a fresh interpreter:
    #   - inference servers import positronic.utils.checkpoints and never import cfg.ds;
    #   - dataset configs (e.g. cfg.ds.sim) import positronic.cfg.ds, which imports
    #     positronic.utils purely for the side effect — an import that looks unused and a
    #     future dev would happily delete.
    for import_stmt in ('import positronic.utils.checkpoints', 'import positronic.cfg.ds'):
        code = f'{import_stmt}\nfrom pos3.profiles import _resolve_profile\nassert _resolve_profile("PUBLIC").public\n'
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        assert result.returncode == 0, f'{import_stmt!r} did not register PUBLIC:\n{result.stderr}'


_STORE_ENV = {
    STORE_ENDPOINT_ENV: 'https://store.example.com',
    STORE_ACCESS_KEY_ID_ENV: 'TESTKEYID0000000000A',
    STORE_SECRET_ACCESS_KEY_ENV: 'test/secret+value=with%chars',
}

_SET_PROFILES_FILE = '/etc/pos3/profiles.toml'


def test_store_profile_from_the_environment_resolves_in_a_fresh_process(tmp_path):
    # A serverless job sets only the three variables; importing positronic.utils must make s3://store@... resolve.
    outside = (POS3_PROFILES_FILE_ENV, STORE_PROFILES_FILE_ENV)
    env = {k: v for k, v in os.environ.items() if k not in outside} | _STORE_ENV | {'TMPDIR': str(tmp_path)}
    code = (
        'import os, stat\nimport positronic.utils\nfrom pos3.profiles import _resolve_profile\n'
        'p = _resolve_profile("store")\n'
        'print(p.endpoint, p.access_key, p.secret_key)\n'
        'creds = os.path.join(os.path.dirname(os.environ["POS3_PROFILES_FILE"]), "store.creds")\n'
        'print(oct(stat.S_IMODE(os.stat(creds).st_mode)))\n'
    )
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [*_STORE_ENV.values(), '0o600']


def test_store_profile_variables_win_over_a_profiles_file_from_elsewhere(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    environ = {**_STORE_ENV, POS3_PROFILES_FILE_ENV: _SET_PROFILES_FILE}
    write_store_profile(environ)
    assert environ[POS3_PROFILES_FILE_ENV] != _SET_PROFILES_FILE
    assert environ[POS3_PROFILES_FILE_ENV] == environ[STORE_PROFILES_FILE_ENV]
    assert os.path.dirname(os.path.dirname(environ[POS3_PROFILES_FILE_ENV])) == str(tmp_path)


def test_store_profile_written_once_is_used_again(tmp_path, monkeypatch):
    # A child process inherits the environment of its parent and must read the file that the parent wrote.
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    environ = dict(_STORE_ENV)
    write_store_profile(environ)
    first = environ[POS3_PROFILES_FILE_ENV]
    write_store_profile(environ)
    assert environ[POS3_PROFILES_FILE_ENV] == first
    assert len(list(tmp_path.iterdir())) == 1


def test_profiles_file_of_the_machine_is_kept_without_the_variables():
    environ = {POS3_PROFILES_FILE_ENV: _SET_PROFILES_FILE}
    write_store_profile(environ)
    assert environ == {POS3_PROFILES_FILE_ENV: _SET_PROFILES_FILE}


def test_store_profile_needs_the_endpoint_and_both_keys():
    for missing in _STORE_ENV:
        environ = {k: v for k, v in _STORE_ENV.items() if k != missing}
        write_store_profile(environ)
        assert POS3_PROFILES_FILE_ENV not in environ
