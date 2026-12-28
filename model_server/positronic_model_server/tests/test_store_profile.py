import os
import tempfile

from positronic_model_server.store_profile import (
    POS3_PROFILES_FILE_ENV,
    STORE_ACCESS_KEY_ID_ENV,
    STORE_ENDPOINT_ENV,
    STORE_PROFILES_FILE_ENV,
    STORE_SECRET_ACCESS_KEY_ENV,
    write_store_profile,
)

_STORE_ENV = {
    STORE_ENDPOINT_ENV: 'https://store.example.com',
    STORE_ACCESS_KEY_ID_ENV: 'TESTKEYID0000000000A',
    STORE_SECRET_ACCESS_KEY_ENV: 'test/secret+value=with%chars',
}

_SET_PROFILES_FILE = '/etc/pos3/profiles.toml'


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
