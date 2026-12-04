"""The pos3 profile `store` of a serverless job, which gets its endpoint and key pair in the environment.

A machine defines the profile in its pos3 profiles file. A job has no such file, so it gets the three
`POSITRONIC_STORE_*` variables, and then those variables are the only source of the profile. Each process that reads
`s3://store@...` calls `write_store_profile` before it reads.
"""

import configparser
import json
import os
import tempfile
from collections.abc import MutableMapping
from pathlib import Path

STORE_PROFILE = 'store'
STORE_ENDPOINT_ENV = 'POSITRONIC_STORE_ENDPOINT'
STORE_ACCESS_KEY_ID_ENV = 'POSITRONIC_STORE_ACCESS_KEY_ID'
STORE_SECRET_ACCESS_KEY_ENV = 'POSITRONIC_STORE_SECRET_ACCESS_KEY'
POS3_PROFILES_FILE_ENV = 'POS3_PROFILES_FILE'
# The profiles file that `write_store_profile` wrote. A child process inherits it and uses the same file again.
STORE_PROFILES_FILE_ENV = 'POSITRONIC_STORE_PROFILES_FILE'


def write_store_profile(environ: MutableMapping[str, str]) -> None:
    """Write a pos3 profiles file with the store profile from `environ`, and point `POS3_PROFILES_FILE` at it.

    The variables win over a `POS3_PROFILES_FILE` from elsewhere. The file that an earlier call wrote is used again.
    """
    endpoint, key_id, secret = (
        environ.get(n) for n in (STORE_ENDPOINT_ENV, STORE_ACCESS_KEY_ID_ENV, STORE_SECRET_ACCESS_KEY_ENV)
    )
    if not (endpoint and key_id and secret):
        return
    written = environ.get(STORE_PROFILES_FILE_ENV)
    if written and environ.get(POS3_PROFILES_FILE_ENV) == written and Path(written).is_file():
        return
    directory = Path(tempfile.mkdtemp(prefix='pos3-profiles-'))
    # pos3 reads the file with the default interpolation, which reads `%%` as `%`.
    credentials = configparser.ConfigParser()
    credentials[STORE_PROFILE] = {'aws_access_key_id': key_id, 'aws_secret_access_key': secret.replace('%', '%%')}
    with os.fdopen(os.open(directory / 'store.creds', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as f:
        credentials.write(f)
    profiles = directory / 'profiles.toml'
    # A JSON string is a valid TOML basic string.
    profiles.write_text(
        f'[profiles.{STORE_PROFILE}]\nendpoint = {json.dumps(endpoint)}\ncredentials_file = "store.creds"\n'
    )
    environ[POS3_PROFILES_FILE_ENV] = environ[STORE_PROFILES_FILE_ENV] = str(profiles)
