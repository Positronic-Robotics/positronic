import configparser
import importlib.metadata
import json
import logging
import os
import platform
import re
import socket
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import pos3
import psutil
import yaml

from positronic import __file__ as pkg_init_file
from positronic import geom
from positronic.utils.checkpoints import get_latest_checkpoint, list_checkpoints
from positronic.utils.frozen_dict import frozen_keys_dict, frozen_view
from positronic.utils.git import get_git_diff, get_git_state, get_package_checkout, get_package_git_state

# Positronic's public S3 bucket, registered under the name 'PUBLIC' here in a low-level module
# every S3 entrypoint imports, so the `s3://PUBLIC@positronic-public/...` URL form resolves to
# anonymous (unsigned) access everywhere — including inference servers that take a bare
# checkpoints-dir string and never import cfg. The Profile object is kept for the few callers
# that need it as a value rather than a URL (e.g. deriving a write-credentialed variant).
# The endpoint serves the read-only S3 API of the bucket with no key, so it takes no write.
PUBLIC = pos3.Profile(local_name='positronic-public', endpoint='https://s3.phail.ai', public=True, region='auto')
pos3.register_profile(
    'PUBLIC', PUBLIC.endpoint, public=PUBLIC.public, region=PUBLIC.region, local_name=PUBLIC.local_name
)

# Positronic's private checkpoint store, as in `s3://store@checkpoints/...`. A machine defines the profile in its
# pos3 profiles file. A serverless job has no such file: it gets the endpoint and the key pair in the environment,
# and then those variables are the only source of the profile.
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


write_store_profile(os.environ)


def _host_ip_candidates() -> Iterator[str]:
    """The IP of the outbound interface, then the IP of the host name and of ``localhost``, each when it resolves."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            # Connecting to a non-routable address reveals the outbound interface IP.
            s.connect(('10.255.255.255', 1))
            outbound = s.getsockname()[0]
    except OSError:
        pass
    else:
        yield outbound

    for name in (socket.gethostname(), 'localhost'):
        try:
            ip = socket.gethostbyname(name)
        except OSError:
            continue
        yield ip


def resolve_host_ip() -> str:
    """Best-effort attempt at finding a non-loopback host IP for banner output."""
    # The lookup of a `.local` host name takes 35 s on a macOS CI runner, so it runs only when the outbound
    # interface gives no IP.
    candidates: list[str] = []
    for ip in _host_ip_candidates():
        if ip and not ip.startswith('127.') and ip != '0.0.0.0':
            return ip
        candidates.append(ip)

    return candidates[0] if candidates else '127.0.0.1'


def interface_ipv4_addresses() -> list[tuple[str, str]]:
    """The name and the IPv4 address of each local interface that is not a loopback."""
    return [
        (name, addr.address)
        for name, addrs in psutil.net_if_addrs().items()
        for addr in addrs
        if addr.family == socket.AF_INET and not addr.address.startswith('127.')
    ]


def check_finite_positive(value: float, name: str | None = None) -> None:
    """Raise ValueError unless value is finite and strictly positive."""
    if not isfinite(value) or value <= 0:
        raise ValueError(f'{name if name is not None else "value"} must be finite and positive')


def check_finite_nonnegative(value: float, name: str | None = None) -> None:
    """Raise ValueError unless value is finite and nonnegative."""
    if not isfinite(value) or value < 0:
        raise ValueError(f'{name if name is not None else "value"} must be finite and nonnegative')


def check_positive_int(value: object, name: str | None = None) -> int:
    """Return a positive built-in int or raise ValueError."""
    if type(value) is not int or value < 1:
        raise ValueError(f'{name if name is not None else "value"} must be a positive integer, got {value!r}')
    return value


def check_rgb_frame(frame: np.ndarray, name: str = 'frame') -> None:
    """Raise ValueError unless frame has shape (H, W, 3); dtype and dimensions are unrestricted."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f'Expected {name} shape (H, W, 3), got {frame.shape}')


def merge_dicts(dst: dict, src: dict) -> dict:
    """Update dst recursively, overwriting leaves with values from src."""
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            dst[key] = merge_dicts(dst[key], value)
        else:
            dst[key] = value
    return dst


def _equal_leaves(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, np.ndarray | np.generic):
        return left.dtype == right.dtype and np.array_equal(left, right)
    if is_dataclass(left) and not isinstance(left, type):
        return all(_equal_leaves(getattr(left, f.name), getattr(right, f.name)) for f in fields(left))
    if isinstance(left, geom.Transform3D):
        return _equal_leaves(left.translation, right.translation) and _equal_leaves(left.rotation, right.rotation)
    if isinstance(left, geom.Rotation):
        return np.array_equal(left.as_quat, right.as_quat)
    return left == right


def merge_compatible(left: Any, right: Any, path: str = '') -> Any:
    """Merge mappings by key and lists by index without modifying either input.

    Shared leaves must agree exactly. Unequal lengths and conflicting values raise with their path.
    """
    if path and left is right:
        return left
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        result = {**left, **right}
        for key in sorted(left.keys() & right.keys(), key=repr):
            result[key] = merge_compatible(left[key], right[key], f'{path}[{key!r}]')
        return result
    if (isinstance(left, list) and isinstance(right, list)) or (path and type(left) is tuple and type(right) is tuple):
        if len(left) != len(right):
            raise ValueError(f'Merge inputs have different lengths at output{path}')
        rows = [merge_compatible(a, b, f'{path}[{i}]') for i, (a, b) in enumerate(zip(left, right, strict=True))]
        return tuple(rows) if isinstance(left, tuple) else rows
    if not path:
        raise ValueError('Merge inputs must be both mappings or both lists')
    if _equal_leaves(left, right):
        return left
    raise ValueError(f'Merge inputs conflict at output{path}')


def flatten_dict(d: dict, prefix: str = '') -> dict:
    result = {}
    for key, value in d.items():
        if isinstance(value, dict):
            result.update(flatten_dict(value, f'{prefix}{key}.'))
        else:
            result[f'{prefix}{key}'] = value
    return result


def package_assets_path(relative_path: str) -> str:
    pdg_dir = Path(pkg_init_file).resolve().parent
    return str(pdg_dir / relative_path)


def find_uv_lock(start_dir: Path) -> Path | None:
    """Find uv.lock file in the given directory or its parent directories.

    Args:
        start_dir: Directory to start searching from.

    Returns:
        Path to uv.lock if found, None otherwise.
    """
    for parent in [start_dir] + list(start_dir.parents):
        potential_lock = parent / 'uv.lock'
        if potential_lock.exists():
            return potential_lock
    return None


def _container_id_from_cgroup(line: str) -> str | None:
    """Read a short container ID from a Docker scope or a 64-digit hexadecimal path component."""
    for part in line.split('/'):
        if part.startswith('docker-') and part.endswith('.scope'):
            return part.replace('docker-', '').replace('.scope', '')[:12]
        if len(part) == 64 and all(c in '0123456789abcdef' for c in part):
            return part[:12]
    return None


def get_docker_info() -> dict | None:
    """Collect container markers, an available container ID and hostname; return None without markers."""
    docker_info = {}
    if Path('/.dockerenv').exists():
        docker_info['dockerenv_present'] = True
    if os.environ.get('IS_DOCKER'):
        docker_info['is_docker_env'] = True

    # Container metadata is optional; probe failures must not prevent recording.
    cgroup_path = Path('/proc/self/cgroup')
    try:
        cgroup_content = cgroup_path.read_text(encoding='utf-8')
    except FileNotFoundError:
        pass
    except (OSError, UnicodeDecodeError) as error:
        logging.error('Cannot read container metadata from %s: %s', cgroup_path, error)
    else:
        for line in cgroup_content.splitlines():
            if 'docker' not in line and 'containerd' not in line:
                continue
            docker_info['in_container'] = True
            container_id = _container_id_from_cgroup(line)
            if container_id is not None:
                docker_info['container_id'] = container_id
            break

    if not docker_info:
        return None
    try:
        docker_info['hostname'] = socket.gethostname()
    except OSError as error:
        logging.error('Cannot read container hostname: %s', error)
    return docker_info


def _environment(add_uv_lock: bool) -> dict:
    """The virtual environment, the container and the uv.lock files of the process."""
    environment = {}
    virtual_env = os.environ.get('VIRTUAL_ENV')
    if virtual_env:
        environment['virtual_env'] = virtual_env

    # Docker information
    docker_info = get_docker_info()
    if docker_info:
        environment['docker'] = docker_info

    if add_uv_lock:
        # Read uv.lock content from current directory
        current_dir = Path.cwd()
        uv_lock_path = find_uv_lock(current_dir)
        uv_lock_content = uv_lock_path.read_text(encoding='utf-8') if uv_lock_path is not None else None
        if uv_lock_content:
            environment['uv_lock'] = uv_lock_content

        # Read uv.lock content from positronic package directory
        pkg_uv_lock_path = find_uv_lock(Path(pkg_init_file).resolve().parent)
        if pkg_uv_lock_path != uv_lock_path and pkg_uv_lock_path is not None:
            pkg_uv_lock_content = pkg_uv_lock_path.read_text(encoding='utf-8')
            if pkg_uv_lock_content:
                environment['uv_lock.positronic'] = pkg_uv_lock_content

    return environment


# Run metadata blanks the value of a command-line flag, or of a quoted literal in a diff line, when the name holds
# one of these words: `--policy.headers.Modal-Key=...`, `--policy.api_key ...`, `API_TOKEN = "..."`.
_SECRET_WORDS = frozenset({'headers', 'token', 'key', 'password'})
REDACTED = '<redacted>'


def _names_a_secret(name: str) -> bool:
    return not _SECRET_WORDS.isdisjoint(re.split(r'[._-]', name.lower()))


def _redact_command(argv: Sequence[str]) -> list[str]:
    """``argv`` with `REDACTED` as the value of each flag that names a secret."""
    redacted, value_is_secret = [], False
    for arg in argv:
        flag, sep, _ = arg.partition('=')
        if value_is_secret and not arg.startswith('-'):
            arg = REDACTED
        elif sep and flag.startswith('--') and _names_a_secret(flag):
            arg = f'{flag}={REDACTED}'
        value_is_secret = not sep and arg.startswith('--') and _names_a_secret(arg)
        redacted.append(arg)
    return redacted


# The name may have a type annotation. The literal runs to its closing delimiter, which an escaped one does not
# close, or to the end of the line.
_NAMED_LITERAL = re.compile(
    r"""(['"]?)([\w.-]+)\1([ \t]*(?::[^:=\n'"]*=|[:=])[ \t]*)("{3}|'{3}|["'])((?:\\.|(?!\4).)*)"""
)


def _redact_diff(diff: str) -> str:
    """``diff`` with `REDACTED` in each quoted literal that a line gives to a secret name."""

    def redact(match: re.Match[str]) -> str:
        quote, name, sep, delimiter, _ = match.groups()
        return f'{quote}{name}{quote}{sep}{delimiter}{REDACTED}' if _names_a_secret(name) else match[0]

    return _NAMED_LITERAL.sub(redact, diff)


def run_metadata(
    patterns: list[str] | None = None, add_git_diff: bool = True, add_uv_lock: bool = True, packages: Sequence[str] = ()
) -> dict:
    """Capture script run metadata for maximum reproducibility.

    This function collects comprehensive information about the current script execution,
    including command-line arguments, git state, git diff, environment details, and
    uv virtual environment information.

    Args:
        patterns: List of file patterns for git diff (e.g., ['*.py', '*.toml']).
                 Defaults to ['*.py'] if None.
        add_git_diff: Whether to include git diff in the metadata.
        add_uv_lock: Whether to include uv.lock in the metadata.
        packages: The distributions to record beside positronic, for example the one that defines the eval.

    Returns:
        Dictionary containing:
        - timestamp_ns: Current time in nanoseconds
        - timestamp_iso: Current time in ISO format
        - command: Command-line arguments (sys.argv), with `REDACTED` as the value of each flag that names a secret
        - python: Python version
        - platform: Platform string
        - positronic_version: Positronic distribution version
        - git.positronic: the installed positronic revision (a wheel names the commit it was built
          from; an editable install names its checkout)
        - {package}_version, git.{package}: the same for each of ``packages``
        - git.current: the git state of the working directory, where it differs from each package
        - git.*.diff: Git diff for uncommitted changes matching patterns, with `REDACTED` in each secret literal
        - environment: Environment information (VIRTUAL_ENV, uv.lock presence, docker info)
    """

    if patterns is None:
        patterns = ['*.py']

    metadata = {}
    metadata['timestamp_ns'] = time.time_ns()
    metadata['timestamp_iso'] = datetime.now(UTC).isoformat()
    metadata['command'] = _redact_command(sys.argv)
    metadata['python'] = sys.version.split(' ')[0]
    metadata['platform'] = platform.platform()

    package_git_states = []
    for package in dict.fromkeys(['positronic', *packages]):
        metadata[f'{package}_version'] = importlib.metadata.version(package)
        package_git_state = get_package_git_state(package)
        if not package_git_state:
            continue
        package_git_states.append(package_git_state)
        metadata[f'git.{package}'] = package_git_state
        checkout = get_package_checkout(package)
        if add_git_diff and checkout is not None:
            git_diff = get_git_diff(workdir=checkout, patterns=patterns)
            if git_diff:
                metadata[f'git.{package}.diff'] = _redact_diff(git_diff)

    git_state = get_git_state()
    if git_state and git_state not in package_git_states:
        metadata['git.current'] = git_state
        if add_git_diff:
            git_diff = get_git_diff(patterns=patterns)
            if git_diff:
                metadata['git.current.diff'] = _redact_diff(git_diff)

    environment = _environment(add_uv_lock)
    if environment:
        metadata['environment'] = environment

    return metadata


def save_run_metadata(
    output_dir: str | Path,
    patterns: list[str] | None = None,
    add_git_diff: bool = True,
    add_uv_lock: bool = True,
    prefix: str = 'run_metadata',
    packages: Sequence[str] = (),
) -> Path:
    """Capture and save script run metadata to a YAML file.

    Args:
        output_dir: Directory where the metadata YAML file should be saved.
        patterns: List of file patterns for git diff (e.g., ['*.py', '*.toml']).
                 Defaults to ['*.py'] if None.
        add_git_diff: Whether to include git diff in the metadata.
        add_uv_lock: Whether to include uv.lock in the metadata.
        prefix: Prefix for the metadata filename (default: 'run_metadata').
                The filename will be '{prefix}_{timestamp}.yaml'.
        packages: The distributions to record beside positronic.

    Returns:
        Path to the saved metadata file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime('%Y%m%d_%H%M%S')
    output_path = output_dir / f'{prefix}_{timestamp}.yaml'
    metadata = run_metadata(patterns, add_git_diff, add_uv_lock, packages)

    # Custom dumper to format multiline strings (like git diffs) in readable YAML literal block style.
    # By default, PyYAML's emitter analyzes string content and may override the requested style
    # when it detects special characters (colons, quotes, etc.). We override choose_scalar_style()
    # to respect explicitly set styles, ensuring multiline strings use '|-' literal block format
    # instead of quoted strings with escaped newlines.
    class LiteralDumper(yaml.SafeDumper):
        def choose_scalar_style(self):
            # Respect explicitly set style (e.g., '|' for literal block)
            if self.event.style:
                return self.event.style
            return super().choose_scalar_style()

    def str_representer(dumper, data):
        if '\n' in data:
            return dumper.represent_scalar('tag:yaml.org,2002:str', data, style='|')
        return dumper.represent_scalar('tag:yaml.org,2002:str', data)

    LiteralDumper.add_representer(str, str_representer)

    with output_path.open('w', encoding='utf-8') as f:
        yaml.dump(metadata, f, Dumper=LiteralDumper, default_flow_style=False, sort_keys=False)

    return output_path


def save_run_metadata_deferred(
    output_dir: str | Path, patterns: list[str] | None = None, prefix: str = 'run_metadata', timeout: int = 300
):
    """Save run metadata in a background thread, waiting for the output directory to be created.

    Useful when the training framework (e.g. lerobot) rejects pre-existing output dirs.
    """
    output_path = Path(output_dir)

    def _save():
        for _ in range(timeout // 5):
            if output_path.exists():
                save_run_metadata(output_path, patterns=patterns, prefix=prefix)
                return
            time.sleep(5)
        logging.warning(f'Timed out waiting for output directory {output_path} to be created')

    threading.Thread(target=_save, daemon=True).start()
