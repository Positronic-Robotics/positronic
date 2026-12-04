"""An image that installs from the root lock copies the manifest of every workspace member."""

import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_MEMBERS = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text())['tool']['uv']['workspace']['members']
DOCKERFILES = sorted([*REPO_ROOT.glob('docker/Dockerfile*'), *REPO_ROOT.glob('positronic/vendors/*/Dockerfile*')])


def copied_paths(dockerfile: Path) -> set[str]:
    """The source paths of the `COPY` lines in `dockerfile`, without the flags and the destinations."""
    paths = set()
    for line in dockerfile.read_text().splitlines():
        words = line.split()
        if words[:1] == ['COPY']:
            paths.update([word for word in words[1:] if not word.startswith('--')][:-1])
    return paths


LOCK_DOCKERFILES = [path for path in DOCKERFILES if 'uv.lock' in copied_paths(path)]


def test_some_images_copy_the_lock():
    assert LOCK_DOCKERFILES


@pytest.mark.parametrize('dockerfile', LOCK_DOCKERFILES, ids=lambda path: str(path.relative_to(REPO_ROOT)))
def test_an_image_that_copies_the_lock_copies_each_member_manifest(dockerfile):
    # `uv sync --locked` and `uv export --locked` compare the members in the lock with the members on disk.
    paths = copied_paths(dockerfile)
    missing = [member for member in WORKSPACE_MEMBERS if not {member, f'{member}/', f'{member}/pyproject.toml'} & paths]
    assert missing == []
