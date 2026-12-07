"""Fetches RoboDojo's assets from its Hugging Face dataset at a pinned revision, as ``launcher.py`` runs it.

It runs in RoboDojo's own interpreter, which has ``huggingface_hub``. It lists the asset folder only: the dataset also
holds about 3.7 TB of demonstrations and checkpoints, and a listing of the whole tree uses up the hub's request limit
for an anonymous client before the first download. A request that the hub limits waits and runs again.
"""

import argparse
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

# The hub's status for a request over its rate limit.
_TOO_MANY_REQUESTS = 429
# The wait before a limited request runs again, when the hub names no wait. The hub counts requests per 5 minutes.
_RATE_LIMIT_WAIT = 60.0  # s
_RATE_LIMIT_ATTEMPTS = 30
# The downloads at a time, as ``snapshot_download`` runs them.
_WORKERS = 8


def _retry_after(error: BaseException | None) -> float | None:
    """The wait that a rate-limit error of the hub asks for, or None for any other error.

    The hub raises a failed HEAD request of a download as another error, which the HTTP error causes.
    """
    while error is not None:
        response = getattr(error, 'response', None)
        if response is not None and response.status_code == _TOO_MANY_REQUESTS:
            try:
                return float(response.headers.get('Retry-After', _RATE_LIMIT_WAIT))
            except ValueError:
                return _RATE_LIMIT_WAIT
        error = error.__cause__
    return None


def with_rate_limit(call: Callable[[], Any], sleep: Callable[[float], None] = time.sleep) -> Any:
    """``call()``, run again after the hub's wait while the hub limits it."""
    for _ in range(_RATE_LIMIT_ATTEMPTS - 1):
        try:
            return call()
        except Exception as error:
            wait = _retry_after(error)
            if wait is None:
                raise
            sleep(wait)
    return call()


def fetch(files: Iterable[str], download: Callable[[str], Any], sleep: Callable[[float], None] = time.sleep) -> int:
    """Download each of ``files`` and return how many there are."""
    names = list(files)
    with ThreadPoolExecutor(_WORKERS) as pool:
        for _ in pool.map(lambda name: with_rate_limit(lambda: download(name), sleep), names):
            pass
    return len(names)


def main() -> None:
    # The hub client is in RoboDojo's interpreter; positronic's tests import this module without it.
    from huggingface_hub import HfApi, hf_hub_download  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    from huggingface_hub.hf_api import RepoFile  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    parser = argparse.ArgumentParser(description='Fetch a folder of a Hugging Face dataset at a revision.')
    parser.add_argument('repo')
    parser.add_argument('revision')
    parser.add_argument('folder')
    parser.add_argument('dest')
    args = parser.parse_args()

    def listing() -> list[str]:
        tree = HfApi().list_repo_tree(
            args.repo, path_in_repo=args.folder, recursive=True, revision=args.revision, repo_type='dataset'
        )
        return [entry.path for entry in tree if isinstance(entry, RepoFile)]

    def download(name: str) -> str:
        return hf_hub_download(args.repo, name, repo_type='dataset', revision=args.revision, local_dir=args.dest)

    count = fetch(with_rate_limit(listing), download)
    print(f'{count} files of {args.repo}/{args.folder} at {args.revision}')


if __name__ == '__main__':
    main()
