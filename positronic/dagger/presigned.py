"""The train step of a DAgger round on a GPU job of another host, through presigned S3 URLs. The round driver and the
GPU job hold no key: the host of the key signs a URL for each object that they move.

The objects of round ``n`` of the run ``run`` are under ``runs/<run>/round-<n>/`` in the bucket:

- ``episodes/``: the records of the round, from the round driver.
- ``dataset/``: the training data of the round, and ``commands.json``, the convert and the train command of the model,
  from the round driver.
- ``checkpoints/``: the checkpoint of the round, from the GPU job. Or ``failure.json``, from the host of the key when no
  job trained the round.

A folder moves as a tar archive in parts of at most ``PART_BYTES``, and then a manifest of the parts. The manifest goes
last, so it shows that the folder is complete.

``sign_rig`` signs the URLs of the round driver for each round of a run, and ``sign_job`` the URLs of the GPU job of one
round. ``positronic.dagger.nebius`` signs them and runs each GPU job on a VM. On the round driver, ``PresignedTrainer``
is the trainer. On the GPU job::

    python -m positronic.dagger.presigned job --urls=/run/dagger/urls.json
"""

import hashlib
import json
import logging
import math
import os
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Any, TypeVar

import configuronic as cfn
import httpx

from pimm.logging import init_logging
from positronic.dagger.rounds import CHECKPOINT, RECORDS, TRAINING_DATA, LocalTrainer, Trainer, round_folders

# The size of a part of a folder. A presigned PUT takes at most 5 GiB.
PART_BYTES = 1 << 30
EPISODES = 'episodes/'
DATASET = 'dataset/'
CHECKPOINTS = 'checkpoints/'
MANIFEST = 'manifest.json'
COMMANDS = 'commands.json'
FAILURE = 'failure.json'
_CHUNK = 1 << 20
_TIMEOUT = httpx.Timeout(60.0)
_ATTEMPTS = 3
_T = TypeVar('_T')


def run_prefix(run: str) -> str:
    """The prefix of the objects of the DAgger run ``run``."""
    return f'runs/{run}/'


def round_prefix(run: str, index: int) -> str:
    """The prefix of the objects of DAgger round ``index`` of the run ``run``."""
    return f'{run_prefix(run)}round-{index}/'


@dataclass(frozen=True)
class FolderUrls:
    """The URLs of a folder in the bucket: of its manifest, and of each part that it can have."""

    manifest: str
    parts: tuple[str, ...]


@dataclass(frozen=True)
class RoundUrls:
    """The URLs of the round driver for one round: PUT for ``episodes``, ``dataset`` and ``commands``, and GET for
    ``checkpoint`` and ``failure``."""

    episodes: FolderUrls
    dataset: FolderUrls
    commands: str
    checkpoint: FolderUrls
    failure: str


@dataclass(frozen=True)
class JobUrls:
    """The URLs of the GPU job of round ``index``: GET for ``dataset`` and ``commands``, and PUT for ``checkpoint``."""

    index: int
    dataset: FolderUrls
    commands: str
    checkpoint: FolderUrls


def write_private(path: Path, text: str) -> None:
    """Write ``text`` to ``path``, which only its owner can read. A new file replaces ``path`` at once, so a reader
    never sees a part of it."""
    partial = path.with_name(f'.{path.name}.partial')
    descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(descriptor, 0o600)
    with os.fdopen(descriptor, 'w') as file:
        file.write(text)
    os.replace(partial, path)


def write_rig_urls(path: Path, urls: Sequence[RoundUrls]) -> None:
    """Write the URLs of the round driver for each round to ``path``. The URLs give access until they expire."""
    write_private(path, json.dumps([asdict(each) for each in urls]))


def job_urls_json(urls: JobUrls) -> str:
    """The URLs of a GPU job as the JSON of its URL file."""
    return json.dumps(asdict(urls))


def _folder_urls(data: Mapping[str, Any]) -> FolderUrls:
    return FolderUrls(data['manifest'], tuple(data['parts']))


def read_rig_urls(path: Path) -> list[RoundUrls]:
    """The URLs of the round driver for each round, from a file of ``write_rig_urls``."""
    return [
        RoundUrls(
            episodes=_folder_urls(each['episodes']),
            dataset=_folder_urls(each['dataset']),
            commands=each['commands'],
            checkpoint=_folder_urls(each['checkpoint']),
            failure=each['failure'],
        )
        for each in json.loads(path.read_text())
    ]


def read_job_urls(path: Path) -> JobUrls:
    """The URLs of a GPU job, from a file of ``job_urls_json``."""
    data = json.loads(path.read_text())
    return JobUrls(
        index=data['index'],
        dataset=_folder_urls(data['dataset']),
        commands=data['commands'],
        checkpoint=_folder_urls(data['checkpoint']),
    )


def _sign(s3: Any, method: str, bucket: str, key: str, expires_s: int) -> str:
    return s3.generate_presigned_url(method, Params={'Bucket': bucket, 'Key': key}, ExpiresIn=expires_s)


def _part(index: int) -> str:
    return f'part-{index:03d}.tar'


def _sign_folder(s3: Any, method: str, bucket: str, prefix: str, parts: int, expires_s: int) -> FolderUrls:
    return FolderUrls(
        _sign(s3, method, bucket, prefix + MANIFEST, expires_s),
        tuple(_sign(s3, method, bucket, prefix + _part(i), expires_s) for i in range(parts)),
    )


def sign_rig(s3: Any, bucket: str, run: str, rounds: int, parts: int, expires_s: int) -> list[RoundUrls]:
    """The URLs of the round driver for each of the ``rounds`` rounds of the run ``run``, valid for ``expires_s``
    seconds. A folder gets the URLs of ``parts`` parts. ``s3`` is a boto3 S3 client."""
    urls = []
    for index in range(rounds):
        prefix = round_prefix(run, index)
        urls.append(
            RoundUrls(
                episodes=_sign_folder(s3, 'put_object', bucket, prefix + EPISODES, parts, expires_s),
                dataset=_sign_folder(s3, 'put_object', bucket, prefix + DATASET, parts, expires_s),
                commands=_sign(s3, 'put_object', bucket, prefix + DATASET + COMMANDS, expires_s),
                checkpoint=_sign_folder(s3, 'get_object', bucket, prefix + CHECKPOINTS, parts, expires_s),
                failure=_sign(s3, 'get_object', bucket, prefix + CHECKPOINTS + FAILURE, expires_s),
            )
        )
    return urls


def sign_job(s3: Any, bucket: str, run: str, index: int, parts: int, expires_s: int) -> JobUrls:
    """The URLs of the GPU job of round ``index`` of the run ``run``, valid for ``expires_s`` seconds. A folder gets
    the URLs of ``parts`` parts."""
    prefix = round_prefix(run, index)
    return JobUrls(
        index=index,
        dataset=_sign_folder(s3, 'get_object', bucket, prefix + DATASET, parts, expires_s),
        commands=_sign(s3, 'get_object', bucket, prefix + DATASET + COMMANDS, expires_s),
        checkpoint=_sign_folder(s3, 'put_object', bucket, prefix + CHECKPOINTS, parts, expires_s),
    )


def _retry(action: Callable[[], _T]) -> _T:
    for attempt in range(1, _ATTEMPTS):
        try:
            return action()
        except httpx.TransportError as error:
            logging.warning('Attempt %d of %d failed: %r. Trying again', attempt, _ATTEMPTS, error)
            time.sleep(attempt)
    return action()


def _succeeded(response: httpx.Response) -> httpx.Response:
    """``response``, when it succeeded. The error leaves out the query of the URL, which holds the signature."""
    if response.is_error:
        url = response.request.url.copy_with(query=None)
        body = response.read().decode(errors='replace')[:300]
        raise RuntimeError(f'{response.request.method} {url} gave {response.status_code}: {body}')
    return response


def _slice(file: IO[bytes], start: int, length: int) -> Iterator[bytes]:
    file.seek(start)
    while length > 0:
        chunk = file.read(min(_CHUNK, length))
        length -= len(chunk)
        yield chunk


def _put(url: str, file: IO[bytes], start: int, length: int) -> None:
    def put():
        headers = {'Content-Length': str(length)}
        _succeeded(httpx.put(url, content=_slice(file, start, length), headers=headers, timeout=_TIMEOUT))

    _retry(put)


def put_bytes(url: str, data: bytes) -> None:
    """Put ``data`` through the PUT URL ``url``."""
    _retry(lambda: _succeeded(httpx.put(url, content=data, timeout=_TIMEOUT)))


def get_bytes(url: str) -> bytes:
    """The object of the GET URL ``url``."""
    return _retry(lambda: _succeeded(httpx.get(url, timeout=_TIMEOUT)).content)


def exists(url: str) -> bool:
    """Whether the object of the GET URL ``url`` is in the bucket."""

    def get():
        response = httpx.get(url, headers={'Range': 'bytes=0-0'}, timeout=_TIMEOUT)
        return response.status_code != httpx.codes.NOT_FOUND and bool(_succeeded(response))

    return _retry(get)


def put_folder(folder: Path, urls: FolderUrls) -> None:
    """Put ``folder`` through the PUT URLs ``urls``."""
    with tempfile.TemporaryFile() as archive:
        with tarfile.open(fileobj=archive, mode='w') as tar:
            tar.add(folder, arcname='.')
        size = archive.tell()
        parts = max(1, math.ceil(size / PART_BYTES))
        if parts > len(urls.parts):
            raise ValueError(f'{folder} is {size} bytes, but its URLs take at most {len(urls.parts) * PART_BYTES}')
        archive.seek(0)
        digest = hashlib.file_digest(archive, 'sha256').hexdigest()
        for index in range(parts):
            start = index * PART_BYTES
            _put(urls.parts[index], archive, start, min(PART_BYTES, size - start))
        put_bytes(urls.manifest, json.dumps({'parts': parts, 'size': size, 'sha256': digest}).encode())
    logging.info('Put %s: %d bytes in %d parts', folder, size, parts)


def get_folder(urls: FolderUrls, folder: Path) -> None:
    """Get the folder of the GET URLs ``urls`` into ``folder``, which must not exist."""
    manifest = json.loads(get_bytes(urls.manifest))
    if manifest['parts'] > len(urls.parts):
        raise ValueError(f'The folder has {manifest["parts"]} parts, but its URLs give {len(urls.parts)}')
    with tempfile.TemporaryFile() as archive:
        for url in urls.parts[: manifest['parts']]:
            start = archive.tell()

            def get(url=url, start=start):
                archive.seek(start)
                archive.truncate()
                with httpx.stream('GET', url, timeout=_TIMEOUT) as response:
                    _succeeded(response)
                    for chunk in response.iter_bytes(_CHUNK):
                        archive.write(chunk)

            _retry(get)
        size = archive.tell()
        archive.seek(0)
        digest = hashlib.file_digest(archive, 'sha256').hexdigest()
        if (size, digest) != (manifest['size'], manifest['sha256']):
            raise ValueError(
                f'The parts of the folder are {size} bytes with SHA-256 {digest}, not as the manifest says'
            )
        archive.seek(0)
        folder.mkdir(parents=True)
        with tarfile.open(fileobj=archive) as tar:
            tar.extractall(folder, filter='data')
    logging.info('Got %s: %d bytes in %d parts', folder, size, manifest['parts'])


class PresignedTrainer(Trainer):
    """Trains each round on a GPU job of another host, through the URLs of the round driver in the file ``urls``. The
    host of the key signs them with ``sign_rig``. It checks for the checkpoint every ``poll_s`` seconds, for up to
    ``timeout_s`` seconds."""

    def __init__(self, urls: str, poll_s: float = 30.0, timeout_s: float = 24 * 3600.0):
        self._urls = read_rig_urls(Path(urls).expanduser())
        self._poll_s = poll_s
        self._timeout_s = timeout_s

    @staticmethod
    def _trained(index: int, urls: RoundUrls) -> bool:
        """Whether the checkpoint of round ``index`` is in the bucket. Raise when the key host put a failure."""
        if exists(urls.failure):
            raise RuntimeError(f'No GPU job trained round {index}: {get_bytes(urls.failure).decode()}')
        return exists(urls.checkpoint.manifest)

    def _wait(self, index: int, urls: RoundUrls) -> None:
        """Wait for the checkpoint of round ``index``. A wait for a GPU job takes hours, so a bucket out of reach is no
        error."""
        deadline = time.monotonic() + self._timeout_s
        while True:
            try:
                if self._trained(index, urls):
                    return
            except httpx.TransportError as error:
                logging.warning('Round %d: the bucket is out of reach: %r. Trying again', index, error)
            if time.monotonic() > deadline:
                raise TimeoutError(f'No checkpoint of round {index} came in {self._timeout_s} s')
            time.sleep(self._poll_s)

    def train(self, index: int, commands: Sequence[Sequence[str]], folders: Mapping[str, Path]) -> None:
        if index >= len(self._urls):
            raise ValueError(f'The URLs of the round driver are for {len(self._urls)} rounds, so not for round {index}')
        urls = self._urls[index]
        if self._trained(index, urls):
            raise ValueError(
                f'The bucket has a checkpoint of round {index}, so the URLs are of a run that started before. Start '
                'the key host with a new run name'
            )
        put_folder(folders[RECORDS], urls.episodes)
        put_bytes(urls.commands, json.dumps([list(command) for command in commands]).encode())
        put_folder(folders[TRAINING_DATA], urls.dataset)
        logging.info('Round %d: the dataset is in the bucket. Waiting for the checkpoint of a GPU job', index)
        self._wait(index, urls)
        get_folder(urls.checkpoint, folders[CHECKPOINT])


@cfn.config(work_dir='/tmp/dagger')
def job(urls: str, work_dir: str) -> None:
    """Train one round on the GPU job: get the training data and the commands through the URLs in the file ``urls``,
    from ``sign_job``, run the commands in the round folders under ``work_dir``, and put the checkpoint."""
    job_urls = read_job_urls(Path(urls))
    folders = round_folders(Path(work_dir), job_urls.index)
    get_folder(job_urls.dataset, folders[TRAINING_DATA])
    LocalTrainer().train(job_urls.index, json.loads(get_bytes(job_urls.commands)), folders)
    put_folder(folders[CHECKPOINT], job_urls.checkpoint)


if __name__ == '__main__':
    init_logging()
    cfn.cli({'job': job})
