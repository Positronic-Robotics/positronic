"""The GPU jobs of the DAgger train step on Nebius, from the host of the S3 key and of a Nebius CLI profile.

The S3 client of boto3 reads the key, the region and the endpoint from the AWS environment::

    python -m positronic.dagger.nebius --run=yambox-1 --rounds=3 --rig_urls=~/dagger/yambox-1.json \\
      --job.image=cr.uk-south1.nebius.cloud/<registry>/dagger-act:<tag>

It writes the URLs of the round driver to ``rig_urls``, for ``PresignedTrainer``. For each round, it waits for the
dataset of the round in the bucket, and then trains the round in a GPU job. It writes the log of each job beside
``rig_urls``, and deletes the job. When no job of a round puts the checkpoint, it puts ``failure.json``, which stops the
round driver.
"""

import json
import logging
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3
import configuronic as cfn
from botocore.config import Config
from botocore.exceptions import ClientError

from pimm.logging import init_logging
from positronic.dagger import presigned

# The URL file of a GPU job, in its container.
JOB_URLS = '/run/dagger/urls.json'
# The states of a Nebius job that ended.
_ENDED = ('COMPLETED', 'FAILED', 'CANCELLED')
_JOB_ID = re.compile(r'aijob-[a-z0-9]+')
_RUN_NAME = re.compile(r'[a-z0-9][a-z0-9-]*')


def _nebius(*arguments: str) -> str:
    result = subprocess.run(['nebius', *arguments], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f'nebius {" ".join(arguments[:3])} failed: {result.stderr.strip()}')
    return result.stdout


@dataclass(frozen=True)
class GpuJob:
    """The Nebius job that trains one round: the container image ``image`` on the platform ``platform``, for up to
    ``hours`` hours. A ``preemptible`` job is cheaper, and the platform can stop it."""

    image: str
    platform: str = 'gpu-b300-sxm'
    preset: str = '1gpu-24vcpu-346gb'
    disk: str = '250Gi'
    hours: int = 12
    preemptible: bool = True

    def run(self, name: str, urls: presigned.JobUrls, log: Path, poll_s: float) -> str:
        """Run the job ``name`` with the URLs ``urls``, check its state every ``poll_s`` seconds, write its log to
        ``log``, delete it, and return its last state."""
        with tempfile.TemporaryDirectory() as folder:
            urls_file = Path(folder) / 'urls.json'
            presigned.write_job_urls(urls_file, urls)
            created = _nebius(*self._create(name, urls_file))
        [job_id] = set(_JOB_ID.findall(created))
        logging.info('Round %d: the job %s (%s) runs', urls.index, name, job_id)
        try:
            state = self._wait(job_id, poll_s)
            log.write_text(_nebius('ai', 'job', 'logs', job_id, '--since', f'{self.hours + 1}h', '--timestamps'))
        finally:
            _nebius('ai', 'job', 'delete', '--id', job_id)
        logging.info('Round %d: the job %s ended %s and is deleted. Its log is in %s', urls.index, name, state, log)
        return state

    def _create(self, name: str, urls_file: Path) -> list[str]:
        arguments = ['ai', 'job', 'create', '--name', name, '--image', self.image]
        arguments += [
            '--container-command',
            'python',
            '--args',
            f'-m positronic.dagger.presigned job --urls={JOB_URLS}',
        ]
        arguments += ['--inject-file', f'{urls_file}:{JOB_URLS}', '--working-dir', '/positronic']
        arguments += ['--platform', self.platform, '--preset', self.preset, '--disk-size', self.disk]
        arguments += ['--timeout', f'{self.hours}h', '--format', 'json']
        if self.preemptible:
            arguments += ['--preemptible', '--follows-spot-price']
        return arguments

    @staticmethod
    def _wait(job_id: str, poll_s: float) -> str:
        while True:
            state = json.loads(_nebius('ai', 'job', 'get', job_id, '--format', 'json'))['status']['state']
            if state in _ENDED:
                return state
            time.sleep(poll_s)


def _exists(s3: Any, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response['Error']['Code'] in ('404', 'NoSuchKey'):
            return False
        raise
    return True


@cfn.config(bucket='positronic-dagger', attempts=2, expires_s=7 * 24 * 3600, poll_s=30.0, job=cfn.Config(GpuJob))
def train_rounds(
    run: str, rounds: int, rig_urls: str, job: GpuJob, bucket: str, attempts: int, expires_s: int, poll_s: float
) -> None:
    """Train each of the ``rounds`` rounds of the DAgger run ``run`` in a GPU job ``job``, from the objects of the run
    in ``bucket``. The URLs of the round driver go to ``rig_urls`` and are valid for ``expires_s`` seconds. A round gets
    up to ``attempts`` jobs. It checks the bucket and the jobs every ``poll_s`` seconds."""
    if not _RUN_NAME.fullmatch(run):
        raise ValueError(f'A run name has lowercase letters, digits and hyphens, not {run!r}')
    s3 = boto3.client('s3', config=Config(signature_version='s3v4'))
    if s3.list_objects_v2(Bucket=bucket, Prefix=presigned.run_prefix(run), MaxKeys=1).get('KeyCount', 0):
        raise ValueError(f'The bucket {bucket} has objects of the run {run}. Give the run a new name')
    output = Path(rig_urls).expanduser()
    presigned.write_rig_urls(output, presigned.sign_rig(s3, bucket, run, rounds, expires_s))
    logging.info('The URLs of the round driver for %d rounds of %s are in %s', rounds, run, output)
    for index in range(rounds):
        prefix = presigned.round_prefix(run, index)
        while not _exists(s3, bucket, prefix + presigned.DATASET + presigned.MANIFEST):
            time.sleep(poll_s)
        for attempt in range(1, attempts + 1):
            urls = presigned.sign_job(s3, bucket, run, index, job.hours * 3600 + 3600)
            log = output.parent / f'{run}-round-{index}-{attempt}.log'
            state = job.run(f'dagger-{run}-round-{index}-{attempt}', urls, log, poll_s)
            if _exists(s3, bucket, prefix + presigned.CHECKPOINTS + presigned.MANIFEST):
                break
            logging.warning('Round %d: job %d of %d ended %s with no checkpoint', index, attempt, attempts, state)
        else:
            failure = f'{attempts} jobs ended with no checkpoint. Their logs are beside {output} on the key host'
            key = prefix + presigned.CHECKPOINTS + presigned.FAILURE
            s3.put_object(Bucket=bucket, Key=key, Body=json.dumps({'round': index, 'failure': failure}).encode())
            raise RuntimeError(f'Round {index}: {failure}')
    logging.info('The %d rounds of %s are trained', rounds, run)


if __name__ == '__main__':
    init_logging()
    cfn.cli(train_rounds)
