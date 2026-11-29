"""The GPU VMs of the DAgger train step on Nebius, from the host of the S3 key, of a Nebius CLI profile and of an ssh
key. The S3 client of boto3 reads the key, the region and the endpoint from the AWS environment::

    python -m positronic.dagger.nebius --run=yambox-1 --rounds=3 --rig_urls=~/dagger/yambox-1.json \\
      --vm.image=cr.uk-south1.nebius.cloud/<registry>/dagger-act:<tag> --vm.labels='{"lane": "sasha"}'

It writes the URLs of the round driver to ``rig_urls``, for ``PresignedTrainer``. For each round, it waits for the
dataset of the round in the bucket, and then trains the round on a GPU VM. It writes the log of each VM beside
``rig_urls``, and deletes the VM. When no VM of a round puts the checkpoint, it puts ``failure.json``, which stops the
round driver.
"""

import json
import logging
import re
import signal
import subprocess
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import boto3
import configuronic as cfn
from botocore.config import Config
from botocore.exceptions import ClientError

from pimm.logging import init_logging
from positronic.dagger import presigned

# The URL file of the job, in its container.
JOB_URLS = '/run/dagger/urls.json'
# The URL file of the job and the name of its container, on the VM.
_VM_URLS = '/tmp/dagger-urls.json'
_CONTAINER = 'dagger-job'
# The exit code of ssh when it cannot reach the VM.
_SSH_FAILED = 255
# The states of a VM that stopped, when it does not reconcile. A new VM is STOPPED and reconciles until it starts.
_STOPPED = ('STOPPED', 'ERROR')
_RUN_NAME = re.compile(r'[a-z0-9][a-z0-9-]*')
_DELETE_ATTEMPTS = 3
# The label whose value is new for each VM that the host creates. Another key host can have a VM of the same name in the
# project, so the host deletes only a VM with its own value.
_TOKEN = 'token'


def _nebius(*arguments: str, stdin: str | None = None) -> str:
    result = subprocess.run(['nebius', *arguments], input=stdin, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f'nebius {" ".join(arguments[:3])} failed: {result.stderr.strip()}')
    return result.stdout


class VmNotDeleted(Exception):
    """The host could not delete a VM. The VM costs money until a person deletes it."""


class _Vm:
    """A VM of ``GpuVm`` while it lives: its project and name, the user and the ssh key ``key`` that the host logs in
    with, and ``deadline``, the monotonic time at which the host stops waiting for it. The host keeps the key of the
    VM in ``known_hosts``. It checks the VM every ``poll_s`` seconds."""

    def __init__(
        self, project: str, name: str, user: str, key: Path, known_hosts: Path, deadline: float, poll_s: float
    ):
        self.name = name
        self._project = project
        self._user = user
        self._key = key
        self._known_hosts = known_hosts
        self._deadline = deadline
        self._poll_s = poll_s
        self._address = ''

    def _status(self) -> dict[str, Any]:
        arguments = ('--parent-id', self._project, '--name', self.name, '--format', 'json')
        return json.loads(_nebius('compute', 'instance', 'get-by-name', *arguments))['status']

    def _wait(self, deadline: float) -> None:
        if time.monotonic() > deadline:
            raise TimeoutError(f'The VM {self.name} is past its deadline')
        time.sleep(self._poll_s)

    def start(self) -> str:
        """Wait for the VM to run, and return its public address."""
        while (status := self._status())['state'] != 'RUNNING':
            if status['state'] == 'DELETING' or (status['state'] in _STOPPED and not status.get('reconciling')):
                raise RuntimeError(f'The VM {self.name} is {status["state"]} before it runs')
            self._wait(self._deadline)
        self._address = status['network_interfaces'][0]['public_ip_address']['address'].split('/')[0]
        return self._address

    def ssh(self, command: str, stdin: str = '') -> subprocess.CompletedProcess:
        options = ['-i', str(self._key), '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'LogLevel=ERROR']
        options += ['-o', 'StrictHostKeyChecking=accept-new', '-o', f'UserKnownHostsFile={self._known_hosts}']
        options += ['-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30']
        arguments = ['ssh', *options, f'{self._user}@{self._address}', command]
        try:
            timeout = max(1.0, self._deadline - time.monotonic())
            return subprocess.run(arguments, input=stdin, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(f'The VM {self.name} is past its deadline') from error

    def checked(self, command: str, stdin: str = '') -> str:
        """The output of ``command`` on the VM. Raise when it fails."""
        result = self.ssh(command, stdin)
        if result.returncode != 0:
            raise RuntimeError(f'{" ".join(command.split()[:3])} on the VM failed: {result.stderr.strip()}')
        return result.stdout

    def reached(self, command: str, within_s: float | None = None) -> subprocess.CompletedProcess | None:
        """The result of ``command`` on the VM, which ssh tries again while the VM runs, for up to ``within_s`` seconds
        when given. ``None`` when the VM stops."""
        deadline = self._deadline if within_s is None else min(self._deadline, time.monotonic() + within_s)
        while (result := self.ssh(command)).returncode == _SSH_FAILED:
            if self._status()['state'] != 'RUNNING':
                return None
            if time.monotonic() > deadline:
                raise TimeoutError(f'ssh did not reach the VM {self.name}: {result.stderr.strip()}')
            self._wait(deadline)
        return result


@dataclass(frozen=True)
class GpuVm:
    """The Nebius VM that trains one round: the container image ``image`` on the platform ``platform``. The host
    deletes the VM after ``hours`` hours at the most. A ``preemptible`` VM is cheaper, and the platform can stop it. The
    VM gets ``labels`` and the labels ``run``, ``kind``, ``deadline``, ``max_restarts`` and ``token``. The host logs in
    to the ``user`` of ``boot_image`` with the ssh key ``ssh_key``. It gives ssh ``connect_s`` seconds to reach a VM
    that runs."""

    image: str
    labels: Mapping[str, str] = field(default_factory=dict)
    platform: str = 'gpu-b300-sxm'
    preset: str = '1gpu-24vcpu-346gb'
    boot_image: str = 'ubuntu24.04-cuda13.0'
    user: str = 'ubuntu'
    disk_gib: int = 200
    hours: int = 6
    preemptible: bool = True
    ssh_key: str = '~/.ssh/id_ed25519'
    connect_s: float = 600.0

    def _create(self, project: str, name: str, run: str, key: Path, token: str) -> list[str]:
        deadline = (datetime.now(UTC) + timedelta(hours=self.hours)).strftime('%Y%m%dt%H%Mz')
        labels = {**self.labels, 'run': run, 'kind': 'train', 'deadline': deadline, 'max_restarts': '0', _TOKEN: token}
        subnet = _nebius(
            'vpc', 'subnet', 'list', '--parent-id', project, '--format', 'jsonpath={.items[0].metadata.id}'
        )
        public_key = ' '.join(key.with_name(f'{key.name}.pub').read_text().split()[:2])
        interface = {'name': 'eth0', 'subnet_id': subnet.strip(), 'ip_address': {}, 'public_ip_address': {}}
        arguments = ['compute', 'instance', 'create', '--async', '--parent-id', project, '--name', name]
        arguments += ['--labels', ','.join(f'{key}={value}' for key, value in labels.items())]
        arguments += ['--resources-platform', self.platform, '--resources-preset', self.preset]
        arguments += ['--boot-disk-attach-mode', 'read_write', '--boot-disk-managed-disk-name', f'{name}-boot']
        arguments += ['--boot-disk-managed-disk-source-image-family-image-family', self.boot_image]
        arguments += ['--boot-disk-managed-disk-size-gibibytes', str(self.disk_gib)]
        arguments += ['--boot-disk-managed-disk-type', 'network_ssd', '--network-interfaces', json.dumps([interface])]
        arguments += ['--cloud-init-user-data', f'#cloud-config\nssh_authorized_keys:\n  - "{public_key}"\n']
        if self.preemptible:
            arguments += ['--preemptible-on-preemption', 'stop', '--follows-spot-price', '--recovery-policy', 'fail']
        return arguments

    def _docker_run(self, command: Sequence[str]) -> list[str]:
        mount = f'{_VM_URLS}:{JOB_URLS}:ro'
        run = ['sudo', 'docker', 'run', '-d', '--name', _CONTAINER, '--gpus', 'all', '--shm-size', '16g']
        return [*run, '-v', mount, '-w', '/positronic', self.image, *command]

    def _job(self, vm: _Vm, urls: presigned.JobUrls, log: Path) -> int | None:
        if vm.reached('cloud-init status --wait', within_s=self.connect_s) is None:
            return None
        registry = self.image.split('/')[0]
        login = json.loads(_nebius('registry', 'docker-credential', 'get', stdin=registry))
        vm.checked(f'sudo docker login {registry} --username {login["Username"]} --password-stdin', login['Secret'])
        vm.checked(f'umask 077 && cat > {_VM_URLS}', presigned.job_urls_json(urls))
        command = ['python', '-m', 'positronic.dagger.presigned', 'job', f'--urls={JOB_URLS}']
        vm.checked(' '.join(self._docker_run(command)))
        waited = vm.reached(f'sudo docker wait {_CONTAINER}')
        logs = vm.reached(f'sudo docker logs --timestamps {_CONTAINER} 2>&1')
        presigned.write_private(log, '' if logs is None else logs.stdout)
        return int(waited.stdout) if waited is not None and waited.returncode == 0 else None

    @staticmethod
    def _delete(project: str, name: str, token: str) -> None:
        """Delete the VM ``name`` with the label ``token`` and its boot disk, if the project has it."""
        errors = []
        while len(errors) < _DELETE_ATTEMPTS:
            try:
                arguments = ('--parent-id', project, '--all', '--format', 'json')
                for vm in json.loads(_nebius('compute', 'instance', 'list', *arguments)).get('items', []):
                    metadata = vm['metadata']
                    if metadata['name'] == name and metadata.get('labels', {}).get(_TOKEN) == token:
                        _nebius('compute', 'instance', 'delete', '--id', metadata['id'])
                return
            except RuntimeError as error:
                errors.append(error)
                logging.warning('Delete %d of the VM %s failed: %s', len(errors), name, error)
        raise VmNotDeleted(f'The host could not delete the VM {name}. Delete it by hand') from errors[-1]

    def run(self, name: str, run: str, urls: presigned.JobUrls, log: Path, poll_s: float) -> int | None:
        """Run the job of ``urls`` on the new VM ``name`` of the DAgger run ``run``, write its log to ``log``, and
        delete the VM. Check the VM every ``poll_s`` seconds. The value is the exit code of the job, or ``None`` when
        the VM stopped first."""
        project = _nebius('config', 'get', 'parent-id').strip()
        key = Path(self.ssh_key).expanduser()
        token = uuid.uuid4().hex
        with tempfile.TemporaryDirectory() as folder:
            deadline = time.monotonic() + self.hours * 3600
            vm = _Vm(project, name, self.user, key, Path(folder) / 'known_hosts', deadline, poll_s)
            try:
                _nebius(*self._create(project, name, run, key, token))
                logging.info('Round %d: the VM %s runs at %s', urls.index, name, vm.start())
                return self._job(vm, urls, log)
            finally:
                self._delete(project, name, token)
                logging.info('Round %d: the VM %s is deleted. Its log is in %s', urls.index, name, log)


def _exists(s3: Any, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response['Error']['Code'] in ('404', 'NoSuchKey'):
            return False
        raise
    return True


def _train_round(
    s3: Any, bucket: str, run: str, index: int, vm: GpuVm, attempts: int, parts: int, poll_s: float, logs: Path
) -> None:
    """Wait for the dataset of round ``index`` of the run ``run``, and train it on up to ``attempts`` VMs ``vm``. A
    folder of the job gets the URLs of ``parts`` parts. Raise when no VM puts the checkpoint."""
    prefix = presigned.round_prefix(run, index)
    while not _exists(s3, bucket, prefix + presigned.DATASET + presigned.MANIFEST):
        time.sleep(poll_s)
    for attempt in range(1, attempts + 1):
        urls = presigned.sign_job(s3, bucket, run, index, parts, vm.hours * 3600 + 3600)
        log = logs / f'{run}-round-{index}-{attempt}.log'
        try:
            exit_code = vm.run(f'dagger-{run}-round-{index}-{attempt}', run, urls, log, poll_s)
        except (RuntimeError, TimeoutError) as error:
            exit_code = None
            logging.warning('Round %d: VM %d of %d failed: %s', index, attempt, attempts, error)
        if _exists(s3, bucket, prefix + presigned.CHECKPOINTS + presigned.MANIFEST):
            return
        logging.warning('Round %d: VM %d of %d ended %s with no checkpoint', index, attempt, attempts, exit_code)
    raise RuntimeError(f'{attempts} VMs ended with no checkpoint. Their logs are in {logs} on the key host')


@cfn.config(
    bucket='positronic-dagger', attempts=2, parts=16, expires_s=7 * 24 * 3600, poll_s=30.0, vm=cfn.Config(GpuVm)
)
def train_rounds(
    run: str,
    rounds: int,
    rig_urls: str,
    vm: GpuVm,
    bucket: str,
    attempts: int,
    parts: int,
    expires_s: int,
    poll_s: float,
) -> None:
    """Train each of the ``rounds`` rounds of the DAgger run ``run`` on a GPU VM ``vm``, from the objects of the run in
    ``bucket``. The URLs of the round driver go to ``rig_urls`` and are valid for ``expires_s`` seconds. A folder of a
    round moves in at most ``parts`` parts of ``presigned.PART_BYTES``. A round gets up to ``attempts`` VMs. It checks
    the bucket and the VMs every ``poll_s`` seconds. When it stops in a round, it puts a failure for that round and
    each later round, which stops the round driver."""
    if not _RUN_NAME.fullmatch(run):
        raise ValueError(f'A run name has lowercase letters, digits and hyphens, not {run!r}')
    s3 = boto3.client('s3', config=Config(signature_version='s3v4'))
    if s3.list_objects_v2(Bucket=bucket, Prefix=presigned.run_prefix(run), MaxKeys=1).get('KeyCount', 0):
        raise ValueError(f'The bucket {bucket} has objects of the run {run}. Give the run a new name')
    output = Path(rig_urls).expanduser()
    presigned.write_rig_urls(output, presigned.sign_rig(s3, bucket, run, rounds, parts, expires_s))
    logging.info('The URLs of the round driver for %d rounds of %s are in %s', rounds, run, output)
    for index in range(rounds):
        try:
            _train_round(s3, bucket, run, index, vm, attempts, parts, poll_s, output.parent)
        except BaseException as error:
            for later in range(index, rounds):
                key = presigned.round_prefix(run, later) + presigned.CHECKPOINTS + presigned.FAILURE
                failure = json.dumps({'round': index, 'failure': f'The key host stopped: {error}'}).encode()
                s3.put_object(Bucket=bucket, Key=key, Body=failure)
            raise
    logging.info('The %d rounds of %s are trained', rounds, run)


def _exit(signum: int, frame: Any) -> None:
    raise SystemExit(128 + signum)


if __name__ == '__main__':
    init_logging()
    # The default action of these signals ends the process with no `finally`, so the VM of a round would stay.
    signal.signal(signal.SIGTERM, _exit)
    signal.signal(signal.SIGHUP, _exit)
    cfn.cli(train_rounds)
