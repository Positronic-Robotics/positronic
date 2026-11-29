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
import subprocess
import time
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


def _nebius(*arguments: str, stdin: str | None = None) -> str:
    result = subprocess.run(['nebius', *arguments], input=stdin, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f'nebius {" ".join(arguments[:3])} failed: {result.stderr.strip()}')
    return result.stdout


class _Vm:
    """A VM of ``GpuVm`` while it lives: its project and name, the ssh key ``key`` of the host, and ``deadline``, the
    monotonic time at which the host stops waiting for it. It checks the VM every ``poll_s`` seconds."""

    def __init__(self, project: str, name: str, key: Path, deadline: float, poll_s: float):
        self.name = name
        self._project = project
        self._key = key
        self._deadline = deadline
        self._poll_s = poll_s
        self._address = ''

    def _status(self) -> dict[str, Any]:
        arguments = ('--parent-id', self._project, '--name', self.name, '--format', 'json')
        return json.loads(_nebius('compute', 'instance', 'get-by-name', *arguments))['status']

    def _wait(self) -> None:
        if time.monotonic() > self._deadline:
            raise TimeoutError(f'The VM {self.name} is past its deadline')
        time.sleep(self._poll_s)

    def start(self) -> str:
        """Wait for the VM to run, and return its public address."""
        while (status := self._status())['state'] != 'RUNNING':
            if status['state'] == 'DELETING' or (status['state'] in _STOPPED and not status.get('reconciling')):
                raise RuntimeError(f'The VM {self.name} is {status["state"]} before it runs')
            self._wait()
        self._address = status['network_interfaces'][0]['public_ip_address']['address'].split('/')[0]
        return self._address

    def ssh(self, command: str, stdin: str = '') -> subprocess.CompletedProcess:
        options = ['-i', str(self._key), '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes']
        options += ['-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR']
        options += ['-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30']
        arguments = ['ssh', *options, f'ubuntu@{self._address}', command]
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

    def reached(self, command: str) -> subprocess.CompletedProcess | None:
        """The result of ``command`` on the VM, which ssh tries again while the VM runs. ``None`` when the VM stops."""
        while (result := self.ssh(command)).returncode == _SSH_FAILED:
            if self._status()['state'] != 'RUNNING':
                return None
            self._wait()
        return result


@dataclass(frozen=True)
class GpuVm:
    """The Nebius VM that trains one round: the container image ``image`` on the platform ``platform``. The host
    deletes the VM after ``hours`` hours at the most. A ``preemptible`` VM is cheaper, and the platform can stop it. The
    VM gets ``labels`` and the labels ``run``, ``kind``, ``deadline`` and ``max_restarts``. The host reaches it with the
    ssh key ``ssh_key``."""

    image: str
    labels: Mapping[str, str] = field(default_factory=dict)
    platform: str = 'gpu-b300-sxm'
    preset: str = '1gpu-24vcpu-346gb'
    boot_image: str = 'ubuntu24.04-cuda13.0'
    disk_gib: int = 200
    hours: int = 6
    preemptible: bool = True
    ssh_key: str = '~/.ssh/id_ed25519'

    def run(self, name: str, run: str, urls: presigned.JobUrls, log: Path, poll_s: float) -> int | None:
        """Run the job of ``urls`` on the new VM ``name`` of the DAgger run ``run``, write its log to ``log``, and
        delete the VM. Check the VM every ``poll_s`` seconds. The value is the exit code of the job, or ``None`` when
        the VM stopped first."""
        project = _nebius('config', 'get', 'parent-id').strip()
        key = Path(self.ssh_key).expanduser()
        vm = _Vm(project, name, key, time.monotonic() + self.hours * 3600, poll_s)
        try:
            _nebius(*self._create(project, name, run, key))
            logging.info('Round %d: the VM %s runs at %s', urls.index, name, vm.start())
            return self._job(vm, urls, log)
        finally:
            self._delete(project, name)
            logging.info('Round %d: the VM %s is deleted. Its log is in %s', urls.index, name, log)

    @staticmethod
    def _delete(project: str, name: str) -> None:
        """Delete the VM ``name`` and its boot disk, if the project has it."""
        vms = json.loads(_nebius('compute', 'instance', 'list', '--parent-id', project, '--format', 'json'))
        for vm in vms.get('items', []):
            if vm['metadata']['name'] == name:
                _nebius('compute', 'instance', 'delete', '--id', vm['metadata']['id'])

    def _create(self, project: str, name: str, run: str, key: Path) -> list[str]:
        deadline = (datetime.now(UTC) + timedelta(hours=self.hours)).strftime('%Y%m%dt%H%Mz')
        labels = {**self.labels, 'run': run, 'kind': 'train', 'deadline': deadline, 'max_restarts': '0'}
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

    def _job(self, vm: _Vm, urls: presigned.JobUrls, log: Path) -> int | None:
        if vm.reached('cloud-init status --wait') is None:
            return None
        registry = self.image.split('/')[0]
        login = json.loads(_nebius('registry', 'docker-credential', 'get', stdin=registry))
        vm.checked(f'sudo docker login {registry} --username {login["Username"]} --password-stdin', login['Secret'])
        vm.checked(f'umask 077 && cat > {_VM_URLS}', presigned.job_urls_json(urls))
        command = ['python', '-m', 'positronic.dagger.presigned', 'job', f'--urls={JOB_URLS}']
        vm.checked(' '.join(self._docker_run(command)))
        waited = vm.reached(f'sudo docker wait {_CONTAINER}')
        logs = vm.reached(f'sudo docker logs --timestamps {_CONTAINER} 2>&1')
        log.write_text('' if logs is None else logs.stdout)
        return int(waited.stdout) if waited is not None and waited.returncode == 0 else None

    def _docker_run(self, command: Sequence[str]) -> list[str]:
        mount = f'{_VM_URLS}:{JOB_URLS}:ro'
        run = ['sudo', 'docker', 'run', '-d', '--name', _CONTAINER, '--gpus', 'all', '--shm-size', '16g']
        return [*run, '-v', mount, '-w', '/positronic', self.image, *command]


def _exists(s3: Any, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response['Error']['Code'] in ('404', 'NoSuchKey'):
            return False
        raise
    return True


@cfn.config(bucket='positronic-dagger', attempts=2, expires_s=7 * 24 * 3600, poll_s=30.0, vm=cfn.Config(GpuVm))
def train_rounds(
    run: str, rounds: int, rig_urls: str, vm: GpuVm, bucket: str, attempts: int, expires_s: int, poll_s: float
) -> None:
    """Train each of the ``rounds`` rounds of the DAgger run ``run`` on a GPU VM ``vm``, from the objects of the run in
    ``bucket``. The URLs of the round driver go to ``rig_urls`` and are valid for ``expires_s`` seconds. A round gets
    up to ``attempts`` VMs. It checks the bucket and the VMs every ``poll_s`` seconds."""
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
            urls = presigned.sign_job(s3, bucket, run, index, vm.hours * 3600 + 3600)
            log = output.parent / f'{run}-round-{index}-{attempt}.log'
            try:
                exit_code = vm.run(f'dagger-{run}-round-{index}-{attempt}', run, urls, log, poll_s)
            except (RuntimeError, TimeoutError) as error:
                exit_code = None
                logging.warning('Round %d: VM %d of %d failed: %s', index, attempt, attempts, error)
            if _exists(s3, bucket, prefix + presigned.CHECKPOINTS + presigned.MANIFEST):
                break
            logging.warning('Round %d: VM %d of %d ended %s with no checkpoint', index, attempt, attempts, exit_code)
        else:
            failure = f'{attempts} VMs ended with no checkpoint. Their logs are beside {output} on the key host'
            key = prefix + presigned.CHECKPOINTS + presigned.FAILURE
            s3.put_object(Bucket=bucket, Key=key, Body=json.dumps({'round': index, 'failure': failure}).encode())
            raise RuntimeError(f'Round {index}: {failure}')
    logging.info('The %d rounds of %s are trained', rounds, run)


if __name__ == '__main__':
    init_logging()
    cfn.cli(train_rounds)
