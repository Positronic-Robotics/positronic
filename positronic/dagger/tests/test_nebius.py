import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import pytest

from positronic.dagger import nebius, presigned
from positronic.dagger.rounds import CHECKPOINT, RECORDS, TRAINING_DATA, round_folders
from positronic.dagger.tests import object_store, stub_model

_BUCKET = 'dagger'
_RUN = 'run-1'
_STUB = (sys.executable, '-m', 'positronic.dagger.tests.stub_model')
_COMMANDS = (
    (*_STUB, 'convert', '--training_data={training_data}', '--output_dir={converted}'),
    (*_STUB, 'train', '--input_path={converted}', '--output_dir={checkpoint}'),
)

# Stubs of the commands of the key host and of the VM, which keep their state in the folder `state`:
# - `nebius`: `compute instance create` writes `vm-<n>.json` with the arguments, and `delete` renames it to
#   `vm-<n>.deleted`. As in Nebius, a create fails when a VM of the project has the name. A VM is STOPPED and reconciles
#   at the first check, as a new Nebius VM is, and then it runs at the address `vm-<n>`.
# - `ssh` runs the command on this host, with the stubs of the VM and the files of the VM in `state/<address>`.
# - The file `state/fail-delete` makes each delete fail, and `state/no-ssh` makes each ssh fail to connect.
# - `docker run` runs the job at once, and `wait` and `logs` give its exit code and its output.
_NEBIUS = """
command = arguments[:3]
if arguments[:2] == ['config', 'get']:
    print('project-1')
elif command == ['vpc', 'subnet', 'list']:
    print('subnet-1')
elif command == ['registry', 'docker-credential', 'get']:
    print(json.dumps({'Username': 'iam', 'Secret': 'token', 'ServerURL': sys.stdin.read()}))
elif command == ['compute', 'instance', 'create']:
    vm = f'vm-{len(list(state.glob("vm-*.*")))}'
    name = arguments[arguments.index('--name') + 1]
    if any(json.loads(path.read_text())['name'] == name for path in state.glob('vm-*.json')):
        sys.exit('code = AlreadyExists')
    (state / f'{vm}.json').write_text(json.dumps({'name': name, 'arguments': arguments}))
    print(json.dumps({'id': 'computeoperation-1'}))
elif command == ['compute', 'instance', 'list']:
    items = []
    for path in state.glob('vm-*.json'):
        vm = json.loads(path.read_text())
        labels = dict(label.split('=') for label in vm['arguments'][vm['arguments'].index('--labels') + 1].split(','))
        items.append({'metadata': {'id': f'computeinstance-{path.stem}', 'name': vm['name'], 'labels': labels}})
    print(json.dumps({'items': items}))
elif command == ['compute', 'instance', 'get-by-name']:
    name = arguments[arguments.index('--name') + 1]
    [vm] = [path.stem for path in state.glob('vm-*.json') if json.loads(path.read_text())['name'] == name]
    seen = state / f'{vm}.seen'
    if not seen.exists():
        seen.touch()
        print(json.dumps({'status': {'state': 'STOPPED', 'reconciling': True}}))
    else:
        interface = {'public_ip_address': {'address': f'{vm}/32'}}
        print(json.dumps({'status': {'state': 'RUNNING', 'network_interfaces': [interface]}}))
elif command == ['compute', 'instance', 'delete']:
    if (state / 'fail-delete').exists():
        sys.exit('code = Internal')
    vm = arguments[arguments.index('--id') + 1].removeprefix('computeinstance-')
    (state / f'{vm}.json').rename(state / f'{vm}.deleted')
"""
_SSH = """
if (state / 'no-ssh').exists():
    sys.exit(255)
host, remote = arguments[-2:]
files = state / host.removeprefix('ubuntu@')
files.mkdir(exist_ok=True)
remote = remote.replace('/tmp/', f'{files}/')
sys.exit(subprocess.run(['bash', '-c', remote], env={**os.environ, 'VM_FILES': str(files)}).returncode)
"""
_SUDO = """
os.execvp(arguments[0], arguments)
"""
_DOCKER = """
files = Path(os.environ['VM_FILES'])
if arguments[0] == 'login':
    sys.stdin.read()
elif arguments[0] == 'run':
    source, _, target = arguments[arguments.index('-v') + 1].removesuffix(':ro').partition(':')
    job = [argument.replace(target, source) for argument in arguments[arguments.index('-w') + 3 :]]
    run = subprocess.run([sys.executable, *job[1:], f'--work_dir={files / "work"}'], capture_output=True, text=True)
    (files / 'exit').write_text(str(run.returncode))
    (files / 'logs').write_text(run.stdout + run.stderr)
elif arguments[0] == 'wait':
    print((files / 'exit').read_text())
elif arguments[0] == 'logs':
    print((files / 'logs').read_text())
"""
_CLOUD_INIT = ''


def _stub(bin_dir: Path, name: str, body: str, state: Path) -> None:
    head = f'#!{sys.executable}\nimport json, os, subprocess, sys\nfrom pathlib import Path\n'
    head += f'state = Path({str(state)!r})\narguments = sys.argv[1:]\n'
    (bin_dir / name).write_text(head + body)
    (bin_dir / name).chmod(0o755)


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    """A stub of S3, of the nebius CLI and of the VMs. The value is the objects of S3, the folder of the state of the
    stubs and the ssh key of the key host."""
    state = tmp_path / 'nebius'
    state.mkdir()
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    stubs = {'nebius': _NEBIUS, 'ssh': _SSH, 'sudo': _SUDO, 'docker': _DOCKER, 'cloud-init': _CLOUD_INIT}
    for name, body in stubs.items():
        _stub(bin_dir, name, body, state)
    key = tmp_path / 'id_ed25519'
    Path(f'{key}.pub').write_text('ssh-ed25519 AAAA key@host\n')
    monkeypatch.setenv('PATH', f'{bin_dir}{os.pathsep}{os.environ["PATH"]}')
    with object_store.serve() as (endpoint, objects):
        monkeypatch.setenv('AWS_ENDPOINT_URL', endpoint)
        monkeypatch.setenv('AWS_DEFAULT_REGION', 'uk-south1')
        monkeypatch.setenv('AWS_ACCESS_KEY_ID', 'test')
        monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'test')
        monkeypatch.setenv('AWS_CONFIG_FILE', os.devnull)
        monkeypatch.setenv('AWS_SHARED_CREDENTIALS_FILE', os.devnull)
        monkeypatch.delenv('AWS_PROFILE', raising=False)
        yield objects, state, str(key)


class _KeyHost(threading.Thread):
    """``train_rounds`` on a thread, as on the host of the key. ``error`` is the error that it raised."""

    def __init__(
        self, rig_urls: Path, ssh_key: str, rounds: int, attempts: int = 2, hours: int = 6, connect_s: float = 600.0
    ):
        super().__init__()
        self.error: BaseException | None = None
        self._config = nebius.train_rounds.override(
            run=_RUN,
            rounds=rounds,
            rig_urls=str(rig_urls),
            bucket=_BUCKET,
            attempts=attempts,
            poll_s=0.01,
            vm=nebius.GpuVm(
                image='cr.example/registry/dagger-act:1',
                labels={'lane': 'test'},
                hours=hours,
                ssh_key=ssh_key,
                connect_s=connect_s,
            ),
        )

    def run(self):
        try:
            self._config.instantiate()
        except BaseException as error:
            self.error = error


@pytest.fixture
def key_hosts(cloud):
    """Start a ``_KeyHost`` with the arguments of ``_KeyHost``. Each one ends before the stubs of ``cloud`` go, so that
    no thread runs the real nebius CLI."""
    started = []

    def start(*arguments, **options) -> _KeyHost:
        key_host = _KeyHost(*arguments, **options)
        key_host.start()
        started.append(key_host)
        return key_host

    yield start
    for key_host in started:
        key_host.join(timeout=60.0)
        assert not key_host.is_alive()


def _wait_for(path: Path) -> None:
    while not path.exists():
        time.sleep(0.01)


def _rig_folders(tmp_path: Path, index: int, listed: list[dict]) -> dict[str, Path]:
    folders = round_folders(tmp_path / 'rig', index)
    (folders[RECORDS] / 'record').mkdir(parents=True)
    stub_model.training_data(folders[TRAINING_DATA], listed)
    return folders


def _vms(state: Path, suffix: str) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted(state.glob(f'vm-*.{suffix}'))]


def _option(vm: dict, name: str) -> str:
    return vm['arguments'][vm['arguments'].index(name) + 1]


@pytest.mark.timeout(120.0)
def test_each_round_trains_on_a_vm_that_is_deleted_when_it_ends_and_the_round_driver_gets_its_checkpoint(
    tmp_path, cloud, key_hosts
):
    _, state, ssh_key = cloud
    rig_urls = tmp_path / 'key' / 'rig.json'
    rig_urls.parent.mkdir()
    key_host = key_hosts(rig_urls, ssh_key, rounds=2)
    _wait_for(rig_urls)
    trainer = presigned.PresignedTrainer(str(rig_urls), poll_s=0.01)

    listed = [[{'round': 0, 'record_uid': 'a'}], [{'round': 0, 'record_uid': 'a'}, {'round': 1, 'record_uid': 'b'}]]
    checkpoints = []
    for index, episodes in enumerate(listed):
        folders = _rig_folders(tmp_path, index, episodes)
        trainer.train(index, _COMMANDS, folders)
        checkpoints.append(json.loads((folders[CHECKPOINT] / stub_model.CHECKPOINT).read_text())['id'])
    key_host.join()

    assert key_host.error is None
    assert checkpoints == [stub_model.checkpoint_id(episodes) for episodes in listed]
    assert _vms(state, 'json') == []
    assert [vm['name'] for vm in _vms(state, 'deleted')] == [f'dagger-{_RUN}-round-0-1', f'dagger-{_RUN}-round-1-1']
    assert 'Put' in (rig_urls.parent / f'{_RUN}-round-1-1.log').read_text()


@pytest.mark.timeout(120.0)
def test_a_round_whose_vms_put_no_checkpoint_gets_a_failure_that_stops_the_round_driver(tmp_path, cloud, key_hosts):
    _, state, ssh_key = cloud
    rig_urls = tmp_path / 'rig.json'
    key_host = key_hosts(rig_urls, ssh_key, rounds=1, attempts=2)
    _wait_for(rig_urls)

    with pytest.raises(RuntimeError, match='No GPU job trained round 0: .*2 VMs ended with no checkpoint'):
        presigned.PresignedTrainer(str(rig_urls), poll_s=0.01).train(0, [('false',)], _rig_folders(tmp_path, 0, []))
    key_host.join()

    assert isinstance(key_host.error, RuntimeError)
    assert len(_vms(state, 'deleted')) == 2
    assert _vms(state, 'json') == []


def test_a_run_whose_name_the_bucket_has_is_refused_before_it_signs_any_url(tmp_path, cloud):
    objects, _, ssh_key = cloud
    objects[f'{_BUCKET}/{presigned.round_prefix(_RUN, 0)}{presigned.EPISODES}{presigned.MANIFEST}'] = b'{}'
    key_host = _KeyHost(tmp_path / 'rig.json', ssh_key, rounds=1)

    key_host.run()

    assert isinstance(key_host.error, ValueError)
    assert 'Give the run a new name' in str(key_host.error)
    assert not (tmp_path / 'rig.json').exists()


@pytest.mark.timeout(120.0)
def test_a_vm_is_a_preemptible_vm_of_the_config_with_the_labels_of_its_run_and_a_deadline(tmp_path, cloud, key_hosts):
    _, state, ssh_key = cloud
    rig_urls = tmp_path / 'rig.json'
    key_host = key_hosts(rig_urls, ssh_key, rounds=1, attempts=1)
    _wait_for(rig_urls)
    with pytest.raises(RuntimeError):
        presigned.PresignedTrainer(str(rig_urls), poll_s=0.01).train(0, [('false',)], _rig_folders(tmp_path, 0, []))
    key_host.join()

    [vm] = _vms(state, 'deleted')
    labels = dict(label.split('=') for label in _option(vm, '--labels').split(','))
    platform = (_option(vm, '--resources-platform'), _option(vm, '--resources-preset'))
    assert platform == ('gpu-b300-sxm', '1gpu-24vcpu-346gb')
    assert '--follows-spot-price' in vm['arguments']
    run_labels = {key: labels[key] for key in ('lane', 'run', 'kind', 'max_restarts')}
    assert run_labels == {'lane': 'test', 'run': _RUN, 'kind': 'train', 'max_restarts': '0'}
    assert labels['deadline'] > time.strftime('%Y%m%dt%H%Mz', time.gmtime())
    assert re.fullmatch('[0-9a-f]{32}', labels['token'])


@pytest.mark.timeout(120.0)
def test_a_vm_of_the_same_name_from_another_key_host_is_not_deleted(tmp_path, cloud, key_hosts):
    _, state, ssh_key = cloud
    other = {'name': f'dagger-{_RUN}-round-0-1', 'arguments': ['--labels', 'run=run-1,token=other']}
    (state / 'vm-0.json').write_text(json.dumps(other))
    rig_urls = tmp_path / 'rig.json'
    key_host = key_hosts(rig_urls, ssh_key, rounds=1, attempts=1)
    _wait_for(rig_urls)

    with pytest.raises(RuntimeError, match='No GPU job trained round 0'):
        presigned.PresignedTrainer(str(rig_urls), poll_s=0.01).train(0, _COMMANDS, _rig_folders(tmp_path, 0, []))
    key_host.join()

    assert _vms(state, 'json') == [other]
    assert _vms(state, 'deleted') == []


@pytest.mark.timeout(120.0)
def test_a_vm_past_its_deadline_is_deleted_and_its_round_gets_a_failure(tmp_path, cloud, key_hosts):
    _, state, ssh_key = cloud
    rig_urls = tmp_path / 'rig.json'
    key_host = key_hosts(rig_urls, ssh_key, rounds=1, attempts=1, hours=0)
    _wait_for(rig_urls)

    with pytest.raises(RuntimeError, match='No GPU job trained round 0'):
        presigned.PresignedTrainer(str(rig_urls), poll_s=0.01).train(0, _COMMANDS, _rig_folders(tmp_path, 0, []))
    key_host.join()

    assert len(_vms(state, 'deleted')) == 1
    assert _vms(state, 'json') == []


@pytest.mark.timeout(120.0)
def test_a_vm_that_the_host_cannot_delete_stops_the_key_host_with_no_next_attempt(tmp_path, cloud, key_hosts):
    _, state, ssh_key = cloud
    (state / 'fail-delete').touch()
    rig_urls = tmp_path / 'rig.json'
    key_host = key_hosts(rig_urls, ssh_key, rounds=2, attempts=2)
    _wait_for(rig_urls)
    trainer = presigned.PresignedTrainer(str(rig_urls), poll_s=0.01)

    trainer.train(0, _COMMANDS, _rig_folders(tmp_path, 0, []))
    key_host.join()

    assert isinstance(key_host.error, nebius.VmNotDeleted)
    assert len(_vms(state, 'json')) == 1
    with pytest.raises(RuntimeError, match='No GPU job trained round 1: .*The key host stopped: .*Delete it by hand'):
        trainer.train(1, _COMMANDS, _rig_folders(tmp_path, 1, []))


@pytest.mark.timeout(120.0)
def test_a_vm_that_ssh_cannot_reach_is_deleted_after_the_connect_time(tmp_path, cloud, key_hosts):
    _, state, ssh_key = cloud
    (state / 'no-ssh').touch()
    rig_urls = tmp_path / 'rig.json'
    key_host = key_hosts(rig_urls, ssh_key, rounds=1, attempts=1, connect_s=0.2)
    _wait_for(rig_urls)

    with pytest.raises(RuntimeError, match='No GPU job trained round 0'):
        presigned.PresignedTrainer(str(rig_urls), poll_s=0.01).train(0, _COMMANDS, _rig_folders(tmp_path, 0, []))
    key_host.join()

    assert len(_vms(state, 'deleted')) == 1
    assert _vms(state, 'json') == []
