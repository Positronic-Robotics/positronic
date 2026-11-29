import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from positronic.dagger import nebius, presigned
from positronic.dagger.rounds import round_folders
from positronic.dagger.tests import object_store, stub_model

_BUCKET = 'dagger'
_RUN = 'run-1'
_STUB = (sys.executable, '-m', 'positronic.dagger.tests.stub_model')
_TRAIN = (*_STUB, 'train', '--input_path={converted}', '--output_dir={checkpoint}')

# A stub of the nebius CLI. `ai job create` runs the job of its arguments at once, in a folder of its own, and writes
# `<id>.json` with the state of the job and its arguments. Each command appends its arguments to `calls.jsonl`.
_NEBIUS = """#!{python}
import json, subprocess, sys
from pathlib import Path
state = Path({state!r})
arguments = sys.argv[1:]
with open(state / 'calls.jsonl', 'a') as file:
    file.write(json.dumps(arguments) + chr(10))
command = arguments[:3]
if command == ['ai', 'job', 'create']:
    job_id = f'aijob-{{len(list(state.glob("urls-*.json")))}}'
    option = lambda name: arguments[arguments.index(name) + 1]
    local, _, container = option('--inject-file').partition(':')
    urls = state / f'urls-{{job_id}}.json'
    urls.write_text(Path(local).read_text())
    run = subprocess.run(
        [{python!r}, *option('--args').replace(container, str(urls)).split(), f'--work_dir={{state / job_id}}']
    )
    ended = 'COMPLETED' if run.returncode == 0 else 'FAILED'
    (state / f'{{job_id}}.json').write_text(json.dumps({{'state': ended, 'arguments': arguments}}))
    print(json.dumps({{'metadata': {{'id': job_id}}}}))
elif command == ['ai', 'job', 'get']:
    print(json.dumps({{'status': {{'state': json.loads((state / f'{{arguments[3]}}.json').read_text())['state']}}}}))
elif command == ['ai', 'job', 'logs']:
    print(f'the log of {{arguments[3]}}')
elif command == ['ai', 'job', 'delete']:
    (state / f'{{arguments[4]}}.json').rename(state / f'{{arguments[4]}}.deleted')
"""


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    """A stub of S3 and of the nebius CLI. The value is the objects of S3 and the folder of the state of the CLI."""
    state = tmp_path / 'nebius'
    state.mkdir()
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    (bin_dir / 'nebius').write_text(_NEBIUS.format(python=sys.executable, state=str(state)))
    (bin_dir / 'nebius').chmod(0o755)
    monkeypatch.setenv('PATH', f'{bin_dir}{os.pathsep}{os.environ["PATH"]}')
    with object_store.serve() as (endpoint, objects):
        monkeypatch.setenv('AWS_ENDPOINT_URL', endpoint)
        monkeypatch.setenv('AWS_DEFAULT_REGION', 'uk-south1')
        monkeypatch.setenv('AWS_ACCESS_KEY_ID', 'test')
        monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'test')
        monkeypatch.setenv('AWS_CONFIG_FILE', os.devnull)
        monkeypatch.setenv('AWS_SHARED_CREDENTIALS_FILE', os.devnull)
        monkeypatch.delenv('AWS_PROFILE', raising=False)
        yield objects, state


class _KeyHost(threading.Thread):
    """``train_rounds`` on a thread, as on the host of the key. ``error`` is the error that it raised."""

    def __init__(self, rig_urls: Path, rounds: int, attempts: int = 2):
        super().__init__()
        self.error: BaseException | None = None
        self._config = nebius.train_rounds.override(
            run=_RUN,
            rounds=rounds,
            rig_urls=str(rig_urls),
            bucket=_BUCKET,
            attempts=attempts,
            poll_s=0.01,
            job=nebius.GpuJob(image='image'),
        )

    def run(self):
        try:
            self._config.instantiate()
        except BaseException as error:
            self.error = error


def _wait_for(path: Path) -> None:
    while not path.exists():
        time.sleep(0.01)


def _rig_folders(tmp_path: Path, index: int, listed: list[dict]) -> dict[str, Path]:
    folders = round_folders(tmp_path / 'rig', index)
    (folders['records'] / 'record').mkdir(parents=True)
    folders['converted'].mkdir(parents=True)
    (folders['converted'] / stub_model.EPISODES).write_text(json.dumps(listed))
    return folders


def _jobs(state: Path, suffix: str) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted(state.glob(f'aijob-*.{suffix}'))]


@pytest.mark.timeout(120.0)
def test_each_round_trains_in_a_job_that_is_deleted_when_it_ends_and_the_round_driver_gets_its_checkpoint(
    tmp_path, cloud
):
    _, state = cloud
    rig_urls = tmp_path / 'key' / 'rig.json'
    rig_urls.parent.mkdir()
    key_host = _KeyHost(rig_urls, rounds=2)
    key_host.start()
    _wait_for(rig_urls)
    trainer = presigned.PresignedTrainer(str(rig_urls), poll_s=0.01)

    listed = [[{'round': 0, 'record_uid': 'a'}], [{'round': 0, 'record_uid': 'a'}, {'round': 1, 'record_uid': 'b'}]]
    checkpoints = []
    for index, episodes in enumerate(listed):
        folders = _rig_folders(tmp_path, index, episodes)
        trainer.train(index, _TRAIN, folders)
        checkpoints.append(json.loads((folders['checkpoint'] / stub_model.CHECKPOINT).read_text())['id'])
    key_host.join()

    assert key_host.error is None
    assert checkpoints == [stub_model.checkpoint_id(episodes) for episodes in listed]
    assert _jobs(state, 'json') == []
    assert [job['state'] for job in _jobs(state, 'deleted')] == ['COMPLETED', 'COMPLETED']
    assert (rig_urls.parent / f'{_RUN}-round-1-1.log').read_text().strip() == 'the log of aijob-1'


@pytest.mark.timeout(120.0)
def test_a_round_whose_jobs_put_no_checkpoint_gets_a_failure_that_stops_the_round_driver(tmp_path, cloud):
    _, state = cloud
    rig_urls = tmp_path / 'rig.json'
    key_host = _KeyHost(rig_urls, rounds=1, attempts=2)
    key_host.start()
    _wait_for(rig_urls)

    with pytest.raises(RuntimeError, match='No GPU job trained round 0: .*2 jobs ended with no checkpoint'):
        presigned.PresignedTrainer(str(rig_urls), poll_s=0.01).train(0, ('false',), _rig_folders(tmp_path, 0, []))
    key_host.join()

    assert isinstance(key_host.error, RuntimeError)
    assert [job['state'] for job in _jobs(state, 'deleted')] == ['FAILED', 'FAILED']
    assert _jobs(state, 'json') == []


def test_a_run_whose_name_the_bucket_has_is_refused_before_it_signs_any_url(tmp_path, cloud):
    objects, _ = cloud
    objects[f'{_BUCKET}/{presigned.round_prefix(_RUN, 0)}{presigned.EPISODES}{presigned.MANIFEST}'] = b'{}'
    key_host = _KeyHost(tmp_path / 'rig.json', rounds=1)

    key_host.run()

    assert isinstance(key_host.error, ValueError)
    assert 'Give the run a new name' in str(key_host.error)
    assert not (tmp_path / 'rig.json').exists()


def test_the_jobs_are_preemptible_on_the_platform_and_the_preset_of_the_config(tmp_path, cloud):
    _, state = cloud
    rig_urls = tmp_path / 'rig.json'
    key_host = _KeyHost(rig_urls, rounds=1, attempts=1)
    key_host.start()
    _wait_for(rig_urls)
    with pytest.raises(RuntimeError):
        presigned.PresignedTrainer(str(rig_urls), poll_s=0.01).train(0, ('false',), _rig_folders(tmp_path, 0, []))
    key_host.join()

    [job] = _jobs(state, 'deleted')
    arguments = job['arguments']
    options = [arguments[arguments.index(name) + 1] for name in ('--platform', '--preset')]
    assert options == ['gpu-b300-sxm', '1gpu-24vcpu-346gb']
    assert '--preemptible' in arguments
