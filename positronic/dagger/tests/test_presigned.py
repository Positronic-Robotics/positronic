import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit

import boto3
import httpx
import pytest
from botocore.config import Config

from positronic.dagger import presigned
from positronic.dagger.rounds import CHECKPOINT, RECORDS, TRAINING_DATA, round_folders
from positronic.dagger.tests import object_store, stub_model

_BUCKET = 'dagger'
_RUN = 'run-1'
_PARTS = 16
_EXPIRES_S = 600
_STUB = (sys.executable, '-m', 'positronic.dagger.tests.stub_model')
_COMMANDS = (
    (*_STUB, 'convert', '--training_data={training_data}', '--output_dir={converted}'),
    (*_STUB, 'train', '--input_path={converted}', '--output_dir={checkpoint}'),
)


@pytest.fixture
def store():
    with object_store.serve() as served:
        yield served


@pytest.fixture
def s3(store):
    endpoint, _ = store
    return boto3.client(
        's3',
        endpoint_url=endpoint,
        region_name='uk-south1',
        aws_access_key_id='test',
        aws_secret_access_key='test',
        config=Config(signature_version='s3v4'),
    )


def _key(url: str) -> str:
    return unquote(urlsplit(url).path).removeprefix(f'/{_BUCKET}/')


def _keys(urls: presigned.FolderUrls) -> list[str]:
    return [_key(urls.manifest), *map(_key, urls.parts)]


def _tree(folder: Path) -> dict[str, bytes]:
    return {str(path.relative_to(folder)): path.read_bytes() for path in folder.rglob('*') if path.is_file()}


def _folder(path: Path) -> Path:
    (path / 'sub').mkdir(parents=True)
    (path / 'small.txt').write_text('small')
    (path / 'sub' / 'large.bin').write_bytes(bytes(range(256)) * 20)
    return path


def test_a_folder_moves_through_the_urls_in_parts_and_comes_back_the_same(tmp_path, monkeypatch, s3, store):
    monkeypatch.setattr(presigned, 'PART_BYTES', 4096)
    folder = _folder(tmp_path / 'sent')
    [rig] = presigned.sign_rig(s3, _BUCKET, _RUN, 1, _PARTS, _EXPIRES_S)
    job = presigned.sign_job(s3, _BUCKET, _RUN, 0, _PARTS, _EXPIRES_S)

    presigned.put_folder(folder, rig.dataset)
    presigned.get_folder(job.dataset, tmp_path / 'got')

    _, objects = store
    parts = [name for name in objects if name.startswith(f'{_BUCKET}/runs/{_RUN}/round-0/dataset/part-')]
    assert len(parts) > 1
    assert _tree(tmp_path / 'got') == _tree(folder)


def test_a_folder_larger_than_its_urls_take_is_refused_before_any_put(tmp_path, monkeypatch, s3, store):
    monkeypatch.setattr(presigned, 'PART_BYTES', 1024)
    [rig] = presigned.sign_rig(s3, _BUCKET, _RUN, 1, 2, _EXPIRES_S)

    with pytest.raises(ValueError, match='its URLs take at most 2048'):
        presigned.put_folder(_folder(tmp_path / 'sent'), rig.dataset)
    _, objects = store
    assert objects == {}


def test_a_part_that_the_manifest_does_not_match_is_refused(tmp_path, s3, store):
    [rig] = presigned.sign_rig(s3, _BUCKET, _RUN, 1, _PARTS, _EXPIRES_S)
    job = presigned.sign_job(s3, _BUCKET, _RUN, 0, _PARTS, _EXPIRES_S)
    presigned.put_folder(_folder(tmp_path / 'sent'), rig.dataset)
    _, objects = store
    part = f'{_BUCKET}/{_key(rig.dataset.parts[0])}'
    objects[part] = objects[part][:-1] + b'x'

    with pytest.raises(ValueError, match='not as the manifest says'):
        presigned.get_folder(job.dataset, tmp_path / 'got')
    assert not (tmp_path / 'got').exists()


def test_the_urls_of_the_job_of_a_round_reach_only_the_objects_that_the_round_driver_puts_and_gets_in_that_round(s3):
    rig = presigned.sign_rig(s3, _BUCKET, _RUN, 3, _PARTS, _EXPIRES_S)
    job = presigned.sign_job(s3, _BUCKET, _RUN, 1, _PARTS, _EXPIRES_S)

    for index, urls in enumerate(rig):
        folders = (urls.episodes, urls.dataset, urls.checkpoint)
        keys = [key for folder in folders for key in _keys(folder)] + [_key(urls.commands), _key(urls.failure)]
        assert all(key.startswith(f'runs/{_RUN}/round-{index}/') for key in keys)
    assert _keys(job.dataset) == _keys(rig[1].dataset)
    assert _key(job.commands) == _key(rig[1].commands)
    assert _keys(job.checkpoint) == _keys(rig[1].checkpoint)


def _rig_folders(tmp_path: Path, listed: list[dict]) -> dict[str, Path]:
    folders = round_folders(tmp_path / 'rig', 0)
    (folders[RECORDS] / 'record').mkdir(parents=True)
    stub_model.training_data(folders[TRAINING_DATA], listed)
    return folders


def _gpu_job(store, job_file: Path, work_dir: Path) -> threading.Thread:
    """The GPU job of round 0 on a thread, which starts when the dataset of the round is in the bucket."""
    _, objects = store
    manifest = f'{_BUCKET}/{presigned.round_prefix(_RUN, 0)}{presigned.DATASET}{presigned.MANIFEST}'

    def gpu_job():
        while manifest not in objects:
            time.sleep(0.01)
        presigned.job.override(urls=str(job_file), work_dir=str(work_dir)).instantiate()

    thread = threading.Thread(target=gpu_job)
    thread.start()
    return thread


@pytest.mark.timeout(60.0)
def test_the_train_step_runs_the_convert_and_the_train_commands_on_the_gpu_job_and_gets_its_checkpoint(
    tmp_path, s3, store
):
    listed = [{'round': 0, 'record_uid': 'a'}, {'round': 0, 'record_uid': 'b'}]
    rig_file, job_file = tmp_path / 'rig.json', tmp_path / 'job.json'
    presigned.write_rig_urls(rig_file, presigned.sign_rig(s3, _BUCKET, _RUN, 1, _PARTS, _EXPIRES_S))
    job_file.write_text(presigned.job_urls_json(presigned.sign_job(s3, _BUCKET, _RUN, 0, _PARTS, _EXPIRES_S)))
    folders = _rig_folders(tmp_path, listed)
    gpu_job = _gpu_job(store, job_file, tmp_path / 'gpu')

    presigned.PresignedTrainer(str(rig_file), poll_s=0.01).train(0, _COMMANDS, folders)
    gpu_job.join()

    checkpoint = json.loads((folders[CHECKPOINT] / stub_model.CHECKPOINT).read_text())
    assert checkpoint['id'] == stub_model.checkpoint_id(listed)
    _, objects = store
    assert f'{_BUCKET}/{presigned.round_prefix(_RUN, 0)}{presigned.EPISODES}{presigned.MANIFEST}' in objects


def test_the_url_file_of_the_round_driver_is_for_its_owner_only(tmp_path, s3):
    rig_file = tmp_path / 'rig.json'
    rig_file.touch(mode=0o644)

    presigned.write_rig_urls(rig_file, presigned.sign_rig(s3, _BUCKET, _RUN, 1, _PARTS, _EXPIRES_S))

    assert rig_file.stat().st_mode & 0o777 == 0o600


def _when_the_dataset_is_in(store, action) -> threading.Thread:
    """``action`` on a thread, when the dataset of round 0 is in the bucket."""
    _, objects = store
    manifest = f'{_BUCKET}/{presigned.round_prefix(_RUN, 0)}{presigned.DATASET}{presigned.MANIFEST}'

    def wait_then_act():
        while manifest not in objects:
            time.sleep(0.01)
        action()

    thread = threading.Thread(target=wait_then_act)
    thread.start()
    return thread


@pytest.mark.timeout(60.0)
def test_a_failure_from_the_key_host_stops_the_train_step_with_its_text(tmp_path, s3, store):
    rig_file = tmp_path / 'rig.json'
    presigned.write_rig_urls(rig_file, presigned.sign_rig(s3, _BUCKET, _RUN, 1, _PARTS, _EXPIRES_S))
    key = f'{presigned.round_prefix(_RUN, 0)}{presigned.CHECKPOINTS}{presigned.FAILURE}'
    key_host = _when_the_dataset_is_in(store, lambda: s3.put_object(Bucket=_BUCKET, Key=key, Body=b'no B300 is free'))

    with pytest.raises(RuntimeError, match='No GPU job trained round 0: no B300 is free'):
        presigned.PresignedTrainer(str(rig_file), poll_s=0.01).train(0, _COMMANDS, _rig_folders(tmp_path, []))
    key_host.join()


def test_urls_whose_round_has_a_checkpoint_are_refused_before_any_put(tmp_path, s3, store):
    rig_file = tmp_path / 'rig.json'
    presigned.write_rig_urls(rig_file, presigned.sign_rig(s3, _BUCKET, _RUN, 1, _PARTS, _EXPIRES_S))
    key = f'{presigned.round_prefix(_RUN, 0)}{presigned.CHECKPOINTS}{presigned.MANIFEST}'
    s3.put_object(Bucket=_BUCKET, Key=key, Body=b'{}')

    with pytest.raises(ValueError, match='Start the key host with a new run name'):
        presigned.PresignedTrainer(str(rig_file), poll_s=0.01).train(0, _COMMANDS, _rig_folders(tmp_path, []))
    _, objects = store
    assert list(objects) == [f'{_BUCKET}/{key}']


def test_a_bucket_out_of_reach_at_the_check_for_a_checkpoint_stops_the_train_step_before_any_put(
    tmp_path, monkeypatch, s3, store
):
    rig_file = tmp_path / 'rig.json'
    presigned.write_rig_urls(rig_file, presigned.sign_rig(s3, _BUCKET, _RUN, 1, _PARTS, _EXPIRES_S))

    def out_of_reach(url):
        raise httpx.ConnectError('the network is down')

    monkeypatch.setattr(presigned, 'exists', out_of_reach)

    with pytest.raises(httpx.ConnectError):
        presigned.PresignedTrainer(str(rig_file), poll_s=0.01).train(0, _COMMANDS, _rig_folders(tmp_path, []))
    _, objects = store
    assert objects == {}


@pytest.mark.timeout(60.0)
def test_the_wait_for_the_checkpoint_goes_on_when_the_bucket_is_out_of_reach_for_a_time(
    tmp_path, monkeypatch, s3, store
):
    listed = [{'round': 0, 'record_uid': 'a'}]
    rig_file, job_file = tmp_path / 'rig.json', tmp_path / 'job.json'
    [rig] = presigned.sign_rig(s3, _BUCKET, _RUN, 1, _PARTS, _EXPIRES_S)
    presigned.write_rig_urls(rig_file, [rig])
    job_file.write_text(presigned.job_urls_json(presigned.sign_job(s3, _BUCKET, _RUN, 0, _PARTS, _EXPIRES_S)))
    _, objects = store
    dataset = f'{_BUCKET}/{presigned.round_prefix(_RUN, 0)}{presigned.DATASET}{presigned.MANIFEST}'
    exists, outages = presigned.exists, [httpx.ConnectError('the network is down')]

    def out_of_reach_once(url):
        if url == rig.failure and dataset in objects and outages:
            raise outages.pop()
        return exists(url)

    monkeypatch.setattr(presigned, 'exists', out_of_reach_once)
    folders = _rig_folders(tmp_path, listed)
    work = str(tmp_path / 'gpu')
    gpu_job = _when_the_dataset_is_in(
        store, lambda: presigned.job.override(urls=str(job_file), work_dir=work).instantiate()
    )

    presigned.PresignedTrainer(str(rig_file), poll_s=0.01).train(0, _COMMANDS, folders)
    gpu_job.join()

    assert outages == []
    checkpoint = json.loads((folders[CHECKPOINT] / stub_model.CHECKPOINT).read_text())
    assert checkpoint['id'] == stub_model.checkpoint_id(listed)


def test_an_error_of_the_bucket_leaves_out_the_signature_of_the_url(s3):
    [rig] = presigned.sign_rig(s3, _BUCKET, _RUN, 1, _PARTS, _EXPIRES_S)

    with pytest.raises(RuntimeError, match='gave 404') as error:
        presigned.get_bytes(rig.failure)
    assert 'Signature' not in str(error.value)
    assert _key(rig.failure) in str(error.value)


def test_a_round_that_the_urls_do_not_cover_is_refused(tmp_path, s3):
    rig_file = tmp_path / 'rig.json'
    presigned.write_rig_urls(rig_file, presigned.sign_rig(s3, _BUCKET, _RUN, 1, _PARTS, _EXPIRES_S))

    with pytest.raises(ValueError, match='for 1 rounds, so not for round 1'):
        presigned.PresignedTrainer(str(rig_file)).train(1, _COMMANDS, _rig_folders(tmp_path, []))
