import logging

import pytest
from positronic_model_server import gpu


def test_each_card_that_nvidia_smi_lists_is_one_entry(nvidia_smi, monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    nvidia_smi('echo "NVIDIA H100 80GB HBM3"\necho "NVIDIA H100 80GB HBM3"')
    assert gpu.visible_gpus() == ['NVIDIA H100 80GB HBM3', 'NVIDIA H100 80GB HBM3']


def test_a_host_without_nvidia_smi_gives_no_list_and_no_error(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv('PATH', str(tmp_path))
    assert gpu.visible_gpus() is None
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


@pytest.mark.parametrize('body', ['echo "No devices were found"\nexit 6', 'exec /bin/sleep 5'])
def test_a_failed_or_stuck_nvidia_smi_gives_no_list_and_an_error(nvidia_smi, monkeypatch, caplog, body):
    nvidia_smi(body)
    monkeypatch.setattr(gpu, 'NVIDIA_SMI_TIMEOUT_SEC', 0.2)
    assert gpu.visible_gpus() is None
    assert [record.levelno for record in caplog.records] == [logging.ERROR]


def test_cuda_visible_devices_limits_the_query_to_the_cards_it_names(nvidia_smi, monkeypatch):
    nvidia_smi('[ "$3" = "--id=1,3" ] && echo "NVIDIA H100 80GB HBM3" || echo "wrong arguments: $*"')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1,3')
    assert gpu.visible_gpus() == ['NVIDIA H100 80GB HBM3']


def test_without_cuda_visible_devices_the_query_lists_every_card(nvidia_smi, monkeypatch):
    nvidia_smi('[ "$#" = 2 ] && echo "NVIDIA H100 80GB HBM3" || echo "wrong arguments: $*"')
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    assert gpu.visible_gpus() == ['NVIDIA H100 80GB HBM3']


def test_an_empty_cuda_visible_devices_hides_every_card(nvidia_smi, monkeypatch):
    nvidia_smi('echo "NVIDIA H100 80GB HBM3"')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    assert gpu.visible_gpus() == []
