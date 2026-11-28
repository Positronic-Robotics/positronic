import pytest
from positronic_model_server import gpu


def test_each_card_that_nvidia_smi_lists_is_one_entry(nvidia_smi):
    nvidia_smi('echo "NVIDIA H100 80GB HBM3"\necho "NVIDIA H100 80GB HBM3"')
    assert gpu.visible_gpus() == ['NVIDIA H100 80GB HBM3', 'NVIDIA H100 80GB HBM3']


def test_a_host_without_nvidia_smi_gives_no_list(tmp_path, monkeypatch):
    monkeypatch.setenv('PATH', str(tmp_path))
    assert gpu.visible_gpus() is None


@pytest.mark.parametrize('body', ['echo "No devices were found"\nexit 6', 'exec /bin/sleep 5'])
def test_a_failed_or_stuck_nvidia_smi_gives_no_list(nvidia_smi, monkeypatch, body):
    nvidia_smi(body)
    monkeypatch.setattr(gpu, 'NVIDIA_SMI_TIMEOUT_SEC', 0.2)
    assert gpu.visible_gpus() is None
