import logging
import os
from collections.abc import Callable
from pathlib import Path

import pytest
from positronic_model_server import gpu

H100 = 'NVIDIA H100 80GB HBM3'
L40S = 'NVIDIA L40S'
FOUR_CARDS = (
    'echo "0, GPU-aaaa0000, NVIDIA H100 80GB HBM3"\n'
    'echo "1, GPU-bbbb1111, NVIDIA L40S"\n'
    'echo "2, GPU-cccc2222, NVIDIA H100 80GB HBM3"\n'
    'echo "3, GPU-dddd3333, NVIDIA L40S"'
)


@pytest.fixture
def nvidia_smi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    """Put an ``nvidia-smi`` that runs the given shell body first on ``PATH``."""

    def install(body: str) -> None:
        script = tmp_path / 'nvidia-smi'
        script.write_text(f'#!/bin/sh\n{body}\n')
        script.chmod(0o755)
        monkeypatch.setenv('PATH', f'{tmp_path}{os.pathsep}{os.environ["PATH"]}')

    return install


def test_each_card_that_nvidia_smi_lists_is_one_entry(
    nvidia_smi: Callable[[str], None], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv(gpu.CUDA_VISIBLE_DEVICES, raising=False)
    nvidia_smi(FOUR_CARDS)
    assert gpu.visible_gpus() == [H100, L40S, H100, L40S]


def test_a_host_without_nvidia_smi_gives_no_list_and_no_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv('PATH', str(tmp_path))
    assert gpu.visible_gpus() is None
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


@pytest.mark.parametrize(
    'body', ['echo "No devices were found"\nexit 6', 'exec /bin/sleep 5', 'echo "NVIDIA H100 80GB HBM3"']
)
def test_a_failed_stuck_or_unreadable_nvidia_smi_gives_no_list_and_an_error(
    nvidia_smi: Callable[[str], None], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, body: str
):
    nvidia_smi(body)
    monkeypatch.setattr(gpu, 'NVIDIA_SMI_TIMEOUT_SEC', 0.2)
    assert gpu.visible_gpus() is None
    assert [record.levelno for record in caplog.records] == [logging.ERROR]


@pytest.mark.parametrize(
    ('devices', 'names'),
    [
        ('1,3', [L40S, L40S]),
        (' 2 ', [H100]),
        ('GPU-bbbb', [L40S]),
        ('GPU-dddd3333,0', [L40S, H100]),
        ('', []),
        ('-1', []),
        ('0,2,-1,1', [H100, H100]),
        ('0,7,1', [H100]),
    ],
)
def test_cuda_visible_devices_exposes_the_cards_up_to_its_first_entry_that_names_none(
    nvidia_smi: Callable[[str], None], monkeypatch: pytest.MonkeyPatch, devices: str, names: list[str]
):
    nvidia_smi(FOUR_CARDS)
    monkeypatch.setenv(gpu.CUDA_VISIBLE_DEVICES, devices)
    assert gpu.visible_gpus() == names


PRO_6000 = 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
MIG_CARDS = (
    'if [ "$1" = "-L" ]; then\n'
    f'echo "GPU 0: {PRO_6000} (UUID: GPU-aaaa0000)"\n'
    'echo "  MIG 1g.24gb     Device  0: (UUID: MIG-1111aaaa)"\n'
    'echo "  MIG 1g.24gb     Device  1: (UUID: MIG-2222bbbb)"\n'
    f'echo "GPU 1: {L40S} (UUID: GPU-bbbb1111)"\n'
    'else\n'
    f'echo "0, GPU-aaaa0000, {PRO_6000}"\n'
    f'echo "1, GPU-bbbb1111, {L40S}"\n'
    'fi'
)


@pytest.mark.parametrize(
    ('devices', 'names'),
    [
        ('MIG-2222bbbb', [PRO_6000]),
        ('MIG-1111', [PRO_6000]),
        ('MIG-GPU-aaaa0000/1/0', [PRO_6000]),
        ('MIG-GPU-bbbb1111/0/0', [L40S]),
        ('MIG-1111aaaa,1', [PRO_6000, L40S]),
        ('MIG-1111aaaa,MIG-2222bbbb', [PRO_6000, PRO_6000]),
        ('MIG-9999cccc', []),
    ],
)
def test_a_mig_entry_in_cuda_visible_devices_names_the_card_that_holds_the_slice(
    nvidia_smi: Callable[[str], None], monkeypatch: pytest.MonkeyPatch, devices: str, names: list[str]
):
    nvidia_smi(MIG_CARDS)
    monkeypatch.setenv(gpu.CUDA_VISIBLE_DEVICES, devices)
    assert gpu.visible_gpus() == names


def test_a_mig_entry_with_no_slice_listing_gives_no_list_and_an_error(
    nvidia_smi: Callable[[str], None], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    nvidia_smi(f'if [ "$1" = "-L" ]; then exit 9; fi\necho "0, GPU-aaaa0000, {PRO_6000}"')
    monkeypatch.setenv(gpu.CUDA_VISIBLE_DEVICES, 'MIG-1111aaaa')
    assert gpu.visible_gpus() is None
    assert [record.levelno for record in caplog.records] == [logging.ERROR]
