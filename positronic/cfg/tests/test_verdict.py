"""The verdict config over one episode whose edit log holds an operator outcome, a provisional verdict and a final
label."""

import json
import sys
from pathlib import Path

import configuronic as cfn
import pos3
import pytest
from eval_vocabulary.outcome import OUTCOME, SUCCESSFUL_ITEMS
from eval_vocabulary.verdict import FINAL_LABEL, PROVISIONAL_VERDICT

from positronic.cfg import verdict as verdict_cfg
from positronic.dataset.episode import META_UID
from positronic.dataset.local_dataset import LocalDatasetWriter, load_dataset

FINAL = {'outcome': 'Ran out of time', 'items': 2, 'source': 'labeler', 'v': 1, 'decided_at': '2026-01-02T03:04:05Z'}
FINAL_LINE = {'outcome': 'Ran out of time', 'items': 2, 'decided_at': '2026-01-02T03:04:05Z'}
PROVISIONAL_LINE = {'outcome': 'Fail', 'items': 1, 'decided_at': None}


def _write_episode(root: Path, *edits: dict) -> str:
    with LocalDatasetWriter(root) as writer, writer.new_episode() as episode:
        episode.set_static('task', 'pick')
    uid = load_dataset(root)[0].meta[META_UID]
    for edit in edits:
        load_dataset(root).set_static(uid, edit)
    return uid


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / 'rollouts'
    _write_episode(
        root,
        {OUTCOME: 'Success', SUCCESSFUL_ITEMS: 3},
        {PROVISIONAL_VERDICT: {'outcome': 'Fail', 'items': 1}},
        {FINAL_LABEL: FINAL},
    )
    return root


def _verdict_fields(episode) -> dict:
    return {field: episode[verdict_cfg.verdict_key(field)] for field in FINAL_LINE}


def test_the_dataset_adds_the_verdict_that_counts_to_each_episode(root):
    with pos3.mirror():
        episodes = list(verdict_cfg.dataset.override(**{'base.path': str(root)}).instantiate())
    assert [_verdict_fields(episode) for episode in episodes] == [FINAL_LINE]
    assert episodes[0]['task'] == 'pick'


def test_the_dataset_reads_a_log_with_no_final_label(tmp_path):
    root = tmp_path / 'rollouts'
    _write_episode(
        root, {OUTCOME: 'Success', SUCCESSFUL_ITEMS: 3}, {PROVISIONAL_VERDICT: {'outcome': 'Fail', 'items': 1}}
    )
    with pos3.mirror():
        episode = verdict_cfg.dataset.override(**{'base.path': str(root)}).instantiate()[0]
    assert _verdict_fields(episode) == PROVISIONAL_LINE


def test_list_verdicts_prints_the_uid_and_the_verdict_of_each_episode(root, monkeypatch, capsys):
    uid = load_dataset(root)[0].meta[META_UID]
    monkeypatch.setattr(sys, 'argv', ['verdict', f'--dataset.base.path={root}'])
    with pos3.mirror():
        cfn.cli(verdict_cfg.list_verdicts)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines == [{'uid': uid, **FINAL_LINE}]
