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

FINAL_LINE = {
    'outcome': 'Ran out of time',
    'items': 2,
    'source': 'labeler',
    'record': 'final_label',
    'provisional': False,
    'version': 1,
    'decided_at': '2026-01-02T03:04:05Z',
}
PROVISIONAL_LINE = {
    'outcome': 'Fail',
    'items': 1,
    'source': 'ai',
    'record': 'provisional',
    'provisional': True,
    'version': None,
    'decided_at': None,
}
OPERATOR_LINE = {
    'outcome': 'Success',
    'items': 3,
    'source': 'operator',
    'record': 'operator',
    'provisional': False,
    'version': None,
    'decided_at': None,
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / 'rollouts'
    with LocalDatasetWriter(root) as writer, writer.new_episode() as episode:
        episode.set_static('task', 'pick')
    uid = load_dataset(root)[0].meta[META_UID]
    load_dataset(root).set_static(uid, {OUTCOME: 'Success', SUCCESSFUL_ITEMS: 3}).set_static(
        uid, {PROVISIONAL_VERDICT: {'outcome': 'Fail', 'items': 1}}
    ).set_static(uid, {FINAL_LABEL: FINAL})
    return root


def _verdict_fields(episode) -> dict:
    return {field: episode[verdict_cfg.verdict_key(field)] for field in FINAL_LINE}


@pytest.mark.parametrize(
    ('variant', 'expected'),
    [
        (verdict_cfg.verdict, FINAL_LINE),
        (verdict_cfg.human_only, FINAL_LINE),
        (verdict_cfg.operator_only, OPERATOR_LINE),
        (verdict_cfg.verdict.override(order=['provisional', 'operator']), PROVISIONAL_LINE),
    ],
)
def test_the_dataset_adds_the_verdict_of_the_order_to_each_episode(root, variant, expected):
    with pos3.mirror():
        episodes = list(verdict_cfg.dataset.override(**{'base.path': str(root), 'verdict': variant}).instantiate())
    assert [_verdict_fields(episode) for episode in episodes] == [expected]
    assert episodes[0]['task'] == 'pick'


def test_human_only_skips_a_provisional_verdict(tmp_path):
    root = tmp_path / 'rollouts'
    with LocalDatasetWriter(root) as writer, writer.new_episode() as episode:
        episode.set_static(OUTCOME, 'Success')
        episode.set_static(SUCCESSFUL_ITEMS, 3)
        episode.set_static(PROVISIONAL_VERDICT, {'outcome': 'Fail', 'items': 1})
    with pos3.mirror():
        human = verdict_cfg.dataset.override(**{'base.path': str(root), 'verdict': verdict_cfg.human_only})
        default = verdict_cfg.dataset.override(**{'base.path': str(root)})
        assert _verdict_fields(human.instantiate()[0]) == OPERATOR_LINE
        assert _verdict_fields(default.instantiate()[0]) == PROVISIONAL_LINE


def test_an_unknown_record_name_fails_when_the_config_is_built():
    with pytest.raises(ValueError):
        verdict_cfg.verdict.override(order=['final_label', 'reviewer']).instantiate()


def _run_cli(monkeypatch, capsys, *flags: str) -> list[dict]:
    monkeypatch.setattr(sys, 'argv', ['verdict', *flags])
    with pos3.mirror():
        cfn.cli(verdict_cfg.list_verdicts)
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


@pytest.mark.parametrize(
    ('flags', 'expected'),
    [
        ((), FINAL_LINE),
        (('--dataset.verdict=@positronic.cfg.verdict.operator_only',), OPERATOR_LINE),
        (('--dataset.verdict.order=["provisional","operator"]',), PROVISIONAL_LINE),
    ],
)
def test_list_verdicts_prints_one_json_line_for_each_episode(root, monkeypatch, capsys, flags, expected):
    uid = load_dataset(root)[0].meta[META_UID]
    lines = _run_cli(monkeypatch, capsys, f'--dataset.base.path={root}', *flags)
    assert lines == [{'uid': uid, **expected}]
