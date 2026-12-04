import pytest
from eval_vocabulary.outcome import ABSENT
from eval_vocabulary.verdict import (
    DEFAULT_ORDER,
    FINAL_LABEL,
    NO_VERDICT,
    PROVISIONAL_VERDICT,
    Record,
    Verdict,
    VerdictSource,
    verdict_of,
)

OPERATOR_STATICS = {'eval.outcome': 'Success', 'eval.successful_items': 3}
PROVISIONAL = {'outcome': 'Fail', 'items': 1}
FINAL = {'outcome': 'Ran out of time', 'items': 2, 'source': 'labeler', 'v': 1, 'decided_at': '2026-01-02T03:04:05Z'}
ALL_THREE = {**OPERATOR_STATICS, PROVISIONAL_VERDICT: PROVISIONAL, FINAL_LABEL: FINAL}

FINAL_VERDICT = Verdict(
    outcome='Ran out of time',
    items=2,
    source='labeler',
    record=Record.FINAL_LABEL,
    provisional=False,
    version=1,
    decided_at='2026-01-02T03:04:05Z',
)
PROVISIONAL_VERDICT_READ = Verdict(
    outcome='Fail', items=1, source='ai', record=Record.PROVISIONAL, provisional=True, version=None, decided_at=None
)
OPERATOR_VERDICT = Verdict(
    outcome='Success',
    items=3,
    source='operator',
    record=Record.OPERATOR,
    provisional=False,
    version=None,
    decided_at=None,
)


# The names that recordings carry and that a configuration spells, pinned against literals.
def test_the_names_are_what_recordings_and_configurations_carry():
    assert (FINAL_LABEL, PROVISIONAL_VERDICT) == ('eval.final_label', 'eval.provisional_verdict')
    assert tuple(Record) == ('final_label', 'provisional', 'operator')
    assert tuple(VerdictSource) == ('operator', 'labeler', 'ai')


def test_the_default_order_is_the_final_label_then_the_provisional_verdict_then_the_operator():
    assert DEFAULT_ORDER == (Record.FINAL_LABEL, Record.PROVISIONAL, Record.OPERATOR)
    assert verdict_of(ALL_THREE) == FINAL_VERDICT


@pytest.mark.parametrize(
    ('order', 'expected'),
    [
        ((Record.FINAL_LABEL, Record.PROVISIONAL), FINAL_VERDICT),
        ((Record.PROVISIONAL, Record.FINAL_LABEL), PROVISIONAL_VERDICT_READ),
        ((Record.FINAL_LABEL, Record.OPERATOR), FINAL_VERDICT),
        ((Record.OPERATOR, Record.FINAL_LABEL), OPERATOR_VERDICT),
        ((Record.PROVISIONAL, Record.OPERATOR), PROVISIONAL_VERDICT_READ),
        ((Record.OPERATOR, Record.PROVISIONAL), OPERATOR_VERDICT),
    ],
)
def test_the_first_record_of_an_order_of_two_gives_the_verdict(order, expected):
    assert verdict_of(ALL_THREE, order) == expected


def test_an_order_takes_the_record_names_as_strings():
    assert verdict_of(ALL_THREE, ['operator', 'final_label']) == OPERATOR_VERDICT


def test_the_operator_s_outcome_alone_is_the_verdict():
    assert verdict_of(OPERATOR_STATICS) == OPERATOR_VERDICT


def test_a_final_label_counts_over_a_different_operator_outcome():
    verdict = verdict_of({**OPERATOR_STATICS, FINAL_LABEL: FINAL})
    assert verdict.outcome == 'Ran out of time'
    assert verdict.source == VerdictSource.LABELER


def test_a_provisional_verdict_counts_where_no_final_label_is_present():
    assert verdict_of({**OPERATOR_STATICS, PROVISIONAL_VERDICT: PROVISIONAL}) == PROVISIONAL_VERDICT_READ


def test_a_null_final_label_falls_back_to_the_next_record():
    assert verdict_of({**OPERATOR_STATICS, FINAL_LABEL: None}) == OPERATOR_VERDICT
    assert verdict_of({**OPERATOR_STATICS, FINAL_LABEL: None, PROVISIONAL_VERDICT: None}) == OPERATOR_VERDICT


def test_no_statics_give_an_absent_verdict_with_no_source():
    assert verdict_of({}) == NO_VERDICT
    assert NO_VERDICT.outcome == ABSENT
    assert NO_VERDICT.source is None
    assert NO_VERDICT.record is None


def test_an_order_with_no_record_that_holds_a_verdict_gives_an_absent_verdict():
    assert verdict_of({FINAL_LABEL: FINAL}, [Record.OPERATOR]) == NO_VERDICT


def test_an_outcome_word_the_vocabulary_does_not_know_is_returned_as_found():
    assert verdict_of({FINAL_LABEL: {**FINAL, 'outcome': 'Rescored by hand'}}).outcome == 'Rescored by hand'
    assert verdict_of({'eval.outcome': 'Rescored by hand'}).outcome == 'Rescored by hand'


def test_a_record_of_a_later_version_with_one_more_field_reads_the_known_fields():
    verdict = verdict_of({FINAL_LABEL: {**FINAL, 'v': 2, 'confidence': 0.9}})
    assert verdict == FINAL_VERDICT._replace(version=2)


def test_an_unknown_record_name_raises():
    with pytest.raises(ValueError):
        verdict_of(ALL_THREE, ['final_label', 'reviewer'])
