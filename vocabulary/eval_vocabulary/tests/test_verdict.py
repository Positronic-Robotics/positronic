from eval_vocabulary.outcome import ABSENT
from eval_vocabulary.verdict import FINAL_LABEL, NO_VERDICT, PROVISIONAL_VERDICT, Verdict, verdict_of

OPERATOR_STATICS = {'eval.outcome': 'Success', 'eval.successful_items': 3}
PROVISIONAL = {'outcome': 'Fail', 'items': 1}
FINAL = {'outcome': 'Ran out of time', 'items': 2, 'decided_at': '2026-01-02T03:04:05Z'}
ALL_THREE = {**OPERATOR_STATICS, PROVISIONAL_VERDICT: PROVISIONAL, FINAL_LABEL: FINAL}

FINAL_VERDICT = Verdict(outcome='Ran out of time', items=2, decided_at='2026-01-02T03:04:05Z')
PROVISIONAL_VERDICT_READ = Verdict(outcome='Fail', items=1, decided_at=None)
OPERATOR_VERDICT = Verdict(outcome='Success', items=3, decided_at=None)


# The names that recordings carry, pinned against literals.
def test_the_names_are_what_recordings_carry():
    assert (FINAL_LABEL, PROVISIONAL_VERDICT) == ('eval.final_label', 'eval.provisional_verdict')


def test_a_verdict_holds_the_outcome_the_item_count_and_the_time_only():
    assert Verdict._fields == ('outcome', 'items', 'decided_at')


def test_a_final_label_counts_over_a_provisional_verdict_and_the_operator_s_score():
    assert verdict_of(ALL_THREE) == FINAL_VERDICT


def test_a_provisional_verdict_counts_over_the_operator_s_score_where_no_final_label_is_present():
    assert verdict_of({**OPERATOR_STATICS, PROVISIONAL_VERDICT: PROVISIONAL}) == PROVISIONAL_VERDICT_READ


def test_the_operator_s_score_alone_is_the_verdict():
    assert verdict_of(OPERATOR_STATICS) == OPERATOR_VERDICT


def test_a_null_record_falls_back_to_the_next_record():
    assert verdict_of({**ALL_THREE, FINAL_LABEL: None}) == PROVISIONAL_VERDICT_READ
    assert verdict_of({**ALL_THREE, FINAL_LABEL: None, PROVISIONAL_VERDICT: None}) == OPERATOR_VERDICT


def test_no_statics_give_an_absent_verdict():
    assert verdict_of({}) == NO_VERDICT == Verdict(outcome=ABSENT, items=None, decided_at=None)


def test_an_outcome_word_the_vocabulary_does_not_know_is_returned_as_found():
    assert verdict_of({FINAL_LABEL: {**FINAL, 'outcome': 'Rescored by hand'}}).outcome == 'Rescored by hand'
    assert verdict_of({'eval.outcome': 'Rescored by hand'}).outcome == 'Rescored by hand'


def test_the_verdict_shows_no_field_of_the_record_past_the_outcome_the_item_count_and_the_time():
    record = {**FINAL, 'source': 'labeler', 'v': 2, 'confidence': 0.9}
    assert verdict_of({**OPERATOR_STATICS, FINAL_LABEL: record}) == FINAL_VERDICT
