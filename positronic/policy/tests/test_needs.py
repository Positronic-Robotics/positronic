import pytest
from pydantic import ValidationError

from positronic import keys
from positronic.policy import keys as policy_keys
from positronic.policy.needs import (
    Needs,
    UnmetNeeds,
    check,
    joined_needs,
    needs_entry,
    observations_entry,
    stated_needs,
)


def test_a_meta_with_no_entry_states_no_needs():
    assert stated_needs({}) == Needs()


def test_the_entry_reads_back_as_the_needs_it_states():
    needs = Needs(observations=(keys.WRIST_IMAGE, keys.TASK))

    assert stated_needs({policy_keys.TYPE: 'program', **needs_entry(needs)}) == needs


def test_an_observations_entry_states_each_observation_once_in_the_order_first_named():
    entry = observations_entry([keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE])

    assert stated_needs(entry) == Needs(observations=(keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE))


def test_an_entry_with_an_unknown_field_does_not_parse():
    with pytest.raises(ValidationError):
        stated_needs({policy_keys.NEEDS: {'observation': [keys.WRIST_IMAGE]}})


def test_joined_needs_hold_each_observation_once_in_the_order_first_stated():
    first = Needs(observations=(keys.TASK, keys.WRIST_IMAGE))
    second = Needs(observations=(keys.GRIP, keys.TASK))

    assert joined_needs(first, second) == Needs(observations=(keys.TASK, keys.WRIST_IMAGE, keys.GRIP))
    assert joined_needs(first, Needs()) == first
    assert joined_needs() == Needs()


def test_a_run_that_gives_each_need_passes():
    check(Needs(observations=(keys.TASK,)), [keys.TASK, keys.GRIP])


def test_one_error_names_every_missing_observation():
    needs = Needs(observations=(keys.WRIST_IMAGE, keys.TASK, keys.GRIP))

    with pytest.raises(UnmetNeeds) as error:
        check(needs, [keys.TASK, keys.EXTERIOR_IMAGE])

    assert str(error.value) == (
        'This run does not give what the policy needs.\n'
        '  observation grip: the run gives no grip\n'
        '  observation image.wrist: the run gives no image.wrist\n'
        'The run gives the observations: image.exterior, task'
    )
