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


def test_a_meta_with_no_entry_states_no_needs_and_no_pause():
    assert stated_needs({}) == Needs()
    assert not Needs().pause_while_not_driving


def test_the_entry_reads_back_as_the_needs_it_states():
    needs = Needs(observations=(keys.WRIST_IMAGE, keys.TASK), helpers=('manager',), pause_while_not_driving=True)

    assert stated_needs({policy_keys.TYPE: 'program', **needs_entry(needs)}) == needs


def test_an_observations_entry_states_each_observation_once_in_the_order_first_named():
    entry = observations_entry([keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE])

    assert stated_needs(entry) == Needs(observations=(keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE))


def test_an_entry_with_an_unknown_field_does_not_parse():
    with pytest.raises(ValidationError):
        stated_needs({policy_keys.NEEDS: {'observation': [keys.WRIST_IMAGE]}})


def test_joined_needs_hold_each_item_once_in_the_order_first_stated_and_the_pause_of_any():
    first = Needs(observations=(keys.TASK, keys.WRIST_IMAGE), helpers=('manager',))
    second = Needs(observations=(keys.GRIP, keys.TASK), helpers=('coach', 'manager'), pause_while_not_driving=True)

    assert joined_needs(first, second) == Needs(
        observations=(keys.TASK, keys.WRIST_IMAGE, keys.GRIP),
        helpers=('manager', 'coach'),
        pause_while_not_driving=True,
    )
    assert joined_needs(first, Needs()) == first
    assert joined_needs() == Needs()


def test_a_run_that_gives_each_need_passes():
    check(Needs(observations=(keys.TASK,), helpers=('manager',)), [keys.TASK, keys.GRIP], ['manager'])


def test_one_error_names_every_missing_observation_and_helper():
    needs = Needs(observations=(keys.WRIST_IMAGE, keys.TASK, keys.GRIP), helpers=('manager',))

    with pytest.raises(UnmetNeeds) as error:
        check(needs, [keys.TASK, keys.EXTERIOR_IMAGE], [])

    assert str(error.value) == (
        'This run does not give what the policy needs.\n'
        '  observation image.wrist: the run gives no image.wrist\n'
        '  observation grip: the run gives no grip\n'
        '  helper manager: the run has no manager\n'
        'The run gives the observations: image.exterior, task\n'
        'The run gives the helpers: none'
    )
