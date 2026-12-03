import pytest
from pydantic import ValidationError

from positronic.policy import keys as policy_keys
from positronic.policy.needs import Needs, UnmetNeeds, check, needs_entry, stated_needs


def test_a_meta_with_no_entry_states_no_needs_and_the_policy_is_called_on_each_step():
    assert stated_needs({}) == Needs()
    assert not Needs().pause_while_not_driving


def test_the_entry_reads_back_as_the_needs_it_states():
    needs = Needs(observations=('image.wrist', 'task'), helpers=('manager',), pause_while_not_driving=True)

    assert stated_needs({policy_keys.TYPE: 'program', **needs_entry(needs)}) == needs


def test_an_entry_with_an_unknown_field_does_not_parse():
    with pytest.raises(ValidationError):
        stated_needs({policy_keys.NEEDS: {'observation': ['image.wrist']}})


def test_a_run_that_gives_each_need_passes():
    check(Needs(observations=('task',), helpers=('manager',)), ['task', 'grip'], ['manager'])


def test_one_error_names_every_missing_observation_and_helper():
    needs = Needs(observations=('image.wrist', 'task', 'grip'), helpers=('manager',))

    with pytest.raises(UnmetNeeds) as error:
        check(needs, ['task', 'image.exterior'], [])

    assert str(error.value) == (
        'This run does not give what the policy needs.\n'
        '  observation image.wrist: the run gives no image.wrist\n'
        '  observation grip: the run gives no grip\n'
        '  helper manager: the run has no manager\n'
        'The run gives the observations: image.exterior, task\n'
        'The run gives the helpers: none'
    )
