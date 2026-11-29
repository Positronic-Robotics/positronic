import pytest

from positronic.dagger.keys import NO_LICENSE
from positronic.dagger.license import SOURCE_META, LicenseRule
from positronic.dagger.takeover import Driver
from positronic.dagger.tests.records import ALLOWED, LICENSED, RULE, Step, policy_step, teleoperator_step, write_record
from positronic.policy.keys import LICENSE, SERVER, TYPE

FLUX = 'flux-non-commercial'
POLICY_LICENSE = f'{SOURCE_META[Driver.POLICY]}.{LICENSE}'
SERVER_LICENSE = f'{SOURCE_META[Driver.POLICY]}.{SERVER}.{LICENSE}'
TELEOPERATOR_LICENSE = f'{SOURCE_META[Driver.TELEOPERATOR]}.{LICENSE}'


def test_a_record_where_each_source_has_an_allowed_license_is_kept(tmp_path):
    record = write_record(tmp_path, [policy_step(), teleoperator_step()])

    assert RULE.refused(record) == {}


def test_a_driver_with_a_license_that_is_not_allowed_is_refused(tmp_path):
    record = write_record(
        tmp_path, [policy_step(), teleoperator_step()], static={**LICENSED, POLICY_LICENSE: 'gpl-3.0'}
    )

    assert RULE.refused(record) == {Driver.POLICY: 'gpl-3.0'}


@pytest.mark.parametrize('static', [{}, {POLICY_LICENSE: NO_LICENSE}])
def test_a_source_with_a_missing_license_is_refused(tmp_path, static):
    static = {f'{SOURCE_META[Driver.POLICY]}.{TYPE}': 'act', TELEOPERATOR_LICENSE: ALLOWED, **static}
    record = write_record(tmp_path, [policy_step(), teleoperator_step()], static=static)

    assert RULE.refused(record) == {Driver.POLICY: NO_LICENSE}


def test_a_source_with_no_entry_in_the_record_is_refused(tmp_path):
    record = write_record(tmp_path, [policy_step(), teleoperator_step()], static={POLICY_LICENSE: ALLOWED})

    assert RULE.refused(record) == {Driver.TELEOPERATOR: NO_LICENSE}


@pytest.mark.parametrize(
    ('licenses', 'refused'),
    [
        ({SERVER_LICENSE: ALLOWED}, {}),
        ({SERVER_LICENSE: FLUX}, {Driver.POLICY: FLUX}),
        ({POLICY_LICENSE: ALLOWED, SERVER_LICENSE: FLUX}, {Driver.POLICY: FLUX}),
        ({POLICY_LICENSE: FLUX, SERVER_LICENSE: ALLOWED}, {Driver.POLICY: FLUX}),
    ],
)
def test_the_rule_reads_the_license_of_a_remote_source_from_its_server_metadata_and_allows_each_license(
    tmp_path, licenses, refused
):
    static = {f'{SOURCE_META[Driver.POLICY]}.{TYPE}': 'remote', TELEOPERATOR_LICENSE: ALLOWED, **licenses}
    record = write_record(tmp_path, [policy_step(), teleoperator_step()], static=static)

    assert RULE.refused(record) == refused


def test_a_source_that_only_sends_shadow_actions_is_not_checked(tmp_path):
    record = write_record(tmp_path, [teleoperator_step()] * 2, static={TELEOPERATOR_LICENSE: ALLOWED})

    assert RULE.refused(record) == {}


def test_a_source_that_is_not_a_source_of_a_takeover_has_no_license(tmp_path):
    record = write_record(tmp_path, [Step('vla'), teleoperator_step()])

    assert RULE.refused(record) == {'vla': NO_LICENSE}


def test_the_licenses_that_allow_training_are_not_one_string():
    with pytest.raises(TypeError, match=r"such as \['internal'\], not the string 'internal'"):
        LicenseRule('internal')


def test_some_license_allows_training():
    with pytest.raises(ValueError, match='No license allows training'):
        LicenseRule([])


def test_a_missing_license_cannot_allow_training():
    with pytest.raises(ValueError, match="'none' is a missing license"):
        LicenseRule({ALLOWED, NO_LICENSE})
