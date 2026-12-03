import pytest

from positronic.dagger.keys import NO_LICENSE
from positronic.dagger.license import LicenseRule
from positronic.dagger.tests.records import ALLOWED, LICENSED, POLICY, RULE, TELEOPERATOR, write_record
from positronic.policy.control import NO_SOURCE
from positronic.policy.keys import LICENSE, POLICY_META, SERVER, TYPE

FLUX = 'flux-non-commercial'
POLICY_LICENSE = f'{POLICY_META}.{POLICY}.{LICENSE}'
SERVER_LICENSE = f'{POLICY_META}.{POLICY}.{SERVER}.{LICENSE}'
TELEOPERATOR_LICENSE = f'{POLICY_META}.{TELEOPERATOR}.{LICENSE}'


def test_a_record_where_each_source_has_an_allowed_license_is_kept(tmp_path):
    record = write_record(tmp_path, [POLICY, TELEOPERATOR])

    assert RULE.refused(record) == {}


def test_a_driver_with_a_license_that_is_not_allowed_is_refused(tmp_path):
    record = write_record(tmp_path, [POLICY, TELEOPERATOR], static={**LICENSED, POLICY_LICENSE: 'gpl-3.0'})

    assert RULE.refused(record) == {POLICY: 'gpl-3.0'}


@pytest.mark.parametrize('static', [{}, {POLICY_LICENSE: NO_LICENSE}])
def test_a_source_with_a_missing_license_is_refused(tmp_path, static):
    static = {f'{POLICY_META}.{POLICY}.{TYPE}': 'act', TELEOPERATOR_LICENSE: ALLOWED, **static}
    record = write_record(tmp_path, [POLICY, TELEOPERATOR], static=static)

    assert RULE.refused(record) == {POLICY: NO_LICENSE}


def test_a_source_with_no_entry_in_the_record_is_refused(tmp_path):
    record = write_record(tmp_path, [POLICY, TELEOPERATOR], static={POLICY_LICENSE: ALLOWED})

    assert RULE.refused(record) == {TELEOPERATOR: NO_LICENSE}


@pytest.mark.parametrize(
    ('licenses', 'refused'),
    [
        ({SERVER_LICENSE: ALLOWED}, {}),
        ({SERVER_LICENSE: FLUX}, {POLICY: FLUX}),
        ({POLICY_LICENSE: ALLOWED, SERVER_LICENSE: FLUX}, {POLICY: FLUX}),
        ({POLICY_LICENSE: FLUX, SERVER_LICENSE: ALLOWED}, {POLICY: FLUX}),
    ],
)
def test_the_rule_reads_the_license_of_a_remote_source_from_its_server_metadata_and_allows_each_license(
    tmp_path, licenses, refused
):
    static = {f'{POLICY_META}.{POLICY}.{TYPE}': 'remote', TELEOPERATOR_LICENSE: ALLOWED, **licenses}
    record = write_record(tmp_path, [POLICY, TELEOPERATOR], static=static)

    assert RULE.refused(record) == refused


def test_a_source_that_never_drives_is_not_checked(tmp_path):
    record = write_record(tmp_path, [TELEOPERATOR] * 2, static={TELEOPERATOR_LICENSE: ALLOWED})

    assert RULE.refused(record) == {}


def test_the_hold_of_a_record_is_not_a_source(tmp_path):
    record = write_record(tmp_path, [POLICY, NO_SOURCE, TELEOPERATOR])

    assert RULE.refused(record) == {}


@pytest.mark.parametrize(
    ('static', 'refused'), [({}, {'vla': NO_LICENSE}), ({f'{POLICY_META}.vla.{LICENSE}': ALLOWED}, {})]
)
def test_a_role_of_another_selector_has_the_license_in_the_metadata_of_the_role(tmp_path, static, refused):
    record = write_record(tmp_path, ['vla', TELEOPERATOR], static={**LICENSED, **static})

    assert RULE.refused(record) == refused


def test_the_licenses_that_allow_training_are_not_one_string():
    with pytest.raises(TypeError, match=r"such as \['internal'\], not the string 'internal'"):
        LicenseRule('internal')


def test_some_license_allows_training():
    with pytest.raises(ValueError, match='No license allows training'):
        LicenseRule([])


def test_a_missing_license_cannot_allow_training():
    with pytest.raises(ValueError, match="'none' is a missing license"):
        LicenseRule({ALLOWED, NO_LICENSE})
