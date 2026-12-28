"""`positronic account settings`: the switch of the emails about runs."""

from collections.abc import Callable

import pytest
from platform_client import routes
from platform_client.enums import ErrorCode
from platform_client.responses import UserSettings

from positronic.cli.account import commands
from positronic.cli.account.gateway import CommandFailed, Fault
from positronic.cli.account.settings import settings
from positronic.cli.conftest import StubPlatform, refusal

RunCommand = Callable[..., object]
Capture = pytest.CaptureFixture[str]


@pytest.mark.parametrize(('held', 'text'), [(True, 'on'), (False, 'off')])
def test_settings_prints_the_switch_and_changes_nothing(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture, held: bool, text: str
):
    platform.answer(UserSettings(run_emails=held))
    run_command(settings)
    assert platform.paths == [routes.USERS_SETTINGS_GET]
    assert capsys.readouterr().out == f'run-emails: {text}\n'


# The CLI reads `--run-emails=False` as a value, and `--run-emails=off` as text.
@pytest.mark.parametrize(('token', 'sent'), [('on', True), ('off', False), (True, True), (False, False)])
def test_settings_changes_the_switch(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture, token: object, sent: bool
):
    platform.answer(UserSettings(run_emails=sent))
    run_command(settings, run_emails=token, json=True)
    assert platform.body_to(routes.USERS_SETTINGS_SET) == {'run_emails': sent}
    assert UserSettings.model_validate_json(capsys.readouterr().out).run_emails is sent


@pytest.mark.parametrize('token', ['no', 0, ''])
def test_settings_refuses_a_value_that_is_no_switch(platform: StubPlatform, run_command: RunCommand, token: object):
    with pytest.raises(CommandFailed, match='--run-emails=on or --run-emails=off') as refused:
        run_command(settings, run_emails=token)
    assert refused.value.fault is Fault.USAGE
    assert platform.sent == []


@pytest.mark.parametrize('flags', [{}, {'run_emails': 'off'}])
def test_a_platform_with_no_settings_is_named_as_the_reason(
    platform: StubPlatform, run_command: RunCommand, flags: dict[str, str]
):
    platform.answer(refusal(ErrorCode.not_found, 'no route'), status=404)
    with pytest.raises(CommandFailed, match='settings: not available: this platform does not hold') as refused:
        run_command(settings, **flags)
    assert refused.value.fault is Fault.PLATFORM


def test_the_command_is_in_the_account_tree():
    assert commands['settings'] is settings
