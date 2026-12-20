"""`walkthrough.py`: the private run it files, and the key and platform it takes."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import httpx
import pytest
from platform_client import routes
from platform_client.client import API_KEY_ENV, API_URL_ENV, PlatformClient
from platform_client.config import CONFIG_DIR_ENV, Config, write_config
from platform_client.eval_plan import EvalPlan, PrivateEval
from platform_client.ids import ApiKey, OrgSlug

from positronic.cli.conftest import SERVES_THIS_CLIENT

SCRIPT = Path(__file__).resolve().parents[1] / 'walkthrough.py'
BASE = 'http://gateway.test'


@pytest.fixture(autouse=True)
def no_saved_record(monkeypatch, tmp_path):
    """A config directory with no record and no key in the environment, so the box's own never reach a test."""
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    monkeypatch.delenv(API_URL_ENV, raising=False)


@pytest.fixture(scope='module')
def walkthrough() -> dict[str, Any]:
    """The script's globals, loaded from its path: the examples directory is not a package."""
    return runpy.run_path(str(SCRIPT))


def test_an_empty_platform_url_is_a_cli_error_before_any_request(walkthrough: dict[str, Any], capsys):
    with pytest.raises(SystemExit) as exit_info:
        walkthrough['main'](['--platform-url=', '--eval=a.eval', '--policy-image=org/policy@sha256:abc', '--org=acme'])
    assert exit_info.value.code == 2
    assert 'base_url is empty' in capsys.readouterr().err


@pytest.mark.parametrize('key_status', ['created', 'rotated'])
def test_authentication_spends_the_token_on_one_registration(walkthrough: dict[str, Any], key_status: str):
    """A WorkOS token registers once, so a second call with the same token would be refused."""
    sent: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == routes.AUTH_CONFIG:
            return httpx.Response(200, json={'github_registration': True, 'workos': None}, headers=SERVES_THIS_CLIENT)
        sent.append(json.loads(request.content))
        body = {'user_id': 'a0', 'artifact_location': 's3://b/a0/', 'api_key': 'pk_new', 'key_status': key_status}
        return httpx.Response(200, json=body, headers=SERVES_THIS_CLIENT)

    client = PlatformClient(client=httpx.Client(base_url=BASE, transport=httpx.MockTransport(answer)))
    walkthrough['authenticate'](client, credential='token', alias='demo')

    assert sent == [{'credential': 'token', 'alias': 'demo', 'rotate': True}]
    assert client.api_key == 'pk_new'


def test_a_run_takes_the_key_and_platform_that_register_saved(walkthrough: dict[str, Any], monkeypatch, tmp_path):
    write_config(tmp_path, Config(platform_url=BASE, api_key=ApiKey('pk_live_saved')))
    clients: list[PlatformClient] = []
    monkeypatch.setitem(walkthrough['main'].__globals__, 'walkthrough', lambda client, **_: clients.append(client))

    walkthrough['main'](['--eval=a.eval', '--policy-image=org/policy@sha256:abc', '--org=acme'])

    assert [(client.api_key, client.base_url) for client in clients] == [('pk_live_saved', BASE)]


def test_a_run_files_a_private_plan_for_the_org(
    walkthrough: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    write_config(tmp_path, Config(platform_url=BASE, api_key=ApiKey('pk_live_saved')))
    plans: list[EvalPlan] = []
    monkeypatch.setitem(walkthrough['main'].__globals__, 'walkthrough', lambda client, *, plan, **_: plans.append(plan))

    walkthrough['main'](['--eval=a.eval', '--policy-image=org/policy@sha256:abc', '--org=acme'])

    assert [(plan.request_type, plan.eval) for plan in plans] == [(PrivateEval(org=OrgSlug('acme')), 'a.eval')]


def test_a_run_with_no_org_is_a_cli_error_before_any_request(
    walkthrough: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    write_config(tmp_path, Config(platform_url=BASE, api_key=ApiKey('pk_live_saved')))
    calls: list[PlatformClient] = []
    monkeypatch.setitem(walkthrough['main'].__globals__, 'walkthrough', lambda client, **_: calls.append(client))

    with pytest.raises(SystemExit) as exit_info:
        walkthrough['main'](['--eval=a.eval', '--policy-image=org/policy@sha256:abc'])

    assert exit_info.value.code == 2 and calls == []
    assert '--org' in capsys.readouterr().err
