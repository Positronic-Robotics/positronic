"""A stub platform for the commands that talk to one.

Shared by `positronic account` and `positronic eval`, which drive the same client: the
transport is stubbed and everything above it — request shaping, auth headers, response parsing — is
the real thing.
"""

import json
from datetime import datetime

import configuronic as cfn
import httpx
import pytest
from platform_client import config as config_module
from platform_client import routes
from platform_client.client import CLIENT_VERSION, PLATFORM_VERSION_HEADER, PlatformClient
from platform_client.enums import ErrorCode
from platform_client.errors import ApiErrorBody, ErrorEnvelope
from platform_client.ids import ApiKey, SubmissionId, UserId
from platform_client.terms import Program, TermsResponse
from pydantic import BaseModel

from positronic.cli.account import gateway as gateway_module

BASE = 'http://gateway.test'
KEY = 'pk_live_secret'
ID = '5f3a91c2b7d40e18'
AT = '2026-03-04T05:06:07Z'
SUBMISSION = SubmissionId.parse(ID)
USER = UserId.parse('a0')
WHEN = datetime.fromisoformat(AT)


def refusal(code: ErrorCode, message: str = 'refused', **details: object) -> dict:
    """An error envelope as the platform sends it."""
    return ErrorEnvelope(error=ApiErrorBody(code=code, message=message, details=details)).model_dump(mode='json')


def runs_of_four(secret: str) -> set[str]:
    """Every four characters of `secret` in a row. A partial echo in a refusal contains one."""
    return {secret[at : at + 4] for at in range(len(secret) - 3)}


GITHUB_ONLY_AUTH_CONFIG = {'github_registration': True, 'workos': None}
# A platform with no terms, unless a test answers `terms.get`.
NO_PLATFORM_TERMS = TermsResponse(program=Program.platform, terms=None)
# What a platform built against this client names in every answer.
SERVES_THIS_CLIENT = {PLATFORM_VERSION_HEADER: str(CLIENT_VERSION)}


class Html(str):
    """A payload that goes out as one HTML document."""


class StubPlatform:
    """Records what a command sent, and the URL and key it was sent with, and answers a canned payload.

    A payload that is a model goes out as the library dumps it; any other payload goes out as it is. It
    takes GitHub tokens alone unless a test answers `auth.config`, and has no terms unless a test answers
    `terms.get`.
    """

    def __init__(self):
        self.status = 200
        self.payload: object = {}
        self.seen: httpx.Request | None = None
        self.by_route: dict[str, tuple[object, int]] = {}
        self.in_turn: dict[str, list[tuple[object, int]]] = {}
        self.paths: list[str] = []
        self.sent: list[httpx.Request] = []
        self.base_url: str | None = None
        self.api_key: ApiKey | None = None
        self.no_answer: httpx.TransportError | None = None
        # The one path whose answer is lost; None loses every answer.
        self.no_answer_on: str | None = None

    def answer(self, payload: object, *, status: int = 200) -> None:
        self.payload, self.status = payload, status

    def answer_by_route(self, answers: dict[str, tuple[object, int]]) -> None:
        """One answer per path, for a command that calls more than one route."""
        self.by_route = answers

    def answer_in_turn(self, path: str, answers: list[tuple[object, int]]) -> None:
        """One answer per call of `path`, in order, for a command that reads a route page by page."""
        self.in_turn[path] = list(answers)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen = request
        self.sent.append(request)
        self.paths.append(request.url.path)
        if self.no_answer is not None and self.no_answer_on in (None, request.url.path):
            raise self.no_answer
        if queued := self.in_turn.get(request.url.path):
            payload, status = queued.pop(0)
        elif request.url.path == routes.AUTH_CONFIG and routes.AUTH_CONFIG not in self.by_route:
            payload, status = GITHUB_ONLY_AUTH_CONFIG, 200
        elif request.url.path == routes.TERMS_GET and routes.TERMS_GET not in self.by_route:
            payload, status = NO_PLATFORM_TERMS, 200
        else:
            payload, status = self.by_route.get(request.url.path, (self.payload, self.status))
        if isinstance(payload, Html):
            return httpx.Response(status, html=payload, headers=SERVES_THIS_CLIENT)
        body = payload.model_dump(mode='json') if isinstance(payload, BaseModel) else payload
        return httpx.Response(status, json=body, headers=SERVES_THIS_CLIENT)

    @property
    def request(self) -> httpx.Request:
        assert self.seen is not None, 'no request reached the platform'
        return self.seen

    @property
    def body(self) -> dict:
        return json.loads(self.request.content)

    def request_to(self, path: str) -> httpx.Request:
        """The last request to `path`, for a command that calls more than one route."""
        found = [request for request in self.sent if request.url.path == path]
        assert found, f'no request reached {path}'
        return found[-1]

    def body_to(self, path: str) -> dict:
        return json.loads(self.request_to(path).content)


@pytest.fixture
def platform(monkeypatch, tmp_path):
    """A configured environment whose client rides a stub transport.

    The config directory is this test's own, so no test reads the key record of the box it runs on.
    """
    stub = StubPlatform()

    def build(base_url: str | None = None, *, api_key: ApiKey | None = None) -> PlatformClient:
        stub.base_url, stub.api_key = base_url, api_key
        transport = httpx.MockTransport(stub)
        return PlatformClient(client=httpx.Client(base_url=base_url or BASE, transport=transport), api_key=api_key)

    monkeypatch.setattr(gateway_module, 'PlatformClient', build)
    monkeypatch.setenv(config_module.CONFIG_DIR_ENV, str(tmp_path / 'config'))
    monkeypatch.setenv(gateway_module.API_URL_ENV, BASE)
    monkeypatch.setenv(gateway_module.API_KEY_ENV, KEY)
    monkeypatch.setenv(gateway_module.CREDENTIAL_ENV, 'token')
    return stub


@pytest.fixture
def run_command():
    """Run one command as the CLI does: parsed arguments overridden onto its config, then instantiated."""

    def run(command: cfn.Config, **kwargs):
        return command.override(**kwargs).instantiate()

    return run
