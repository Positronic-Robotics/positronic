"""Every documented command runs, against a platform that answers everything. One command of each entry point runs
from a bare `uv`.

The commands and the example scripts are what a new user types first, so what is checked here is
the whole of that first experience: a checkout, no installation step, no packages on the path, and
the exact invocation the READMEs cite. A subprocess with `VIRTUAL_ENV` and `PYTHONPATH` scrubbed is
what makes that claim honest — `uv run` has to build the environment itself or the command fails.

The platform is a fake that answers 200 to every route, so a failure here is the invocation or the
environment, never the platform.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from platform_client import routes
from platform_client.billing import CouponRedemption
from platform_client.client import API_KEY_ENV, API_URL_ENV, CLIENT_VERSION, CREDENTIAL_ENV, PLATFORM_VERSION_HEADER
from platform_client.config import CONFIG_DIR_ENV
from platform_client.ids import OrgSlug
from platform_client.responses import QUOTA_SUBMISSIONS_DAY
from platform_client.terms import Program, ProgramEntry, ProgramEntryResponse, Terms, TermsResponse

from positronic.cli import _internal_main as positronic_main
from positronic.cli.examples import walkthrough
from positronic.cli.examples.nebius_competition import standings
from positronic.cli.examples.nebius_competition.leaderboards import LEADERBOARD_TAG

REPO_ROOT = Path(__file__).resolve().parents[3]
SUBMISSION = '5f3a91c2b7d40e18'
TASK = 'eight-spoons-into-grey-tote'
AT = '2026-03-04T05:06:07Z'
LEADERBOARD_DESCRIPTOR = {
    'eval': 'fake.smoke',
    'metrics': [{'key': 'primary', 'name': 'success_rate', 'decimals': 3}],
    'ranked_by': 'primary',
}

# One canned answer per route, each the shape its response model requires. A submission is finished
# the first time it is read, so a polling example terminates on its first pass.
ANSWERS: dict[str, object] = {
    routes.AUTH_CONFIG: {'github_registration': True, 'workos': None},
    routes.TERMS_GET: TermsResponse(
        program=Program.platform, terms=Terms(version='1.3', url='https://example.com/terms')
    ).model_dump(mode='json'),
    routes.PROGRAMS_ENTRY: ProgramEntryResponse(program=Program.platform, entry=None).model_dump(mode='json'),
    routes.PLATFORM_ACCEPT_TERMS: ProgramEntry(
        program=Program.platform, entered_at=datetime.fromisoformat(AT), terms_version='1.3'
    ).model_dump(mode='json'),
    routes.BILLING_COUPONS_REDEEM: CouponRedemption(org=OrgSlug('user-a0'), units=60_000_000_000).model_dump(
        mode='json'
    ),
    routes.USERS_REGISTER: {
        'user_id': 'a0',
        'artifact_location': 's3://bucket/users/a0/',
        'api_key': 'pk_live_fake',
        'key_status': 'created',
    },
    routes.USERS_ME: {
        'user_id': 'a0',
        'alias': 'demo',
        'tenant': 'demo-tenant',
        'plan': 'demo-plan',
        'quota': [
            {
                'key': QUOTA_SUBMISSIONS_DAY,
                'meter': 'submissions',
                'unit': 'submission',
                'scale': 1,
                'window': 'day',
                'subject': 'user',
                'scope': [],
                'limit': 2,
                'used': 1,
                'resets_at': AT,
                'on_exhausted': 'block',
            }
        ],
    },
    routes.SUBMISSIONS_CREATE: {'submission_id': SUBMISSION, 'status': 'pending', 'policy_image_digest': 'sha256:abc'},
    routes.SUBMISSIONS_GET: {
        'id': SUBMISSION,
        'status': 'finished',
        'scores': {'primary': 0.5, 'episodes': 4},
        'artifacts': {'result': 's3://bucket/result.json'},
    },
    routes.SUBMISSIONS_LIST: {
        'submissions': [
            {
                'id': SUBMISSION,
                'user_id': 'a0',
                'status': 'finished',
                'eval': 'fake.smoke',
                'episodes': {'total': 20, 'done': 20, 'outstanding': 0},
                'received_at': AT,
            }
        ]
    },
    routes.SUBMISSIONS_CANCEL: {'status': 'cancelled', 'refunded': True},
    routes.SUBMISSIONS_STATION: {'id': SUBMISSION, 'station': 'bench-b'},
    # `eval download` writes nothing into the checkout from an empty listing.
    routes.SUBMISSIONS_ARTIFACTS: {'artifacts': []},
    routes.LEADERBOARDS_GET: {
        'leaderboard': 'fake.smoke',
        'title': 'Fake smoke',
        'method': 'best_submission',
        'descriptor': LEADERBOARD_DESCRIPTOR,
        'computed_at': AT,
        'rows': [
            {
                'key': 'team-1',
                'display_name': 'demo',
                'user_tag': '0ddba7',
                'rank': {'best': 1, 'worst': 1},
                'metrics': {'primary': {'value': 0.5, 'low': 0.5, 'high': 0.5}},
                'submission': {'id': SUBMISSION, 'submitted_at': AT},
            }
        ],
    },
    routes.CATALOG_EVALS: {'evals': [{'id': 'fake.smoke', 'embodiment': 'franka', 'tasks': [], 'composable': True}]},
    routes.CATALOG_TASKS: {'tasks': [{'id': TASK, 'embodiments': ['franka', 'yam'], 'task': 'spoons into a tote'}]},
    routes.CATALOG_EMBODIMENTS: {
        'embodiments': [{'id': 'yam_d405', 'arms': 'yam', 'title': 'YAM', 'description': 'Two 6-joint arms'}]
    },
    routes.LEADERBOARDS_LIST: {
        'tag': LEADERBOARD_TAG,
        'leaderboards': [
            {
                'leaderboard': 'fake.smoke',
                'title': 'Fake smoke',
                'method': 'best_submission',
                'tags': [{'tag': LEADERBOARD_TAG, 'position': 0}],
                'descriptor': LEADERBOARD_DESCRIPTOR,
            }
        ],
    },
}


class _Handler(BaseHTTPRequestHandler):
    def _answer(self) -> None:
        path = self.path.split('?', 1)[0]
        payload = ANSWERS.get(path)
        if payload is None:
            self.send_error(404, f'no canned answer for {path}')
            return
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header(PLATFORM_VERSION_HEADER, str(CLIENT_VERSION))
        self.end_headers()
        self.wfile.write(body)

    do_GET = _answer
    do_POST = _answer

    def log_message(self, format: str, *args: object) -> None:  # the test reports failures itself
        pass


@pytest.fixture(scope='module')
def uv() -> str:
    """The `uv` every documented command runs through — a dependency, never a skip.

    Skipping on a missing one would report a first-run experience as checked on a box where nothing
    ran, and say so in the same words whether the commands passed or never executed. This repo is a
    uv project, so an absent `uv` is a broken environment and fails like one.
    """
    found = shutil.which('uv')
    assert found is not None, 'uv is not on PATH, and these are its commands — install it to run this suite'
    return found


@pytest.fixture(scope='module')
def platform_url() -> Iterator[str]:
    server = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown()
        server.server_close()


# A cold `uv run` creates the environment and installs every dependency, which can take minutes.
# The wait and its mark stay under the 30-minute CI job limit, so a hung command fails and names itself.
UV_RUN_TIMEOUT_S = 900


def platform_env(platform_url: str, config_dir: Path) -> dict[str, str]:
    """The variables a documented command reads. The config directory is the test's own, so `account register`
    does not write over the key record of the box it runs on."""
    return {
        CONFIG_DIR_ENV: str(config_dir),
        API_URL_ENV: platform_url,
        API_KEY_ENV: 'pk_live_fake',
        CREDENTIAL_ENV: 'token',
    }


def run_from_a_clean_environment(
    command: list[str], *, platform_url: str, config_dir: Path
) -> subprocess.CompletedProcess:
    """Run one documented command as a user with nothing installed would."""
    # An inherited interpreter or import path would let the command succeed on packages `uv run`
    # never had to provide, which is exactly the claim under test.
    env = {'PATH': os.environ['PATH'], 'HOME': os.environ['HOME'], **platform_env(platform_url, config_dir)}
    return subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=UV_RUN_TIMEOUT_S)


DOCUMENTED_COMMANDS = {
    'account-register': ['uv', 'run', 'positronic', 'account', 'register', '--alias=demo'],
    'account-register-accepting-the-terms': [
        'uv',
        'run',
        'positronic',
        'account',
        'register',
        '--alias=demo',
        '--accept_terms="1.3"',
    ],
    'account-terms': ['uv', 'run', 'positronic', 'account', 'terms'],
    'account-accept-terms': ['uv', 'run', 'positronic', 'account', 'accept-terms', '--version="1.3"'],
    'account-redeem': ['uv', 'run', 'positronic', 'account', 'redeem', '--code=PCR-7K2M-9QXA'],
    'eval-run-on-platform': [
        'uv',
        'run',
        'positronic',
        'eval',
        'run',
        '--eval=fake.smoke',
        '--policy-image=org/policy:v1',
        '--org=acme',
    ],
    'eval-run-on-the-rig': [
        'uv',
        'run',
        'positronic',
        'eval',
        'run',
        '--from-file=positronic/cli/examples/rig_plan.yaml',
        '--org=acme',
    ],
    'eval-run-on-the-yam': [
        'uv',
        'run',
        'positronic',
        'eval',
        'run',
        '--from-file=positronic/cli/examples/yam_plan.yaml',
        '--org=acme',
    ],
    'eval-status': ['uv', 'run', 'positronic', 'eval', 'status', f'--id={SUBMISSION}'],
    'eval-list': ['uv', 'run', 'positronic', 'eval', 'list'],
    'eval-cancel': ['uv', 'run', 'positronic', 'eval', 'cancel', f'--id={SUBMISSION}'],
    'eval-station': ['uv', 'run', 'positronic', 'eval', 'station', f'--id={SUBMISSION}', '--station=bench-b'],
    'eval-catalog': ['uv', 'run', 'positronic', 'eval', 'catalog'],
    'eval-download': ['uv', 'run', 'positronic', 'eval', 'download', f'--id={SUBMISSION}', '--output_dir=downloaded'],
    'walkthrough': [
        'uv',
        'run',
        'positronic/cli/examples/walkthrough.py',
        '--eval=fake.smoke',
        '--policy-image=org/policy@sha256:abc',
        '--org=acme',
    ],
    'standings-list': ['uv', 'run', 'positronic/cli/examples/nebius_competition/standings.py'],
    'standings-board': ['uv', 'run', 'positronic/cli/examples/nebius_competition/standings.py', '--board=fake.smoke'],
}


# One command for each entry point runs through a bare `uv`. That proves `uv run` builds the environment for the
# entry point. The other commands of an entry point use the same environment, so they run in this process.
FROM_A_CLEAN_ENVIRONMENT = ('account-register', 'walkthrough', 'standings-list')

# The function that each entry point of a documented command calls.
ENTRY_POINTS = {
    'positronic': positronic_main,
    'positronic/cli/examples/walkthrough.py': walkthrough.main,
    'positronic/cli/examples/nebius_competition/standings.py': standings.main,
}


# Longer than the subprocess timeout, so a slow install fails on that timeout and keeps its output.
@pytest.mark.timeout(UV_RUN_TIMEOUT_S + 60)
@pytest.mark.parametrize('name', FROM_A_CLEAN_ENVIRONMENT)
def test_a_documented_command_runs_with_nothing_installed(name: str, platform_url: str, uv: str, tmp_path: Path):
    command = DOCUMENTED_COMMANDS[name]
    # Through the resolved `uv`, so what ran is the one the fixture found rather than whatever a
    # subprocess PATH would have picked.
    result = run_from_a_clean_environment([uv, *command[1:]], platform_url=platform_url, config_dir=tmp_path)
    assert result.returncode == 0, f'{" ".join(command)} failed:\n{result.stdout}\n{result.stderr}'


@pytest.mark.parametrize('name', sorted(DOCUMENTED_COMMANDS.keys() - set(FROM_A_CLEAN_ENVIRONMENT)))
def test_a_documented_command_runs(name: str, platform_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _uv, _run, entry_point, *arguments = DOCUMENTED_COMMANDS[name]
    for key, value in platform_env(platform_url, tmp_path).items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(sys, 'argv', [entry_point, *arguments])
    try:
        ENTRY_POINTS[entry_point]()
    except SystemExit as exc:
        assert exc.code in (0, None), f'{" ".join(DOCUMENTED_COMMANDS[name])} failed: {exc.code}'


README_FILES = (REPO_ROOT / 'client' / 'README.md', REPO_ROOT / 'positronic' / 'cli' / 'examples' / 'README.md')


def cited_commands() -> set[tuple[str, ...]]:
    """Every `uv run …` line in the READMEs, as its command path and its option NAMES."""
    cited = set()
    for path in README_FILES:
        for line in path.read_text().splitlines():
            stripped = line.strip().removeprefix('$ ')
            if stripped.startswith('uv run '):
                # A placeholder may hold a space (`--alias=<display name>`), so it goes before the
                # split rather than being filtered out of the words afterwards.
                cited.add(_shape(re.sub(r'<[^>]*>', '', stripped).split()))
    return cited


def _shape(command: list[str]) -> tuple[str, ...]:
    """A command's path and the NAMES of its options, with every value dropped.

    The values differ by construction — a README carries `--id=<hex id>` where this test
    runs a real one — but the names must not, or a README could rename an option to something the
    CLI does not accept and this check would go on passing.
    """
    return tuple(token.split('=', 1)[0] for token in command)


def test_every_uv_command_the_readmes_cite_is_one_this_test_runs():
    # What is documented and what is checked drift apart silently otherwise: a command renamed in a
    # README goes on passing here under its old name, and the first person to hit it is a new user.
    run_here = {_shape(command) for command in DOCUMENTED_COMMANDS.values()}
    assert cited_commands() <= run_here, f'cited but never run: {sorted(cited_commands() - run_here)}'
