"""Drive one private run from registration to its score, against any platform.

    uv run positronic/cli/examples/walkthrough.py --eval=<name> --policy-image=<reference> --org=<org>

`uv run` builds the environment this needs from the checkout, so nothing has to be installed first.
The credential is read from the environment rather than taken as an argument: a command line is
readable by every process on the box and lands in shell history.

`--eval` names the eval to run, and `--org` the organization that the run is for. The platform owns
the list of evals: `positronic eval catalog` prints it. A name the platform does not offer is refused,
and the refusal names the evals on offer.

The key comes from POSITRONIC_PLATFORM_API_KEY, else from the record `positronic account register` saves.
With no key, the script registers with the token in POSITRONIC_PLATFORM_CREDENTIAL, which the platform's identity
provider must have minted for the platform's own client.

Every call goes through `PlatformClient`, so each response is a typed model rather than a dict. The
same flow from the command line is `positronic account register`, `positronic eval run` and
`positronic eval status`.
"""

from __future__ import annotations

import argparse
import os
import time

from platform_client.client import API_KEY_ENV, CREDENTIAL_ENV, PlatformClient
from platform_client.config import REGISTER_COMMAND, api_key_from, platform_url_from, record_if_needed
from platform_client.enums import NO_RESULT_STATUSES, TERMINAL_STATUSES
from platform_client.errors import PlatformError
from platform_client.eval_plan import EvalPlan, plan_of_image
from platform_client.ids import OrgSlug, SubmissionId
from platform_client.policy_images import PolicyImage
from platform_client.requests import RegisterRequest
from platform_client.responses import ErroredSubmissionView, FinishedSubmissionView, SubmissionView
from positronic_evals.evals import EvalRef


def authenticate(client: PlatformClient, *, credential: str, alias: str) -> None:
    """Leave the client holding a usable key, in one registration.

    `register` keeps whatever key it is given. A key's plaintext is stored only as a hash, so only a
    rotate gives an existing account a key, and a rotate of a new identity creates its account. A
    WorkOS token registers once, so one call is all a token allows.
    """
    request = RegisterRequest(credential=credential, alias=alias, rotate=True)
    registration = client.register(request, timeout=client.register_timeout())
    print(f'   user {registration.user_id} ({registration.key_status.name})')
    assert client.api_key is not None, f'expected a key after {registration.key_status.name}'


def poll_until_terminal(
    client: PlatformClient, submission_id: SubmissionId, *, timeout_s: float, poll_s: float = 0.2
) -> SubmissionView:
    """Poll one submission to a terminal status, printing each distinct status on the way."""
    deadline = time.monotonic() + timeout_s
    seen: list[str] = []
    while time.monotonic() < deadline:
        view = client.get_submission(submission_id)
        if not seen or seen[-1] != view.status.name:
            seen.append(view.status.name)
            print(f'   status: {view.status.name}')
        if view.status in TERMINAL_STATUSES:
            return view
        time.sleep(poll_s)
    raise TimeoutError(f'submission {submission_id} never reached a terminal status (saw {seen})')


def print_quota(client: PlatformClient) -> None:
    """What the caller's plan allows, and what is left of it right now."""
    me = client.me()
    print(f'   {me.tenant} on {me.plan}')
    for limit in me.quota:
        remaining, allowed = limit.remaining / limit.scale, limit.limit / limit.scale
        print(f'   {limit.key} ({limit.window}): {remaining:g} of {allowed:g} {limit.unit} left')


def walkthrough(
    client: PlatformClient, *, credential: str | None, alias: str, plan: EvalPlan, timeout_s: float
) -> None:
    print('1. register')
    if client.api_key is not None:
        print(f'   key from {API_KEY_ENV}; nothing to register')
    elif credential is not None:
        authenticate(client, credential=credential, alias=alias)
    else:
        raise SystemExit(f'   no API key: set {API_KEY_ENV}, or run `{REGISTER_COMMAND}`')

    print('2. submit')
    # The eval is the whole of the choice: it names the embodiment its tasks run on, and asking for
    # one the platform does not offer comes back with the names it does, under `PlatformError.evals`.
    submission = client.create_submission(plan)
    print(f'   submission {submission.submission_id} ({submission.status.name})')
    if submission.status in NO_RESULT_STATUSES:
        reason = submission.reason_code.name if submission.reason_code else submission.status.name
        raise SystemExit(f'   terminal at the door: {reason}')

    print('3. quota')
    print_quota(client)

    print('4. poll until terminal')
    view = poll_until_terminal(client, submission.submission_id, timeout_s=timeout_s)
    if isinstance(view, ErroredSubmissionView):
        raise SystemExit(f'   failed: {view.reason_code.name if view.reason_code else "unknown"} — {view.reason}')
    # A terminal view that is not finished carries no result, so there is no score to report.
    if not isinstance(view, FinishedSubmissionView):
        raise SystemExit(f'   {view.status.name}, with no result to read')
    print(f'   primary {view.scores.primary}')
    print(f'   result  {view.artifacts.result}')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--platform-url', default=None, help='a platform other than the default one')
    parser.add_argument('--alias', default='demo', help='the name a leaderboard displays you by')
    parser.add_argument('--eval', required=True, help='the eval to run; `positronic eval catalog` lists them')
    parser.add_argument('--policy-image', required=True, help='the image the platform pulls and runs')
    parser.add_argument('--org', required=True, help='the organization that the run is for')
    parser.add_argument('--timeout', type=float, default=60.0, help='seconds to wait for a terminal status')
    args = parser.parse_args(argv)
    # Every value the wire types refuse — a name, a reference, an org, a platform URL — is refused here,
    # before any request.
    try:
        plan = plan_of_image(PolicyImage(args.policy_image), EvalRef(args.eval), org=OrgSlug(args.org))
        record = record_if_needed(os.environ, args.platform_url, key_required=True)
        client = PlatformClient(
            platform_url_from(os.environ, args.platform_url, record), api_key=api_key_from(os.environ, record)
        )
    except ValueError as exc:
        parser.error(str(exc))

    with client:
        try:
            walkthrough(
                client,
                credential=os.environ.get(CREDENTIAL_ENV) or None,
                alias=args.alias,
                plan=plan,
                timeout_s=args.timeout,
            )
        except PlatformError as exc:
            offered = f'\nevals on offer: {", ".join(exc.evals)}' if exc.evals is not None else ''
            raise SystemExit(f'{exc.code.name}: {exc.message}{offered}') from exc


if __name__ == '__main__':
    main()
