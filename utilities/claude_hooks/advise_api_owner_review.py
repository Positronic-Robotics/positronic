"""Claude Code PreToolUse hook: advise on a change that the `API owner review` check flags.

An edit of a guarded file gets the advice once per session and file. A call that opens a pull request, or marks
one ready, runs the check on `HEAD` against `origin/main` and puts its findings in front of the model. The edit
advice reads only the paths in `api_owner_review.toml`, so a new subclass of a guarded root shows up at the pull
request. Advisory, never a refusal: the check on GitHub is the gate.

Wired in `.claude/settings.json` (PreToolUse, matcher `Bash|Edit|Write|MultiEdit|mcp__github__.*`): reads the hook
payload on stdin, prints JSON to stdout, exits 0. Stdlib-only, so it runs without the project venv.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import hook_payload

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_api_owner_review as check  # noqa: E402

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_SCRIPT = Path(check.__file__).resolve()
GUIDE = 'utilities/API_OWNER_REVIEW.md'
BASE = 'origin/main'
# The hook timeout in `.claude/settings.json` is 60 s. On this repository the check takes about 20 s.
CHECK_TIMEOUT_S = 50
OPENS_PULL_REQUEST = re.compile(r'\bgh\s+pr\s+(create|ready)\b')
MCP_CREATE_PULL_REQUEST = 'mcp__github__create_pull_request'
EDIT_TOOLS = frozenset({'Edit', 'MultiEdit', 'Write'})

EDIT_ADVICE = (
    '`{path}` holds an API that the API owner guards (`' + GUIDE + '`). A change to it needs an approval from '
    '{owners}. Read `' + GUIDE + '` before you change it. Change a guarded API only when the current API cannot '
    'solve the problem. Add no class, method, field or parameter that an existing one can carry. Get the agreement '
    'of the API owner to the problem and the planned change before you write it.'
)
PULL_REQUEST_ADVICE = (
    'The `API owner review` check finds changes on this branch that need an approval from an API owner. Before you '
    'open the pull request, do these steps for each finding:\n'
    '1. Remove the change if an existing API can do the work.\n'
    '2. Check each change that stays against `' + GUIDE + '`.\n'
    '3. In the pull request body, write the problem that the change solves and why the current API cannot solve it.'
    '\n\nThe check reports:\n\n{report}'
)
CHECK_FAILED_ADVICE = (
    'The `API owner review` check did not give a result: {error}\nRun it before you open the pull request: '
    '`python3 utilities/check_api_owner_review.py --base ' + BASE + ' --head HEAD`.'
)


def guarded_class_files(config: check.Config) -> set[str]:
    """The module files of the guarded classes."""
    modules = {entry.module.replace('.', '/') for entry in config.guarded_classes}
    return {*(f'{module}.py' for module in modules), *(f'{module}/__init__.py' for module in modules)}


def guarded_file(payload: dict, config: check.Config) -> str | None:
    """The repository path of the guarded file that a tool call targets, or None."""
    if not hook_payload.target_path(payload):
        return None
    target = (Path(payload.get(hook_payload.CWD) or Path.cwd()) / hook_payload.target_path(payload)).resolve()
    if not target.is_relative_to(REPO_ROOT):
        return None
    path = target.relative_to(REPO_ROOT).as_posix()
    return path if config.is_guarded(path) or path in guarded_class_files(config) else None


def opens_pull_request(payload: dict) -> bool:
    if hook_payload.tool_name(payload) == 'Bash':
        return OPENS_PULL_REQUEST.search(hook_payload.command(payload)) is not None
    return hook_payload.tool_name(payload) == MCP_CREATE_PULL_REQUEST


def advice_marker(payload: dict, path: str) -> Path | None:
    """The file that marks the edit advice on `path` as given in the session, or None when the payload names none."""
    session = payload.get(hook_payload.SESSION_ID)
    if not isinstance(session, str) or not session:
        return None
    key = hashlib.sha256(f'{session}\0{path}'.encode()).hexdigest()
    return Path(tempfile.gettempdir()) / f'positronic-api-owner-advised-{key}'


def check_report() -> str | None:
    """The advice from a run of the check on `HEAD`, or None when the check finds nothing."""
    command = [sys.executable, '-I', str(CHECK_SCRIPT), '--base', BASE, '--head', 'HEAD']
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=CHECK_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return CHECK_FAILED_ADVICE.format(error=f'it did not finish in {CHECK_TIMEOUT_S} s.')
    if result.returncode == 0:
        return None
    if not result.stdout.strip():
        return CHECK_FAILED_ADVICE.format(error=result.stderr.strip() or f'exit status {result.returncode}.')
    return PULL_REQUEST_ADVICE.format(report=result.stdout.strip())


def advice(payload: dict) -> str | None:
    if opens_pull_request(payload):
        return check_report()
    if hook_payload.tool_name(payload) not in EDIT_TOOLS:
        return None
    config = check.Config.load(check.CONFIG_PATH)
    path = guarded_file(payload, config)
    if path is None:
        return None
    if (marker := advice_marker(payload, path)) is not None:
        try:
            marker.touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            return None
    return EDIT_ADVICE.format(path=path, owners=', '.join(config.owners))


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        # The hook only advises, so a payload it cannot read must not block the tool call.
        logger.error('API owner review hook: the payload is not JSON: %s', error)
        return 0
    if isinstance(payload, dict) and (text := advice(payload)):
        print(json.dumps(hook_payload.additional_context(text, hook_payload.PRE_TOOL_USE)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
