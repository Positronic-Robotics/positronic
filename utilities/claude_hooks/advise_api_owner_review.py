"""Claude Code PreToolUse hook: advise on a change that the `API owner review` check flags.

An edit of a guarded file gets the advice once per session and file. A call that opens a pull request, or marks
one ready, runs the check on `HEAD` against `origin/main` and puts its findings in front of the model. The hook reads
the check and its config from the checkout that the call works in, which can be another worktree or the target of a
`cd` in the command. The edit advice reads only the paths in `api_owner_review.toml`, so a new subclass of a guarded
root shows up at the pull request. Advisory, never a refusal: the check on GitHub is the gate.

Wired in `.claude/settings.json` (PreToolUse, matcher `Bash|Edit|Write|MultiEdit|mcp__github__.*`): reads the hook
payload on stdin and `GH_REPO` from its environment, prints JSON to stdout, exits 0. Stdlib-only, so it runs without
the project venv.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import bash_command
import github_repository
import hook_payload

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_api_owner_review as check  # noqa: E402

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_FILE = Path(check.__file__).resolve().relative_to(REPO_ROOT)
CONFIG_FILE = check.CONFIG_PATH.resolve().relative_to(REPO_ROOT)
GUIDE = 'utilities/API_OWNER_REVIEW.md'
BASE = 'origin/main'
# The hook timeout in `.claude/settings.json` is 60 s. On this repository the check takes about 20 s.
CHECK_TIMEOUT_S = 50
PULL_REQUEST_COMMANDS = (['pr', 'create'], ['pr', 'ready'])
# The git commands that move HEAD. A check before one of them reads a revision that the pull request does not open.
MOVES_HEAD = frozenset({
    'am',
    'checkout',
    'cherry-pick',
    'commit',
    'merge',
    'pull',
    'rebase',
    'reset',
    'revert',
    'switch',
})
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


def guarded_class_files(root: Path, config: check.Config) -> set[str]:
    """The module files of the guarded classes.

    A workspace member, such as `policy/`, holds its package one level down.
    """
    modules = {entry.module.replace('.', '/') for entry in config.guarded_classes}
    files = {*(f'{module}.py' for module in modules), *(f'{module}/__init__.py' for module in modules)}
    members = [manifest.parent.name for manifest in root.glob('*/pyproject.toml')]
    return files | {f'{member}/{file}' for member in members for file in files}


def checkout_of(path: Path) -> Path | None:
    """The root of the checkout that holds `path`, or None when no checkout with the check holds it."""
    directory = next(parent for parent in (path, *path.parents) if parent.is_dir())
    result = subprocess.run(
        ['git', '-C', str(directory), 'rev-parse', '--show-toplevel'], capture_output=True, text=True
    )
    if result.returncode != 0:
        return None
    root = Path(result.stdout.strip()).resolve()
    return root if (root / CHECK_FILE).is_file() else None


@dataclass(frozen=True)
class Revision:
    """The directory of a pull request call, and the revision that the pull request opens."""

    directory: Path
    head: str = 'HEAD'


@dataclass(frozen=True)
class Unchecked:
    """A call that opens a pull request in a checkout or at a revision that the hook cannot check."""

    reason: str


UNRESOLVED_DIRECTORY = Unchecked('the hook cannot tell which checkout the command runs in.')
HEAD_MOVES_FIRST = Unchecked(
    'the command moves HEAD before it opens the pull request, so the hook cannot check that revision. Run the git '
    'command and the pull request command as two tool calls.'
)
OTHER_REPOSITORY = Unchecked(
    'the call or `GH_REPO` names a repository other than `origin`, and the hook checks only the local checkout.'
)
FORK_HEAD = Unchecked('the head of the pull request is in a fork, and the hook checks only local branches.')
NAMED_PULL_REQUEST = Unchecked('the command names a pull request, and the hook checks only the current branch.')
HEAD_FLAGS = ('-H', '--head')
MCP_HEAD = 'head'


def split_flag(args: list[str], names: tuple[str, ...]) -> tuple[str | None, list[str]]:
    """The value of the first flag in `args` that has one of `names`, and `args` without that flag and its value.

    The flag has one of the forms `-H value`, `-Hvalue` or `--head=value`.
    """
    for i, arg in enumerate(args):
        if arg in names:
            return (args[i + 1] if i + 1 < len(args) else None), args[:i] + args[i + 2 :]
        name, _, value = arg.partition('=')
        if value and name in names:
            return value, args[:i] + args[i + 1 :]
        if not arg.startswith('--') and len(arg) > 2 and arg[:2] in names:
            return arg[2:], args[:i] + args[i + 1 :]
    return None, args


def head_revision(directory: Path, head: str | None) -> Revision | Unchecked:
    if head is None:
        return Revision(directory)
    return FORK_HEAD if ':' in head else Revision(directory, head)


def pull_request_target(call: bash_command.Invocation, gh_repo_values: list[str]) -> Revision | Unchecked | None:
    """The revision that a gh call opens, or None when the call is not `gh pr create` or `gh pr ready`."""
    command, args = bash_command.gh_command(call.words, depth=2)
    if command not in PULL_REQUEST_COMMANDS or not bash_command.GH_HELP_FLAGS.isdisjoint(args):
        return None
    if call.dir is None:
        return UNRESOLVED_DIRECTORY
    repo_flag, args = split_flag(args, bash_command.GH_REPO_FLAGS)
    if names_other_repository([*gh_repo_values, *filter(None, [repo_flag])], call.dir):
        return OTHER_REPOSITORY
    if command[1] == 'ready':
        return NAMED_PULL_REQUEST if any(not arg.startswith('-') for arg in args) else Revision(call.dir)
    return head_revision(call.dir, split_flag(args, HEAD_FLAGS)[0])


def origin_slug(directory: Path) -> str:
    """The `owner/repo` of the `origin` remote of `directory`, or '' when it has none."""
    result = subprocess.run(
        ['git', '-C', str(directory), 'remote', 'get-url', 'origin'], capture_output=True, text=True
    )
    return github_repository.repo_slug(result.stdout.strip()) if result.returncode == 0 else ''


def names_other_repository(gh_repo_values: list[str], directory: Path) -> bool:
    """Whether one of `gh_repo_values` names a repository other than the `origin` of `directory`."""
    if not gh_repo_values:
        return False
    origin = origin_slug(directory)
    return not origin or any(github_repository.gh_repo_slug(value) != origin for value in gh_repo_values)


def mcp_target(payload: dict) -> Revision | Unchecked:
    """The revision that a GitHub MCP call opens a pull request from."""
    arguments, directory = hook_payload.tool_input(payload), hook_payload.cwd(payload)
    slug = github_repository.mcp_slug(arguments)
    if slug and slug != origin_slug(directory):
        return OTHER_REPOSITORY
    head = arguments.get(MCP_HEAD)
    return head_revision(directory, str(head) if head else None)


def pull_request_targets(payload: dict) -> list[Revision | Unchecked]:
    """The revision of each call in the payload that opens a pull request or marks one ready."""
    if hook_payload.tool_name(payload) == MCP_CREATE_PULL_REQUEST:
        return [mcp_target(payload)]
    if hook_payload.tool_name(payload) != 'Bash':
        return []
    command = hook_payload.command(payload)
    # The hook reads each heredoc body as text, such as a pull request body. It only advises, so it can miss a
    # command substitution in an unquoted body.
    calls = bash_command.parse_invocations(
        command, hook_payload.cwd(payload), dropped_heredocs=bash_command.ANY_HEREDOC
    )
    # gh also reads `GH_REPO` from the environment of the session, which the hook inherits.
    gh_repo_values = [*filter(None, [os.environ.get(bash_command.GH_REPO_ENV)]), *bash_command.gh_repo_values(command)]
    targets: list[Revision | Unchecked] = []
    head_moves = False
    for call in calls:
        if call.kind is bash_command.Tool.GIT:
            head_moves = head_moves or bash_command.subcommand(call.words)[0] in MOVES_HEAD
        elif call.kind is bash_command.Tool.GH and (target := pull_request_target(call, gh_repo_values)) is not None:
            targets.append(HEAD_MOVES_FIRST if head_moves else target)
    return targets


def advice_marker(payload: dict, path: str) -> Path | None:
    """The file that marks the edit advice on `path` as given in the session, or None when the payload names none."""
    session = payload.get(hook_payload.SESSION_ID)
    if not isinstance(session, str) or not session:
        return None
    key = hashlib.sha256(f'{session}\0{path}'.encode()).hexdigest()
    return Path(tempfile.gettempdir()) / f'positronic-api-owner-advised-{key}'


def check_report(root: Path, head: str) -> str | None:
    """The advice from a run of the check of `root` on `head`, or None when the check finds nothing."""
    command = [sys.executable, '-I', str(root / CHECK_FILE), '--base', BASE, '--head', head]
    # The hook only advises, so a check that fails must not block the tool call. The advice tells the agent to run it.
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=CHECK_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        logger.error('API owner review hook: the check of %s did not finish in %s s', root, CHECK_TIMEOUT_S)
        return CHECK_FAILED_ADVICE.format(error=f'it did not finish in {CHECK_TIMEOUT_S} s.')
    if result.returncode == 0:
        return None
    if not result.stdout.strip():
        error = result.stderr.strip() or f'exit status {result.returncode}.'
        logger.error('API owner review hook: the check of %s failed: %s', root, error)
        return CHECK_FAILED_ADVICE.format(error=error)
    return PULL_REQUEST_ADVICE.format(report=result.stdout.strip())


def edit_advice(payload: dict, target: Path) -> str | None:
    """The advice on an edit of `target`, or None when the file is not guarded or the session had the advice."""
    root = checkout_of(target)
    if root is None:
        return None
    config = check.Config.load(root / CONFIG_FILE)
    path = target.relative_to(root).as_posix()
    if not config.is_guarded(path, added=not target.exists()) and path not in guarded_class_files(root, config):
        return None
    if (marker := advice_marker(payload, path)) is not None:
        try:
            marker.touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            return None
    return EDIT_ADVICE.format(path=path, owners=', '.join(config.owners))


def pull_request_advice(target: Revision | Unchecked) -> str | None:
    if isinstance(target, Unchecked):
        return CHECK_FAILED_ADVICE.format(error=target.reason)
    root = checkout_of(target.directory)
    return None if root is None else check_report(root, target.head)


def advice(payload: dict) -> str | None:
    if targets := pull_request_targets(payload):
        texts = [text for target in dict.fromkeys(targets) if (text := pull_request_advice(target))]
        return '\n\n'.join(texts) or None
    if hook_payload.tool_name(payload) not in EDIT_TOOLS or not hook_payload.target_path(payload):
        return None
    return edit_advice(payload, (hook_payload.cwd(payload) / hook_payload.target_path(payload)).resolve())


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
