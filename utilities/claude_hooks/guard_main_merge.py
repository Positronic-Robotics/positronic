#!/usr/bin/env python3
"""Claude Code PreToolUse hook guarding this repo's `main` from the agent's Bash tool and the GitHub MCP.

Blocks history-rewriting `git commit --amend`, merges / integrating pulls / direct pushes to
`main`, and `gh pr merge`. Amend rewrites history — create a new commit instead. Integrating
into main requires an explicit human/operator command run outside the agent's Bash tool, or a
receipt a human wrote from chat authorizing one named pull request (see `consume_merge_allow`). A merge
needs a receipt for each pull request it takes (see `merged_along_with`).

A GitHub MCP call that merges a pull request answers to the same receipt, and one that commits onto
`main` is refused (`analyze_mcp`).

A merge in another repository is allowed in one exact form (`exact_form_repository` in `analyze`): that
repository keeps its own merge contract. Every other form stays guarded.

Scope: the git-command guards apply only to invocations that operate on THIS repo — same
`origin` as the session's project repo, which covers clones and worktrees. A `git -C <dir> …`
or `cd <dir> && git …` targeting a different repo (a deploy clone with its own push contract)
is exempt, unless the push destination itself names the guarded repo. Anything unresolvable —
an unexpanded `$dir`, `cd -`, a `cd` inside `( … )` / `{ … }` / a substitution, a dir with no
origin — stays guarded: fail toward blocking.

Wired in `.claude/settings.json` (PreToolUse, matcher `Bash|mcp__github__.*`): reads the hook
payload on stdin, exits 2 with a message on stderr to block, 0 to allow. Stdlib-only so it runs
without the project venv.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import hook_payload

DENY_TAIL = (
    ' Merging to main requires a PR and an explicit human/operator command — a named human must run the merge'
    ' themselves (e.g. via the `!` prefix or their own shell).'
)
MERGE_ESCAPE = (
    ' A named human can authorize THIS ONE merge from chat with `!allow_merge <pr>`, which the merge then spends.'
)
UNNUMBERED_MSG = (
    'BLOCKED: name the pull request to merge (`gh pr merge <number>`) — an authorization names one pull'
    ' request, so a merge that names none can never match it.'
)
MULTIPLE_MERGES_MSG = (
    'BLOCKED: merge one pull request per command — an authorization names one, and a command'
    ' merging several would have to spend the first before knowing the rest are allowed.'
)
MERGE_SUBSTITUTION_MSG = (
    'BLOCKED: a merge in a command carrying a command substitution cannot be verified — the'
    ' substitution decides at runtime what is merged, and where.'
)
MERGE_EXPANSION_MSG = (
    'BLOCKED: a merge whose words the shell expands cannot be verified — the expansion is split'
    ' into further arguments, which can select a repository the authorization never named.'
)
AMEND_MSG = 'BLOCKED: Never amend commits, create new ones instead.'
GH_MERGE_MSG = 'BLOCKED: gh pr merge is not allowed.' + DENY_TAIL + MERGE_ESCAPE
OTHER_REPOSITORY_MERGE_MSG = (
    'BLOCKED: this merge is in another repository, `{repo}`. The guard lets it run in one exact form only.'
    ' Run `{form}` alone in its own Bash call, with nothing beside it but `cd`. The form can add one merge'
    ' method, `--delete-branch`, `--subject`, `--body`, `--body-file`, `--match-head-commit` and a'
    ' `GH_TOKEN=$(cat <file>)` prefix. This merge needs no authorization from chat.'
)
OTHER_REPOSITORY_FLAGS_MSG = (
    'BLOCKED: this merge is in another repository, `{repo}`. The guard lets it run in one exact form only:'
    ' `gh pr merge {number} -R {repo}`, alone in its own Bash call, with one merge method and each of'
    ' `--delete-branch`, `--subject`, `--body`, `--body-file` and `--match-head-commit` at most once.'
    ' The exact form cannot keep {flags} of this command, and a merge without them can differ from what the command'
    ' asks, so the guard names no form for it. Choose the flags the merge needs from that list, then run it.'
    ' This merge needs no authorization from chat.'
)
OTHER_REPOSITORY_AUTO_MERGE_MSG = (
    'BLOCKED: this command is in another repository, `{repo}`, and `{flag}` makes it set or clear auto-merge'
    ' instead of merging now. The guard lets a command there run in one exact form only, which merges at once and'
    ' takes neither `--auto` nor `--disable-auto`, so no form of this command passes. Set or clear auto-merge on'
    ' the pull request page on GitHub.'
)
# The denials of a merge the guard blocks without reading a receipt: each names the change after which one applies.
RECEIPT_FORM = (
    ' A `!allow_merge {number}` receipt applies only to `gh pr merge {number}`, with the flags it already has, run'
    ' in a checkout of `{guarded}` or with `-R {guarded}`, alone in its Bash call. It does not unblock this command'
    ' as written.'
)
GH_REPO_ENV_MERGE_MSG = (
    'BLOCKED: `GH_REPO` is set in the environment, so gh can merge in a repository the command does not name.'
    ' Unset `GH_REPO` in the environment the session starts from.' + RECEIPT_FORM
)
GH_REPO_ASSIGNMENT_MERGE_MSG = (
    'BLOCKED: the command sets `GH_REPO`, which can select a repository the command does not name.'
    ' Remove the `GH_REPO` assignment.' + RECEIPT_FORM
)
DIRECTORY_MERGE_MSG = (
    'BLOCKED: the guard cannot read the repository of the directory the merge runs in. Run the merge from a'
    ' checkout of `{guarded}`, with no `cd` the guard cannot follow, or add `-R {guarded}`.' + RECEIPT_FORM
)
REPOSITORY_SPELLING_MERGE_MSG = (
    'BLOCKED: `-R {repo}` is not a plain `owner/repo`, and a receipt matches only the plain name.'
    ' Write `-R {guarded}` for this repository, or the plain `owner/repo` of another one.' + RECEIPT_FORM
)
OLD_NAME_MERGE_MSG = (
    'BLOCKED: GitHub names `{repo}` as this repository, and a receipt matches only the name this checkout'
    ' gives it. Write `-R {guarded}`.' + RECEIPT_FORM
)
UNGUARDED_MERGE_MSG = (
    "BLOCKED: the guard cannot read the `origin` of this session's project, so it cannot tell which repository it"
    ' guards, and no receipt applies. Start the session in a checkout whose `origin` names its GitHub repository.'
)
MCP_RECEIPT_FORM = (
    ' A `!allow_merge {number}` receipt applies only to a call that names `owner` and `repo` as `{guarded}`.'
    ' It does not unblock this call as written.'
)
MCP_NO_REPOSITORY_MERGE_MSG = (
    'BLOCKED: {tool} names no repository. Pass `owner` and `repo` as `{guarded}`.' + MCP_RECEIPT_FORM
)
MCP_OLD_NAME_MERGE_MSG = (
    'BLOCKED: GitHub names `{repo}` as this repository, and a receipt matches only the name this checkout gives it.'
    ' Pass `owner` and `repo` as `{guarded}`.' + MCP_RECEIPT_FORM
)
MCP_MERGE_MSG = 'BLOCKED: {tool} is not allowed.' + DENY_TAIL + MERGE_ESCAPE
MCP_UNNUMBERED_MSG = (
    'BLOCKED: {tool} names no pull request — an authorization names one pull request, so a merge'
    ' that names none can never match it.'
)
MCP_BRANCH_WRITE_MSG = (
    'BLOCKED: {tool} commits straight onto `{branch}` of this repository. Put the change on a'
    ' branch of its own and open a pull request.'
)
MCP_UPDATE_BRANCH_MSG = (
    'BLOCKED: {tool} merges the base of a pull request into its head, which can be `{branch}`.'
    ' Rebase the branch in a worktree and push it instead.'
)
MCP_UNREADABLE_MSG = (
    'BLOCKED: this GitHub MCP call could not be read, so the guard cannot tell whether it merges.'
    ' Run the merge as `gh pr merge <number>` in Bash instead, where the command is read and a'
    ' `!allow_merge <pr>` receipt applies.'
)
STACKED_MERGE_MSG = (
    'BLOCKED: #{number} is in a GitHub stack, so its merge also merges {below}. A named human authorizes each'
    ' pull request the merge takes from chat with `!allow_merge <pr>`. Not authorized: {missing}.'
)
MERGE_NOT_ALONE_MSG = (
    'BLOCKED: run `gh pr merge` alone in its Bash call, with nothing beside it but `cd`. The guard'
    ' reads the stack before the call runs, and another command in the call can change the stack'
    ' before the merge does.'
)
STACK_LOOKUP_MSG = (
    'BLOCKED: the guard cannot tell which pull requests the merge of #{number} takes: {reason}.'
    ' Get the stack from GitHub before you try the merge again.'
)

# git global options that consume the following argument in their space-separated form
GIT_ARG_OPTS = {'-C', '-c', '--namespace', '--git-dir', '--work-tree', '--super-prefix', '--exec-path'}
# git-push options that consume the following argument in their space-separated form
PUSH_ARG_OPTS = {'--receive-pack', '--exec', '--push-option', '-o'}
BOUNDARY_TOKENS = {';', '&', '|', '&&', '||'}
GROUP_TOKENS = {'(', ')', '{', '}'}
# git global options that redirect it onto ANOTHER repo than cwd/-C imply; resolving them is more
# trouble than it's worth, so their presence poisons the invocation's dir (fail closed).
GIT_DIR_REDIRECT_OPTS = ('--git-dir', '--work-tree', '--namespace')
# Sentinel for a command-substitution word (`` `…` ``): its runtime value is unknown, so it
# poisons whatever it appears in — a cd's target, a push's refspec.
SUBST = '\x00subst'

GUARDED_BRANCH = 'main'

# A word that names the guarded branch as a push target or checkout target: `main`, `+main`,
# `HEAD:main`, `origin/main`, `main:other` — but not `mainline` or `feature/main2`.
MAIN_REF_RE = re.compile(rf'(^|[:/+]){re.escape(GUARDED_BRANCH)}(?![\w/\-])')

# gh's own name for the variable that selects a repository, read from the command and from the
# environment — two places that have to agree with gh and with each other.
GH_REPO_ENV = 'GH_REPO'

# A heredoc opener whose delimiter is QUOTED — `<<'EOF'`, `<<"EOF"`, `<<-'EOF'`. The quoting is
# what makes the body inert: it suppresses every expansion, so the text cannot execute.
HEREDOC_QUOTED_RE = re.compile(r"""<<(-?)\s*(['"])(\w+)\2""")


def repo_slug(url: str) -> str:
    """owner/repo from a remote URL, ssh or https form; empty when there is none.

    GitHub owner/repo are case-insensitive, so the slug is casefolded — two clones of the same
    repo whose remotes differ only in casing must compare equal.
    """
    url = re.sub(r'\.git/?$', '', url or '')
    m = re.search(r'[:/]([^/:]+/[^/:]+)$', url)
    return m.group(1).casefold() if m else ''


class GitInfo:
    """Read-only git state queries, faked in tests."""

    def _run(self, dirpath: str, *args: str) -> str:
        try:
            r = subprocess.run(['git', '-C', dirpath, *args], capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return ''
        return r.stdout.strip() if r.returncode == 0 else ''

    def branch(self, dirpath: str) -> str:
        return self._run(dirpath, 'branch', '--show-current')

    def remote_url(self, dirpath: str, name: str) -> str:
        return self._run(dirpath, 'remote', 'get-url', name)

    def origin_url(self, dirpath: str) -> str:
        return self.remote_url(dirpath, 'origin')

    def config(self, dirpath: str, key: str) -> str:
        return self._run(dirpath, 'config', '--get', key)


@dataclass
class Invocation:
    kind: str  # 'git' | 'gh'
    words: list[str]  # tokens after the git/gh word
    dir: str | None  # effective working dir; None = unresolvable -> guarded


def _expand(path: str) -> str:
    return os.path.expanduser(path) if path.startswith('~') else path


def _cd_target(args: list[str], cur: str | None, path_exists) -> str | None:
    """Dir after a `cd …` segment. `cd -`, flags, unexpanded variables, and targets that do not
    exist all -> None (guarded): a failed `cd` leaves the shell in the ORIGINAL dir, so a later
    command runs there, not at the missing target."""
    if not args:
        return os.path.expanduser('~')
    target = args[0]
    if target.startswith('-') or '$' in target or '`' in target:
        return None
    target = _expand(target)
    if not os.path.isabs(target):
        if cur is None:
            return None
        target = os.path.join(cur, target)
    return target if path_exists(target) else None


def _apply_dash_c(words: list[str], base: str | None) -> str | None:
    """Apply `-C` values the way git composes them (a relative -C chains onto the previous).

    `--git-dir` / `--work-tree` / `--namespace` redirect git onto a different repo than cwd
    implies; rather than resolve them, their presence poisons the dir so the invocation is
    guarded regardless of where it was launched.
    """
    i = 0
    while i < len(words):
        w = words[i]
        if w in GIT_DIR_REDIRECT_OPTS or w.startswith(tuple(o + '=' for o in GIT_DIR_REDIRECT_OPTS)):
            return None
        if w == '-C':
            if i + 1 >= len(words) or '$' in words[i + 1] or words[i + 1] == SUBST:
                return None
            val = _expand(words[i + 1])
            if os.path.isabs(val):
                base = val
            elif base is not None:
                base = os.path.join(base, val)
            i += 2
            continue
        i += 1
    return base


def _strip_heredoc_bodies(cmd: str) -> str:
    """`cmd` with the bodies of quoted-delimiter heredocs removed.

    A heredoc body is stdin DATA, never command words — but the tokenizer reads it as words
    anyway, so a single apostrophe in a commit message ("don't") leaves the whole command
    unparseable and every invocation in it falls back to guarded. That refused pushes to
    entirely different repos.

    Dropping the body loses nothing analyzable, because a QUOTED delimiter suppresses every
    expansion: the text reaches the command literally and cannot execute, so a backtick in such
    a body is prose rather than a substitution. Unquoted `<<EOF` is deliberately left in place —
    its body DOES expand `$(…)`, so it keeps failing closed.
    """
    lines = cmd.split('\n')
    kept: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        kept.append(line)
        i += 1
        for dash, _quote, delim in HEREDOC_QUOTED_RE.findall(line):
            while i < len(lines):
                # `<<-` lets the terminator be indented with tabs.
                terminator = lines[i].lstrip('\t') if dash else lines[i]
                i += 1
                if terminator == delim:
                    break
    return '\n'.join(kept)


def _segments(cmd: str) -> list[list[str]]:
    """Quote-aware token lists for each simple-command segment, with `<group>` marker segments.

    Splits on ; & | && || and on newlines between tokens. Grouping tokens ( ) { } become
    `['<group>']` markers — a `cd` inside a subshell may not apply to later segments, so the
    walker poisons its dir tracking there. A word carrying a backtick command substitution is
    replaced in place by the SUBST sentinel (its runtime value is unknown). Raises ValueError
    on unbalanced quoting.
    """
    lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    segments: list[list[str]] = [[]]
    prev_lineno = lex.lineno
    while True:
        tok = lex.get_token()
        if tok is None:
            break
        if lex.lineno != prev_lineno:
            # A lineno bump larger than the newlines inside the token itself means a newline
            # separated this token from the previous one — a segment boundary.
            if lex.lineno - prev_lineno > tok.count('\n'):
                segments.append([])
            prev_lineno = lex.lineno
        if tok in BOUNDARY_TOKENS:
            segments.append([])
        elif tok in GROUP_TOKENS:
            segments.append(['<group>'])
            segments.append([])
        else:
            segments[-1].append(SUBST if '`' in tok else tok)
    return [s for s in segments if s]


def _substitution_bodies(cmd: str) -> list[str]:  # noqa: C901
    """Bodies of the command substitutions in `cmd` — backtick `` `…` `` and `$(…)`.

    Bash runs these in a subshell (same cwd) BEFORE the outer command, so an embedded
    `` `git commit --amend` `` must be analyzed in its own right. Single-quoted regions
    suppress substitution and are skipped; double quotes do not. Best-effort scanner; an
    unbalanced construct simply yields nothing for that span (the outer SUBST poisoning still
    fails closed).
    """
    bodies: list[str] = []
    i, n, quote = 0, len(cmd), None
    while i < n:
        c = cmd[i]
        if quote == "'":
            quote = None if c == "'" else quote
            i += 1
            continue
        if c == '\\':
            i += 2
            continue
        if c == "'":
            quote = "'"
        elif c == '"':
            quote = None if quote == '"' else '"'
        elif c == '`':
            j = cmd.find('`', i + 1)
            if j == -1:
                break
            bodies.append(cmd[i + 1 : j])
            i = j + 1
            continue
        elif c == '$' and i + 1 < n and cmd[i + 1] == '(':
            depth, k = 1, i + 2
            while k < n and depth:
                depth += {'(': 1, ')': -1}.get(cmd[k], 0)
                k += 1
            if depth == 0:
                bodies.append(cmd[i + 2 : k - 1])
                i = k
                continue
        i += 1
    return bodies


def _find_tool(seg: list[str]) -> tuple[int, str | None]:
    """First token in `seg` that invokes git/gh, matched by BASENAME so a path-qualified form
    (`/usr/bin/git`, `sudo … git`) is recognized. Returns (index, 'git'|'gh') or (-1, None)."""
    for i, tok in enumerate(seg):
        if tok in ('<group>', SUBST):
            continue
        if os.path.basename(tok) in ('git', 'gh'):
            return i, os.path.basename(tok)
    return -1, None


def _parse_lossy(cmd: str) -> list[Invocation]:
    """Fallback for unparseable quoting (e.g. a heredoc body with a stray apostrophe).

    Coarse operator-split scan; every invocation gets a None dir, so it stays guarded.
    """
    invs = []
    for chunk in re.split(r'[;&|\n]+', cmd):
        m = re.search(r'(?:^|[^\w-])(?:\S*/)?(git|gh)\s+(\S.*)', chunk)
        if m:
            invs.append(Invocation(m.group(1), m.group(2).split(), None))
    return invs


def parse_invocations(cmd: str, cwd: str, path_exists=os.path.isdir) -> list[Invocation]:
    cmd = _strip_heredoc_bodies(cmd)
    try:
        segments = _segments(cmd)
    except ValueError:
        return _parse_lossy(cmd)
    invs = []
    cur: str | None = cwd
    for seg in segments:
        if seg == ['<group>']:
            # A subshell / brace group breaks the linear cd model: `cd /a && (cd /b && git push)`
            # runs the push from /b, not /a. Poison the tracked dir; an absolute -C or a later
            # plain absolute cd re-establishes certainty.
            cur = None
            continue
        has_subst = SUBST in seg
        if os.path.basename(seg[0]) == 'cd':
            # A cd whose target is a command substitution goes to an unknown dir.
            cur = None if has_subst else _cd_target(seg[1:], cur, path_exists)
            continue
        idx, kind = _find_tool(seg)
        if kind:
            words = seg[idx + 1 :]
            invs.append(Invocation(kind, words, _apply_dash_c(words, cur) if kind == 'git' else cur))
        if has_subst:
            # A command substitution anywhere in this segment may have changed the dir for the
            # segments that follow.
            cur = None
    return invs


def subcommand(words: list[str]) -> tuple[str, list[str]]:
    """The invocation's real subcommand (skipping git's global options) and the words after it."""
    i = 0
    while i < len(words):
        w = words[i]
        if w in GIT_ARG_OPTS:
            i += 2
            continue
        if w.startswith('-'):
            i += 1
            continue
        w = re.sub(r'[)}].*$', '', w)  # lossy parses can leave a closing delimiter glued on
        if w:
            return w, words[i + 1 :]
        i += 1
    return '', []


MERGE_ALLOW_DIR = Path('/var/lib/relay/merge_allows')
# Where an honoured receipt is recorded so it cannot serve a second merge. Separate from the
# receipts because that directory is root-only-writable and this hook does not run as root.
MERGE_SPENT_DIR = Path.home() / '.local' / 'state' / 'relay' / 'merge_allows_spent'
# The receipt is written by `listen_chat_receiver/relay/merge_allow.py` in the `os` repository,
# which cannot import from here and is imported by nothing here — so the file layout is the whole
# of the contract, and it is named once on each side rather than spelled out at every use.
RECEIPT_NAME = 'pr{number}.json'
RECEIPT_NUMBER = 'number'
RECEIPT_REPO = 'repo'
RECEIPT_ISSUED_AT = 'issued_at'
RECEIPT_TTL_S = 'ttl_s'
# Distinct per authorization, which is what a spend mark names. A receipt without one is refused:
# without it the mark would have to key on something that is not an identity, and a second
# authorization sharing that value would be read as already spent.
RECEIPT_ID = 'id'


def _written_by_root(path: Path, directory: Path) -> bool:
    """Whether only root could have put `path` where it is.

    Ownership is the provenance check, so it has to cover the directory too: a file root owns
    inside a directory anyone may write is a file anyone may replace.
    """
    try:
        file_stat, dir_stat = path.stat(), directory.stat()
    except OSError:
        return False
    return file_stat.st_uid == 0 and dir_stat.st_uid == 0 and not dir_stat.st_mode & 0o022


def _honoured_receipt_id(number: int, guarded_slug: str, directory: Path, now: float | None) -> str | None:
    """The id of a live receipt a human wrote for this pull request, or None."""
    path = directory / RECEIPT_NAME.format(number=number)
    if not _written_by_root(path, directory):
        return None
    try:
        receipt = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if receipt.get(RECEIPT_NUMBER) != number:
        return None
    repo = str(receipt.get(RECEIPT_REPO) or '').casefold()
    slug = guarded_slug.casefold()
    if repo and repo != slug and repo != slug.rpartition('/')[2]:
        return None
    issued_at, ttl = receipt.get(RECEIPT_ISSUED_AT, 0), receipt.get(RECEIPT_TTL_S, 0)
    if (now if now is not None else time.time()) - issued_at >= ttl:
        return None
    identifier = str(receipt.get(RECEIPT_ID) or '')
    if not re.fullmatch(r'\w{4,64}', identifier):
        return None
    return identifier


def merge_authorized(
    number: int,
    guarded_slug: str,
    directory: Path = MERGE_ALLOW_DIR,
    spent_dir: Path = MERGE_SPENT_DIR,
    now: float | None = None,
) -> bool:
    """Whether a human has authorized merging this pull request, without spending the authorization."""
    identifier = _honoured_receipt_id(number, guarded_slug, directory, now)
    return identifier is not None and not (spent_dir / f'pr{number}-{identifier}').exists()


def consume_merge_allow(
    number: int,
    guarded_slug: str,
    directory: Path = MERGE_ALLOW_DIR,
    spent_dir: Path = MERGE_SPENT_DIR,
    now: float | None = None,
) -> bool:
    """Whether a human has authorized merging this pull request, spending the authorization.

    The relay writes the receipt as root when a whitelisted human types `!allow_merge` in chat,
    and refuses to write one for an injected message. A receipt cannot be forged without root,
    since only root may write into the receipt directory; and it serves one merge, since
    honouring it records a spend mark this process owns. Neither property holds against root,
    which any process on this host can reach through the account's sudo.

    An empty repo in the receipt names only a number, which resolves against the guarded
    repository.
    """
    identifier = _honoured_receipt_id(number, guarded_slug, directory, now)
    if identifier is None:
        return False
    spent = spent_dir / f'pr{number}-{identifier}'
    spent_dir.mkdir(parents=True, exist_ok=True)
    try:
        # Exclusive create, so two hooks racing the same receipt cannot both find it unspent.
        os.close(os.open(spent, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        return False
    return True


# The whole stack lookup, every `gh api` call together, finishes inside the hook's own timeout in
# `.claude/settings.json`: a hook killed at its deadline returns no verdict.
STACK_LOOKUP_BUDGET_S = 25


class StackLookupError(RuntimeError):
    """What a merge takes is unknown: the GitHub stack of its pull request cannot be read."""


def _gh_json(path: str, deadline: float):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise StackLookupError(f'`gh api {path}` did not run: the stack lookup ran out of time')
    try:
        done = subprocess.run(['gh', 'api', path], capture_output=True, text=True, timeout=remaining)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise StackLookupError(f'`gh api {path}` did not run: {e}') from None
    if done.returncode != 0:
        raise StackLookupError(f'`gh api {path}` failed: {done.stderr.strip()[:300]}')
    try:
        return json.loads(done.stdout)
    except json.JSONDecodeError as e:
        raise StackLookupError(f'`gh api {path}` returned no JSON: {e}') from None


def merged_along_with(number: int, guarded_slug: str, gh_json=_gh_json) -> list[int]:
    """The open pull requests that a merge of `number` also merges, bottom of the stack first.

    GitHub merges a pull request in a stack together with every open one below it. The stack
    order comes from the chain of base refs: the stack API does not state the order of its members.
    """
    deadline = time.monotonic() + STACK_LOOKUP_BUDGET_S
    stacks = gh_json(f'repos/{guarded_slug}/stacks?pull_request={number}', deadline)
    if not stacks:
        return []
    try:
        stack = stacks[0]
        head_of = {pr['number']: pr['head']['ref'] for pr in stack['pull_requests'] if pr['state'] == 'open'}
        number_on_base = {gh_json(f'repos/{guarded_slug}/pulls/{n}', deadline)['base']['ref']: n for n in head_of}
        ref = stack['base']['ref']
    except (KeyError, TypeError, IndexError) as e:
        raise StackLookupError(f'the stack of #{number} has an unexpected shape: {e!r}') from None
    chain = []
    while ref in number_on_base and len(chain) < len(head_of):
        chain.append(number_on_base[ref])
        ref = head_of[chain[-1]]
    if number not in chain:
        raise StackLookupError(f'the open pull requests of the stack of #{number} do not form one chain from its base')
    return chain[: chain.index(number)]


# Each lookup of a repository's name. A merge makes two, which together stay inside the hook timeout.
REPOSITORY_LOOKUP_BUDGET_S = 10


class RepositoryLookupError(RuntimeError):
    """GitHub did not say which repository a name refers to, so a merge naming it stays guarded."""


def canonical_repository(slug: str, gh_json=_gh_json) -> str:
    """The `owner/repo` GitHub names `slug` by now, past a rename or a transfer.

    GitHub still serves a moved repository under its old name, so the name a command writes is not its identity.
    """
    try:
        name = gh_json(f'repos/{slug}', time.monotonic() + REPOSITORY_LOOKUP_BUDGET_S)['full_name']
    except StackLookupError as e:
        raise RepositoryLookupError(f'GitHub did not name `{slug}`: {e}') from None
    except (KeyError, TypeError):
        raise RepositoryLookupError(f'GitHub named `{slug}` in an unexpected shape') from None
    return str(name).casefold()


def _names_guarded(slug: str, guarded_slug: str, canonical) -> bool:
    """Whether GitHub resolves `slug` to the guarded repository, by its current name or by the checkout's."""
    return canonical(slug) in (guarded_slug, canonical(guarded_slug))


REPOSITORY_LOOKUP_MSG = (
    "BLOCKED: {reason}. A merge passes as another repository's only when GitHub names that repository,"
    ' so this one stays guarded.' + DENY_TAIL
)


# Membership is a shape read off the call, not a list of tool names. A call carrying a commit
# `message` and no `branch` commits to the default branch. A tool whose name carries `branch` and
# names a pull request merges the base into the head, which can be the guarded branch.
GITHUB_MCP_PREFIX = 'mcp__github__'
MERGE_VERB = 'merge'
BRANCH_VERB = 'branch'
MCP_OWNER = 'owner'
MCP_REPO = 'repo'
MCP_BRANCH = 'branch'
MCP_MESSAGE = 'message'
MCP_PULL_NUMBER = 'pullNumber'


def mcp_slug(arguments: dict) -> str:
    """`owner/repo` the call names, casefolded; '' when it names neither."""
    owner, repo = str(arguments.get(MCP_OWNER) or ''), str(arguments.get(MCP_REPO) or '')
    return f'{owner}/{repo}'.casefold() if owner and repo else ''


def _mcp_pull_number(arguments: dict) -> int | None:
    """The pull request the call names, or None when it names none.

    A bool is an `int` to Python and names no pull request; an integral float is JSON's spelling of an int.
    """
    number = arguments.get(MCP_PULL_NUMBER)
    if isinstance(number, bool):
        return None
    if isinstance(number, int):
        return number
    if isinstance(number, float) and number.is_integer():
        return int(number)
    return int(number) if isinstance(number, str) and number.isdigit() else None


def _unreceipted_mcp_merge_msg(tool: str, number: int, slug: str, guarded_slug: str) -> str:
    """The deny message for an MCP merge of `number` that `analyze_mcp` does not place in `guarded_slug`."""
    if not guarded_slug:
        return UNGUARDED_MERGE_MSG
    if not slug:
        return MCP_NO_REPOSITORY_MERGE_MSG.format(tool=tool, number=number, guarded=guarded_slug)
    return MCP_OLD_NAME_MERGE_MSG.format(repo=slug, number=number, guarded=guarded_slug)


def analyze_mcp(
    tool: str,
    arguments: dict,
    guarded_slug: str,
    allow_merge=consume_merge_allow,
    authorized=merge_authorized,
    stack_below=merged_along_with,
    canonical=canonical_repository,
) -> str | None:
    """The deny message for a GitHub MCP call, or None to allow it."""
    if not tool.startswith(GITHUB_MCP_PREFIX):
        return None
    verb = tool.removeprefix(GITHUB_MCP_PREFIX)
    guarded_slug, slug = guarded_slug.casefold(), mcp_slug(arguments)
    if MERGE_VERB in verb:
        if slug and guarded_slug and slug != guarded_slug and not _names_guarded(slug, guarded_slug, canonical):
            return None
        number = _mcp_pull_number(arguments)
        if number is None:
            return MCP_UNNUMBERED_MSG.format(tool=tool)
        if slug != guarded_slug:
            return _unreceipted_mcp_merge_msg(tool, number, slug, guarded_slug)
        refused = MCP_MERGE_MSG.format(tool=tool)
        return _authorize_merge(number, guarded_slug, allow_merge, authorized, stack_below, refused)
    # A write the guard cannot place — no repository named, or none to compare it against — is
    # treated as a write onto this repository.
    if slug and guarded_slug and slug != guarded_slug:
        return None
    branch = str(arguments.get(MCP_BRANCH) or '')
    if branch == GUARDED_BRANCH or (not branch and MCP_MESSAGE in arguments):
        return MCP_BRANCH_WRITE_MSG.format(tool=tool, branch=GUARDED_BRANCH)
    if BRANCH_VERB in verb and MCP_PULL_NUMBER in arguments:
        return MCP_UPDATE_BRANCH_MSG.format(tool=tool, branch=GUARDED_BRANCH)
    return None


def _carries_substitution(cmd: str) -> bool:
    """Whether `cmd` carries a substitution, or quoting that cannot be read.

    A substitution's value exists only at runtime, so it can name the pull request, the
    repository, or the variable that selects either. None of those can be weighed beforehand.
    A PROCESS substitution runs a command of its own besides — and its `<(` keeps that command
    in the same segment as the one it feeds, where only the first tool word is ever read.
    """
    try:
        segments = _segments(_strip_heredoc_bodies(cmd))
    except ValueError:
        return True
    return any(word == SUBST or '<(' in word or '>(' in word for segment in segments for word in segment)


# Shell syntax that turns one written word into arguments the text does not spell out: a parameter
# expansion, whose value is word-split; a brace list; a glob, which matches as many names as it finds.
EXPANDING_CHARS = '$*?[{'
# Characters that end one command and start the next, so the word after them can be an assignment
# prefix again. Braces are NOT among them: `{-R,o/r}` is one word, and the brace is what gives it away.
COMMAND_SEPARATORS = ';&|\n()'


def _expands(word: str) -> bool:
    """Whether the shell builds `word` into something other than its own text.

    Quoting decides, per REGION rather than per word, and the two quotes differ: single quotes
    suppress everything, while double quotes still expand a parameter — `"$EXTRA"` reaches gh as
    whatever EXTRA holds. A backslash escapes the character after it.
    """
    quote = ''
    i = 0
    while i < len(word):
        c = word[i]
        if quote == "'":
            quote = '' if c == "'" else quote
        elif c == '\\':
            i += 1
        elif quote == '"':
            quote = '' if c == '"' else quote
            if c == '$':
                return True
        elif c in '\'"':
            quote = c
        elif c in EXPANDING_CHARS:
            return True
        i += 1
    return False


def _raw_words(cmd: str) -> list[str]:
    """`cmd` cut into words and command separators, with its quoting left in place.

    `shlex` cannot serve: posix mode removes the quotes that decide whether a `$` expands, and
    non-posix mode opens a quoted region only at a word boundary, so `--subject='a $b'` comes back
    as fragments carrying a bare `$b` that never expands. Raises ValueError on unbalanced quoting.
    """
    words: list[str] = []
    word = quote = ''
    i = 0
    while i < len(cmd):
        c = cmd[i]
        if quote:
            word += c
            quote = '' if c == quote else quote
        elif c == '\\':
            word += cmd[i : i + 2]
            i += 1
        elif c in '\'"':
            word, quote = word + c, c
        elif c.isspace() or c in COMMAND_SEPARATORS:
            if word:
                words.append(word)
                word = ''
            if not c.isspace():
                words.append(c)
        else:
            word += c
        i += 1
    if quote:
        raise ValueError('unbalanced quoting')
    if word:
        words.append(word)
    return words


# `NAME=value` ahead of the command word. Its value reaches the environment whole — never word-split
# into arguments — while the same shape written as an argument (`--body x=$V`) is word-split like any
# other, so the position is half of the meaning.
ASSIGNMENT_RE = re.compile(r'\w+=')


def _builds_arguments(words: list[str]) -> bool:
    """Whether one command's words carry an argument its own text does not spell out.

    An assignment is exempt only where it stands before the command word, since there its value
    reaches the environment whole; written as an argument, `--body x=$EXTRA` is split like anything
    else.
    """
    at_command_start = True
    for w in words:
        if at_command_start and ASSIGNMENT_RE.match(w):
            continue
        at_command_start = False
        if _expands(w):
            return True
    return False


def _raw_segments(cmd: str) -> list[list[str]]:
    """`cmd`'s commands as raw words, quoting kept. Raises ValueError on unbalanced quoting."""
    segments: list[list[str]] = [[]]
    for w in _raw_words(_strip_heredoc_bodies(cmd)):
        segments.append([]) if w in COMMAND_SEPARATORS else segments[-1].append(w)
    return segments


def _carries_expansion(cmd: str) -> bool:
    """Whether a `gh` command in `cmd` is handed an argument its own text does not spell out.

    `EXTRA='-R other/repo'; gh pr merge 566 $EXTRA` reaches gh as a repository selector no
    authorization named, and `{-R,other/repo}` and a glob do the same with no `$` in sight. Only
    the command that runs gh is read: an expansion in a `&& echo $HOME` beside it cannot reach
    gh's arguments.
    """
    try:
        segments = _raw_segments(cmd)
    except ValueError:
        return True
    return any(_builds_arguments(s) for s in segments if any(os.path.basename(w) == 'gh' for w in s))


def sets_gh_repo(cmd: str) -> bool:
    """Whether `cmd` sets `GH_REPO` for anything it runs.

    The shell removes quotes before it reads an assignment, so `G''H_REPO=x` sets the variable
    while the raw text never spells its name. Quoting the tokenizer cannot read is itself an
    answer of yes, since what it hides could be the assignment.
    """
    try:
        segments = _segments(_strip_heredoc_bodies(cmd))
    except ValueError:
        return True
    return any(word.startswith(GH_REPO_ENV + '=') for segment in segments for word in segment)


def _gh_repo(explicit: str, inv_dir: str | None, git: GitInfo, cmd: str, gh_repo_env: str) -> str:
    """The repository a `gh` invocation acts on, or '' when that cannot be established.

    `-R` names it outright, and `GH_REPO` does the same from the environment — which is not
    something a command can be read for, so either source of it gives up. Otherwise gh resolves
    the repository from the working directory, which is why an unresolvable directory gives up
    too: a merge is not this repository's just because nothing said otherwise.
    """
    if gh_repo_env or sets_gh_repo(cmd):
        return ''
    if explicit:
        return explicit.casefold()
    return repo_slug(git.origin_url(inv_dir)) if inv_dir is not None else ''


# gh's own spellings of the flag that selects a repository.
GH_REPO_FLAGS = ('-R', '--repo')
# Asking for help makes gh print it and merge nothing.
GH_HELP_FLAGS = ('--help', '-h')
# The precondition that the pull request head is still the commit the merge names.
MATCH_HEAD_COMMIT_FLAG = '--match-head-commit'
# `gh pr merge` flags that set or clear auto-merge in place of merging now.
GH_AUTO_MERGE_FLAGS = ('--auto', '--disable-auto')
# The spellings Go's strconv.ParseBool reads as false, so `--auto=false` sets no auto-merge.
PFLAG_FALSE_VALUES = frozenset({'0', 'f', 'F', 'false', 'FALSE', 'False'})
# `gh pr merge` flags that consume the following argument, so its value is never the pull
# request being merged: `gh pr merge --subject 566 999` merges 999.
GH_MERGE_VALUE_FLAGS = frozenset({
    '-A',
    '--author-email',
    '-b',
    '--body',
    '-F',
    '--body-file',
    MATCH_HEAD_COMMIT_FLAG,
    '-t',
    '--subject',
    *GH_REPO_FLAGS,
})


def _gh_shorthand(word: str) -> tuple[str, str]:
    """The flag a `-abc` cluster names, and the value written onto it.

    pflag clusters shorthands and takes a value attached to the last of them, so `-dRowner/repo`
    is `--delete-branch --repo owner/repo`.
    """
    for i, letter in enumerate(word[1:], 1):
        short = '-' + letter
        if short in GH_HELP_FLAGS or short in GH_MERGE_VALUE_FLAGS:
            return short, word[i + 1 :].removeprefix('=')
    return '', ''


def _gh_flag(word: str) -> tuple[str, str]:
    """The flag one word names, and the value written onto it.

    An empty value means the next word carries it; ('', '') is a word naming no flag read here.
    """
    flag, eq, value = word.partition('=')
    if flag in GH_HELP_FLAGS or flag in GH_MERGE_VALUE_FLAGS:
        return flag, value if eq else ''
    return ('', '') if word.startswith('--') else _gh_shorthand(word)


def _gh_pr_merge(words: list[str]) -> tuple[bool, int | None, str]:
    """Whether this is `gh pr merge`, the pull request it names, and the repository it targets.

    The number is None unless the merge target is written as one, and the repository is '' unless
    `-R` names another — gh takes a URL or a branch there too, which no authorization can name.
    gh (cobra) accepts persistent flags between `pr` and the subcommand — `gh pr -R o/r merge 1`.
    """
    positional: list[str] = []
    repo = pending = ''
    for w in words:
        if pending:
            repo, pending = (w if pending in GH_REPO_FLAGS else repo), ''
        elif w.startswith('-'):
            flag, value = _gh_flag(w)
            if flag in GH_HELP_FLAGS:
                return False, None, ''
            pending = flag if flag and not value else ''
            if value and flag in GH_REPO_FLAGS:
                repo = value
        elif bare := re.sub(r'[)}].*$', '', w):  # a lossy parse leaves a closing delimiter glued on
            positional.append(bare)
    if not positional or positional[0] == 'help' or 'pr' not in positional:
        return False, None, ''
    after = positional[positional.index('pr') + 1 :]
    if not after or after[0] != 'merge':
        return False, None, ''
    target = after[1] if len(after) > 1 else ''
    return True, int(target) if target.isdigit() else None, repo


# The `-R` value read as another repository. gh accepts other spellings too; they stay guarded.
GH_REPO_SELECTOR_RE = re.compile(r'(?:https?://)?(?:github\.com/)?([\w.-]+/[\w.-]+?)(?:\.git)?/?', re.IGNORECASE)
# The flags the exact form takes after `pr merge <number>`, each with the name it is counted under:
# one merge method, each other flag at most once, `-R` exactly once.
EXACT_MERGE_FLAGS: dict[str, str] = {
    **dict.fromkeys(GH_REPO_FLAGS, GH_REPO_FLAGS[-1]),
    **dict.fromkeys(('-s', '--squash', '-m', '--merge', '-r', '--rebase'), 'merge method'),
    **dict.fromkeys(('-d', '--delete-branch'), '--delete-branch'),
    **dict.fromkeys(('-t', '--subject'), '--subject'),
    **dict.fromkeys(('-b', '--body'), '--body'),
    **dict.fromkeys(('-F', '--body-file'), '--body-file'),
    MATCH_HEAD_COMMIT_FLAG: MATCH_HEAD_COMMIT_FLAG,
}


def _repository_of_exact_merge_form(words: list[str]) -> str:
    """`owner/repo` when `gh <words>` is exactly `pr merge <number> -R <owner>/<repo> [flags]`; '' otherwise.

    An allowlist: a URL target, a flag before `merge`, a shorthand cluster, a repeated or unknown flag
    all give ''.
    """
    if len(words) < 3 or words[:2] != ['pr', 'merge'] or not words[2].isdigit():
        return ''
    seen: dict[str, str] = {}
    rest = iter(words[3:])
    for word in rest:
        flag, eq, value = word.partition('=') if word.startswith('--') else (word, '', '')
        name = EXACT_MERGE_FLAGS.get(flag)
        if name is None:
            return ''
        takes_value = flag in GH_MERGE_VALUE_FLAGS
        if (eq and not takes_value) or name in seen:
            return ''
        if takes_value and not eq:
            value = next(rest, None)
            if value is None:
                return ''
        seen[name] = value
    m = GH_REPO_SELECTOR_RE.fullmatch(seen.get(GH_REPO_FLAGS[-1], ''))
    return m.group(1).casefold() if m else ''


def _substitutions_as_words(cmd: str) -> str:
    """`cmd` with each command substitution replaced by one SUBST word, so a tokenizer keeps it inside its word."""
    cmd = _strip_heredoc_bodies(cmd)
    for body in _substitution_bodies(cmd):
        cmd = cmd.replace(f'$({body})', SUBST).replace(f'`{body}`', SUBST)
    return cmd


def _merge_runs_alone(cmd: str) -> bool:
    """Whether every simple command in `cmd` is the one gh invocation or a `cd`.

    A substitution may only `cat` files, which is how a token reaches `GH_TOKEN=$(cat …)`.
    """
    try:
        bodies = _substitution_bodies(_strip_heredoc_bodies(cmd))
        if any([os.path.basename(s[0]) for s in _segments(body)] != ['cat'] for body in bodies):
            return False
        segments = _segments(_substitutions_as_words(cmd))
    except ValueError:
        return False
    gh_segments = [s for s in segments if _find_tool(s)[1] == 'gh']
    return len(gh_segments) == 1 and all(s in gh_segments or os.path.basename(s[0]) == 'cd' for s in segments)


# The one assignment the exact form may carry before `gh`: the requester's token, read from its file.
GH_TOKEN_ASSIGNMENT = 'GH_TOKEN='


def _prefix_of_gh_pr_merge(cmd: str) -> list[str] | None:
    """The words before `pr merge` in the first simple command that runs it, the gh word last; None if none runs it.

    A substitution keeps its own text, so a `GH_TOKEN=$(cat <file>)` word reads as written.
    """
    text = _strip_heredoc_bodies(cmd)
    written: dict[str, str] = {}
    try:
        for index, body in enumerate(_substitution_bodies(text)):
            for spelling in (f'$({body})', f'`{body}`'):
                if spelling in text:
                    written[f'{SUBST}{index}\x00'] = spelling
                    text = text.replace(spelling, f'{SUBST}{index}\x00')
        segments = _raw_segments(text)
    except ValueError:
        return None
    for segment in segments:
        for index, word in enumerate(segment):
            if os.path.basename(word) == 'gh' and segment[index + 1 : index + 3] == ['pr', 'merge']:
                prefix = segment[: index + 1]
                for marker, spelling in written.items():
                    prefix = [w.replace(marker, spelling) for w in prefix]
                return prefix
    return None


# The `GH_TOKEN=` prefix the exact form carries: a literal, or one file read by `cat`.
GH_TOKEN_PREFIX_RE = re.compile(r'GH_TOKEN=(?:[^$`\s]*|\$\(cat [^\s$`()]+\))')


def _runs_gh_directly(cmd: str) -> bool:
    """Whether `gh pr merge` runs as the bare `gh` word, with nothing before it but a `GH_TOKEN=` assignment.

    A wrapper (`xargs`, `env`), a path (`/tmp/gh`) or a `PATH=` prefix can run a program other than gh.
    """
    prefix = _prefix_of_gh_pr_merge(cmd)
    return prefix is not None and prefix[-1] == 'gh' and all(w.startswith(GH_TOKEN_ASSIGNMENT) for w in prefix[:-1])


def _push_dest_slug(inv_dir: str | None, rest: list[str], git: GitInfo) -> str:  # noqa: C901
    """Destination slug of one push invocation, resolved from the repo it runs in.

    The `<repository>` positional (or `--repo=`) may be a URL (slugged directly), a local path
    (identified by THAT repo's own origin), or a named remote (URL read from the invocation's
    repo config). A bare push resolves the branch's configured push remote
    (pushRemote -> remote.pushDefault -> branch.remote -> origin). Empty when unresolvable —
    callers treat that as guarded.
    """
    remote = None
    want_repo = skip = False
    for w in rest:
        if want_repo:
            remote = w
            break
        if skip:
            skip = False
            continue
        if w.startswith('-'):
            if w.startswith('--repo='):
                remote = w[len('--repo=') :]
                break
            if w == '--repo':
                want_repo = True
            elif w in PUSH_ARG_OPTS:
                skip = True
            continue
        remote = w
        break
    if remote is None:
        if inv_dir is None:
            return ''
        br = git.branch(inv_dir)
        remote = (
            git.config(inv_dir, f'branch.{br}.pushRemote')
            or git.config(inv_dir, 'remote.pushDefault')
            or git.config(inv_dir, f'branch.{br}.remote')
            or 'origin'
        )
    if '$' in remote:
        return ''
    if remote.startswith('file://'):
        remote = remote[len('file://') :]
    if remote.startswith(('/', './', '../', '~')):
        return repo_slug(git.origin_url(_expand(remote)))
    if '://' in remote or re.match(r'^[^/\s]+@[^/\s]+:', remote):
        return repo_slug(remote)
    if inv_dir is None:
        return ''
    return repo_slug(git.remote_url(inv_dir, remote))


@dataclass(frozen=True)
class OtherRepositoryMerge:
    """What the exact form makes of a merge's flags in another repository."""

    form: str  # the exact form with every flag the command carries that it keeps
    left_out: list[str]  # the flags it cannot keep, so a form without them could merge differently
    auto_merge: str  # the flag of `GH_AUTO_MERGE_FLAGS` set true, which turns the command away from a merge


def _other_repository_merge(number: int, repo: str, words: list[str]) -> OtherRepositoryMerge:
    """How the exact form that merges `number` in `repo` takes the flags of `gh <words>`.

    A flag the exact form refuses, a second merge method, a second value of one flag, a flag with its value
    missing and a word beyond `pr merge <target>` are left out. A repeated identical flag is kept once.
    """
    kept = {GH_REPO_FLAGS[-1]: f'-R {repo}'}
    left_out: list[str] = []
    auto_merge = ''
    command_path = ['pr', 'merge', '']  # the words gh reads as `pr merge <target>`; '' takes any target
    rest = iter(words)
    for word in rest:
        if not word.startswith('-'):
            if command_path and command_path[0] in ('', word):
                command_path.pop(0)
            else:
                left_out.append(word)
            continue
        flag, eq, value = word.partition('=') if word.startswith('--') else (word, '', '')
        if flag in GH_AUTO_MERGE_FLAGS and value not in PFLAG_FALSE_VALUES:
            auto_merge = auto_merge or flag
        takes_value = flag in GH_MERGE_VALUE_FLAGS
        if takes_value and not eq:
            value = next(rest, None)
            if value is None:
                left_out.append(flag)
                break
        name = EXACT_MERGE_FLAGS.get(flag)
        if name == GH_REPO_FLAGS[-1]:
            continue
        rendered = f'{flag} {shlex.quote(value)}' if takes_value else word
        if name is None or (eq and not takes_value) or kept.get(name, rendered) != rendered:
            left_out.append(rendered)
        else:
            kept[name] = rendered
    return OtherRepositoryMerge(' '.join([f'gh pr merge {number}', *kept.values()]), left_out, auto_merge)


def _unreceipted_merge_msg(
    number: int,
    target: str,
    words: list[str],
    inv_dir: str | None,
    guarded_slug: str,
    git: GitInfo,
    cmd: str,
    gh_repo_env: str,
    canonical,
    exact_form_names_guarded: bool,
) -> str:
    """The deny message for a merge that `_gh_repo` does not place in `guarded_slug`.

    `exact_form_names_guarded` says the command is the exact form run alone and GitHub names its repository
    `guarded_slug`, which the caller has already looked up.
    """
    if not guarded_slug:
        return UNGUARDED_MERGE_MSG
    names = {'number': number, 'guarded': guarded_slug}
    if gh_repo_env:
        return GH_REPO_ENV_MERGE_MSG.format(**names)
    if sets_gh_repo(cmd):
        return GH_REPO_ASSIGNMENT_MERGE_MSG.format(**names)
    if target:
        m = GH_REPO_SELECTOR_RE.fullmatch(target.casefold())
        slug = m.group(1).casefold() if m else ''
        if slug in ('', guarded_slug):
            return REPOSITORY_SPELLING_MERGE_MSG.format(repo=target, **names)
    else:
        slug = repo_slug(git.origin_url(inv_dir)) if inv_dir is not None else ''
        if not slug:
            return DIRECTORY_MERGE_MSG.format(**names)
    if exact_form_names_guarded or _names_guarded(slug, guarded_slug, canonical):
        return OLD_NAME_MERGE_MSG.format(repo=target or slug, **names)
    merge = _other_repository_merge(number, slug, words)
    before_gh = (_prefix_of_gh_pr_merge(cmd) or ['gh'])[:-1]
    token = [w for w in before_gh if GH_TOKEN_PREFIX_RE.fullmatch(w)]
    left_out = [w for w in before_gh if w not in token] + merge.left_out
    if merge.auto_merge:
        return OTHER_REPOSITORY_AUTO_MERGE_MSG.format(repo=slug, flag=merge.auto_merge)
    if left_out:
        return OTHER_REPOSITORY_FLAGS_MSG.format(repo=slug, flags=', '.join(f'`{w}`' for w in left_out), **names)
    return OTHER_REPOSITORY_MERGE_MSG.format(repo=slug, form=' '.join([*token, merge.form]), **names)


def analyze(  # noqa: C901
    cmd: str,
    cwd: str,
    guarded_slug: str,
    git: GitInfo,
    path_exists=os.path.isdir,
    _depth=0,
    in_substitution=False,
    allow_merge=consume_merge_allow,
    gh_repo_env='',
    authorized=merge_authorized,
    stack_below=merged_along_with,
    canonical=canonical_repository,
) -> str | None:
    """The deny message for `cmd`, or None to allow it."""
    guarded_slug = guarded_slug.casefold()
    # A command substitution runs its own command (same cwd) before the outer command, so a git
    # invocation hidden inside `` `…` `` / `$(…)` must be analyzed too. Bounded recursion depth
    # guards against pathological nesting.
    if _depth < 8:
        for body in _substitution_bodies(_strip_heredoc_bodies(cmd)):
            deny = analyze(
                body,
                cwd,
                guarded_slug,
                git,
                path_exists,
                _depth + 1,
                True,
                allow_merge,
                gh_repo_env,
                authorized,
                stack_below,
                canonical,
            )
            if deny:
                return deny
    invs = parse_invocations(cmd, cwd, path_exists)
    git_invs = [(inv, *subcommand(inv.words)) for inv in invs if inv.kind == 'git']

    def exempt(inv_dir: str | None) -> bool:
        if not guarded_slug or inv_dir is None:
            return False
        slug = repo_slug(git.origin_url(inv_dir))
        return bool(slug) and slug != guarded_slug

    def on_main(inv_dir: str | None) -> bool:
        return True if inv_dir is None else git.branch(inv_dir) == GUARDED_BRANCH

    def switches_to_main() -> bool:
        return any(
            sub in ('checkout', 'switch')
            and not exempt(inv.dir)
            and any(w.removeprefix('+') == GUARDED_BRANCH for w in rest)
            for inv, sub, rest in git_invs
        )

    def targets_main(inv_dir: str | None) -> bool:
        return on_main(inv_dir) or switches_to_main()

    def exact_form_repository(words: list[str]) -> str:
        """`owner/repo` when `gh <words>` is the exact form run alone in `cmd`; '' otherwise.

        Any substitution, expansion or `GH_REPO` can still select the guarded repository, so each one gives ''.
        """
        if gh_repo_env or sets_gh_repo(cmd) or _carries_substitution(cmd) or _carries_expansion(cmd):
            return ''
        if not (_merge_runs_alone(cmd) and _runs_gh_directly(cmd)):
            return ''
        return _repository_of_exact_merge_form(words)

    def is_another_repository(repo: str) -> bool:
        """Whether GitHub names `repo` a repository other than `guarded_slug`.

        The exact form runs alone, as a guarded merge must, so one command makes only the two lookups of one merge.
        """
        return bool(guarded_slug) and repo != guarded_slug and not _names_guarded(repo, guarded_slug, canonical)

    pending_merge = None
    for inv in invs:
        if inv.kind != 'gh':
            continue
        exact_repo = exact_form_repository(inv.words)
        if exact_repo and is_another_repository(exact_repo):
            continue
        is_merge, number, target = _gh_pr_merge(inv.words)
        if is_merge:
            if in_substitution or _carries_substitution(cmd):
                return MERGE_SUBSTITUTION_MSG
            if _carries_expansion(cmd):
                return MERGE_EXPANSION_MSG
            if number is None:
                return UNNUMBERED_MSG
            if pending_merge is not None:
                return MULTIPLE_MERGES_MSG
            if _gh_repo(target, inv.dir, git, cmd, gh_repo_env) != guarded_slug:
                return _unreceipted_merge_msg(
                    number, target, inv.words, inv.dir, guarded_slug, git, cmd, gh_repo_env, canonical, bool(exact_repo)
                )
            # Spending it here would pay for a merge a later invocation in the same command can
            # still block, so the authorization is consulted once everything else has passed.
            pending_merge = number

    for inv, sub, rest in git_invs:
        if exempt(inv.dir):
            if sub != 'push':
                continue
            # An exempt repo can still aim AT the guarded repo — `git push <url-of-this-repo>
            # main` names the destination explicitly — so the exemption additionally requires a
            # resolvable destination (not a substitution) that is NOT the guarded repo.
            dest = _push_dest_slug(inv.dir, rest, git)
            if SUBST not in rest and dest and dest != guarded_slug:
                continue
        if sub == SUBST and targets_main(inv.dir):
            # git's subcommand is itself a command substitution — could be `push`/`merge`.
            return 'BLOCKED: a git subcommand built from a command substitution cannot be verified.' + DENY_TAIL
        if sub == 'commit' and any(w == '--amend' or w.startswith('--amend=') for w in rest):
            return AMEND_MSG
        if sub == 'merge' and targets_main(inv.dir):
            if not any(w in ('--abort', '--quit') for w in rest):
                return 'BLOCKED: git merge onto main is not allowed.' + DENY_TAIL
        if sub == 'pull' and targets_main(inv.dir):
            if not any(w == '--ff-only' or w.startswith('--ff-only=') for w in rest):
                return 'BLOCKED: git pull onto main is not allowed (only --ff-only).' + DENY_TAIL
        if sub == 'push':
            if SUBST in rest:
                # A backtick-substituted remote/refspec can expand to `origin main` at runtime.
                return (
                    'BLOCKED: a push argument built from a command substitution cannot be verified against main.'
                    + DENY_TAIL
                )
            if any(MAIN_REF_RE.search(w) for w in rest):
                return 'BLOCKED: direct push to main is not allowed.' + DENY_TAIL
            if any(w in ('--all', '--mirror', '--branches') or w.startswith(('--branches=',)) for w in rest):
                return 'BLOCKED: pushing all refs (which includes main) is not allowed.' + DENY_TAIL
            deny = _check_push_refspecs(rest, targets_main(inv.dir))
            if deny:
                return deny

    if pending_merge is not None:
        if not _merge_runs_alone(cmd):
            return MERGE_NOT_ALONE_MSG
        return _authorize_merge(pending_merge, guarded_slug, allow_merge, authorized, stack_below, GH_MERGE_MSG)
    return None


def _authorize_merge(number: int, guarded_slug: str, allow_merge, authorized, stack_below, refused: str) -> str | None:
    """The deny message for a merge of `number`, or None after spending one authorization per pull request it takes."""
    if not authorized(number, guarded_slug):
        return refused
    try:
        below = stack_below(number, guarded_slug)
    except StackLookupError as e:
        return STACK_LOOKUP_MSG.format(number=number, reason=e)
    missing = [n for n in below if not authorized(n, guarded_slug)]
    if missing:
        return STACKED_MERGE_MSG.format(number=number, below=_pr_list(below), missing=_pr_list(missing))
    if not all(allow_merge(n, guarded_slug) for n in [*below, number]):
        return refused
    return None


def _pr_list(numbers: list[int]) -> str:
    return ', '.join(f'#{n}' for n in numbers)


def _check_push_refspecs(rest: list[str], to_main: bool) -> str | None:
    """Unexpanded-variable destinations, and — while on main — bare/HEAD pushes."""
    seen_remote = main_target = has_refspec = skip = False
    for w in rest:
        if skip:
            skip = False
            continue
        if w.startswith('-'):
            if w in PUSH_ARG_OPTS or w == '--repo':
                skip = True
            continue
        if not seen_remote:
            seen_remote = True  # first positional is the remote
            continue
        # A refspec is `[+]<src>[:<dst>]`; the leading force `+` is not part of the branch name.
        ref = w.removeprefix('+')
        dst = ref.split(':', 1)[1] if ':' in ref else ref
        if '$' in dst:
            return 'BLOCKED: a push refspec built from a shell variable cannot be verified against main.' + DENY_TAIL
        has_refspec = True
        # It targets main only when its destination is main: a bare HEAD/@ (dst defaults to the
        # current branch) or an empty dst. A src:dst with a real dst goes elsewhere.
        if ':' in ref:
            main_target = main_target or not ref.split(':', 1)[1]
        else:
            main_target = main_target or ref in ('HEAD', '@')
    if to_main and (main_target or not has_refspec):
        return 'BLOCKED: pushing the current branch (main) is not allowed.' + DENY_TAIL
    return None


def _refuse(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def main() -> int:
    """Exit 2 with a message on stderr to refuse the call, 0 to allow it.

    A command the guard cannot read is allowed. A GitHub MCP call it cannot read is refused, since
    nothing else stands between that call and `main`. No environment variable disables the guard,
    since the agent could set it.
    """
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        payload = None
    if not isinstance(payload, dict):
        # The raw text is searched for the MCP prefix, since the tool name is unreadable too.
        return _refuse(MCP_UNREADABLE_MSG) if GITHUB_MCP_PREFIX in raw else 0
    git = GitInfo()
    guarded_slug = repo_slug(git.origin_url(os.environ.get('CLAUDE_PROJECT_DIR') or os.getcwd()))
    tool = hook_payload.tool_name(payload)
    if tool.startswith(GITHUB_MCP_PREFIX):
        try:
            deny = analyze_mcp(tool, hook_payload.tool_input(payload), guarded_slug)
        except RepositoryLookupError as e:
            deny = REPOSITORY_LOOKUP_MSG.format(reason=e)
        except Exception:  # noqa: BLE001 — a gate that crashes open is worse than one that refuses
            deny = MCP_UNREADABLE_MSG
        return _refuse(deny) if deny else 0
    cmd = hook_payload.command(payload)
    if not cmd:
        return 0
    cwd = payload.get(hook_payload.CWD) or os.getcwd()
    try:
        deny = analyze(cmd, cwd, guarded_slug, git, gh_repo_env=os.environ.get(GH_REPO_ENV, ''))
    except RepositoryLookupError as e:
        deny = REPOSITORY_LOOKUP_MSG.format(reason=e)
    return _refuse(deny) if deny else 0


if __name__ == '__main__':
    sys.exit(main())
