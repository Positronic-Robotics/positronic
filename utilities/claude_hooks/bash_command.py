#!/usr/bin/env python3
"""The git and gh invocations of a Bash command, each with the directory it runs in.

The parse reads the command as text and runs nothing. A directory it cannot resolve, such as the target of
`cd "$dir"`, is None. Stdlib-only, so a hook that imports this still runs without the project venv; the harness
runs a hook by path, which puts this directory on `sys.path`.
"""

from __future__ import annotations

import io
import os
import re
import shlex
from dataclasses import dataclass
from enum import Enum, StrEnum, auto

# Sentinel for a command-substitution word (`` `…` ``): its runtime value is unknown, so it
# poisons whatever it appears in — a cd's target, a push's refspec.
SUBST = '\x00subst'

# gh's own spellings of the flag that selects a repository.
GH_REPO_FLAGS = ('-R', '--repo')
# gh's own name for the variable that selects a repository, read from the command and from the
# environment — two places that have to agree with gh and with each other.
GH_REPO_ENV = 'GH_REPO'
# Asking for help makes gh print it and do nothing else.
GH_HELP_FLAGS = frozenset({'--help', '-h'})

# A heredoc opener whose delimiter is QUOTED — `<<'EOF'`, `<<"PR-BODY"`, `<<-'EOF'`. The quoting is
# what makes the body inert: it suppresses every expansion, so the text cannot execute. The `<`
# before a here-string's `<<<` opens no heredoc. A delimiter word that goes on past its closing
# quote, such as `'EOF'x`, matches neither pattern, so the parse reads its body as commands.
QUOTED_HEREDOC = re.compile(r"""(?<!<)<<(-?)\s*(['"])([^'"\n]+)\2(?![^\s;&|<>()])""")
# Any heredoc opener, quoted or not. A body behind an unquoted delimiter still runs its command
# substitutions, so a parse that drops it does not see them. An unquoted delimiter is a whole shell
# word, such as `PR-BODY`; one with a quote or a backslash inside it, such as `E"O"F`, matches no opener.
ANY_HEREDOC = re.compile(r"""(?<!<)<<(-?)\s*(['"])?((?(2)[^'"\n]+|[^\s'"\\;&|<>()]+))(?(2)\2)(?![^\s;&|<>()])""")


class Tool(StrEnum):
    GIT = 'git'
    GH = 'gh'


@dataclass
class Invocation:
    kind: Tool
    words: list[str]  # tokens after the git/gh word
    dir: str | None  # effective working dir; None = unresolvable -> guarded


def expand_home(path: str) -> str:
    return os.path.expanduser(path) if path.startswith('~') else path


class Context(Enum):
    """A place in a command where the shell reads quotes, substitutions and heredoc openers by its own rules."""

    CODE = auto()
    SUBSHELL = auto()  # `$(…)`, `(…)`, `<(…)`
    BACKTICK = auto()
    ARITHMETIC = auto()  # `$((…))`, `((…))`
    PARAMETER = auto()  # `${…}`
    DOUBLE_QUOTE = auto()
    SINGLE_QUOTE = auto()
    ANSI_C_QUOTE = auto()  # `$'…'`


# The shell reads a heredoc opener and a comment only in these contexts.
CODE_CONTEXTS = frozenset({Context.CODE, Context.SUBSHELL, Context.BACKTICK})
# A backslash escapes the character after it. A backslash at the end of a line joins the next line to it.
ESCAPE_TOKEN = r'\\.?'
CODE_TOKENS = re.compile(ESCAPE_TOKEN + r"""|\$\(\(|\(\(|\$\(|\$\{|\$'|<<<|<<|[()'"`]|(?<![^\s;&|()<>])#""")
CONTEXT_TOKENS = {
    **dict.fromkeys(CODE_CONTEXTS, CODE_TOKENS),
    Context.ARITHMETIC: re.compile(ESCAPE_TOKEN + r"""|\$\(\(|\$\(|\$\{|\$'|[()'"`]"""),
    Context.PARAMETER: re.compile(ESCAPE_TOKEN + r"""|\$\(\(|\$\(|\$\{|[}'"`]"""),
    Context.DOUBLE_QUOTE: re.compile(ESCAPE_TOKEN + r'|\$\(\(|\$\(|\$\{|["`]'),
    Context.SINGLE_QUOTE: re.compile("'"),
    Context.ANSI_C_QUOTE: re.compile(ESCAPE_TOKEN + "|'"),
}
CLOSING_TOKENS = {
    Context.SUBSHELL: ')',
    Context.BACKTICK: '`',
    Context.ARITHMETIC: ')',
    Context.PARAMETER: '}',
    Context.DOUBLE_QUOTE: '"',
    Context.SINGLE_QUOTE: "'",
    Context.ANSI_C_QUOTE: "'",
}
OPENED_CONTEXTS = {
    '$((': [Context.ARITHMETIC, Context.ARITHMETIC],
    '((': [Context.ARITHMETIC, Context.ARITHMETIC],
    '$(': [Context.SUBSHELL],
    '(': [Context.SUBSHELL],
    '${': [Context.PARAMETER],
    '`': [Context.BACKTICK],
    '"': [Context.DOUBLE_QUOTE],
    "'": [Context.SINGLE_QUOTE],
    "$'": [Context.ANSI_C_QUOTE],
}


@dataclass
class LineScan:
    """The heredoc openers that the shell reads on one line, in order, and whether their bodies start after it."""

    openers: list[re.Match[str]]
    unreadable_opener: bool  # the line has a `<<` that `ANY_HEREDOC` does not read
    ends_command_line: bool  # the newline after the line is not quoted or escaped, so the pending bodies start


def _scan_line(line: str, contexts: list[Context]) -> LineScan:
    """The scan of `line` from the open `contexts`, innermost last. It updates `contexts` to the end of the line."""
    openers: list[re.Match[str]] = []
    pos = 0
    while token := CONTEXT_TOKENS[contexts[-1]].search(line, pos):
        text, pos = token.group(), token.end()
        if text == '\\':
            return LineScan(openers, unreadable_opener=False, ends_command_line=False)
        if text == '#':
            break
        if text == '<<':
            if (opener := ANY_HEREDOC.match(line, token.start())) is None:
                return LineScan(openers, unreadable_opener=True, ends_command_line=False)
            openers.append(opener)
            pos = opener.end()
        elif text == CLOSING_TOKENS.get(contexts[-1]):
            contexts.pop()
        elif text == '(' and contexts[-1] is Context.ARITHMETIC:
            contexts.append(Context.ARITHMETIC)
        else:
            contexts.extend(OPENED_CONTEXTS.get(text, []))
    return LineScan(openers, unreadable_opener=False, ends_command_line=contexts[-1] in CODE_CONTEXTS)


def _ends_in_escape(line: str) -> bool:
    """Whether the last character of `line` is a backslash that no other backslash escapes."""
    return (len(line) - len(line.rstrip('\\'))) % 2 == 1


def _heredoc_end(lines: list[str], start: int, heredoc: re.Match[str]) -> int | None:
    """The index of the line after the terminator of the body of `heredoc` that starts at line `start`, if any.

    In a body behind an unquoted delimiter, a backslash at the end of a line joins the next line to it.
    """
    dash, quote, delim = heredoc.groups()
    i = start
    while i < len(lines):
        line = lines[i]
        i += 1
        while not quote and i < len(lines) and _ends_in_escape(line):
            line = line[:-1] + lines[i]
            i += 1
        # `<<-` lets the terminator be indented with tabs.
        if (line.lstrip('\t') if dash else line) == delim:
            return i
    return None


def strip_heredoc_bodies(cmd: str, opener: re.Pattern[str] = QUOTED_HEREDOC) -> str:
    """`cmd` with the bodies of the heredocs that `opener` matches removed.

    A heredoc body is stdin DATA, never command words — but the tokenizer reads it as words
    anyway, so a single apostrophe in a commit message ("don't") leaves the whole command
    unparseable and every invocation in it falls back to guarded.

    Dropping a body behind a QUOTED delimiter loses nothing analyzable, because the quoting
    suppresses every expansion: the text reaches the command literally and cannot execute, so a
    backtick in such a body is prose rather than a substitution. An unquoted `<<EOF` body DOES
    expand `$(…)`, so `QUOTED_HEREDOC` leaves it in place, and it keeps failing closed.

    Only a `<<` that the shell reads as an opener opens a body: one in quotes, in a comment, in
    arithmetic or in `${…}` is text. After a `<<` that `ANY_HEREDOC` cannot read, or one whose
    body has no terminator, nothing is dropped. So a `<<` that the scan reads by mistake does not
    hide the commands after it.
    """
    lines = cmd.split('\n')
    kept: list[str] = []
    contexts = [Context.CODE]
    pending: list[re.Match[str]] = []
    i = 0
    while i < len(lines):
        scan = _scan_line(lines[i], contexts)
        kept.append(lines[i])
        i += 1
        if scan.unreadable_opener:
            return '\n'.join(kept + lines[i:])
        pending += scan.openers
        if not scan.ends_command_line:
            continue
        for heredoc in pending:
            if (end := _heredoc_end(lines, i, heredoc)) is None:
                return '\n'.join(kept + lines[i:])
            if not opener.match(heredoc.string, heredoc.start()):
                kept += lines[i:end]
            i = end
        pending = []
    return '\n'.join(kept)


BOUNDARY_TOKENS = {';', '&', '|', '&&', '||'}
GROUP_TOKENS = {'(', ')', '{', '}'}


def split_commands(cmd: str) -> list[list[str]]:
    """Quote-aware token lists for each simple-command segment, with `<group>` marker segments.

    Splits on ; & | && || and on newlines between tokens. Grouping tokens ( ) { } become
    `['<group>']` markers — a `cd` inside a subshell may not apply to later segments, so the
    walker poisons its dir tracking there. A word carrying a backtick command substitution is
    replaced in place by the SUBST sentinel (its runtime value is unknown). Raises ValueError
    on unbalanced quoting.
    """
    stream = io.StringIO(cmd)
    lex = shlex.shlex(stream, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    found: list[list[str]] = [[]]
    start = 0
    while True:
        tok = lex.get_token()
        if tok is None:
            break
        # shlex reads its input one character at a time, so the text it read for this token is the
        # blanks and comments before it, the token, and the character that ended it.
        end = stream.tell()
        ends_line = cmd[end - 1] == '\n'
        if cmd[start:end].count('\n') - tok.count('\n') - ends_line > 0:
            found.append([])
        start = end
        if tok in BOUNDARY_TOKENS:
            found.append([])
        elif tok in GROUP_TOKENS:
            found.append(['<group>'])
            found.append([])
        else:
            found[-1].append(SUBST if '`' in tok else tok)
        if ends_line:
            found.append([])
    return [s for s in found if s]


def sets_gh_repo(cmd: str) -> bool:
    """Whether `cmd` sets `GH_REPO` for anything it runs.

    The shell removes quotes before it reads an assignment, so `G''H_REPO=x` sets the variable
    while the raw text never spells its name. Quoting the tokenizer cannot read is itself an
    answer of yes, since what it hides could be the assignment.
    """
    try:
        segments = split_commands(strip_heredoc_bodies(cmd))
    except ValueError:
        return True
    return any(word.startswith(GH_REPO_ENV + '=') for segment in segments for word in segment)


def find_tool(seg: list[str]) -> tuple[int, Tool | None]:
    """First token in `seg` that invokes git/gh, matched by BASENAME so a path-qualified form
    (`/usr/bin/git`, `sudo … git`) is recognized. Returns (index, tool) or (-1, None)."""
    for i, tok in enumerate(seg):
        if tok in ('<group>', SUBST):
            continue
        if (name := os.path.basename(tok)) in list(Tool):
            return i, Tool(name)
    return -1, None


def _parse_lossy(cmd: str) -> list[Invocation]:
    """Fallback for unparseable quoting (e.g. a heredoc body with a stray apostrophe).

    Coarse operator-split scan; every invocation gets a None dir, so it stays guarded.
    """
    invs = []
    for chunk in re.split(r'[;&|\n]+', cmd):
        m = re.search(r'(?:^|[^\w-])(?:\S*/)?(git|gh)\s+(\S.*)', chunk)
        if m:
            invs.append(Invocation(Tool(m.group(1)), m.group(2).split(), None))
    return invs


def _cd_target(args: list[str], cur: str | None, path_exists) -> str | None:
    """Dir after a `cd …` segment. `cd -`, flags, unexpanded variables, and targets that do not
    exist all -> None (guarded): a failed `cd` leaves the shell in the ORIGINAL dir, so a later
    command runs there, not at the missing target."""
    if not args:
        return os.path.expanduser('~')
    target = args[0]
    if target.startswith('-') or '$' in target or '`' in target:
        return None
    target = expand_home(target)
    if not os.path.isabs(target):
        if cur is None:
            return None
        target = os.path.join(cur, target)
    return target if path_exists(target) else None


# git global options that redirect it onto ANOTHER repo than cwd/-C imply; their presence
# poisons the invocation's dir (fail closed).
GIT_DIR_REDIRECT_OPTS = ('--git-dir', '--work-tree', '--namespace')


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
            val = expand_home(words[i + 1])
            if os.path.isabs(val):
                base = val
            elif base is not None:
                base = os.path.join(base, val)
            i += 2
            continue
        i += 1
    return base


def parse_invocations(
    cmd: str, cwd: str, path_exists=os.path.isdir, dropped_heredocs: re.Pattern[str] = QUOTED_HEREDOC
) -> list[Invocation]:
    """The git and gh invocations of `cmd` run from `cwd`, without the heredoc bodies that `dropped_heredocs` opens."""
    cmd = strip_heredoc_bodies(cmd, dropped_heredocs)
    try:
        segs = split_commands(cmd)
    except ValueError:
        return _parse_lossy(cmd)
    invs = []
    cur: str | None = cwd
    for seg in segs:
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
        idx, kind = find_tool(seg)
        if kind:
            words = seg[idx + 1 :]
            invs.append(Invocation(kind, words, _apply_dash_c(words, cur) if kind is Tool.GIT else cur))
        if has_subst:
            # A command substitution anywhere in this segment may have changed the dir for the
            # segments that follow.
            cur = None
    return invs


# git global options that consume the following argument in their space-separated form
GIT_ARG_OPTS = {'-C', '-c', '--namespace', '--git-dir', '--work-tree', '--super-prefix', '--exec-path'}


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


def gh_command(words: list[str], depth: int) -> tuple[list[str], list[str]]:
    """The first `depth` command words of a gh invocation, such as `['pr', 'create']`, and its other words.

    gh takes its repository flag ahead of a command word too: `gh -R owner/repo pr create`.
    """
    command: list[str] = []
    other: list[str] = []
    i = 0
    while i < len(words) and len(command) < depth:
        word = words[i]
        if not word.startswith('-'):
            command.append(word)
        else:
            other.append(word)
            if word in GH_REPO_FLAGS:
                other.extend(words[i + 1 : i + 2])
                i += 1
        i += 1
    return command, other + words[i:]
