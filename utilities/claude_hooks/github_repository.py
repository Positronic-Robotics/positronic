#!/usr/bin/env python3
"""The GitHub repository, as a casefolded `owner/repo`, that a git remote URL, a gh repository value or a GitHub MCP
call names.

Stdlib-only, so a hook that imports this still runs without the project venv; the harness runs a hook by path,
which puts this directory on `sys.path`.
"""

from __future__ import annotations

import re

MCP_OWNER = 'owner'
MCP_REPO = 'repo'
# A value of gh's `-R` flag or of `GH_REPO` in the GitHub spellings: `OWNER/REPO`, `github.com/OWNER/REPO` or its URL.
GH_REPO_VALUE = re.compile(r'(?:https?://)?(?:github\.com/)?([\w.-]+/[\w.-]+?)(?:\.git)?/?', re.IGNORECASE)


def repo_slug(url: str) -> str:
    """owner/repo from a remote URL, ssh or https form; empty when there is none.

    GitHub owner/repo are case-insensitive, so the slug is casefolded — two clones of the same
    repo whose remotes differ only in casing must compare equal.
    """
    url = re.sub(r'\.git/?$', '', url or '')
    m = re.search(r'[:/]([^/:]+/[^/:]+)$', url)
    return m.group(1).casefold() if m else ''


def gh_repo_slug(value: str) -> str:
    """`owner/repo` that a gh repository value names, casefolded; '' when it has another form."""
    m = GH_REPO_VALUE.fullmatch(value)
    return m.group(1).casefold() if m else ''


def mcp_slug(arguments: dict) -> str:
    """`owner/repo` the call names, casefolded; '' when it names neither."""
    owner, repo = str(arguments.get(MCP_OWNER) or ''), str(arguments.get(MCP_REPO) or '')
    return f'{owner}/{repo}'.casefold() if owner and repo else ''
