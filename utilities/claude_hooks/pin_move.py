#!/usr/bin/env python3
"""Whether a pull request only moves a dependency pin, decided from its diff.

A pin move changes only three kinds of value:

- a quoted 40-hex revision assigned to a constant `REVISION` or `<NAME>_REVISION`, alone on its line,
  in any file. It must name a commit on the guarded branch;
- `project.version` of a `pyproject.toml`;
- an exact `"name==<version>"` pin in `[project]`, `[project.optional-dependencies]` or
  `[dependency-groups]` of a `pyproject.toml`, or the `version` of a `[[package]]` in `uv.lock`.
  Each must move to the version that the same pull request gives that package.

The table of a changed `pyproject.toml` line comes from the file at the head commit, and the package
is its `project.name`. In `uv.lock`, a version counts only on the line after `[[package]]` and
`name`, the layout that uv writes. Each removed line pairs, in order, with an added line of the
same block, and the two may differ only in those values. A pull request that adds, deletes,
renames or changes a binary file is not a pin move. A pull request that moves no pin is not a pin
move. Stdlib-only, as every hook in this directory.
"""

from __future__ import annotations

import enum
import re
import tomllib
from collections.abc import Callable
from typing import NamedTuple

# Field names of an entry of the `files` list that GitHub's pull request and compare reads return.
FILE_NAME = 'filename'
FILE_STATUS = 'status'
FILE_PATCH = 'patch'
FILE_ADDITIONS = 'additions'
FILE_DELETIONS = 'deletions'
MODIFIED = 'modified'


class FileKind(enum.Enum):
    PROJECT = 'pyproject.toml'
    LOCK = 'uv.lock'
    OTHER = ''


PROJECT_TABLE = 'project'
PIN_TABLES = frozenset({PROJECT_TABLE, 'project.optional-dependencies', 'dependency-groups'})
LOCK_PACKAGE_HEADER = '[[package]]'

_VERSION = r'\d[\w.+!-]*'
_VERSION_FIELD = re.compile(rf'^(\s*version\s*=\s*)(["\'])({_VERSION})\2(\s*,?\s*)$')
_EXACT_PIN = re.compile(rf'(["\'])([\w.-]+)(\[[\w,.-]*\])?==({_VERSION})\1')
_REVISION = re.compile(r'^(\s*(?:[A-Z][A-Z0-9_]*_)?REVISION\s*=\s*)(["\'])([0-9a-f]{40})\2(\s*)$')
_DEPENDENCY_PIN = re.compile(rf'^([\w.-]+)(\[[\w,.-]*\])?==({_VERSION})$')
_PACKAGE_NAME = re.compile(r'^name\s*=\s*"([\w.-]+)"$')
_TABLE_HEADER = re.compile(r'^\s*\[\[?\s*([^\[\]]+?)\s*\]\]?\s*(?:#.*)?$')
_HUNK_HEADER = re.compile(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@')
# Stand-ins for a moved value in the shape of a line. A line that holds one already is not a pin move,
# since its own text could then match the shape of another line.
_VERSION_MARK = '<version>'
_PIN_MARK = '<pin>'
_REVISION_MARK = '<revision>'
_MARKS = (_VERSION_MARK, _PIN_MARK, _REVISION_MARK)


def package_key(name: str) -> str:
    """The normalized form of a distribution name, so that `Foo_Bar` and `foo-bar` match."""
    return re.sub(r'[-_.]+', '-', name).lower()


class _Values(NamedTuple):
    """A diff line with its pin values replaced by placeholders, and the values it carried."""

    shape: str
    version: str
    pins: list[tuple[str, str]]
    revisions: list[str]


def _values(line: str, kind: FileKind) -> _Values:
    version = ''
    field = _VERSION_FIELD.match(line) if kind is not FileKind.OTHER else None
    if field:
        version = field.group(3)
        line = f'{field.group(1)}{field.group(2)}{_VERSION_MARK}{field.group(2)}{field.group(4)}'
    pins = []
    if kind is FileKind.PROJECT:
        pins = [(package_key(m.group(2)), m.group(4)) for m in _EXACT_PIN.finditer(line)]
        line = _EXACT_PIN.sub(lambda m: f'{m.group(1)}{m.group(2)}{m.group(3) or ""}=={_PIN_MARK}{m.group(1)}', line)
    revisions = []
    if revision := _REVISION.match(line):
        revisions = [revision.group(3)]
        line = f'{revision.group(1)}{revision.group(2)}{_REVISION_MARK}{revision.group(2)}{revision.group(4)}'
    return _Values(line, version, pins, revisions)


class Moves(NamedTuple):
    """The values that a diff moves, each version beside the package it belongs to."""

    versions: set[tuple[str, str]]
    lock_versions: set[tuple[str, str]]
    pins: set[tuple[str, str]]
    revisions: set[str]


class _Recorded(enum.Enum):
    """What a helper that records moved values found in its part of the diff."""

    ONLY_VALUES = enum.auto()
    MORE_THAN_VALUES = enum.auto()


class _Place(NamedTuple):
    """Where an added line sits: its table, and the package whose version it may carry."""

    table: str
    package: str


class _Project(NamedTuple):
    """A `pyproject.toml` at the head commit: its `project.name`, and the table of each line."""

    package: str
    tables: list[str]

    def place(self, line_number: int) -> _Place:
        table = self.tables[line_number - 1] if 0 < line_number <= len(self.tables) else ''
        return _Place(table, self.package)


def _read_project(text: str) -> _Project | None:
    """The package and the line tables of a `pyproject.toml`, or None when it names no package."""
    try:
        name = tomllib.loads(text).get(PROJECT_TABLE, {}).get('name')
    except (tomllib.TOMLDecodeError, AttributeError):
        return None
    if not isinstance(name, str):
        return None
    tables, table = [], ''
    for line in text.splitlines():
        if header := _TABLE_HEADER.match(line):
            table = re.sub(r'["\'\s]', '', header.group(1))
        tables.append(table)
    return _Project(package_key(name), tables)


def _add_pair(old: _Values, new: _Values, kind: FileKind, place: _Place, moves: Moves) -> _Recorded:
    """Record the values one changed line moves, and whether it changes more than a value in its place."""
    if old.shape != new.shape:
        return _Recorded.MORE_THAN_VALUES
    if new.version != old.version:
        wanted = PROJECT_TABLE if kind is FileKind.PROJECT else LOCK_PACKAGE_HEADER
        if place.table != wanted or not place.package:
            return _Recorded.MORE_THAN_VALUES
        (moves.lock_versions if kind is FileKind.LOCK else moves.versions).add((place.package, new.version))
    moved_pins = {n for o, n in zip(old.pins, new.pins, strict=True) if o != n}
    if moved_pins and place.table not in PIN_TABLES:
        return _Recorded.MORE_THAN_VALUES
    moves.pins.update(moved_pins)
    moves.revisions.update(n for o, n in zip(old.revisions, new.revisions, strict=True) if o != n)
    return _Recorded.ONLY_VALUES


def _add_block(removed: list[str], added: list[str], kind: FileKind, places: list[_Place], moves: Moves) -> _Recorded:
    """Record the values one block moves, and whether the block changes more than a value."""
    if len(removed) != len(added) or any(mark in line for line in (*removed, *added) for mark in _MARKS):
        return _Recorded.MORE_THAN_VALUES
    pairs = zip((_values(r, kind) for r in removed), (_values(a, kind) for a in added), places, strict=True)
    if all(_add_pair(old, new, kind, place, moves) is _Recorded.ONLY_VALUES for old, new, place in pairs):
        return _Recorded.ONLY_VALUES
    return _Recorded.MORE_THAN_VALUES


def _lock_place(above: list[str], index: int) -> _Place:
    """The place of a `uv.lock` line: a version counts only directly under `[[package]]` and its `name`."""
    name = _PACKAGE_NAME.match(above[-1]) if index == 0 and len(above) >= 2 else None
    if name and above[-2] == LOCK_PACKAGE_HEADER:
        return _Place(LOCK_PACKAGE_HEADER, package_key(name.group(1)))
    return _Place('', '')


def _add_file(patch: str, kind: FileKind, project: _Project | None, moves: Moves) -> _Recorded:
    """Record the values one file's patch moves, and whether it changes more than a value."""
    removed: list[str] = []
    added: list[str] = []
    places: list[_Place] = []
    above: list[str] = []  # the unchanged lines of this hunk so far
    line_number = 0  # the line number in the head file of the next unchanged or added line
    for line in [*patch.splitlines(), '']:
        if line.startswith('\\'):  # "\ No newline at end of file" belongs to the line before it
            continue
        if line.startswith('-'):
            removed.append(line[1:])
            continue
        if line.startswith('+'):
            if project is not None:
                places.append(project.place(line_number))
            elif kind is FileKind.LOCK:
                places.append(_lock_place(above, len(added)))
            else:
                places.append(_Place('', ''))
            added.append(line[1:])
            line_number += 1
            continue
        if (removed or added) and _add_block(removed, added, kind, places, moves) is _Recorded.MORE_THAN_VALUES:
            return _Recorded.MORE_THAN_VALUES
        removed, added, places = [], [], []
        if hunk := _HUNK_HEADER.match(line):
            line_number, above = int(hunk.group(1)), []
        else:
            above.append(line[1:])
            line_number += 1
    return _Recorded.ONLY_VALUES


def _is_whole(patch: str, entry: dict) -> bool:
    """Whether the patch holds every line that the file entry counts.

    GitHub cuts off the patch of a large diff, and the part that it drops can change code.
    """
    lines = patch.splitlines()
    added = sum(line.startswith('+') for line in lines)
    removed = sum(line.startswith('-') for line in lines)
    return entry.get(FILE_ADDITIONS) == added and entry.get(FILE_DELETIONS) == removed


def _unpinned(requirements: list) -> list:
    """The requirements with the version of each exact pin left out."""
    return [_DEPENDENCY_PIN.sub(r'\1\2==', r) if isinstance(r, str) else r for r in requirements]


def _without_moved_values(text: str) -> dict | None:
    """A parsed `pyproject.toml` without `project.version` and the versions of its exact pins.

    None when the file does not parse, or a dependency field does not have its standard shape.
    """
    try:
        document = tomllib.loads(text)
        project = {k: v for k, v in document.get(PROJECT_TABLE, {}).items() if k != 'version'}
        if 'dependencies' in project:
            project['dependencies'] = _unpinned(project['dependencies'])
        if 'optional-dependencies' in project:
            project['optional-dependencies'] = {k: _unpinned(v) for k, v in project['optional-dependencies'].items()}
        groups = {k: _unpinned(v) for k, v in document.get('dependency-groups', {}).items()}
    except (tomllib.TOMLDecodeError, AttributeError, TypeError):
        return None
    return {**document, PROJECT_TABLE: project, 'dependency-groups': groups}


def _dependency_pins(text: str) -> set[tuple[str, str]]:
    """The exact pins in the dependency fields of a `pyproject.toml` that parses."""
    document = tomllib.loads(text)
    project = document.get(PROJECT_TABLE, {})
    fields = [
        project.get('dependencies', []),
        *project.get('optional-dependencies', {}).values(),
        *document.get('dependency-groups', {}).values(),
    ]
    found = (_DEPENDENCY_PIN.match(r) for requirements in fields for r in requirements if isinstance(r, str))
    return {(package_key(m.group(1)), m.group(3)) for m in found if m}


def _moved_dependency_pins(head: str, base: str) -> set[tuple[str, str]] | None:
    """The exact pins that a `pyproject.toml` moves, or None when it changes more than versions.

    The diff check reads lines, so it cannot tell a dependency from a pin-shaped value in another
    field, in a multi-line string or in a comment. The parsed files can.
    """
    head_values = _without_moved_values(head)
    if head_values is None or head_values != _without_moved_values(base):
        return None
    return _dependency_pins(head) - _dependency_pins(base)


def moves_of(files: list[dict], read_file: Callable[[str], str], read_base_file: Callable[[str], str]) -> Moves | None:
    """The values that the files move, or None when a change is more than a moved value.

    `read_file` returns the text of a changed file at the head commit, and `read_base_file` its
    text at the merge base that the patch starts from.
    """
    moves = Moves(set(), set(), set(), set())
    for entry in files:
        patch = entry.get(FILE_PATCH)
        if entry.get(FILE_STATUS) != MODIFIED or not isinstance(patch, str) or not _is_whole(patch, entry):
            return None
        path = str(entry.get(FILE_NAME) or '')
        kind = next((k for k in FileKind if k.value == path.rpartition('/')[2]), FileKind.OTHER)
        project, parsed_pins = None, None
        if kind is FileKind.PROJECT:
            head = read_file(path)
            project, parsed_pins = _read_project(head), _moved_dependency_pins(head, read_base_file(path))
            if project is None or parsed_pins is None:
                return None
        file_moves = Moves(set(), set(), set(), set())
        if _add_file(patch, kind, project, file_moves) is _Recorded.MORE_THAN_VALUES:
            return None
        if parsed_pins is not None and not file_moves.pins <= parsed_pins:
            return None
        for total, part in zip(moves, file_moves, strict=True):
            total.update(part)
    return moves


def is_pin_move(
    files: list[dict],
    on_guarded_branch: Callable[[str], bool],
    read_file: Callable[[str], str],
    read_base_file: Callable[[str], str],
) -> bool:
    """Whether `files`, the changed files of one pull request, only move pins.

    `on_guarded_branch` answers whether a revision names a commit on the guarded branch. `read_file`
    returns the text of a changed file at the head commit, and `read_base_file` at the merge base.
    """
    moves = moves_of(files, read_file, read_base_file)
    if moves is None or not (moves.pins or moves.revisions):
        return False
    if not (moves.pins | moves.lock_versions) <= moves.versions:
        return False
    return all(on_guarded_branch(revision) for revision in moves.revisions)
