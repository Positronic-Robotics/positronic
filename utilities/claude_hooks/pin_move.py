#!/usr/bin/env python3
"""Whether a pull request only moves a dependency pin, decided from its parsed files.

Each changed file is read at the merge base and at the head, and parsed. A pin move changes only:

- the 40-hex string of a module-level constant `REVISION` or `<NAME>_REVISION` in a `.py` file. It
  must name a commit on the guarded branch;
- `project.version` of a `pyproject.toml`;
- an exact `name==<version>` pin in `project.dependencies`, `project.optional-dependencies` or
  `dependency-groups` of a `pyproject.toml`, or the `version` of a `package` in `uv.lock`. Each must
  move to the version that the same pull request gives that package.

A changed file is a regular file and keeps its git mode. With those values masked, the parsed base
and head must be equal. Each changed line must also become its head line when one moved value is
replaced, so no comment or layout changes either. A file of another kind, an added, deleted or
renamed file, and a pull request that moves no pin are not a pin move. Stdlib-only, as every hook in this directory.
"""

from __future__ import annotations

import ast
import enum
import json
import re
import tomllib
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import NamedTuple

# Field names of an entry of the `files` list that GitHub's pull request and compare reads return.
FILE_NAME = 'filename'
FILE_STATUS = 'status'
MODIFIED = 'modified'

PROJECT_FILE = 'pyproject.toml'
LOCK_FILE = 'uv.lock'
PYTHON_SUFFIX = '.py'
PROJECT_TABLE = 'project'
PROJECT_VERSION = 'version'
DEPENDENCIES = 'dependencies'
OPTIONAL_DEPENDENCIES = 'optional-dependencies'
DEPENDENCY_GROUPS = 'dependency-groups'
LOCK_PACKAGES = 'package'
LOCK_NAME = 'name'
LOCK_VERSION = 'version'

# The git modes of a regular file. A symlink (`120000`) or a submodule (`160000`) is never a pin file.
REGULAR_MODES = frozenset({'100644', '100755'})


def package_key(name: str) -> str:
    """The normalized form of a distribution name, so that `Foo_Bar` and `foo-bar` match."""
    return re.sub(r'[-_.]+', '-', name).lower()


class UnparsableFileError(ValueError):
    """A changed file that the pin check cannot parse, so it cannot tell whether the file only moves pins."""


class File(NamedTuple):
    """A changed file at one commit: its text, and its git mode such as `100644` or `100755`."""

    text: str
    mode: str


class Moves(NamedTuple):
    """The values that a pull request moves, each version beside the package it belongs to."""

    versions: set[tuple[str, str]]
    lock_versions: set[tuple[str, str]]
    pins: set[tuple[str, str]]
    revisions: set[str]


class _Value(enum.Enum):
    REVISION = enum.auto()
    VERSION = enum.auto()
    PIN = enum.auto()
    LOCK_VERSION = enum.auto()


class _Place(NamedTuple):
    """Where a value that can move sits in a parsed file, and the package it belongs to."""

    value: _Value
    where: tuple[str | int, ...]
    package: str


class _Parsed(NamedTuple):
    """A parsed file with its movable values masked, and the value at each place."""

    masked: str
    values: dict[_Place, str]


def _lines_differ_only_by(base: str, head: str, moved: set[tuple[str, str]]) -> bool:
    """Whether each changed line becomes its head line when one moved value is replaced."""
    base_lines, head_lines = base.splitlines(), head.splitlines()
    if len(base_lines) != len(head_lines):
        return False
    return all(
        old == new or any(old.replace(was, now) == new for was, now in moved)
        for old, new in zip(base_lines, head_lines, strict=True)
    )


def _file_moves(path: str, base: str, head: str, parse: Callable[[str], _Parsed]) -> dict[_Place, str] | None:
    """The new value at each place that one file moves, or None when it changes more than values.

    Raises `UnparsableFileError` when either text does not parse, nests past the recursion limit, or lacks a
    field that the parse needs.
    """
    try:
        before, after = parse(base), parse(head)
    except (SyntaxError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as e:
        raise UnparsableFileError(f'the pin check cannot read `{path}`: {e!r}'[:300]) from None
    if before.masked != after.masked or before.values.keys() != after.values.keys():
        return None
    moved = {place: value for place, value in after.values.items() if before.values[place] != value}
    pairs = {(before.values[place], value) for place, value in moved.items()}
    return moved if _lines_differ_only_by(base, head, pairs) else None


# Stands in for a moved value, so that the rest of a parsed file can be compared.
_MASK = '<moved>'
_DEPENDENCY_PIN = re.compile(r'([\w.-]+)(\[[\w,.-]*\])?==(\d[\w.+!-]*)')


def _mask_pins(requirements: list, where: tuple[str, ...], values: dict[_Place, str]) -> list:
    """The requirements with the version of each exact pin masked, recording each version."""
    masked = []
    for index, requirement in enumerate(requirements):
        pin = _DEPENDENCY_PIN.fullmatch(requirement) if isinstance(requirement, str) else None
        if pin:
            values[_Place(_Value.PIN, (*where, index), package_key(pin.group(1)))] = pin.group(3)
            requirement = f'{pin.group(1)}{pin.group(2) or ""}=={_MASK}'
        masked.append(requirement)
    return masked


def _parse_project(text: str) -> _Parsed:
    document = tomllib.loads(text)
    project = dict(document[PROJECT_TABLE])
    package = package_key(project['name'])
    values: dict[_Place, str] = {}
    if isinstance(project.get(PROJECT_VERSION), str):
        values[_Place(_Value.VERSION, (PROJECT_VERSION,), package)] = project[PROJECT_VERSION]
        project[PROJECT_VERSION] = _MASK
    if DEPENDENCIES in project:
        project[DEPENDENCIES] = _mask_pins(project[DEPENDENCIES], (DEPENDENCIES,), values)
    if OPTIONAL_DEPENDENCIES in project:
        project[OPTIONAL_DEPENDENCIES] = {
            extra: _mask_pins(requirements, (OPTIONAL_DEPENDENCIES, extra), values)
            for extra, requirements in project[OPTIONAL_DEPENDENCIES].items()
        }
    groups = {
        group: _mask_pins(requirements, (DEPENDENCY_GROUPS, group), values)
        for group, requirements in document.get(DEPENDENCY_GROUPS, {}).items()
    }
    masked = {**document, PROJECT_TABLE: project, DEPENDENCY_GROUPS: groups}
    return _Parsed(json.dumps(masked, sort_keys=True, default=str), values)


_REVISION_NAME = re.compile(r'(?:[A-Z][A-Z0-9_]*_)?REVISION')
_REVISION_VALUE = re.compile(r'[0-9a-f]{40}')


def _parse_python(text: str) -> _Parsed:
    tree = ast.parse(text)
    values: dict[_Place, str] = {}
    for index, node in enumerate(tree.body):
        target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
        target = node.target if isinstance(node, ast.AnnAssign) else target
        value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
        if (
            isinstance(target, ast.Name)
            and _REVISION_NAME.fullmatch(target.id)
            and isinstance(value, ast.Constant)
            and isinstance(value.value, str)
            and _REVISION_VALUE.fullmatch(value.value)
        ):
            values[_Place(_Value.REVISION, (index, target.id), '')] = value.value
            value.value = _MASK
    return _Parsed(ast.dump(tree), values)


def _parse_lock(text: str) -> _Parsed:
    document = tomllib.loads(text)
    values: dict[_Place, str] = {}
    packages = []
    for index, package in enumerate(document.get(LOCK_PACKAGES, [])):
        name, version = package.get(LOCK_NAME), package.get(LOCK_VERSION)
        if isinstance(name, str) and isinstance(version, str):
            values[_Place(_Value.LOCK_VERSION, (index,), package_key(name))] = version
            package = {**package, LOCK_VERSION: _MASK}
        packages.append(package)
    masked = {**document, LOCK_PACKAGES: packages}
    return _Parsed(json.dumps(masked, sort_keys=True, default=str), values)


def _parser(path: str) -> Callable[[str], _Parsed] | None:
    name = PurePosixPath(path).name
    if name == PROJECT_FILE:
        return _parse_project
    if name == LOCK_FILE:
        return _parse_lock
    return _parse_python if name.endswith(PYTHON_SUFFIX) else None


def _record(place: _Place, value: str, moves: Moves) -> None:
    if place.value is _Value.REVISION:
        moves.revisions.add(value)
    elif place.value is _Value.VERSION:
        moves.versions.add((place.package, value))
    elif place.value is _Value.PIN:
        moves.pins.add((place.package, value))
    else:
        moves.lock_versions.add((place.package, value))


def moves_of(
    files: list[dict], read_file: Callable[[str], File], read_base_file: Callable[[str], File]
) -> Moves | None:
    """The values that the files move, or None when a change is more than a moved value.

    `read_file` returns a changed file at the head commit, and `read_base_file` at the merge base.
    """
    moves = Moves(set(), set(), set(), set())
    for entry in files:
        path = str(entry.get(FILE_NAME) or '')
        parse = _parser(path)
        if entry.get(FILE_STATUS) != MODIFIED or parse is None:
            return None
        base, head = read_base_file(path), read_file(path)
        same_mode = base.mode == head.mode and head.mode in REGULAR_MODES
        moved = _file_moves(path, base.text, head.text, parse) if same_mode else None
        if moved is None:
            return None
        for place, value in moved.items():
            _record(place, value, moves)
    return moves


def is_pin_move(
    files: list[dict],
    on_guarded_branch: Callable[[str], bool],
    read_file: Callable[[str], File],
    read_base_file: Callable[[str], File],
) -> bool:
    """Whether `files`, the changed files of one pull request, only move pins.

    `on_guarded_branch` answers whether a revision names a commit on the guarded branch. `read_file`
    returns a changed file at the head commit, and `read_base_file` at the merge base. Raises
    `UnparsableFileError` for a changed file that it cannot parse.
    """
    moves = moves_of(files, read_file, read_base_file)
    if moves is None or not (moves.pins or moves.revisions):
        return False
    if not (moves.pins | moves.lock_versions) <= moves.versions:
        return False
    return all(on_guarded_branch(revision) for revision in moves.revisions)
