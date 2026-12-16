"""Check that each integer enum keeps 0 for an `INVALID` member, without importing the inspected code.

An integer enum subclasses `IntEnum`, or `int` and `Enum`, or is an `Enum` with an integer literal for a member; a
flag enum is exempt. The check reads the members as `enum` does in Python 3.11 to 3.13, and reports each form that
it cannot read. The list of the old enums only shrinks against the base: `--base REF`, else `$RATCHET_BASE`, else
`origin/main`.
"""

import argparse
import ast
import os
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import astuple, dataclass, field
from pathlib import Path

from utilities.check_code_smells import python_paths


def _name(node: ast.expr, imports: Mapping[str, str]) -> str | None:
    """The name of a base class or a called function; a name imported from `enum` reads as its name there."""
    if isinstance(node, ast.Name):
        return imports.get(node.id, node.id)
    return node.attr if isinstance(node, ast.Attribute) else None


@dataclass(frozen=True)
class _Kind:
    integer: bool  # False for a plain Enum, which counts only when a member has an integer literal
    custom_new: bool  # it or an enum base defines __new__, which sets the values
    custom_auto: bool  # it or an enum base defines _generate_next_value_, which numbers auto()


@dataclass
class _Members:
    names: list[str] = field(default_factory=list)
    numbers: dict[str, int] = field(default_factory=dict)
    unread: list[str] = field(default_factory=list)  # why a member or a statement cannot be read
    has_integer_literal: bool = False
    has_other_literal: bool = False


_NO_LITERAL = object()


def _literal(value: ast.expr) -> object:
    try:
        return ast.literal_eval(value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return _NO_LITERAL


# The calls whose result `enum` keeps as a plain attribute, not as a member.
_DESCRIPTORS = frozenset({'property', 'classmethod', 'staticmethod', 'cached_property', 'nonmember'})


def _read_member(name: str, value: ast.expr, kind: _Kind, imports: Mapping[str, str], members: _Members) -> None:
    """Add the value of a name to `members`, unless `enum` makes no member of it."""
    match value:
        case ast.Lambda():
            return
        case ast.Call(func=func) if _name(func, imports) in _DESCRIPTORS:
            return
        case ast.Call(func=func, args=[inner], keywords=[]) if _name(func, imports) == 'member':
            return _read_member(name, inner, kind, imports, members)
    members.names.append(name)
    match value:
        case _ if kind.custom_new:
            # The literal still tells whether a plain Enum holds integers.
            literal = _literal(value)
            members.has_integer_literal |= type(literal) is int
            members.has_other_literal |= literal is not _NO_LITERAL and type(literal) is not int
            members.unread.append(f'sets the value of {name} in __new__, which the check does not read')
        case ast.Call(func=func, args=[], keywords=[]) if _name(func, imports) == 'auto':
            if kind.custom_auto:
                members.unread.append(
                    f'numbers {name} with its own _generate_next_value_, which the check does not read'
                )
            elif len(members.numbers) < len(members.names) - 1:
                members.unread.append(f'numbers {name} with auto() after a value that the check cannot read')
            else:
                # The default generator adds 1 to the largest value so far, and starts at 1.
                members.numbers[name] = max(members.numbers.values(), default=0) + 1
        case ast.Name(id=earlier) if earlier in members.numbers:
            members.numbers[name] = members.numbers[earlier]
        case _:
            literal = _literal(value)
            if type(literal) is int:
                members.numbers[name] = literal
                members.has_integer_literal = True
            elif literal is _NO_LITERAL or kind.integer:
                members.unread.append(f'gives {name} the value {ast.unparse(value)}, which is no integer literal')
            else:
                members.has_other_literal = True


def _assignments(statement: ast.stmt) -> list[tuple[str, ast.expr]] | None:
    """The names that a statement of a class body binds, with their values; `None` for a statement the check skips."""
    match statement:
        case ast.Expr(value=ast.Constant()) | ast.Pass() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            return []
        case ast.AnnAssign(target=ast.Name(id=name), value=value):
            return [] if value is None else [(name, value)]
        case ast.Assign(targets=targets, value=value):
            pairs = []
            for target in targets:
                if isinstance(target, ast.Name):
                    pairs.append((target.id, value))
                    continue
                elements = target.elts if isinstance(target, ast.Tuple | ast.List) else []
                names = [element.id for element in elements if isinstance(element, ast.Name)]
                values = value.elts if isinstance(value, ast.Tuple | ast.List) else []
                if not names or len(names) != len(elements) or len(values) != len(elements):
                    return None
                pairs.extend(zip(names, values, strict=True))
            return pairs
    return None


def _ignored_names(value: ast.expr) -> set[str] | None:
    """The names that `_ignore_` lists, as a list or as one string; `None` where the check cannot read them."""
    names = _literal(value)
    if isinstance(names, str):
        return set(names.replace(',', ' ').split())
    if isinstance(names, list | tuple) and all(isinstance(name, str) for name in names):
        return set(names)
    return None


def _is_member_name(name: str) -> bool:
    """Whether `enum` makes a member of the name: it does not for a sunder, dunder or private name."""
    sunder = len(name) > 2 and name[0] == name[-1] == '_' and name[1] != '_' and name[-2] != '_'
    dunder = len(name) > 4 and name[:2] == name[-2:] == '__' and name[2] != '_' and name[-3] != '_'
    # The compiler renames a private name `__x` to `_Owner__x`, which `enum` leaves out.
    private = name.startswith('__') and not name.endswith('__')
    return not (sunder or dunder or private)


def _read_members(node: ast.ClassDef, kind: _Kind, imports: Mapping[str, str]) -> _Members:
    """Read the members of an enum body in the order that `enum` binds them."""
    members = _Members()
    ignored: set[str] = set()
    for statement in node.body:
        pairs = _assignments(statement)
        if pairs is None:
            members.unread.append(f'has a statement at line {statement.lineno} that the check does not read')
            continue
        first_member: dict[int, str] = {}  # of each value; `A = B = auto()` makes one value, so B is an alias of A
        for name, value in pairs:
            if name == '_ignore_':
                names = _ignored_names(value)
                if names is None:
                    members.unread.append('has an _ignore_ that the check cannot read')
                ignored = names or set()
            elif _is_member_name(name) and name not in ignored:
                first = first_member.setdefault(id(value), name)
                _read_member(name, ast.Name(id=first) if first in members.numbers else value, kind, imports, members)
    return members


def _base_names(node: ast.ClassDef, imports: Mapping[str, str]) -> set[str]:
    return {name for base in node.bases if (name := _name(base, imports)) is not None}


# The classes of `enum` whose subclass can hold integer members.
_ENUM_CLASSES = frozenset({'Enum', 'IntEnum', 'ReprEnum'})


def _kind(node: ast.ClassDef, imports: Mapping[str, str], enum_bases: Mapping[str, _Kind]) -> _Kind | None:
    """How the check reads the class; `None` for a class that holds no integer members."""
    names = _base_names(node, imports)
    inherited = [enum_bases[name] for name in names if name in enum_bases]
    if names & {'str', 'StrEnum', 'Flag', 'IntFlag'} or not (names & _ENUM_CLASSES or inherited):
        return None
    defined = {statement.name for statement in node.body if isinstance(statement, ast.FunctionDef)}
    defined |= {name for statement in node.body for name, _ in _assignments(statement) or []}
    return _Kind(
        integer='IntEnum' in names
        or 'int' in names
        and bool(names & _ENUM_CLASSES)
        or any(base.integer for base in inherited),
        custom_new='__new__' in defined or any(base.custom_new for base in inherited),
        custom_auto='_generate_next_value_' in defined or any(base.custom_auto for base in inherited),
    )


@dataclass
class _Module:
    imports: dict[str, str] = field(default_factory=dict)  # local name of each name imported from `enum`: its name
    classes: list[tuple[str, ast.ClassDef]] = field(default_factory=list)  # each class, by its qualified name
    enum_calls: list[ast.Call] = field(default_factory=list)  # each call of an enum class


def _enum_bases(modules: Mapping[Path, _Module]) -> dict[str, _Kind]:
    """The memberless enum classes by name, whose kind a subclass takes; bases of one name merge to the strictest."""
    bases: dict[str, _Kind] = {}
    while True:
        found = {}
        for module in modules.values():
            for _, node in module.classes:
                kind = _kind(node, module.imports, bases)
                if kind is not None and not _read_members(node, kind, module.imports).names:
                    found[node.name] = _Kind(*map(max, astuple(kind), astuple(found.get(node.name, kind))))
        if found == bases:
            return bases
        bases = found


def _blocks(statement: ast.stmt) -> Iterator[list[ast.stmt]]:
    """The statement lists nested in a statement: the bodies of if, for, while, with, try and match."""
    for name in ('body', 'orelse', 'finalbody'):
        block = getattr(statement, name, None)
        if isinstance(block, list):
            yield block
    for clause in [*getattr(statement, 'handlers', []), *getattr(statement, 'cases', [])]:
        yield clause.body


def _scan(statements: list[ast.stmt], module: _Module, scope: str = '') -> _Module:
    """Collect the imports from `enum` and the classes from statements, and from the statements nested in them."""
    for statement in statements:
        if isinstance(statement, ast.ImportFrom) and statement.module == 'enum':
            module.imports.update((alias.asname or alias.name, alias.name) for alias in statement.names)
        elif isinstance(statement, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            name = f'{scope}{statement.name}'
            if isinstance(statement, ast.ClassDef):
                module.classes.append((name, statement))
            _scan(statement.body, module, f'{name}.')
        else:
            for block in _blocks(statement):
                _scan(block, module, scope)
    return module


def _words(names: Iterable[str], end: str = r'\b') -> re.Pattern[str]:
    """A pattern that finds any of the names as a whole word, followed by `end`."""
    return re.compile(r'\b(?:' + '|'.join(map(re.escape, names)) + ')' + end)


def _module(path: Path, source: str) -> _Module:
    tree = ast.parse(source, filename=str(path))
    module = _scan(tree.body, _Module())
    names = _ENUM_CLASSES | {local for local, name in module.imports.items() if name in _ENUM_CLASSES}
    # Only a module that calls an enum class by name pays for a walk of each expression.
    if _words(names, end=r'\s*\(').search(source):
        module.enum_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and _name(node.func, module.imports) in _ENUM_CLASSES
        ]
    return module


def _parse(sources: Mapping[Path, str]) -> tuple[dict[Path, _Module], dict[str, _Kind]]:
    """Scan each module that can hold an integer enum, and find the enum bases among them.

    A module that names no enum class holds none, unless it subclasses an enum base, so the parse skips it.
    """
    names_an_enum_class = _words(_ENUM_CLASSES)
    modules = {
        path: _module(path, source)
        for path, source in sources.items()
        if 'Enum' in source and names_an_enum_class.search(source)
    }
    enum_bases = _enum_bases(modules)
    while enum_bases:
        names_a_base = _words(enum_bases)
        more = {
            path: _module(path, source)
            for path, source in sources.items()
            if path not in modules and names_a_base.search(source)
        }
        if not more:
            break
        modules |= more
        enum_bases = _enum_bases(modules)
    return modules, enum_bases


def _problem(kind: _Kind, members: _Members) -> str | None:
    """What breaks the rule in an enum; `None` where it keeps the rule or holds no integer members."""
    if not members.names and not members.unread:
        return None  # an enum base: its subclasses hold the members
    if not kind.integer and (members.has_other_literal or not members.has_integer_literal):
        return None  # a plain Enum of other values, or of numbers that auto() chooses
    if members.unread:
        return members.unread[0]
    zeros = [name for name, number in members.numbers.items() if number == 0 and name != 'INVALID']
    if zeros:
        return f'gives 0 to {", ".join(zeros)}'
    if members.numbers.get('INVALID') != 0:
        return 'has no member INVALID = 0'
    return None


@dataclass(frozen=True)
class Violation:
    path: Path
    line: int
    enum: str
    problem: str


def _enum_calls(path: Path, module: _Module) -> Iterator[Violation]:
    """Each enum that the module creates by a call to an enum class, which the check does not read."""
    for call in module.enum_calls:
        given = next(iter([*call.args[:1], *(word.value for word in call.keywords if word.arg == 'value')]), None)
        name = given.value if isinstance(given, ast.Constant) and isinstance(given.value, str) else '<call>'
        yield Violation(
            path,
            call.lineno,
            name,
            'is made by a call to an enum class, which the check does not read; write a class statement',
        )


def violations(sources: Mapping[Path, str]) -> list[Violation]:
    """Each integer enum that breaks the rule, or that the check cannot read."""
    modules, enum_bases = _parse(sources)
    found = []
    for path, module in sorted(modules.items()):
        for name, node in module.classes:
            kind = _kind(node, module.imports, enum_bases)
            problem = None if kind is None else _problem(kind, _read_members(node, kind, module.imports))
            if problem is not None:
                found.append(Violation(path, node.lineno, name, problem))
        found.extend(_enum_calls(path, module))
    return found


def check(
    sources: Mapping[Path, str], grandfathered: frozenset[tuple[Path, str]]
) -> tuple[list[Violation], list[tuple[Path, str]]]:
    """Split the result into new violations and the grandfathered entries that no longer break the rule."""
    found = violations(sources)
    broken = {(item.path, item.enum) for item in found}
    new = [item for item in found if (item.path, item.enum) not in grandfathered]
    return new, sorted(grandfathered - broken)


RULE = (
    'An integer enum keeps 0 for an INVALID member that no code sets on purpose, and numbers its real values '
    'from 1.\nWhere an outside numbering (a kernel header, a wire protocol, a device register) gives 0 a meaning, '
    'map the outside numbers to members where the value enters, and map an unknown number to INVALID.'
)

LIST_PATH = 'utilities/int_enum_zero_grandfathered.toml'


def grandfathered(text: str) -> frozenset[tuple[Path, str]]:
    """The entries of a list: the TOML maps each path to the names of its enums that break the rule."""
    return frozenset((Path(path), enum) for path, enums in tomllib.loads(text).items() for enum in enums)


def _git(*args: str) -> str | None:
    result = subprocess.run(['git', *args], capture_output=True, text=True, timeout=10, check=False)
    return result.stdout if result.returncode == 0 else None


def _base_list(ref: str) -> tuple[str, frozenset[tuple[Path, str]]] | None:
    """The list at the merge-base with `ref`, or at `ref` itself where they share no history; None names no base."""
    base = (
        _git('merge-base', 'HEAD', ref) or _git('rev-parse', '--verify', '--quiet', f'{ref}^{{commit}}') or ''
    ).strip()
    if not base:
        print(f'base {ref!r} does not resolve; the list is not compared with a base', file=sys.stderr)
        return None
    raw = _git('show', f'{base}:{LIST_PATH}')
    if raw is None:
        print(f'{base} holds no {LIST_PATH}; the list is not compared with a base', file=sys.stderr)
        return None
    return base, grandfathered(raw)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Check that each integer enum keeps 0 for INVALID.')
    parser.add_argument('--base', help='the base ref (else $RATCHET_BASE, else origin/main)')
    args = parser.parse_args(argv)
    root = Path.cwd()
    list_file = root / LIST_PATH
    listed = grandfathered(list_file.read_text()) if list_file.exists() else frozenset()
    sources = {path: (root / path).read_text() for path in python_paths(root)}
    new, stale = check(sources, listed)
    revision, base_listed = _base_list(args.base or os.environ.get('RATCHET_BASE') or 'origin/main') or (None, listed)
    added = sorted(listed - base_listed)
    for item in new:
        print(f'{item.path}:{item.line}: {item.enum} {item.problem}')
    for path, enum in added:
        print(f'{path}: {enum} is not in {LIST_PATH} at {revision}; fix the enum instead of adding an entry')
    if new or added:
        print(RULE)
    for path, enum in stale:
        print(f'{path}: {enum} no longer breaks the rule; remove its entry from {LIST_PATH}')
    return int(bool(new or stale or added))


if __name__ == '__main__':
    raise SystemExit(main())
