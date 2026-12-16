"""Check that each integer enum keeps 0 for an `INVALID` member, without importing the inspected code.

An integer enum subclasses `IntEnum`, or `int` and `Enum`, or is an `Enum` with an integer literal for a member; a
flag enum is exempt. The check reads the members as `enum` does in Python 3.11 to 3.13, and reports each form that
it cannot read.
"""

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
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
        case ast.Expr() | ast.Pass() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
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
        for name, value in pairs:
            if name == '_ignore_':
                names = _ignored_names(value)
                if names is None:
                    members.unread.append('has an _ignore_ that the check cannot read')
                ignored = names or set()
            elif _is_member_name(name) and name not in ignored:
                _read_member(name, value, kind, imports, members)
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


def _enum_bases(
    classes: list[tuple[Path, str, ast.ClassDef]], imports: Mapping[Path, Mapping[str, str]]
) -> dict[str, _Kind]:
    """The enum classes without members, by name. A subclass of one holds the members and takes its kind."""
    bases: dict[str, _Kind] = {}
    while True:
        found = {}
        for path, _, node in classes:
            kind = _kind(node, imports[path], bases)
            if kind is not None and not _read_members(node, kind, imports[path]).names:
                found[node.name] = kind
        if found == bases:
            return bases
        bases = found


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


def _enum_imports(tree: ast.Module) -> dict[str, str]:
    """Map the local name of each name that the module imports from `enum` to its name there."""
    return {
        alias.asname or alias.name: alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == 'enum'
        for alias in node.names
    }


def _classes(tree: ast.AST, scope: str = '') -> Iterator[tuple[str, ast.ClassDef]]:
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            name = f'{scope}{node.name}'
            if isinstance(node, ast.ClassDef):
                yield name, node
            yield from _classes(node, f'{name}.')
        else:
            yield from _classes(node, scope)


@dataclass(frozen=True)
class Violation:
    path: Path
    line: int
    enum: str
    problem: str


def _enum_calls(path: Path, tree: ast.Module, imports: Mapping[str, str]) -> Iterator[Violation]:
    """Each enum that the module creates by a call to an enum class, which the check does not read."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args and _name(node.func, imports) in _ENUM_CLASSES:
            first = node.args[0]
            name = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else '<call>'
            yield Violation(
                path,
                node.lineno,
                name,
                'is made by a call to an enum class, which the check does not read; write a class statement',
            )


def violations(sources: Mapping[Path, str]) -> list[Violation]:
    """Each integer enum that breaks the rule, or that the check cannot read."""
    trees = {path: ast.parse(source, filename=str(path)) for path, source in sorted(sources.items())}
    imports = {path: _enum_imports(tree) for path, tree in trees.items()}
    classes = [(path, name, node) for path, tree in trees.items() for name, node in _classes(tree)]
    enum_bases = _enum_bases(classes, imports)
    found = []
    for path, name, node in classes:
        kind = _kind(node, imports[path], enum_bases)
        problem = None if kind is None else _problem(kind, _read_members(node, kind, imports[path]))
        if problem is not None:
            found.append(Violation(path, node.lineno, name, problem))
    for path, tree in trees.items():
        found.extend(_enum_calls(path, tree, imports[path]))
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

# Enums that break the rule. A fixed enum leaves this list, and a new enum never joins it.
GRANDFATHERED = frozenset({
    (Path('model_server/positronic_model_server/protocol.py'), 'ProtocolVersion'),
    (Path('pimm/world.py'), 'TransportMode'),
    (Path('positronic/cli/account/gateway.py'), 'Fault'),
    (Path('positronic/drivers/gripper/robotiq.py'), 'Activation'),
    (Path('positronic/drivers/gripper/robotiq.py'), 'Fingers'),
    (Path('positronic/drivers/roboarm/__init__.py'), 'RobotStatus'),
    (Path('positronic/drivers/roboarm/cron/controller.py'), 'MotionMode'),
    (Path('positronic/drivers/roboarm/cron/controller.py'), 'PowerState'),
    (Path('positronic/drivers/roboarm/yam/chain_log.py'), 'MotorStatus'),
    (Path('positronic/telemetry.py'), 'Level'),
    (Path('positronic/teleop/service.py'), 'Button'),
})


def main() -> int:
    root = Path.cwd()
    sources = {path: (root / path).read_text() for path in python_paths(root)}
    new, stale = check(sources, GRANDFATHERED)
    for item in new:
        print(f'{item.path}:{item.line}: {item.enum} {item.problem}')
    if new:
        print(RULE)
    this_file = Path(*Path(__file__).parts[-2:])
    for path, enum in stale:
        print(f'{path}: {enum} no longer breaks the rule; remove its entry from GRANDFATHERED in {this_file}')
    return int(bool(new or stale))


if __name__ == '__main__':
    raise SystemExit(main())
