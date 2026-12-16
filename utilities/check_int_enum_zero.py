"""Check that each integer enum keeps 0 for an `INVALID` member, without importing the inspected code.

An integer enum is a subclass of `IntEnum`, a subclass of `int` and `Enum`, or an `Enum` whose members all have
literal integer values. A flag enum (`IntFlag`, `Flag`) is exempt: there 0 is the empty set.
"""

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from utilities.check_code_smells import python_paths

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


@dataclass(frozen=True)
class Violation:
    path: Path
    line: int
    enum: str
    problem: str


def _base_names(node: ast.ClassDef) -> set[str]:
    return {
        base.id if isinstance(base, ast.Name) else base.attr
        for base in node.bases
        if isinstance(base, ast.Name | ast.Attribute)
    }


def _is_auto(value: ast.expr) -> bool:
    func = value.func if isinstance(value, ast.Call) else None
    return isinstance(func, ast.Name) and func.id == 'auto' or isinstance(func, ast.Attribute) and func.attr == 'auto'


def _literal_int(value: ast.expr) -> int | None:
    try:
        literal = ast.literal_eval(value)
    except (ValueError, TypeError):
        return None
    return literal if isinstance(literal, int) and not isinstance(literal, bool) else None


def _ignored(value: ast.expr | None) -> set[str]:
    """The names that `_ignore_` lists, as a list of names or as one string of them."""
    try:
        names = () if value is None else ast.literal_eval(value)
    except (ValueError, TypeError):
        return set()
    return set(names.split() if isinstance(names, str) else names)


def _members(node: ast.ClassDef) -> list[tuple[str, ast.expr]]:
    assigned = [
        (statement.targets[0].id, statement.value)
        for statement in node.body
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
    ]
    ignored = _ignored(dict(assigned).get('_ignore_'))
    # Enum leaves out the sunder (_x_), dunder (__x__) and private (__x) names, and the names in `_ignore_`.
    return [
        (name, value)
        for name, value in assigned
        if not (name.startswith('__') or name[0] == name[-1] == '_' or name in ignored)
    ]


def _int_values(node: ast.ClassDef) -> dict[str, int | None] | None:
    """Map each member to its number, `None` where the source does not say.

    `None` for a class that is no integer enum, or an enum base with no members.
    """
    members = _members(node)
    values: dict[str, int | None] = {}
    last: int | None = 0
    for name, value in members:
        if _is_auto(value):
            number = None if last is None else last + 1
        elif isinstance(value, ast.Name) and value.id in values:
            number = values[value.id]
        else:
            number = _literal_int(value)
        values[name] = last = number
    bases = _base_names(node)
    is_integer = 'IntEnum' in bases or {'int', 'Enum'} <= bases
    # A plain Enum counts when its author wrote each number.
    is_numbered = 'Enum' in bases and None not in values.values() and not any(_is_auto(value) for _, value in members)
    return values if members and (is_integer or is_numbered) else None


def _problem(values: Mapping[str, int | None]) -> str | None:
    zeros = [name for name, value in values.items() if value == 0 and name != 'INVALID']
    if zeros:
        return f'gives 0 to {", ".join(zeros)}'
    if values.get('INVALID') != 0:
        return 'has no member INVALID = 0'
    return None


def _classes(tree: ast.AST, scope: str = '') -> Iterator[tuple[str, ast.ClassDef]]:
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            name = f'{scope}{node.name}'
            if isinstance(node, ast.ClassDef):
                yield name, node
            yield from _classes(node, f'{name}.')
        else:
            yield from _classes(node, scope)


def violations(sources: Mapping[Path, str]) -> list[Violation]:
    """Each integer enum that has no `INVALID = 0` member, or gives 0 to another member."""
    found = []
    for path, source in sorted(sources.items()):
        for name, node in _classes(ast.parse(source, filename=str(path))):
            values = _int_values(node)
            problem = None if values is None else _problem(values)
            if problem is not None:
                found.append(Violation(path, node.lineno, name, problem))
    return found


def check(
    sources: Mapping[Path, str], grandfathered: frozenset[tuple[Path, str]]
) -> tuple[list[Violation], list[tuple[Path, str]]]:
    """Split the result into new violations and the grandfathered entries that no longer break the rule."""
    found = violations(sources)
    broken = {(item.path, item.enum) for item in found}
    new = [item for item in found if (item.path, item.enum) not in grandfathered]
    return new, sorted(grandfathered - broken)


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
