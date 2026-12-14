import ast
from importlib.util import resolve_name
from pathlib import Path

_POLICY_ROOT = Path(__file__).resolve().parent.parent
_HARNESS = 'positronic.policy.harness'
# The harness runs a policy, so the policy code does not import it. A test and an example script run a harness.
_USERS = frozenset({'tests', 'examples'})


def _imported(path: Path) -> set[str]:
    """The absolute module names that ``path`` imports, with each name of a ``from`` import joined to its module."""
    package = '.'.join(('positronic', 'policy', *path.relative_to(_POLICY_ROOT).parent.parts))
    names = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name('.' * node.level + (node.module or ''), package)
            names.add(module)
            names.update(f'{module}.{alias.name}' for alias in node.names)
    return names


def _imports_the_harness(path: Path) -> bool:
    return any(name == _HARNESS or name.startswith(f'{_HARNESS}.') for name in _imported(path))


def test_no_policy_module_imports_the_harness():
    modules = [path for path in _POLICY_ROOT.rglob('*.py') if path.relative_to(_POLICY_ROOT).parts[0] not in _USERS]
    offenders = [
        str(path.relative_to(_POLICY_ROOT))
        for path in modules
        if path.name != 'harness.py' and _imports_the_harness(path)
    ]
    assert not offenders, f'These modules import the harness: {offenders}'
