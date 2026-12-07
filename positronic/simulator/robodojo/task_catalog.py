"""The tasks of a RoboDojo checkout, read from its source files.

The env server imports this module as a top-level ``task_catalog`` from its own directory. A RoboDojo task module
imports Isaac Lab, so this module parses the task files and does not import them.
"""

import ast
from pathlib import Path
from typing import Any

import yaml

if __package__:
    from positronic.simulator.env_server import protocol
    from positronic.simulator.robodojo import keys
else:
    import keys
    import protocol

_TASK_DIR = Path('task') / 'RoboDojo' / 'tasks'
_TASK_INDEX = Path('task') / 'RoboDojo' / 'config' / '_task.yml'
# RoboDojo's task inventory holds the table of the benchmark's dimensions.
_INVENTORY = Path('scripts') / 'internal' / 'task_inventory.py'
_DIMENSION_TABLE = 'DIMENSION_TASKS'
# A ``_random`` task is in the dimension of the task that its name extends.
_RANDOM_SUFFIX = '_random'
# The episodes of a task that ``_task.yml`` gives no count, as RoboDojo's ``process_config`` reads it.
_DEFAULT_EVAL_NUMS = 50
# RoboDojo's eval configs. The env takes one action at each tick of the collect rate.
_EVAL_CONFIG_DIR = Path('env_cfg')


def tasks(root: Path, spec: dict[str, Any]) -> list[dict[str, Any]]:
    """The records of the tasks in the RoboDojo checkout at ``root`` that ``spec`` selects.

    ``spec`` selects by ``keys.SELECT_TASK``, a task name or a list of them, and by ``keys.SELECT_DIMENSION``. An absent
    key selects every task. An unknown key, task or dimension raises ``ValueError``.
    """
    if unknown := sorted(set(spec) - {keys.SELECT_TASK, keys.SELECT_DIMENSION}):
        raise ValueError(f'a RoboDojo selection has no key {unknown}')
    records = {record[keys.RECORD_NAME]: record for record in _records(root)}
    selected = list(records.values())
    if (names := spec.get(keys.SELECT_TASK)) is not None:
        names = [names] if isinstance(names, str) else list(names)
        if missing := [name for name in names if name not in records]:
            raise ValueError(f'RoboDojo has no task {missing}')
        selected = [records[name] for name in names]
    if (dimension := spec.get(keys.SELECT_DIMENSION)) is not None:
        dimensions = {record[keys.RECORD_DIMENSION] for record in records.values()} - {None}
        if dimension not in dimensions:
            raise ValueError(f'RoboDojo has no dimension {dimension!r}; its dimensions are {sorted(dimensions)}')
        selected = [record for record in selected if record[keys.RECORD_DIMENSION] == dimension]
    return selected


def _records(root: Path) -> list[dict[str, Any]]:
    index = yaml.safe_load((root / _TASK_INDEX).read_text())
    common = index.get('common') or {}
    overrides = index.get('tasks') or {}
    dimension_of = _dimensions(root / _INVENTORY)
    eval_config = yaml.safe_load((root / _EVAL_CONFIG_DIR / f'{keys.EVAL_CONFIG}.yml').read_text())
    control_dt = 1.0 / eval_config[keys.EVAL_CONFIG_OBSERVATION][keys.EVAL_CONFIG_COLLECT_FREQ]
    records = []
    for file in sorted((root / _TASK_DIR).glob('*.py')):
        if file.name == '__init__.py':
            continue
        name = file.stem
        tree = ast.parse(file.read_text(), filename=str(file))
        eval_nums = (overrides.get(name) or {}).get('eval_nums', common.get('eval_nums', _DEFAULT_EVAL_NUMS))
        records.append({
            keys.RECORD_NAME: name,
            protocol.TASK_INSTRUCTION: _first_template(tree),
            keys.RECORD_STEP_LIMIT: _step_limit(tree, file),
            keys.RECORD_EVAL_NUMS: int(eval_nums),
            keys.RECORD_DIMENSION: dimension_of.get(name.removesuffix(_RANDOM_SUFFIX)),
            keys.RECORD_CONTROL_DT: control_dt,
        })
    return records


def _step_limit(tree: ast.Module, file: Path) -> int:
    """The integer that the task assigns to ``self.step_lim``."""
    values = {
        node.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and any(
            isinstance(target, ast.Attribute)
            and target.attr == 'step_lim'
            and isinstance(target.value, ast.Name)
            and target.value.id == 'self'
            for target in node.targets
        )
    }
    if len(values) != 1 or not isinstance(step_limit := next(iter(values)), int):
        raise ValueError(f'{file} sets step_lim to {sorted(map(repr, values))}, and the catalog reads one integer')
    return step_limit


def _first_template(tree: ast.Module) -> str:
    """The first text template of the task's ``gen_instruction``.

    A task that builds its text from the layout has no text before a reset, and gets ``''``. The reset frame of each
    task carries the text that the reset draws as ``goal``.
    """
    for function in ast.walk(tree):
        if isinstance(function, ast.FunctionDef) and function.name == 'gen_instruction':
            for template in _returned_lists(function):
                if template.elts and isinstance(first := template.elts[0], ast.Constant):
                    if isinstance(first.value, str):
                        return first.value
    return ''


def _returned_lists(function: ast.FunctionDef) -> list[ast.List]:
    """The list literals that ``function`` returns, directly or through a name that it assigns a list to."""
    assigned: dict[str, list[ast.List]] = {}
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned.setdefault(target.id, []).append(node.value)
    lists = []
    for node in ast.walk(function):
        if isinstance(node, ast.Return) and isinstance(node.value, ast.List):
            lists.append(node.value)
        elif isinstance(node, ast.Return) and isinstance(node.value, ast.Name):
            lists.extend(assigned.get(node.value.id, []))
    return lists


def _dimensions(inventory: Path) -> dict[str, str]:
    """The dimension of each base task, from the dimension table of RoboDojo's task inventory."""
    for node in ast.parse(inventory.read_text(), filename=str(inventory)).body:
        match node:
            case (
                ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value)
                | ast.Assign(targets=[ast.Name(id=name)], value=value)
            ) if name == _DIMENSION_TABLE:
                table = ast.literal_eval(value)
                return {task: dimension for dimension, names in table.items() for task in names}
    raise ValueError(f'{inventory} has no {_DIMENSION_TABLE}')
