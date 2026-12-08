"""The tasks of a RoboDojo checkout, read from its source files.

The env server imports this module as a top-level ``task_catalog`` from its own directory. A RoboDojo task module
imports Isaac Lab, so this module parses the task files and does not import them.
"""

import ast
import re
from pathlib import Path
from typing import Any

import yaml

if __package__:
    from positronic.simulator.env_server import protocol
    from positronic.simulator.robodojo import keys
else:
    import keys
    import protocol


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


def _dimensions(inventory: Path) -> dict[str, str]:
    """The dimension of each base task, from the dimension table of RoboDojo's task inventory."""
    table_name = 'DIMENSION_TASKS'
    for node in ast.parse(inventory.read_text(), filename=str(inventory)).body:
        match node:
            case (
                ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value)
                | ast.Assign(targets=[ast.Name(id=name)], value=value)
            ) if name == table_name:
                table = ast.literal_eval(value)
                return {task: dimension for dimension, names in table.items() for task in names}
    raise ValueError(f'{inventory} has no {table_name}')


def _layout_files(layouts: Path) -> list[list[str]]:
    """The names of the layout files in each layout set under ``layouts``, by the index of the set."""
    sets = sorted(
        (path for path in layouts.iterdir() if path.is_dir() and path.name.isdigit()), key=lambda p: int(p.name)
    )
    if [int(path.name) for path in sets] != list(range(len(sets))):
        raise ValueError(f'the layout sets in {layouts} are {[path.name for path in sets]}, not 0, 1, 2, ...')
    return [[file.name for file in layout_set.iterdir()] for layout_set in sets]


def _layout_count(files: list[str], task: str) -> int:
    """The count of the layouts of ``task`` in one layout set, as RoboDojo's ``SeedManager`` finds them."""
    pattern = re.compile(rf'{re.escape(task)}_\d+\.json')
    return sum(1 for name in files if pattern.fullmatch(name))


def _records(root: Path) -> list[dict[str, Any]]:
    benchmark = root / 'task' / 'RoboDojo'
    index = yaml.safe_load((benchmark / 'config' / '_task.yml').read_text())
    common = index.get('common') or {}
    overrides = index.get('tasks') or {}
    # The episodes of a task that ``_task.yml`` gives no count, as RoboDojo's ``process_config`` reads it.
    default_eval_nums = common.get(keys.RECORD_EVAL_NUMS, 50)
    # RoboDojo's task inventory holds the table of the benchmark's dimensions.
    dimension_of = _dimensions(root / 'scripts' / 'internal' / 'task_inventory.py')
    # RoboDojo's eval configs are in ``env_cfg``. The env takes one action at each tick of the collect rate.
    eval_config = yaml.safe_load((root / 'env_cfg' / f'{keys.EVAL_CONFIG}.yml').read_text())
    control_dt = 1.0 / eval_config[keys.EVAL_CONFIG_OBSERVATION][keys.EVAL_CONFIG_COLLECT_FREQ]
    # RoboDojo's eval reads the layouts of each set from its assets, under the name of its eval config.
    layout_files = _layout_files(root / 'Assets' / 'Eval_Layout' / 'RoboDojo' / eval_config[keys.EVAL_CONFIG_NAME])
    records = []
    for file in sorted((benchmark / 'tasks').glob('*.py')):
        if file.name == '__init__.py':
            continue
        name = file.stem
        tree = ast.parse(file.read_text(), filename=str(file))
        eval_nums = (overrides.get(name) or {}).get(keys.RECORD_EVAL_NUMS, default_eval_nums)
        records.append({
            keys.RECORD_NAME: name,
            protocol.TASK_INSTRUCTION: _first_template(tree),
            keys.RECORD_STEP_LIMIT: _step_limit(tree, file),
            keys.RECORD_EVAL_NUMS: int(eval_nums),
            # A ``_random`` task is in the dimension of the task that its name extends.
            keys.RECORD_DIMENSION: dimension_of.get(name.removesuffix('_random')),
            keys.RECORD_CONTROL_DT: control_dt,
            keys.RECORD_LAYOUTS: [_layout_count(files, name) for files in layout_files],
        })
    return records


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
