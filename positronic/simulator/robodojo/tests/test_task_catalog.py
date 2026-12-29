"""The task records that the catalog reads from a RoboDojo checkout, checked on a small stand-in checkout."""

import textwrap
from pathlib import Path
from typing import Any

import pytest

from positronic.simulator.env_server import protocol
from positronic.simulator.robodojo import keys, task_catalog


@pytest.fixture
def root(tmp_path: Path) -> Path:
    tasks = tmp_path / 'task' / 'RoboDojo' / 'tasks'
    tasks.mkdir(parents=True)
    (tmp_path / 'task' / 'RoboDojo' / 'config').mkdir()
    (tmp_path / 'task' / 'RoboDojo' / 'config' / '_task.yml').write_text(
        textwrap.dedent("""
            common:
              robot_config: "dual_x5"
              eval_nums: 50
            tasks:
              stack_bowls:
                eval_nums: 25
              stack_bowls_random:
                eval_nums: 25
        """)
    )
    (tmp_path / 'scripts' / 'internal').mkdir(parents=True)
    (tmp_path / 'scripts' / 'internal' / 'task_inventory.py').write_text(
        textwrap.dedent("""
            DIMENSION_TASKS: dict[str, tuple[str, ...]] = {
                "generalization": ("stack_bowls",),
                "open": ("stack_blocks_by_language",),
            }
        """)
    )
    (tmp_path / 'env_cfg').mkdir()
    (tmp_path / 'env_cfg' / f'{keys.EVAL_CONFIG}.yml').write_text(
        textwrap.dedent("""
            config_name: arx_x5
            observation:
              collect_freq: 25
        """)
    )
    literal_task = textwrap.dedent("""
        class {name}:
            def __init__(self):
                self.step_lim = {step_limit}

            def gen_instruction(self, env_idx):
                templates = ["{text}", "Another phrasing."]
                return templates
    """)
    for name, step_limit, text in [
        ('stack_bowls', 800, 'Stack the three bowls together.'),
        ('stack_bowls_random', 800, 'Stack the three bowls together.'),
        ('make_coffee', 300, 'Make coffee.'),
    ]:
        (tasks / f'{name}.py').write_text(literal_task.format(name=name, step_limit=step_limit, text=text))
    (tasks / 'stack_blocks_by_language.py').write_text(
        textwrap.dedent("""
            class stack_blocks_by_language:
                def __init__(self):
                    self.step_lim = 400

                def gen_instruction(self, env_idx):
                    colors = ["blue", "green"]
                    templates = [f"stack {colors[0]} on {colors[1]}"]
                    return templates
        """)
    )
    (tasks / '__init__.py').write_text('')
    layouts = tmp_path / 'Assets' / 'Eval_Layout' / 'RoboDojo' / 'arx_x5'
    for layout_set, count in enumerate([3, 2]):
        (layouts / str(layout_set)).mkdir(parents=True)
        for layout in range(count):
            (layouts / str(layout_set) / f'stack_bowls_{layout}.json').write_text('{}')
        (layouts / str(layout_set) / 'stack_bowls_random_0.json').write_text('{}')
    return tmp_path


def _names(records: list[dict]) -> list[str]:
    return [record[keys.RECORD_NAME] for record in records]


def test_the_catalog_lists_each_task_file(root: Path):
    assert _names(task_catalog.tasks(root, {})) == [
        'make_coffee',
        'stack_blocks_by_language',
        'stack_bowls',
        'stack_bowls_random',
    ]


def test_a_record_holds_the_step_limit_the_episodes_the_action_period_the_layouts_and_the_first_text_of_its_task(
    root: Path,
):
    (record,) = task_catalog.tasks(root, {keys.SELECT_TASK: 'stack_bowls'})

    assert record == {
        keys.RECORD_NAME: 'stack_bowls',
        protocol.TASK_INSTRUCTION: 'Stack the three bowls together.',
        keys.RECORD_STEP_LIMIT: 800,
        keys.RECORD_EVAL_NUMS: 25,
        keys.RECORD_DIMENSION: 'generalization',
        keys.RECORD_CONTROL_DT: 0.04,
        keys.RECORD_LAYOUTS: [3, 2],
    }


def test_a_task_with_no_episode_count_of_its_own_takes_the_common_count(root: Path):
    (record,) = task_catalog.tasks(root, {keys.SELECT_TASK: 'make_coffee'})

    assert record[keys.RECORD_EVAL_NUMS] == 50
    assert record[keys.RECORD_DIMENSION] is None


def test_the_layouts_of_a_task_are_the_files_of_its_name_in_each_layout_set(root: Path):
    records = task_catalog.tasks(root, {keys.SELECT_TASK: ['stack_bowls', 'stack_bowls_random', 'make_coffee']})

    assert [record[keys.RECORD_LAYOUTS] for record in records] == [[3, 2], [1, 1], [0, 0]]


def test_layout_sets_with_a_gap_in_their_numbers_are_refused(root: Path):
    (root / 'Assets' / 'Eval_Layout' / 'RoboDojo' / 'arx_x5' / '3').mkdir()

    with pytest.raises(ValueError, match='layout sets'):
        task_catalog.tasks(root, {})


def test_a_random_task_is_in_the_dimension_of_its_base_task(root: Path):
    (record,) = task_catalog.tasks(root, {keys.SELECT_TASK: 'stack_bowls_random'})

    assert record[keys.RECORD_DIMENSION] == 'generalization'


def test_a_task_that_builds_its_text_from_the_layout_lists_no_text(root: Path):
    (record,) = task_catalog.tasks(root, {keys.SELECT_TASK: 'stack_blocks_by_language'})

    assert record[protocol.TASK_INSTRUCTION] == ''


def test_a_selection_names_tasks_in_its_own_order(root: Path):
    records = task_catalog.tasks(root, {keys.SELECT_TASK: ['stack_bowls_random', 'make_coffee']})

    assert _names(records) == ['stack_bowls_random', 'make_coffee']


def test_a_selection_by_dimension_holds_the_tasks_of_that_dimension(root: Path):
    records = task_catalog.tasks(root, {keys.SELECT_DIMENSION: 'generalization'})

    assert _names(records) == ['stack_bowls', 'stack_bowls_random']


@pytest.mark.parametrize(
    ('spec', 'match'),
    [
        ({keys.SELECT_TASK: 'fold_laundry'}, 'no task'),
        ({keys.SELECT_DIMENSION: 'speed'}, 'no dimension'),
        ({'robot': 'yam'}, 'no key'),
    ],
)
def test_an_unknown_selection_is_refused(root: Path, spec: dict[str, Any], match: str):
    with pytest.raises(ValueError, match=match):
        task_catalog.tasks(root, spec)


def test_a_task_whose_step_limit_is_no_integer_is_refused(root: Path):
    file = root / 'task' / 'RoboDojo' / 'tasks' / 'make_coffee.py'
    file.write_text(
        textwrap.dedent("""
        class make_coffee:
            def __init__(self, limit):
                self.step_lim = limit
        """)
    )

    with pytest.raises(ValueError, match='step_lim'):
        task_catalog.tasks(root, {})
