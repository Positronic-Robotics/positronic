import subprocess
from pathlib import Path

import pytest

from utilities import check_int_enum_zero
from utilities.check_int_enum_zero import Violation, check, violations


def problems(source: str) -> list[tuple[str, str]]:
    return [(item.enum, item.problem) for item in violations({Path('module.py'): source})]


@pytest.mark.parametrize(
    'header', ['from enum import IntEnum\nclass State(IntEnum):', 'import enum\nclass State(enum.IntEnum):']
)
def test_an_integer_enum_with_invalid_at_zero_passes(header):
    assert not problems(f'{header}\n    INVALID = 0\n    IDLE = 1\n    RUN = 2\n')


@pytest.mark.parametrize(
    'header',
    [
        'class State(IntEnum):',
        'class State(enum.IntEnum):',
        'class State(int, Enum):',
        'class State(Enum):',
        'class State(enum.Enum):',
    ],
)
def test_a_real_value_at_zero_is_reported(header):
    assert problems(f'{header}\n    IDLE = 0\n    RUN = 1\n') == [('State', 'gives 0 to IDLE')]


def test_an_integer_enum_without_a_zero_member_is_reported():
    assert problems('class State(IntEnum):\n    IDLE = 1\n    RUN = 2\n') == [('State', 'has no member INVALID = 0')]


def test_an_alias_of_invalid_is_reported():
    source = 'class State(IntEnum):\n    INVALID = 0\n    IDLE = 0\n    RUN = 1\n'
    assert problems(source) == [('State', 'gives 0 to IDLE')]


def test_an_alias_by_name_takes_the_value_of_its_member():
    source = 'class State(IntEnum):\n    INVALID = 0\n    IDLE = INVALID\n    RUN = 1\n    GO = RUN\n'
    assert problems(source) == [('State', 'gives 0 to IDLE')]


def test_names_in_ignore_are_not_members():
    assert not problems("class State(IntEnum):\n    _ignore_ = ['IDLE']\n    INVALID = 0\n    IDLE = 0\n")
    assert not problems("class State(IntEnum):\n    _ignore_ = 'IDLE RUN'\n    INVALID = 0\n    IDLE = 0\n")


def test_auto_numbers_from_the_member_before():
    assert not problems('class State(IntEnum):\n    INVALID = 0\n    IDLE = auto()\n    RUN = enum.auto()\n')
    assert problems('class State(IntEnum):\n    IDLE = auto()\n    RUN = auto()\n') == [
        ('State', 'has no member INVALID = 0')
    ]


@pytest.mark.parametrize(
    'source',
    [
        'class Errors(IntFlag):\n    NONE = 0\n    BUS = 1\n',
        'class Errors(enum.Flag):\n    NONE = 0\n    BUS = 1\n',
        'class Color(Enum):\n    RED = "red"\n',
        'class Color(Enum):\n    RED = auto()\n    GREEN = auto()\n',
        'class Color(StrEnum):\n    RED = "red"\n',
        'class Point:\n    x = 0\n',
    ],
)
def test_flag_enums_and_other_classes_are_exempt(source):
    assert not problems(source)


def test_sunder_dunder_and_private_names_are_not_members():
    assert not problems('class State(IntEnum):\n    _ignore_ = []\n    __x__ = 0\n    __y = 0\n    INVALID = 0\n')


def test_a_name_with_one_leading_underscore_is_a_member():
    assert problems('class State(IntEnum):\n    _IDLE = 0\n    RUN = 1\n') == [('State', 'gives 0 to _IDLE')]


def test_an_enum_base_without_members_is_not_checked():
    assert not problems('class Base(IntEnum):\n    def describe(self):\n        return self.name\n')


def test_a_nested_enum_is_named_by_its_scope():
    source = (
        'class Driver:\n    class State(IntEnum):\n        IDLE = 0\n\n'
        'def make():\n    class Mode(IntEnum):\n        A = 0\n'
    )
    assert problems(source) == [('Driver.State', 'gives 0 to IDLE'), ('make.Mode', 'gives 0 to A')]


def test_check_splits_new_violations_from_stale_entries():
    sources = {
        Path('old.py'): 'class Known(IntEnum):\n    IDLE = 0\n',
        Path('new.py'): 'class Added(IntEnum):\n    IDLE = 0\n',
        Path('fixed.py'): 'class Fixed(IntEnum):\n    INVALID = 0\n    IDLE = 1\n',
    }
    grandfathered = frozenset({(Path('old.py'), 'Known'), (Path('fixed.py'), 'Fixed'), (Path('gone.py'), 'Gone')})
    new, stale = check(sources, grandfathered)
    assert new == [Violation(Path('new.py'), 1, 'Added', 'gives 0 to IDLE')]
    assert stale == [(Path('fixed.py'), 'Fixed'), (Path('gone.py'), 'Gone')]


def test_main_fails_with_the_rule_and_each_stale_entry(tmp_path, monkeypatch, capsys):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'robot.py').write_text('from enum import IntEnum\n\n\nclass Status(IntEnum):\n    AVAILABLE = 0\n')
    subprocess.run(['git', '-C', str(tmp_path), 'add', 'robot.py'], check=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(check_int_enum_zero, 'GRANDFATHERED', frozenset({(Path('gone.py'), 'Gone')}))

    assert check_int_enum_zero.main() == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == 'robot.py:4: Status gives 0 to AVAILABLE'
    assert lines[1:3] == check_int_enum_zero.RULE.splitlines()
    assert lines[3].startswith('gone.py: Gone no longer breaks the rule; remove its entry from GRANDFATHERED')


def test_main_passes_on_an_enum_that_keeps_the_rule(tmp_path, monkeypatch, capsys):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'robot.py').write_text('from enum import IntEnum\n\n\nclass Status(IntEnum):\n    INVALID = 0\n')
    subprocess.run(['git', '-C', str(tmp_path), 'add', 'robot.py'], check=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(check_int_enum_zero, 'GRANDFATHERED', frozenset())

    assert check_int_enum_zero.main() == 0
    assert capsys.readouterr().out == ''
