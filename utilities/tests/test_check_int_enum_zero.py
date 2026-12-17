import enum
import subprocess
from pathlib import Path

import pytest

from utilities import check_int_enum_zero
from utilities.check_int_enum_zero import Violation, check, violations

HEADER = 'import enum\nfrom enum import Enum, IntEnum, auto, member, nonmember\n'


def problems(source: str) -> list[tuple[str, str]]:
    return [(item.enum, item.problem) for item in violations({Path('module.py'): HEADER + source})]


def runtime_problems(source: str) -> list[tuple[str, str]]:
    """The verdict on the members that the running Python makes of each enum in the source."""
    namespace = {}
    exec(HEADER + source, namespace)
    found = []
    for name, value in namespace.items():
        if not (isinstance(value, type) and issubclass(value, enum.Enum)) or not value.__members__:
            continue
        zeros = [member for member, item in value.__members__.items() if item.value == 0 and member != 'INVALID']
        if zeros:
            found.append((name, f'gives 0 to {", ".join(zeros)}'))
        elif 'INVALID' not in value.__members__ or value.__members__['INVALID'].value != 0:
            found.append((name, 'has no member INVALID = 0'))
    return found


# One source for each form in which a class body binds, skips or aliases a member, as `enum` reads it.
FORMS = {
    'plain assignment': 'class State(IntEnum):\n    INVALID = 0\n    IDLE = 1\n',
    'real value at 0': 'class State(IntEnum):\n    IDLE = 0\n    RUN = 1\n',
    'no member at 0': 'class State(IntEnum):\n    IDLE = 1\n    RUN = 2\n',
    'enum.IntEnum': 'class State(enum.IntEnum):\n    IDLE = 0\n',
    'int and Enum': 'class State(int, Enum):\n    IDLE = 0\n',
    'imported under another name': 'from enum import IntEnum as Numbered\nclass State(Numbered):\n    IDLE = 0\n',
    'annotated assignment': 'class State(IntEnum):\n    INVALID = 0\n    IDLE: int = 0\n    RUN: int\n',
    'several targets': 'class State(IntEnum):\n    INVALID = 0\n    A = B = 1\n    C, D = 2, 0\n',
    'several targets of one auto()': 'class State(IntEnum):\n    INVALID = -1\n    A = B = auto()\n    C = auto()\n',
    'a docstring and an ellipsis': 'class State(IntEnum):\n    """The state."""\n    ...\n    INVALID = 0\n',
    'auto from 1': 'class State(IntEnum):\n    IDLE = auto()\n    RUN = enum.auto()\n',
    'auto after INVALID': 'class State(IntEnum):\n    INVALID = 0\n    IDLE = auto()\n',
    'auto after the largest value': (
        'class State(IntEnum):\n    INVALID = 0\n    RUN = 2\n    NEGATIVE = -1\n    NEXT = auto()\n'
    ),
    'auto after an alias': 'class State(IntEnum):\n    RUN = -1\n    INVALID = -1\n    NEXT = auto()\n',
    'alias by value': 'class State(IntEnum):\n    INVALID = 0\n    IDLE = 0\n',
    'alias by name': 'class State(IntEnum):\n    INVALID = 0\n    IDLE = INVALID\n    RUN = 1\n    GO = RUN\n',
    'member()': 'class State(IntEnum):\n    INVALID = 0\n    IDLE = member(0)\n',
    '_ignore_ as a list': "class State(IntEnum):\n    _ignore_ = ['helper']\n    helper = 0\n    INVALID = 0\n",
    '_ignore_ as a string': "class State(IntEnum):\n    _ignore_ = 'a, b'\n    a = 0\n    b = 0\n    INVALID = 0\n",
    'sunder and dunder names': (
        "class State(IntEnum):\n    _order_ = 'INVALID RUN'\n    __doc__ = 'text'\n    INVALID = 0\n    RUN = 1\n"
    ),
    'private name': 'class State(IntEnum):\n    __hidden = 0\n    INVALID = 0\n',
    'names with one underscore': 'class State(IntEnum):\n    INVALID = 0\n    _IDLE = 0\n    _ = 5\n    _x__ = 6\n',
    'functions and descriptors': (
        'class State(IntEnum):\n'
        '    INVALID = 0\n'
        '    twice = lambda self: 2 * self\n'
        '    zero = nonmember(0)\n'
        "    label = enum.property(lambda self: 'label')\n"
        '    size = staticmethod(len)\n'
        '    def describe(self):\n'
        '        return 0\n'
        '    @classmethod\n'
        '    def unset(cls):\n'
        '        return cls.INVALID\n'
    ),
    'enum base without members': (
        'class Base(IntEnum):\n    def describe(self):\n        return self.name\n\nclass State(Base):\n    IDLE = 0\n'
    ),
}


@pytest.mark.parametrize('source', FORMS.values(), ids=FORMS.keys())
def test_the_check_reads_each_form_as_python_does(source):
    assert problems(source) == runtime_problems(source)


def test_a_nested_enum_is_named_by_its_scope():
    source = (
        'class Driver:\n    class State(IntEnum):\n        IDLE = 0\n\n'
        'def make():\n    class Mode(IntEnum):\n        A = 0\n'
    )
    assert problems(source) == [('Driver.State', 'gives 0 to IDLE'), ('make.Mode', 'gives 0 to A')]


def test_a_subclass_of_an_enum_base_in_a_module_without_an_enum_class_is_checked():
    sources = {
        Path('base.py'): 'from enum import IntEnum\nclass Base(IntEnum):\n    def describe(self):\n        return 0\n',
        Path('state.py'): 'from base import Base\nclass State(Base):\n    IDLE = 0\n',
    }
    assert violations(sources) == [Violation(Path('state.py'), 2, 'State', 'gives 0 to IDLE')]


@pytest.mark.parametrize('order', [1, -1])
def test_enum_bases_of_one_name_in_two_modules_give_their_subclasses_the_strictest_kind(order):
    sources = {
        Path('numbered.py'): (
            'from enum import IntEnum, auto\nclass Base(IntEnum):\n    pass\nclass State(Base):\n    IDLE = auto()\n'
        ),
        Path('named.py'): 'from enum import Enum\nclass Base(Enum):\n    pass\n',
    }
    found = violations(dict(list(sources.items())[::order]))
    assert found == [Violation(Path('numbered.py'), 4, 'State', 'has no member INVALID = 0')]


def test_a_module_that_names_no_enum_class_is_not_parsed():
    assert not violations({Path('other.py'): 'class Color(StrEnum):\n    def (:\n'})


def test_a_class_nested_in_an_enum_is_no_member():
    # Python 3.13 keeps it as a plain attribute; before 3.13 an integer enum fails at import with one.
    assert not problems('class State(IntEnum):\n    INVALID = 0\n    class Helper:\n        pass\n')


@pytest.mark.parametrize(
    'source',
    [
        'class Errors(enum.IntFlag):\n    NONE = 0\n',
        'class Errors(enum.Flag):\n    NONE = 0\n',
        'class Errors(int, enum.Flag):\n    NONE = 0\n',
        'class Color(enum.StrEnum):\n    RED = "red"\n',
        'class Color(str, Enum):\n    RED = "red"\n',
        'class Color(Enum):\n    RED = "red"\n    GREEN = 0\n',
        'class Color(Enum):\n    RED = auto()\n    GREEN = auto()\n',
        'class Color(Enum):\n    RED = Rgb(255, 0, 0)\n',
        (
            'class Color(Enum):\n    def __new__(cls, value, label):\n        return object.__new__(cls)\n'
            '    RED = 0, "red"\n'
        ),
        'class Point:\n    x = 0\n',
    ],
)
def test_flag_enums_and_enums_of_other_values_are_exempt(source):
    assert not problems(source)


def test_a_plain_enum_with_an_integer_literal_is_checked():
    assert problems('class Fingers(Enum):\n    MOVING = 0\n    STOPPED = auto()\n') == [
        ('Fingers', 'gives 0 to MOVING')
    ]


@pytest.mark.parametrize(
    ('source', 'problem'),
    [
        ('class State(IntEnum):\n    IDLE = BASE\n', 'gives IDLE the value BASE, which is no integer literal'),
        ('class State(IntEnum):\n    IDLE = 1 << 2\n', 'gives IDLE the value 1 << 2, which is no integer literal'),
        ('class State(IntEnum):\n    IDLE = "0"\n', "gives IDLE the value '0', which is no integer literal"),
        (
            'class State(Enum):\n    IDLE = 0\n    RUN = make()\n',
            'gives RUN the value make(), which is no integer literal',
        ),
        (
            'class State(IntEnum):\n    IDLE = BASE\n    RUN = auto()\n',
            'gives IDLE the value BASE, which is no integer literal',
        ),
        (
            'class State(IntEnum):\n    def __new__(cls, value):\n        return int.__new__(cls, value - 1)\n'
            '    IDLE = 1\n',
            'sets the value of IDLE in __new__, which the check does not read',
        ),
        (
            'class State(IntEnum):\n    @staticmethod\n'
            '    def _generate_next_value_(name, start, count, last_values):\n        return count\n'
            '    IDLE = auto()\n',
            'numbers IDLE with its own _generate_next_value_, which the check does not read',
        ),
        (
            'class State(Enum):\n    def __new__(cls, value):\n        member = object.__new__(cls)\n'
            '        member._value_ = value\n        return member\n    IDLE = 0\n',
            'sets the value of IDLE in __new__, which the check does not read',
        ),
        (
            'class Base(IntEnum):\n    def __new__(cls, value):\n        return int.__new__(cls, value)\n\n'
            'class State(Base):\n    IDLE = 1\n',
            'sets the value of IDLE in __new__, which the check does not read',
        ),
        (
            'class State(IntEnum):\n    INVALID = 0\n    if True:\n        IDLE = 0\n',
            'has a statement at line 5 that the check does not read',
        ),
        (
            'class State(IntEnum):\n    _ignore_ = NAMES\n    INVALID = 0\n',
            'has an _ignore_ that the check cannot read',
        ),
        (
            "class State(IntEnum):\n    INVALID = 0\n    locals().update({'IDLE': 0})\n",
            'has a statement at line 5 that the check does not read',
        ),
        (
            "State = IntEnum('State', [('IDLE', 0)])\n",
            'is made by a call to an enum class, which the check does not read; write a class statement',
        ),
    ],
)
def test_a_form_the_check_cannot_read_fails(source, problem):
    assert [found for _, found in problems(source)] == [problem]


@pytest.mark.parametrize(
    'source', ["State = IntEnum('State', [('IDLE', 0)])\n", "State = IntEnum(value='State', names={'IDLE': 0})\n"]
)
def test_an_enum_made_by_a_call_is_named_by_its_first_argument_or_its_value_keyword(source):
    problem = 'is made by a call to an enum class, which the check does not read; write a class statement'
    assert problems(source) == [('State', problem)]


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


LIST = check_int_enum_zero.LIST_PATH.as_posix()
BROKEN = 'class {}(IntEnum):\n    IDLE = 0\n'


def _commit(root: Path, files: dict[str, str]) -> str:
    """Write the files into a repository at `root`, commit them, and return the sha."""
    git = ['git', '-C', str(root), '-c', 'user.email=t@t', '-c', 'user.name=t', '-c', 'commit.gpgsign=false']
    subprocess.run([*git, 'init', '-q'], check=True)
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    subprocess.run([*git, 'add', '-A'], check=True)
    subprocess.run([*git, 'commit', '-qm', 'change'], check=True)
    return subprocess.run([*git, 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True).stdout.strip()


def test_main_fails_with_the_rule_and_each_stale_entry(tmp_path, monkeypatch, capsys):
    _commit(
        tmp_path, {'robot.py': HEADER + 'class Status(IntEnum):\n    AVAILABLE = 0\n', LIST: '"gone.py" = ["Gone"]\n'}
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('RATCHET_BASE', raising=False)

    assert check_int_enum_zero.main([]) == 1
    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert lines[0] == 'robot.py:3: Status gives 0 to AVAILABLE'
    assert lines[1:3] == check_int_enum_zero.RULE.splitlines()
    assert lines[3] == f'gone.py: Gone no longer breaks the rule; remove its entry from {LIST}'
    assert "base 'origin/main' does not resolve; the list is not compared with a base" in err


def test_main_passes_on_an_enum_that_keeps_the_rule(tmp_path, monkeypatch, capsys):
    _commit(tmp_path, {'robot.py': HEADER + 'class Status(IntEnum):\n    INVALID = 0\n'})
    monkeypatch.chdir(tmp_path)

    assert check_int_enum_zero.main(['--base', 'HEAD']) == 0
    assert capsys.readouterr().out == ''


def test_an_entry_that_the_base_list_does_not_hold_fails(tmp_path, monkeypatch, capsys):
    base = _commit(tmp_path, {'robot.py': HEADER + BROKEN.format('Old'), LIST: '"robot.py" = ["Old"]\n'})
    _commit(
        tmp_path,
        {'robot.py': HEADER + BROKEN.format('Old') + BROKEN.format('New'), LIST: '"robot.py" = ["New", "Old"]\n'},
    )
    monkeypatch.chdir(tmp_path)

    assert check_int_enum_zero.main(['--base', base]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f'robot.py: New is not in {LIST} at {base}; fix the enum instead of adding an entry'


def test_an_entry_that_leaves_the_list_passes(tmp_path, monkeypatch, capsys):
    fixed = 'class Fixed(IntEnum):\n    INVALID = 0\n    IDLE = 1\n'
    base = _commit(tmp_path, {'robot.py': HEADER + BROKEN.format('Old'), LIST: '"robot.py" = ["Fixed", "Old"]\n'})
    _commit(tmp_path, {'robot.py': HEADER + BROKEN.format('Old') + fixed, LIST: '"robot.py" = ["Old"]\n'})
    monkeypatch.chdir(tmp_path)

    assert check_int_enum_zero.main(['--base', base]) == 0
    assert capsys.readouterr().out == ''
