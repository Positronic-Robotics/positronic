import errno
import logging
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest

from utilities import struct_twins

ARM = 'from dataclasses import dataclass\n\n\n@dataclass\nclass Arm:\n    pose: list\n    grip: float\n'


def _tree_structs(files: dict[str, str]) -> dict[str, struct_twins.Struct]:
    tree = struct_twins.Tree.__new__(struct_twins.Tree)
    tree.name = 'repo'
    found = {PurePosixPath(path): struct_twins.classes_of(source.encode(), path) for path, source in files.items()}
    return {s.ref.name: s for s in tree.structs(found).values()}


def _struct_map(source: str) -> dict[str, struct_twins.Struct]:
    return _tree_structs({'m.py': source})


def _structs(source: str) -> dict[str, frozenset[str]]:
    return {name: s.fields for name, s in _struct_map(source).items()}


def test_each_kind_of_struct_is_read_with_its_field_names():
    source = (
        'import enum\nfrom typing import ClassVar, NamedTuple, Protocol, TypedDict\n'
        'from pydantic import BaseModel, ConfigDict\n'
        'class M(BaseModel):\n    model_config = ConfigDict()\n    a: int\n    b: int\n    LIMIT: ClassVar[int] = 3\n'
        'class N(NamedTuple):\n    a: int\n    c: int\n'
        'class T(TypedDict):\n    a: int\n    d: int\n'
        'class E(enum.StrEnum):\n    ON = "on"\n    OFF = "off"\n'
        'class P(Protocol):\n    a: int\n    b: int\n'
        'class Plain:\n    _a: int\n    B: int\n'
        'class Helper:\n    def run(self): ...\n'
    )
    assert _structs(source) == {
        'M': {'a', 'b'},
        'N': {'a', 'c'},
        'T': {'a', 'd'},
        'E': {'on', 'off'},
        'Plain': {'a', 'b'},
    }


def test_a_class_takes_the_fields_and_the_kind_of_its_base_in_the_same_file():
    source = 'class Base(BaseModel):\n    a: int\nclass Child(Base):\n    b: int\n'
    assert _structs(source) == {'Child': {'a', 'b'}}


def test_a_class_without_fields_takes_the_fields_of_its_plain_bases():
    source = 'class Position:\n    pose: list\nclass Gripper:\n    grip: float\n'
    source += 'class Both(Position, Gripper):\n    pass\n'
    assert _structs(source) == {'Both': {'pose', 'grip'}}


def test_an_annotation_is_a_class_variable_only_when_its_qualifier_is_classvar_or_final():
    source = (
        'import typing\nclass Codename(BaseModel):\n    rater: Finalizer\n    codename: str\n'
        '    LIMIT: Final[int] = 3\n    KIND: typing.ClassVar[str] = "a"\n    SIZE: typing.Final = 2\n'
    )
    assert _structs(source) == {'Codename': {'rater', 'codename'}}


def test_two_nested_classes_with_one_name_are_two_classes():
    nested = (
        'class Left:\n    class Item(BaseModel):\n        pose: list\n        grip: float\n'
        'class Right:\n    class Item(BaseModel):\n        sku: str\n        qty: int\n'
    )
    assert {raw.name for raw in struct_twins.classes_of(nested.encode(), 'm.py')} == {
        'Left',
        'Left.Item',
        'Right',
        'Right.Item',
    }


@pytest.mark.parametrize('newline', ['\r\n', '\r'])
def test_a_file_with_carriage_return_line_ends_gives_its_classes(newline: str):
    source = 'class Outer:  # NOLINT(dup_struct): not Inner\n    class Inner:\n        a: int\n'
    found = struct_twins.classes_of(source.replace('\n', newline).encode(), 'm.py')
    assert [(raw.name, raw.line, raw.nolint) for raw in found] == [('Outer', 1, 'not Inner'), ('Outer.Inner', 2, None)]


@pytest.mark.parametrize(
    'source',
    [b'# a comment\rclass A:\r    x: int\r', b'\xef\xbb\xbfclass A:\n    x: int\n', b'class\\\n  A:\n    x: int\n'],
)
def test_a_class_is_found_after_each_line_end_a_byte_order_mark_and_a_line_continuation(source: bytes):
    assert [raw.name for raw in struct_twins.classes_of(source, 'm.py')] == ['A']


NESTED = (
    'class Outer:\n    def method(self):\n        return 2\n    class Inner:\n        a: int\n'
    'def build():\n    if True:\n        try:\n            pass\n        except ValueError:\n'
    '            class InHandler:\n                a: int\n    return 1\n'
    'match value:\n    case 1:\n        class InCase:\n            a: int\n'
    'async def run():\n    async with lock:\n        for _ in ():\n            class InLoop:\n                a: int\n'
)
NESTED_NAMES = ['Outer', 'Outer.Inner', 'build.InHandler', 'InCase', 'run.InLoop']


@pytest.mark.parametrize('newline', ['\n', '\r\n', '\r'])
def test_a_class_is_found_in_each_statement_list_with_each_line_end(newline: str):
    found = struct_twins.classes_of(NESTED.replace('\n', newline).encode(), 'm.py')
    assert [raw.name for raw in found] == NESTED_NAMES
    assert [raw.line for raw in found] == [1, 4, 11, 16, 21]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(['git', *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _repo(root: Path) -> Path:
    root.mkdir(parents=True)
    _git(root, 'init', '-q')
    for key, value in (('user.email', 't@t'), ('user.name', 't'), ('commit.gpgsign', 'false')):
        _git(root, 'config', key, value)
    _git(root, 'config', 'remote.origin.url', 'https://github.com/org/app.git')
    return root


def _commit(root: Path, files: dict[str, str]) -> str:
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    _git(root, 'add', '-A')
    _git(root, 'commit', '-qm', 'change')
    return _git(root, 'rev-parse', 'HEAD')


def _parallel_tree(root: Path) -> tuple[Path, list[PurePosixPath]]:
    """A repository of nine modules, one that does not parse, and the paths of all of them and of a missing one."""
    files = {f'pkg/m{i}.py': NESTED if i % 2 else ARM.replace('Arm', f'Arm{i}') for i in range(9)}
    files['pkg/broken.py'] = 'class Broken(:\n'
    repo = _repo(root / 'app')
    _commit(repo, files)
    return repo, [PurePosixPath(path) for path in [*files, 'pkg/gone.py']]


def test_the_classes_read_in_several_processes_are_those_read_in_one(tmp_path: Path):
    repo, paths = _parallel_tree(tmp_path)
    one = struct_twins.read_classes(repo, paths, workers=1)
    assert struct_twins.read_classes(repo, paths, workers=3) == one
    assert list(one) == paths
    assert [raw.name for raw in one[PurePosixPath('pkg/m1.py')]] == NESTED_NAMES
    assert one[PurePosixPath('pkg/gone.py')] == one[PurePosixPath('pkg/broken.py')] == []


def test_the_classes_are_read_in_several_processes_where_this_process_cannot_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, paths = _parallel_tree(tmp_path)
    one = struct_twins.read_classes(repo, paths, workers=1)

    def fork() -> int:
        raise OSError(errno.ENOMEM, 'Cannot allocate memory')

    monkeypatch.setattr(os, 'fork', fork)
    assert struct_twins.read_classes(repo, paths, workers=2) == one


def test_a_caller_that_imported_the_module_from_a_path_it_left_reads_in_several_processes(tmp_path: Path):
    repo, paths = _parallel_tree(tmp_path)
    root = str(Path(struct_twins.__file__).resolve().parents[1])
    script = (
        f'import sys\nsys.path.insert(0, {root!r})\nfrom utilities import struct_twins\nsys.path.remove({root!r})\n'
        f'from pathlib import Path, PurePosixPath\npaths = [PurePosixPath(p) for p in {[str(p) for p in paths]!r}]\n'
        f'one = struct_twins.read_classes(Path({str(repo)!r}), paths, workers=1)\n'
        f'assert struct_twins.read_classes(Path({str(repo)!r}), paths, workers=2) == one\n'
    )
    subprocess.run([sys.executable, '-I', '-c', script], cwd=tmp_path, check=True, timeout=60)


def test_an_enum_member_with_an_annotation_is_a_member():
    source = 'import enum\nclass Mode(enum.Enum):\n    ON: int = 1\n    OFF: int = 2\n    _ignore_: list\n'
    assert _structs(source) == {'Mode': {'on', 'off'}}


@pytest.mark.parametrize('ignore', ["['helper', 'cached']", "'helper cached'"])
def test_a_name_that_an_enum_lists_in_its_ignore_is_not_a_member(ignore: str):
    body = f'    _ignore_ = {ignore}\n    helper = 1\n    cached = 2\n    ON = 3\n    OFF = 4\n'
    source = 'import enum\nclass Mode(enum.Enum):\n' + body
    source += 'class Labeled(enum.Enum):\n    def label(self):\n        return self.name\n'
    source += 'class Side(Labeled):\n' + body.replace('ON', 'LEFT').replace('OFF', 'RIGHT')
    assert _structs(source) == {'Mode': {'on', 'off'}, 'Side': {'left', 'right'}}


def test_an_enum_of_a_custom_enum_base_has_its_members():
    source = 'import enum\nclass Labeled(enum.Enum):\n    def label(self):\n        return self.name\n'
    source += 'class Mode(Labeled):\n    ON = 1\n    OFF = 2\n'
    assert _structs(source) == {'Mode': {'on', 'off'}}


def test_a_base_named_with_its_class_is_found_in_that_class():
    source = 'class Left:\n    class Base(BaseModel):\n        pose: list\n        grip: float\n'
    source += 'class Right:\n    class Base(BaseModel):\n        sku: str\n        qty: int\n'
    source += 'class Child(Right.Base):\n    pass\n'
    assert _structs(source)['Child'] == {'sku', 'qty'}


def test_an_inherited_field_comes_from_the_first_class_that_declares_it_in_python_order():
    found = _struct_map(
        'class Left(BaseModel):\n    x: int\n    y: int\nclass Right(BaseModel):\n    x: int\n    y: int\n'
        'class A(Left, Right):\n    pass\nclass B(Left):\n    pass\n'
        'class L(Left):\n    pass\nclass R(Left):\n    x: int\n    y: int\n'
        'class D(L, R):\n    pass\nclass E(R):\n    pass\n'
    )
    assert struct_twins.score(found['A'], found['B'], {}) == (0.0, frozenset())
    assert struct_twins.score(found['D'], found['E'], {}) == (0.0, frozenset())


def test_a_dotted_base_is_the_class_in_the_module_of_that_name():
    found = _tree_structs({
        'pkg/meta.py': 'class Module(BaseModel):\n    path: str\n    name: str\n',
        'pkg/models/__init__.py': 'class Arm(BaseModel):\n    pose: list\n    grip: float\n',
        'pkg/net.py': 'class Net(nn.Module):\n    pass\nclass Tool(meta.Module):\n    pass\n'
        'class Hand(models.Arm):\n    pass\n',
    })
    assert {name: s.fields for name, s in found.items() if name in ('Net', 'Tool', 'Hand')} == {
        'Tool': {'path', 'name'},
        'Hand': {'pose', 'grip'},
    }


TASK_STATE = 'class State(enum.Enum):\n    IDLE = 1\n    BUSY = 2\n'


@pytest.mark.parametrize(
    ('statement', 'base'),
    [
        ('from concurrent.futures import State', 'State'),
        ('from concurrent.futures import thread as State', 'State'),
        ('try:\n    from concurrent.futures import State\nexcept ImportError:\n    pass', 'State'),
        ('from concurrent import state', 'state.State'),
    ],
)
def test_a_base_imported_from_a_module_outside_the_tree_is_not_the_class_of_that_name_in_the_tree(
    statement: str, base: str
):
    found = _tree_structs({'pkg/state.py': TASK_STATE, 'pkg/pool.py': f'{statement}\nclass Pool({base}):\n    pass\n'})
    assert set(found) == {'State'}


@pytest.mark.parametrize(
    ('statement', 'base'),
    [
        ('from app.state import State', 'State'),
        ('from app import State', 'State'),
        ('from app import state', 'state.State'),
        ('from .state import State', 'State'),
        ('from . import State', 'State'),
    ],
)
def test_a_base_imported_from_a_module_of_the_tree_gives_its_fields(statement: str, base: str):
    files = {'client/app/state.py': TASK_STATE, 'client/app/pool.py': f'{statement}\nclass Pool({base}):\n    pass\n'}
    assert _tree_structs(files)['Pool'].ancestors == {_tree_structs(files)['State'].ref}


def test_a_test_file_is_not_indexed():
    assert not struct_twins.indexed(PurePosixPath('pkg/tests/fixtures.py'))
    assert not struct_twins.indexed(PurePosixPath('pkg/test_arm.py'))
    assert not struct_twins.indexed(PurePosixPath('scripts/oneoff/fix.py'))
    assert struct_twins.indexed(PurePosixPath('pkg/arm.py'))


def test_a_file_that_does_not_parse_logs_an_error_and_gives_no_struct(caplog: pytest.LogCaptureFixture):
    assert struct_twins.classes_of(b'class Broken(:\n', 'pkg/broken.py') == []
    [record] = caplog.records
    assert record.levelno == logging.ERROR
    assert 'pkg/broken.py: struct-twin: not checked: the file does not parse' in record.getMessage()


def test_two_structs_with_the_same_fields_score_one():
    found = _struct_map(ARM + 'class Hand(BaseModel):\n    pose: list\n    grip: float\n')
    assert struct_twins.score(found['Arm'], found['Hand'], {}) == (1.0, {'pose', 'grip'})


def test_an_enum_does_not_pair_with_a_struct():
    switch = 'class Switch(BaseModel):\n    on: bool\n    off: bool\n'
    found = _struct_map(switch + 'class Mode(enum.Enum):\n    ON = 1\n    OFF = 2\n')
    assert struct_twins.score(found['Switch'], found['Mode'], {}) == (0.0, frozenset())


def test_a_subset_of_three_names_scores_by_the_share_of_the_smaller_struct():
    small = 'class Error(BaseModel):\n    cause: str\n    pool_fault: bool\n    session_unanswered: bool\n'
    found = _struct_map(small + small.replace('Error', 'Result') + '    id: int\n    outcome: str\n')
    value, shared = struct_twins.score(found['Error'], found['Result'], {})
    assert value == pytest.approx(0.85)
    assert shared == {'cause', 'pool_fault', 'session_unanswered'}


def test_fields_from_one_base_do_not_pair_two_subclasses_or_a_class_with_its_base():
    source = 'class Stamp(BaseModel):\n    created_at: str\n    created_by: str\n'
    source += 'class A(Stamp):\n    size: int\nclass B(Stamp):\n    color: str\n'
    found = _struct_map(source)
    assert struct_twins.score(found['A'], found['B'], {}) == (0.0, frozenset())
    assert struct_twins.score(found['A'], found['Stamp'], {}) == (0.0, frozenset())
    redeclared = 'class C(Stamp):\n    created_at: str\n    created_by: str\n'
    again = _struct_map(source + redeclared + redeclared.replace('C(', 'D('))
    assert struct_twins.score(again['C'], again['D'], {}) == (0.0, frozenset())


def test_a_nolint_comment_marks_the_pair_only_where_it_names_the_other_struct():
    hand = '# NOLINT(dup_struct): a hand is not an {}.\nclass Hand(BaseModel):\n    pose: list\n    grip: float\n'
    named, other = _struct_map(ARM + hand.format('Arm')), _struct_map(ARM + hand.format('Order'))
    assert struct_twins.marked(named['Hand'], named['Arm'])
    assert not struct_twins.marked(other['Hand'], other['Arm'])


def test_a_tree_without_an_origin_remote_is_refused(tmp_path: Path):
    repo = _repo(tmp_path / 'app')
    _git(repo, 'config', '--unset', 'remote.origin.url')
    with pytest.raises(SystemExit, match='no `origin` remote names the repository'):
        struct_twins.Tree(repo, None, [])


def test_a_tree_reads_its_name_its_structs_and_whether_a_change_touches_a_class(tmp_path: Path):
    repo = _repo(tmp_path / 'app')
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/tests/test_arm.py': ARM.replace('Arm', 'Fixture')})
    _commit(repo, {'pkg/arm.py': ARM + '\n\ndef helper():\n    return 1\n'})
    unchanged = struct_twins.Tree(repo, base, [PurePosixPath('pkg/arm.py')])
    assert not unchanged.touched()
    assert [str(ref) for ref in unchanged.structs(unchanged.files)] == ['app:pkg/arm.py:Arm']
    _commit(repo, {'pkg/arm.py': ARM + '    force: float\n'})
    assert struct_twins.Tree(repo, base, [PurePosixPath('pkg/arm.py')]).touched()


def test_a_file_deleted_in_the_work_tree_keeps_its_classes_at_the_revision(tmp_path: Path):
    repo = _repo(tmp_path / 'app')
    base = _commit(repo, {'pkg/arm.py': ARM})
    (repo / 'pkg/arm.py').unlink()
    tree = struct_twins.Tree(repo, base, [PurePosixPath('pkg/arm.py')])
    assert tree.touched()
    assert [str(ref) for ref in tree.structs_at_rev()] == ['app:pkg/arm.py:Arm']


def test_a_file_that_git_cannot_read_at_the_revision_raises(tmp_path: Path):
    repo = _repo(tmp_path / 'app')
    base = _commit(repo, {'pkg/arm.py': ARM})
    blob = _git(repo, 'rev-parse', f'{base}:pkg/arm.py')
    (repo / '.git' / 'objects' / blob[:2] / blob[2:]).unlink()
    with pytest.raises(subprocess.CalledProcessError):
        struct_twins.Tree(repo, base, [PurePosixPath('pkg/arm.py')])


def test_a_ref_reads_back_from_its_text():
    ref = struct_twins.Ref.parse('app:pkg/arm.py:Arm')
    assert ref == struct_twins.Ref('app', PurePosixPath('pkg/arm.py'), 'Arm')
    assert str(ref) == 'app:pkg/arm.py:Arm'
    with pytest.raises(ValueError, match='tree:path:Class'):
        struct_twins.Ref.parse('pkg/arm.py:Arm')


def test_a_revision_that_git_cannot_read_raises(tmp_path: Path):
    repo = _repo(tmp_path / 'app')
    _commit(repo, {'pkg/arm.py': ARM})
    with pytest.raises(subprocess.CalledProcessError):
        struct_twins.Tree(repo, 'no-such-revision', [])


def test_a_file_is_read_in_the_encoding_that_its_coding_cookie_declares():
    source = '# -*- coding: latin-1 -*-\nclass Caf\u00e9(BaseModel):  # NOLINT(dup_struct): not Th\u00e9\n'
    source += '    a: int\n    b: int\n'
    [raw] = struct_twins.classes_of(source.encode('latin-1'), 'm.py')
    assert (raw.name, raw.nolint) == ('Caf\u00e9', 'not Th\u00e9')
