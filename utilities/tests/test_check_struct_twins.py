import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from utilities import check_struct_twins as check

ARM = 'from dataclasses import dataclass\n\n\n@dataclass\nclass Arm:\n    pose: list\n    grip: float\n'
HAND = 'from dataclasses import dataclass\n\n\n@dataclass\nclass Hand:\n    pose: list\n    grip: float\n'
Run = Callable[..., tuple[int, str]]
OTHER = 'from pydantic import BaseModel\n\n\nclass Order(BaseModel):\n    sku: str\n    qty: int\n'


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(['git', *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _repo(root: Path, name: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, 'init', '-q')
    for key, value in (('user.email', 't@t'), ('user.name', 't'), ('commit.gpgsign', 'false')):
        _git(root, 'config', key, value)
    _git(root, 'config', 'remote.origin.url', f'https://github.com/org/{name}.git')
    return root


def _commit(root: Path, files: Mapping[str, str | None]) -> str:
    for path, text in files.items():
        target = root / path
        if text is None:
            target.unlink()
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    _git(root, 'add', '-A')
    _git(root, 'commit', '-qm', 'change', '--allow-empty')
    return _git(root, 'rev-parse', 'HEAD')


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    """Run the check in the repository `here` with `argv` and the list `listing`; return its status and stdout."""

    def call(here: Path, *argv: str, listing: Path | None = None) -> tuple[int, str]:
        monkeypatch.chdir(here)
        status = check.main([*argv, '--list', str(listing or tmp_path / 'struct_twins.toml')])
        return status, capsys.readouterr().out

    return call


def test_a_new_struct_with_the_fields_of_another_struct_is_a_finding(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    _commit(repo, {'pkg/arm.py': ARM, 'pkg/order.py': OTHER})
    (repo / 'pkg/hand.py').write_text(HAND)
    _git(repo, 'add', 'pkg/hand.py')
    status, out = run(repo, 'pkg/hand.py')
    assert status == 1
    assert 'pkg/hand.py:5: struct-twin: Hand has the fields of app:pkg/arm.py:5 Arm (shared: grip, pose;' in out


def test_a_pair_that_the_base_already_has_is_not_a_finding(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/hand.py': HAND, 'pkg/order.py': OTHER})
    _commit(repo, {'pkg/hand.py': HAND + '\n\ndef helper():\n    return 1\n'})
    assert run(repo, '--base', base) == (0, '')


def test_a_struct_whose_fields_change_into_a_copy_is_a_finding(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/hand.py': HAND.replace('grip', 'squeeze'), 'pkg/order.py': OTHER})
    _commit(repo, {'pkg/hand.py': HAND})
    status, out = run(repo, '--base', base)
    assert status == 1
    assert 'Hand has the fields of app:pkg/arm.py:5 Arm' in out


def test_a_subset_of_three_rare_names_matches_a_larger_struct(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    small = 'class Error(BaseModel):\n    cause: str\n    pool_fault: bool\n    session_unanswered: bool\n'
    big = small.replace('Error', 'Result') + '    id: int\n    outcome: str\n'
    base = _commit(repo, {'pkg/result.py': big, 'pkg/order.py': OTHER})
    _commit(repo, {'pkg/error.py': small})
    status, out = run(repo, '--base', base)
    assert status == 1
    assert 'Error has the fields of app:pkg/result.py:1 Result' in out


def test_fields_from_one_base_do_not_pair_two_subclasses_or_a_class_with_its_base(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    shared = 'class Stamp(BaseModel):\n    created_at: str\n    created_by: str\n'
    base = _commit(repo, {'pkg/stamp.py': shared, 'pkg/order.py': OTHER})
    _commit(
        repo,
        {
            'pkg/a.py': 'from pkg.stamp import Stamp\nclass A(Stamp):\n    size: int\n',
            'pkg/b.py': 'from pkg.stamp import Stamp\nclass B(Stamp):\n    color: str\n',
        },
    )
    assert run(repo, '--base', base) == (0, '')


def test_a_class_of_another_tree_with_the_name_of_a_base_still_pairs(tmp_path: Path, run: Run):
    other = _repo(tmp_path / 'core', 'core')
    _commit(other, {'lib/arm.py': ARM.replace('Arm', 'Pose'), 'lib/order.py': OTHER})
    repo = _repo(tmp_path / 'app', 'app')
    base = _commit(repo, {'pkg/pose.py': 'class Pose(BaseModel):\n    pass\n'})
    _commit(repo, {'pkg/hand.py': 'from pkg.pose import Pose\nclass Hand(Pose):\n    pose: list\n    grip: float\n'})
    status, out = run(repo, '--base', base, '--tree', str(other))
    assert status == 1
    assert 'Hand has the fields of core:lib/arm.py:5 Pose' in out


def test_an_enum_pairs_only_with_an_enum(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    record = 'class Switch(BaseModel):\n    on: bool\n    off: bool\n'
    base = _commit(repo, {'pkg/switch.py': record, 'pkg/order.py': OTHER})
    _commit(repo, {'pkg/mode.py': 'import enum\nclass Mode(enum.Enum):\n    ON = 1\n    OFF = 2\n'})
    assert run(repo, '--base', base) == (0, '')


def test_a_struct_in_another_tree_is_named_with_that_tree(tmp_path: Path, run: Run):
    other = _repo(tmp_path / 'core', 'core')
    _commit(other, {'lib/arm.py': ARM, 'lib/order.py': OTHER})
    repo = _repo(tmp_path / 'app', 'app')
    base = _commit(repo, {'pkg/order.py': OTHER.replace('Order', 'Purchase')})
    _commit(repo, {'pkg/hand.py': HAND})
    status, out = run(repo, '--base', base, '--tree', str(other))
    assert status == 1
    assert 'pkg/hand.py:5: struct-twin: Hand has the fields of core:lib/arm.py:5 Arm' in out


def test_a_tree_with_a_revision_also_judges_its_own_changes_since_then(tmp_path: Path, run: Run):
    other = _repo(tmp_path / 'core', 'core')
    pin = _commit(other, {'lib/order.py': OTHER})
    _commit(other, {'lib/hand.py': HAND})
    repo = _repo(tmp_path / 'app', 'app')
    base = _commit(repo, {'pkg/arm.py': ARM})
    assert run(repo, '--base', base, '--tree', str(other))[0] == 0
    status, out = run(repo, '--base', base, '--tree', f'{other}@{pin}')
    assert status == 1
    assert 'core:lib/hand.py:5: struct-twin: Hand has the fields of app:pkg/arm.py:5 Arm' in out


def test_a_pair_with_no_struct_in_this_tree_is_a_warning(tmp_path: Path, run: Run):
    other = _repo(tmp_path / 'core', 'core')
    pin = _commit(other, {'lib/arm.py': ARM})
    _commit(other, {'lib/hand.py': HAND})
    repo = _repo(tmp_path / 'app', 'app')
    base = _commit(repo, {'pkg/order.py': OTHER})
    status, out = run(repo, '--base', base, '--tree', f'{other}@{pin}')
    assert status == 0
    assert out == (
        '::warning title=struct-twin::core:lib/hand.py:5: Hand has the fields of core:lib/arm.py:5 Arm '
        '(shared: grip, pose; score 1.00). Neither struct is in app, so core must mark or fix the pair.\n'
    )


def test_two_nested_classes_with_one_name_are_two_structs(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    nested = (
        'class Left:\n    class Item(BaseModel):\n        pose: list\n        grip: float\n'
        'class Right:\n    class Item(BaseModel):\n        sku: str\n        qty: int\n'
    )
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/nested.py': nested})
    _commit(repo, {'pkg/nested.py': nested + '\n\ndef helper():\n    return 1\n'})
    assert run(repo, '--base', base) == (0, '')


@pytest.mark.parametrize('touch_child', [False, True])
def test_a_subclass_whose_base_gains_the_fields_of_another_struct_is_a_finding(
    tmp_path: Path, run: Run, touch_child: bool
):
    repo = _repo(tmp_path / 'app', 'app')
    child = 'from pkg.base import Base\nclass Child(Base):\n    grip: float\n'
    base = _commit(
        repo, {'pkg/arm.py': ARM, 'pkg/base.py': 'class Base(BaseModel):\n    old: list\n', 'pkg/child.py': child}
    )
    change = {'pkg/base.py': 'class Base(BaseModel):\n    pose: list\n'}
    if touch_child:
        change['pkg/child.py'] = child + '\n\ndef helper():\n    return 1\n'
    _commit(repo, change)
    status, out = run(repo, '--base', base)
    assert status == 1
    assert 'pkg/child.py:2: struct-twin: Child has the fields of app:pkg/arm.py:5 Arm' in out


def test_a_struct_that_stops_inheriting_its_fields_is_judged(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    stamp = 'class Stamp(BaseModel):\n    pose: list\n    grip: float\n'
    sides = 'from pkg.stamp import Stamp\nclass Left(Stamp):\n    pass\nclass Right(Stamp):\n    pass\n'
    base = _commit(repo, {'pkg/stamp.py': stamp, 'pkg/sides.py': sides, 'pkg/order.py': OTHER})
    _commit(
        repo,
        {
            'pkg/sides.py': sides.replace(
                'class Left(Stamp):\n    pass', 'class Left(BaseModel):\n    pose: list\n    grip: float'
            )
        },
    )
    status, out = run(repo, '--base', base)
    assert status == 1
    assert 'struct-twin: Left has the fields of app:pkg/sides.py:5 Right' in out


def test_fields_from_one_base_do_not_count_in_the_share_of_the_smaller_struct(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    common = ''.join(f'    base_{i}: int\n' for i in range(10))
    extra = ''.join(f'    extra_{i}: int\n' for i in range(10))
    own = '    cause: str\n    pool_fault: bool\n    session_unanswered: bool\n'
    files = {
        'pkg/base.py': f'class Base(BaseModel):\n{common}',
        'pkg/big.py': f'from pkg.base import Base\nclass Big(Base):\n{own}{extra}',
    }
    base = _commit(repo, {**files, 'pkg/order.py': OTHER})
    _commit(repo, {'pkg/small.py': f'from pkg.base import Base\nclass Small(Base):\n{own}'})
    status, out = run(repo, '--base', base)
    assert status == 1
    assert 'Small has the fields of app:pkg/big.py:2 Big' in out


def test_a_tracked_file_deleted_from_the_work_tree_is_skipped(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    _commit(repo, {'pkg/arm.py': ARM, 'pkg/order.py': OTHER})
    (repo / 'pkg/order.py').unlink()
    (repo / 'pkg/hand.py').write_text(HAND)
    _git(repo, 'add', 'pkg/hand.py')
    status, out = run(repo, 'pkg/hand.py')
    assert status == 1
    assert 'Hand has the fields of app:pkg/arm.py:5 Arm' in out


def test_a_named_file_that_is_not_staged_is_read(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    _commit(repo, {'pkg/arm.py': ARM, 'pkg/order.py': OTHER})
    (repo / 'pkg/hand.py').write_text(HAND)
    status, out = run(repo, 'pkg/hand.py')
    assert status == 1
    assert 'Hand has the fields of app:pkg/arm.py:5 Arm' in out


def test_a_base_in_the_same_file_is_found_in_the_scope_of_its_subclass(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    nested = (
        'class Left:\n    class Base(BaseModel):\n        pose: list\n        grip: float\n'
        'class Right:\n    class Base(BaseModel):\n        sku: str\n        qty: int\n'
    )
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/nested.py': nested})
    _commit(repo, {'pkg/nested.py': nested + '    class Child(Base):\n        pass\n'})
    assert run(repo, '--base', base) == (0, '')


def test_a_base_that_moves_to_another_file_keeps_its_subclass_unchanged(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    stamp = 'class Stamp(BaseModel):\n    pose: list\n    grip: float\n'
    child = 'from pkg.{module} import Stamp\nclass Child(Stamp):\n    force: float\n'
    twin = 'class Twin(BaseModel):\n    pose: list\n    grip: float\n    force: float\n'
    base = _commit(repo, {'pkg/old.py': stamp, 'pkg/child.py': child.format(module='old'), 'pkg/twin.py': twin})
    _commit(repo, {'pkg/old.py': None, 'pkg/new.py': stamp, 'pkg/child.py': child.format(module='new')})
    assert run(repo, '--base', base) == (0, '')


def test_a_listed_subclass_of_a_struct_in_a_renamed_file_is_not_altered(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    stamp = 'class Stamp(BaseModel):\n    pose: list\n    grip: float\n'
    child = 'from pkg.{module} import Stamp\nclass Child(Stamp):\n    force: float\n'
    twin = 'class Twin(BaseModel):\n    pose: list\n    grip: float\n    force: float\n'
    entry = '[[pair]]\nstructs = ["app:pkg/child.py:Child", "app:pkg/twin.py:Twin"]\nreason = "clean-up"\n'
    files = {'pkg/old.py': stamp, 'pkg/child.py': child.format(module='old'), 'pkg/twin.py': twin}
    base = _commit(repo, {**files, 'lists/struct_twins.toml': entry})
    _commit(repo, {'pkg/old.py': None, 'pkg/new.py': stamp, 'pkg/child.py': child.format(module='new')})
    assert run(repo, '--base', base, listing=repo / 'lists' / 'struct_twins.toml') == (0, '')


@pytest.mark.parametrize(
    ('hand', 'status'), [(HAND, 0), (HAND.replace('grip: float', 'force: float'), 1)], ids=['same', 'altered']
)
def test_a_file_that_the_change_renames_keeps_the_pairs_of_the_base_and_no_other(
    tmp_path: Path, run: Run, hand: str, status: int
):
    repo = _repo(tmp_path / 'app', 'app')
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/hand.py': hand, 'pkg/order.py': OTHER})
    _commit(repo, {'pkg/hand.py': None, 'pkg/moved.py': HAND})
    found, out = run(repo, '--base', base)
    assert found == status
    assert ('pkg/moved.py:5: struct-twin: Hand has the fields of app:pkg/arm.py:5 Arm' in out) == (status == 1)


def test_a_listed_pair_is_not_a_finding_and_a_stale_entry_is(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/hand.py': HAND, 'pkg/order.py': OTHER})
    _commit(repo, {'pkg/note.py': 'class Note(BaseModel):\n    text: str\n    stamp: float\n'})
    entry = '[[pair]]\nstructs = ["app:pkg/arm.py:Arm", "{other}"]\nreason = "the wire form and the driver form"\n'
    (tmp_path / 'struct_twins.toml').write_text(entry.format(other='app:pkg/hand.py:Hand'))
    assert run(repo, '--base', base) == (0, '')
    _commit(repo, {'pkg/hand.py': HAND.replace('grip: float', 'force: float')})
    status, out = run(repo, '--base', base)
    assert status == 1
    assert "struct_twins.toml: struct-twin: the pair ['app:pkg/arm.py:Arm', 'app:pkg/hand.py:Hand'] no longer" in out


def test_an_entry_whose_structs_the_change_does_not_alter_is_not_scored_again(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    other = _repo(tmp_path / 'core', 'core')
    _commit(other, {'lib/hand.py': HAND.replace('grip: float', 'force: float')})
    (tmp_path / 'struct_twins.toml').write_text(
        '[[pair]]\nstructs = ["app:pkg/arm.py:Arm", "core:lib/hand.py:Hand"]\nreason = "clean-up"\n'
    )
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/order.py': OTHER})
    _commit(repo, {'pkg/note.py': 'class Note(BaseModel):\n    text: str\n    stamp: float\n'})
    assert run(repo, '--base', base, '--tree', str(other)) == (0, '')


def test_an_entry_of_a_tree_that_the_run_does_not_read_is_not_judged(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    base = _commit(repo, {'pkg/order.py': OTHER})
    entry = '[[pair]]\nstructs = ["app:pkg/order.py:Order", "core:lib/order.py:Order"]\nreason = "a mirror"\n'
    (tmp_path / 'struct_twins.toml').write_text(entry)
    assert run(repo, '--base', base) == (0, '')


def test_an_entry_without_a_reason_is_refused():
    with pytest.raises(SystemExit, match='needs two different `structs` and a `reason`'):
        check.twins('[[pair]]\nstructs = ["a:x.py:A", "a:y.py:B"]\nreason = ""\n', 'struct_twins.toml')


def test_an_entry_with_a_ref_that_is_not_tree_path_class_is_refused():
    with pytest.raises(SystemExit, match='struct_twins.toml: a struct ref is `tree:path:Class`'):
        check.twins('[[pair]]\nstructs = ["x.py:A", "a:y.py:B"]\nreason = "r"\n', 'struct_twins.toml')


@pytest.mark.parametrize(
    'marked',
    [
        HAND.replace('class Hand:', 'class Hand:  # NOLINT(dup_struct): the driver form, not the wire form Arm'),
        HAND.replace('@dataclass\n', '# NOLINT(dup_struct): Arm is the wire form\n@dataclass\n'),
    ],
)
def test_a_nolint_comment_that_names_the_other_struct_passes_the_pair(tmp_path: Path, run: Run, marked: str):
    repo = _repo(tmp_path / 'app', 'app')
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/order.py': OTHER})
    _commit(repo, {'pkg/hand.py': marked})
    assert run(repo, '--base', base) == (0, '')


def test_a_nolint_comment_on_the_old_struct_passes_the_pair_that_it_names(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    arm = ARM.replace('class Arm:', 'class Arm:  # NOLINT(dup_struct): {name} is the driver form')
    base = _commit(repo, {'pkg/arm.py': arm.format(name='Hand'), 'pkg/order.py': OTHER})
    _commit(repo, {'pkg/hand.py': HAND})
    assert run(repo, '--base', base) == (0, '')
    _commit(repo, {'pkg/arm.py': arm.format(name='Handle')})
    status, out = run(repo, '--base', base)
    assert status == 1
    assert 'Hand has the fields of app:pkg/arm.py:5 Arm' in out


def test_a_nolint_comment_on_an_enum_passes_the_pair_that_it_names(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    side = 'import enum\nclass Side(enum.StrEnum):\n    LEFT = "left"\n    RIGHT = "right"\n'
    base = _commit(repo, {'pkg/side.py': side, 'pkg/order.py': OTHER})
    arm = side.replace('class Side(enum.StrEnum):', 'class Arm(enum.StrEnum):{comment}')
    _commit(repo, {'pkg/arm.py': arm.format(comment='')})
    status, out = run(repo, '--base', base)
    assert status == 1
    assert 'pkg/arm.py:2: struct-twin: Arm has the fields of app:pkg/side.py:2 Side' in out
    _commit(repo, {'pkg/arm.py': arm.format(comment='  # NOLINT(dup_struct): an arm, not a box Side')})
    assert run(repo, '--base', base) == (0, '')


def test_the_list_takes_no_new_entry(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    entry = '[[pair]]\nstructs = ["app:pkg/arm.py:Arm", "app:pkg/hand.py:Hand"]\nreason = "clean-up"\n'
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/hand.py': HAND, 'lists/struct_twins.toml': ''})
    _commit(repo, {'lists/struct_twins.toml': entry})
    listing = repo / 'lists' / 'struct_twins.toml'
    status, out = run(repo, '--base', base, listing=listing)
    assert status == 1
    assert "the pair ['app:pkg/arm.py:Arm', 'app:pkg/hand.py:Hand'] is new here; the list only shrinks" in out
    assert run(repo, '--base', _git(repo, 'rev-parse', 'HEAD'), listing=listing) == (0, '')


def test_the_change_that_adds_the_list_adds_no_entry(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    entry = '[[pair]]\nstructs = ["app:pkg/arm.py:Arm", "app:pkg/hand.py:Hand"]\nreason = "clean-up"\n'
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/hand.py': HAND})
    _commit(repo, {'lists/struct_twins.toml': entry})
    assert run(repo, '--base', base, listing=repo / 'lists' / 'struct_twins.toml') == (0, '')


def test_the_list_that_a_change_adds_takes_no_pair_that_the_base_lacks(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    entry = '[[pair]]\nstructs = ["app:pkg/arm.py:Arm", "app:pkg/hand.py:Hand"]\nreason = "clean-up"\n'
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/order.py': OTHER})
    _commit(repo, {'pkg/hand.py': HAND, 'lists/struct_twins.toml': entry})
    status, out = run(repo, '--base', base, listing=repo / 'lists' / 'struct_twins.toml')
    assert status == 1
    assert "the pair ['app:pkg/arm.py:Arm', 'app:pkg/hand.py:Hand'] does not match at the base" in out


PAIR_ENTRY = '[[pair]]\nstructs = ["app:pkg/arm.py:Arm", "app:pkg/hand.py:Hand"]\nreason = "clean-up"\n'


def _listed_pair(tmp_path: Path) -> tuple[Path, str]:
    """A repository whose list holds the pair of the twins `Arm` and `Hand`, and its base."""
    repo = _repo(tmp_path / 'app', 'app')
    files = {'pkg/arm.py': ARM, 'pkg/hand.py': HAND, 'pkg/order.py': OTHER, 'lists/struct_twins.toml': PAIR_ENTRY}
    return repo, _commit(repo, files)


def test_an_entry_does_not_cover_a_struct_that_the_change_alters(tmp_path: Path, run: Run):
    repo, base = _listed_pair(tmp_path)
    _commit(repo, {'pkg/arm.py': ARM + '    force: float\n', 'pkg/hand.py': HAND + '    force: float\n'})
    status, out = run(repo, '--base', base, listing=repo / 'lists' / 'struct_twins.toml')
    assert status == 1
    assert "the pair ['app:pkg/arm.py:Arm', 'app:pkg/hand.py:Hand'] covers a struct that the change alters" in out


@pytest.mark.parametrize(
    ('hand', 'status'),
    [
        (HAND, 1),
        (HAND.replace('grip: float', 'force: float\n    torque: float'), 0),
        (HAND.replace('class Hand:', 'class Hand:  # NOLINT(dup_struct): the driver form, not the wire form Arm'), 0),
    ],
)
def test_a_pair_leaves_the_list_only_when_it_no_longer_matches_or_is_marked(
    tmp_path: Path, run: Run, hand: str, status: int
):
    repo, base = _listed_pair(tmp_path)
    _commit(repo, {'pkg/hand.py': hand, 'lists/struct_twins.toml': ''})
    found, out = run(repo, '--base', base, listing=repo / 'lists' / 'struct_twins.toml')
    assert found == status
    assert ("the pair ['app:pkg/arm.py:Arm', 'app:pkg/hand.py:Hand'] leaves the list, but it still matches" in out) == (
        status == 1
    )


def test_a_change_that_deletes_a_listed_struct_finds_the_stale_entry(tmp_path: Path, run: Run):
    repo = _repo(tmp_path / 'app', 'app')
    (tmp_path / 'struct_twins.toml').write_text(
        '[[pair]]\nstructs = ["app:pkg/arm.py:Arm", "app:pkg/hand.py:Hand"]\nreason = "clean-up"\n'
    )
    base = _commit(repo, {'pkg/arm.py': ARM, 'pkg/hand.py': HAND, 'pkg/order.py': OTHER})
    assert run(repo, '--base', base) == (0, '')
    _commit(repo, {'pkg/hand.py': None})
    status, out = run(repo, '--base', base)
    assert status == 1
    assert "the pair ['app:pkg/arm.py:Arm', 'app:pkg/hand.py:Hand'] no longer matches" in out


def test_a_listed_pair_moves_with_the_file_that_the_change_renames(tmp_path: Path, run: Run):
    repo, base = _listed_pair(tmp_path)
    listing = repo / 'lists' / 'struct_twins.toml'
    _commit(repo, {'pkg/hand.py': None, 'pkg/moved.py': HAND})
    status, out = run(repo, '--base', base, listing=listing)
    assert status == 1
    assert (
        "the pair ['app:pkg/arm.py:Arm', 'app:pkg/hand.py:Hand'] names a file that the change renames to pkg/moved.py"
    ) in out
    assert 'Hand has the fields of' not in out
    _commit(repo, {'lists/struct_twins.toml': PAIR_ENTRY.replace('pkg/hand.py', 'pkg/moved.py')})
    assert run(repo, '--base', base, listing=listing) == (0, '')


def test_a_change_to_no_class_reads_no_other_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    repo = _repo(tmp_path / 'app', 'app')
    base = _commit(repo, {'pkg/broken.py': 'class Broken(:\n', 'pkg/arm.py': ARM})
    _commit(repo, {'pkg/arm.py': ARM + '\n\ndef helper():\n    return 1\n'})
    monkeypatch.chdir(repo)
    assert check.main(['--base', base]) == 0
    assert 'pkg/broken.py' not in caplog.text
    _commit(repo, {'pkg/hand.py': OTHER.replace('Order', 'Purchase')})
    assert check.main(['--base', base]) == 0
    assert 'pkg/broken.py: struct-twin: not checked' in caplog.text
