import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pin_move  # noqa: E402

OLD_SHA = 'a' * 40
NEW_SHA = 'b' * 40


REGULAR, EXECUTABLE, SYMLINK = '100644', '100755', '120000'


class Change:
    """One changed file of a pull request: its files-API entry, and its text and mode at the merge base and the head."""

    def __init__(self, path, base, head, status=pin_move.MODIFIED, base_mode=REGULAR, head_mode=REGULAR):
        self.path = path
        self.base, self.head = pin_move.File(base, base_mode), pin_move.File(head, head_mode)
        self.entry = {pin_move.FILE_NAME: path, pin_move.FILE_STATUS: status}


def is_pin_move(changes, *on_branch):
    heads, bases = {c.path: c.head for c in changes}, {c.path: c.base for c in changes}
    entries = [c.entry for c in changes]
    return pin_move.is_pin_move(entries, lambda r: r in on_branch, heads.__getitem__, bases.__getitem__)


def project(name, version, *more):
    return '\n'.join(['[project]', f'name = "{name}"', f'version = "{version}"', *more]) + '\n'


def dependencies(*pins):
    return ['dependencies = [', *(f'    "{pin}",' for pin in pins), ']']


def lock(*packages):
    return ''.join(f'[[package]]\nname = "{name}"\nversion = "{version}"\n\n' for name, version in packages)


def python(*lines):
    return '\n'.join(['import os', '', *lines, '']) + '\n'


CLIENT = Change(
    'client/pyproject.toml',
    project('client', '1.4.2', *dependencies('evals==0.2.1')),
    project('client', '1.4.3', *dependencies('evals==0.2.2')),
)
REVISION = Change(
    'evals/evals/evals.py', python(f"EVALS_REVISION = '{OLD_SHA}'"), python(f"EVALS_REVISION = '{NEW_SHA}'")
)
EVALS = Change('evals/pyproject.toml', project('evals', '0.2.1'), project('evals', '0.2.2'))
ROOT = Change(
    'pyproject.toml',
    project('root', '9.0', *dependencies('client==1.4.2')),
    project('root', '9.0', *dependencies('client==1.4.3')),
)
LOCK = Change('uv.lock', lock(('evals', '0.2.1'), ('client', '1.4.2')), lock(('evals', '0.2.2'), ('client', '1.4.3')))
A_PIN_MOVE = [CLIENT, REVISION, EVALS, ROOT, LOCK]
WITHOUT_REVISION = [CLIENT, EVALS, ROOT, LOCK]


def code(old, new, path='evals/evals/run.py'):
    return Change(path, python(old), python(new))


def test_a_pin_move_to_a_commit_on_the_guarded_branch_passes():
    assert is_pin_move(A_PIN_MOVE, NEW_SHA)


def test_a_pin_move_to_a_commit_off_the_guarded_branch_is_refused():
    assert not is_pin_move(A_PIN_MOVE)


def test_a_changed_line_of_code_beside_a_pin_move_is_refused():
    assert not is_pin_move([*A_PIN_MOVE, code('x = run(task)', 'x = run(task, retries=3)')], NEW_SHA)


def test_a_changed_comment_beside_a_moved_revision_is_refused():
    """The parsed tree drops a comment, so the lines must also differ only by the moved value."""
    old = python(f"EVALS_REVISION = '{OLD_SHA}'  # old")
    new = python(f"EVALS_REVISION = '{NEW_SHA}'  # new")
    assert not is_pin_move([*WITHOUT_REVISION, Change(REVISION.path, old, new)], NEW_SHA)


# --- Revisions: a module-level constant of a parsed `.py` file. ---


def test_a_revision_constant_with_an_annotation_is_a_pin():
    old, new = python(f"REVISION: str = '{OLD_SHA}'"), python(f"REVISION: str = '{NEW_SHA}'")
    assert is_pin_move([*WITHOUT_REVISION, Change(REVISION.path, old, new)], NEW_SHA)


def test_a_commit_hash_outside_a_revision_constant_is_not_a_pin():
    """Any 40-hex value could take the hash of a commit on main, so only a revision constant pins one."""
    token = code(f"ACCESS_TOKEN = '{OLD_SHA}'", f"ACCESS_TOKEN = '{NEW_SHA}'")
    assert not is_pin_move([*WITHOUT_REVISION, token], NEW_SHA)
    in_a_call = code(f"checkout('{OLD_SHA}')", f"checkout('{NEW_SHA}')")
    assert not is_pin_move([*WITHOUT_REVISION, in_a_call], NEW_SHA)


def test_a_revision_line_inside_a_string_is_not_a_pin():
    old = python('TEXT = """', f"REVISION = '{OLD_SHA}'", '"""')
    new = python('TEXT = """', f"REVISION = '{NEW_SHA}'", '"""')
    assert not is_pin_move([*WITHOUT_REVISION, Change(REVISION.path, old, new)], NEW_SHA)


def test_a_revision_line_inside_a_comment_is_not_a_pin():
    old, new = python(f"# REVISION = '{OLD_SHA}'"), python(f"# REVISION = '{NEW_SHA}'")
    assert not is_pin_move([*WITHOUT_REVISION, Change(REVISION.path, old, new)], NEW_SHA)


def test_a_revision_assigned_in_a_nested_scope_is_not_a_pin():
    for scope in ('def pick():', 'if os.environ:', 'class Pins:'):
        old, new = python(scope, f"    REVISION = '{OLD_SHA}'"), python(scope, f"    REVISION = '{NEW_SHA}'")
        assert not is_pin_move([*WITHOUT_REVISION, Change(REVISION.path, old, new)], NEW_SHA), scope


def test_a_revision_line_in_a_file_that_is_not_python_is_refused():
    notes = Change('evals/NOTES.md', f"REVISION = '{OLD_SHA}'\n", f"REVISION = '{NEW_SHA}'\n")
    assert not is_pin_move([*WITHOUT_REVISION, notes], NEW_SHA)
    config = Change('evals/pins.toml', f'REVISION = "{OLD_SHA}"\n', f'REVISION = "{NEW_SHA}"\n')
    assert not is_pin_move([*WITHOUT_REVISION, config], NEW_SHA)


def test_a_python_file_that_does_not_parse_refuses_naming_the_file():
    broken = Change(REVISION.path, f"REVISION = '{OLD_SHA}'\ndef (\n", f"REVISION = '{NEW_SHA}'\ndef (\n")
    with pytest.raises(pin_move.UnparsableFileError, match=REVISION.path):
        is_pin_move([*WITHOUT_REVISION, broken], NEW_SHA)


def test_a_file_too_deep_to_parse_refuses_and_does_not_crash():
    """A changed file can nest deeper than the recursion limit, and the check must still answer."""
    deep_sum = ' + '.join(['1'] * 20_000)
    deep_python = Change(
        REVISION.path,
        python(f"EVALS_REVISION = '{OLD_SHA}'", f'x = {deep_sum}'),
        python(f"EVALS_REVISION = '{NEW_SHA}'", f'x = {deep_sum}'),
    )
    deep_list = '[' * 5_000 + ']' * 5_000
    deep_toml = Change(
        EVALS.path, project('evals', '0.2.1', f'x = {deep_list}'), project('evals', '0.2.2', f'x = {deep_list}')
    )
    for deep, others in ((deep_python, WITHOUT_REVISION), (deep_toml, [CLIENT, REVISION, ROOT, LOCK])):
        with pytest.raises(pin_move.UnparsableFileError, match=deep.path):
            is_pin_move([*others, deep], NEW_SHA)


# --- Versions and pins: the parsed fields of a `pyproject.toml`. ---


def test_a_quoted_number_outside_a_version_field_is_not_a_pin():
    assert not is_pin_move([*A_PIN_MOVE, code("THRESHOLD = '0.5'", "THRESHOLD = '0.7'")], NEW_SHA)


def test_an_exact_pin_to_the_version_another_package_moves_to_is_refused():
    """A pin of a third-party package that matches this repository's new version brings code no human reviewed."""
    root = Change(
        'pyproject.toml',
        project('root', '1.0', *dependencies('torch==1.0')),
        project('root', '2.0', *dependencies('torch==2.0')),
    )
    assert not is_pin_move([root])


def test_a_name_and_version_outside_the_project_table_name_no_package():
    """A `[tool.*]` table that names a third-party package cannot vouch for a pin of it."""
    tool = ['[tool.release]', 'name = "torch"', 'version = "{}"']
    base = project('root', '9.0', *dependencies('torch==1.0'), *tool).format('1.0')
    head = project('root', '9.0', *dependencies('torch==2.0'), *tool).format('2.0')
    assert not is_pin_move([Change('pyproject.toml', base, head)])


def test_an_exact_pin_outside_a_dependency_field_is_refused():
    extra = ['[tool.extra]', 'pins = ["evals=={}"]']
    other = Change(
        'pyproject.toml', project('root', '9.0', *extra).format('0.2.1'), project('root', '9.0', *extra).format('0.2.2')
    )
    assert not is_pin_move([CLIENT, REVISION, EVALS, LOCK, other], NEW_SHA)


def test_a_pin_in_a_string_that_is_not_a_dependency_is_refused():
    base = project('evals', '0.2.1', 'description = "evals==0.2.1"')
    head = project('evals', '0.2.2', 'description = "evals==0.2.2"')
    assert not is_pin_move([CLIENT, REVISION, Change(EVALS.path, base, head), ROOT, LOCK], NEW_SHA)


def test_a_pin_in_a_toml_comment_is_not_a_moved_pin():
    """A comment is not in the parsed file, so a pin there moves nothing."""
    base, head = project('evals', '0.2.1', '# "evals==0.2.1"'), project('evals', '0.2.2', '# "evals==0.2.2"')
    assert not is_pin_move([Change(EVALS.path, base, head)])


def test_a_version_line_inside_a_multiline_string_is_refused():
    base = project('other', '1.0', 'readme = """', 'version = "1.0"', '"""')
    head = project('other', '1.0', 'readme = """', 'version = "9.9"', '"""')
    assert not is_pin_move([*A_PIN_MOVE, Change('other/pyproject.toml', base, head)], NEW_SHA)


def test_a_pin_in_an_optional_dependency_or_a_group_is_a_pin():
    extra = ['[project.optional-dependencies]', 'sim = ["evals=={}"]']
    group = ['[dependency-groups]', 'dev = ["evals=={}"]']
    for table in (extra, group):
        client = Change(
            CLIENT.path,
            project('client', '1.4.2', *table).format('0.2.1'),
            project('client', '1.4.3', *table).format('0.2.2'),
        )
        assert is_pin_move([client, REVISION, EVALS, ROOT, LOCK], NEW_SHA), table[0]


def test_an_exact_pin_outside_a_project_file_is_refused():
    assert not is_pin_move([*A_PIN_MOVE, code("PIN = 'evals==0.2.1'", "PIN = 'evals==0.2.2'")], NEW_SHA)


def test_a_project_file_that_names_no_package_refuses_naming_the_file():
    nameless = Change(EVALS.path, '[project]\nversion = "0.2.1"\n', '[project]\nversion = "0.2.2"\n')
    with pytest.raises(pin_move.UnparsableFileError, match=EVALS.path):
        is_pin_move([nameless, ROOT, CLIENT])


def test_version_fields_alone_move_no_pin():
    assert not is_pin_move([EVALS])


# --- Lock versions: the parsed `package` entries of `uv.lock`. ---


def test_a_lock_version_the_pull_request_does_not_set_is_refused():
    torch = Change('uv.lock', LOCK.base.text + lock(('torch', '2.5.0')), LOCK.head.text + lock(('torch', '2.6.0')))
    assert not is_pin_move([CLIENT, REVISION, EVALS, ROOT, torch], NEW_SHA)


def test_a_lock_version_outside_a_package_entry_is_refused():
    metadata = '[package.metadata]\nname = "evals"\nversion = "{}"\n'
    base = '[[package]]\nname = "evals"\nversion = "0.2.2"\n' + metadata.format('0.2.1')
    head = '[[package]]\nname = "evals"\nversion = "0.2.2"\n' + metadata.format('0.2.2')
    assert not is_pin_move([CLIENT, REVISION, EVALS, ROOT, Change('uv.lock', base, head)], NEW_SHA)


# --- Files. ---


def test_an_added_line_or_an_added_file_is_refused():
    added_line = code('x = 1', 'x = 1\ny = 2')
    assert not is_pin_move([*A_PIN_MOVE, added_line], NEW_SHA)
    added = Change('evals/new.py', '', 'import os\n', status='added')
    assert not is_pin_move([*A_PIN_MOVE, added], NEW_SHA)


def test_a_changed_file_mode_is_refused():
    """A mode is part of the tree: an executable bit decides whether a hook can run."""
    same_text = python('x = 1')
    mode_only = Change('utilities/hook.py', same_text, same_text, base_mode=EXECUTABLE, head_mode=REGULAR)
    assert not is_pin_move([*A_PIN_MOVE, mode_only], NEW_SHA)
    old, new = python(f"EVALS_REVISION = '{OLD_SHA}'"), python(f"EVALS_REVISION = '{NEW_SHA}'")
    with_revision = Change(REVISION.path, old, new, head_mode=EXECUTABLE)
    assert not is_pin_move([*WITHOUT_REVISION, with_revision], NEW_SHA)


def test_an_unchanged_executable_mode_passes():
    old, new = python(f"EVALS_REVISION = '{OLD_SHA}'"), python(f"EVALS_REVISION = '{NEW_SHA}'")
    executable = Change(REVISION.path, old, new, base_mode=EXECUTABLE, head_mode=EXECUTABLE)
    assert is_pin_move([*WITHOUT_REVISION, executable], NEW_SHA)


def test_a_changed_symlink_is_refused_when_its_target_reads_the_same():
    """A symlink keeps its mode when it moves to another target, and a contents read follows the link."""
    old, new = python(f"EVALS_REVISION = '{OLD_SHA}'"), python(f"EVALS_REVISION = '{NEW_SHA}'")
    link = Change(REVISION.path, old, new, base_mode=SYMLINK, head_mode=SYMLINK)
    assert not is_pin_move([*WITHOUT_REVISION, link], NEW_SHA)
    same_text = python('x = 1')
    retarget = Change('evals/evals/link.py', same_text, same_text, base_mode=SYMLINK, head_mode=SYMLINK)
    assert not is_pin_move([*A_PIN_MOVE, retarget], NEW_SHA)
