import subprocess
from pathlib import Path

from utilities import check_basedpyright_baseline_ratchet as ratchet


def _git(repo: Path, *args: str) -> None:
    subprocess.run(['git', *args], cwd=repo, check=True, capture_output=True, text=True)


def _entry(code: str, col: int = 1) -> dict[str, object]:
    return {'code': code, 'range': {'startColumn': col, 'endColumn': col + 1, 'lineCount': 1}}


def _baseline(files: dict[str, list[str]]) -> dict[str, object]:
    """Build a baseline from {path: [code, code, ...]}; columns are auto-assigned distinctly."""
    return {'files': {path: [_entry(c, i + 1) for i, c in enumerate(codes)] for path, codes in files.items()}}


def test_reanchor_same_codes_changed_columns_passes():
    base = {'files': {'./a.py': [_entry('reportReturnType', 1), _entry('reportArgumentType', 5)]}}
    current = {'files': {'./a.py': [_entry('reportReturnType', 40), _entry('reportArgumentType', 88)]}}
    assert ratchet.grown_files(base, current) == []


def test_cross_code_swap_same_total_fails():
    base = _baseline({'./a.py': ['reportReturnType', 'reportReturnType']})
    current = _baseline({'./a.py': ['reportReturnType', 'reportArgumentType']})  # dropped one, added a new code
    assert ratchet.grown_files(base, current) == [('a.py', 'reportArgumentType', 0, 1)]


def test_genuine_fix_fewer_entries_passes():
    base = _baseline({'./a.py': ['reportReturnType', 'reportReturnType']})
    current = _baseline({'./a.py': ['reportReturnType']})
    assert ratchet.grown_files(base, current) == []


def test_new_file_with_entries_fails():
    base = _baseline({'./a.py': ['reportReturnType']})
    current = _baseline({'./a.py': ['reportReturnType'], './new.py': ['reportUnknownMemberType']})
    assert ratchet.grown_files(base, current) == [('new.py', 'reportUnknownMemberType', 0, 1)]


def test_more_of_existing_code_fails():
    base = _baseline({'./a.py': ['reportReturnType']})
    current = _baseline({'./a.py': ['reportReturnType', 'reportReturnType']})
    assert ratchet.grown_files(base, current) == [('a.py', 'reportReturnType', 1, 2)]


def test_pure_rename_with_identical_entries_passes():
    base = _baseline({'./positronic/old.py': ['reportReturnType', 'reportArgumentType']})
    current = _baseline({'./positronic/new.py': ['reportReturnType', 'reportArgumentType']})
    rename_map = {'positronic/new.py': 'positronic/old.py'}  # git-style, no leading ./
    assert ratchet.grown_files(base, current, rename_map) == []


def test_rename_that_also_grew_fails_on_new_path():
    base = _baseline({'./positronic/old.py': ['reportReturnType']})
    current = _baseline({'./positronic/new.py': ['reportReturnType', 'reportArgumentType']})  # renamed AND grew
    rename_map = {'positronic/new.py': 'positronic/old.py'}
    assert ratchet.grown_files(base, current, rename_map) == [('positronic/new.py', 'reportArgumentType', 0, 1)]


def test_rename_without_map_flags_every_entry_as_new():
    # A rename NOT reflected in the map (empty map) reads the moved file as brand-new — the exact
    # false-positive build_rename_map prevents; asserts the map is what suppresses it.
    base = _baseline({'./positronic/old.py': ['reportReturnType']})
    current = _baseline({'./positronic/new.py': ['reportReturnType']})
    assert ratchet.grown_files(base, current) == [('positronic/new.py', 'reportReturnType', 0, 1)]


def test_build_rename_map_includes_staged_rename(tmp_path, monkeypatch):
    # Under pre-commit the rename is staged (in the index), not yet in HEAD. build_rename_map must
    # still map it, or a moved baselined file reads as brand-new and the local commit is wrongly
    # blocked while CI (where HEAD holds the rename) passes.
    repo = tmp_path
    _git(repo, 'init', '-q')
    _git(repo, 'config', 'user.email', 't@t')
    _git(repo, 'config', 'user.name', 't')
    (repo / 'old.py').write_text('x = 1\n' * 20)
    _git(repo, 'add', 'old.py')
    _git(repo, 'commit', '-qm', 'base')
    base = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True).stdout.strip()
    _git(repo, 'mv', 'old.py', 'new.py')  # staged, NOT committed
    monkeypatch.chdir(repo)
    assert ratchet.build_rename_map(base) == {'new.py': 'old.py'}


def test_parse_renames_maps_renames_not_copies():
    # A rename (R) moves entries to a new key and must map back; a copy (C) leaves the source in
    # place and duplicates its diagnostics into a new file, which must face the new-file
    # check rather than reuse the source's grandfathered allowances — so C must NOT be mapped.
    out = 'R100\told.py\tmoved.py\nC100\tkept.py\tcopy.py\n'
    assert ratchet._parse_renames(out) == {'moved.py': 'old.py'}


def test_rule_turned_on_with_no_base_entries_is_exempt():
    base = _baseline({'./a.py': ['reportReturnType']})
    base_settings = {'typeCheckingMode': 'standard', 'reportUnusedCallResult': False}
    current_settings = {
        'typeCheckingMode': 'standard',
        'reportMissingParameterType': 'error',
        'reportUnusedCallResult': 'warning',
        'reportOptionalCall': 'none',
    }
    exempt = ratchet.newly_enabled_codes(base_settings, current_settings, base)
    assert exempt == {'reportMissingParameterType', 'reportUnusedCallResult'}


def test_rule_on_at_base_is_not_exempt():
    base = _baseline({'./a.py': ['reportReturnType']})
    on_at_base = {'reportMissingParameterType': 'error'}
    assert ratchet.newly_enabled_codes(on_at_base, {'reportMissingParameterType': 'warning'}, base) == set()


def test_rule_with_base_entries_is_not_exempt():
    # The base baseline holds reportReturnType, so the base already reports it: naming it now absorbs nothing.
    base = _baseline({'./a.py': ['reportReturnType']})
    assert ratchet.newly_enabled_codes({}, {'reportReturnType': 'error'}, base) == set()


def test_main_passes_growth_of_rule_the_change_turns_on_in_unchanged_files(monkeypatch):
    base = _baseline({'./a.py': ['reportReturnType']})
    current = _baseline({
        './a.py': ['reportReturnType', 'reportMissingParameterType'],
        './b.py': ['reportMissingParameterType'],
    })
    monkeypatch.setattr(ratchet, '_resolve_merge_base', lambda ref: 'basesha')
    monkeypatch.setattr(ratchet, '_load_base_baseline', lambda base_sha: base)
    monkeypatch.setattr(ratchet, '_load_working_baseline', lambda: current)
    monkeypatch.setattr(ratchet, 'build_rename_map', lambda base_sha: {})
    monkeypatch.setattr(ratchet, '_load_base_settings', lambda base_sha: {})
    monkeypatch.setattr(ratchet, '_load_working_settings', lambda: {'reportMissingParameterType': 'error'})
    monkeypatch.setattr(ratchet, 'unchanged_paths', lambda base_sha: {'a.py', 'b.py'})
    assert ratchet.main([]) == 0


def test_main_fails_growth_of_rule_the_change_turns_on_in_files_it_adds_or_edits(monkeypatch):
    base = _baseline({'./a.py': ['reportReturnType']})
    current = _baseline({
        './a.py': ['reportReturnType', 'reportMissingParameterType'],
        './b.py': ['reportMissingParameterType'],
    })
    monkeypatch.setattr(ratchet, '_resolve_merge_base', lambda ref: 'basesha')
    monkeypatch.setattr(ratchet, '_load_base_baseline', lambda base_sha: base)
    monkeypatch.setattr(ratchet, '_load_working_baseline', lambda: current)
    monkeypatch.setattr(ratchet, 'build_rename_map', lambda base_sha: {})
    monkeypatch.setattr(ratchet, '_load_base_settings', lambda base_sha: {})
    monkeypatch.setattr(ratchet, '_load_working_settings', lambda: {'reportMissingParameterType': 'error'})
    monkeypatch.setattr(ratchet, 'unchanged_paths', lambda base_sha: set())
    assert ratchet.main([]) == 1


def test_unchanged_paths_holds_base_files_the_change_leaves_alone(tmp_path, monkeypatch):
    repo = tmp_path
    _git(repo, 'init', '-q')
    _git(repo, 'config', 'user.email', 't@t')
    _git(repo, 'config', 'user.name', 't')
    for name in ('kept.py', 'edited.py', 'staged.py'):
        (repo / name).write_text('x = 1\n')
    _git(repo, 'add', 'kept.py', 'edited.py', 'staged.py')
    _git(repo, 'commit', '-qm', 'base')
    base = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True).stdout.strip()
    (repo / 'edited.py').write_text('x = 2\n')
    _git(repo, 'commit', '-qam', 'edit')
    (repo / 'staged.py').write_text('x = 3\n')
    (repo / 'added.py').write_text('x = 4\n')
    _git(repo, 'add', 'staged.py', 'added.py')
    monkeypatch.chdir(repo)
    assert ratchet.unchanged_paths(base) == {'kept.py'}


def test_main_fails_growth_of_rule_on_at_base(monkeypatch):
    base = _baseline({'./a.py': ['reportMissingParameterType']})
    current = _baseline({'./a.py': ['reportMissingParameterType', 'reportMissingParameterType']})
    settings = {'reportMissingParameterType': 'error'}
    monkeypatch.setattr(ratchet, '_resolve_merge_base', lambda ref: 'basesha')
    monkeypatch.setattr(ratchet, '_load_base_baseline', lambda base_sha: base)
    monkeypatch.setattr(ratchet, '_load_working_baseline', lambda: current)
    monkeypatch.setattr(ratchet, 'build_rename_map', lambda base_sha: {})
    monkeypatch.setattr(ratchet, '_load_base_settings', lambda base_sha: settings)
    monkeypatch.setattr(ratchet, '_load_working_settings', lambda: settings)
    assert ratchet.main([]) == 1


def test_main_exempts_no_rule_when_base_config_is_unreadable(monkeypatch):
    base = _baseline({'./a.py': ['reportReturnType']})
    current = _baseline({'./a.py': ['reportReturnType', 'reportMissingParameterType']})
    monkeypatch.setattr(ratchet, '_resolve_merge_base', lambda ref: 'basesha')
    monkeypatch.setattr(ratchet, '_load_base_baseline', lambda base_sha: base)
    monkeypatch.setattr(ratchet, '_load_working_baseline', lambda: current)
    monkeypatch.setattr(ratchet, 'build_rename_map', lambda base_sha: {})
    monkeypatch.setattr(ratchet, '_load_base_settings', lambda base_sha: None)
    monkeypatch.setattr(ratchet, '_load_working_settings', lambda: {'reportMissingParameterType': 'error'})
    assert ratchet.main([]) == 1


def test_main_rejects_unreadable_working_baseline(monkeypatch):
    # A PR that deletes or malforms the working baseline (while base still has it) must fail closed —
    # otherwise the ratchet silently disables itself and the CI gate passes.
    monkeypatch.setattr(ratchet, '_resolve_merge_base', lambda ref: 'basesha')
    monkeypatch.setattr(ratchet, '_load_base_baseline', lambda base: {'files': {}})
    monkeypatch.setattr(ratchet, '_load_working_baseline', lambda: None)
    assert ratchet.main([]) == 1


def test_main_fails_open_on_unresolvable_base(monkeypatch):
    # An unresolvable base ref (offline, shallow history) stays fail-open so a local commit is never
    # blocked; CI always has the base sha.
    monkeypatch.setattr(ratchet, '_resolve_merge_base', lambda ref: None)
    assert ratchet.main([]) == 0


def test_base_ref_arg_wins_then_env_then_default():
    assert ratchet.resolve_base_ref('abc123', 'def456') == 'abc123'  # --base wins over env
    assert ratchet.resolve_base_ref(None, 'def456') == 'def456'  # RATCHET_BASE env used
    assert ratchet.resolve_base_ref(None, None) == 'origin/main'  # local pre-commit default
    assert ratchet.resolve_base_ref(None, '') == 'origin/main'  # empty env falls through
