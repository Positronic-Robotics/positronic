"""The check that finds the changes which need an approval from an API owner."""

import dataclasses
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from utilities import check_api_owner_review as gate
from utilities.check_api_owner_review import GitChange, ReviewState

HEAD_SHA = 'b' * 40
OLD_SHA = 'a' * 40
WORKFLOWS = gate.REPO_ROOT / '.github' / 'workflows'

BASE_SOURCES = {
    'pkg/__init__.py': b'',
    'pkg/codecs/__init__.py': b'from .base import Codec\n',
    'pkg/codecs/base.py': b'''
class Codec:
    def encode(self, data: dict) -> dict:
        """Encode one observation."""
        return self._prepare(data)

    def _prepare(self, data):
        return data
''',
    'pkg/codecs/image.py': b"""
from pkg.codecs import Codec


class ImageCodec(Codec):
    def _resize(self, image):
        return image
""",
    'pkg/base.py': b"""
from typing import Generic, TypeVar

T = TypeVar('T')


class Processor(Generic[T]):
    def run(self, runtime): ...


Policy = Processor[int]
""",
    'pkg/eval.py': b"""
from dataclasses import dataclass


@dataclass
class Eval:
    name: str
    timeout_sec: float = 1.0
""",
}


def refs(*texts: str) -> tuple[gate.ClassRef, ...]:
    return tuple(map(gate.ClassRef.parse, texts))


@pytest.fixture
def config():
    return dataclasses.replace(
        gate.Config.load(gate.CONFIG_PATH),
        guarded_classes=refs('pkg.codecs.base:Codec', 'pkg.base:Processor', 'pkg.eval:Eval'),
        new_subclasses_of=refs('pkg.codecs.base:Codec', 'pkg.base:Processor'),
    )


def changes(config, edits: dict[str, bytes], changed_paths=None):
    head = {**BASE_SOURCES, **edits}
    paths = (
        [(GitChange.MODIFIED, path) for path in changed_paths]
        if changed_paths is not None
        else [(GitChange.MODIFIED if path in BASE_SOURCES else GitChange.ADDED, path) for path in edits]
    )
    return gate.find_changes(BASE_SOURCES, head, paths, config)


def test_the_unchanged_tree_needs_no_approval(config):
    assert changes(config, {}) == []


def test_a_new_codec_subclass_is_found(config):
    found = changes(config, {'pkg/codecs/depth.py': b'from pkg.codecs.base import Codec\n\nclass Depth(Codec): ...\n'})
    assert found == ['New subclass of `Codec`: `Depth` in `pkg/codecs/depth.py`']


def test_a_subclass_of_a_subclass_in_another_module_is_found(config):
    source = b'import pkg.codecs.image as image\n\nclass Thumbnail(image.ImageCodec): ...\n'
    assert changes(config, {'other/thumbnail.py': source}) == [
        'New subclass of `Codec`: `Thumbnail` in `other/thumbnail.py`'
    ]


def test_a_new_policy_through_the_alias_is_found(config):
    source = b'from ..base import Policy\n\nclass Hold(Policy):\n    def run(self, runtime): ...\n'
    assert changes(config, {'pkg/policies/hold.py': source, 'pkg/policies/__init__.py': b''}) == [
        'New subclass of `Processor`: `Hold` in `pkg/policies/hold.py`'
    ]


def test_a_subclass_that_reuses_the_name_of_its_base_is_found(config):
    source = b'from pkg.codecs.base import Codec\n\nclass Codec(Codec): ...\n'
    assert changes(config, {'other/codec.py': source}) == ['New subclass of `Codec`: `Codec` in `other/codec.py`']


def test_a_new_nested_subclass_of_a_nested_codec_is_found(config):
    group = b'from pkg.codecs import Codec\n\nclass Group:\n    class Parent(Codec): ...\n'
    base = {**BASE_SOURCES, 'pkg/group.py': group}
    head = {**BASE_SOURCES, 'pkg/group.py': group + b'\n    class Child(Parent): ...\n'}
    assert gate.find_changes(base, head, [(GitChange.MODIFIED, 'pkg/group.py')], config) == [
        'New subclass of `Codec`: `Group.Child` in `pkg/group.py`'
    ]


def test_a_new_codec_in_a_script_that_shares_its_base_name_is_found(config):
    base = {**BASE_SOURCES, 'scripts/first/policy.py': b'class Plain: ...\n'}
    source = b'from pkg.codecs import Codec\n\nclass Custom(Codec): ...\n'
    head = {**base, 'scripts/second/policy.py': source}
    assert gate.find_changes(base, head, [(GitChange.ADDED, 'scripts/second/policy.py')], config) == [
        'New subclass of `Codec`: `Custom` in `scripts/second/policy.py`'
    ]


def test_a_local_import_of_the_same_name_does_not_hide_the_codec_base(config):
    source = b"""
def helper():
    from pkg.eval import Eval as Codec

    return Codec


from pkg.codecs.base import Codec


class Custom(Codec): ...
"""
    assert changes(config, {'other/custom.py': source}) == ['New subclass of `Codec`: `Custom` in `other/custom.py`']


def test_a_codec_base_from_either_branch_of_a_conditional_import_is_found(config):
    source = b"""
try:
    from pkg.eval import Eval as Base
except ImportError:
    from pkg.codecs import Codec as Base


class Custom(Base): ...
"""
    assert changes(config, {'other/custom.py': source}) == ['New subclass of `Codec`: `Custom` in `other/custom.py`']


def test_a_codec_that_moves_to_another_file_is_not_found(config):
    media = BASE_SOURCES['pkg/codecs/image.py']
    assert changes(config, {'pkg/codecs/image.py': b'', 'pkg/codecs/media.py': media}) == []


def test_a_codec_copied_to_another_file_is_found(config):
    assert changes(config, {'pkg/codecs/media.py': BASE_SOURCES['pkg/codecs/image.py']}) == [
        'New subclass of `Codec`: `ImageCodec` in `pkg/codecs/media.py`'
    ]


def test_a_codec_that_moves_out_of_an_exempt_path_is_found(config):
    source = b'from pkg.codecs import Codec\n\nclass VendorCodec(Codec): ...\n'
    base = {**BASE_SOURCES, 'positronic/vendors/acme/codecs.py': source}
    head = {**BASE_SOURCES, 'positronic/vendors/acme/codecs.py': b'', 'pkg/codecs/vendor.py': source}
    moved = [(GitChange.DELETED, 'positronic/vendors/acme/codecs.py'), (GitChange.ADDED, 'pkg/codecs/vendor.py')]
    assert gate.find_changes(base, head, moved, config) == [
        'New subclass of `Codec`: `VendorCodec` in `pkg/codecs/vendor.py`'
    ]


def test_a_class_that_becomes_a_codec_is_found(config):
    base = {**BASE_SOURCES, 'pkg/plain.py': b'class Plain: ...\n'}
    head = {**BASE_SOURCES, 'pkg/plain.py': b'from pkg.codecs import Codec\n\nclass Plain(Codec): ...\n'}
    assert gate.find_changes(base, head, [(GitChange.MODIFIED, 'pkg/plain.py')], config) == [
        'New subclass of `Codec`: `Plain` in `pkg/plain.py`'
    ]


def test_an_edit_in_a_private_helper_of_an_existing_codec_is_not_found(config):
    image = BASE_SOURCES['pkg/codecs/image.py'].replace(b'return image', b'return image[::2]')
    assert changes(config, {'pkg/codecs/image.py': image}) == []


def test_a_private_method_of_a_guarded_class_is_not_found(config):
    base = BASE_SOURCES['pkg/codecs/base.py'].replace(b'return data\n', b'return dict(data)\n')
    assert changes(config, {'pkg/codecs/base.py': base}) == []


def test_a_changed_signature_on_a_guarded_class_is_found(config):
    base = BASE_SOURCES['pkg/codecs/base.py'].replace(b'def encode(self, data: dict)', b'def encode(self, data)')
    assert changes(config, {'pkg/codecs/base.py': base}) == ['`Codec.encode` has a changed signature']


def test_a_changed_body_on_a_guarded_class_is_found(config):
    base = BASE_SOURCES['pkg/codecs/base.py'].replace(b'return self._prepare(data)', b'return data')
    assert changes(config, {'pkg/codecs/base.py': base}) == ['`Codec.encode` has a changed body']


def test_a_new_public_method_on_a_guarded_class_is_found(config):
    base = BASE_SOURCES['pkg/base.py'].replace(b'    def run', b'    def meta(self):\n        return {}\n\n    def run')
    assert changes(config, {'pkg/base.py': base}) == ['`Processor.meta` is added']


def test_a_docstring_or_comment_change_on_a_guarded_class_is_not_found(config):
    base = (
        BASE_SOURCES['pkg/codecs/base.py']
        .replace(b'"""Encode one observation."""', b'"""Encode one observation into model inputs."""')
        .replace(b'return self._prepare(data)', b'return self._prepare(data)  # the helper copies nothing')
    )
    assert changes(config, {'pkg/codecs/base.py': base}) == []


def test_a_new_field_on_a_guarded_dataclass_is_found(config):
    source = BASE_SOURCES['pkg/eval.py'] + b'    simulated: bool = False\n'
    assert changes(config, {'pkg/eval.py': source}) == ['Field `Eval.simulated` is added']


@pytest.fixture
def every_dataclass_config(config):
    return dataclasses.replace(config, guarded_classes=refs(f'pkg.eval:{gate.EVERY_DATACLASS}'))


def test_a_new_dataclass_in_a_module_that_guards_every_dataclass_is_found(every_dataclass_config):
    source = BASE_SOURCES['pkg/eval.py'] + b'\n\n@dataclass(frozen=True)\nclass Task:\n    name: str\n'
    assert changes(every_dataclass_config, {'pkg/eval.py': source}) == ['`Task` is a new dataclass in `pkg.eval`']


def test_a_plain_class_in_a_module_that_guards_every_dataclass_is_not_found(every_dataclass_config):
    source = BASE_SOURCES['pkg/eval.py'] + b'\n\nclass Helper:\n    def run(self): ...\n'
    assert changes(every_dataclass_config, {'pkg/eval.py': source}) == []


def test_a_field_change_on_a_dataclass_of_a_guarded_module_is_found(every_dataclass_config):
    source = BASE_SOURCES['pkg/eval.py'] + b'    simulated: bool = False\n'
    assert changes(every_dataclass_config, {'pkg/eval.py': source}) == ['Field `Eval.simulated` is added']


def test_a_class_that_stops_being_a_dataclass_is_found(every_dataclass_config):
    source = BASE_SOURCES['pkg/eval.py'].replace(b'@dataclass\n', b'')
    assert changes(every_dataclass_config, {'pkg/eval.py': source}) == [
        'The decorators or bases of `Eval` have changed'
    ]


def test_a_changed_dataclass_decorator_on_a_guarded_class_is_found(config):
    source = BASE_SOURCES['pkg/eval.py'].replace(b'@dataclass\n', b'@dataclass(frozen=True)\n')
    assert changes(config, {'pkg/eval.py': source}) == ['The decorators or bases of `Eval` have changed']


def test_a_changed_base_of_a_guarded_class_is_found(config):
    source = BASE_SOURCES['pkg/base.py'].replace(b'Processor(Generic[T])', b'Processor(Generic[T], metaclass=ABCMeta)')
    assert changes(config, {'pkg/base.py': source}) == ['The decorators or bases of `Processor` have changed']


def test_a_changed_default_or_order_of_dataclass_fields_is_found(config):
    default = BASE_SOURCES['pkg/eval.py'].replace(b'= 1.0', b'= 2.0')
    assert changes(config, {'pkg/eval.py': default}) == ['Field `Eval.timeout_sec` is changed']
    swapped = BASE_SOURCES['pkg/eval.py'].replace(
        b'    name: str\n    timeout_sec: float = 1.0', b'    timeout_sec: float = 1.0\n    name: str'
    )
    assert changes(config, {'pkg/eval.py': swapped}) == ['The fields of `Eval` have a changed order']


def test_a_removed_guarded_class_is_found(config):
    assert changes(config, {'pkg/eval.py': b''}) == ['`Eval` is removed or moved']


def test_an_edit_to_policy_base_is_guarded_but_edits_to_executor_and_harness_are_not(config):
    paths = ['positronic/policy/base.py', 'positronic/policy/executor.py', 'positronic/policy/harness.py']
    assert changes(config, {}, paths) == ['Changed guarded file: `positronic/policy/base.py`']


def test_a_pimm_change_is_found(config):
    assert changes(config, {}, ['pimm/core.py', 'pimm/README.md']) == [
        'Changed guarded file: `pimm/core.py`',
        'Changed guarded file: `pimm/README.md`',
    ]


def test_a_pimm_test_change_is_not_found(config):
    assert changes(config, {}, ['pimm/tests/test_core.py', 'pimm/tests/conftest.py']) == []


def test_a_change_to_the_check_itself_is_found(config):
    own_files = ['.github/workflows/api-owner-review.yaml', 'utilities/check_api_owner_review.py']
    assert changes(config, {}, own_files) == [f'Changed guarded file: `{path}`' for path in own_files]


def test_a_new_codec_subclass_under_vendors_is_not_found(config):
    source = b'from pkg.codecs import Codec\n\nclass VendorCodec(Codec): ...\n'
    assert changes(config, {'positronic/vendors/acme/codecs.py': source}) == []


def test_a_new_codec_subclass_under_examples_is_not_found(config):
    source = b'from pkg.codecs import Codec\n\nclass ExampleCodec(Codec): ...\n'
    assert changes(config, {'examples/toy/policy.py': source}) == []


def test_a_new_codec_subclass_in_a_test_is_not_found(config):
    source = b'from pkg.codecs import Codec\n\nclass FakeCodec(Codec): ...\n'
    assert changes(config, {'pkg/codecs/tests/test_fake.py': source}) == []


def test_a_file_that_does_not_parse_is_found(config):
    assert changes(config, {'pkg/broken.py': b'class (:\n'}) == [
        '`pkg/broken.py` does not parse, so an API owner must read it'
    ]


def test_a_config_class_that_the_base_does_not_define_stops_the_check(config):
    stale = dataclasses.replace(config, guarded_classes=refs('pkg.eval:Gone'))
    with pytest.raises(SystemExit):
        gate.find_changes(BASE_SOURCES, BASE_SOURCES, [], stale)


def test_each_class_in_the_config_exists_in_this_repository():
    config = gate.Config.load(gate.CONFIG_PATH)
    modules = {ref.module for ref in config.guarded_classes + config.new_subclasses_of}
    sources = {}
    for module in modules:
        parts = module.split('.')
        for depth in range(1, len(parts)):
            init = Path(*parts[:depth], '__init__.py')
            sources[init.as_posix()] = (gate.REPO_ROOT / init).read_bytes()
        path = Path(*parts).with_suffix('.py')
        path = path if (gate.REPO_ROOT / path).exists() else Path(*parts, '__init__.py')
        sources[path.as_posix()] = (gate.REPO_ROOT / path).read_bytes()
    index = gate.Index(sources)
    every_dataclass = [ref for ref in config.guarded_classes if ref.qualname == gate.EVERY_DATACLASS]
    assert [ref for ref in every_dataclass if not gate.dataclass_names(index, ref.module)] == []
    named = [key for key in config.guarded_classes + config.new_subclasses_of if key not in every_dataclass]
    assert [key for key in named if index.find(key) is None] == []


def test_each_workflow_of_the_check_is_a_guarded_path():
    config = gate.Config.load(gate.CONFIG_PATH)
    workflows = [path.relative_to(gate.REPO_ROOT).as_posix() for path in WORKFLOWS.glob('api-owner-review*.yaml')]
    assert workflows
    assert [path for path in workflows if not config.is_guarded(path)] == []


def test_only_the_end_of_the_trigger_workflow_starts_the_check():
    trigger = yaml.safe_load((WORKFLOWS / 'api-owner-review-trigger.yaml').read_text())
    check = yaml.safe_load((WORKFLOWS / 'api-owner-review.yaml').read_text())
    # PyYAML reads the key `on` as `True`.
    assert check[True] == {'workflow_run': {'workflows': [trigger['name']], 'types': ['completed']}}


def review(login, state, commit_id=HEAD_SHA):
    return gate.Review(login=login, state=state, commit_id=commit_id)


OWNERS = ('Owner',)
# The id of the diff of each commit, as `commit_diff_id` gives it.
OTHER_DIFFS = {HEAD_SHA: 'head diff', OLD_SHA: 'old diff'}.__getitem__
SAME_DIFFS = {HEAD_SHA: 'one diff', OLD_SHA: 'one diff'}.__getitem__


def test_an_owner_approval_of_the_head_commit_counts():
    assert gate.owner_approval([review('owner', ReviewState.APPROVED)], OWNERS, 'someone', HEAD_SHA, OTHER_DIFFS)


def test_an_owner_approval_of_an_earlier_commit_with_another_diff_does_not_count():
    reviews = [review('Owner', ReviewState.APPROVED, OLD_SHA)]
    assert gate.owner_approval(reviews, OWNERS, 'someone', HEAD_SHA, OTHER_DIFFS) is None


def test_an_owner_approval_of_an_earlier_commit_with_the_same_diff_counts():
    reviews = [review('Owner', ReviewState.APPROVED, OLD_SHA)]
    assert gate.owner_approval(reviews, OWNERS, 'someone', HEAD_SHA, SAME_DIFFS) == (
        f'Owner approved {OLD_SHA[:7]}, which has the same diff as {HEAD_SHA[:7]}.'
    )


@pytest.mark.parametrize(
    'commit_id, diff_id', [(None, SAME_DIFFS), (OLD_SHA, {HEAD_SHA: 'one diff', OLD_SHA: None}.__getitem__)]
)
def test_an_owner_approval_of_a_commit_with_no_diff_holds_for_no_head(commit_id, diff_id):
    reviews = [review('Owner', ReviewState.APPROVED, commit_id)]
    assert gate.owner_approval(reviews, OWNERS, 'someone', HEAD_SHA, diff_id) is None


def test_an_approval_from_a_login_outside_the_owners_does_not_count():
    reviews = [review('someone', ReviewState.APPROVED, OLD_SHA)]
    assert gate.owner_approval(reviews, OWNERS, 'author', HEAD_SHA, SAME_DIFFS) is None


def test_the_latest_verdict_of_an_owner_counts():
    approved_then_blocked = [review('Owner', ReviewState.APPROVED), review('Owner', ReviewState.CHANGES_REQUESTED)]
    assert gate.owner_approval(approved_then_blocked, OWNERS, 'someone', HEAD_SHA, SAME_DIFFS) is None
    assert (
        gate.owner_approval([review('Owner', ReviewState.DISMISSED)], OWNERS, 'someone', HEAD_SHA, SAME_DIFFS) is None
    )
    approved_then_commented = [review('Owner', ReviewState.APPROVED), review('Owner', ReviewState.COMMENTED)]
    assert gate.owner_approval(approved_then_commented, OWNERS, 'someone', HEAD_SHA, SAME_DIFFS)


def test_an_author_in_the_owners_needs_no_approval():
    assert gate.owner_approval([], OWNERS, 'owner', HEAD_SHA, OTHER_DIFFS) == 'The author, owner, is an API owner.'


def git(repo: Path, *args: str) -> str:
    identity = ['-c', 'user.name=Test', '-c', 'user.email=test@example.com', '-c', 'commit.gpgsign=false']
    return subprocess.run(['git', '-C', str(repo), *identity, *args], check=True, capture_output=True, text=True).stdout


def commit(repo: Path, files: dict[str, str], message: str) -> str:
    for path, text in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    git(repo, 'add', '.')
    git(repo, 'commit', '-q', '-m', message)
    return git(repo, 'rev-parse', 'HEAD').strip()


DEPTH_CODEC = """from pkg.codecs import Codec


class Depth(Codec):
    def encode(self, data):
        if data:
            data = dict(data)
        return data
"""


@pytest.fixture
def repo(tmp_path):
    """A repository whose `main` holds the base sources, with the branch `topic` that adds a codec."""
    root = tmp_path / 'repo'
    git(tmp_path, 'init', '-q', '-b', 'main', str(root))
    commit(root, {path: source.decode() for path, source in BASE_SOURCES.items()}, 'base')
    git(root, 'checkout', '-q', '-b', 'topic')
    commit(root, {'pkg/codecs/depth.py': DEPTH_CODEC}, 'add a codec')
    git(root, 'checkout', '-q', 'main')
    return root


@pytest.fixture
def run_check(tmp_path, repo, config):
    """Runs the check of a head against `main` with one approval by vertix, and gives the status and the comment."""
    config_path = tmp_path / 'config.toml'
    config_path.write_text(
        '\n'.join(f'{name} = {json.dumps(list(map(str, value)))}' for name, value in vars(config).items())
    )
    reviews, comment = tmp_path / 'reviews.jsonl', tmp_path / 'comment.md'

    def run(head: str, approved: str) -> tuple[int, str]:
        reviews.write_text(json.dumps({'login': 'vertix', 'state': 'APPROVED', 'commit_id': approved}) + '\n')
        argv = ['--repo', str(repo), '--base', 'main', '--head', head, '--config', str(config_path)]
        status = gate.main([*argv, '--author', 'someone', '--reviews', str(reviews), '--comment', str(comment)])
        return status, comment.read_text()

    return run


def test_main_reads_both_revisions_from_git_and_writes_the_comment(repo, run_check):
    head = git(repo, 'rev-parse', 'topic').strip()
    base = git(repo, 'rev-parse', 'main').strip()
    status, text = run_check(head, approved=base)
    assert status == 1
    assert text.startswith(gate.COMMENT_MARKER)
    assert 'New subclass of `Codec`: `Depth` in `pkg/codecs/depth.py`' in text
    assert f'Waiting for an API owner to approve {head[:7]}' in text

    status, text = run_check(head, approved=head)
    assert status == 0
    assert f'vertix approved {head[:7]}.' in text


def test_new_non_test_files_in_policy_and_pimm_need_approval(repo, run_check):
    existing = 'positronic/policy/docs/existing.md'
    base = commit(repo, {existing: 'before', 'outside.md': 'move me'}, 'existing files')
    git(repo, 'checkout', '-q', '-b', 'new-files')
    git(repo, 'mv', 'outside.md', 'positronic/policy/docs/moved.md')
    head = commit(
        repo,
        {
            existing: 'after',
            'positronic/policy/help.py': 'class Help: pass',
            'pimm/nested/notes.md': 'notes',
            'positronic/policy/nested/tests/data.json': '{}',
            'positronic/policy/test_help.py': '',
            'pimm/nested/conftest.py': '',
            'other/file.md': '',
        },
        'add files',
    )
    status, text = run_check(head, approved=base)
    assert status == 1
    assert {line for line in text.splitlines() if line.startswith('- ')} == {
        '- Added guarded file: `pimm/nested/notes.md`',
        '- Added guarded file: `positronic/policy/docs/moved.md`',
        '- Added guarded file: `positronic/policy/help.py`',
    }


@pytest.mark.parametrize('approved', [None, 'c' * 40])
def test_an_approval_of_a_commit_that_the_repository_lacks_holds_for_no_head(repo, run_check, approved):
    head = git(repo, 'rev-parse', 'topic').strip()
    status, text = run_check(head, approved=approved)
    assert status == 1
    assert f'Waiting for an API owner to approve {head[:7]}' in text


def rebase_topic(repo: Path, edit=None) -> tuple[str, str]:
    """Moves `main` on by one unrelated commit, rebases `topic` onto it, and gives the old and new head of `topic`."""
    approved = git(repo, 'rev-parse', 'topic').strip()
    commit(repo, {'pkg/other.py': 'VALUE = 1\n'}, 'an unrelated change on main')
    git(repo, 'checkout', '-q', 'topic')
    git(repo, 'rebase', '-q', 'main')
    if edit:
        commit(repo, edit, 'edit the codec')
    git(repo, 'checkout', '-q', 'main')
    return approved, git(repo, 'rev-parse', 'topic').strip()


def test_an_approval_holds_after_a_rebase_with_the_same_diff(repo, run_check):
    approved, head = rebase_topic(repo)
    status, text = run_check(head, approved=approved)
    assert status == 0
    assert f'vertix approved {approved[:7]}, which has the same diff as {head[:7]}.' in text


@pytest.mark.parametrize(
    'edit',
    [
        DEPTH_CODEC.replace('dict(data)', 'list(data)'),
        # Only the whitespace changes, and the `return` moves into the `if`.
        DEPTH_CODEC.replace('        return data', '            return data'),
    ],
)
def test_an_approval_does_not_hold_after_a_rebase_that_changes_the_diff(repo, run_check, edit):
    approved, head = rebase_topic(repo, edit={'pkg/codecs/depth.py': edit})
    status, text = run_check(head, approved=approved)
    assert status == 1
    assert f'Waiting for an API owner to approve {head[:7]}' in text
