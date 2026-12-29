"""Find the changes in a pull request that need an approval from an API owner.

The script parses both revisions from git with `ast` and does not run them. `API_OWNER_REVIEW.md` tells what
`api_owner_review.toml` guards. The exit status is 0 when the change needs no approval or has one, and 1 otherwise.
"""

from __future__ import annotations

import argparse
import ast
import functools
import json
import subprocess
import sys
import tomllib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from fnmatch import fnmatch
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(__file__).with_name('api_owner_review.toml')
COMMENT_MARKER = '<!-- api-owner-review -->'
# A `guarded_classes` entry `module:*dataclasses` guards each top-level dataclass of the module.
EVERY_DATACLASS = '*dataclasses'


@dataclass(frozen=True)
class ClassRef:
    """A class by its module and qualname, written `module:qualname`."""

    module: str
    qualname: str

    @classmethod
    def parse(cls, text: str) -> ClassRef:
        module, _, qualname = text.partition(':')
        return cls(module, qualname)

    def __str__(self) -> str:
        return f'{self.module}:{self.qualname}'


@dataclass(frozen=True)
class Config:
    owners: tuple[str, ...]
    guarded_classes: tuple[ClassRef, ...]
    new_subclasses_of: tuple[ClassRef, ...]
    guarded_paths: tuple[str, ...]
    guarded_new_paths: tuple[str, ...]
    exempt_paths: tuple[str, ...]

    @classmethod
    def load(cls, path: Path) -> Config:
        data = tomllib.loads(path.read_text())
        return cls(
            owners=tuple(data['owners']),
            guarded_classes=tuple(map(ClassRef.parse, data['guarded_classes'])),
            new_subclasses_of=tuple(map(ClassRef.parse, data['new_subclasses_of'])),
            guarded_paths=tuple(data['guarded_paths']),
            guarded_new_paths=tuple(data.get('guarded_new_paths', ())),
            exempt_paths=tuple(data['exempt_paths']),
        )

    def is_exempt(self, path: str) -> bool:
        return any(fnmatch(path, pattern) for pattern in self.exempt_paths)

    def is_guarded(self, path: str, *, added: bool = False) -> bool:
        patterns = self.guarded_paths + self.guarded_new_paths if added else self.guarded_paths
        return not self.is_exempt(path) and any(fnmatch(path, pattern) for pattern in patterns)


class ReviewState(StrEnum):
    APPROVED = 'APPROVED'
    CHANGES_REQUESTED = 'CHANGES_REQUESTED'
    COMMENTED = 'COMMENTED'
    DISMISSED = 'DISMISSED'
    PENDING = 'PENDING'


@dataclass(frozen=True)
class Review:
    login: str | None
    state: ReviewState
    commit_id: str | None

    @classmethod
    def from_json(cls, line: str) -> Review:
        data = json.loads(line)
        return cls(data['login'], ReviewState(data['state']), data['commit_id'])


def dotted(expr: ast.expr) -> str | None:
    """The dotted name that `expr` refers to, with a subscript such as `Processor[...]` removed."""
    if isinstance(expr, ast.Subscript):
        return dotted(expr.value)
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        owner = dotted(expr.value)
        return owner and f'{owner}.{expr.attr}'
    return None


def iter_statements(node: ast.AST, prefix: str = '') -> Iterator[tuple[str, ast.stmt]]:
    """Each statement under `node`, with the qualname prefix of its scope."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.stmt):
            yield prefix, child
        if isinstance(child, ast.ClassDef):
            yield from iter_statements(child, f'{prefix}{child.name}.')
        elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
            yield from iter_statements(child, f'{prefix}{child.name}.<locals>.')
        elif isinstance(child, ast.stmt | ast.ExceptHandler | ast.match_case):
            yield from iter_statements(child, prefix)


@functools.cache
def parse(source: bytes) -> ast.Module | None:
    try:
        return ast.parse(source)
    except SyntaxError:
        return None


def module_name(path: str, packages: set[str]) -> str:
    parts = path.removesuffix('.py').split('/')
    if parts[-1] == '__init__':
        parts.pop()
    top = len(parts) - 1
    while top > 0 and '/'.join(parts[:top]) in packages:
        top -= 1
    return '.'.join(parts[top:])


@dataclass
class Module:
    """The bindings of one module. Each name keeps the bindings of every scope, so a lookup can only find too many."""

    path: str
    name: str
    tree: ast.Module
    classes: dict[str, ast.ClassDef] = field(default_factory=dict)
    imports: defaultdict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    star_imports: list[str] = field(default_factory=list)
    aliases: defaultdict[str, list[str]] = field(default_factory=lambda: defaultdict(list))

    def __post_init__(self):
        for prefix, node in iter_statements(self.tree):
            if isinstance(node, ast.ClassDef):
                self.classes[prefix + node.name] = node
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.partition('.')[0]
                    self.imports[local].add(alias.name if alias.asname else local)
            elif isinstance(node, ast.ImportFrom):
                self.add_import_from(node)
            elif isinstance(node, ast.Assign | ast.AnnAssign) and node.value and (target := dotted(node.value)):
                for name in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    if isinstance(name, ast.Name):
                        self.aliases[name.id].append(target)

    def add_import_from(self, node: ast.ImportFrom):
        source = self.name if self.path.endswith('__init__.py') else self.name.rpartition('.')[0]
        for _ in range(node.level - 1):
            source = source.rpartition('.')[0]
        source = '.'.join(filter(None, (source if node.level else '', node.module or '')))
        for alias in node.names:
            if alias.name == '*':
                self.star_imports.append(source)
            else:
                self.imports[alias.asname or alias.name].add(f'{source}.{alias.name}')


class Index:
    """The classes of one revision, with each base class resolved across modules."""

    def __init__(self, sources: dict[str, bytes]):
        packages = {path.rpartition('/')[0] for path in sources if path.rpartition('/')[2] == '__init__.py'}
        self.modules: dict[str, Module] = {}
        self.by_path: dict[str, Module] = {}
        self.unparsed: list[str] = []
        for path, source in sorted(sources.items()):
            if (tree := parse(source)) is None:
                self.unparsed.append(path)
                continue
            name = module_name(path, packages)
            # Two scripts with one base name in directories that are not packages.
            if name in self.modules:
                name = path.removesuffix('.py').replace('/', '.')
            self.by_path[path] = Module(path, name, tree)
            self.modules.setdefault(name, self.by_path[path])

    def find(self, ref: ClassRef) -> tuple[Module, ast.ClassDef] | None:
        module = self.modules.get(ref.module)
        node = module and module.classes.get(ref.qualname)
        return (module, node) if module and node else None

    def resolve(self, module: Module, ref: str, seen: frozenset = frozenset(), scope: str = '') -> Iterator[ClassRef]:
        """The keys of the classes that the dotted `ref` can name inside `module`, in the bases of the class `scope`."""
        if (module.name, ref) in seen:
            return
        seen |= {(module.name, ref)}
        # A class does not bind its own name before its bases resolve.
        enclosing = scope.split('.')[:-1]
        for depth in range(len(enclosing), -1, -1):
            qualname = '.'.join([*enclosing[:depth], ref])
            if qualname in module.classes and qualname != scope:
                yield ClassRef(module.name, qualname)
        head, _, rest = ref.partition('.')
        for target in module.aliases.get(head, ()):
            yield from self.resolve(module, '.'.join(filter(None, (target, rest))), seen)
        for target in module.imports.get(head, ()):
            yield from self.resolve_global('.'.join(filter(None, (target, rest))), seen)
        for source in module.star_imports:
            yield from self.resolve_global(f'{source}.{ref}', seen)

    def resolve_global(self, ref: str, seen: frozenset) -> Iterator[ClassRef]:
        parts = ref.split('.')
        for split in range(len(parts) - 1, 0, -1):
            if module := self.modules.get('.'.join(parts[:split])):
                yield from self.resolve(module, '.'.join(parts[split:]), seen)
                return

    def root_of(self, cls: ClassRef, roots: set[ClassRef], seen: frozenset = frozenset()) -> ClassRef | None:
        """The root in `roots` that the class `cls` is, or subclasses through any chain of bases."""
        if cls in roots:
            return cls
        found = self.find(cls)
        if cls in seen or found is None:
            return None
        module, node = found
        for ref in filter(None, map(dotted, node.bases)):
            for target in self.resolve(module, ref, scope=cls.qualname):
                if root := self.root_of(target, roots, seen | {cls}):
                    return root
        return None


def subclasses(index: Index, config: Config) -> dict[tuple[str, str], ClassRef]:
    """The root of each subclass of a root in `new_subclasses_of` outside the exempt paths, by path and qualname."""
    roots = set(config.new_subclasses_of)
    found = {}
    for module in index.by_path.values():
        if config.is_exempt(module.path):
            continue
        for qualname in module.classes:
            cls = ClassRef(module.name, qualname)
            if (root := index.root_of(cls, roots)) and root != cls:
                found[module.path, qualname] = root
    return found


def new_subclasses(base: Index, head: Index, config: Config) -> Iterator[str]:
    old, new = subclasses(base, config), subclasses(head, config)
    # A subclass that leaves one file and comes into another with the same name and root moves, and is not new.
    moved = Counter((qualname, root) for (path, qualname), root in old.items() if (path, qualname) not in new)
    for (path, qualname), root in new.items():
        if (path, qualname) in old:
            continue
        if moved[qualname, root]:
            moved[qualname, root] -= 1
            continue
        yield f'New subclass of `{root.qualname}`: `{qualname}` in `{path}`'


def is_public(name: str) -> bool:
    return not name.startswith('_') or (name.startswith('__') and name.endswith('__'))


def is_docstring(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and isinstance(statement.value.value, str)
    )


@dataclass(frozen=True)
class MethodDump:
    signature: str = ''
    body: str = ''


def members(node: ast.ClassDef) -> tuple[dict[str, MethodDump], dict[str, str]]:
    """The public methods of a class, and its annotated attributes as dumps.

    A docstring, a comment and the layout are not in the dumps.
    """
    methods: dict[str, MethodDump] = {}
    fields: dict[str, str] = {}
    for item in node.body:
        if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef) and is_public(item.name):
            body = item.body
            if is_docstring(body[0]):
                body = body[1:]
            parts = (type(item).__name__, item.args, item.returns, *item.decorator_list)
            signature = ''.join(part if isinstance(part, str) else ast.dump(part) for part in parts if part)
            earlier = methods.get(item.name, MethodDump())
            methods[item.name] = MethodDump(earlier.signature + signature, earlier.body + ''.join(map(ast.dump, body)))
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            fields[item.target.id] = ast.dump(item.annotation) + (ast.dump(item.value) if item.value else '')
    return methods, fields


def method_changes(name: str, old: dict[str, MethodDump], new: dict[str, MethodDump]) -> Iterator[str]:
    for method in sorted(old.keys() | new.keys()):
        before, after = old.get(method), new.get(method)
        if before is None or after is None:
            yield f'`{name}.{method}` is {"added" if before is None else "removed"}'
        elif before.signature != after.signature:
            yield f'`{name}.{method}` has a changed signature'
        elif before.body != after.body:
            yield f'`{name}.{method}` has a changed body'


def field_changes(name: str, old: dict[str, str], new: dict[str, str]) -> Iterator[str]:
    for attribute in sorted(old.keys() | new.keys()):
        before, after = old.get(attribute), new.get(attribute)
        if before != after:
            change = 'added' if before is None else 'removed' if after is None else 'changed'
            yield f'Field `{name}.{attribute}` is {change}'
    if old.keys() == new.keys() and list(old) != list(new):
        yield f'The fields of `{name}` have a changed order'


def is_dataclass(node: ast.ClassDef) -> bool:
    decorators = (dotted(item.func if isinstance(item, ast.Call) else item) for item in node.decorator_list)
    return any(ref and ref.rpartition('.')[2] == 'dataclass' for ref in decorators)


def dataclass_names(index: Index, module_name: str) -> list[str]:
    """The dataclasses that the module defines at its top level."""
    module = index.modules.get(module_name)
    classes = module.classes.items() if module else ()
    return [qualname for qualname, node in classes if '.' not in qualname and is_dataclass(node)]


def class_header(node: ast.ClassDef) -> list[str]:
    return [ast.dump(part) for part in (*node.decorator_list, *node.bases, *node.keywords)]


def class_changes(base: Index, head: Index, cls: ClassRef) -> Iterator[str]:
    if (old := base.find(cls)) is None:
        sys.exit(f'The config names `{cls}`, which the base revision does not define')
    if (new := head.find(cls)) is None:
        yield f'`{cls.qualname}` is removed or moved'
        return
    (_, old_class), (_, new_class) = old, new
    # A decorator such as `@dataclass(frozen=True)` and a base such as `ABC` shape the API too.
    if class_header(old_class) != class_header(new_class):
        yield f'The decorators or bases of `{cls.qualname}` have changed'
    (old_methods, old_fields), (new_methods, new_fields) = members(old_class), members(new_class)
    yield from method_changes(cls.qualname, old_methods, new_methods)
    yield from field_changes(cls.qualname, old_fields, new_fields)


def guarded_class_changes(base: Index, head: Index, config: Config) -> Iterator[str]:
    for entry in config.guarded_classes:
        if entry.qualname != EVERY_DATACLASS:
            yield from class_changes(base, head, entry)
            continue
        if entry.module not in base.modules:
            sys.exit(f'The config names `{entry}`, and the base revision has no module `{entry.module}`')
        old, new = dataclass_names(base, entry.module), dataclass_names(head, entry.module)
        yield from (f'`{added}` is a new dataclass in `{entry.module}`' for added in new if added not in old)
        for guarded in old:
            yield from class_changes(base, head, ClassRef(entry.module, guarded))


class GitChange(StrEnum):
    """File statuses between two commits with rename detection disabled."""

    ADDED = 'A'
    DELETED = 'D'
    MODIFIED = 'M'
    TYPE_CHANGED = 'T'


def find_changes(
    base_sources: dict[str, bytes],
    head_sources: dict[str, bytes],
    file_changes: Iterable[tuple[GitChange, str]],
    config: Config,
) -> list[str]:
    base, head = Index(base_sources), Index(head_sources)
    findings = [
        f'`{path}` does not parse, so an API owner must read it' for path in head.unparsed if not config.is_exempt(path)
    ]
    for status, path in file_changes:
        added = status is GitChange.ADDED
        if config.is_guarded(path, added=added):
            findings.append(f'{"Added" if added else "Changed"} guarded file: `{path}`')
    findings += new_subclasses(base, head, config)
    findings += guarded_class_changes(base, head, config)
    return findings


# A comment review leaves the reviewer's verdict as it was.
VERDICT_STATES = frozenset({ReviewState.APPROVED, ReviewState.CHANGES_REQUESTED, ReviewState.DISMISSED})


def owner_approval(
    reviews: list[Review], owners: tuple[str, ...], author: str, head_sha: str, diff_id: Callable[[str], str | None]
) -> str | None:
    """Why the owner approval holds for the head commit, or None when it does not.

    An approval holds for each commit whose `diff_id` is the same as that of the approved commit. An approval of no
    commit, or of a commit with no `diff_id`, holds for no commit.
    """
    owner_keys = {owner.casefold() for owner in owners}
    if author.casefold() in owner_keys:
        return f'The author, {author}, is an API owner.'
    verdicts = {
        review.login.casefold(): review for review in reviews if review.login and review.state in VERDICT_STATES
    }
    for login, review in verdicts.items():
        if login not in owner_keys or review.state is not ReviewState.APPROVED or review.commit_id is None:
            continue
        if review.commit_id == head_sha:
            return f'{review.login} approved {head_sha[:7]}.'
        if (approved_diff := diff_id(review.commit_id)) is not None and approved_diff == diff_id(head_sha):
            return f'{review.login} approved {review.commit_id[:7]}, which has the same diff as {head_sha[:7]}.'
    return None


def report(findings: list[str], approval: str | None, owners: tuple[str, ...], head_sha: str) -> str:
    lines = [COMMENT_MARKER, '### API owner review', '']
    if not findings:
        return '\n'.join([*lines, 'No change needs an approval from an API owner.', ''])
    owner_list = ', '.join(f'@{owner}' for owner in owners)
    lines += [f'These changes need an approval from an API owner ({owner_list}):', '']
    lines += [f'- {finding}' for finding in findings]
    status = approval or (
        f'Waiting for an API owner to approve {head_sha[:7]}. An approval of an earlier commit counts only when that '
        'commit has the same diff.'
    )
    return '\n'.join([*lines, '', f'**Status:** {status}', ''])


def git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(['git', '-C', str(repo), *args], input=stdin, capture_output=True, check=True).stdout


def has_commit(repo: Path, commit: str) -> bool:
    command = ['git', '-C', str(repo), 'cat-file', '-e', f'{commit}^{{commit}}']
    return subprocess.run(command, capture_output=True).returncode == 0


def commit_diff_id(repo: Path, base: str, commit: str) -> str | None:
    """The id of the diff from the merge base of `base` and `commit` to `commit`, or None when `repo` lacks `commit`.

    The id ignores line numbers, so a rebase that changes no line of the diff or of its context keeps it. Whitespace
    is part of the meaning of Python code, so `--verbatim` keeps it in the id, where `--stable` alone drops it.
    """
    if not has_commit(repo, commit):
        return None
    merge_base = git(repo, 'merge-base', base, commit).decode().strip()
    diff = git(repo, 'diff-tree', '-p', '--binary', '--no-renames', merge_base, commit)
    return git(repo, 'patch-id', '--verbatim', stdin=diff).decode().partition(' ')[0]


def read_sources(repo: Path, rev: str) -> dict[str, bytes]:
    """The `.py` files of `rev`, by path."""
    entries = []
    for line in git(repo, 'ls-tree', '-r', '-z', rev).split(b'\0'):
        meta, _, path = line.partition(b'\t')
        if meta.split()[1:2] == [b'blob'] and path.endswith(b'.py'):
            entries.append((path.decode(), meta.split()[2]))
    batch = git(repo, 'cat-file', '--batch', stdin=b''.join(sha + b'\n' for _, sha in entries))
    sources, position = {}, 0
    for path, _ in entries:
        header_end = batch.index(b'\n', position)
        size = int(batch[position:header_end].split()[2])
        sources[path] = batch[header_end + 1 : header_end + 1 + size]
        position = header_end + 2 + size
    return sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--repo', type=Path, default=REPO_ROOT, help='the git repository to read both revisions from')
    parser.add_argument('--base', default='origin/main', help='the branch that the pull request merges into')
    parser.add_argument('--head', default='HEAD', help='the head commit of the pull request')
    parser.add_argument('--author', default='', help='the GitHub login of the pull request author')
    parser.add_argument('--reviews', type=Path, help='a JSON line with login, state and commit_id per review')
    parser.add_argument('--comment', type=Path, help='write the pull request comment to this file')
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    head_sha = git(args.repo, 'rev-parse', args.head).decode().strip()
    merge_base = git(args.repo, 'merge-base', args.base, head_sha).decode().strip()
    diff = git(args.repo, 'diff', '--name-status', '--no-renames', '-z', merge_base, head_sha)
    fields = diff.decode().split('\0')[:-1]  # Alternating status and path, each terminated by NUL.
    findings = find_changes(
        read_sources(args.repo, merge_base),
        read_sources(args.repo, head_sha),
        zip(map(GitChange, fields[::2]), fields[1::2], strict=True),
        config,
    )
    reviews = [Review.from_json(line) for line in args.reviews.read_text().splitlines()] if args.reviews else []
    approval = None
    if findings:
        diff_id = functools.partial(commit_diff_id, args.repo, args.base)
        approval = owner_approval(reviews, config.owners, args.author, head_sha, diff_id)
    text = report(findings, approval, config.owners, head_sha)
    print(text)
    if args.comment:
        args.comment.write_text(text)
    return 0 if approval or not findings else 1


if __name__ == '__main__':
    sys.exit(main())
