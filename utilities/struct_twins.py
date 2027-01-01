"""Read the structs of a git checkout, and score how near two structs are.

A struct is a class with field names: a dataclass, a pydantic model, a `NamedTuple`, a `TypedDict`, a plain class
with annotated fields, or an enum, whose members are its fields. Two structs with almost the same field names are
one value on two sides of a file, a message or a body, and the copies drift apart.
"""

import ast
import bisect
import enum
import io
import logging
import multiprocessing
import os
import re
import subprocess
import sys
import tokenize
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from utilities.check_channel_reads import is_test
from utilities.check_int_enum_zero import ignored_names

RULE = 'struct-twin'


class Kind(enum.Enum):
    """PLAIN: annotated fields and no known struct base; OTHER: not a struct. A subclass takes a kind earlier here."""

    ENUM = 'enum'
    STRUCT = 'struct'
    PLAIN = 'plain'
    OTHER = 'other'

    @property
    def rank(self) -> int:
        return list(Kind).index(self)


logger = logging.getLogger(__name__)


def git_bytes(*argv: str, cwd: Path) -> bytes:
    """The stdout of git in `cwd`. A non-zero exit raises, and git writes its reason to stderr."""
    return subprocess.run(['git', *argv], cwd=cwd, stdout=subprocess.PIPE, check=True).stdout


def git(*argv: str, cwd: Path) -> str:
    return git_bytes(*argv, cwd=cwd).decode('utf-8', errors='surrogateescape')


def git_answer(*argv: str, cwd: Path) -> bytes | None:
    """The stdout of git in `cwd`, or None where git answers no with exit 1: an unset key, an absent ref, no merge base.

    Another non-zero exit raises."""
    out = subprocess.run(['git', *argv], cwd=cwd, stdout=subprocess.PIPE, check=False)
    if out.returncode == 1:
        return None
    out.check_returncode()
    return out.stdout


def git_paths(*argv: str, cwd: Path) -> list[PurePosixPath]:
    """The paths that a `git ... -z` command lists."""
    return [PurePosixPath(p) for p in git(*argv, cwd=cwd).split('\0') if p]


def files_at(rev: str, paths: list[PurePosixPath], cwd: Path) -> dict[PurePosixPath, bytes]:
    """The content at `rev` of each of `paths` that `rev` holds."""
    held = git_paths('ls-tree', '-r', '--name-only', '-z', rev, '--', *map(str, paths), cwd=cwd) if paths else []
    return {path: git_bytes('show', f'{rev}:{path}', cwd=cwd) for path in held}


class Base(NamedTuple):
    name: str  # as written: `Right.Base`
    imported_from: str | None  # `a.b` where the file binds the first part of the name with `from a.b import`


@dataclass(frozen=True)
class RawClass:
    name: str  # with the classes and functions around it: `Left.Item`
    line: int
    bases: tuple[Base, ...]
    own: tuple[str, ...]
    kind: Kind
    members: tuple[str, ...]  # the names it assigns: its members where a custom enum base makes it an enum
    nolint: str | None  # the reason of its NOLINT(dup_struct) comment


# NOLINT(dup_struct): a Module holds the syntax tree of one module; a Ref names a struct of a checkout.
class Ref(NamedTuple):
    """A struct by its tree, file and class name, written `tree:path:Class`."""

    tree: str
    path: PurePosixPath
    name: str

    @classmethod
    def parse(cls, text: str) -> 'Ref':
        parts = text.split(':')
        if len(parts) != 3:
            raise ValueError(f'a struct ref is `tree:path:Class`, not {text!r}')
        return cls(parts[0], PurePosixPath(parts[1]), parts[2])

    def __str__(self) -> str:
        return f'{self.tree}:{self.path}:{self.name}'


@dataclass(frozen=True)
class Struct:
    ref: Ref
    line: int
    enum: bool
    fields: frozenset[str]
    # Each inherited field name and the base that gives it: two classes of one base do not pair on its fields.
    inherited: frozenset[tuple[str, Ref]]
    ancestors: frozenset[Ref]  # its bases
    nolint: str | None

    @property
    def shape(self) -> tuple:
        """What the score reads."""
        return self.enum, self.fields, self.inherited, self.ancestors


def _name(node: ast.expr) -> str:
    """The dotted name of a base, a decorator or an annotation: `Right.Base`, `dataclasses.dataclass`."""
    node = node.func if isinstance(node, ast.Call) else node
    node = node.value if isinstance(node, ast.Subscript) else node
    if isinstance(node, ast.Attribute):
        return f'{_name(node.value)}.{node.attr}'
    return node.id if isinstance(node, ast.Name) else ''


def _last(name: str) -> str:
    return name.rsplit('.', 1)[-1]


NOLINT = re.compile(r'#\s*NOLINT\(dup_struct\):?(.*)')


def _nolint(node: ast.ClassDef, lines: list[str]) -> str | None:
    """The reason of a NOLINT comment on the header of `node`, or on a comment line just above it."""
    first = min([d.lineno for d in node.decorator_list] + [node.lineno])
    above = [first - 1] if first > 1 and lines[first - 2].lstrip().startswith('#') else []
    span = [*above, *range(first, max(node.lineno, node.body[0].lineno - 1) + 1)]
    found = [m.group(1).strip() for n in span if (m := NOLINT.search(lines[n - 1]))]
    return ' '.join(found) if found else None


STRUCT_BASES = frozenset({'BaseModel', 'RootModel', 'NamedTuple', 'TypedDict', 'BaseSettings'})
ENUM_BASES = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag'})


def _raw_class(node: ast.ClassDef, name: str, lines: list[str], modules: dict[str, str]) -> RawClass:
    bases = tuple(Base(n, modules.get(n.partition('.')[0])) for n in map(_name, node.bases))
    short, nolint = {_last(b.name) for b in bases}, _nolint(node, lines)
    assigned = [(t, s.value) for s in node.body if isinstance(s, ast.Assign) for t in s.targets]
    assigned += [(s.target, s.value) for s in node.body if isinstance(s, ast.AnnAssign) and s.value]  # `ON: int = 1`
    names = [(t.id, value) for t, value in assigned if isinstance(t, ast.Name)]
    ignored = {n for name, value in names if name == '_ignore_' for n in ignored_names(value) or ()}
    members = tuple(name for name, _ in names if not name.startswith('_') and name not in ignored)
    if 'Protocol' in short or any(b.name.endswith(('Exception', 'Error')) for b in bases):
        return RawClass(name, node.lineno, bases, (), Kind.OTHER, (), nolint)
    if ENUM_BASES & short:
        return RawClass(name, node.lineno, bases, members, Kind.ENUM, members, nolint)
    own = tuple(
        s.target.id
        for s in node.body
        if isinstance(s, ast.AnnAssign)
        and isinstance(s.target, ast.Name)
        and s.target.id != 'model_config'
        and _last(_name(s.annotation)) not in ('ClassVar', 'Final')
    )
    decorated = any(_last(_name(d)) == 'dataclass' for d in node.decorator_list)
    kind = Kind.STRUCT if decorated or STRUCT_BASES & short else Kind.PLAIN if own else Kind.OTHER
    return RawClass(name, node.lineno, bases, own, kind, members, nolint)


def _word_lines(text: str, word: str) -> list[int]:
    """The number of each line of `text` that holds `word`, in order. Each line of `text` ends with '\n'."""
    found, line, at = [], 1, 0
    while (hit := text.find(word, at)) >= 0:
        line += text.count('\n', at, hit)
        found.append(line)
        at = hit + len(word)
    return found


def _spans_a_line(node: ast.AST, lines: list[int]) -> bool:
    """Whether the statement `node` spans one of the sorted `lines`. A match case has no lines, so it spans all."""
    first, last = getattr(node, 'lineno', None), getattr(node, 'end_lineno', None)
    if first is None or last is None:
        return True
    at = bisect.bisect_left(lines, first)
    return at < len(lines) and lines[at] <= last


HAS_CLASS = re.compile(rb'\bclass\b')  # a class statement holds the word, whatever its line ends and bytes before it
STATEMENT_LISTS = ('body', 'orelse', 'finalbody', 'handlers', 'cases')


def _import_modules(tree: ast.Module) -> dict[str, str]:
    """The module of each name that an absolute `from` import binds outside the functions and classes of `tree`."""
    found, todo = {}, [tree]
    while todo:
        node = todo.pop()
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.update((alias.asname or alias.name, node.module) for alias in node.names)
        elif not isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            todo.extend(child for name in STATEMENT_LISTS for child in getattr(node, name, ()))
    return found


def classes_of(source: bytes, where: str) -> list[RawClass]:
    """Every class in `source`, nested ones too. A file that does not parse gives none and an error in the log."""
    if not HAS_CLASS.search(source):
        return []
    try:  # in the encoding that the coding cookie of the file declares, as Python reads it
        tree = ast.parse(source)
        text = source.decode(tokenize.detect_encoding(io.BytesIO(source).readline)[0])
    except (SyntaxError, ValueError) as error:
        # The other files are still checked: the interpreter and the tests refuse this file on their own.
        logger.error('%s: %s: not checked: the file does not parse: %s', where, RULE, error)
        return []
    if '\r' in text:  # the parser also ends a line at '\r\n' and at '\r'
        text = text.replace('\r\n', '\n').replace('\r', '\n')
    lines, found, todo, marks = text.split('\n'), [], [(tree, '')], _word_lines(text, 'class')
    modules = _import_modules(tree)
    while todo:  # a class statement sits only in a statement list, so expressions are not walked
        node, scope = todo.pop()
        if isinstance(node, ast.ClassDef):
            found.append(_raw_class(node, scope + node.name, lines, modules))
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            scope = f'{scope}{node.name}.'
        statements = (child for name in STATEMENT_LISTS for child in getattr(node, name, ()))
        todo.extend((child, scope) for child in statements if _spans_a_line(child, marks))
    return sorted(found, key=lambda raw: raw.line)


def classes_in(root: Path, path: PurePosixPath) -> list[RawClass]:
    """The classes of `path` in the work tree at `root`: none where the work tree lacks it."""
    file = root / path
    return classes_of(file.read_bytes(), str(path)) if file.is_file() else []


def cores() -> int:
    """The number of cores that this process may run on."""
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1


def _classes_in_each(root: Path, paths: list[PurePosixPath]) -> list[list[RawClass]]:
    return [classes_in(root, path) for path in paths]


WORKERS = 4  # the most processes that read a tree: a shared host keeps its other cores
FILES_PER_WORKER = 64  # a process for fewer files costs more than it saves


def read_classes(
    root: Path, paths: list[PurePosixPath], workers: int | None = None
) -> dict[PurePosixPath, list[RawClass]]:
    """The classes of each of `paths` in the work tree at `root`, read in `workers` processes.

    By default, a process reads each 64 files, with no more processes than 4 and the cores that this one may use. One
    process reads them where `workers` is below 2. Each other process is a new interpreter, which this one does not
    fork: it imports this module from the directory of its package, also where the caller has left that directory."""
    if workers is None:
        workers = min(WORKERS, cores(), len(paths) // FILES_PER_WORKER)
    if workers < 2:
        return dict(zip(paths, _classes_in_each(root, paths), strict=True))
    chunks = [paths[i::workers] for i in range(workers)]  # interleaved, so that each takes a share of the large files
    package_root = str(Path(__file__).resolve().parents[1])
    sys.path.insert(0, package_root)  # a new interpreter starts with the `sys.path` of this one
    try:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            parts = list(pool.map(_classes_in_each, [root] * workers, chunks))
    finally:
        sys.path.remove(package_root)
    return {
        path: found for chunk, part in zip(chunks, parts, strict=True) for path, found in zip(chunk, part, strict=True)
    }


def indexed(path: PurePosixPath) -> bool:
    """Whether `path` is production source: a test or a one-off script is not indexed."""
    return path.suffix == '.py' and not is_test(path) and 'oneoff' not in path.parts


def tree_name(root: Path) -> str:
    """The repository name of the checkout at `root`, from its `origin` remote: a struct ref names its tree by it."""
    url = (git_answer('config', '--get', 'remote.origin.url', cwd=root) or b'').decode().strip().rstrip('/')
    if not url:
        raise SystemExit(f'{root}: no `origin` remote names the repository, so its structs have no name')
    return url.removesuffix('.git').replace(':', '/').rsplit('/', 1)[-1]


ClassAt = tuple[PurePosixPath, RawClass]  # a class and the file that holds it


class Tree:
    """The classes of one checkout's work tree by file, and the classes of the files that changed since `rev` there."""

    def __init__(self, root: Path, rev: str | None, changed: list[PurePosixPath]) -> None:
        self.name, self.root = tree_name(root), root
        # Each file that git sees renamed since `rev`, by its path at `rev`, with its path now.
        status = (
            git('diff', '--name-status', '-z', '--find-renames', '--diff-filter=R', rev, 'HEAD', cwd=root)
            if rev
            else ''
        )
        fields = status.split('\0')
        self.renamed = {
            PurePosixPath(old): PurePosixPath(new) for old, new in zip(fields[1::3], fields[2::3], strict=True)
        }
        # Each changed or deleted file, with its classes now and at `rev`: none for a file that one of them lacks.
        gone = (
            git_paths('diff', '--name-only', '-z', '--no-renames', '--diff-filter=D', rev, 'HEAD', cwd=root)
            if rev
            else []
        )
        paths = [p for p in dict.fromkeys([*changed, *gone]) if indexed(p)]
        self.now = read_classes(root, paths)
        blobs = files_at(rev, paths, root) if rev else {}
        self.then = {p: classes_of(blobs[p], f'{p} at {rev}') if p in blobs else [] for p in paths}

    def classes(self, path: PurePosixPath) -> list[RawClass]:
        """The classes of `path` in the work tree: none where the work tree lacks it."""
        return classes_in(self.root, path)

    def touched(self) -> bool:
        """Whether the change adds, removes or alters a class: only such a change can make a pair."""

        def shape(found: list[RawClass]) -> Counter[tuple]:
            return Counter((raw.name, raw.bases, raw.own, raw.members, raw.kind) for raw in found)

        return any(shape(self.now[p]) != shape(self.then[p]) for p in self.now)

    @cached_property
    def files(self) -> dict[PurePosixPath, list[RawClass]]:
        """The classes of every file of the tree, read on first use."""
        listed = git_paths('ls-files', '-z', '--', '*.py', cwd=self.root)
        found = [p for p in dict.fromkeys([*listed, *self.now]) if indexed(p)]  # a named file before it is staged
        read = read_classes(self.root, [p for p in found if p not in self.now])
        return {p: self.now[p] if p in self.now else read[p] for p in found}

    @staticmethod
    def _in_module(base: str, path: PurePosixPath) -> bool:
        """Whether `path` can hold `base` as written: `models.Arm` only in a module `models`, `Arm` in any module."""
        module = base.split('.')[-2:-1]
        return not module or (path.parent.name if path.stem == '__init__' else path.stem) == module[0]

    def _base(self, name: str, at: PurePosixPath, child: str, files: dict, by_name: dict) -> ClassAt | None:
        """The class that the base `name` of the class `child` of `at` names, or None where none or several are.

        It is the class of that name in the nearest scope around `child`, else the only one in the tree."""
        scopes = child.split('.')[:-1]
        here = {c.name: c for c in files.get(at, [])}
        near = [here[q] for i in range(len(scopes), -1, -1) if (q := '.'.join([*scopes[:i], name])) in here]
        hits = [(at, near[0])] if near else [h for h in by_name.get(_last(name), []) if self._in_module(name, h[0])]
        return hits[0] if len(hits) == 1 else None

    @staticmethod
    def _merge(orders: list[list[ClassAt]]) -> list[ClassAt] | None:
        """The C3 merge of `orders`, as Python merges the orders of the bases of a class, or None where none is."""
        merged, orders = [], [order for order in orders if order]
        while orders:
            head = next((o[0] for o in orders if not any(o[0] in rest[1:] for rest in orders)), None)
            if head is None:
                return None
            merged.append(head)
            orders = [rest for order in orders if (rest := order[1:] if order[0] == head else order)]
        return merged

    def _order(self, class_at: ClassAt, files: dict, by_name: dict, done: dict, entered: set) -> list[ClassAt]:
        """`class_at` and the classes it inherits from, in Python's method resolution order.

        Where the bases have no such order, they come depth first and left to right. A base that leads back to a class
        in `entered` is left out, and `done` keeps each order found."""
        if class_at not in done:
            entered.add(class_at)
            path, raw = class_at
            found = (self._base(base.name, path, raw.name, files, by_name) for base in raw.bases)
            bases = [base for base in found if base and base not in entered]
            orders = [self._order(base, files, by_name, done, entered) for base in bases]
            entered.discard(class_at)
            merged = self._merge([*orders, bases])
            done[class_at] = [
                class_at,
                *(merged if merged is not None else dict.fromkeys(k for o in orders for k in o)),
            ]
        return done[class_at]

    def _struct(self, class_at: ClassAt, ancestors: list[ClassAt]) -> Struct | None:
        """`class_at` as a `Struct`, with the fields of its `ancestors` in their order, or None where it is not one."""
        path, raw = class_at
        kind, fields = raw.kind, {f.lstrip('_').lower() for f in raw.own}
        inherited: dict[str, Ref] = {}  # each field with the first ancestor that declares it
        for base_path, base in ancestors:
            if kind in (Kind.PLAIN, Kind.OTHER) and base.kind.rank < kind.rank:
                kind = base.kind
            for field in base.own:
                inherited.setdefault(field.lstrip('_').lower(), Ref(self.name, base_path, base.name))
        if kind is Kind.ENUM:  # members, also where only a custom enum base makes it an enum
            fields = {f.lstrip('_').lower() for f in raw.members}
        fields |= set(inherited)
        if kind is Kind.OTHER or len(fields) < 2:
            return None
        refs = frozenset(Ref(self.name, base_path, base.name) for base_path, base in ancestors)
        is_enum, names, given = kind is Kind.ENUM, frozenset(fields), frozenset(inherited.items())
        return Struct(Ref(self.name, path, raw.name), raw.line, is_enum, names, given, refs, raw.nolint)

    @staticmethod
    def _without_outside_bases(files: dict[PurePosixPath, list[RawClass]]) -> dict[PurePosixPath, list[RawClass]]:
        """`files` without each base that comes from a module outside them: a class of `files` can have its name."""
        dotted = {path.with_suffix('').parts for path in files}
        # Each run of path parts: `client/app/state.py` is imported as `app.state`, and its directory as `app`.
        modules = {'.'.join(p[i:j]) for p in dotted for i in range(len(p)) for j in range(i + 1, len(p) + 1)}

        def without(raw: RawClass) -> RawClass:
            bases = tuple(b for b in raw.bases if b.imported_from is None or b.imported_from in modules)
            return raw if len(bases) == len(raw.bases) else replace(raw, bases=bases)

        return {path: [without(raw) for raw in found] for path, found in files.items()}

    def structs(self, files: dict[PurePosixPath, list[RawClass]]) -> dict[Ref, Struct]:
        """Each struct of `files` (`self.files`, or the tree at `rev`) by its ref, with the fields of its bases."""
        files = self._without_outside_bases(files)
        by_name: dict[str, list[ClassAt]] = {}
        for path, found in files.items():
            for raw in found:
                by_name.setdefault(raw.name.rsplit('.', 1)[-1], []).append((path, raw))
        done: dict[ClassAt, list[ClassAt]] = {}
        classes = [(path, raw) for path, found in files.items() for raw in found]
        structs = (self._struct(k, self._order(k, files, by_name, done, set())[1:]) for k in classes)
        return {s.ref: s for s in structs if s is not None}

    def moved(self, ref: Ref) -> Ref:
        """`ref`, named at `rev`, with the path that its file has now: a renamed file keeps its structs."""
        return ref._replace(path=self.renamed.get(ref.path, ref.path))

    def structs_at_rev(self) -> dict[Ref, Struct]:
        """Each struct of the tree at `rev` by its ref, where each ref names the path that its file has now."""
        found = (
            replace(
                s,
                ref=self.moved(s.ref),
                inherited=frozenset((name, self.moved(base)) for name, base in s.inherited),
                ancestors=frozenset(map(self.moved, s.ancestors)),
            )
            for s in self.structs(self.files | self.then).values()
        )
        return {s.ref: s for s in found}


def score(a: Struct, b: Struct, weight: dict[str, float]) -> tuple[float, frozenset[str]]:
    """The score of the pair and the names it shares, without the names both inherit from one base.

    The score is the Jaccard index of the names weighted by rarity, and with three shared names at least 0.85 of the
    share of the smaller struct."""
    if a.enum != b.enum or a.ref in b.ancestors or b.ref in a.ancestors:
        return 0.0, frozenset()
    common = {name for name, _base in a.inherited & b.inherited}
    shared = (a.fields & b.fields) - common
    if len(shared) < 2:
        return 0.0, frozenset()
    unseen = max(weight.values(), default=1.0)

    def mass(names: Iterable[str]) -> float:
        return sum(weight.get(name, unseen) for name in names)

    value = mass(shared) / mass((a.fields | b.fields) - common)
    if len(shared) >= 3:
        value = max(value, 0.85 * mass(shared) / min(mass(a.fields - common), mass(b.fields - common)))
    return value, frozenset(shared)


def marked(a: Struct, b: Struct) -> bool:
    """Whether the NOLINT comment of one struct of the pair names the other."""
    return any(x.nolint and re.search(rf'\b{re.escape(_last(y.ref.name))}\b', x.nolint) for x, y in ((a, b), (b, a)))
