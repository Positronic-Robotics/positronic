"""Read the structs of a git checkout, and score how near two structs are.

A struct is a class with field names: a dataclass, a pydantic model, a `NamedTuple`, a `TypedDict`, a plain class
with annotated fields, or an enum, whose members are its fields. Two structs with almost the same field names are
one value on two sides of a file, a message or a body, and the copies drift apart.
"""

import ast
import enum
import io
import re
import subprocess
import sys
import tokenize
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path, PurePosixPath

from utilities.check_channel_reads import is_test

RULE = 'struct-twin'
STRUCT_BASES = frozenset({'BaseModel', 'RootModel', 'NamedTuple', 'TypedDict', 'BaseSettings'})
ENUM_BASES = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag'})


class Kind(enum.Enum):
    """PLAIN: annotated fields and no known struct base; OTHER: not a struct. A subclass takes a kind earlier here."""

    ENUM = 'enum'
    STRUCT = 'struct'
    PLAIN = 'plain'
    OTHER = 'other'

    @property
    def rank(self) -> int:
        return list(Kind).index(self)


STATEMENT_LISTS = ('body', 'orelse', 'finalbody', 'handlers', 'cases')
HAS_CLASS = re.compile(rb'^[ \t]*class[ \t]', re.MULTILINE)
NOLINT = re.compile(r'#\s*NOLINT\(dup_struct\):?(.*)')


def git(*argv: str, cwd: Path) -> str:
    """The stdout of git in `cwd`. A non-zero exit raises."""
    out = subprocess.run(['git', *argv], cwd=cwd, capture_output=True, check=True)
    return out.stdout.decode('utf-8', errors='surrogateescape')


def git_answer(*argv: str, cwd: Path) -> bytes | None:
    """The stdout of git in `cwd`, or None where git answers no: a file that a revision lacks, a key that is unset."""
    out = subprocess.run(['git', *argv], cwd=cwd, capture_output=True, check=False)
    return out.stdout if out.returncode == 0 else None


def git_paths(*argv: str, cwd: Path) -> list[PurePosixPath]:
    """The paths that a `git ... -z` command lists."""
    return [PurePosixPath(p) for p in git(*argv, cwd=cwd).split('\0') if p]


@dataclass(frozen=True)
class RawClass:
    name: str  # with the classes and functions around it: `Left.Item`
    line: int
    bases: tuple[str, ...]  # as written: `Right.Base`
    own: tuple[str, ...]
    kind: Kind
    members: tuple[str, ...]  # the names it assigns: its members where a custom enum base makes it an enum
    nolint: str | None  # the reason of its NOLINT(dup_struct) comment


@dataclass(frozen=True)
class Struct:
    tree: str
    path: PurePosixPath
    name: str
    line: int
    enum: bool
    fields: frozenset[str]
    # Each inherited field name and the base that gives it: two classes of one base do not pair on its fields.
    inherited: frozenset[tuple[str, str]]
    ancestors: frozenset[str]  # the refs of its bases
    nolint: str | None

    @property
    def ref(self) -> str:
        return f'{self.tree}:{self.path}:{self.name}'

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


def _nolint(node: ast.ClassDef, lines: list[str]) -> str | None:
    """The reason of a NOLINT comment on the header of `node`, or on a comment line just above it."""
    first = min([d.lineno for d in node.decorator_list] + [node.lineno])
    above = [first - 1] if first > 1 and lines[first - 2].lstrip().startswith('#') else []
    span = [*above, *range(first, max(node.lineno, node.body[0].lineno - 1) + 1)]
    found = [m.group(1).strip() for n in span if (m := NOLINT.search(lines[n - 1]))]
    return ' '.join(found) if found else None


def _raw_class(node: ast.ClassDef, name: str, lines: list[str]) -> RawClass:
    bases, nolint = tuple(_name(b) for b in node.bases), _nolint(node, lines)
    short = {_last(b) for b in bases}
    targets = [t for s in node.body if isinstance(s, ast.Assign) for t in s.targets]
    targets += [s.target for s in node.body if isinstance(s, ast.AnnAssign) and s.value]  # `ON: int = 1`
    members = tuple(t.id for t in targets if isinstance(t, ast.Name) and not t.id.startswith('_'))
    if 'Protocol' in short or any(b.endswith(('Exception', 'Error')) for b in bases):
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


def classes_of(source: bytes, where: str) -> list[RawClass]:
    """Every class in `source`, nested ones too. A file that does not parse gives none and a warning."""
    if not HAS_CLASS.search(source):
        return []
    try:  # in the encoding that the coding cookie of the file declares, as Python reads it
        tree = ast.parse(source)
        text = source.decode(tokenize.detect_encoding(io.BytesIO(source).readline)[0])
    except (SyntaxError, ValueError):
        print(f'{where}: warning: {RULE}: not checked: the file does not parse', file=sys.stderr)
        return []
    lines, found, todo = text.split('\n'), [], [(tree, '')]
    while todo:  # a class statement sits only in a statement list, so expressions are not walked
        node, scope = todo.pop()
        if isinstance(node, ast.ClassDef):
            found.append(_raw_class(node, scope + node.name, lines))
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            scope = f'{scope}{node.name}.'
        todo.extend((child, scope) for name in STATEMENT_LISTS for child in getattr(node, name, ()))
    return sorted(found, key=lambda raw: raw.line)


def indexed(path: PurePosixPath) -> bool:
    """Whether `path` is production source: a test or a one-off script is not indexed."""
    return path.suffix == '.py' and not is_test(path) and 'oneoff' not in path.parts


def tree_name(root: Path) -> str:
    """The repository name of the checkout at `root`, from its `origin` remote: a struct ref names its tree by it."""
    url = (git_answer('config', '--get', 'remote.origin.url', cwd=root) or b'').decode().strip().rstrip('/')
    if not url:
        raise SystemExit(f'{root}: no `origin` remote names the repository, so its structs have no name')
    return url.removesuffix('.git').replace(':', '/').rsplit('/', 1)[-1]


class Tree:
    """The classes of one checkout's work tree by file, and the classes of the files that changed since `rev` there."""

    def __init__(self, root: Path, rev: str | None, changed: list[PurePosixPath]) -> None:
        self.name, self.root = tree_name(root), root
        # Each changed or deleted file, with its classes now and at `rev`: none for a file that one of them lacks.
        gone = (
            git_paths('diff', '--name-only', '-z', '--no-renames', '--diff-filter=D', rev, 'HEAD', cwd=root)
            if rev
            else []
        )
        paths = [p for p in changed if indexed(p) and (root / p).is_file()]
        paths += [p for p in gone if indexed(p)]
        self.now = {p: self.classes(p) for p in paths}
        self.then: dict[PurePosixPath, list[RawClass]] = {}
        for path in paths:
            blob = git_answer('show', f'{rev}:{path}', cwd=root) if rev else None
            self.then[path] = classes_of(blob, f'{path} at {rev}') if blob is not None else []

    def classes(self, path: PurePosixPath) -> list[RawClass]:
        """The classes of `path` in the work tree: none where the work tree lacks it."""
        file = self.root / path
        return classes_of(file.read_bytes(), str(path)) if file.is_file() else []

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
        return {p: self.now[p] if p in self.now else self.classes(p) for p in found}

    def structs(self, files: dict[PurePosixPath, list[RawClass]]) -> dict[str, Struct]:
        """Each struct of `files` (`self.files`, or the tree at `rev`) by its ref, with the fields of its bases."""
        by_name: dict[str, list[tuple[PurePosixPath, RawClass]]] = {}
        for path, found in files.items():
            for raw in found:
                by_name.setdefault(raw.name.rsplit('.', 1)[-1], []).append((path, raw))
        structs = (self._struct(path, raw, files, by_name) for path, found in files.items() for raw in found)
        return {s.ref: s for s in structs if s is not None}

    @property
    def at_rev(self) -> dict[PurePosixPath, list[RawClass]]:
        return self.files | self.then

    def _struct(self, path: PurePosixPath, raw: RawClass, files: dict, by_name: dict) -> Struct | None:
        """`raw` as a `Struct`, with the fields of its bases in `files`, or None where it is not one."""
        kind, fields = raw.kind, {f.lstrip('_').lower() for f in raw.own}
        inherited: dict[str, str] = {}
        todo, seen = [(b, path, raw.name) for b in raw.bases], set()
        while todo:
            name, at, child = todo.pop()
            # A base is the class of that name in the nearest scope around its subclass, else the only one in the tree.
            scopes = child.split('.')[:-1]
            here = {c.name: c for c in files.get(at, [])}
            near = [here[q] for i in range(len(scopes), -1, -1) if (q := '.'.join([*scopes[:i], name])) in here]
            hits = [(at, near[0])] if near else by_name.get(_last(name), [])
            if len(hits) != 1 or (hits[0][0], hits[0][1].name) in seen:
                continue
            base_path, base = hits[0]
            seen.add((base_path, base.name))
            if kind in (Kind.PLAIN, Kind.OTHER) and base.kind.rank < kind.rank:
                kind = base.kind
            for field in base.own:
                inherited.setdefault(field.lstrip('_').lower(), f'{self.name}:{base_path}:{base.name}')
            todo.extend((b, base_path, base.name) for b in base.bases)
        if kind is Kind.ENUM:  # members, also where only a custom enum base makes it an enum
            fields = {f.lstrip('_').lower() for f in raw.members}
        fields |= set(inherited)
        if kind is Kind.OTHER or len(fields) < 2:
            return None
        refs = frozenset(f'{self.name}:{base_path}:{name}' for base_path, name in seen)
        is_enum, names, given = kind is Kind.ENUM, frozenset(fields), frozenset(inherited.items())
        return Struct(self.name, path, raw.name, raw.line, is_enum, names, given, refs, raw.nolint)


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
    return any(
        x.nolint and re.search(rf'\b{re.escape(y.name.rsplit(".", 1)[-1])}\b', x.nolint) for x, y in ((a, b), (b, a))
    )
