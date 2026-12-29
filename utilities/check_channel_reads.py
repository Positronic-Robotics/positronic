"""Fail a read of a channel key outside the channel's codec.

A registry names the key constants of each channel (a message, a file, the statics of an episode), its codec
modules and its round-trip test. A read of a key (`x[K]`, `x[K] += v`, `x.get(K)`, `x.pop(K)`, `x.setdefault(K)`,
`K in x`) outside the codec modules and the tests fails. The reads that exist when a channel joins go on a list,
whose entries only go down.

Usage, in a git checkout:
  check_channel_reads.py --registry FILE --list FILE [--base REF]   # check the working tree
  check_channel_reads.py --registry FILE --list FILE --write        # write the list from the working tree

The registry is TOML, one table for each channel:
  [channels.<name>]
  keys = ["package.module:NAME", "package.module:*"]   # `*` is each upper-case string constant of the module
  codec = ["path/to/codec.py"]
  test = "path/to/tests/test_codec.py::test_round_trip"

The list is JSON: {path: {"package.module:NAME": count}}. With `--base`, an entry that holds more reads than at the
merge base fails, unless the base registry has no channel with the key. A file that git saw renamed keeps the
entries of its old path.
"""

import argparse
import ast
import json
import os
import subprocess
import sys
import tomllib
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NamedTuple

TEST_DIRS = frozenset({'tests', 'test'})
COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
SCOPES = (*FUNCTIONS, ast.ClassDef, *COMPREHENSIONS)
Scope = (
    ast.Module
    | ast.FunctionDef
    | ast.AsyncFunctionDef
    | ast.Lambda
    | ast.ClassDef
    | ast.ListComp
    | ast.SetComp
    | ast.DictComp
    | ast.GeneratorExp
)


class KeyRef(NamedTuple):
    """A key as the registry and the list write it: `package.module:NAME`, or `package.module:*`."""

    module: str
    name: str

    @classmethod
    def parse(cls, text: str) -> 'KeyRef':
        module, _, name = text.partition(':')
        return cls(module, name)

    def __str__(self) -> str:
        return f'{self.module}:{self.name}'


Reads = dict[PurePosixPath, Counter[KeyRef]]
Listed = dict[PurePosixPath, dict[KeyRef, int]]


@dataclass(frozen=True)
class Channel:
    name: str
    keys: tuple[KeyRef, ...]
    codec: tuple[PurePosixPath, ...]
    test: PurePosixPath
    test_name: str


class Owner(NamedTuple):
    path: PurePosixPath  # the module that defines the constant
    name: str


# NOLINT(dup_struct): an import by module file, None for the module itself; KeyRef is a registry key by module name.
class Binding(NamedTuple):
    module: PurePosixPath
    name: str | None  # the constant that the import names; None where it names the module


class Names(NamedTuple):
    """The names that one scope binds: to a module or a constant of this tree, and in any other way."""

    bound: dict[str, Binding]
    other: frozenset[str]


# The names of the scopes that a name can resolve in, the innermost first.
Visible = tuple[Names, ...]


class Key(NamedTuple):
    ref: KeyRef
    channel: Channel


def git(*argv: str) -> str:
    return subprocess.run(['git', *argv], check=True, capture_output=True, text=True).stdout


def is_test(path: PurePosixPath) -> bool:
    return bool(TEST_DIRS & set(path.parent.parts)) or path.name.startswith('test_') or path.name == 'conftest.py'


def string_constants(tree: ast.Module) -> set[str]:
    names = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target, value = stmt.target, stmt.value
        else:
            continue
        text = isinstance(value, ast.JoinedStr) or (isinstance(value, ast.Constant) and isinstance(value.value, str))
        if isinstance(target, ast.Name) and text:
            names.add(target.id)
    return names


def body(scope: Scope) -> list[ast.AST]:
    """The parts of `scope` that it runs itself. A comprehension runs its first iterable in the scope around it."""
    if isinstance(scope, ast.Lambda):
        return [scope.body]
    if isinstance(scope, COMPREHENSIONS):
        first, *rest = scope.generators
        heads = [scope.key, scope.value] if isinstance(scope, ast.DictComp) else [scope.elt]
        return [*heads, first.target, *first.ifs, *rest]
    return list(scope.body)


def outer_parts(node: ast.AST) -> list[ast.AST]:
    """The parts of a function, a class or a comprehension that the scope around it runs: decorators, defaults,
    bases and the first iterable."""
    if isinstance(node, ast.ClassDef):
        return [*node.decorator_list, *node.bases, *node.keywords]
    if isinstance(node, COMPREHENSIONS):
        return [node.generators[0].iter]
    if isinstance(node, FUNCTIONS):
        decorators = [] if isinstance(node, ast.Lambda) else node.decorator_list
        return [*decorators, *node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)]
    return []


# The nodes that bind the name that they hold.
DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)


def other_names(scope: Scope) -> frozenset[str]:
    """The names that `scope` binds by a parameter, an assignment, a loop, a `with`, an `except`, a `case`, an
    import or a definition."""
    names = set()
    if isinstance(scope, FUNCTIONS):
        args = scope.args
        names |= {a.arg for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg] if a}
    for node in scope_nodes(body(scope)):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            names.add(node.id)
        elif isinstance(node, DEFINITIONS) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            names |= {alias.asname or alias.name.partition('.')[0] for alias in node.names}
    return frozenset(names)


def scope_nodes(top: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """The nodes from `top` down that one scope runs, and not the bodies of the functions and the classes in it."""
    todo = deque(top)
    while todo:
        node = todo.popleft()
        yield node
        todo.extend(outer_parts(node) if isinstance(node, SCOPES) else ast.iter_child_nodes(node))


def read_file(path: PurePosixPath) -> bytes:
    return Path(path).read_bytes()


class Tree:
    """The Python files of a revision, and the module that each import names. `read` gives the text of a file: the
    working tree's by default."""

    def __init__(self, paths: list[PurePosixPath], read: Callable[[PurePosixPath], str | bytes] = read_file) -> None:
        self.paths = set(paths)
        self.read = read
        self.by_module: dict[str, list[PurePosixPath]] = defaultdict(list)
        for path in paths:
            parts = path.parent.parts if path.stem == '__init__' else path.with_suffix('').parts
            for i in range(len(parts)):
                self.by_module['.'.join(parts[i:])].append(path)
        self._parsed: dict[PurePosixPath, ast.Module] = {}
        self._constants: dict[PurePosixPath, set[str]] = {}
        self._names: dict[Scope, Names] = {}

    def parsed(self, path: PurePosixPath) -> ast.Module:
        if path not in self._parsed:
            self._parsed[path] = ast.parse(self.read(path), str(path))
        return self._parsed[path]

    def constants(self, path: PurePosixPath) -> set[str]:
        if path not in self._constants:
            self._constants[path] = string_constants(self.parsed(path))
        return self._constants[path]

    def module(self, name: str) -> PurePosixPath | None:
        found = self.by_module.get(name, [])
        return found[0] if len(found) == 1 else None

    def names(self, path: PurePosixPath, scope: Scope) -> Names:
        """The names that `scope` binds: each import, each module constant, and the other names."""
        if scope in self._names:
            return self._names[scope]
        bound: dict[str, Binding] = {}
        package = list(path.parent.parts)
        for node in scope_nodes(body(scope)):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (found := self.module(alias.name)) is not None:
                        bound[alias.asname or alias.name] = Binding(found, None)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    base = '.'.join(package[: len(package) - node.level + 1] + ([base] if base else []))
                for alias in node.names:
                    if (found := self.module(f'{base}.{alias.name}' if base else alias.name)) is not None:
                        bound[alias.asname or alias.name] = Binding(found, None)
                    elif (found := self.module(base)) is not None:
                        bound[alias.asname or alias.name] = Binding(found, alias.name)
        if isinstance(scope, ast.Module):
            bound |= {name: Binding(path, name) for name in self.constants(path)}
        self._names[scope] = Names(bound, other_names(scope) - bound.keys())
        return self._names[scope]

    def owner(self, path: PurePosixPath, name: str, depth: int = 0) -> Owner | None:
        """The module that defines the string constant `name` of `path`, through re-exports."""
        if name in self.constants(path):
            return Owner(path, name)
        bound = self.names(path, self.parsed(path)).bound.get(name)
        if bound is None or bound.name is None or depth > 8:
            return None
        return self.owner(bound.module, bound.name, depth + 1)


def load_registry(text: str) -> list[Channel]:
    channels = []
    for name, table in sorted(tomllib.loads(text).get('channels', {}).items()):
        test, _, test_name = table['test'].partition('::')
        codec = tuple(PurePosixPath(p) for p in table['codec'])
        keys = tuple(KeyRef.parse(key) for key in table['keys'])
        channels.append(Channel(name, keys, codec, PurePosixPath(test), test_name))
    return channels


def read_list(text: str) -> Listed:
    listed = json.loads(text)
    return {PurePosixPath(p): {KeyRef.parse(k): n for k, n in entries.items()} for p, entries in listed.items()}


def file_faults(ch: Channel, tree: Tree) -> list[str]:
    """A codec file or a test function that the channel names and the tree does not have."""
    faults = [f'channel {ch.name}: codec {p} is not a file of this tree' for p in ch.codec if p not in tree.paths]
    tests = ast.walk(tree.parsed(ch.test)) if ch.test in tree.paths else ()
    if not any(isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == ch.test_name for n in tests):
        faults.append(f'channel {ch.name}: no test {ch.test_name} in {ch.test}')
    return faults


def key_owners(ch: Channel, tree: Tree) -> tuple[dict[Owner, KeyRef], list[str]]:
    """The key of each owner constant that the channel names, and each key that names none."""
    owned: dict[Owner, KeyRef] = {}
    faults = []
    for ref in ch.keys:
        path = tree.module(ref.module)
        if path is None:
            faults.append(f'channel {ch.name}: {ref.module} names no single module of this tree')
            continue
        for one in sorted(n for n in tree.constants(path) if n.isupper()) if ref.name == '*' else [ref.name]:
            if (owner := tree.owner(path, one)) is None:
                faults.append(f'channel {ch.name}: {ref.module} has no string constant {one}')
            else:
                owned[owner] = KeyRef(ref.module, one)
    return owned, faults


def resolve(channels: list[Channel], tree: Tree) -> tuple[dict[Owner, Key], list[str]]:
    """The key of each owner constant that a channel names, and each fault of the registry."""
    keys: dict[Owner, Key] = {}
    faults = []
    for ch in channels:
        owned, key_faults = key_owners(ch, tree)
        faults += file_faults(ch, tree) + key_faults
        faults += [
            f'{ref} is in channels {keys[o].channel.name} and {ch.name}' for o, ref in owned.items() if o in keys
        ]
        keys |= {o: Key(ref, ch) for o, ref in owned.items() if o not in keys}
    return keys, faults


READ_CALLS = frozenset({'get', 'pop', 'setdefault'})


def read_sites(node: ast.AST) -> list[ast.expr]:
    """The key expressions of the reads at `node`: a subscript load or augmented assignment, a get, pop or setdefault
    call, or each `in` test of a comparison."""
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        return [node.slice]
    if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript):
        return [node.target.slice]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
        return [node.args[0]] if node.func.attr in READ_CALLS else []
    if isinstance(node, ast.Compare):
        operands = [node.left, *node.comparators]
        return [operands[i] for i, op in enumerate(node.ops) if isinstance(op, ast.In | ast.NotIn)]
    return []


def key_of(node: ast.AST, seen: Visible, tree: Tree, keys: dict[Owner, Key]) -> Key | None:
    """The channel key that a name or an attribute refers to, where `seen` binds the names."""

    def lookup(name: str) -> Binding | None:
        """The binding of `name` in the innermost scope that binds it or the root of it."""
        root = name.partition('.')[0]
        scope = next((names for names in seen if name in names.bound or root in {*names.bound, *names.other}), None)
        return scope.bound.get(name) if scope is not None else None

    ref = None
    if isinstance(node, ast.Name):
        ref = lookup(node.id)
    elif isinstance(node, ast.Attribute) and (module := lookup(ast.unparse(node.value))) and module.name is None:
        ref = Binding(module.module, node.attr)
    owner = tree.owner(ref.module, ref.name) if ref is not None and ref.name is not None else None
    return keys.get(owner) if owner is not None else None


def site_keys(
    path: PurePosixPath, sites: list[ast.expr], seen: Visible, tree: Tree, keys: dict[Owner, Key]
) -> Iterator[Key]:
    """The channel keys that the key expressions `sites` name. A name in a comprehension or a lambda of a key
    expression resolves in that scope."""
    todo: deque[tuple[ast.AST, Visible]] = deque((site, seen) for site in sites)
    while todo:
        node, names = todo.popleft()
        if isinstance(node, SCOPES):
            inner = (tree.names(path, node), *names)
            todo.extend([*((part, names) for part in outer_parts(node)), *((part, inner) for part in body(node))])
            continue
        todo.extend((child, names) for child in ast.iter_child_nodes(node))
        if (key := key_of(node, names, tree, keys)) is not None:
            yield key


def scope_keys(path: PurePosixPath, scope: Scope, outer: Visible, tree: Tree, keys: dict[Owner, Key]) -> Iterator[Key]:
    """The channel keys that the reads of `scope` and of the scopes in it name. `outer` binds the names of the
    scopes around `scope` that it sees."""
    seen = (tree.names(path, scope), *outer)
    inner = outer if isinstance(scope, ast.ClassDef) else seen  # a class body is no scope of its methods
    for node in scope_nodes(body(scope)):
        if isinstance(node, SCOPES):
            yield from scope_keys(path, node, inner, tree, keys)
        else:
            yield from site_keys(path, read_sites(node), seen, tree, keys)


def hand_reads(tree: Tree, keys: dict[Owner, Key]) -> Reads:
    reads: Reads = {}
    for path in sorted(p for p in tree.paths if not is_test(p)):
        found = [key for key in scope_keys(path, tree.parsed(path), (), tree, keys) if path not in key.channel.codec]
        if found:
            reads[path] = Counter(key.ref for key in found)
    return reads


def compare(reads: Reads, listed: Listed, keys: dict[Owner, Key]) -> list[str]:
    channel_of = {key.ref: key.channel for key in keys.values()}
    faults = []
    for path in sorted(reads.keys() | listed.keys()):
        found, allowed = reads.get(path, Counter()), listed.get(path, {})
        for key in sorted(found.keys() | allowed.keys()):
            if found[key] > allowed.get(key, 0):
                ch = channel_of[key]
                faults.append(
                    f'{path}: {found[key]} reads of {key} outside the codec of channel {ch.name}, the list allows '
                    f'{allowed.get(key, 0)}. Read the channel through {", ".join(map(str, ch.codec))}.'
                )
            elif found[key] < allowed[key]:
                faults.append(f'{path}: the list allows {allowed[key]} reads of {key}, the code has {found[key]}.')
    return faults


def at_base(rev: str, path: PurePosixPath) -> str | None:
    return git('show', f'{rev}:{path}') if git('ls-tree', rev, '--', str(path)).strip() else None


def constant_of(ref: KeyRef, tree: Tree) -> Owner | KeyRef:
    """The constant that `ref` resolves to in `tree`, else `ref` itself."""
    path = tree.module(ref.module)
    found = tree.owner(path, ref.name) if path is not None else None
    return ref if found is None else found


def grown(base: str, registry: PurePosixPath, listing: PurePosixPath, listed: Listed, tree: Tree) -> list[str]:
    """Each entry that holds more reads than at the merge base, for a constant that the base registry names. A key
    compares by the constant that it resolves to, in the base tree for the base and in `tree` for the head, with each
    file that git sees renamed at its new path."""
    rev = git('merge-base', base, 'HEAD').strip()
    renamed = {}
    for line in git('diff', '-M', '--name-status', rev).splitlines():
        status, *paths = line.split('\t')
        if status.startswith('R'):
            renamed[PurePosixPath(paths[1])] = PurePosixPath(paths[0])
    moved = {old: new for new, old in renamed.items()}
    files = [PurePosixPath(p) for p in git('ls-tree', '-r', '-z', '--name-only', rev).split('\0') if p.endswith('.py')]
    base_tree = Tree(files, lambda path: git('show', f'{rev}:{path}'))

    def at_head(found: Owner | KeyRef) -> Owner | KeyRef:
        return Owner(moved.get(found.path, found.path), found.name) if isinstance(found, Owner) else found

    registered = {at_head(o) for o in resolve(load_registry(at_base(rev, registry) or ''), base_tree)[0]}
    before: defaultdict[PurePosixPath, Counter[Owner | KeyRef]] = defaultdict(Counter)
    for path, entries in read_list(at_base(rev, listing) or '{}').items():
        for ref, count in entries.items():
            before[path][at_head(constant_of(ref, base_tree))] += count
    faults = []
    for path, entries in sorted(listed.items()):
        for key, count in sorted(entries.items()):
            was = before[renamed.get(path, path)][constant_of(key, tree)]
            if count > was and constant_of(key, tree) in registered:
                faults.append(f'{path}: the list grows from {was} to {count} reads of {key}. Call the codec.')
    return faults


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--registry', required=True, help='the TOML file of the channels')
    ap.add_argument('--list', required=True, dest='listing', help='the JSON file of the hand reads that may stay')
    ap.add_argument('--base', help='also fail an entry that grows since the merge base with REF')
    ap.add_argument('--write', action='store_true', help='write the list from the working tree')
    args = ap.parse_args(argv)

    registry, listing = Path(args.registry).resolve(), Path(args.listing).resolve()
    root = Path(git('rev-parse', '--show-toplevel').strip())
    os.chdir(root)
    tree = Tree([PurePosixPath(p) for p in git('ls-files', '-z', '*.py').split('\0') if p and Path(p).is_file()])
    keys, faults = resolve(load_registry(registry.read_text()), tree)
    reads = hand_reads(tree, keys) if keys else {}
    if args.write and not faults:
        found = {str(path): {str(k): n for k, n in sorted(counts.items())} for path, counts in sorted(reads.items())}
        listing.write_text(json.dumps(found, indent=2) + '\n')
        return 0
    if not args.write:
        listed = read_list(listing.read_text())
        faults += compare(reads, listed, keys)
        if args.base:
            rel = PurePosixPath(registry.relative_to(root)), PurePosixPath(listing.relative_to(root))
            faults += grown(args.base, *rel, listed, tree)
    for fault in faults:
        print(fault)
    if faults:
        print(
            f'channel reads: {len(faults)} faults. Fix a hand read by a call of the codec; after a fix, run '
            f'`check_channel_reads.py --registry {args.registry} --list {args.listing} --write`.'
        )
    return 1 if faults else 0


if __name__ == '__main__':
    sys.exit(main())
